//! One 16x16 T16 tile per ZMM vector. The high and low words are circular
//! big-endian byte windows ending at the last code of each output column.
use super::{Act, C_0, C_B, Isa, isa, t16};
use std::arch::x86_64::*;

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_T16_WIDE").is_ok_and(|v| v == "1") && matches!(isa(), Isa::Vnni | Isa::Vnni512) && supported())
}

fn supported() -> bool {
    is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
        && is_x86_feature_detected!("avx512vbmi2")
}

const fn indices(bytes: usize, back: usize) -> [u8; 64] {
    let mut mask = [0; 64];
    let mut i = 0;
    while i < 64 {
        mask[i] = (((i / 4 + 1) * bytes + 16 * bytes - 1 - i % 4 - back) % (16 * bytes)) as u8;
        i += 1;
    }
    mask
}

macro_rules! shift {
    ($l:ident, $h:ident, lo $o:literal) => {
        _mm512_shrdi_epi32::<$o>($l, $h)
    };
    ($l:ident, $h:ident, hi $o:literal) => {
        _mm512_srli_epi32::<$o>($h)
    };
    ($l:ident, $h:ident, left $o:literal) => {
        _mm512_slli_epi32::<$o>($l)
    };
    ($l:ident, $h:ident, zero) => {
        $l
    };
}

// Independent integer chains shorten the VNNI dependency path. Combine before
// conversion to f32, preserving the original rounding order across groups.
pub(super) fn batch_enabled()->bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(||std::env::var("DSX_T16_WIDE_BATCH").is_ok_and(|v|v=="1")) && enabled()
}

macro_rules! pairs {
    ($l:ident, $h:ident, $x:ident, $acc:ident, $mul:ident; $($q:literal: ($a:ident $($oa:literal)?, $b:ident $($ob:literal)?)),*) => {{
        $(
            let w = _mm512_mask_blend_epi16(0xaaaa_aaaa, shift!($l, $h, $a $($oa)?), shift!($l, $h, $b $($ob)?));
            let code = _mm512_mullo_epi16(w, $mul);
            for lane in 0..$x.len() {
                let act = _mm512_set1_epi32(*$x[lane].add($q));
                $acc[lane][$q % 4] = _mm512_dpbusd_epi32($acc[lane][$q % 4], code, act);
            }
        )*
    }};
}

#[target_feature(enable = "avx512vnni,avx512bw,avx512vbmi,avx512vbmi2")]
pub(super) unsafe fn run<const B: usize>(m: &[u8], k: usize, n: usize, a: &Act, nb0: usize, nb1: usize, out: &mut [f32], g0: usize, g1: usize) {
    unsafe { run_rows::<B,1>(m,k,n,&[a],nb0,nb1,&mut [out],g0,g1); }
}

// Reuse each decoded tile for every active row of the expert. Independent
// accumulators preserve each row's original group and rounding order.
#[target_feature(enable = "avx512vnni,avx512bw,avx512vbmi,avx512vbmi2")]
pub(super) unsafe fn run_rows<const B:usize,const T:usize>(m:&[u8],k:usize,n:usize,acts:&[&Act],nb0:usize,nb1:usize,outs:&mut [&mut [f32]],g0:usize,g1:usize){
    assert_eq!((acts.len(),outs.len()),(T,T));
    assert!((3..=5).contains(&B) && k % 256 == 0 && nb0 <= nb1 && nb1 <= n / 16);
    assert!(g0 < g1 && g1 <= k / 256);
    for (a,o) in acts.iter().zip(outs.iter()){
        assert!(a.x4.len()>=k/2 && a.s.len()>=g1 && a.d.len()>=g1 && o.len()>=16*(nb1-nb0));
    }
    assert!(m.len() >= t16::trellis_bytes(B, k, n) + 16);
    unsafe {
        let lo = _mm512_loadu_si512(indices(B, 0).as_ptr().cast());
        let hi = _mm512_loadu_si512(indices(B, 4).as_ptr().cast());
        let mul = _mm512_set1_epi16(t16::MUL as i16);
        for nb in nb0..nb1 {
            let off=16*(nb-nb0);
            let mut f:[_;T]=std::array::from_fn(|i|if g0==0 {_mm512_setzero_ps()}else{_mm512_loadu_ps(outs[i].as_ptr().add(off))});
            let col = m.as_ptr().add(nb * k * B);
            for gr in g0..g1 {
                let mut acc = [[_mm512_setzero_si512(); 4];T];
                for kb in 16 * gr..16 * gr + 16 {
                    let t = col.add(kb * 16 * B);
                    let x:[_;T]=std::array::from_fn(|i|acts[i].x4.as_ptr().add(kb*8));
                    // B=3 can read the 16 bytes after the tile (checked above).
                    let data = _mm512_loadu_si512(t.cast());
                    let (l, h) = if B == 5 {
                        let tail = _mm512_castsi128_si512(_mm_loadu_si128(t.add(64).cast()));
                        (_mm512_permutex2var_epi8(data, lo, tail), _mm512_permutex2var_epi8(data, hi, tail))
                    } else {
                        (_mm512_permutexvar_epi8(lo, data), _mm512_permutexvar_epi8(hi, data))
                    };
                    match B {
                        3 => {
                            pairs!(l, h, x, acc, mul; 0: (lo 23, lo 5), 1: (lo 20, lo 2), 2: (lo 17, left 1), 3: (lo 14, left 4), 4: (lo 11, left 7), 5: (lo 8, left 10), 6: (lo 5, left 13), 7: (lo 2, left 16))
                        }
                        4 => {
                            pairs!(l, h, x, acc, mul; 0: (lo 30, lo 12), 1: (lo 26, lo 8), 2: (lo 22, lo 4), 3: (lo 18, zero), 4: (lo 14, left 4), 5: (lo 10, left 8), 6: (lo 6, left 12), 7: (lo 2, left 16))
                        }
                        _ => {
                            pairs!(l, h, x, acc, mul; 0: (hi 6, lo 19), 1: (hi 1, lo 14), 2: (lo 28, lo 9), 3: (lo 23, lo 4), 4: (lo 18, left 1), 5: (lo 13, left 6), 6: (lo 8, left 11), 7: (lo 3, left 16))
                        }
                    }
                }
                for lane in 0..T {
                let a=acts[lane];
                let acc=&acc[lane];
                let sum = _mm512_add_epi32(_mm512_add_epi32(acc[0], acc[1]), _mm512_add_epi32(acc[2], acc[3]));
                let v = _mm512_fmsub_ps(_mm512_set1_ps(C_B), _mm512_cvtepi32_ps(sum), _mm512_set1_ps(C_0 * a.s[gr] as f32));
                f[lane] = _mm512_fmadd_ps(_mm512_set1_ps(a.d[gr]), v, f[lane]);
                }
            }
            for i in 0..T {_mm512_storeu_ps(outs[i].as_mut_ptr().add(off),f[i]);}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::t16k::vnni512;

    fn check<const B: usize>(k: usize) {
        let n = 128;
        let mut seed = 0x5afed0d013331234u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as i32
        };
        let m: Vec<_> = (0..t16::trellis_bytes(B, k, n) + 16).map(|_| next() as u8).collect();
        let a = Act {
            x4: (0..k / 2).map(|_| next()).collect(),
            d: vec![0.0017; k / 256],
            s: (0..k / 256).map(|_| next() % 32768).collect(),
            ..Default::default()
        };
        for (first, end) in [(0, n / 16), (1, 5), (7, 8)] {
            let mut reference = vec![0.0; 16 * (end - first)];
            let mut actual = reference.clone();
            unsafe {
                vnni512::gemv_generic(&m, B, k, n, &a, first, end, &mut reference, 0, k / 256);
                for gr in 0..k / 256 {
                    run::<B>(&m, k, n, &a, first, end, &mut actual, gr, gr + 1);
                }
            }
            assert!(
                actual.iter().zip(&reference).all(|(x, y)| x.to_bits() == y.to_bits()),
                "B={B} k={k} {first}..{end}"
            );
        }
    }

    #[test]
    fn four_row_gemv_matches_independent_calls(){
        if !supported(){return}
        let (k,n)=(2304,128);
        let mut r=17u64;
        let mut next=|| {r^=r<<13;r^=r>>7;r^=r<<17;r as i32};
        let m: Vec<_>=(0..t16::trellis_bytes(4,k,n)+16).map(|_|next() as u8).collect();
        let acts:Vec<_>=(0..4).map(|_|Act{x4:(0..k/2).map(|_|next()).collect(),d:vec![0.001;k/256],s:vec![33;k/256],..Default::default()}).collect();
        let a:Vec<_>=acts.iter().collect();
        let mut rows=vec![vec![0.;n];4];
        let mut o:Vec<_>=rows.iter_mut().map(Vec::as_mut_slice).collect();
        unsafe {
            run_rows::<4,4>(&m,k,n,&a,0,8,&mut o,0,4);
            run_rows::<4,4>(&m,k,n,&a,0,8,&mut o,4,9);
            for i in 0..4{
                let mut r=vec![0.;n];
                run::<4>(&m,k,n,a[i],0,8,&mut r,0,9);
                assert!(r.iter().zip(&rows[i]).all(|(x,y)|x.to_bits()==y.to_bits()));
            }
        }
    }
    #[test]
    fn wide_matches_256_bit_vnni() {
        if supported() && Isa::Vnni512.supported() {
            for k in [256, 2304, 5120] {
                check::<3>(k);
                check::<4>(k);
                check::<5>(k);
            }
        }
    }
}
