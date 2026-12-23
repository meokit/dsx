#![cfg(feature = "cuda")]
//! PP index scoring, including partial tiles, an empty row and signed weights.
use dsx::gpu::*;
use half::bf16;

#[test]
fn pp_index_score() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    if g.arch < 80 {
        return Ok(());
    }
    let visible = [0i32, 1, 7, 8, 15, 16, 17, 127, 128, 129, 250, 259, 261];
    let t = visible.len();
    let n = 261usize;
    let mut seed = 73u32;
    let mut sample = |i: usize| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let mag = [0., 0.5, 1., 1.5, 2., 3., 4., 6.][(seed >> 29) as usize];
        let scale = [0., 0.125, 0.25, 0.5, 1.][(i / 32) % 5];
        if seed & 256 == 0 {
            mag * scale
        } else {
            -mag * scale
        }
    };
    let q = g.upload(&(0..t * 4096).map(&mut sample).collect::<Vec<f32>>())?;
    let k = g.upload(&(0..n * 128).map(|i| bf16::from_f32(sample(i + 32))).collect::<Vec<_>>())?;
    let w = g.upload(&(0..t * 32).map(|i| ((i * 137 % 29) as f32 - 14.) / 1024.).collect::<Vec<_>>())?;
    let ns = g.upload(&visible)?;
    let score = |name: &str, qp, kp, tile| -> anyhow::Result<Vec<f32>> {
        let out = g.upload(&vec![f32::NAN; t * n])?;
        g.launch(
            g.kernel(name)?,
            (n.div_ceil(tile) as u32, t as u32, 1),
            256,
            0,
            &[
                Arg::P(qp),
                Arg::P(kp),
                Arg::P(w.ptr),
                Arg::P(out.ptr),
                Arg::P(ns.ptr),
                Arg::I(n as i32),
                Arg::I(32),
                Arg::I(128),
            ],
        )?;
        g.download(out.ptr, t * n)
    };
    let reference = score("indexer_score", q.ptr, k.ptr, 8)?;
    let check = |actual: Vec<f32>| {
        for (i, x) in actual.into_iter().enumerate() {
            if i % n >= visible[i / n] as usize {
                assert_eq!(x, f32::NEG_INFINITY);
            } else {
                assert!((x - reference[i]).abs() < 1e-5, "score {i}: {x} vs {}", reference[i]);
            }
        }
    };
    check(score("indexer_score_tc", q.ptr, k.ptr, 128)?);
    if g.arch == 120 && option_env!("CUDA_ARCHS").unwrap_or("").split(',').any(|a| a == "120a") {
        let nq = t * 32;
        let mx = g.alloc((nq + n) * 80)?;
        g.launch(
            g.kernel("index_pack_mx")?,
            ((nq + n).div_ceil(16) as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(q.ptr),
                Arg::P(k.ptr),
                Arg::P(mx.ptr),
                Arg::I(nq as i32),
                Arg::I(n as i32),
            ],
        )?;
        check(score("index_score_mx", mx.ptr, mx.ptr + (nq * 80) as u64, 128)?);
    }
    Ok(())
}
