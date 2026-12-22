// Single-token CPU expert RPC experiment. Fixed-size, trusted two-host lab only.
use dsx::{
    cpu::{
        moe::{CpuMoe, ExpertW},
        pool::{self, Pool},
    },
    gguf::GType,
    model::Model,
};
use std::{
    fs::File,
    io::{Read, Write},
    time::{Duration, Instant},
};
const D: usize = 5120;
const N: usize = 64;
fn pack(path: &str, file: &str) -> anyhow::Result<()> {
    let model = Model::load(path.as_ref(), None, None)?;
    assert_eq!((model.cfg.dim, model.cfg.inter), (D, 2304));
    let mut f = File::create_new(file)?;
    for l in [8, 30] {
        let layer = &model.layers[l];
        let e = &layer.experts[0];
        println!(
            "layer {l}: {:?} {:?} rot {}",
            e.gate.ty, e.down.ty, model.cfg.expert_rot[l]
        );
        f.write_all(&[model.cfg.expert_rot[l] as u8])?;
        for e in &layer.experts[..N] {
            for mat in [&e.gate, &e.up, &e.down] {
                let k = dsx::t16::k2(mat.ty).unwrap();
                f.write_all(&[k as u8])?;
                f.write_all(mat.bytes())?;
            }
        }
    }
    Ok(())
}
use std::net::{TcpListener, TcpStream};
const W: usize = 32;
const RUNS: usize = 300;
const LEN: usize = D * 4 + 64;
fn matrix<'a>(b: &mut &'a [u8], k: usize, n: usize) -> (GType, &'a [u8]) {
    let ty = dsx::t16::ty_for_k2(b[0] as usize).unwrap();
    let (m, tail) = b[1..].split_at(dsx::t16::matrix_bytes(ty, k, n));
    *b = tail;
    (ty, m)
}
fn compute(m: &mut CpuMoe, bank: &[(bool, Vec<ExpertW>)], msg: &[u8]) -> [u8; LEN] {
    let (rot, all) = &bank[msg[0] as usize];
    let ne = msg[1] as usize;
    assert!((1..=6).contains(&ne));
    let ex: Vec<_> = msg[2..2 + ne].iter().map(|i| all[*i as usize]).collect();
    let floats = |s: &[u8]| {
        s.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let x = floats(&msg[64..]);
    let w = floats(&msg[8..8 + 4 * ne]);
    let mut y = [0f32; D];
    m.rot = *rot;
    m.forward(&ex, D, &x, 1, &w, &mut y);
    let mut ans = [0; LEN];
    for (v, o) in y.iter().zip(ans[64..].chunks_exact_mut(4)) {
        assert!(v.is_finite());
        o.copy_from_slice(&v.to_le_bytes());
    }
    ans
}
fn run(
    mut io: impl Read + Write,
    serve: bool,
    bank: &[(bool, Vec<ExpertW>)],
) -> anyhow::Result<()> {
    let th = if serve { 15 } else { 12 };
    let mut m = CpuMoe::new(Pool::new(&pool::P_CORES[..th], Duration::from_millis(50)));
    let mut msg = [0; LEN];
    let mut ans = [0; LEN];
    for l in 0..2 {
        for ne in 1..=6 {
            let mut ts = vec![];
            let mut cpu = vec![];
            let mut expected = Vec::new();
            if !serve {
                for j in 0..N {
                    msg[0] = l;
                    msg[1] = ne;
                    for i in 0..ne as usize {
                        msg[i + 2] = ((j * 7 + i) % N) as u8;
                        msg[8 + i * 4..12 + i * 4]
                            .copy_from_slice(&((i + 1) as f32 / 21.).to_le_bytes());
                    }
                    for (i, b) in msg[64..].chunks_exact_mut(4).enumerate() {
                        b.copy_from_slice(
                            &(((i * 17 + j * 13) % 257) as f32 / 128. - 1.).to_le_bytes(),
                        );
                    }
                    let y = compute(&mut m, bank, &msg);
                    assert!(y[64..].iter().any(|x| *x != 0));
                    expected.push((msg, y));
                }
            }
            for i in 0..RUNS + W {
                if serve {
                    io.read_exact(&mut msg)?;
                    let t = Instant::now();
                    let mut res = compute(&mut m, bank, &msg);
                    res[..8].copy_from_slice(&(t.elapsed().as_nanos() as u64).to_le_bytes());
                    io.write_all(&res)?;
                } else {
                    let (req, reference) = &expected[i % N];
                    std::thread::sleep(Duration::from_micros(500));
                    let t = Instant::now();
                    io.write_all(req)?;
                    io.read_exact(&mut ans)?;
                    let dt = t.elapsed().as_nanos() as u64;
                    anyhow::ensure!(ans[64..] == reference[64..], "output mismatch {l} {ne} {i}");
                    if i >= W {
                        ts.push(dt);
                        cpu.push(u64::from_le_bytes(ans[..8].try_into()?));
                    }
                }
            }
            if !serve {
                ts.sort_unstable();
                cpu.sort_unstable();
                println!(
                    "{},{ne},{:.1},{:.1},{:.1},{:.1}",
                    [8, 30][l as usize],
                    ts[RUNS / 2] as f64 / 1e3,
                    ts[RUNS * 99 / 100] as f64 / 1e3,
                    cpu[RUNS / 2] as f64 / 1e3,
                    cpu[RUNS * 99 / 100] as f64 / 1e3
                );
            }
        }
    }
    Ok(())
}
fn main() -> anyhow::Result<()> {
    let a: Vec<_> = std::env::args().collect();
    if a[1] == "pack" {
        return pack(&a[2], &a[3]);
    }
    assert!(pool::pin_to(15));
    let data = std::fs::read(&a[2])?;
    let mut b = data.as_slice();
    let mut bank = vec![];
    for _ in 0..2 {
        let rot = b[0] != 0;
        b = &b[1..];
        let mut all = vec![];
        for _ in 0..N {
            let (gu, gate) = matrix(&mut b, D, 2304);
            let (ut, up) = matrix(&mut b, D, 2304);
            assert_eq!(ut, gu);
            let (dn, down) = matrix(&mut b, 2304, D);
            all.push(ExpertW {
                gu,
                gate,
                up,
                dn,
                down,
            });
        }
        bank.push((rot, all));
    }
    assert!(b.is_empty());
    let serve = match a[1].as_str() {
        "serve" => true,
        "check" => false,
        _ => anyhow::bail!("serve/check/pack"),
    };
    if a[3] == "/dev/tbstream0" {
        return run(
            File::options().read(true).write(true).open(&a[3])?,
            serve,
            &bank,
        );
    }
    let s = if serve {
        let (s, peer) = TcpListener::bind(&a[3])?.accept()?;
        anyhow::ensure!(peer.ip().to_string() == "169.254.64.33");
        s
    } else {
        TcpStream::connect(&a[3])?
    };
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    run(s, serve, &bank)
}
