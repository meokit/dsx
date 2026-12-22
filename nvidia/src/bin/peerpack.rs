// Export a layer-major subset of 1214 T16 experts. Each slot has a four-byte format descriptor.
use anyhow::{Result, ensure};
use dsx::{model::Model, t16};
use std::{fs::File, io::Write};
fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    let m = Model::load(a[1].as_ref(), None, None)?;
    ensure!((m.cfg.n_layers, m.cfg.n_experts, m.cfg.dim, m.cfg.inter) == (40, 384, 5120, 2304));
    let rank: Vec<(usize, usize, u64)> = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    // "missing INDEX" exports just the complement of an existing peer pack.
    let mode = a.get(4).map(String::as_str).unwrap_or("base");
    ensure!(matches!(mode, "base" | "supplement" | "missing" | "all"));
    let prior = if mode == "missing" {
        let bytes = std::fs::read(a.get(5).ok_or_else(|| anyhow::anyhow!("missing INDEX"))?)?;
        ensure!(bytes.len() == 65536 && &bytes[..8] == b"DSXPEER1");
        Some(bytes)
    } else {
        None
    };
    let mut index = vec![0u8; 65536];
    index[..8].copy_from_slice(b"DSXPEER1");
    let mut seen = vec![false; 15360];
    for (r, (l, e, _)) in rank.into_iter().enumerate() {
        ensure!(l < 40 && e < 384 && !seen[l * 384 + e]);
        seen[l * 384 + e] = true;
        let take = if let Some(prior) = &prior {
            prior[16 + 4 * (l * 384 + e)] == 0
        } else if mode == "all" {
            true
        } else if mode == "supplement" {
            (4100..5000).contains(&r) || (5600..6450).contains(&r)
        } else {
            (2000..4100).contains(&r) || r >= 6450
        };
        if !take {
            continue;
        }
        let i = 16 + 4 * (l * 384 + e);
        let x = &m.layers[l].experts[e];
        ensure!(x.gate.ty == x.up.ty);
        index[i] = t16::k2(x.gate.ty).unwrap() as u8;
        index[i + 1] = t16::k2(x.down.ty).unwrap() as u8;
        index[i + 2] = m.cfg.expert_rot[l] as u8;
    }
    ensure!(seen.iter().all(|x| *x));
    let mut f = File::create_new(&a[3])?;
    f.write_all(&index)?;
    for l in 0..40 {
        for e in 0..384 {
            if index[16 + 4 * (l * 384 + e)] == 0 {
                continue;
            }
            let x = &m.layers[l].experts[e];
            for mat in [&x.gate, &x.up, &x.down] {
                f.write_all(mat.bytes())?;
            }
        }
        println!("{l} {}", f.metadata()?.len());
    }
    f.sync_all()?;
    Ok(())
}
