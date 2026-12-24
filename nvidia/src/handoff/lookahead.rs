// Temporary T16 slots alternate by handoff sequence on the main GPU.
use super::*;
use crate::experts::Arena;
use crate::gpu::Gpu;
use anyhow::ensure;
const D: usize = 5120;
const ROWS: usize = 4;
pub(crate) const IDS: usize = DIAG - 320;
pub(crate) fn mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DSX_TG_LOOKAHEAD").as_deref() {
        Ok("stats") => 1,
        Ok("check") => 2,
        Ok("run") => 3,
        Ok("retain") => 5,
        Ok("retain-check") => 6,
        _ => 0,
    })
}
pub(super) fn rank(ids: &[i32], depth: usize, mut eligible: impl FnMut(usize) -> bool) -> Option<usize> {
    let mut best = None;
    let mut high = 0;
    for row in ids.chunks_exact(8) {
        for &id in &row[..depth] {
            let e = id as usize;
            if e >= 384 || !eligible(e) {
                continue;
            }
            let score = ids
                .chunks_exact(8)
                .filter_map(|r| r[..depth].iter().position(|&x| x == id))
                .map(|i| 8 - i)
                .sum::<usize>();
            if score > high {
                high = score;
                best = Some(e);
            }
        }
    }
    best
}

use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{SyncSender, sync_channel};
pub(crate) const READY: usize = IDS - 192;
pub(crate) const TAKEN: usize = IDS - 64;
pub(crate) const SLOT_BYTES: usize = 10 << 20;
struct Work {
    direct: Option<[u64; 3]>,
    seq: u32,
    l: usize,
    e: usize,
}
fn upload(
    m: &Model,
    dev: i32,
    arena: &Arena,
    xch: &Xch,
    init: &SyncSender<()>,
    rx: std::sync::mpsc::Receiver<Work>,
) -> Result<()> {
    let c = &m.cfg;
    ensure!(
        c.n_layers == 40 && c.dim == D && c.n_experts == 384 && c.inter == 2304 && c.top_k == 6
    );
    for (i, l) in m.layers.iter().enumerate() {
        let q = if i < 20 { 3 } else { 4 };
        ensure!(
            l.experts
                .iter()
                .all(|e| crate::t16::k2(e.gate.ty) == Some(q)
                    && e.up.ty == e.gate.ty
                    && crate::t16::k2(e.down.ty) == Some(q + 1))
        );
    }
    let gpu = Gpu::new(dev)?;
    // Retained entries are repacked directly to an existing physical slot.
    let slots = (mode() < 5).then(|| gpu.alloc(2 * SLOT_BYTES)).transpose()?;
    let base = slots.as_ref().map_or(0, |buf| buf.ptr);
    let stage = gpu.alloc(SLOT_BYTES)?;
    xch.look_base.store(base, Ordering::Release);
    init.send(())?;
    while let Ok(Work { seq, l, e, direct }) = rx.recv() {
        let a = &m.layers[l].experts[e];
        let raw = arena.get(l, e).unwrap();
        let parity = seq as usize & 1;
        ensure!(direct.is_some() || slots.is_some());
        let dst = base + (parity * SLOT_BYTES) as u64;
        let task = || -> Result<()> {
            let mut off = 0;
            for bytes in raw {
                gpu.htod(stage.ptr + off, bytes)?;
                off += bytes.len() as u64;
            }
            off = 0;
            for (i, bytes) in raw.iter().enumerate() {
                let (ty, n, k) = if i < 2 {
                    (a.gate.ty, 2304, D)
                } else {
                    (a.down.ty, D, 2304)
                };
                crate::experts::repack(
                    &gpu,
                    ty,
                    stage.ptr + off,
                    direct.map_or(dst + off, |ptrs| ptrs[i]),
                    n,
                    k,
                )?;
                off += bytes.len() as u64;
            }
            gpu.sync()
        };
        if let Err(e) = task() {
            eprintln!("lookahead stopped: {e}");
            let _ = gpu.sync();
            while rx.recv().is_ok() {}
            break;
        }
        // A release after the copy and repack. The next write to this parity
        // cannot be requested until a later layer publishes its real route.
        let marker = unsafe {
            &*xch.at::<AtomicU64>(if direct.is_some() {
                retain::ticket(l)
            } else {
                READY + 64 * parity
            })
        };
        marker.store((seq as u64) << 32 | (e + 1) as u64, Ordering::Release);
    }
    Ok(())
}
pub(super) struct Loader {
    tx: Option<SyncSender<Work>>,
    thread: Option<JoinHandle<()>>,
    arena: &'static Arena,
    xch: &'static Xch,
    depth: usize,
    predicted: Option<(u32, usize)>,
    audit: Option<(usize, Vec<f32>)>,
    // calls, off-GPU, pinned, candidate, issued, ready, hit, adopted, uses, conflicts
    stats: [[u64; 10]; ROWS],
    worst: [f32; ROWS],
}
impl Drop for Loader {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}
impl Loader {
    pub(super) fn new(
        m: &'static Model,
        dev: i32,
        arena: &'static Arena,
        xch: &'static Xch,
    ) -> Result<Self> {
        let depth = std::env::var("DSX_TG_LOOKAHEAD_K")
            .unwrap_or_else(|_| "4".into())
            .parse::<usize>()?
            .clamp(1, 8);
        let (tx, rx) = sync_channel(1);
        let (init, wait) = sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("tg-prefetch".into())
            .spawn(move || {
                if let Err(e) = upload(m, dev, arena, xch, &init, rx) {
                    eprintln!("lookahead: {e}");
                }
            })?;
        wait.recv()?;
        eprintln!("lookahead gpu={dev} depth={depth}");
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
            arena,
            xch,
            depth,
            predicted: None,
            audit: None,
            stats: Default::default(),
            worst: [0.; ROWS],
        })
    }
    pub(super) fn begin(
        &mut self,
        seq: u32,
        l: usize,
        nt: usize,
        oc: &[AtomicBool],
        scores: &[AtomicU32],
        sel: &[i32],
        experts: &mut Vec<usize>,
        w: &mut Vec<f32>,
    ) {
        let mode = mode();
        let direct = self.xch.retaining.load(Ordering::Acquire);
        if mode >= 5 && !direct {
            return;
        }
        let prev = self.predicted.take();
        if nt > ROWS || mode == 0 || self.xch.spec_pair.load(Ordering::Acquire) {
            return;
        }
        let s = &mut self.stats[nt - 1];
        s[0] += 1;
        s[1] += experts.len() as u64;
        s[2] += experts
            .iter()
            .filter(|&&e| self.arena.get(l, e).is_some())
            .count() as u64;
        let adopted = if mode >= 2 {
            unsafe { self.xch.at::<u32>(TAKEN).read_volatile() as usize }
        } else {
            0
        };
        if direct {
            self.xch.retain.get().unwrap().observe(l, nt, sel, adopted);
        }
        if adopted > 0 && prev != Some((seq, adopted - 1)) {
            s[9] += 1;
        }
        if let Some((_, e)) = prev.filter(|p| p.0 == seq) {
            s[4] += 1;
            let ready = adopted == e + 1;
            s[5] += ready as u64;
            if ready && !oc[l * 384 + e].load(Ordering::Relaxed) {
                s[9] += 1;
            }
            if let Some(i) = experts.iter().position(|&a| a == e) {
                s[6] += 1;
                if ready {
                    let weights = &w[i * nt..(i + 1) * nt];
                    s[7] += 1;
                    s[8] += weights.iter().filter(|&&a| a != 0.).count() as u64;
                    if mode == 2 || mode == 6 {
                        self.audit = Some((e, weights.to_vec()));
                    } else {
                        experts.remove(i);
                        w.drain(i * nt..(i + 1) * nt);
                    }
                }
            }
        }
        if l < 39 {
            let ids = unsafe { std::slice::from_raw_parts(self.xch.at::<i32>(IDS), nt * 8) };
            let depth = self.depth;
            if let Some(e) = rank(ids, depth, |e| {
                oc[(l + 1) * 384 + e].load(Ordering::Relaxed) && self.arena.get(l + 1, e).is_some()
            }) {
                s[3] += 1;
                let seq = seq.wrapping_add(1);
                if direct {
                    self.xch.retain.get().unwrap().offer(
                        self.xch,
                        seq,
                        l + 1,
                        e,
                        ids,
                        scores,
                        oc,
                        |dst| {
                            if self
                                .tx
                                .as_ref()
                                .unwrap()
                                .try_send(Work {
                                    seq,
                                    l: l + 1,
                                    e,
                                    direct: Some(dst),
                                })
                                .is_err()
                            {
                                return false;
                            }
                            self.predicted = Some((seq, e));
                            true
                        },
                    );
                } else if mode == 1
                    || self
                        .tx
                        .as_ref()
                        .unwrap()
                        .try_send(Work {
                            seq,
                            l: l + 1,
                            e,
                            direct: None,
                        })
                        .is_ok()
                {
                    self.predicted = Some((seq, e));
                }
            }
        }
    }
    pub(super) fn finish(&mut self, m: &Model, l: usize, cm: &mut CpuMoe, x: &[f32]) {
        let nt = x.len() / D;
        if let Some((e, w)) = self.audit.take() {
            let [gate, up, down] = self.arena.get(l, e).unwrap();
            let a = &m.layers[l].experts[e];
            let mut reference = vec![0.; x.len()];
            cm.forward(
                &[ExpertW {
                    gu: a.gate.ty,
                    dn: a.down.ty,
                    gate,
                    up,
                    down,
                }],
                D,
                x,
                nt,
                &w,
                &mut reference,
            );
            let diff =
                unsafe { std::slice::from_raw_parts(self.xch.at::<f32>(y_cpu2(D)), x.len()) };
            let orig =
                unsafe { std::slice::from_raw_parts(self.xch.at::<f32>(y_cpu3(D)), x.len()) };
            let err = (reference
                .iter()
                .zip(diff)
                .zip(orig)
                .map(|((a, b), c)| (a - (b - c)).powi(2))
                .sum::<f32>()
                / reference.iter().map(|v| v * v).sum::<f32>().max(1e-20))
            .sqrt();
            self.worst[nt - 1] = if err.is_finite() {
                self.worst[nt - 1].max(err)
            } else {
                f32::INFINITY
            };
        }
        if nt <= ROWS && l == 39 && self.stats[nt - 1][0] >= 400 {
            eprintln!(
                "lookahead mode={} rows={nt} {:?} err={}",
                mode(),
                self.stats[nt - 1],
                self.worst[nt - 1]
            );
            self.stats[nt - 1] = [0; 10];
            self.worst[nt - 1] = 0.;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn valid_and_bounded() {
        let ids = [-1, 384, 9, 2, 3, 6, 0, 1];
        assert_eq!(rank(&ids, 2, |_| true), None);
        assert_eq!(rank(&ids, 4, |e| e != 9), Some(2));
        assert_eq!(rank(&ids, 8, |_| false), None);
        assert!(IDS + ROWS * 8 * 4 <= PRED);
        assert!(READY + 128 <= TAKEN && TAKEN + 64 <= IDS);
        assert!(y_cpu3(D) + MAXT * 4 * D <= READY);
        assert!(SLOT_BYTES >= 3 * 2 * (D + 2304) + 13 * D * 2304 / 16);
    }
    #[test]
    fn eligible_reuse() {
        let ids = [5, 7, 9, 2, 3, 6, 0, 1, 8, 7, 5, 6, 3, 4, 2, 1];
        assert_eq!(rank(&ids, 2, |_| true), Some(7));
        assert_eq!(rank(&ids, 2, |e| e != 7), Some(5));
        assert_eq!(rank(&ids, 1, |e| e == 7), None);
    }
}
