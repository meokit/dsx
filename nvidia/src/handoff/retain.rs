// Same-layer direct replacement, only for sequential batch-decode handoffs.
use super::*;
use crate::experts::{Arena, GpuExperts};
use crate::gpu::Gpu;
use anyhow::ensure;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::*};
type Ptrs = [u64; 3];
pub(crate) const BASE: usize = lookahead::READY - 40 * 64;
pub(crate) fn ticket(l: usize) -> usize {
    BASE + l * 64
}

#[derive(Clone, Copy)]
struct Victim {
    id: usize,
    score: f32,
    dst: Ptrs,
}
#[derive(Clone, Copy)]
struct Swap {
    old: usize,
    new: usize,
    seq: u32,
    ready: bool,
}
struct State {
    victims: [Option<Victim>; 40],
    changes: [Option<Swap>; 40],
    // rolling telemetry: layers, queued, correct, ready, used, reused rows,
    // bad evictions, skipped for heat, skipped for predicted victim, bytes, late wait ns
    counts: [[u64; 11]; 4],
    reserved: Vec<bool>,
    promoted: Vec<bool>,
    penalty: Vec<u32>,
    peer: Vec<u8>,
}
pub(crate) struct Retain(Mutex<State>);
impl Retain {
    pub(crate) fn new() -> Self {
        let peer = std::env::var_os("DSX_PEER_INDEX")
            .and_then(|p| std::fs::read(p).ok())
            .filter(|v| v.len() == 65536 && v.starts_with(b"DSXPEER1"))
            .unwrap_or_default();
        Self(Mutex::new(State {
            victims: [None; 40],
            changes: [None; 40],
            counts: [[0; 11]; 4],
            reserved: vec![false; 15360],
            promoted: vec![false; 15360],
            penalty: vec![0; 15360],
            peer,
        }))
    }
    pub(crate) fn prepare(
        &self,
        store: &GpuExperts,
        w: &CpuWorker,
        arena: &Arena,
        other: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        let mut s = self.0.lock().unwrap();
        ensure!(
            s.changes.iter().all(Option::is_none),
            "incomplete retention pass"
        );
        s.victims.fill(None);
        s.reserved.fill(false);
        for (l, e) in store.loaned_keys().chain(store.pending()).chain(other) {
            s.reserved[l * 384 + e] = true;
        }
        // A between-step adaptive swap may have replaced a retained key.
        for i in 0..s.promoted.len() {
            if s.promoted[i] && !s.reserved[i] && !store.has(i / 384, i % 384) {
                s.promoted[i] = false;
            }
        }
        for (l, e) in store.residents() {
            let i = l * 384 + e;
            if l == 0
                || (arena.get(l, e).is_none() && s.peer.get(16 + 4 * i).copied().unwrap_or(0) == 0)
            {
                continue;
            }
            let score = f32::from_bits(w.score[i].load(Relaxed));
            if s.victims[l].is_none_or(|v| score < v.score || (score == v.score && e < v.id)) {
                let (a, b, c, _, _) = store.slot_ptrs(l, e).unwrap();
                s.victims[l] = Some(Victim {
                    id: e,
                    score,
                    dst: [a, b, c],
                });
            }
        }
        Ok(())
    }
    pub(super) fn offer(
        &self,
        xch: &Xch,
        seq: u32,
        l: usize,
        e: usize,
        ids: &[i32],
        scores: &[AtomicU32],
        oc: &[AtomicBool],
        send: impl FnOnce(Ptrs) -> bool,
    ) {
        let mut s = self.0.lock().unwrap();
        let Some(v) = s.victims[l] else { return };
        let r = ids.len() / 8 - 1;
        let idx = l * 384 + e;
        // A loaned or pending key already owns a physical position. Do not
        // introduce a second copy when the KV or PP loan is returned.
        if s.reserved[idx] {
            return;
        }
        let heat = f32::from_bits(scores[idx].load(Relaxed));
        if !admit(heat, v.score, s.penalty[idx], seq) {
            s.counts[r][7] += 1;
            return;
        }
        if ids.contains(&(v.id as i32)) {
            s.counts[r][8] += 1;
            return;
        }
        if !send(v.dst) {
            return;
        }
        s.changes[l] = Some(Swap {
            old: v.id,
            new: e,
            seq,
            ready: false,
        });
        s.counts[r][1] += 1;
        s.counts[r][9] += if l < 20 { 7417344 } else { 9629184 };
        oc[l * 384 + v.id].store(true, Release);
        // The next main-stream layer cannot read this before this handoff's
        // CPU completion flag. No previous main-stream step still uses v.
        unsafe { &*xch.at::<AtomicU64>(ticket(l) + 8) }.store(tag(seq, v.id), Release);
    }
    pub(super) fn observe(&self, l: usize, nt: usize, sel: &[i32], adopted: usize) {
        let mut s = self.0.lock().unwrap();
        let r = nt - 1;
        s.counts[r][0] += 1;
        let reuse = sel
            .iter()
            .filter(|&&e| {
                let i = l * 384 + e as usize;
                s.promoted[i] && !s.reserved[i] && s.changes[l].is_none_or(|c| c.old != e as usize)
            })
            .count();
        s.counts[r][5] += reuse as u64;
        if let Some(mut c) = s.changes[l] {
            let hit = sel.contains(&(c.new as i32));
            let bad = sel.contains(&(c.old as i32));
            c.ready = adopted == c.new + 1;
            s.changes[l] = Some(c);
            s.counts[r][2] += hit as u64;
            s.counts[r][3] += c.ready as u64;
            s.counts[r][4] += (hit && c.ready) as u64;
            s.counts[r][6] += bad as u64;
            if !hit {
                s.penalty[l * 384 + c.new] = c.seq.saturating_add(8 * 40);
            }
        }
    }
    pub(crate) fn commit(
        &self,
        g: &Gpu,
        store: &mut GpuExperts,
        xch: &Xch,
        w: &CpuWorker,
        nt: usize,
        mode: u8,
    ) -> Result<()> {
        let mut s = self.0.lock().unwrap();
        let r = nt - 1;
        for l in 1..40 {
            let Some(c) = s.changes[l].take() else {
                continue;
            };
            if !c.ready {
                let marker = unsafe { &*xch.at::<AtomicU64>(ticket(l)) };
                let t = std::time::Instant::now();
                while marker.load(Acquire) != tag(c.seq, c.new) {
                    ensure!(
                        t.elapsed() < Duration::from_secs(2),
                        "late direct upload failed at layer {l}"
                    );
                    std::hint::spin_loop();
                }
                s.counts[r][10] += t.elapsed().as_nanos() as u64;
            }
            ensure!(
                w.on_cpu[l * 384 + c.old].load(Acquire) && w.on_cpu[l * 384 + c.new].load(Acquire),
                "invalid direct placement"
            );
            store.commit_direct(g, l, c.old, c.new, !c.ready || mode == 6)?;
            w.on_cpu[l * 384 + c.new].store(false, Release);
            s.promoted[l * 384 + c.new] = true;
            s.promoted[l * 384 + c.old] = false;
        }
        if s.counts[r][0] >= 400 {
            eprintln!("direct mode={mode} rows={nt} {:?}", s.counts[r]);
            s.counts[r] = [0; 11];
        }
        Ok(())
    }
}
fn admit(heat: f32, cold: f32, until: u32, seq: u32) -> bool {
    seq >= until && heat >= 0.75 && heat > cold * 1.5
}
pub(super) fn tag(seq: u32, e: usize) -> u64 {
    (seq as u64) << 32 | (e + 1) as u64
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard() {
        assert!(!admit(0., 0., 0, 1));
        assert!(!admit(1., 1., 0, 1));
        assert!(!admit(2., 1., 10, 9));
        assert!(admit(2., 1., 10, 10));
        assert_ne!(tag(1, 0), tag(2, 0));
        assert_ne!(tag(1, 383), tag(1, 0));
        assert!(y_cpu3(5120) + MAXT * 5120 * 4 <= BASE);
    }
}
