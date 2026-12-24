//! Optional CPU cache warming. No expert placement or output depends on a hint.
use super::*;
use crate::experts::Arena;
use std::sync::mpsc::{SyncSender, sync_channel};

pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DSX_TG_L3").as_deref() {
        Ok("stats") => 1,
        Ok("read") => 2,
        _ => 0,
    })
}

type Job = (u32, usize, usize);
#[derive(Default)]
pub(super) struct Warmer {
    workers: Vec<(SyncSender<Job>, JoinHandle<()>)>,
    generation: Arc<AtomicU32>,
    done: Arc<[AtomicU32; 2]>,
    next: Option<Job>,
    prev: Option<Job>,
    counts: [u64; 5],
    ready: bool,
}

impl Warmer {
    pub(super) fn new(arena: &'static Arena) -> Self {
        let mut w = Self::default();
        if mode() == 1 {
            return w;
        }
        // SMT siblings on opposite CCDs of the 9950X.
        for (side, cpu) in [17, 25].into_iter().enumerate() {
            let (tx, rx) = sync_channel::<Job>(1);
            let generation = w.generation.clone();
            let done = w.done.clone();
            let worker = std::thread::Builder::new()
                .name(format!("l3-{side}"))
                .spawn(move || {
                    if !pin_to(cpu) {
                        eprintln!("L3 reader: CPU {cpu} unavailable, using scheduler affinity");
                    }
                    while let Ok((seq, l, e)) = rx.recv() {
                        if generation.load(Ordering::Acquire) != seq {
                            continue;
                        }
                        arena.read_locked(l, e, &mut |parts| {
                            for p in parts {
                                let mid = p.len() / 2;
                                let half = if side == 0 { &p[..mid] } else { &p[mid..] };
                                for block in half.chunks(16384) {
                                    if generation.load(Ordering::Acquire) != seq {
                                        return;
                                    }
                                    for b in block.iter().step_by(64) {
                                        // Only force demand loads. Never consume their values.
                                        unsafe {
                                            std::ptr::read_volatile(b);
                                        }
                                    }
                                }
                            }
                            done[side].store(seq, Ordering::Release);
                        });
                    }
                })
                .expect("L3 reader");
            w.workers.push((tx, worker));
        }
        w
    }
    pub(super) fn cancel(&mut self, seq: u32) {
        self.generation.store(seq, Ordering::Release);
        self.ready = self
            .done
            .iter()
            .all(|d| d.load(Ordering::Acquire) == seq.wrapping_sub(1));
    }
    pub(super) fn plan(
        &mut self,
        seq: u32,
        l: usize,
        ids: &[i32],
        eligible: impl FnMut(usize) -> bool,
    ) {
        self.next = lookahead::rank(ids, 4, eligible).map(|e| (seq, l + 1, e));
    }
    pub(super) fn finish(&mut self, seq: u32, l: usize, experts: &[usize], remote: u128) {
        if let Some((s, layer, e)) = self.prev.take() {
            if s.wrapping_add(1) == seq && layer == l {
                self.counts[0] += 1;
                self.counts[1] += self.ready as u64;
                if let Some(i) = experts.iter().position(|&id| id == e) {
                    self.counts[2] += 1;
                    if remote & (1 << i) == 0 {
                        self.counts[3] += 1;
                        self.counts[4] += self.ready as u64;
                    }
                }
                if self.counts[0] == 1000 {
                    eprintln!("L3 plans ready hits local local_ready {:?}", self.counts);
                    self.counts = [0; 5];
                }
            }
        }
        if let Some(job) = self.next.take() {
            if mode() == 2 {
                for (tx, _) in &self.workers {
                    let _ = tx.try_send(job);
                }
            }
            self.prev = Some(job);
        }
    }
}

impl Drop for Warmer {
    fn drop(&mut self) {
        self.generation.store(0, Ordering::Release);
        for (tx, worker) in self.workers.drain(..) {
            drop(tx);
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_count_on_time_local_hits() {
        let mut w = Warmer::default();
        let ids = [1, 2, 3, 4, 5, 6, 7, 8, 1, 3, 2, 4, 5, 6, 7, 8];
        w.plan(10, 5, &ids, |e| e == 3);
        assert_eq!(w.next, Some((10, 6, 3)));
        w.finish(10, 5, &[], 0);
        w.done[0].store(10, Ordering::Release);
        w.cancel(11);
        w.finish(11, 6, &[4, 3], 0);
        assert_eq!(w.counts, [1, 0, 1, 1, 0]);
        w.prev = Some((11, 7, 3));
        for d in w.done.iter() {
            d.store(11, Ordering::Release);
        }
        w.cancel(12);
        w.finish(12, 7, &[4, 3], 2);
        assert_eq!(w.counts, [2, 1, 2, 1, 0]);
        w.prev = Some((12, 8, 3));
        w.finish(13, 8, &[4, 3], 1);
        assert_eq!(w.counts, [3, 2, 3, 2, 1]);
        w.prev = Some((13, 9, 3));
        w.finish(15, 9, &[3], 0);
        assert_eq!(w.counts, [3, 2, 3, 2, 1]);
    }
}
