// Immutable overflow pack. Let Linux reclaim clean file pages under pressure.
// The LRU targets a working set, not a reservation or an RSS limit.
use super::*;
use std::collections::BTreeSet;
#[derive(Default, Clone, Copy)]
struct Entry {
    start: usize,
    bytes: usize,
    stamp: u64,
}
pub(super) struct Cache<'a> {
    map: &'a memmap2::Mmap,
    entries: Vec<Entry>,
    order: BTreeSet<(u64, usize)>,
    target: usize,
    used: usize,
    clock: u64,
    faults: u64,
    aged: u64,
    errors: u64,
}
impl<'a> Cache<'a> {
    pub(super) fn new(
        map: &'a memmap2::Mmap,
        bank: &[Option<ExpertW<'_>>],
        mib: usize,
    ) -> Result<Self> {
        let mut entries = vec![Entry::default(); bank.len()];
        let mut start = 65536;
        for (slot, exp) in entries.iter_mut().zip(bank) {
            if let Some(exp) = exp {
                let bytes = exp.gate.len() + exp.up.len() + exp.down.len();
                *slot = Entry {
                    start,
                    bytes,
                    stamp: 0,
                };
                start += bytes;
            }
        }
        ensure!(start == map.len() && mib > 0);
        Ok(Self {
            map,
            entries,
            order: BTreeSet::new(),
            target: mib.saturating_mul(1 << 20),
            used: 0,
            clock: 0,
            faults: 0,
            aged: 0,
            errors: 0,
        })
    }
    fn touch(&mut self, id: usize) -> bool {
        let e = &mut self.entries[id];
        if e.bytes == 0 {
            return false;
        }
        let fresh = e.stamp == 0;
        if fresh {
            self.used += e.bytes;
            self.faults += 1;
        } else {
            self.order.remove(&(e.stamp, id));
        }
        self.clock += 1;
        e.stamp = self.clock;
        self.order.insert((e.stamp, id));
        fresh
    }
    pub(super) fn warm(&mut self, path: &std::path::Path) -> Result<()> {
        let ids: Vec<usize> = serde_json::from_slice(&std::fs::read(path)?)?;
        let mut sum = 0u64;
        let mut chosen = Vec::new();
        for id in ids {
            ensure!(id < self.entries.len());
            let e = self.entries[id];
            if e.bytes == 0 || e.stamp != 0 || self.used + e.bytes > self.target {
                continue;
            }
            self.touch(id);
            chosen.push(id);
            sum += self.map[e.start..e.start + e.bytes]
                .iter()
                .step_by(4096)
                .map(|&x| x as u64)
                .sum::<u64>();
        }
        // First entry in the ranking should leave the LRU last.
        for id in chosen.into_iter().rev() {
            self.touch(id);
        }
        self.faults = 0;
        eprintln!("cache warm={} touch={sum}", self.order.len());
        Ok(())
    }
    pub(super) fn access(&mut self, ids: &[usize]) {
        for &id in ids {
            self.touch(id);
        }
        while self.used > self.target {
            let Some(&(stamp, id)) = self.order.first() else {
                break;
            };
            if ids.contains(&id) {
                break;
            }
            self.order.remove(&(stamp, id));
            let e = &mut self.entries[id];
            e.stamp = 0;
            self.used -= e.bytes;
            self.aged += 1;
            #[cfg(target_os = "linux")]
            {
                // MADV_COLD ages only whole, non-shared boundary pages. It
                // neither changes the immutable file nor invalidates slices.
                unsafe extern "C" {
                    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                }
                let start = e.start.next_multiple_of(4096);
                let end = (e.start + e.bytes) & !4095;
                if end > start
                    && unsafe {
                        madvise(
                            self.map.as_ptr().add(start).cast_mut().cast(),
                            end - start,
                            20,
                        )
                    } != 0
                {
                    self.errors += 1;
                }
            }
        }
    }
    pub(super) fn report(&self) {
        eprintln!(
            "cache: active={} MiB={} touches={} admits={} aged={} errors={}",
            self.order.len(),
            self.used >> 20,
            self.clock,
            self.faults,
            self.aged,
            self.errors
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_and_inflight_stay_hot() {
        let size = 65536 + 3 * 16384;
        let mut buf = memmap2::MmapMut::map_anon(size).unwrap();
        buf.fill(17);
        let map = buf.make_read_only().unwrap();
        let mut cache = Cache {
            map: &map,
            entries: (0..3)
                .map(|i| Entry {
                    start: 65536 + i * 16384,
                    bytes: 16384,
                    stamp: 0,
                })
                .collect(),
            order: BTreeSet::new(),
            target: 32768,
            used: 0,
            clock: 0,
            faults: 0,
            aged: 0,
            errors: 0,
        };
        cache.entries.push(Entry::default());
        cache.access(&[0, 1, 3]);
        cache.access(&[0, 2]);
        assert_eq!(cache.entries[1].stamp, 0);
        assert_eq!((cache.faults, cache.aged, cache.used), (3, 1, 32768));
        cache.access(&[0, 1, 2]);
        assert_eq!(cache.order.len(), 3);
        cache.access(&[1]);
        assert_eq!(cache.order.len(), 2);
        assert_eq!(cache.entries[0].stamp, 0);
        assert_eq!(cache.entries[3].stamp, 0);
        assert_eq!((cache.faults, cache.aged), (4, 2));
        assert!(map.iter().all(|&x| x == 17));
    }
}
