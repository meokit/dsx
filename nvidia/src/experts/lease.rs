//! Lending the cold end of a rank-ordered store. No in-flight swaps are
//! allowed. Addresses in retained entries and the base pointer never change.
use super::*;
use crate::gpu::vmm::PAGE;
use std::sync::atomic::{AtomicBool, Ordering};
type Key = (usize, usize);
pub(super) struct Lease {
    order: Vec<(Key, Slot, usize)>,
    live: usize,
}
impl Lease {
    pub(super) fn new(slots: &HashMap<Key, Slot>, ptr: u64, total: usize) -> Self {
        let mut v: Vec<_> = slots.iter().map(|(&k, &s)| (k, s, total)).collect();
        v.sort_unstable_by_key(|(_, s, _)| s.gate);
        for i in 1..v.len() {
            v[i - 1].2 = (v[i].1.gate - ptr) as usize;
        }
        Self {
            live: v.len(),
            order: v,
        }
    }
}
impl GpuExperts {
    // Entries wholly below the maximum KV loan never need host copies.
    pub(crate) fn fixed_keys(&self, demand: usize) -> impl Iterator<Item = Key> + '_ {
        let fixed = self.capacity().saturating_sub(demand);
        self.lease
            .iter()
            .flat_map(|l| l.order.iter())
            .take_while(move |(_, _, end)| *end <= fixed)
            .map(|(k, _, _)| *k)
    }
    pub(crate) fn capacity(&self) -> usize {
        self.buf.bytes.next_multiple_of(PAGE)
    }
    pub(crate) fn lend(
        &mut self,
        g: &Gpu,
        b: &mut Buf,
        need: usize,
        cpu: &[AtomicBool],
    ) -> Result<()> {
        let take = need.saturating_sub(b.mapped());
        if take == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            self.pending().next().is_none() && self.buf.mapped() >= take,
            "expert pool busy or exhausted"
        );
        let limit = self.buf.mapped() - take;
        loop {
            let lease = self.lease.as_mut().unwrap();
            if lease.live == 0 || lease.order[lease.live - 1].2 <= limit {
                break;
            }
            let ((l, e), s, _) = lease.order[lease.live - 1];
            anyhow::ensure!(
                self.slots.get(&(l, e)).is_some_and(|v| v.gate == s.gate),
                "expert layout changed during lease"
            );
            lease.live -= 1;
            self.slots.remove(&(l, e));
            self.write_entry(g, l, e, None)?;
            cpu[l * self.n_experts + e].store(true, Ordering::Release);
        }
        g.sync()?;
        let start = b.mapped();
        while b.mapped() < need {
            self.buf.transfer_tail(b)?;
        }
        g.memset(b.ptr + start as u64, take)?;
        g.sync()
    }
    pub(crate) fn take_back(&mut self, b: &mut Buf, limit: usize) -> Result<()> {
        while b.mapped() > limit {
            b.transfer_tail(&mut self.buf)?;
        }
        Ok(())
    }
    pub(crate) fn refill(
        &mut self,
        g: &Gpu,
        m: &Model,
        arena: Option<&Arena>,
        cpu: &[AtomicBool],
    ) -> Result<()> {
        self.refill_slice(g, m, arena, cpu, usize::MAX).map(|_| ())
    }

    // Yield only after every published expert is visible to decode.
    pub(crate) fn refill_slice(
        &mut self, g: &Gpu, m: &Model, arena: Option<&Arena>,
        cpu: &[AtomicBool], budget: usize,
    ) -> Result<bool> {
        let sw = self.swap.as_ref().unwrap();
        anyhow::ensure!(sw.pending.is_empty(), "cannot refill during swap");
        let stage = sw.stage[0].0.ptr;
        let mut count = 0;
        loop {
            let lease = self.lease.as_ref().unwrap();
            let Some(&((l, e), s, end)) = lease.order.get(lease.live) else {
                break;
            };
            if end > self.buf.mapped() {
                break;
            }
            let x = &m.layers[l].experts[e];
            let raw = arena
                .and_then(|a| a.get(l, e))
                .unwrap_or_else(|| [x.gate.bytes(), x.up.bytes(), x.down.bytes()]);
            for (src, t, dst, r, k) in [
                (raw[0], s.gu, s.gate, self.inter, self.dim),
                (raw[1], s.gu, s.up, self.inter, self.dim),
                (raw[2], s.dn, s.down, self.dim, self.inter),
            ] {
                g.htod_sync(stage, src)?;
                repack(g, t, stage, dst, r, k)?;
            }
            self.write_entry(g, l, e, Some(&s))?;
            self.slots.insert((l, e), s);
            self.lease.as_mut().unwrap().live += 1;
            cpu[l * self.n_experts + e].store(false, Ordering::Release);
            count += 1;
            if count == budget {
                g.sync()?;
                return Ok(true);
            }
            if count % 512 == 0 {
                g.sync()?;
            }
        }
        g.sync()?;
        Ok(false)
    }
    pub(crate) fn can_lend(&self) -> bool {
        self.lease.is_some()
            && self.fast.is_some()
            && self.swap.as_ref().is_some_and(|s| !s.stage.is_empty())
    }
}

impl GpuExperts {
    pub(crate) fn loaned_keys(&self) -> impl Iterator<Item = Key> + '_ {
        self.lease
            .iter()
            .flat_map(|lease| lease.order[lease.live..].iter().map(|v| v.0))
    }

    // Same physical slot, new identity. A KV/PP loan must restore the new
    // identity too, including when its pages are returned much later.
    pub(crate) fn commit_direct(
        &mut self,
        g: &Gpu,
        l: usize,
        old: usize,
        new: usize,
        publish: bool,
    ) -> Result<()> {
        let from = (l, old);
        let to = (l, new);
        anyhow::ensure!(!self.slots.contains_key(&to) && !self.is_pending(l, new));
        let slot = *self
            .slots
            .get(&from)
            .ok_or_else(|| anyhow::anyhow!("lost direct victim"))?;
        self.rekey_lease(slot.gate, from, to)?;
        if publish {
            self.write_entry(g, l, new, Some(&slot))?;
        }
        self.slots.remove(&from);
        self.slots.insert(to, slot);
        Ok(())
    }

    // No loan can begin while a swap is pending. Keep the refill identity
    // tied to the physical slot, even for cross-layer replacements.
    pub(super) fn rekey_lease(&mut self, gate: u64, from: Key, to: Key) -> Result<()> {
        if let Some(lease) = self.lease.as_mut() {
            lease.rekey(gate, from, to)?;
        }
        Ok(())
    }
}

impl Lease {
    fn rekey(&mut self, gate: u64, from: Key, to: Key) -> Result<()> {
        let i = self.order[..self.live]
            .binary_search_by_key(&gate, |x| x.1.gate)
            .map_err(|_| anyhow::anyhow!("missing live lease slot"))?;
        anyhow::ensure!(self.order[i].0 == from, "stale lease identity");
        self.order[i].0 = to;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_layer_swap_preserves_refill_geometry() {
        let slot = |gate| Slot {
            gate,
            up: gate + 8,
            down: gate + 16,
            gu: GType::Q8_0,
            dn: GType::Q8_0,
        };
        let slots = HashMap::from([((4, 1), slot(128)), ((7, 3), slot(160))]);
        let mut lease = Lease::new(&slots, 128, 64);
        lease.live = 1;
        assert!(lease.rekey(160, (7, 3), (5, 9)).is_err());
        assert!(lease.rekey(128, (4, 2), (5, 9)).is_err());
        lease.rekey(128, (4, 1), (5, 9)).unwrap();
        assert_eq!(lease.order[0].0, (5, 9));
        assert_eq!(lease.order[0].1.gate, 128);
        assert_eq!(lease.order[0].2, 32);
        assert_eq!(lease.order[1].0, (7, 3));
        assert_eq!(lease.order[1].2, 64);
    }
}
