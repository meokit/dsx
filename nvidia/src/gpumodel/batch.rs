//! One set of model weights and scratch buffers. Slot zero lives in DLayer.
//! For the attention part of a row, exchange buffer handles, never KV contents.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SparsePhase { Both, Peer, Local }

struct LayerCache {
    peer_window: Option<Buf>,
    window: Buf,
    comp_cache: Option<Buf>,
    idx_cache: Option<Buf>,
    comp_state: Option<(Buf, Buf)>,
    n_comp: usize,
    n_idx: usize,
}

pub(super) struct Slot {
    layers: Vec<LayerCache>,
    mirror_next: Option<usize>,
    remote: bool,
    pub(super) hist: Vec<i64>,
    pub(super) pos: usize,
}

fn ring_copy(next: Option<usize>, pos: usize, window: usize, hd: usize) -> (u64, usize) {
    let row_bytes = hd * 2;
    if next == Some(pos) && pos > 0 {
        (((pos % window) * row_bytes) as u64, row_bytes)
    } else {
        (0, window * row_bytes)
    }
}

#[test]
fn peer_ring_copy_ranges() {
    assert_eq!(ring_copy(None, 60, 128, 512), (0, 131072));
    assert_eq!(ring_copy(Some(60), 60, 128, 512), (61440, 1024));
    assert_eq!(ring_copy(Some(128), 128, 128, 512), (0, 1024));
    assert_eq!(ring_copy(Some(60), 61, 128, 512), (0, 131072));
    assert_eq!(ring_copy(Some(60), 0, 128, 512), (0, 131072));
}

// The last pass must cover the decoder cone, even just past a chunk boundary.
fn chunk_end(start: usize, len: usize, chunk: usize, cone: usize) -> usize {
    let end = (start + chunk).min(len);
    if end < len && len - end < cone {
        len - cone
    } else {
        end
    }
}

impl GpuModel<'_> {
    pub(super) fn reserve_slots(&mut self, slots: usize) -> Result<()> {
        if slots == 1 {
            return Ok(());
        }
        anyhow::ensure!(
            self.lp.is_none() && slots <= crate::handoff::MAXT,
            "batch requires standard model and at most 8 slots"
        );
        let zero = |b: &Buf| self.g.alloc_zeroed(b.bytes);
        let remote_count = match std::env::var("DSX_BATCH_AUX_KV") {
            Ok(v) => v.parse::<usize>()?,
            Err(_) => 0,
        };
        anyhow::ensure!(
            remote_count < slots && (remote_count == 0 || self.tp.is_some()),
            "aux KV requires attention TP and a local slot"
        );
        eprintln!(
            "batch KV: {} main, {} aux, all index keys on main",
            slots - remote_count,
            remote_count
        );
        for id in 1..slots {
            let remote = id >= slots - remote_count;
            let owner = if remote {
                self.tp.as_ref().unwrap().device()
            } else {
                &self.g
            };
            let mut layers = Vec::new();
            for (li, l) in self.layers.iter().enumerate() {
                let mirror = remote && self.batch_sparse && self.batch_stage & 10 == 10
                    && self.m.layers[li].ratio > 0;
                layers.push(LayerCache {
                    peer_window: if mirror { Some(owner.alloc(l.window.bytes)?) } else { None },
                    window: zero(&l.window)?,
                    comp_cache: l
                        .comp_cache
                        .as_ref()
                        .map(|b| {
                            if self.kv_pool {
                                owner.reserve_vm(b.bytes, false)
                            } else {
                                owner.alloc_zeroed(b.bytes)
                            }
                        })
                        .transpose()?,
                    idx_cache: l
                        .idx_cache
                        .as_ref()
                        .map(|b| {
                            if self.kv_pool {
                                self.g.reserve_vm(b.bytes, false)
                            } else {
                                zero(b)
                            }
                        })
                        .transpose()?,
                    comp_state: match &l.comp_state {
                        Some((a, b)) => Some((zero(a)?, zero(b)?)),
                        None => None,
                    },
                    n_comp: 0,
                    n_idx: 0,
                });
            }
            self.slots.push(Slot {
                mirror_next: None,
                layers,
                remote,
                hist: vec![],
                pos: 0,
            });
        }
        if remote_count > 0 {
            self.tp.as_ref().unwrap().device().sync()?;
            self.g.bind();
        }
        Ok(())
    }
    pub(super) fn exchange(&mut self, id: usize) {
        if id == 0 {
            return;
        }
        use std::mem::swap;
        let s = &mut self.slots[id - 1];
        // Prompt, reset, VMM resize and single-slot visits can replace
        // the ring independently of the multi-row decode stream.
        if self.batch_rows.is_empty() { s.mirror_next = None; }
        swap(&mut self.engram_hist, &mut s.hist);
        swap(&mut self.remote_kv, &mut s.remote);
        swap(&mut self.pos, &mut s.pos);
        for (a, b) in self.layers.iter_mut().zip(&mut s.layers) {
            swap(&mut a.window, &mut b.window);
            swap(&mut a.comp_cache, &mut b.comp_cache);
            swap(&mut a.idx_cache, &mut b.idx_cache);
            swap(&mut a.comp_state, &mut b.comp_state);
            swap(&mut a.n_comp, &mut b.n_comp);
            swap(&mut a.n_idx, &mut b.n_idx);
        }
    }
    pub(crate) fn capture_slot(&mut self, id: usize, arena: &mut HostCacheArena) -> Result<HostRewindState> {
        self.exchange(id);
        let result = self.capture_rewind(arena);
        self.exchange(id);
        result
    }
    pub(crate) fn restore_slot(&mut self, id: usize, arena: &HostCacheArena, state: &HostRewindState) -> Result<()> {
        self.exchange(id);
        let result = self.restore_rewind(arena, state);
        self.exchange(id);
        result
    }
    pub(crate) fn reset_slot(&mut self, id: usize) {
        self.exchange(id);
        self.reset();
        self.exchange(id);
    }
    pub(crate) fn batch_prompt(
        &mut self,
        id: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<(usize, Option<Vec<f32>>)> {
        let end = chunk_end(
            start,
            tokens.len(),
            self.pb.as_ref().unwrap().tmax,
            self.cone(),
        );
        self.ensure_kv(id, end)?;
        let pb = self.pb.take().unwrap();
        self.exchange(id);
        if start == 0 {
            self.reset()
        }
        let r = self.prefill_chunk(&pb, &tokens[start..end], end == tokens.len());
        self.exchange(id);
        self.pb = Some(pb);
        Ok((end, r?))
    }
    // At a PP layer boundary all expert slots are frozen. The decode scratch
    // is separate from the live packed residuals. No KV growth, expert DMA,
    // adaptation, or PP remapping is allowed until the pass returns.
    pub(crate) fn pp_token(&mut self, id: usize, token: u32) -> Result<Option<Vec<f32>>> {
        let pos = self.slot_pos(id);
        if !self.kv_pool || self.lp.is_some() || self.tier.is_some() || pos == 0
            || pos >= self.kv_limit[id] || self.tp.is_none()
            || crate::handoff::lookahead::mode() != 0 || self.verify_t != 0
        {
            return Ok(None);
        }
        self.g.sync()?;
        for a in &self.aux { a.g.sync()?; }
        self.g.bind();
        let tp = self.tp.as_mut().unwrap();
        tp.fresh &= tp.mirror_owner == id;
        tp.mirror_owner = id;
        let saved = (self.comp_src, self.idxk_src, self.topk_k, self.cur_visit, self.cur_pass);
        self.exchange(id);
        let result = self.step_inner(token).and_then(|()| {
            self.g.download::<f32>(self.logits.ptr, self.m.cfg.vocab)
        });
        self.exchange(id);
        (self.comp_src, self.idxk_src, self.topk_k, self.cur_visit, self.cur_pass) = saved;
        let logits = result?;
        anyhow::ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite PP interleaved logits");
        Ok(Some(logits))
    }

    pub(crate) fn delta_width(&self) -> usize {
        if (self.kv_pool || (self.slots.is_empty() && self.cake.is_some()))
            && self.worker.is_some() && self.peer_verify_min().is_none()
            && crate::handoff::lookahead::mode() == 0 {
            let limit = if self.cake.is_some() && self.m.cfg.top_k <= 6
                && self.exp0.as_ref().is_some_and(|s| (0..40).all(|l| s.is_t16_layer(l))) {
                crate::handoff::DELTA_ROWS
            } else { crate::handoff::MAXT };
            let limit = limit.min(self.pb.as_ref().map_or(0, |pb| pb.tmax));
            if limit == 0 { return 0; }
            std::env::var("DSX_DELTA_WIDTH").ok().and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(crate::handoff::MAXT).clamp(1, limit)
        } else { 0 }
    }
    // Consecutive rows in one sequence use verify's causal attention and
    // the regular TG expert handoff. No speculative tokens are sampled.
    pub(crate) fn delta_rows(&mut self, id: usize, tokens: &[u32], last: bool) -> Result<Option<Vec<f32>>> {
        anyhow::ensure!(self.batch_rows.is_empty() && tokens.len() <= self.delta_width(), "bad delta");
        self.ensure_kv(id, self.slot_pos(id) + tokens.len())?;
        self.adapt_flush()?;
        let pb = self.pb.take().unwrap();
        self.exchange(id);
        let profile = std::env::var_os("DSX_DELTA_PROFILE").is_some() && self.prof.is_none();
        if profile { self.prof = Some(Default::default()); }
        self.delta_active = true;
        let start = std::time::Instant::now();
        let result = self.causal_rows(&pb, tokens, usize::from(last));
        self.delta_active = false;
        if profile {
            tracing::info!(slot=id, rows=tokens.len(), remote=self.remote_kv,
                us=start.elapsed().as_micros() as u64, seconds=?self.prof.take(), "delta profile");
        }
        self.exchange(id);
        self.pb = Some(pb);
        Ok(result?.pop())
    }

    pub(crate) fn batch_decode(&mut self, ids: &[usize], tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(
            self.batch_rows.is_empty() && ids.len() == tokens.len() && !ids.is_empty(),
            "invalid decode batch"
        );
        for (r, &id) in ids.iter().enumerate() {
            anyhow::ensure!(
                id <= self.slots.len()
                    && !ids[..r].contains(&id)
                    && self.slot_pos(id) < self.max_ctx,
                "invalid or full slot"
            );
        }
        for &id in ids {
            self.ensure_kv(id, self.slot_pos(id) + 1)?;
        }
        let mode=crate::handoff::lookahead::mode();
        let direct=mode>=5 && tokens.len()<=4 && self.peer_verify_min().is_none();
        let adapt = self.adapt > 0 && self.tier.is_none()
            && std::env::var("DSX_BATCH_ADAPT").as_deref() == Ok("1");
        if adapt && mode == 0 && ids.len() == 1 && self.kv_pool {
            let id = ids[0];
            let pos = self.slot_pos(id);
            if (id == 0 || !self.slots[id-1].remote) && pos > 0
                && self.tp.as_ref().is_some_and(|tp| pos < tp.mirror_limit)
            {
                // Multi-row attention reuses TP windows and invalidates fresh.
                // A different local session must also rebuild the mirror.
                let tp = self.tp.as_mut().unwrap();
                tp.fresh &= tp.mirror_owner == id;
                tp.mirror_owner = id;
                self.exchange(id);
                let logits = self.step(tokens[0]);
                self.exchange(id);
                return logits.map(|v| vec![v]);
            }
        }
        if adapt && mode != 6 {
            // Publish completed uploads before enqueue_aux reads the table.
            self.adapt_commit()?;
        }
        if direct {
            // Auditing checks the complete layout; normal decode skips
            // pending keys instead of blocking on unrelated transfers.
            if !adapt || mode == 6 {
                self.adapt_flush()?;
            }
            let xch=self.xch.context("direct prefetch requires handoff")?;
            let retain=xch.retain.get_or_init(crate::handoff::retain::Retain::new);
            retain.prepare(self.exp0.as_ref().unwrap(),self.worker.as_ref().unwrap(),self.arena.unwrap(),self.aux.iter().flat_map(|a| a.exp.loaned_keys().chain(a.exp.pending())))?;
            xch.retaining.store(true,std::sync::atomic::Ordering::Release);
        }
        self.batch_rows.extend_from_slice(ids);
        let pb = self.pb.take().unwrap();
        let r = self.verify(&pb, tokens);
        self.pb = Some(pb);
        self.batch_rows.clear();
        for &id in ids.iter().filter(|&&id| id != 0) {
            let slot = &mut self.slots[id - 1];
            slot.mirror_next = (r.is_ok() && self.batch_sparse && self.batch_stage & 10 == 10)
                .then_some(slot.pos);
        }
        if direct {
            let xch=self.xch.unwrap();
            xch.retaining.store(false,std::sync::atomic::Ordering::Release);
            if r.is_ok(){
                xch.retain.get().unwrap().commit(&self.g,self.exp0.as_mut().unwrap(),xch,self.worker.as_ref().unwrap(),tokens.len(),mode)?;
                if mode==6 {
                    let mut seen=vec![false;15360];
                    for store in self.exp0.iter().chain(self.aux.iter().map(|a| &a.exp)) {
                        for (l,e) in store.residents().chain(store.loaned_keys()){
                            anyhow::ensure!(!std::mem::replace(&mut seen[l*384+e],true),"duplicate expert {l}/{e}");
                        }
                    }
                    for (i,oc) in self.worker.as_ref().unwrap().on_cpu.iter().enumerate(){
                        anyhow::ensure!(oc.load(std::sync::atomic::Ordering::Acquire)!=self.resident(i/384,i%384),"inconsistent route {i}");
                    }
                }
            }
        }
        if adapt && r.is_ok() {
            self.after_pass(1)?;
        }
        r
    }
    pub(crate) fn slot_pos(&self, id: usize) -> usize {
        if id == 0 {
            self.pos
        } else {
            self.slots[id - 1].pos
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vm_group_rounding() {
        for ratio in [1, 2] {
            for width in [128, 512] {
                for pos in [0usize, 1, 2, 8191, 8192, 8193, 65537, 511999, 512000] {
                    let end = pos.next_multiple_of(8192usize).min(512000);
                    let bytes = mapped_need(end, ratio, width);
                    assert!(bytes >= pos / ratio * width * 2);
                    assert_eq!(bytes % PAGE, 0);
                    assert!(bytes <= mapped_need(512000, ratio, width));
                }
            }
        }
        assert_eq!(mapped_need(8192, 1, 512), PAGE);
        assert_eq!(mapped_need(8193, 1, 512), 2 * PAGE);
    }
    #[test]
    fn batch_prompt_tail() {
        for chunk in [2432, 4096, 7424] {
            for len in [
                1,
                2431,
                2432,
                2433,
                chunk,
                chunk + 1,
                chunk + 2431,
                chunk * 2,
                512000,
            ] {
                let mut start = 0;
                loop {
                    let end = chunk_end(start, len, chunk, 2432);
                    assert!(end > start && end <= len && end - start <= chunk);
                    if end == len {
                        assert!(end - start >= len.min(2432));
                        break;
                    }
                    start = end;
                }
            }
        }
    }
}

impl GpuModel<'_> {
    // All ring scatters and index selections have completed in stream order.
    // Each device computes only its rows and writes disjoint output slices.
    fn batch_ptrs(&self, id: usize, li: usize, k: usize) -> (u64, u64, bool) {
        if id == 0 {
            return (
                self.layers[li].window.ptr,
                if k > 0 {
                    self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr
                } else {
                    0
                },
                false,
            );
        }
        let slot = &self.slots[id - 1];
        (
            slot.layers[li].window.ptr,
            if k > 0 {
                slot.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr
            } else {
                0
            },
            slot.remote && k > 0,
        )
    }
    pub(super) fn batch_merge_enabled(&self) -> bool {
        self.cake.is_none() && matches!(self.batch_merge, 1 | 2) && self.batch_sparse && self.batch_rows.len() == 4
            && self.cur_lora.is_none() && self.m.cfg.rope_dim % 2 == 0
    }

    pub(super) fn batch_oa_target(&self) -> Option<u64> {
        if self.batch_merge == 2 && self.batch_oa4 && self.batch_merge_enabled() {
            self.tp.as_ref()?.batch_oa_input()
        } else { None }
    }

    pub(super) fn peer_rows(&self) -> i32 {
        self.batch_rows.iter().enumerate().fold(0, |mask, (i, &id)| {
            if id != 0 && self.slots[id - 1].remote { mask | (1 << i) } else { mask }
        })
    }

    pub(super) fn multi_sparse(&self, li: usize, q: u64, wi: u64, ci: u64, out: u64, early: Option<u64>, phase: SparsePhase) -> Result<()> {
        use Arg::{F, I, P};
        let c = &self.m.cfg;
        let n = self.batch_rows.len();
        let k = if self.m.layers[li].ratio > 0 {
            c.idx_topk
        } else {
            0
        };
        let splits = (c.window + k).div_ceil(32);
        anyhow::ensure!(
            n <= 8 && splits <= ATTN_SPLITS && c.head_dim == 512 && c.n_heads == 64,
            "unsupported batch dimensions"
        );
        let mut ptrs = [0u64; 16];
        let mut remote = 0i32;
        for (row, &id) in self.batch_rows.iter().enumerate() {
            let (win, comp, peer) = self.batch_ptrs(id, li, k);
            ptrs[row] = win;
            ptrs[8 + row] = comp;
            if peer {
                remote |= 1 << row;
            }
        }
        let launch = |g: &Gpu,
                      kernels: &HashMap<&'static str, Kernel>,
                      part: u64,
                      mask: i32,
                      q: u64,
                      ptrs: [u64; 16],
                      wi: u64,
                      ci: u64|
         -> Result<()> {
            if mask == 0 {
                return Ok(());
            }
            // The latest index source determines the valid prefix even on
            // layers reusing its list. Preserve K as the padded row pitch.
            let splits = if self.batch_prefix & 1 != 0 && k > 0 && self.lp.is_none() {
                let ratio = c.index_sources.iter().copied().filter(|&l| l <= li).max()
                    .map(|l| self.m.layers[l].ratio).unwrap_or(0);
                let visible = self.batch_rows.iter().enumerate()
                    .filter(|(row, _)| mask & (1 << row) != 0)
                    .map(|(_, &id)| (self.slot_pos(id) + 1).checked_div(ratio).unwrap_or(k))
                    .max().unwrap_or(k).min(k);
                (c.window + visible).div_ceil(32).max(1)
            } else { splits };
            if let Some(cake) = &self.cake {
                let scratch = if g.ordinal == self.g.ordinal { &self.attn_part } else { &self.tp.as_ref().unwrap().part };
                let visible = k.min((splits * 32).saturating_sub(c.window));
                for row in 0..n {
                    if mask & (1 << row) == 0 { continue; }
                    let offset = (row * 64 * 512 * 4) as u64;
                    cake.decode(g, q+offset, ptrs[row], wi+(row*c.window*4) as u64,
                        c.window, ptrs[8+row], ci+(row*k*4) as u64, visible, k,
                        self.layers[li].sinks.ptr, out+offset, 1, scratch, 64)?;
                }
                return Ok(());
            }
            let mut args = Vec::with_capacity(26);
            args.extend([
                P(q),
                P(wi),
                I(c.window as i32),
                P(ci),
                I(k as i32),
                P(part),
                I(64),
                I(512),
                F(1. / 512f32.sqrt()),
                I(mask),
                I(self.batch_skip_empty as i32),
            ]);
            args.extend(ptrs.into_iter().map(P));
            g.launch(
                kernels["sparse_batch_tile"],
                (n as u32, 4, splits as u32),
                256,
                0,
                &args,
            )?;
            if self.batch_merge_enabled() {
                let freq = if k > 0 { &self.freqs.1 } else { &self.freqs.0 };
                let pos = |row: usize| I(self.slot_pos(self.batch_rows[row]) as i32);
                return g.launch(
                    kernels["sparse_batch_merge_rf"], (4, 64, 1), 256, 0,
                    &[P(part), I(splits as i32), P(self.layers[li].sinks.ptr), P(out),
                      P(self.batch_oa_target().unwrap_or(out)), P(freq.ptr), I(c.rope_dim as i32),
                      I(mask), pos(0), pos(1), pos(2), pos(3)],
                );
            }
            g.launch(
                kernels["sparse_batch_merge"],
                (n as u32, 64, 1),
                256,
                0,
                &[
                    P(part),
                    I(splits as i32),
                    P(self.layers[li].sinks.ptr),
                    P(out),
                    I(64),
                    I(512),
                    I(mask),
                ],
            )
        };
        let peer = self.tp.as_ref().filter(|_| remote != 0);
        if let Some(tp) = peer.filter(|_| phase != SparsePhase::Local) {
            tp.fork(&self.g)?;
            let mut stage = self.batch_stage;
            if stage & 10 == 10 {
                // The fork orders these copies after ring_scatter. Use a
                // persistent destination per slot, independent of batch order.
                for (row, &id) in self.batch_rows.iter().enumerate() {
                    if remote & (1 << row) == 0 { continue; }
                    let slot = &self.slots[id - 1];
                    let ring = slot.layers[li].peer_window.as_ref().context("missing peer ring")?;
                    let (off, bytes) = ring_copy(slot.mirror_next, slot.pos, c.window, if self.cake.is_some() { cake::MAIN / 2 } else { c.head_dim });
                    tp.device().dtod(ring.ptr + off, ptrs[row] + off, bytes)?;
                    ptrs[row] = ring.ptr;
                }
                stage &= !2;
            }
            // The non-incremental TP mirror has a BF16-sized source range.
            if self.cake.is_some() { stage &= !2; }
            if early.is_some() { stage &= !1; }
            let (peer_q, peer_ptrs) = tp.stage_batch(stage, early.unwrap_or(q), ptrs, remote, n)?;
            let (peer_wi, peer_ci) = tp.stage_indices(self.batch_stage, wi, ci, n, c.window, k)?;
            launch(
                tp.device(),
                &tp.k,
                tp.part.ptr,
                remote,
                peer_q,
                peer_ptrs,
                peer_wi,
                peer_ci,
            )?;
        }
        if phase == SparsePhase::Peer {
            self.g.bind();
            return Ok(());
        }
        launch(
            &self.g,
            &self.k,
            self.attn_part.ptr,
            ((1 << n) - 1) ^ remote,
            q,
            ptrs,
            wi,
            ci,
        )?;
        if let Some(tp) = peer {
            tp.join(&self.g)?;
        }
        Ok(())
    }
}

use crate::gpu::vmm::PAGE;

fn mapped_need(pos: usize, ratio: usize, width: usize) -> usize {
    (pos / ratio * width * 2).next_multiple_of(PAGE)
}
impl GpuModel<'_> {
    pub(super) fn check_pool(&self) -> Result<()> {
        anyhow::ensure!(
            self.worker.is_some()
                && self.exp0.as_ref().is_some_and(|s| s.can_lend())
                && self.aux.len() == 1
                && self.aux[0].exp.can_lend(),
            "VMM requires two adaptive fast stores with staging"
        );
        let demand = self.pool_demand();
        let cap = [
            self.exp0.as_ref().unwrap().capacity(),
            self.aux[0].exp.capacity(),
        ];
        eprintln!("vmm: pool={cap:?} max_combined={demand:?} pp={:?} page={PAGE}",self.pp_pages());
        anyhow::ensure!(
            cap[0] >= demand[0] && cap[1] >= demand[1],
            "cannot guarantee full context for all slots"
        );
        Ok(())
    }
    pub(super) fn pool_demand(&self) -> [usize; 2] {
        let remote = self.slots.iter().filter(|s| s.remote).count();
        let n = self.slots.len() + 1;
        let mut demand = self.pp_pages();
        if !self.kv_pool { return demand; }
        for l in &self.layers {
            if let (Some(k), Some(i)) = (&l.comp_cache, &l.idx_cache) {
                let bytes = k.bytes.next_multiple_of(PAGE);
                demand[0] += bytes * (n - remote) + i.bytes.next_multiple_of(PAGE) * n;
                demand[1] += bytes * remote;
            }
        }
        demand
    }
    pub(super) fn ensure_kv(&mut self, id: usize, end: usize) -> Result<()> {
        if !self.kv_pool || end <= self.kv_limit[id] {
            return Ok(());
        }
        let limit = end.next_multiple_of(8192).min(self.max_ctx);
        anyhow::ensure!(end <= limit, "context full");
        // A partially mapped slot must still be reclaimed by finish().
        if let Err(err) = self.resize_kv(id, limit) {
            self.kv_limit[id] = 1;
            return Err(err);
        }
        self.kv_limit[id] = limit;
        Ok(())
    }
    pub(crate) fn release_kv(&mut self, id: usize) -> Result<()> {
        if !self.kv_pool || self.kv_limit[id] == 0 {
            return Ok(());
        }
        self.resize_kv(id, 0)?;
        self.kv_limit[id] = 0;
        self.reset_slot(id);
        Ok(())
    }
    fn resize_kv(&mut self, id: usize, end: usize) -> Result<()> {
        let start = std::time::Instant::now();
        self.adapt_flush()?;
        self.g.sync()?;
        self.tp.as_ref().unwrap().device().sync()?;
        self.aux[0].g.sync()?;
        self.aux[0].g.side_sync()?;
        self.g.side_sync()?;
        self.exchange(id);
        let result = self.resize_live(end);
        self.exchange(id);
        self.g.bind();
        result?;
        eprintln!(
            "vmm: slot={id} limit={end} main={} aux={} us={}",
            self.exp0.as_ref().unwrap().residents().count(),
            self.aux[0].exp.residents().count(),
            start.elapsed().as_micros()
        );
        Ok(())
    }
    fn resize_live(&mut self, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let cpu = &self.worker.as_ref().unwrap().on_cpu;
        let main = self.exp0.as_mut().unwrap();
        let aux = &mut self.aux[0];
        for &li in &c.kv_sources {
            let l = &mut self.layers[li];
            let ratio = self.m.layers[li].ratio;
            let k = l.comp_cache.as_mut().unwrap();
            let i = l.idx_cache.as_mut().unwrap();
            let (g, s) = if self.remote_kv {
                (&aux.g, &mut aux.exp)
            } else {
                (&self.g, &mut *main)
            };
            if end == 0 {
                s.take_back(k, 0)?;
                main.take_back(i, 0)?;
            } else {
                s.lend(g, k, mapped_need(end, ratio, if self.cake.is_some() { cake::EXTRA / 2 } else { c.head_dim }), cpu)?;
                main.lend(&self.g, i, mapped_need(end, ratio, c.idx_dim), cpu)?;
            }
        }
        if end == 0 {
            main.refill(&self.g, self.m, self.arena, cpu)?;
            aux.exp.refill(&aux.g, self.m, self.arena, cpu)?;
        }
        Ok(())
    }
}

impl GpuModel<'_> {
    // A verify undo record and compact index mirrors belong to one slot
    // until keep() commits the accepted prefix. Never reuse them across owners.
    pub(crate) fn visit_verify<T>(&mut self, id: usize, rows: usize,
        run: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.ensure_kv(id, self.slot_pos(id) + rows)?;
        self.exchange(id);
        self.invalidate_index();
        if let Some(tp) = &mut self.tp { tp.invalidate_mirror(); }
        let result = run(self);
        self.invalidate_index();
        if let Some(tp) = &mut self.tp { tp.invalidate_mirror(); }
        self.exchange(id);
        result
    }
}

impl GpuModel<'_> {
    pub(crate) fn supports_pairs(&self, count: usize) -> bool {
        (2..=crate::handoff::MAXT/2).contains(&count) && self.cake.is_some()
            && self.kv_pool && self.batch_sparse && self.lp.is_none()
            && self.peer_verify_min().is_none() && self.pb.as_ref().is_some_and(|p| p.phase_pool && p.tmax >= 2*count)
    }

    pub(crate) fn verify_pairs(&mut self, mask: &[bool], ids: &[usize], tokens: &[u32], greedy: bool) -> Result<(Vec<Vec<f32>>,Vec<u32>)> {
        anyhow::ensure!(self.supports_pairs(ids.len()) && mask.len()==ids.len() && tokens.len()==ids.len()+mask.iter().filter(|&&v|v).count()
            && self.batch_rows.is_empty(), "invalid DSpark pairs");
        let layers = self.layers.len();
        let hd = self.m.cfg.head_dim;
        let w = self.m.cfg.window;
        let slot = self.ring_bytes()/w;
        let stride = (crate::handoff::MAXT-1)*slot;
        if self.vrows.is_none() {
            self.vrows = Some(self.g.alloc(layers*2*crate::handoff::MAXT*hd*4)?);
        }
        let mut spans = Vec::with_capacity(ids.len());
        let mut base=0;
        for (j,&id) in ids.iter().enumerate() {
            let pos = self.slot_pos(id);
            let len=1+usize::from(mask[j]);
            anyhow::ensure!(pos+len <= self.max_ctx && !ids[..j].contains(&id), "invalid pair slot");
            self.ensure_kv(id,pos+len)?;
            spans.push(super::packed::Span { id, pos, base, len, last:true });
            base+=len;
            if len==1 { continue; }
            while j >= self.pair_undo.len() {
                self.pair_undo.push(VerifyUndo { rings:self.g.alloc(stride*layers)?,
                    counters:Vec::with_capacity(layers), engram_len:0 });
            }
            self.exchange(id);
            let snap = &mut self.pair_undo[j];
            snap.engram_len = self.engram_hist.len();
            snap.counters.clear();
            let saved = self.layers.iter().enumerate().try_for_each(|(li,l)| {
                snap.counters.push((l.n_comp,l.n_idx));
                self.g.dtod(snap.rings.ptr+(li*stride) as u64,l.window.ptr+(((pos+1)%w)*slot) as u64,slot)
            });
            self.exchange(id);
            saved?;
        }
        self.adapt_commit()?;
        self.batch_rows.extend(spans.iter().flat_map(|s| std::iter::repeat_n(s.id,s.len)));
        let pb = self.pb.take().unwrap();
        self.defer_logits = greedy;
        let result = self.causal_spans(&pb,tokens,tokens.len(),&spans).and_then(|rows| {
            let picks = if greedy { self.verify_picks(&pb,tokens.len(),None,0)? } else { Vec::new() };
            Ok((rows,picks))
        });
        self.defer_logits = false;
        self.pb = Some(pb);
        self.batch_rows.clear();
        self.invalidate_index();
        if let Some(tp) = &mut self.tp { tp.invalidate_mirror(); }
        result
    }

    pub(crate) fn keep_pair(&mut self, id: usize, j: usize, base: usize, used: usize) -> Result<()> {
        self.exchange(id);
        let after = self.layers.iter().map(|l| (l.n_comp,l.n_idx)).collect();
        let result = self.keep_rows(self.pos-2,2,after,used,Some((j,base)));
        self.exchange(id);
        result
    }
}
