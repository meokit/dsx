//! A PP pass shares the expert stream across prompts. Compaction moves
//! residuals, but all metadata uses the original offsets. Replay clips
//! local-window indices once before the first decoder layer.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Span {
    pub id: usize,
    pub pos: usize,
    pub base: usize,
    pub len: usize,
    pub last: bool,
}
impl Span {
    // Return the un-compacted offset of the first replay query.
    // A short continuation must still be able to read its previous ring.
    pub(super) fn replay_base(self, window: usize) -> Option<usize> {
        (self.last && self.len >= window).then(|| self.base + self.len - window)
    }

    pub fn live(self, limit: usize) -> usize {
        if self.last {
            self.len.min(limit)
        } else {
            0
        }
    }
}

// When all prompts fit together, include the decoder. Otherwise fill an
// encoder pass first, keeping a complete decoder cone for each final pass.
fn plan(left: &[usize], cap: usize, cone: usize) -> Vec<usize> {
    let mut take = vec![0; left.len()];
    let mut budget = cap;
    if left.iter().sum::<usize>() > cap {
        // Water-fill the encoder rows. Short prefixes give their leftover
        // budget to longer streams. Avoid splitting a joint final pass.
        let mut order: Vec<_> = (0..left.len()).collect();
        order.sort_by_key(|&i| left[i]);
        // Do not hold a ready tail behind hundreds of thousands of
        // unrelated input tokens. Complete it alongside the next slice.
        let skewed = left.iter().any(|&l| l > cap) && left.iter().any(|&l| l > 0 && l <= cone);
        if skewed {
            for &i in &order {
                if left[i] <= cone && left[i] <= budget {
                    take[i] = left[i];
                    budget -= take[i];
                }
            }
        }
        for (j, i) in order.into_iter().enumerate() {
            if take[i] != 0 {
                continue;
            }
            take[i] = budget
                .div_ceil(left.len() - j)
                .min(left[i].saturating_sub(cone));
            budget -= take[i];
        }
        if left.iter().map(|&l| l.min(cone)).sum::<usize>() <= cap {
            return take;
        }
    }
    for (n, &l) in take.iter_mut().zip(left) {
        if l - *n <= budget {
            budget -= l - *n;
            *n = l;
        }
    }
    take
}

// Two native BF16 tiles fit in h. The tail scratch holds the other
// residuals, a set of HC coefficients per extra tile and the raw input.
pub(super) fn native_stride(tiles: usize, hc: usize, dim: usize) -> usize {
    debug_assert!((2..=3).contains(&tiles));
    (tiles - 2) * hc * dim * 2 + (tiles - 1) * 24 * 4 + dim * 4
}

// Reserve a decoder cone per request. A short tail must be serviced
// immediately rather than getting zero rows in every grouped pass.
fn encoder_tiles(
    left: &[usize],
    cone: usize,
    requested: usize,
    cap: usize,
    scratch: usize,
    hc: usize,
    dim: usize,
    native: bool,
) -> (usize, usize) {
    for k in (2..=requested.min(3)).rev() {
        if left.iter().any(|&n| n < cone + k) {
            continue;
        }
        // In native mode h fits two BF16 tiles. The tail mask buffer
        // holds a possible third, extra mixes and a raw embedding.
        let stride = if native {
            native_stride(k, hc, dim)
        } else {
            (k - 1) * (hc * dim * 2 + 24 * 4)
        };
        let limit = cap.min(scratch / stride) / 256 * 256;
        let avail = left.iter().map(|&n| (n - cone) / k).sum::<usize>();
        if limit >= 512 && avail >= limit {
            return (k, limit);
        }
    }
    (1, cap)
}

impl GpuModel<'_> {
    pub(crate) fn single_pool_active(&self) -> bool {
        self.slots.is_empty() && self.pb.as_ref().is_some_and(|p| p.phase_pool)
    }

    pub(crate) fn grouped_single(&mut self, prompt: &[u32], start: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(self.single_pool_active() && start == self.pos && start < prompt.len()
            && prompt.len() <= self.max_ctx, "invalid single prefill span");
        self.switch_pp(true)?;
        let result = (|| {
            let mut pos = start;
            loop {
                let mut rows = self.packed_prompt(&[(0, prompt, pos)], None)?;
                let (_, end, logits) = rows.pop().context("empty single PP pass")?;
                anyhow::ensure!(end > pos && end == self.pos && end <= prompt.len(), "invalid single PP progress");
                tracing::info!(rows=end-pos, end, "single PP pass");
                if end == prompt.len() { return logits.context("missing final logits"); }
                pos = end;
            }
        })();
        self.switch_pp(false)?;
        result
    }

    pub(crate) fn packed_prompt(
        &mut self,
        req: &[(usize, &[u32], usize)],
        interleave: Option<&mut dyn FnMut(&mut Self) -> Result<()>>,
    ) -> Result<Vec<(usize, usize, Option<Vec<f32>>)>> {
        // Only group equal, non-final encoder tiles. Reserve every decoder
        // cone and keep images, loop adapters and speculative passes unchanged.
        let pb = self.pb.as_ref().unwrap();
        let c = &self.m.cfg;
        let left: Vec<_> = req.iter().map(|&(_, p, s)| p.len() - s).collect();
        let requested = std::env::var("DSX_PP_TILES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 3);
        let native = std::env::var("DSX_PP_HC_BF16").as_deref() == Ok("1")
            && !c.engram_layers.contains(&0)
            && c.hc == 4;
        let (count, cap) = if requested > 1
            && self.lp.is_none()
            && self.images.is_empty()
            && self.verify_t == 0
            && self.batch_rows.is_empty()
            && (self.kv_pool || (self.slots.is_empty() && pb.phase_pool))
            && c.engram_layers.iter().all(|&li| li <= c.cand_layer)
        {
            encoder_tiles(
                &left,
                self.cone(),
                requested,
                pb.tmax,
                pb.keep_tail.bytes,
                c.hc,
                c.dim,
                native,
            )
        } else {
            (1, pb.tmax)
        };
        if (count == 1 && req.len() == 1 && interleave.is_none())
            || self.lp.is_some()
            || self
                .m
                .cfg
                .engram_layers
                .iter()
                .any(|&li| li > self.m.cfg.cand_layer)
        {
            let (id, p, start) = req[0];
            let (end, l) = self.batch_prompt(id, p, start)?;
            return Ok(vec![(id, end, l)]);
        }
        let take = if count == 1 {
            plan(&left, cap, self.cone())
        } else {
            let per: Vec<_> = left.iter().map(|n| (n - self.cone()) / count).collect();
            plan(&per, cap, 0)
        };
        let mut spans = vec![];
        let mut tokens = vec![];
        for (&(id, p, pos), n) in req.iter().zip(take) {
            if n == 0 {
                continue;
            }
            self.ensure_kv(id, pos + n * count)?;
            if pos == 0 {
                self.reset_slot(id);
            }
            anyhow::ensure!(self.slot_pos(id) == pos, "prefill position mismatch");
            spans.push(Span {
                id,
                pos,
                base: tokens.len(),
                len: n,
                last: pos + n == p.len(),
            });
            tokens.extend_from_slice(&p[pos..pos + n]);
        }
        anyhow::ensure!(!spans.is_empty(), "empty prompt plan");
        let last = spans.iter().any(|s| s.last);
        let mut tiles = Vec::new();
        for tile in 1..count {
            let mut rows = vec![];
            let mut ids = vec![];
            for &s in &spans {
                let pos = s.pos + s.len * tile;
                let prompt = req.iter().find(|r| r.0 == s.id).unwrap().1;
                rows.push(Span { pos, ..s });
                ids.extend_from_slice(&prompt[pos..pos + s.len]);
            }
            tiles.push((rows, ids));
        }
        let mut pb = self.pb.take().unwrap();
        pb.parking = count > 1;
        pb.native_hc = pb.parking && native;
        let r = self.prefill_inner(&pb, &tokens, last, false, &spans, interleave, &tiles, tokens.len());
        pb.parking = false;
        pb.native_hc = false;
        self.pb = Some(pb);
        let mut logits = r?.unwrap_or_default().into_iter();
        let mut out = vec![];
        for s in spans {
            let row = if s.last {
                Some(
                    logits
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("missing PP logits"))?,
                )
            } else {
                None
            };
            out.push((s.id, s.pos + s.len * count, row));
        }
        Ok(out)
    }

    // Only live suffixes continue. Use idle Q as a bounce buffer for
    // overlapping copies. Earlier destinations never touch later sources.
    pub(super) fn compact_pp(
        &self,
        pb: &PrefillBufs,
        spans: &[Span],
        prev: usize,
        limit: usize,
    ) -> Result<usize> {
        let mut src = 0;
        let mut dst = 0;
        for &s in spans {
            let old = if prev == usize::MAX {
                s.len
            } else {
                s.live(prev)
            };
            let n = s.live(limit);
            src += old;
            if n > 0 && src - n != dst {
                for (ptr, width) in [
                    (pb.h.ptr, self.m.cfg.hc * self.m.cfg.dim * 4),
                    (pb.mix_f.ptr, 96),
                ] {
                    let bytes = n * width;
                    let from = ptr + ((src - n) * width) as u64;
                    let to = ptr + (dst * width) as u64;
                    if dst + n <= src - n {
                        self.g.dtod(to, from, bytes)?;
                    } else {
                        anyhow::ensure!(bytes <= pb.q.bytes, "PP scratch too small");
                        self.g.dtod(pb.q.ptr, from, bytes)?;
                        self.g.dtod(to, pb.q.ptr, bytes)?;
                    }
                }
            }
            dst += n;
        }
        Ok(dst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn replay_keeps_original_offsets_and_masks_only_final_spans() {
        let span = Span {
            id: 3,
            pos: 100_000,
            base: 219,
            len: 1535,
            last: true,
        };
        assert_eq!(span.replay_base(128), Some(1626));
        assert_eq!(Span { len: 128, ..span }.replay_base(128), Some(219));
        assert_eq!(Span { len: 127, ..span }.replay_base(128), None);
        assert_eq!(
            Span {
                last: false,
                ..span
            }
            .replay_base(128),
            None
        );
    }

    #[test]
    fn replay_avoids_splitting_the_final_window() {
        for len in [9729, 9855, 9856, 9857, 32000, 127999] {
            let mut left = vec![len, len + 1, len + 2, len + 3];
            while left.iter().any(|&n| n != 0) {
                let sizes = plan(&left, 9728, 128);
                assert!((1..=9728).contains(&sizes.iter().sum::<usize>()));
                for (n, take) in left.iter_mut().zip(sizes) {
                    *n -= take;
                    assert!(*n == 0 || *n >= 128);
                    if *n == 0 && take > 0 {
                        assert!(take >= 128);
                    }
                }
            }
        }
    }

    #[test]
    fn single_prompt_parking() {
        let cap = 10240;
        for ctx in [32768, 131072, 512256] {
            let bytes = cap * (ctx / 8 + 1).max(native_stride(3, 4, 5120));
            for cone in [128, 2432] {
                for k in [2, 3] {
                    let select = |left| encoder_tiles(&[left], cone, k, cap, bytes, 4, 5120, true);
                    assert_eq!(select(k * cap + cone), (k, cap));
                    assert!(select(k * cap + cone - 1).0 < k);
                    assert_eq!(select(cone), (1, cap));
                }
            }
        }
    }

    #[test]
    fn hc_tile_capacity_and_fallback() {
        let select = |left: &[usize], native, bytes| {
            encoder_tiles(left, 2432, 3, 9728, bytes, 4, 5120, native)
        };
        let bytes = 9728 * (512000 / 8 + 1);
        assert_eq!(select(&[128000], false, bytes), (3, 7424));
        assert_eq!(select(&[32000; 4], true, bytes), (3, 9728));
        assert_eq!(select(&[22000], true, bytes), (2, 9728));
        assert_eq!(select(&[128000, 2433], true, bytes), (1, 9728));
        assert_eq!(select(&[128000], true, 0), (1, 9728));
        assert_eq!(select(&[8000], true, bytes), (1, 9728));
    }

    #[test]
    fn grouped_encoder_preserves_all_tails() {
        for left in [[32000, 31999, 32000, 32000], [90000, 5001, 11000, 3500]] {
            let (k, cap) = encoder_tiles(&left, 2432, 3, 9728, 600 << 20, 4, 5120, true);
            let take = plan(&left.map(|x| (x - 2432) / k), cap, 0);
            assert_eq!(take.iter().sum::<usize>(), cap);
            for (n, t) in left.into_iter().zip(take) {
                assert!(t > 0 && n >= k * t + 2432);
            }
        }
    }

    #[test]
    fn avoid_blocking_short_tail() {
        let take = plan(&[512000, 2432, 65, 500000], 9728, 2432);
        assert_eq!(take, [3615, 2432, 65, 3616]);
    }

    #[test]
    fn four_tails_share_one_pass() {
        let mut left = [8625, 8708, 8791, 8874];
        for _ in 0..3 {
            let step = plan(&left, 9728, 2432);
            for (n, k) in left.iter_mut().zip(step) {
                assert!(k > 0);
                *n -= k;
            }
        }
        assert_eq!(left, [2432; 4]);
        assert_eq!(plan(&left, 9728, 2432), left);
    }
    #[test]
    fn pp_plan_progress() {
        for cap in [2432, 4096, 7424, 9728] {
            for mut rem in [
                vec![1, 65, 128, 2432],
                vec![8625, 8708, 8791, 8874],
                vec![512000, 2433, 50000, 127],
            ] {
                while rem.iter().any(|&x| x > 0) {
                    let take = plan(&rem, cap, 2432);
                    assert!((1..=cap).contains(&take.iter().sum::<usize>()));
                    for (r, n) in rem.iter_mut().zip(take) {
                        *r -= n;
                        assert!(n == 0 || *r == 0 || *r >= 2432);
                    }
                }
            }
        }
    }
}
