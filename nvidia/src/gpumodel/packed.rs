//! A PP pass shares the expert stream across prompts. Row metadata stays
//! immutable while the live decoder residuals shrink at each layer.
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

impl GpuModel<'_> {
    pub(crate) fn packed_prompt(
        &mut self,
        req: &[(usize, &[u32], usize)],
        interleave: Option<&mut dyn FnMut(&mut Self) -> Result<()>>,
    ) -> Result<Vec<(usize, usize, Option<Vec<f32>>)>> {
        if (req.len() == 1 && interleave.is_none())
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
        let cap = self.pb.as_ref().unwrap().tmax;
        let left: Vec<_> = req.iter().map(|&(_, p, s)| p.len() - s).collect();
        let take = plan(&left, cap, self.cone());
        let mut spans = vec![];
        let mut tokens = vec![];
        for (&(id, p, pos), n) in req.iter().zip(take) {
            if n == 0 {
                continue;
            }
            self.ensure_kv(id, pos + n)?;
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
        let pb = self.pb.take().unwrap();
        let r = self.prefill_inner(&pb, &tokens, last, false, &spans, interleave);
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
            out.push((s.id, s.pos + s.len, row));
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
