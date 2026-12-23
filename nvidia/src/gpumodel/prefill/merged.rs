//! Group encoder tiles by expert after all tiles have updated the current
//! attention layer. Q and the attention projection scratch are dead here.
use super::*;
use Arg::{F, I, P};

pub(super) fn capacity(pool: bool) -> usize {
    if pool
        && std::env::var("DSX_PP_HC_BF16").as_deref() == Ok("1")
        && std::env::var("DSX_PP_MERGE_MOE").as_deref() == Ok("1")
    {
        std::env::var("DSX_PP_TILES")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(1)
            .clamp(1, 3)
    } else {
        1
    }
}

// Row indices are global across all tiles. Preserve the original order
// within each expert so that gather and scatter use identical row IDs.
fn group_routes(
    ids: &[i32],
    weights: &[f32],
    k: usize,
    experts: usize,
) -> Result<Vec<Vec<(i32, f32)>>> {
    anyhow::ensure!(
        k > 0 && ids.len() == weights.len() && ids.len() % k == 0,
        "invalid grouped PP router shape"
    );
    let mut by = vec![Vec::new(); experts];
    for (j, (&e, &weight)) in ids.iter().zip(weights).enumerate() {
        anyhow::ensure!((e as usize) < by.len(), "invalid PP expert {e}");
        by[e as usize].push(((j / k) as i32, weight));
    }
    Ok(by)
}

impl GpuModel<'_> {
    pub(super) fn merge_supported(&self, pb: &PrefillBufs, t: usize, count: usize) -> bool {
        if !pb.native_hc
            || count < 2
            || !pb.pp_live
            || self.skip_experts
            || self.tp.is_none()
            || self.aux.len() != 1
            || self.lp.is_some()
            || !matches!(std::env::var("DSX_PP_PEER_IO").as_deref(), Ok("push" | "1"))
            || capacity(pb.phase_pool) < count
        {
            return false;
        }
        let Some(aux) = self.aux[0].pre.as_ref() else {
            return false;
        };
        let c = &self.m.cfg;
        let n = t * count;
        let d = c.dim;
        if c.top_k > 8
            || c.n_experts > d
            || aux.estage.is_empty()
            || aux.x16.bytes < n * d * 2
            || aux.out.bytes < n * d * 4
            || pb.r.bytes < n * d * 2
            || pb.rows.bytes < n * c.top_k * 4
            || aux.rows.bytes < n * c.top_k * 4
            || pb.q.bytes < n * d * 4 + t * d * 4
        {
            return false;
        }
        // Shared FFN uses the original Q aliases. Its down projection
        // and routed accumulators live in the otherwise unused end of Q.
        let out = pb.q.ptr + (pb.q.bytes - n * d * 4) as u64;
        [
            (pb.gx16.ptr, pb.tmax * d * 2),
            (pb.tx16.ptr, pb.tmax * d * 2),
            (pb.gg.ptr, pb.tmax * c.inter * 4),
            (pb.gu.ptr, pb.tmax * c.inter * 4),
            (pb.h16.ptr, pb.tmax * c.inter * 2),
        ]
        .iter()
        .all(|&(p, len)| p + len as u64 <= out || p >= pb.q.ptr + pb.q.bytes as u64)
    }

    pub(super) fn merged_moe(
        &self,
        layer: Option<&LayerBuffer>,
        pb: &PrefillBufs,
        li: usize,
        t: usize,
        count: usize,
    ) -> Result<()> {
        let c = &self.m.cfg;
        let (d, n, k) = (c.dim, t * count, c.top_k);
        let aux = &self.aux[0];
        let gp = aux.pre.as_ref().unwrap();
        let g = &self.g;
        let l = &self.layers[li];
        let out = pb.q.ptr + (pb.q.bytes - n * d * 4) as u64;
        let input = pb.r.ptr;
        let tile_ptrs = |i: usize| {
            let bytes = t * c.hc * d * 2;
            let h = if i < 2 {
                pb.h.ptr + (i * bytes) as u64
            } else {
                pb.keep_tail.ptr
            };
            let mix = if i == 0 {
                pb.mix_f.ptr
            } else {
                pb.keep_tail.ptr + ((count - 2) * bytes + (i - 1) * t * 24 * 4) as u64
            };
            (h, mix)
        };
        // Keep router and shared projections tile-sized. Collect all routing
        // decisions in the two row metadata arrays before grouping.
        for tile in 0..count {
            let (h, mix) = tile_ptrs(tile);
            let x = pb.x.ptr;
            g.launch(
                self.k["hc_pre_bf"],
                (t as u32, 1, 1),
                256,
                0,
                &[P(h), P(mix), I(0), P(x), I(d as i32)],
            )?;
            self.hc_mixes_rows(&l.hc_ffn, h, mix, t, "hc_dots_t_bf")?;
            self.rms_rows(x, &l.ffn_norm, x, d, t, true)?;
            let grid = (((t * d) as u32).div_ceil(256), 1, 1);
            g.launch(
                self.k["to_bf16"],
                grid,
                256,
                0,
                &[P(x), P(pb.act16.ptr), I((t * d) as i32)],
            )?;
            g.gemm_bf16(
                pb.act16.ptr,
                l.gate_w.buf.ptr,
                pb.a.ptr,
                t,
                d,
                c.n_experts,
                c.n_experts,
            )?;
            let off = (tile * t * k * 4) as u64;
            g.launch(
                self.k["router_topk"],
                (t as u32, 1, 1),
                32,
                0,
                &[
                    P(pb.a.ptr),
                    P(l.gate_bias.ptr),
                    P(pb.rows.ptr + off),
                    P(pb.wrow.ptr + off),
                    I(c.n_experts as i32),
                    I(k as i32),
                    F(c.route_scale),
                    P(self.bonus_ptr(li)),
                ],
            )?;
            let dst = input + (tile * t * d * 2) as u64;
            g.launch(
                self.k["to_f16"],
                grid,
                256,
                0,
                &[P(x), P(dst), I((t * d) as i32)],
            )?;
            g.dtod(gp.x16.ptr + (tile * t * d * 2) as u64, dst, t * d * 2)?;
            self.pp_shared(pb, li, x, t, out + (tile * t * d * 4) as u64)?;
        }
        g.record(pb.ev_x, false)?;
        let ids = g.download::<i32>(pb.rows.ptr, n * k)?;
        let w = g.download::<f32>(pb.wrow.ptr, n * k)?;
        let by = group_routes(&ids, &w, k, c.n_experts)?;
        let mut rows = Vec::with_capacity(n * k);
        let mut weights = Vec::with_capacity(n * k);
        let mut local = Vec::new();
        let mut remote = Vec::new();
        let ratio = ((gp.link_gbs / self.main_gbs * 4.).round() / 4.).max(0.25);
        let mut cost = [0., (n * d * 6) as f64 / ratio];
        let mut staged = [0usize; 2];
        let mut separate = 0;
        for (e, picks) in by.iter().enumerate() {
            if picks.is_empty() {
                continue;
            }
            let main_res = self.exp0.as_ref().is_some_and(|s| s.has(li, e));
            let peer_res = aux.exp.has(li, e);
            let side = if main_res {
                0
            } else if peer_res {
                1
            } else {
                let ex = &self.m.layers[li].experts[e];
                let b =
                    (ex.gate.bytes().len() + ex.up.bytes().len() + ex.down.bytes().len()) as f64;
                let delta = [b / stream_main_weight(), b / ratio];
                let j = usize::from(cost[0] + delta[0] > cost[1] + delta[1]);
                cost[j] += delta[j] * picks.len().div_ceil(pb.tmax) as f64;
                staged[j] += b as usize * picks.len().div_ceil(pb.tmax);
                let mut prev = None;
                for &(r, _) in picks {
                    let tile = Some(r as usize / t);
                    if tile != prev {
                        separate += b as usize;
                        prev = tile;
                    }
                }
                j
            };
            // Never exceed the existing per-expert GEMM scratch even if
            // a single expert is picked by every token.
            for chunk in picks.chunks(pb.tmax) {
                let span = (e, rows.len(), chunk.len());
                if side == 0 {
                    local.push(span);
                } else {
                    remote.push(span);
                }
                for &(row, weight) in chunk {
                    rows.push(row);
                    weights.push(weight);
                }
            }
        }
        g.htod_sync(pb.rows.ptr, &rows)?;
        g.htod_sync(pb.wrow.ptr, &weights)?;
        let mut qs = self.prefill_aux_begin(pb, li, n, &[remote], &rows, &weights, true)?;
        let main = ExpQueue {
            g,
            k: &self.k,
            gather: "gather_h",
            x: input,
            rows: pb.rows.ptr,
            wrow: pb.wrow.ptr,
            gx16: pb.gx16.ptr,
            tx16: pb.tx16.ptr,
            gg: pb.gg.ptr,
            gu: pb.gu.ptr,
            h16: pb.h16.ptr,
            go: pb.a.ptr,
            w16: pb.w16.ptr,
            out,
            store: self.exp0.as_ref(),
            estage: &pb.estage,
            ev_ready: &pb.ev_ready,
            ev_free: &pb.ev_free,
            nstaged: 0,
        };
        main.start()?;
        qs.insert(0, (usize::MAX, main, local));
        let mut next = [0usize; 2];
        while let Some(j) = (0..qs.len())
            .filter(|&j| next[j] < qs[j].2.len())
            .min_by_key(|&j| next[j] * qs[qs.len() - 1 - j].2.len())
        {
            let (e, off, nt) = qs[j].2[next[j]];
            next[j] += 1;
            self.queue_expert(layer, &mut qs[j].1, li, e, off, nt)?;
        }
        if qs.len() > 1 {
            aux.g.sync()?;
            g.bind();
            g.launch(
                self.k["add_inplace"],
                (((n * d) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[P(out), P(gp.out.ptr), I((n * d) as i32)],
            )?;
        }
        g.launch(
            self.k["round_bf16"],
            (((n * d) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[P(out), I((n * d) as i32)],
        )?;
        for i in 0..count {
            let (h, mix) = tile_ptrs(i);
            g.launch(
                self.k["hc_post_bf"],
                (t as u32, 1, 1),
                256,
                0,
                &[
                    P(h),
                    P(out + (i * t * d * 4) as u64),
                    P(mix),
                    I(d as i32),
                    P(0),
                ],
            )?;
        }
        eprintln!(
            "merged PP layer={li} rows={n} staged={} separate={separate} main={} aux={}",
            staged[0] + staged[1],
            staged[0],
            staged[1]
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn merged_routes_retain_global_rows_and_weights() {
        // Three two-row tiles, expert 1 selected across all tile boundaries.
        let ids = [0, 1, 1, 3, 0, 1, 1, 3, 2, 1, 1, 0];
        let w: Vec<_> = (0..ids.len()).map(|j| j as f32 / 16.).collect();
        let by = group_routes(&ids, &w, 2, 5).unwrap();
        assert_eq!(by[1].len(), 6);
        assert_eq!(by[4].len(), 0);
        let mut got = vec![vec![]; 6];
        for (e, group) in by.iter().enumerate() {
            for chunk in group.chunks(2) {
                for &(r, weight) in chunk {
                    got[r as usize].push((e as i32, weight));
                }
            }
        }
        for (r, picks) in got.iter().enumerate() {
            for j in 2 * r..2 * r + 2 {
                assert!(picks.contains(&(ids[j], w[j])));
            }
        }
    }
    #[test]
    fn merged_routes_reject_invalid_indices_and_shapes() {
        assert!(group_routes(&[-1], &[1.], 1, 2).is_err());
        assert!(group_routes(&[2], &[1.], 1, 2).is_err());
        assert!(group_routes(&[1], &[], 1, 2).is_err());
        assert!(group_routes(&[1], &[1.], 2, 2).is_err());
    }
}
