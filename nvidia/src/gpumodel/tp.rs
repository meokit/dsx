//! Two-way row-sharded Q8 attention. Decode and small verification projections run on two streams.
//! Prefill optionally shards Q-B through O-A and otherwise stages the weights on main.
use super::*;
use crate::gpu::Event;
use Arg::{F, I, P};

pub(super) struct Shard {
    pub(super) weights: [DMat; 3],
    shared: Option<[DMat; 3]>,
    pub(super) sinks: Buf,
    window: Buf,
    comp: Option<Buf>,
    verify_prefix: std::cell::Cell<usize>,
}

pub(super) struct AttentionTp {
    g: Gpu,
    pub(super) k: HashMap<&'static str, Kernel>,
    pub(super) layers: Vec<Shard>,
    stage: [DMat; 3],
    shared_stage: Option<[DMat; 3]>,
    pub(super) pipe: bool,
    publish: bool,
    push: bool,
    verify: Buf,
    delta_win: Option<Buf>,
    verify_local: Option<Buf>,
    pub(super) verify_mode: u8,
    qr: Buf,
    q: Buf,
    o: Buf,
    r: Buf,
    a: Buf,
    pub(super) part: Buf,
    pub(super) batch_tc: Option<crate::attn::SparseAttnTc>,
    pub(super) freq: [Buf; 2],
    tok: Buf,
    idx: Buf,
    main_ready: Event,
    peer_ready: Event,
    pub(super) fresh: bool,
    pub(super) mirror_limit: usize,
    pub(super) mirror_owner: usize,
    check: bool,
}

fn q8(g: &Gpu, w: &Mat, stage: bool) -> Result<DMat> {
    let (rows, cols) = (w.rows, w.cols);
    let (buf, scale) = if stage {
        (g.alloc(rows * cols)?, g.alloc(rows * cols / 16)?)
    } else {
        let (q, s) = repack_q8(w.bytes(), rows, cols);
        (g.upload(&q)?, g.upload(&s)?)
    };
    Ok(DMat {
        buf,
        scale: Some(scale),
        rows,
        cols,
        ty: GType::Q8_0,
        q8r: true,
        act_fp8: false,
        q6: None,
    })
}

impl AttentionTp {
    pub(super) fn new(main: &Gpu, ordinal: i32, m: &Model, max_ctx: usize, mirror: bool, mixed: bool) -> Result<Self> {
        let c = &m.cfg;
        let (nh, hd) = (c.n_heads / 2, c.head_dim);
        anyhow::ensure!(
            (c.n_heads, hd, c.o_groups, c.dim, c.o_lora, c.q_lora) == (64, 512, 8, 5120, 1024, 1280),
            "unsupported TP attention dimensions"
        );
        for l in &m.layers {
            for (w, rows, cols) in [(&l.q_b, 32768, 1280), (&l.o_a, 8192, 4096), (&l.o_b, 5120, 8192)] {
                anyhow::ensure!(
                    w.ty == GType::Q8_0 && !w.act_fp8 && (w.rows, w.cols) == (rows, cols),
                    "TP needs native Q8 attention: {}",
                    w.name
                );
            }
        }
        let shared = std::env::var("DSX_SHARED_TP").is_ok_and(|v| v == "1");
        if shared {
            anyhow::ensure!(c.inter == 2304, "shared TP requires 2304 intermediate channels");
            for l in &m.layers {
                for (w, r, k) in [(&l.sh_gate, 2304, 5120), (&l.sh_up, 2304, 5120), (&l.sh_down, 5120, 2304)] {
                    anyhow::ensure!(
                        w.ty == GType::Q8_0 && !w.act_fp8 && (w.rows, w.cols) == (r, k),
                        "shared TP requires Q8 projections"
                    );
                }
            }
            eprintln!("shared TP: 1152 SwiGLU channels and 2560 down rows per GPU");
        }
        let g = Gpu::new(ordinal)?;
        main.enable_peer(&g)?;
        g.enable_peer(main)?;
        // Keep batch workspace; only mirror a bounded prefix for single-row TG.
        // The decode mirror and the PP head split can coexist. Only the
        // latter needs multiple rows of attention scratch on the peer.
        let pp_heads = matches!(std::env::var("DSX_PP_HEAD_TP").as_deref(), Ok("1" | "check"));
        let mirror_limit = if mirror { max_ctx } else if std::env::var("DSX_BATCH_STEP").as_deref() == Ok("1") {
            max_ctx.min(8192)
        } else { 0 };
        let mut layers = vec![];
        let mut k = HashMap::new();
        for name in [
            "gemv_q8r_gu",
            "gemv_q8r",
            "gemv_q8r4",
            "verify_q8_3", "verify_q8_5", "verify_q8_6", "verify_q8_8", "gemv_q8r_oa_3", "gemv_q8r_oa_5", "gemv_q8r_oa_6", "gemv_q8r_oa_8", "gemv_q8r_oa_16", "wide_q8_r4", "quad_q8_r1", "quad_q8_r2", "quad_q8_r4", "gemv_q8r4_pair",
            "gemv_q8r_oa_pair",
            "gemv_q8r_oa_four", "gemv_q8r_oa_tile8", "gemv_q8r_oa_send4",
            "gemv_q8r_sk",
            "gemv_q8r_sk1",
            "gemv_q8r1",
            "rope", "rope_pos", "fake_fp8", "dequant_f16", "pack_f16", "pp_pack_half",
            "sparse_attn_tile",
            "sparse_batch_tile",
            "sparse_batch_merge",
            "sparse_batch_merge_rf",
            "sparse_attn_merge",
            "sparse_attn_merge_rf",
            "gemv_q8g_bf", "tp_oa_send", "tp_ob_send",
        ] {
            k.insert(name, g.kernel(name)?);
        }
        let half = |w: &Mat| q8(&g, &w.sub(w.rows / 2, w.rows / 2), false);
        for l in &m.layers {
            layers.push(Shard {
                weights: [half(&l.q_b)?, half(&l.o_a)?, half(&l.o_b)?],
                shared: if shared {
                    Some([half(&l.sh_gate)?, half(&l.sh_up)?, half(&l.sh_down)?])
                } else {
                    None
                },
                sinks: g.upload(&l.sinks[nh..])?,
                window: g.alloc(c.window * if mixed { cake::MAIN } else { hd * 2 })?,
                verify_prefix: std::cell::Cell::new(0),
                comp: if mirror_limit > 0 && c.kv_sources.contains(&l.id) {
                    Some(g.alloc(mirror_limit / l.ratio.max(1) * if mixed { cake::EXTRA } else { hd * 2 })?)
                } else {
                    None
                },
            });
        }
        let l = &m.layers[0];
        let stage = {
            main.bind();
            let s = [q8(main, &l.q_b, true)?, q8(main, &l.o_a, true)?, q8(main, &l.o_b, true)?];
            g.bind();
            s
        };
        let shared_stage = if shared {
            let w = [q8(main, &l.sh_gate, true)?, q8(main, &l.sh_up, true)?, q8(main, &l.sh_down, true)?];
            g.bind();
            Some(w)
        } else {
            None
        };
        let buf = |n: usize| g.alloc(n * 4);
        let main_ready = {
            main.bind();
            let e = main.event()?;
            g.bind();
            e
        };
        let verify_mode = if mixed && mirror {
            match std::env::var("DSX_VERIFY_ATTN").as_deref() {
                Ok("heads") => 1, Ok("rows") => 2, Ok("check") => 3, Ok("check_rows") => 4,
                Ok("oa") => 5, Ok("check_oa") => 6, _ => 0,
            }
        } else { 0 };
        let verify_local = if verify_mode != 0 {
            main.bind();
            let b = main.alloc(crate::handoff::MAXT * nh * hd * 4)?;
            g.bind();
            Some(b)
        } else { None };
        let tp = Self {
            verify_mode, verify_local,
            layers,
            k,
            stage,
            shared_stage,
            pipe: std::env::var("DSX_TG_PIPE").as_deref() == Ok("1"),
            publish: std::env::var("DSX_TG_PUBLISH").as_deref() == Ok("1"),
            push: std::env::var("DSX_TP_PUSH").is_ok_and(|v| v == "1"),
            main_ready,
            peer_ready: g.event()?,
            delta_win: if mixed && (!mirror || verify_mode != 0) {
                Some(g.alloc((c.window + crate::handoff::DELTA_ROWS) * cake::MAIN)?)
            } else { None },
            verify: buf(crate::handoff::DELTA_ROWS * c.n_heads * hd)?,
            qr: buf(c.q_lora)?,
            q: buf(nh * hd)?,
            o: buf(nh * hd)?,
            r: buf(c.o_groups * c.o_lora)?,
            a: buf(c.dim / 2)?,
            part: buf(ATTN_SPLITS * if mirror && !pp_heads && verify_mode == 0 { nh } else { 8 * c.n_heads } * (hd + 2))?,
            batch_tc: if mirror && (!pp_heads || mixed) { None } else { Some(crate::attn::SparseAttnTc::new(&g)?) },
            tok: buf(c.window * crate::handoff::DELTA_ROWS)?,
            idx: buf(c.idx_topk * crate::handoff::DELTA_ROWS)?,
            freq: [g.upload(&m.ropes.0.freqs)?, g.upload(&m.ropes.1.freqs)?],
            fresh: false,
            mirror_limit,
            mirror_owner: 0,
            check: std::env::var("DSX_ATTN_TP_CHECK").is_ok_and(|v| v == "1"),
            g,
        };
        tp.g.sync()?;
        main.bind();
        eprintln!(
            "attention TP: GPU{} + GPU{} (32 heads, 4 groups, 2560 O-B rows each), decode P2P, staged O-B in prefill",
            main.ordinal, ordinal
        );
        Ok(tp)
    }

    pub(super) fn prefill_weights(&self, g: &Gpu, li: usize, i: usize, local: &DMat) -> Result<&DMat> {
        let dst = &self.stage[i];
        Self::assemble(g, dst, local, &self.layers[li].weights[i])?;
        Ok(dst)
    }
    fn assemble(g: &Gpu, dst: &DMat, local: &DMat, peer: &DMat) -> Result<()> {
        for (rank, w) in [local, peer].into_iter().enumerate() {
            let (q, s, _) = w.ptrs(0);
            let (dq, ds, _) = dst.ptrs(rank * w.rows);
            g.dtod(dq, q, w.rows * w.cols)?;
            g.dtod(ds, s, w.rows * w.cols / 16)?;
        }
        Ok(())
    }

    // The projection's activation buffer and single-stream mirror windows
    // are idle until the O projection joins this sparse attention pass.
    pub(super) fn stage_batch(&self, mode: u8, q: u64, mut p: [u64; 16], mask: i32, rows: usize) -> Result<(u64, [u64; 16])> {
        let mut query = q;
        if mode & 1 != 0 {
            query = self.verify.ptr;
            let first = mask.trailing_zeros() as usize;
            let last = 32 - mask.leading_zeros() as usize;
            let off = (first * 64 * 512 * 4) as u64;
            self.g.dtod(query + off, q + off, (last - first) * 64 * 512 * 4)?;
        }
        if mode & 2 != 0 {
            for (i, ptr) in p[..rows].iter_mut().enumerate() {
                if mask & (1 << i) == 0 {
                    continue;
                }
                let ring = &self.layers[i].window;
                self.g.dtod(ring.ptr, *ptr, ring.bytes)?;
                *ptr = ring.ptr;
            }
        }
        Ok((query, p))
    }

    pub(super) fn stage_indices(&self, mode: u8, wi: u64, ci: u64, n: usize, w: usize, k: usize) -> Result<(u64, u64)> {
        if mode & 4 == 0 {
            return Ok((wi, ci));
        }
        self.g.dtod(self.tok.ptr, wi, n * w * 4)?;
        self.g.dtod(self.idx.ptr, ci, n * k * 4)?;
        Ok((self.tok.ptr, self.idx.ptr))
    }

    pub(super) fn device(&self) -> &Gpu {
        &self.g
    }

    pub(super) fn invalidate_mirror(&mut self) {
        self.fresh = false;
        if self.verify_mode != 0 {
            for layer in &self.layers { layer.verify_prefix.set(0); }
        }
    }

    pub(super) fn verify_attention(&self, m: &GpuModel, cake: &cake::Cake, li: usize,
        pos: usize, n: usize, q: u64, win: u64, wi: u64, w: usize, comp: u64,
        ci: u64, k: usize, sinks: u64, out: u64, r: u64, positions: u64) -> Result<bool> {
        let main = &m.g;
        let peer = &self.g;
        let window = self.delta_win.as_ref().context("missing verify window")?.ptr;
        let local = self.verify_local.as_ref().context("missing verify scratch")?.ptr;
        let remote = self.verify.ptr;
        let mode = self.verify_mode;
        let heads = !matches!(mode, 2 | 4);
        let direct = mode >= 5 && m.cur_lora.is_none() && (2..=6).contains(&n)
            && m.layers[li].o_a.q8r && self.layers[li].weights[1].q8r
            && (n == 2 || (n == 4 && m.batch_oa4) || m.short_verify(n));
        // Run inverse RoPE, block rounding and the four local O-A groups
        // before joining. Only the 4096 projected values return to main.
        let project = |aux: bool, x: u64| -> Result<()> {
            let compressed = m.m.layers[li].ratio > 0;
            let (g, kernels, weight, freq, dest) = if aux {
                (peer, &self.k, &self.layers[li].weights[1], self.freq[compressed as usize].ptr, r + 4096*4)
            } else {
                (main, &m.k, &m.layers[li].o_a, if compressed { m.freqs.1.ptr } else { m.freqs.0.ptr }, r)
            };
            g.launch(kernels["rope_pos"], (n as u32, 1, 1), 256, 0,
                &[P(x), P(freq), I(32), I(512), I(m.m.cfg.rope_dim as i32), I(16384), P(positions), I(1)])?;
            g.launch(kernels["fake_fp8"], (n as u32 * 64, 1, 1), 256, 0, &[P(x), I((n*16384) as i32)])?;
            let (name, tile) = match n {
                2 => ("gemv_q8r_oa_pair", 1), 3 => ("gemv_q8r_oa_3", 1),
                4 if m.batch_oa_tile8 => ("gemv_q8r_oa_tile8", 8),
                4 => ("gemv_q8r_oa_four", 1), 5 => ("gemv_q8r_oa_5", 1),
                6 => ("gemv_q8r_oa_6", 1), _ => unreachable!(),
            };
            let (q, d, _) = weight.ptrs(0);
            g.launch(kernels[name], (1024/tile, 4, 1), 128, 0,
                &[P(q), P(x), P(dest), I(1024), I(4096), I(16384), I(8192), P(d)])
        };
        let half = n.div_ceil(2);
        let pitch = 64 * 512 * 4;
        let split = |merge: bool| main.launch(m.k["verify_heads"], (16, n as u32, 1), 256, 0,
            &[P(if merge { out } else { q }), P(local), P(remote), I(merge as i32)]);
        let reference = if matches!(mode, 3 | 4 | 6) {
            let temp = main.alloc(n * pitch)?;
            cake.decode(main, q, win, wi, w, comp, ci, k, k, sinks, temp.ptr, n, &m.attn_part, 64)?;
            if direct {
                m.rope_rows(temp.ptr, 64, 512, m.m.layers[li].ratio > 0, positions, n, true)?;
                m.fake_fp8(temp.ptr, n * 32768)?;
                let projected = main.alloc(n * 8192 * 4)?;
                self.verify_projection(m, li, 1, temp.ptr, projected.ptr, n)?;
                Some(projected)
            } else { Some(temp) }
        } else { None };
        if heads { split(false)?; }
        self.fork(main)?;
        let result = (|| -> Result<()> {
            // Never trust rows from the speculative tail. Only the prefix
            // preceding the previous window is safe across partial rollback.
            let cached = if k > 0 {
                let src = m.comp_src;
                let shard = &self.layers[src];
                let dst = shard.comp.as_ref().context("missing verify KV mirror")?;
                if src == li {
                    let count = m.layers[src].n_comp;
                    let base = pos / m.m.layers[src].ratio.max(1);
                    let first = shard.verify_prefix.get().min(base).min(count);
                    anyhow::ensure!(count * cake::EXTRA <= dst.bytes, "verify mirror capacity");
                    if first < count {
                        let off = (first * cake::EXTRA) as u64;
                        peer.dtod(dst.ptr + off, comp + off, (count - first) * cake::EXTRA)?;
                    }
                    shard.verify_prefix.set(base.min(count));
                }
                dst.ptr
            } else { 0 };
            peer.dtod(window, win, (w + n) * cake::MAIN)?;
            peer.dtod(self.tok.ptr, wi, n * w * 4)?;
            if k > 0 { peer.dtod(self.idx.ptr, ci, n * k * 4)?; }
            if heads {
                cake.decode(peer, remote, window, self.tok.ptr, w, cached, self.idx.ptr, k, k,
                    self.layers[li].sinks.ptr, remote, n, &self.part, 32)?;
                if direct { project(true, remote)?; }
            } else {
                let size = (n - half) * pitch;
                let off = (half * pitch) as u64;
                peer.dtod(remote, q + off, size)?;
                cake.decode(peer, remote, window, self.tok.ptr + (half*w*4) as u64, w, cached,
                    self.idx.ptr + (half*k*4) as u64, k, k, sinks, remote, n-half, &self.part, 64)?;
                peer.dtod(out + off, remote, size)?;
            }
            main.bind();
            if heads {
                cake.decode(main, local, win, wi, w, comp, ci, k, k, sinks, local, n, &m.attn_part, 32)?;
                if direct { project(false, local)?; }
                Ok(())
            } else {
                cake.decode(main, q, win, wi, w, comp, ci, k, k, sinks, out, half, &m.attn_part, 64)
            }
        })();
        peer.bind();
        let joined = self.join(main);
        main.bind();
        result.and(joined)?;
        if heads && !direct { split(true)?; }
        if let Some(temp) = reference {
            let a: Vec<f32> = main.download(temp.ptr, temp.bytes / 4)?;
            let b: Vec<f32> = main.download(if direct { r } else { out }, a.len())?;
            let mut max = 0.0f32;
            for (x,y) in a.iter().zip(b) {
                anyhow::ensure!(x.is_finite() && y.is_finite(), "nonfinite verify attention");
                max = max.max((x-y).abs());
            }
            eprintln!("verify TP check li={li} n={n} direct={direct} max={max}");
            anyhow::ensure!(max < 0.01, "verify attention mismatch {max}");
        }
        Ok(direct)
    }

    // The slot's compressed bank is already on this GPU. Copy each
    // query and the short window once, then return only the attention output.
    pub(super) fn delta_attention(
        &self, main: &Gpu, cake: &cake::Cake, n: usize, q: u64, win: u64,
        wi: u64, w: usize, comp: u64, ci: u64, k: usize, sinks: u64, out: u64,
    ) -> Result<()> {
        let window = self.delta_win.as_ref().context("missing delta window")?;
        let size = n * 64 * 512 * 4;
        anyhow::ensure!(n <= crate::handoff::DELTA_ROWS && size <= self.verify.bytes
            && (w + n) * cake::MAIN <= window.bytes, "delta attention scratch");
        self.fork(main)?;
        let result = (|| -> Result<()> {
            self.g.dtod(self.verify.ptr, q, size)?;
            self.g.dtod(window.ptr, win, (w + n) * cake::MAIN)?;
            let (wi, ci) = self.stage_indices(4, wi, ci, n, w, k)?;
            // Cake narrows Q into its scratch before writing the FP32 result.
            cake.decode(&self.g, self.verify.ptr, window.ptr, wi, w, comp, ci, k, k,
                sinks, self.verify.ptr, n, &self.part, 64)?;
            self.g.dtod(out, self.verify.ptr, size)
        })();
        let joined = self.join(main);
        main.bind();
        result.and(joined)
    }

    // Single-copy KV. Q, O, window and the top-k list are peer addresses.
    // Only the latent bank lives on the peer. Fence both directions before
    // the main stream reuses scratch (including aliased Q/O).
    pub(super) fn batch_attention(
        &self,
        main: &Gpu,
        t: usize,
        q: u64,
        win: u64,
        wi: u64,
        w: usize,
        comp: u64,
        ci: u64,
        k: usize,
        sinks: u64,
        out: u64,
    ) -> Result<()> {
        let g = &self.g;
        let s = (w + k).div_ceil(32);
        anyhow::ensure!(s <= ATTN_SPLITS, "too many attention tiles");
        self.fork(main)?;
        if t > 8 {
            self.batch_tc
                .as_ref()
                .unwrap()
                .launch(g, q, win, wi, w, comp, ci, k, sinks, out, t, 64, 512)?;
        } else {
            g.launch(
                self.k["sparse_attn_tile"],
                (t as u32, 4, s as u32),
                256,
                0,
                &[
                    P(q),
                    P(win),
                    P(wi),
                    I(w as i32),
                    P(comp),
                    P(ci),
                    I(k as i32),
                    P(self.part.ptr),
                    I(64),
                    I(512),
                    F(1. / 512f32.sqrt()),
                ],
            )?;
            g.launch(
                self.k["sparse_attn_merge"],
                (t as u32, 64, 1),
                256,
                0,
                &[P(self.part.ptr), I(s as i32), P(sinks), P(out), I(64), I(512)],
            )?;
        }
        self.join(main)
    }

    // A former record can be reused once the corresponding wait is enqueued.
    pub(super) fn fork(&self, main: &Gpu) -> Result<()> {
        main.record(self.main_ready, false)?;
        self.g.bind();
        self.g.wait(self.main_ready, false)
    }
    pub(super) fn join(&self, main: &Gpu) -> Result<()> {
        self.g.record(self.peer_ready, false)?;
        main.bind();
        main.wait(self.peer_ready, false)
    }
    fn gemv(&self, w: &DMat, x: u64, y: u64) -> Result<()> {
        let (q, s, _) = w.ptrs(0);
        self.g.launch(
            self.k["gemv_q8r1"],
            ((w.rows / 4) as u32, 1, 1),
            128,
            0,
            &[
                P(q),
                P(x),
                P(y),
                I(w.rows as i32),
                I(w.cols as i32),
                I(1),
                I(w.cols as i32),
                I(w.rows as i32),
                P(s),
            ],
        )
    }
    pub(super) fn batch_oa_input(&self) -> Option<u64> {
        // Q may still be in flight in the lower half, including row gaps.
        const BYTES: usize = 4 * 64 * 512 * 4;
        (!self.check && self.verify.bytes >= 2 * BYTES).then_some(self.verify.ptr + BYTES as u64)
    }

    // The upper Q heads do not depend on the current KV or index update.
    // Keep their final row stride, so the main stream can consume Q after join.
    pub(super) fn early_qb(&self, m: &GpuModel, li: usize, x: u64, y: u64, n: usize, push: bool) -> Result<()> {
        let peer = &self.layers[li].weights[0];
        let bytes = n * peer.cols * 4;
        if push { m.g.dtod(self.verify.ptr, x, bytes)?; }
        self.fork(&m.g)?;
        if !push { self.g.dtod(self.verify.ptr, x, bytes)?; }
        let result = m.gemv_rows_device(&self.g, &self.k, 0, peer, 0, peer.rows,
            self.verify.ptr, peer.cols, y + (peer.rows * 4) as u64, 2 * peer.rows, n);
        m.g.bind();
        result
    }

    pub(super) fn finish_qb(&self, m: &GpuModel, li: usize, x: u64, y: u64, n: usize) -> Result<()> {
        let w = &m.layers[li].q_b;
        m.gemv_rows_ld(w, 0, w.rows, x, w.cols, y, 2*w.rows, n)?;
        self.join(&m.g)?;
        if self.check {
            let got = m.g.download::<u32>(y, n*2*w.rows)?;
            self.verify_projection(m, li, 0, x, y, n)?;
            anyhow::ensure!(got == m.g.download::<u32>(y, n*2*w.rows)?, "early Q-B mismatch layer={li}");
        }
        Ok(())
    }

    // Each rank produces four O-A groups. Publish rounded tiles directly
    // into both O-B inputs, keeping the upper heads and output disjoint.
    pub(super) fn verify_output4(&self, m: &GpuModel, li: usize, x: u64, r: u64, y: u64) -> Result<bool> {
        let l = &m.layers[li];
        let w = &self.layers[li].weights;
        const INPUT: usize = 4*32768*4;
        if self.check || self.verify.bytes < INPUT + 4*8192*4
            || ![&l.o_a, &w[1]].iter().all(|a| a.q8r && (a.rows,a.cols)==(4096,4096))
            || ![&l.o_b, &w[2]].iter().all(|b| b.q8r && !b.act_fp8 && (b.rows,b.cols)==(2560,8192)) {
            return Ok(false);
        }
        let remote = self.verify.ptr + INPUT as u64;
        let project = |g: &Gpu, k: Kernel, a: &DMat, src: u64, dst: u64, mirror: u64| {
            let (q,d,_) = a.ptrs(0);
            g.launch(k,(128,4,1),128,0,&[P(q),P(src),P(dst),I(1024),I(4096),I(32768),I(8192),P(d),P(mirror)])
        };
        self.fork(&m.g)?;
        for t in 0..4 {
            let off = (2*t+1)*65536;
            self.g.dtod(self.verify.ptr+off, x+off, 65536)?;
        }
        project(&self.g,self.k["gemv_q8r_oa_send4"],&w[1],self.verify.ptr+65536,remote+16384,r+16384)?;
        self.g.record(self.peer_ready,false)?;
        m.g.bind();
        project(&m.g,m.k["gemv_q8r_oa_send4"],&l.o_a,x,r,remote)?;
        // Record both producers before waiting. O-B needs all eight groups.
        self.fork(&m.g)?;
        m.gemv_rows_device(&self.g,&self.k,0,&w[2],0,2560,remote,8192,y+10240,5120,4)?;
        m.g.bind();
        m.g.wait(self.peer_ready,false)?;
        m.ev(li,14)?;
        m.gemv_rows_ld(&l.o_b,0,2560,r,8192,y,5120,4)?;
        self.join(&m.g)?;
        Ok(true)
    }

    // Small verification batches: replicate the activation, write disjoint
    // output columns in the main GPU's buffer. No per-layer weight transfers.
    pub(super) fn verify_projection(&self, m: &GpuModel, li: usize, i: usize, x: u64, y: u64, n: usize) -> Result<()> {
        let l = &m.layers[li];
        let local = [&l.q_b, &l.o_a, &l.o_b][i];
        let peer = &self.layers[li].weights[i];
        let groups = if i == 1 { 4 } else { 1 };
        let rows = local.rows / groups;
        let ldx = if i == 1 { 32768 } else { local.cols };
        let ldy = local.rows * 2;
        self.fork(&m.g)?;
        // O-A reads only the upper four groups on the peer. Preserve the
        // full row pitch so both the grouped and fallback GEMVs see the same x.
        let wide_oa = i == 1 && ((n == 16 && m.delta_active) || m.short_verify(n)) && local.q8r && peer.q8r;
        let grouped = wide_oa || (i == 1 && (n == 2 || (n == 4 && m.batch_oa4)));
        let ready = if grouped && n == 4 { m.batch_oa_target() } else { None };
        // With direct placement both streams publish upper heads before fork.
        if ready.is_none() {
            if grouped && !wide_oa {
                for row in 0..n {
                    let offset = ((row * ldx + ldx / 2) * 4) as u64;
                    self.g.dtod(self.verify.ptr + offset, x + offset, ldx / 2 * 4)?;
                }
            } else {
                self.g.dtod(self.verify.ptr, x, n * ldx * 4)?;
            }
        }
        let peer_input = ready.unwrap_or(self.verify.ptr);
        if grouped && local.q8r && peer.q8r {
            let (name, tile) = if wide_oa {
                (match n { 3 => "gemv_q8r_oa_3", 5 => "gemv_q8r_oa_5", 6 => "gemv_q8r_oa_6", 8 => "gemv_q8r_oa_8", _ => "gemv_q8r_oa_16" }, 1)
            } else if n == 4 && m.batch_oa_tile8 && rows == 1024 && local.cols == 4096 {
                ("gemv_q8r_oa_tile8", 8)
            } else if n == 4 {
                ("gemv_q8r_oa_four", 1)
            } else {
                ("gemv_q8r_oa_pair", 1)
            };
            let project = |g: &Gpu, kernel: Kernel, w: &DMat, src: u64, dst: u64| {
                let (q, d, _) = w.ptrs(0);
                g.launch(kernel, ((rows / tile) as u32, groups as u32, 1), 128, 0, &[
                    P(q), P(src), P(dst), I(rows as i32), I(w.cols as i32), I(ldx as i32), I(ldy as i32), P(d),
                ])
            };
            let remote_x = peer_input + (groups * local.cols * 4) as u64;
            project(&self.g, self.k[name], peer, remote_x, y + (local.rows * 4) as u64)?;
            m.g.bind();
            project(&m.g, m.k[name], local, x, y)?;
        } else {
            for j in 0..groups {
                let dx = if i == 1 { (groups + j) * local.cols } else { 0 };
                m.gemv_rows_device(
                    &self.g,
                    &self.k,
                    0,
                    peer,
                    j * rows,
                    rows,
                    peer_input + (dx * 4) as u64,
                    ldx,
                    y + ((local.rows + j * rows) * 4) as u64,
                    ldy,
                    n,
                )?;
            }
            m.g.bind();
            for j in 0..groups {
                m.gemv_rows_ld(
                    local,
                    j * rows,
                    rows,
                    x + (j * local.cols * 4) as u64,
                    ldx,
                    y + (j * rows * 4) as u64,
                    ldy,
                    n,
                )?;
            }
        }
        self.join(&m.g)?;
        if self.check {
            let got = m.g.download::<u32>(y, n * ldy)?;
            let full = self.prefill_weights(&m.g, li, i, local)?;
            for j in 0..if i == 1 { 8 } else { 1 } {
                let nr = if i == 1 { rows } else { ldy };
                m.gemv_rows_ld(full, j * nr, nr, x + (j * local.cols * 4) as u64, ldx, y + (j * nr * 4) as u64, ldy, n)?;
            }
            let want = m.g.download::<u32>(y, n * ldy)?;
            anyhow::ensure!(got == want, "TP verification mismatch layer={li} projection={i} n={n}");
            if li + 1 == m.m.cfg.n_layers && i == 2 {
                eprintln!("TP verification exact n={n}");
            }
        }
        Ok(())
    }

    pub(super) fn query(&self, m: &GpuModel, li: usize, compressed: bool) -> Result<()> {
        let c = &m.m.cfg;
        self.fork(&m.g)?;
        self.g.dtod(self.qr.ptr, m.qr.ptr, c.q_lora * 4)?;
        self.gemv(&self.layers[li].weights[0], self.qr.ptr, self.q.ptr)?;
        self.g.launch(
            self.k["rope"],
            (1, (32 * c.rope_dim / 2).div_ceil(256) as u32, 1),
            256,
            0,
            &[
                P(self.q.ptr),
                P(self.freq[compressed as usize].ptr),
                I(32),
                I(512),
                I(c.rope_dim as i32),
                I(32 * 512),
                I(m.pos as i32),
                I(0),
            ],
        )?;
        m.g.bind();
        Ok(())
    }

    pub(super) fn attend(&self, m: &GpuModel, li: usize, n: usize, compressed: bool) -> Result<()> {
        let c = &m.m.cfg;
        let l = &m.layers[li];
        let a = &self.layers[li];
        let w = c.window;
        let splits = (w + n).div_ceil(32);
        anyhow::ensure!(splits <= ATTN_SPLITS, "too many TP attention tiles");
        let g = &self.g;
        let mirrored = m.pos < self.mirror_limit;
        let (wb, cb) = if m.cake.is_some() { (cake::MAIN, cake::EXTRA) } else { (1024, 1024) };
        let offset = if self.fresh { (m.pos % w * wb) as u64 } else { 0 };
        let update = a.comp.as_ref().filter(|_| mirrored && l.n_comp > 0 &&
            (!self.fresh || (m.pos + 1) % m.m.layers[li].ratio.max(1) == 0));
        // After prefill or a slot change, rebuild the complete mirror first.
        // Otherwise publish only the new rows before the existing fork event.
        let publish = self.publish && self.fresh;
        if publish {
            let (src, dst) = if let Some(dst) = update {
                let off = ((l.n_comp - 1) * cb) as u64;
                (l.comp_cache.as_ref().unwrap().ptr + off, dst.ptr + off)
            } else { (0, 0) };
            m.g.launch(m.k["tg_publish_kv"], (1, 1, 1), 256, 0, &[
                P(l.window.ptr + offset), P(a.window.ptr + offset), P(src), P(dst),
                P(m.comp_idx.ptr), P(self.idx.ptr), I(n as i32), I((wb / 16) as i32), I((cb / 16) as i32),
            ])?;
        }
        self.fork(&m.g)?;
        if li == 0 {
            g.dtod(self.tok.ptr, m.tokp.ptr, w * 4)?;
        }
        if !publish {
            g.dtod(a.window.ptr + offset, l.window.ptr + offset, if self.fresh { wb } else { w * wb })?;
            if let Some(dst) = update {
                let start = if self.fresh { l.n_comp - 1 } else { 0 };
                let off = (start * cb) as u64;
                g.dtod(dst.ptr + off, l.comp_cache.as_ref().unwrap().ptr + off, (l.n_comp - start) * cb)?;
            }
        }
        let comp = if n > 0 {
            if !publish { g.dtod(self.idx.ptr, m.comp_idx.ptr, n * 4)?; }
            if mirrored {
                self.layers[m.comp_src].comp.as_ref().unwrap().ptr
            } else {
                anyhow::ensure!(m.kv_pool, "direct peer KV requires VMM");
                m.layers[m.comp_src].comp_cache.as_ref().unwrap().ptr
            }
        } else {
            0
        };
        if let Some(cake) = &m.cake {
            cake.decode(g, self.q.ptr, a.window.ptr, self.tok.ptr, w, comp, self.idx.ptr,
                n, n, a.sinks.ptr, self.o.ptr, 1, &self.part, 32)?;
            g.launch(self.k["rope"], (1, (32 * c.rope_dim / 2).div_ceil(256) as u32, 1), 256, 0,
                &[P(self.o.ptr), P(self.freq[compressed as usize].ptr), I(32), I(512),
                  I(c.rope_dim as i32), I(32 * 512), I(m.pos as i32), I(1)])?;
            g.launch(self.k["fake_fp8"], (64, 1, 1), 256, 0, &[P(self.o.ptr), I(32 * 512)])?;
        } else {
            g.launch(
                self.k["sparse_attn_tile"],
                (1, 2, splits as u32),
                256,
                0,
                &[
                    P(self.q.ptr),
                    P(a.window.ptr),
                    P(self.tok.ptr),
                    I(w as i32),
                    P(comp),
                    P(self.idx.ptr),
                    I(n as i32),
                    P(self.part.ptr),
                    I(32),
                    I(512),
                    F(1. / 512f32.sqrt()),
                ],
            )?;
            g.launch(
                self.k["sparse_attn_merge_rf"],
                (1, 32, 1),
                256,
                0,
                &[
                    P(self.part.ptr),
                    I(splits as i32),
                    P(a.sinks.ptr),
                    P(self.o.ptr),
                    I(32),
                    I(512),
                    P(self.freq[compressed as usize].ptr),
                    I(c.rope_dim as i32),
                    I(m.pos as i32),
                ],
            )?;
        }
        let (q, s, _) = a.weights[1].ptrs(0);
        if self.pipe {
            g.launch(self.k["tp_oa_send"], (512, 1, 1), 256, 0, &[
                P(q), P(self.o.ptr), P(self.r.ptr + 16384), P(s), P(m.r.ptr + 16384),
            ])?;
            g.record(self.peer_ready, false)?;
        } else {
            g.launch(
                self.k["gemv_q8g_bf"],
                (1024, 1, 1),
                128,
                0,
                &[P(q), P(self.o.ptr), P(self.r.ptr + 16384), I(4096), I(4096), I(1024), I(4096), P(s)],
            )?;
        }
        m.g.bind();
        Ok(())
    }

    pub(super) fn shared(&self) -> bool {
        self.shared_stage.is_some()
    }
    pub(super) fn stage_shared<'a>(&'a self, main: &Gpu, li: usize, l: &DLayer) -> Result<[&'a DMat; 3]> {
        let dst = self.shared_stage.as_ref().unwrap();
        let peer = self.layers[li].shared.as_ref().unwrap();
        for (i, w) in [&l.sh_gate, &l.sh_up, &l.sh_down].into_iter().enumerate() {
            Self::assemble(main, &dst[i], w, &peer[i])?;
        }
        Ok([&dst[0], &dst[1], &dst[2]])
    }
    fn gate_up(g: &Gpu, k: Kernel, gate: &DMat, up: &DMat, x: u64, h: u64, limit: f32) -> Result<()> {
        let (gw, gs, _) = gate.ptrs(0);
        let (uw, us, _) = up.ptrs(0);
        g.launch(
            k,
            ((gate.rows / 4) as u32, 1, 1),
            128,
            0,
            &[P(gw), P(gs), P(uw), P(us), P(x), P(h), I(gate.rows as i32), I(gate.cols as i32), F(limit)],
        )
    }
    // Keep the unsplit kernel choice for 1152 rows. Automatic dispatch would
    // switch to split-K here, changing the summation order of the gate and up.
    pub(super) fn shared_batch(&self, m: &GpuModel, li: usize, x: u64, a: u64, t: usize) -> Result<()> {
        anyhow::ensure!((2..=crate::handoff::DELTA_ROWS).contains(&t), "invalid shared TP batch");
        let wide = m.wide_q8(t);
        if t > crate::handoff::MAXT && wide.is_none() {
            let first = t.div_ceil(2);
            let off = (first * m.m.cfg.dim * 4) as u64;
            self.shared_batch(m, li, x, a, first)?;
            return self.shared_batch(m, li, x + off, a + off, t - first);
        }
        let l = &m.layers[li];
        let peer = self.layers[li].shared.as_ref().unwrap();
        let (name, rpb) = if let Some(kernel) = wide { kernel } else if m.q8r4 && t == 2 { ("gemv_q8r4_pair", 16) } else if m.q8r4 && t == 4 { m.quad_kernel() } else if m.q8r4 { ("gemv_q8r4", 16) } else { ("gemv_q8r", 4) };
        let project = |g: &Gpu, k: Kernel, w: &DMat, src: u64, dst: u64| {
            let (q, s, _) = w.ptrs(0);
            g.launch(
                k,
                (w.rows as u32 / rpb, 1, 1),
                128,
                0,
                &[
                    P(q),
                    P(src),
                    P(dst),
                    I(w.rows as i32),
                    I(w.cols as i32),
                    I(t as i32),
                    I(w.cols as i32),
                    I((w.rows * 2) as i32),
                    P(s),
                ],
            )
        };
        let gate = m.tmp.ptr;
        let up = gate + (t * 2304 * 4) as u64;
        let h = up + (t * 2304 * 4) as u64;
        self.fork(&m.g)?;
        self.g.dtod(self.verify.ptr, x, t * 5120 * 4)?;
        project(&self.g, self.k[name], &peer[0], self.verify.ptr, gate + 4608)?;
        project(&self.g, self.k[name], &peer[1], self.verify.ptr, up + 4608)?;
        m.g.bind();
        project(&m.g, m.k[name], &l.sh_gate, x, gate)?;
        project(&m.g, m.k[name], &l.sh_up, x, up)?;
        self.join(&m.g)?;
        let activate = || {
            m.g.launch(
                m.k["swiglu"],
                (9, t as u32, 1),
                256,
                0,
                &[P(gate), P(up), I(2304), P(0), P(h), I(2304), F(m.m.cfg.swiglu_limit)],
            )
        };
        activate()?;
        self.fork(&m.g)?;
        self.g.dtod(self.verify.ptr, h, t * 2304 * 4)?;
        project(&self.g, self.k[name], &peer[2], self.verify.ptr, a + 10240)?;
        m.g.bind();
        project(&m.g, m.k[name], &l.sh_down, h, a)?;
        self.join(&m.g)?;
        if self.check {
            let got = m.g.download::<u32>(a, t * 5120)?;
            let [wg, wu, wd] = self.stage_shared(&m.g, li, l)?;
            m.gemv_t(wg, x, gate, t)?;
            m.gemv_t(wu, x, up, t)?;
            activate()?;
            m.gemv_t(wd, h, a, t)?;
            let want = m.g.download::<u32>(a, t * 5120)?;
            anyhow::ensure!(
                got == want && want.iter().all(|b| f32::from_bits(*b).is_finite()),
                "shared TP verification mismatch layer={li} n={t}"
            );
            if li + 1 == m.m.cfg.n_layers {
                eprintln!("shared TP verification exact n={t}");
            }
        }
        Ok(())
    }

    // Start the peer half after route publication, overlapping the local routed experts.
    // The attention scratch is idle until the next layer.
    pub(super) fn shared_begin(&self, m: &GpuModel, li: usize, x: u64, h: u64) -> Result<()> {
        let peer = self.layers[li].shared.as_ref().unwrap();
        self.fork(&m.g)?;
        self.g.dtod(self.verify.ptr, x, 5120 * 4)?;
        Self::gate_up(
            &self.g,
            self.k["gemv_q8r_gu"],
            &peer[0],
            &peer[1],
            self.verify.ptr,
            self.r.ptr + 4608,
            m.m.cfg.swiglu_limit,
        )?;
        self.g.dtod(h + 4608, self.r.ptr + 4608, 4608)?;
        self.g.record(self.peer_ready, false)?;
        m.g.bind();
        Ok(())
    }
    pub(super) fn shared_finish(&self, m: &GpuModel, li: usize, x: u64, h: u64, a: u64) -> Result<()> {
        let l = &m.layers[li];
        let peer = self.layers[li].shared.as_ref().unwrap();
        let k = m.k["gemv_q8r_gu"];
        Self::gate_up(&m.g, k, &l.sh_gate, &l.sh_up, x, h, m.m.cfg.swiglu_limit)?;
        m.g.dtod(self.r.ptr, h, 4608)?;
        self.fork(&m.g)?;
        self.gemv(&peer[2], self.r.ptr, self.a.ptr)?;
        self.g.dtod(a + 10240, self.a.ptr, 10240)?;
        m.g.bind();
        m.g.wait(self.peer_ready, false)?;
        m.gemv(&l.sh_down, h, a)?;
        self.join(&m.g)?;
        if self.check {
            let got = m.g.download::<u32>(a, 5120)?;
            let [gate, up, down] = self.stage_shared(&m.g, li, l)?;
            Self::gate_up(&m.g, k, gate, up, x, h, m.m.cfg.swiglu_limit)?;
            m.gemv(down, h, a)?;
            let want = m.g.download::<u32>(a, 5120)?;
            anyhow::ensure!(
                got == want && want.iter().all(|b| f32::from_bits(*b).is_finite()),
                "shared TP mismatch layer={li} pos={}",
                m.pos
            );
            if li + 1 == m.m.cfg.n_layers {
                eprintln!("shared TP exact pos={}", m.pos);
            }
        }
        Ok(())
    }

    pub(super) fn send_main_oa(&self, m: &GpuModel, li: usize) -> Result<()> {
        let (q, s, _) = m.layers[li].o_a.ptrs(0);
        m.g.launch(m.k["tp_oa_send"], (512, 1, 1), 256, 0, &[
            P(q), P(m.o.ptr), P(m.r.ptr), P(s), P(self.r.ptr),
        ])
    }

    pub(super) fn output(&self, m: &GpuModel, li: usize) -> Result<()> {
        if self.pipe {
            // The peer event was recorded after its O-A launch in attend().
            // Each O-A block publishes eight rows to both GPUs. Each O-B
            // needs both halves, so keep both stream dependencies.
            self.fork(&m.g)?;
            let (q, s, _) = self.layers[li].weights[2].ptrs(0);
            self.g.launch(self.k["tp_ob_send"], (320, 1, 1), 256, 0, &[
                P(q), P(self.r.ptr), P(m.a.ptr + 10240), P(s),
            ])?;
            m.g.bind();
            m.g.wait(self.peer_ready, false)?;
        } else {
            // Exchange O-A halves, preserve the original per-row dot product order.
            // Each wait depends only on the other rank's pre-exchange work.
            if self.push {
                self.g.dtod(m.r.ptr + 16384, self.r.ptr + 16384, 16384)?;
                m.g.dtod(self.r.ptr, m.r.ptr, 16384)?;
            }
            self.g.record(self.peer_ready, false)?;
            self.fork(&m.g)?;
            if !self.push {
                self.g.dtod(self.r.ptr, m.r.ptr, 16384)?;
            }
            self.gemv(&self.layers[li].weights[2], self.r.ptr, self.a.ptr)?;
            self.g.dtod(m.a.ptr + 10240, self.a.ptr, 10240)?;
            m.g.bind();
            m.g.wait(self.peer_ready, false)?;
            if !self.push {
                m.g.dtod(m.r.ptr + 16384, self.r.ptr + 16384, 16384)?;
            }
        }
        m.gemv(&m.layers[li].o_b, m.r.ptr, m.a.ptr)?;
        self.join(&m.g)?;
        // The remaining normalization and routing cover the wake transfer.
        #[cfg(target_os = "linux")]
        if m.xch_dev != 0 && crate::handoff::warm_request() {
            m.g.write_value(m.xch_dev + crate::handoff::USB_WAKE as u64,
                            m.seq_base + m.cur_visit as u32 + 1)?;
        }
        if self.check {
            self.check_output(m, li)?;
        }
        Ok(())
    }

    // Diagnostic only: compare the full attention output on identical inputs,
    // independently of MoE placement, sampling and changes to later tokens.
    fn check_output(&self, m: &GpuModel, li: usize) -> Result<()> {
        let g = &m.g;
        let l = &m.layers[li];
        let c = &m.m.cfg;
        let compressed = m.m.layers[li].ratio > 0;
        let n = if compressed { m.topk_k } else { 0 };
        let comp = if n > 0 {
            m.layers[m.comp_src].comp_cache.as_ref().unwrap().ptr
        } else {
            0
        };
        let got = g.download::<u32>(m.a.ptr, c.dim)?;
        let qb = self.prefill_weights(g, li, 0, &l.q_b)?;
        m.gemv(qb, m.qr.ptr, m.q.ptr)?;
        m.rope(m.q.ptr, 64, 512, compressed, m.pos, false)?;
        if let Some(cake) = &m.cake {
            // Read the original packed KV, independently of the mirror, and
            // evaluate all heads together before checking the final projection.
            cake.decode(g, m.q.ptr, l.window.ptr, m.tokp.ptr, c.window, comp,
                m.comp_idx.ptr, n, n, l.sinks.ptr, m.o.ptr, 1, &m.attn_part, 64)?;
            m.rope(m.o.ptr, 64, 512, compressed, m.pos, true)?;
            m.fake_fp8(m.o.ptr, 64 * 512)?;
        } else {
            let s = (c.window + n).div_ceil(32);
            g.launch(
                m.k["sparse_attn_tile"],
                (1, 4, s as u32),
                256,
                0,
                &[
                    P(m.q.ptr),
                    P(l.window.ptr),
                    P(m.tokp.ptr),
                    I(c.window as i32),
                    P(comp),
                    P(m.comp_idx.ptr),
                    I(n as i32),
                    P(m.attn_part.ptr),
                    I(64),
                    I(512),
                    F(1. / 512f32.sqrt()),
                ],
            )?;
            let freq = if compressed { m.freqs.1.ptr } else { m.freqs.0.ptr };
            g.launch(
                m.k["sparse_attn_merge_rf"],
                (1, 64, 1),
                256,
                0,
                &[
                    P(m.attn_part.ptr),
                    I(s as i32),
                    P(l.sinks.ptr),
                    P(m.o.ptr),
                    I(64),
                    I(512),
                    P(freq),
                    I(c.rope_dim as i32),
                    I(m.pos as i32),
                ],
            )?;
        }
        let (q, d, _) = self.prefill_weights(g, li, 1, &l.o_a)?.ptrs(0);
        g.launch(
            m.k["gemv_q8g_bf"],
            (2048, 1, 1),
            128,
            0,
            &[P(q), P(m.o.ptr), P(m.r.ptr), I(8192), I(4096), I(1024), I(4096), P(d)],
        )?;
        m.gemv(self.prefill_weights(g, li, 2, &l.o_b)?, m.r.ptr, m.a.ptr)?;
        let want = g.download::<u32>(m.a.ptr, c.dim)?;
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b || !f32::from_bits(*a).is_finite()) {
            bail!(
                "TP mismatch pos={} layer={li} index={i} got={} expected={}",
                m.pos,
                f32::from_bits(got[i]),
                f32::from_bits(want[i])
            );
        }
        if li + 1 == c.n_layers {
            eprintln!("TP exact pos={} layers={} width={}", m.pos, c.n_layers, c.dim);
        }
        Ok(())
    }
}
