//! Encoder layers process every prompt row. V4.1 Flash decoder bounded
//! replay truncates local attention to the final window by default. The
//! full dependency cone is available with DSX_DECODER_REPLAY=0. Both use
//! the full compressed history from the encoder. Verification and all-logit
//! evaluation never truncate prompt rows.
//!
//! Dense weights are dequantized to f16 per layer and multiplied with cuBLAS (f32 accumulation). Routed experts
//! run as one grouped GEMM per expert over the tokens routed to it; experts resident on no GPU are copied in from
//! the RAM arena (hugepage, full PCIe speed) or the mmapped file, split between the main GPU and the aux GPUs whose
//! links are as fast (`AuxPrefill::stream`) in proportion to their link bandwidth.

use super::*;
mod scratch;
mod merged;
mod phase;
use scratch::{Overlay, Scratch};
use super::packed::Span;
use crate::gguf::GType;
use crate::experts::{DirectReader, LayerBuffer};

struct LayerPipe {
    ready: std::sync::mpsc::Receiver<LayerBuffer>,
    recycle: std::sync::mpsc::Sender<LayerBuffer>,
    wait: std::time::Duration,
    tail_reader: Option<DirectReader>,
}


impl LayerPipe {
    // The two buffers are also the queue credits. At most one layer can run
    // ahead of the GPU. Dropping the consumer releases a blocked producer.
    fn start<'scope>(
        sc: &'scope std::thread::Scope<'scope, '_>,
        m: &'scope Model,
        visits: Vec<usize>,
        plan: Vec<Vec<usize>>,
        tn: usize,
        tail_reader: Option<DirectReader>,
    ) -> Result<Self> {
        let (send, ready) = std::sync::mpsc::channel();
        let (recycle, free) = std::sync::mpsc::channel();
        for _ in 0..2 {
            let buffer = LayerBuffer::new(m, &plan)?;
            recycle.send(buffer).map_err(|_| anyhow::anyhow!("prefetch queue closed"))?;
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;

        let selective = tail_reader.is_some();
        sc.spawn(move || {
            let reader = match &m.src {
                crate::model::Source::Gguf(g) => DirectReader::open(g).ok(),
                _ => None,
            };
            let mut bytes = 0;
            let mut read = std::time::Duration::ZERO;
            for li in visits {
                if selective && li > m.cfg.cand_layer { break; }
                let Ok(mut buffer) = free.recv() else { return };
                let start = std::time::Instant::now();
                bytes += pool.install(|| buffer.fill(m, li, &plan[li], reader.as_ref()));
                read += start.elapsed();
                if send.send(buffer).is_err() { return; }
            }
            eprintln!("layer prefetch: {tn} tokens, {:.2} GB, {:.3} s loading", bytes as f64 / 1e9, read.as_secs_f64());
        });
        Ok(Self { ready, recycle, wait: Default::default(), tail_reader })
    }
}

/// Short prompts touch only a subset of experts. Gather misses after routing
/// into a single reusable pinned buffer instead of faulting each mmap on upload.
struct RoutedReads {
    buffer: LayerBuffer,
    reader: DirectReader,
    pool: rayon::ThreadPool,
    bytes: usize,
    elapsed: std::time::Duration,
}

/// prefill weight expansion to f16: the 8-wide kernel for the IQ codebook types (GGUF blocks or repacked), else
/// dequant_f16; same arguments
fn dq_iq8(ty: i32, cols: usize) -> bool {
    matches!(ty, 16 | 17 | 19 | 22 | 2016 | 2017 | 2019 | 2022) && cols % 256 == 0
}
pub(crate) fn dq_kernel(k: &std::collections::HashMap<&'static str, crate::gpu::Kernel>, ty: i32, cols: usize) -> crate::gpu::Kernel {
    k[if dq_iq8(ty, cols) { "dequant_f16_iq8" } else { "dequant_f16" }]
}
/// T16 experts in prefill: y = had(had(x * suh) @ W_inner) * svh, done on the activations around one GEMM.
/// `x16` [nt][k] f16 (left as is unless `tx16` == `x16`), `tx16` scratch [nt][k], `y` [nt][n] f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn t16_linear(g: &crate::gpu::Gpu, k: &std::collections::HashMap<&'static str, crate::gpu::Kernel>, ty: i32, w: u64, x16: u64, tx16: u64, w16: u64, y: u64, nt: usize, kin: usize, nout: usize, post: bool) -> Result<()> {
    let (gt, repacked) = if ty >= 2000 { (GType::from_id(ty as u32 - 2000)?, 1) } else { (GType::from_id(ty as u32)?, 0) };
    let k2 = crate::t16::k2(gt).unwrap();
    let tb = crate::t16::trellis_bytes(k2, kin, nout) as u64;
    if t16_warp_had() {
        g.launch(k["t16_pre_warp"], (((kin / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(x16), Arg::P(tx16), Arg::P(w + tb), Arg::I(kin as i32), Arg::I(nt as i32)])?;
    } else {
        g.launch(k["t16_pre"], ((kin / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(x16), Arg::P(tx16), Arg::P(w + tb), Arg::I(kin as i32)])?;
    }
    g.launch(k[if t16_specialized_dq() { "dequant_t16_f16_specialized" } else { "dequant_t16_f16" }], ((kin as u32).div_ceil(512), (nout / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(w), Arg::P(w16), Arg::I(nout as i32), Arg::I(kin as i32), Arg::I(repacked)])?;
    g.gemm_f16(tx16, w16, y, nt, kin, nout, nout)?;
    if post && t16_warp_had() {
        g.launch(k["t16_post_warp"], (((nout / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(y), Arg::P(w + tb + 2 * kin as u64), Arg::I(nout as i32), Arg::F(t16_gain(nout < kin, k2)), Arg::I(nt as i32)])?;
    } else if post {
        g.launch(k["t16_post"], ((nout / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(y), Arg::P(w + tb + 2 * kin as u64), Arg::I(nout as i32), Arg::F(t16_gain(nout < kin, k2))])?;
    }
    Ok(())
}

fn t16_warp_had() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_WARP_HAD").is_ok_and(|v| v == "1"))
}
fn t16_specialized_dq() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_SPECIALIZED_DQ").is_ok_and(|v| v == "1"))
}
fn t16_fused_post_gu() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_FUSED_POST_GU").is_ok_and(|v| v == "1"))
}
/// Preserve diagnostic builds using an archived kernel image when new experiments are disabled.
pub(crate) fn load_optional_kernels(g: &Gpu, k: &mut std::collections::HashMap<&'static str, crate::gpu::Kernel>) -> Result<()> {
    if t16_warp_had() {
        for name in ["t16_pre_warp", "t16_post_warp"] { k.insert(name, g.kernel(name)?); }
    }
    if t16_fused_post_gu() { k.insert("t16_post_gu_warp", g.kernel("t16_post_gu_warp")?); }
    if t16_specialized_dq() { k.insert("dequant_t16_f16_specialized", g.kernel("dequant_t16_f16_specialized")?); }
    Ok(())
}
/// experiment: extra output gain on T16 matrices in prefill, per role and bits x 2, e.g. DSX_T16_GAIN=gu4=1.06,dn5=1.02
/// (gu = gate and up, dn = down; k2 3 / 4 / 5 = 1.5 / 2 / 2.5 bits). Default 1: the shipped gain is baked into svh.
fn t16_gain(gate_up: bool, k2: usize) -> f32 {
    static G: std::sync::OnceLock<Vec<(bool, usize, f32)>> = std::sync::OnceLock::new();
    let g = G.get_or_init(|| {
        std::env::var("DSX_T16_GAIN").unwrap_or_default().split(',').filter_map(|it| {
            let (rk, v) = it.split_once('=')?;
            let gu = rk.starts_with("gu");
            Some((gu, rk[2..].parse().ok()?, v.parse().ok()?))
        }).collect()
    });
    g.iter().find(|e| e.0 == gate_up && e.1 == k2).map_or(1.0, |e| e.2)
}

/// T16 ids: 1010-1012 stored layout (streamed from RAM or the file), 3010-3012 repacked (GPU store, 2000 + id)
pub(crate) fn is_t16(ty: i32) -> bool {
    (1010..=1012).contains(&ty) || (3010..=3012).contains(&ty)
}

pub(crate) fn dq_grid(ty: i32, rows: usize, cols: usize) -> (u32, u32, u32) {
    let per = if dq_iq8(ty, cols) { 8 } else { 1 };
    (((cols / per) as u32).div_ceil(256), rows as u32, 1)
}

/// staging buffers for streamed experts (copies run ahead of compute by up to NSTAGE - 1 experts)
const NSTAGE: usize = 4;

/// one staging buffer: any expert's raw gate + up + down (at most 8.5 bits per weight)
fn stage_bytes(c: &crate::model::Config) -> usize {
    3 * c.inter * c.dim / 32 * 34 + 4096
}

/// VRAM an aux GPU's prefill buffers take (placement leaves this free); `stream` adds the expert staging buffers
pub(crate) fn aux_prefill_bytes(c: &crate::model::Config, tmax: usize, stream: bool, phase_pool:bool) -> usize {
    // Reserved-only views get their pages from the aux expert store.
    let loan=if phase_pool {tmax*(10*c.dim+10*c.inter)} else {0};
    tmax * (c.dim * (if scratch::enabled() && tmax*c.dim*2%256==0 {12} else {16}) + c.inter * 10 + 64) + c.inter * c.dim * 2 + (256 << 20) + (if stream { NSTAGE * stage_bytes(c) } else { 0 }) - loan
}

pub struct PrefillBufs {
    pub tmax: usize,
    pub(super) phase_pool:bool,
    pub(super) pp_live:bool,
    pub(super) h: Buf,
    x: Buf,
    a: Buf,
    qr: Scratch,
    pub(super) q: Buf,
    kv: Scratch,
    o: Option<Buf>,
    r: Buf,
    mix_a: Buf,
    pub(super) mix_f: Buf,
    act16: Buf,
    w16: Buf,
    wins: Scratch,
    winidx: Buf,
    pos: Buf,
    lat: Scratch,
    ckv: Scratch,
    csc: Scratch,
    iq: Scratch,
    iw: Scratch,
    score: Buf,
    ns: Buf,
    compidx: Buf,
    comp_visible: std::cell::Cell<usize>,
    keep: Buf,
    pub(super) keep_tail: Buf,
    pub(super) parking: bool,
    pub(super) native_hc: bool,
    pub(super) tmp: Option<Buf>,
    // experts
    gx16: Scratch,
    /// T16: the gathered rows times one matrix's suh, Hadamard-transformed
    tx16: Scratch,
    gg: Scratch,
    gu: Scratch,
    h16: Scratch,
    go: Scratch,
    rows: Buf,
    wrow: Buf,
    estage: [Buf; NSTAGE],
    ev_ready: [crate::gpu::Event; NSTAGE],
    ev_free: [crate::gpu::Event; NSTAGE],
    /// x shipped to the aux GPUs (prefill_moe_aux): the copy's event and pinned f16 staging
    ev_x: crate::gpu::Event,
    x_host: crate::gpu::HostBuf,
    /// pinned staging for small per-layer uploads (positions, index rows), bump-allocated within a pass
    stage: crate::gpu::HostBuf,
    stage_off: std::cell::Cell<usize>,
    out: Scratch,
    logits: Buf,
    attn_tc: crate::attn::SparseAttnTc,
}

/// An aux GPU's share of prefill: its resident experts run there on activations shipped over its link
/// (moving ~42 MB of activations per layer beats moving its ~0.6 GB of weights per layer over an x4 link). An aux GPU
/// with a link as fast as the main GPU's also takes a share of the streamed experts (its own staging buffers, copies
/// on its side stream), so both links carry the arena.
pub struct AuxPrefill {
    x16: Buf,
    rows: Buf,
    wrow: Buf,
    gx16: Scratch,
    /// T16: the gathered rows times one matrix's suh, Hadamard-transformed
    tx16: Scratch,
    gg: Buf,
    gu: Buf,
    h16: Buf,
    go: Buf,
    w16: Buf,
    out: Buf,
    out_host: crate::gpu::HostBuf,
    /// pinned copies of the layer's token rows and weights (uploaded without a host sync)
    idx_host: crate::gpu::HostBuf,
    /// streamed-expert staging and its events (empty when this GPU takes no share of the stream)
    estage: Vec<Buf>,
    ev_ready: Vec<crate::gpu::Event>,
    ev_free: Vec<crate::gpu::Event>,
    /// host -> device GB/s of this GPU's link: its share of the streamed experts
    pub link_gbs: f64,
    k: std::collections::HashMap<&'static str, crate::gpu::Kernel>,
}

impl AuxPrefill {
    /// `stream`: take a share of the streamed experts (link_gbs > 0 weighs it against the main GPU's link)
    pub fn new(g1: &Gpu, m: &Model, tmax: usize, stream: bool, link_gbs: f64, phase_pool:bool) -> Result<AuxPrefill> {
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let mut k = std::collections::HashMap::new();
        for n in ["gather_h", "dequant_f16", "dequant_f16_iq8", "swiglu_rows_f16", "scatter_add", "fwht_rows_f16", "add_noise_rows", "dequant_t16_f16", "t16_pre", "t16_post"] {
            k.insert(n, g1.kernel(n)?);
        }
        load_optional_kernels(g1, &mut k)?;
        // Both gathered inputs are dead after the gate/up pair. Down
        // reads only h16 and writes go, then scatter consumes go.
        let loan=|bytes| if phase_pool {g1.reserve_vm(bytes,false)} else {g1.alloc(bytes)};
        let go=loan(tmax*d*4)?;
        let mut input=Overlay::new(&go,0,scratch::enabled());
        let gx16=input.alloc(g1,tmax*d*2)?;
        let tx16=input.alloc(g1,tmax*d*2)?;
        if scratch::enabled() {eprintln!("PP overlay aux: saved {} bytes",input.saved());}
        let group = merged::capacity(phase_pool);
        Ok(AuxPrefill {
            x16: loan(group * tmax * d * 2)?,
            rows: g1.alloc(group * tmax * 8 * 4)?,
            wrow: g1.alloc(group * tmax * 8 * 4)?,
            gx16,
            tx16,
            gg: loan(tmax * inter * 4)?,
            gu: loan(tmax * inter * 4)?,
            h16: loan(tmax * inter * 2)?,
            go,
            w16: g1.alloc(inter * d * 2)?,
            out: loan(group * tmax * d * 4)?,
            out_host: crate::gpu::HostBuf::new(tmax * d * 4)?,
            idx_host: crate::gpu::HostBuf::new(group * tmax * 8 * 4 * 2)?,
            estage: if stream { (0..NSTAGE).map(|_| g1.alloc(stage_bytes(c))).collect::<Result<_>>()? } else { vec![] },
            ev_ready: if stream { (0..NSTAGE).map(|_| g1.event()).collect::<Result<_>>()? } else { vec![] },
            ev_free: if stream { (0..NSTAGE).map(|_| g1.event()).collect::<Result<_>>()? } else { vec![] },
            link_gbs,
            k,
        })
    }
}

/// One GPU's routed-expert work for a prefill layer: its buffers, store and staging (queue_expert enqueues one expert)
struct ExpQueue<'a> {
    g: &'a Gpu,
    k: &'a std::collections::HashMap<&'static str, crate::gpu::Kernel>,
    /// gathers the expert's token rows of x into gx16 (f32 x on the main GPU, f16 x16 on an aux GPU)
    gather: &'static str,
    x: u64,
    rows: u64,
    wrow: u64,
    gx16: u64,
    tx16: u64,
    gg: u64,
    gu: u64,
    h16: u64,
    go: u64,
    w16: u64,
    out: u64,
    store: Option<&'a crate::experts::GpuExperts>,
    estage: &'a [Buf],
    ev_ready: &'a [crate::gpu::Event],
    ev_free: &'a [crate::gpu::Event],
    nstaged: usize,
}

impl ExpQueue<'_> {
    /// the side stream must not overwrite a staging buffer before the main stream reaches this layer's experts
    fn start(&self) -> Result<()> {
        for e in self.ev_free {
            self.g.record(*e, false)?;
        }
        Ok(())
    }
}

/// DSX_NOISE=A-B:REL (sensitivity probe, prefill path): every routed expert output of layers A..=B gets Gaussian noise
/// of REL x its per-token RMS before it is added
fn noise_rel(li: usize) -> Option<f32> {
    static N: std::sync::OnceLock<Option<(usize, usize, f32)>> = std::sync::OnceLock::new();
    let n = N.get_or_init(|| {
        let v = std::env::var("DSX_NOISE").ok()?;
        let (r, rel) = v.split_once(':')?;
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        Some((a.parse().ok()?, b.parse().ok()?, rel.parse().ok()?))
    });
    n.and_then(|(a, b, rel)| (li >= a && li <= b).then_some(rel))
}

/// DSX_STREAM_MAIN_W=x: the main GPU's link counts x times its own speed when streamed experts are split between it
/// and the streaming aux GPUs. Default 2: an aux GPU also computes its resident experts (twice the main GPU's on 2x
/// RTX 3090), and on PCIe 3.0 x16 links an expert's compute costs about as much as its copy; best of 1-3 on an 8K
/// prompt (warm prefill 15.6 s streaming on the main GPU alone, 14.4-15.4 s at 1, 12.9-13.3 s at 2, 13.5 s at 3)
/// chunks longer than this (DSX_PREFILL_CPU_MAX_N, default 512) stream every expert: on .102 the CPU share helped at
/// 60-300 tokens (server turns 1137 -> 738 ms, 2227 -> 1698 ms), was 2% slower at 1024 and 5-20% slower at 2048-3000
/// (few experts have few tokens there, the x download stalls the stream, and the CPU competes for DRAM with the link)
fn prefill_cpu_max_n() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PREFILL_CPU_MAX_N").ok().and_then(|v| v.parse().ok()).unwrap_or(512))
}

/// DSX_PREFILL_CPU=0: prefill streams every expert no GPU holds (no CPU share)
fn prefill_cpu() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PREFILL_CPU").map_or(true, |v| v != "0"))
}

/// DSX_PRE_CPU_US: the CPU's estimated time for one expert and one token in prefill (default 200: 1.2 ms per 6-expert
/// token at 14 threads on .102); more tokens scale by pre_cpu_cost
fn pre_cpu_us() -> f64 {
    static P: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PRE_CPU_US").ok().and_then(|v| v.parse().ok()).unwrap_or(200.0))
}

/// An expert's CPU cost for nt tokens in units of one token's: the multi-token kernel decodes each tile once per up to
/// 8 tokens (t16k::gemv_multi; cpubench t16 at 14 threads on .102: x1.18 at 2 tokens, x1.67 at 4, x2.66 at 8, x5.29
/// at 16), linear in between and beyond
fn pre_cpu_cost(nt: usize) -> f64 {
    const P: [(f64, f64); 5] = [(1.0, 1.0), (2.0, 1.18), (4.0, 1.67), (8.0, 2.66), (16.0, 5.29)];
    let x = nt as f64;
    for w in P.windows(2) {
        if x <= w[1].0 {
            return w[0].1 + (x - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1);
        }
    }
    P[4].1 + (x - 16.0) * (P[4].1 - P[3].1) / 8.0
}

/// tokens per pass of the decode kernels over prefill's few-token resident experts
const PRE_DEV_TB: usize = 64;

/// DSX_PRE_DEV_NT: resident experts with at most this many tokens in a prefill chunk run on decode's T16 kernels (0 =
/// off, the default: on .102 at 60-1024 tokens it was no faster, the dequant overlapping the link's copies, and the
/// int8 activations cost KL 0.1965 -> 0.2010). At 6: dequant + GEMM costs ~110 us per expert (three f16 copies of the weights at ~640 GB/s) plus ~10
/// launches; the decode kernels read the expert's ~7.4 MB once per token, ~15 us each
fn pre_dev_nt() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PRE_DEV_NT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn stream_main_weight() -> f64 {
    static W: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DSX_STREAM_MAIN_W").ok().and_then(|v| v.parse().ok()).unwrap_or(2.0))
}

pub(crate) const SUB: usize = 256; // indexer queries per pass (bounds the [queries][positions] score matrix)

impl PrefillBufs {
    fn attn_out(&self) -> u64 { self.o.as_ref().map_or(self.q.ptr, |b| b.ptr) }
    fn tmp_ptr(&self) -> u64 { self.tmp.as_ref().map_or(self.q.ptr, |b| b.ptr) }
    // The few-token resident path uses tmp after the shared FFN has
    // produced out. Never let this scratch reach the still-live sum.
    fn tmp_bytes(&self) -> usize {
        let start=self.tmp_ptr();
        let cap=self.tmp.as_ref().map_or(self.q.bytes, |b| b.bytes);
        self.out.ptr.checked_sub(start).map_or(cap,|offset|cap.min(offset as usize))
    }

    /// `cone`: the decoder rows the final chunk holds (`GpuModel::cone`)
    pub fn new(g: &Gpu, m: &Model, tmax: usize, max_ctx: usize, cone: usize, phase_pool:bool, single_pool:bool) -> Result<PrefillBufs> {
        let c = &m.cfg;
        let tmax = tmax.max(1);
        let f = |n: usize| g.alloc(n * 4);
        let hq = c.n_heads * c.head_dim;
        let max_in = hq.max(c.hc * c.dim).max(6144);
        let max_w = (32768 * 1280).max(c.dim * 8192).max(25600 * 6144).max(c.n_experts * c.dim);
        let nb = max_ctx / c.cand_block + 1;
        // The decoder mask and the grouped encoder parking area are not
        // live together. Size for three native BF16 tiles even at short ctx.
        let tail_stride = if single_pool {
            nb.max(super::packed::native_stride(3, c.hc, c.dim))
        } else { nb };
        let reuse = std::env::var("DSX_PREFILL_REUSE_BUFFERS").is_ok_and(|v| v == "1");
        // Decode uses the first MAXT rows only. The R overlay stays fully
        // backed: its Q and KV views have nonzero offsets even in decode.
        let loan=|stride:usize| {
            if phase_pool {g.reserve_prefix(tmax*stride,crate::handoff::DELTA_ROWS.min(tmax)*stride)}
            else {g.alloc(tmax*stride)}
        };
        let q=loan(4 * if reuse {hq.max(25600.max(c.n_experts))} else {hq})?;
        let r=f(tmax*c.o_groups*c.o_lora)?;
        // Q is dead during MoE, except its prefix for router logits and
        // the FP8 input copy of the shared expert. Keep out last.
        let mut moe=Overlay::new(&q,tmax*c.dim.max(c.n_experts)*4,scratch::enabled());
        // Output projection consumes attention output only after the
        // last index, window and Q projection read in this span.
        let mut att=Overlay::new(&r,0,scratch::enabled());
        let buffers=PrefillBufs {
            tmax, phase_pool, pp_live:false,
            h: loan(4*c.hc*c.dim)?,
            x: loan(4*c.dim)?,
            a: loan(4*c.dim)?,
            qr: att.alloc(g, tmax * c.q_lora * 4)?,

            kv: att.alloc(g, tmax * c.head_dim * 4)?,
            // Attention CTAs own disjoint token/head slices and load their Q into registers
            // before writing O. Split-K small attention writes O only in its later merge kernel.
            o: if reuse { None } else { Some(f(tmax * hq)?) },

            mix_a: f(tmax * 24)?,
            mix_f: f(tmax * 24)?,
            act16: loan(max_in * 2)?,
            w16: g.alloc(max_w * 2)?,
            wins: att.alloc(g, (c.window + tmax) * c.head_dim * 2)?,
            winidx: g.alloc(tmax * c.window * 4)?,
            pos: g.alloc(tmax * 4)?,
            lat: att.alloc(g, tmax * c.head_dim * 4)?,
            ckv: att.alloc(g, tmax * c.head_dim * 4)?,
            csc: att.alloc(g, tmax * c.head_dim * 4)?,
            iq: att.alloc(g, tmax * c.idx_heads * c.idx_dim * 4)?,
            iw: att.alloc(g, tmax * c.idx_heads * 4)?,
            // Large PP computes Q after indexing when buffer reuse is on.
            // Batched TG holds Q live, but indexes only one row at a time.
            score: f(if reuse && tmax*hq >= SUB*max_ctx { max_ctx } else { SUB*max_ctx })?,
            ns: g.alloc(tmax * 4)?,
            comp_visible: std::cell::Cell::new(usize::MAX),
            compidx: g.alloc(tmax * c.idx_topk * 4)?,
            keep: g.alloc(SUB * nb)?,
            parking: false, native_hc: false,
            keep_tail: if phase_pool {g.reserve_prefix(cone*tail_stride,crate::handoff::DELTA_ROWS.min(cone)*tail_stride)?} else {g.alloc(cone*nb)?},
            // Engram/router scratch is dead before attention Q is projected.
            tmp: if reuse { None } else { Some(f(tmax * 25600.max(c.n_experts))?) },
            gx16: moe.alloc(g, tmax * c.dim * 2)?,
            tx16: moe.alloc(g, tmax * c.dim * 2)?,
            gg: moe.alloc(g, tmax * c.inter * 4)?,
            gu: moe.alloc(g, tmax * c.inter * 4)?,
            h16: moe.alloc(g, tmax * c.inter * 2)?,
            go: moe.alloc(g, tmax * c.dim * 4)?,
            rows: g.alloc(merged::capacity(phase_pool) * tmax * 8 * 4)?,
            wrow: f(merged::capacity(phase_pool) * tmax * 8)?,
            estage: (0..NSTAGE).map(|_| g.alloc(stage_bytes(c))).collect::<Result<Vec<_>>>()?.try_into().map_err(|_| anyhow::anyhow!("estage"))?,
            ev_ready: (0..NSTAGE).map(|_| g.event()).collect::<Result<Vec<_>>>()?.try_into().map_err(|_| anyhow::anyhow!("ev_ready"))?,
            ev_free: (0..NSTAGE).map(|_| g.event()).collect::<Result<Vec<_>>>()?.try_into().map_err(|_| anyhow::anyhow!("ev_free"))?,
            ev_x: g.event()?,
            x_host: crate::gpu::HostBuf::new(tmax * c.dim * 2)?,
            stage: crate::gpu::HostBuf::new(8 << 20)?,
            stage_off: std::cell::Cell::new(0),
            out: moe.alloc(g, tmax * c.dim * 4)?,
            logits: f(crate::handoff::MAXT * c.vocab)?, // [rows][vocab]: a verify pass's logits
            attn_tc: crate::attn::SparseAttnTc::new(g)?,
            q: {
                if scratch::enabled() {eprintln!("PP overlay main: saved {} + {} bytes",moe.saved(),att.saved());}
                q
            },
            r,
        };
        Ok(buffers)
    }
}

fn type_id(t: GType) -> i32 {
    match t {
        GType::Fp8B32 => 1000,
        t => t as u32 as i32,
    }
}

impl GpuModel<'_> {
    // TP enables peer access between the two primary contexts. The peer's
    // x16 is dead after the previous layer's aux sync. Its out buffer stays
    // live through add_inplace until the next ev_x, before aux_begin clears it.
    fn prefill_ship_x(&self, pb: &PrefillBufs, x: u64, n: usize, peer: bool) -> Result<()> {
        let d = self.m.cfg.dim;
        let dst = if peer { self.aux[0].pre.as_ref().unwrap().x16.ptr } else { pb.act16.ptr };
        self.g.launch(self.k["to_f16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I((n * d) as i32)])?;
        if !peer {
            let xh = unsafe { std::slice::from_raw_parts_mut(pb.x_host.host_ptr() as *mut u16, n * d) };
            self.g.dtoh(xh, pb.act16.ptr)?;
        }
        self.g.record(pb.ev_x, false)
    }

    /// Copy expert (li, e)'s raw weights (the arena's copy, else the file's) into staging buffer `base` on `g`'s side
    /// stream once `free` (recorded by the main stream) has passed; the main stream waits for the copy. Returns the
    /// expert's (gate, up, down) device pointers and (gate, down) type ids.
    #[allow(clippy::too_many_arguments)]
    fn stage_expert(&self, layer: Option<&LayerBuffer>, g: &Gpu, li: usize, e: usize, base: u64, free: crate::gpu::Event, ready: crate::gpu::Event) -> Result<(u64, u64, u64, i32, i32)> {
        let ex = &self.m.layers[li].experts[e];
        let (gb, ub, db) = match layer.and_then(|b| b.get(e)).or_else(|| self.arena.and_then(|a| a.get(li, e))) {
            Some([g, u, dn]) => (g, u, dn),
            None => (ex.gate.bytes(), ex.up.bytes(), ex.down.bytes()),
        };
        g.wait(free, true)?;
        g.htod_side(base, gb)?;
        g.htod_side(base + gb.len() as u64, ub)?;
        g.htod_side(base + (gb.len() + ub.len()) as u64, db)?;
        g.record(ready, true)?;
        g.wait(ready, false)?;
        Ok((base, base + gb.len() as u64, base + (gb.len() + ub.len()) as u64, type_id(ex.gate.ty), type_id(ex.down.ty)))
    }

    /// Prepare the aux GPUs for this layer's experts: x (shipped by prefill_ship_x), the token rows and weights, a
    /// zeroed sum. Returns one queue per aux GPU with work (`spans[i]`: its resident experts, then the streamed ones it
    /// was given, so the first copies overlap the resident experts' compute).
    fn prefill_aux_begin<'a>(&'a self, pb: &PrefillBufs, li: usize, n: usize, spans: &[Vec<(usize, usize, usize)>], all_rows: &[i32], all_w: &[f32], peer: bool) -> Result<Vec<(usize, ExpQueue<'a>, Vec<(usize, usize, usize)>)>> {
        let d = self.m.cfg.dim;
        // the host waits for the x copy only (an event), not for the rest of GPU0's queue: a full sync here stalled
        // every layer behind the shared expert while no weights were copying
        self.g.event_sync(pb.ev_x)?;

        let nr = all_rows.len();
        let mut qs = vec![];
        for (i, (a, spans)) in self.aux.iter().zip(spans).enumerate() {
            if spans.is_empty() {
                continue;
            }
            let (g1, gp, s1) = (&a.g, a.pre.as_ref().unwrap(), &a.exp);
            // token rows and weights through pinned memory, so the uploads queue without a host sync (the previous
            // layer's copies are done: prefill_moe synced this GPU before adding its sum)
            let (rows_h, w_h) = unsafe {
                let p = gp.idx_host.host_ptr();
                std::ptr::copy_nonoverlapping(all_rows.as_ptr() as *const u8, p, nr * 4);
                std::ptr::copy_nonoverlapping(all_w.as_ptr() as *const u8, p.add(nr * 4), nr * 4);
                (std::slice::from_raw_parts(p as *const i32, nr), std::slice::from_raw_parts(p.add(nr * 4) as *const f32, nr))
            };
            if !peer {
                anyhow::ensure!(n <= pb.tmax, "host PP staging overflow");
                let xh = unsafe { std::slice::from_raw_parts(pb.x_host.host_ptr() as *const u16, n * d) };
                g1.htod(gp.x16.ptr, xh)?;
            }
            g1.htod(gp.rows.ptr, rows_h)?;
            g1.htod(gp.wrow.ptr, w_h)?;
            g1.memset(gp.out.ptr, n * d * 4)?;
            let (mut list, streamed): (Vec<_>, Vec<_>) = spans.iter().partition(|s| s1.slot_ptrs(li, s.0).is_some());
            anyhow::ensure!(streamed.is_empty() || !gp.estage.is_empty(), "streamed experts given to an aux GPU without staging buffers");
            list.extend(streamed);
            let q = ExpQueue { g: g1, k: &gp.k, gather: "gather_h", x: gp.x16.ptr, rows: gp.rows.ptr, wrow: gp.wrow.ptr, gx16: gp.gx16.ptr, tx16: gp.tx16.ptr, gg: gp.gg.ptr, gu: gp.gu.ptr, h16: gp.h16.ptr, go: gp.go.ptr, w16: gp.w16.ptr, out: gp.out.ptr, store: Some(s1), estage: &gp.estage, ev_ready: &gp.ev_ready, ev_free: &gp.ev_free, nstaged: 0 };
            q.start()?;
            qs.push((i, q, list.into_iter().copied().collect()));
        }
        self.g.bind();
        Ok(qs)
    }

    /// Enqueue one routed expert on `q`'s GPU over its `nt` token rows starting at `off`: weights from the GPU's
    /// store, else staged from the arena; the weighted output is added into q.out.
    fn queue_expert(&self, layer: Option<&LayerBuffer>, q: &mut ExpQueue, li: usize, e: usize, off: usize, nt: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let rot = c.expert_rot[li];
        let g = q.g;
        let rows_p = q.rows + (off * 4) as u64;
        let w_p = q.wrow + (off * 4) as u64;
        g.launch(q.k[q.gather], ((d as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.x), Arg::P(rows_p), Arg::P(q.gx16), Arg::I(d as i32)])?;
        if rot {
            // rotated experts store W.R: rotate the activations (R x, R h), not the weights
            g.launch(q.k["fwht_rows_f16"], ((d / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(q.gx16), Arg::I(d as i32)])?;
        }
        // expert weights on the device: the GPU's store, else copied on its side stream into one of the staging
        // buffers while the main stream computes the previous experts
        let mut staged = None;
        let (gp, up, dp, gt, dt) = match q.store.and_then(|s| s.slot_ptrs(li, e)) {
            Some(p) => p,
            None => {
                let b = q.nstaged % NSTAGE;
                q.nstaged += 1;
                staged = Some(b);
                self.stage_expert(layer, g, li, e, q.estage[b].ptr, q.ev_free[b], q.ev_ready[b])?
            }
        };
        let fused_post = is_t16(gt) && t16_fused_post_gu();
        for (wp, yp) in [(gp, q.gg), (up, q.gu)] {
            if is_t16(gt) {
                t16_linear(g, q.k, gt, wp, q.gx16, q.tx16, q.w16, yp, nt, d, inter, !fused_post)?;
                continue;
            }
            g.launch(dq_kernel(q.k, gt, d), dq_grid(gt, inter, d), 256, 0, &[Arg::I(gt), Arg::P(wp), Arg::P(0), Arg::P(q.w16), Arg::I(inter as i32), Arg::I(d as i32)])?;
            g.gemm_f16(q.gx16, q.w16, yp, nt, d, inter, inter)?;
        }
        if fused_post {
            let ty = if gt >= 2000 { gt - 2000 } else { gt };
            let k2 = crate::t16::k2(GType::from_id(ty as u32)?).unwrap();
            let scale = crate::t16::trellis_bytes(k2, d, inter) as u64 + 2 * d as u64;
            g.launch(q.k["t16_post_gu_warp"], (((inter / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(q.gg), Arg::P(q.gu), Arg::P(gp + scale), Arg::P(up + scale), Arg::P(w_p), Arg::P(q.h16), Arg::I(inter as i32), Arg::I(nt as i32), Arg::F(t16_gain(inter < d, k2)), Arg::F(c.swiglu_limit)])?;
        } else {
        g.launch(q.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.gg), Arg::P(q.gu), Arg::P(w_p), Arg::P(q.h16), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        }
        if rot {
            g.launch(q.k["fwht_rows_f16"], ((inter / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(q.h16), Arg::I(inter as i32)])?;
        }
        if is_t16(dt) {
            t16_linear(g, q.k, dt, dp, q.h16, q.h16, q.w16, q.go, nt, inter, d, true)?;
        } else {
            g.launch(dq_kernel(q.k, dt, inter), dq_grid(dt, d, inter), 256, 0, &[Arg::I(dt), Arg::P(dp), Arg::P(0), Arg::P(q.w16), Arg::I(d as i32), Arg::I(inter as i32)])?;
            g.gemm_f16(q.h16, q.w16, q.go, nt, inter, d, d)?;
        }
        if let Some(rel) = noise_rel(li) {
            g.launch(q.k["add_noise_rows"], (nt as u32, 1, 1), 256, 0, &[Arg::P(q.go), Arg::I(d as i32), Arg::F(rel), Arg::I((li * 1000 + e + 1) as i32)])?;
        }
        g.launch(q.k["scatter_add"], ((d as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.go), Arg::P(rows_p), Arg::P(q.out), Arg::I(d as i32)])?;
        if let Some(b) = staged {
            g.record(q.ev_free[b], false)?;
        }
        Ok(())
    }

    /// y[n][w.rows] = x[n][w.cols] . W^T through f16 tensor cores (W dequantized into pb.w16 first)
    /// upload `src` to `dst` in stream order without blocking the host: copied into the pass's pinned staging first
    /// (blocking upload when the staging is full)
    fn up<T: Copy>(&self, pb: &PrefillBufs, dst: u64, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        let off = pb.stage_off.get();
        if off + bytes > pb.stage.bytes {
            return self.g.htod_sync(dst, src);
        }
        let host = unsafe {
            let p = pb.stage.host_ptr().add(off);
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, p, bytes);
            std::slice::from_raw_parts(p as *const T, src.len())
        };
        pb.stage_off.set((off + bytes).div_ceil(256) * 256);
        self.g.htod(dst, host)
    }

    fn gemm(&self, pb: &PrefillBufs, w: &DMat, x: u64, y: u64, n: usize) -> Result<()> {
        if n <= crate::handoff::MAXT || self.delta_active {
            // a few rows (verify passes, tiny chunks): decode's GEMV with n columns reads the weight once, no f16 copy
            return self.gemv_t(w, x, y, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, 0, w.rows, w.cols, x, w.cols, y, w.rows, n);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.gemm_raw(pb, id, wp, sp, w.rows, w.cols, w.act_fp8, x, y, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(&self, pb: &PrefillBufs, ty: i32, wp: u64, sp: u64, rows: usize, cols: usize, act_fp8: bool, x: u64, y: u64, n: usize) -> Result<()> {
        let g = &self.g;
        let nx = n * cols;
        let mut xin = x;
        if act_fp8 {
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp_ptr()), Arg::I(nx as i32)])?;
            xin = pb.tmp_ptr();
        }
        g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        g.launch(dq_kernel(&self.k, ty, cols), dq_grid(ty, rows, cols), 256, 0, &[Arg::I(ty), Arg::P(wp), Arg::P(sp), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(cols as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, cols, rows, rows)
    }

    pub(super) fn hc_mixes_rows(&self, fnw: &(DMat, Buf, Buf), h: u64, out: u64, n: usize, dots: &str) -> Result<()> {
        let c = &self.m.cfg;
        // Two queries only fill six blocks with the prefill tile. Use 48
        // independent dots with the same lane sums and reduction tree.
        if n == 2 {
            self.g.launch(self.k["hc_dots"], (24, 2, 1), 256, 0, &[
                Arg::P(fnw.0.buf.ptr), Arg::P(h), Arg::P(out), Arg::I((c.hc * c.dim) as i32), Arg::F(c.eps),
            ])?;
        } else {
            // tiled: 4 rows x 4 tokens per block, the same dots as hc_dots
            self.g.launch(self.k[dots], (6, (n as u32).div_ceil(4), 1), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(h), Arg::P(out), Arg::I((c.hc * c.dim) as i32), Arg::F(c.eps), Arg::I(n as i32)])?;
        }
        self.g.launch(self.k["hc_finish_w"], ((n as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(n as i32)])
    }

    pub(super) fn rms_rows(&self, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool) -> Result<()> {
        self.g.launch(self.k["rmsnorm"], (rows as u32, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)])
    }

    pub(super) fn rope_rows(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: u64, rows: usize, inverse: bool) -> Result<()> {
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["rope_pos"], (rows as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(self.m.cfg.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::P(pos), Arg::I(inverse as i32)])
    }

    /// Prefill `tokens` at positions self.pos.. ; `last` = this chunk ends the prompt (run the decoder tail and
    /// return the logits of the final token).
    pub fn prefill_chunk(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool) -> Result<Option<Vec<f32>>> {
        Ok(self.prefill_pass(pb, tokens, last, false)?.map(|mut v| v.pop().unwrap()))
    }

    // In this mode the CPU handles file misses through its prefill channel.
    // Don't advance the separate decode handoff sequence or queue its GPU waits.
    pub(super) fn peer_verify_min(&self) -> Option<usize> {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let n = *MIN.get_or_init(|| std::env::var("DSX_VERIFY_PEER_MIN").ok()
            .and_then(|s| s.parse().ok()).unwrap_or(0));
        (n > 0 && self.tier.is_none() && !self.skip_experts && self.arena.is_some()
            && self.aux.iter().any(|a| a.pre.as_ref().is_some_and(|p| !p.estage.is_empty())))
            .then_some(n)
    }

    /// Feed up to 8 tokens in one pass (speculative-decoding verify) and return the logits after each of them.
    /// Attention runs batched as in prefill; the experts go through the decode handoff (main GPU / aux GPUs / CPU).
    pub(crate) fn greedy_bias(&self, ids: &[u32], penalty: f32) -> Result<Buf> {
        let mut bias = vec![0f32; self.m.cfg.vocab];
        for &id in ids { bias[id as usize] -= penalty; }
        self.g.upload(&bias)
    }

    pub(crate) fn verify_ids(&mut self, pb: &PrefillBufs, tokens: &[u32], bias: Option<&Buf>,
                             penalized: usize, check: bool) -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
        self.defer_logits = !check;
        let result = self.verify_spec(pb, tokens);
        self.defer_logits = false;
        let logits = result?;
        Ok((logits, self.verify_picks(pb, tokens.len(), bias, penalized)?))
    }

    pub(super) fn verify_picks(&self, pb: &PrefillBufs, n: usize, bias: Option<&Buf>, penalized: usize) -> Result<Vec<u32>> {
        anyhow::ensure!(n*4 <= pb.ns.bytes, "verify result scratch");
        self.g.launch(self.k["verify_argmax"], (n as u32,1,1),1024,0,
            &[Arg::P(pb.logits.ptr), Arg::P(bias.map_or(0, |b| b.ptr)), Arg::I(self.m.cfg.vocab as i32),
              Arg::P(pb.ns.ptr), Arg::I(penalized as i32)])?;
        self.g.download(pb.ns.ptr,n)
    }

    pub(crate) fn committed_logits(&self, row: usize) -> Result<Vec<f32>> {
        let v = self.m.cfg.vocab;
        self.g.download(self.pb.as_ref().unwrap().logits.ptr + (row*v*4) as u64,v)
    }

    pub fn verify(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.causal_rows(pb, tokens, tokens.len())
    }

    // All rows update decoder KV. Only the last chunk of a prompt needs
    // a vocabulary projection, and only for its final row.
    pub(super) fn causal_rows(&mut self, pb: &PrefillBufs, tokens: &[u32], heads: usize) -> Result<Vec<Vec<f32>>> {
        self.causal_spans(pb, tokens, heads, &[])
    }

    pub(super) fn causal_spans(&mut self, pb: &PrefillBufs, tokens: &[u32], heads: usize, spans: &[Span]) -> Result<Vec<Vec<f32>>> {
        let limit = if self.delta_active { crate::handoff::DELTA_ROWS } else { crate::handoff::MAXT };
        anyhow::ensure!(!tokens.is_empty() && tokens.len() <= limit && self.worker.is_some(), "invalid causal pass width");
        pb.comp_visible.set(usize::MAX);
        self.verify_t = tokens.len();
        let peer = self.peer_verify_min().is_some();
        if !peer { self.enqueue_aux(tokens.len())?; }
        self.g.bind();
        // A two-row handoff may also be unrelated continuous-batch sessions.
        let pair = self.xch.filter(|_| tokens.len() == 2 && self.batch_rows.is_empty());
        if let Some(x) = pair { x.spec_pair.store(true, std::sync::atomic::Ordering::Release); }
        let r = self.prefill_inner(pb, tokens, true, true, spans, None, &[], heads);
        if let Some(x) = pair { x.spec_pair.store(false, std::sync::atomic::Ordering::Release); }
        self.verify_t = 0;
        if !peer {
            self.seq_base += self.n_visits() as u32;
        } else if let Some(w) = &self.worker {
            use std::sync::atomic::Ordering::Relaxed;
            let decay = crate::handoff::decay();
            for score in w.score.iter() {
                let v = f32::from_bits(score.load(Relaxed));
                if v != 0.0 { score.store(if v < 0.01 { 0.0 } else { v * decay }.to_bits(), Relaxed); }
            }
        }
        Ok(r?.unwrap())
    }

    pub(super) fn prefill_pass(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, all_logits: bool) -> Result<Option<Vec<Vec<f32>>>> {
        self.prefill_inner(pb, tokens, last, all_logits, &[], None, &[], tokens.len())
    }

    pub(super) fn prefill_inner(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, all_logits: bool, spans: &[Span], interleave: Option<&mut dyn FnMut(&mut Self) -> Result<()>>, tiles: &[(Vec<Span>,Vec<u32>)], heads: usize) -> Result<Option<Vec<Vec<f32>>>> {
        // TG uses verify's handoff and never dereferences the MoE
        // views near the end of Q or the aux PP buffers.
        anyhow::ensure!(!pb.phase_pool || pb.pp_live ||
            (self.verify_t>0 && !pb.native_hc && self.peer_verify_min().is_none() && tokens.len()<=crate::handoff::DELTA_ROWS),
            "PP workspace is lent to decode");
        let packed = !spans.is_empty();
        // tiering: prefill is busy time (no page-cache warming or SSD copies beside it)
        if let Some(t) = self.tier {
            t.note_busy();
        }
        // Batch decode publishes ready swaps before launching either GPU.
        // In-flight entries still belong to the CPU for this whole pass.
        if self.batch_rows.is_empty() {
            self.adapt_flush()?;
        }
        if pb.stage_off.get() > 0 {
            // the previous pass's staged uploads may still be in flight
            self.g.sync()?;
            pb.stage_off.set(0);
        }
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, nh, w) = (c.dim, c.hc, c.n_heads, c.window);
        let tn = tokens.len();
        assert!(tn <= pb.tmax);
        let p0 = self.pos;
        let g = &self.g;
        g.bind();
        // ---- per-chunk host tables: positions, window rows (ring slot or W + chunk row)
        let batch = !self.batch_rows.is_empty();
        let mut origin = vec![(0,p0,0);tn];
        for s in spans {
            origin[s.base..s.base+s.len].fill((s.id,s.pos,s.base));
        }
        let posv: Vec<i32> = (0..tn).map(|t| {
            let (_,p0,base) = origin[t];
            if batch && !packed { self.slot_pos(self.batch_rows[t]) as i32 } else { (p0 + t - base) as i32 }
        }).collect();
        g.htod_sync(pb.pos.ptr, &posv)?;
        let mut widx = vec![-1i32; tn * w];
        for t in 0..tn {
            let p = posv[t] as usize;
            let (_,p0,base) = origin[t];
            for i in 0..w {
                let q = p as i64 - (w as i64 - 1) + i as i64;
                if q < 0 {
                    continue;
                }
                let q = q as usize;
                widx[t * w + i] = if batch && !packed { if q == p && !self.batch_sparse { (w+t) as i32 } else { (q%w) as i32 } } else if q >= p0 { (w + base + q - p0) as i32 } else { (q % w) as i32 };
            }
        }
        g.htod_sync(pb.winidx.ptr, &widx)?;
        // ---- image rows of this chunk (chunk-local ranges), embedding + engram history
        self.img_rows.clear();
        for (start, rows) in &self.images {
            let (lo, hi) = (*start.max(&p0), (start + rows.len() / d).min(p0 + tn));
            if lo < hi {
                self.img_rows.push((lo - p0, hi - p0));
            }
        }
        let in_img = |t: usize| self.img_rows.iter().any(|&(lo, hi)| t >= lo && t < hi);
        for (t, &tk) in tokens.iter().enumerate() {
            // image positions take no part in an n-gram (model.py: DEAD)
            let id = self.batch_rows.get(t).copied().unwrap_or(origin[t].0);
            let history = if id == 0 { &mut self.engram_hist } else { &mut self.slots[id-1].hist };
            history.push(if in_img(t) { -1 } else { c.engram_token_map[tk as usize] as i64 });
        }
        for (rows, ids) in tiles {
            anyhow::ensure!(!last && packed && !batch && ids.len()==tn && pb.parking, "invalid encoder tiles");
            for s in rows {
                let h = if s.id == 0 { &mut self.engram_hist } else { &mut self.slots[s.id-1].hist };
                anyhow::ensure!(h.len()==s.pos, "tile history out of order");
                h.extend(ids[s.base..s.base+s.len].iter().map(|&tk| c.engram_token_map[tk as usize] as i64));
            }
        }
        let copies = if pb.native_hc { 1 } else { hc };
        let mut hbuf = vec![0f32; tn * copies * d];
        let mut e = vec![0f32; d];
        for (t, &tk) in tokens.iter().enumerate() {
            let p = posv[t] as usize;
            match self.images.iter().find(|(s, r)| p >= *s && p < s + r.len() / d) {
                Some((s, r)) => e.copy_from_slice(&r[(p - s) * d..(p - s + 1) * d]),
                None => m.embed.dequant(tk as usize, &mut e),
            }
            for k in 0..copies {
                hbuf[(t * copies + k) * d..(t * copies + k + 1) * d].copy_from_slice(&e);
            }
        }
        let raw = if pb.native_hc { pb.keep_tail.ptr + (pb.keep_tail.bytes-tn*d*4) as u64 } else { pb.h.ptr };
        g.htod_sync(raw, &hbuf)?;
        drop(hbuf);
        let mut pre = vec![0f32; tn * 24];
        for t in 0..tn {
            pre[t * 24] = 1.0;
        }
        g.htod_sync(pb.mix_f.ptr, &pre)?;
        // Engram rows depend only on the tokens: gather every Engram layer's rows for the chunk on a helper thread
        // now (layer 1's first), while the GPUs run the layers before them (DSX_ENGRAM_PREFETCH=0: inline, per layer)
        let prefetch = m.engram.is_some() && !c.engram_layers.is_empty() && (batch || packed || std::env::var("DSX_ENGRAM_PREFETCH").map_or(true, |v| v != "0"));
        let hist = if prefetch && !batch && !packed { self.engram_hist.clone() } else { vec![] };
        // Do not hash adjacent requests as a contiguous sequence.
        let hashes: Vec<Vec<u64>> = if packed && prefetch {
            (0..c.engram_layers.len()).map(|e| {
                let mut ids = Vec::new();
                for s in spans.iter().chain(tiles.iter().flat_map(|t| &t.0)) {
                    let h = if s.id == 0 { &self.engram_hist } else { &self.slots[s.id-1].hist };
                    for end in s.pos+1..=s.pos+s.len {
                        ids.extend(m.engram_hashes_for(&h[..end],e));
                    }
                }
                ids
            }).collect()
        } else if batch && prefetch {
            (0..c.engram_layers.len()).map(|e| self.batch_rows.iter().flat_map(|&id| {
                let h = if id == 0 { &self.engram_hist } else { &self.slots[id-1].hist };
                m.engram_hashes_for(h,e)
            }).collect()).collect()
        } else { vec![] };
        let count = 1+tiles.len();
        std::thread::scope(|sc| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            if prefetch {
                let hist = &hist;
                sc.spawn(move || {
                    for eidx in 0..c.engram_layers.len() {
                        for tile in 0..count {
                            let rows = if batch || packed {
                                let size = hashes[eidx].len()/count;
                                gather_ids(m, tn, eidx, &hashes[eidx][tile*size..(tile+1)*size], 0.0)
                            } else { engram_gather(m, hist, tn, eidx) };
                            if tx.send(rows).is_err() {
                                break;
                            }
                        }
                    }
                });
            }
            let mut pipe = None;
            let replay = last && !all_logits && self.replay_enabled() && self.verify_t == 0;
            let delta = last && std::env::var("DSX_ROUTED_READS").as_deref() == Ok("1")
                && if packed { spans.iter().all(|s| s.pos > 0 && s.last) } else { p0 > 0 };
            let routed_limit = if delta {
                std::env::var("DSX_DELTA_ROUTED").ok().and_then(|s| s.parse().ok()).unwrap_or(1024usize).min(1024)
            } else { 0 };
            if (tn >= 512 || (replay && tn >= c.window)) && tn >= routed_limit && self.verify_t == 0 && !self.skip_experts
                && std::env::var("DSX_LAYER_PREFETCH").is_ok_and(|v| v == "1")
            {
                let visits: Vec<_> = (0..self.n_visits()).map(|vi| self.visit(vi).0)
                    .take_while(|&li| last || li <= c.cand_layer).collect();
                let mut plan = vec![Vec::new(); c.n_layers];
                for &li in &visits {
                    plan[li] = (0..c.n_experts).filter(|&e| {
                        !self.exp0.as_ref().is_some_and(|s| s.has(li, e))
                            && !self.aux.iter().any(|a| a.pre.is_some() && a.exp.has(li, e))
                            && !self.arena.is_some_and(|a| a.get(li, e).is_some())
                    }).collect();
                }
                if plan.iter().any(|ids| !ids.is_empty()) {
                    // Size both buffers for all layers, even when the worker
                    // stops at layer 20. Later we reuse one for router misses.
                    let tail_reader = match &m.src {
                        crate::model::Source::Gguf(g) if replay &&
                            std::env::var("DSX_REPLAY_READS").as_deref() != Ok("full")
                            => DirectReader::open(g).ok(),
                        _ => None,
                    };
                    pipe = Some(LayerPipe::start(sc, m, visits, plan, tn*count, tail_reader)?);
                }
            }
            self.prefill_layers(pipe, pb, tn, p0, last, all_logits, prefetch.then_some(&rx), spans, interleave, tiles)
        })?;
        let _ = nh;
        if self.verify_t == 0 || self.delta_active { self.invalidate_index(); }
        if let Some(tp) = &mut self.tp {
            if self.verify_t == 0 || self.delta_active { tp.invalidate_mirror(); }
            else { tp.fresh = false; }
        }
        if packed {
            for s in spans {
                if s.id == 0 { self.pos += s.len*count; } else { self.slots[s.id-1].pos += s.len*count; }
            }
        } else if batch {
            for &id in &self.batch_rows {
                if id == 0 { self.pos += 1; } else { self.slots[id-1].pos += 1; }
            }
        } else { self.pos += tn; }
        if !last {
            self.g.sync()?;
            return Ok(None);
        }
        let _ = all_logits;
        // logits of the final token (or of every token for a verify pass)
        let rows: Vec<usize> = if packed && !all_logits {
            let mut end = 0;
            spans.iter().filter(|s| s.last).map(|s| { end += s.live(w); end-1 }).collect()
        } else if all_logits { (tn-heads..tn).collect() } else { vec![tn - 1] };
        for &t in &rows {
            let off = |base: u64, width: usize| base + (t * width * 4) as u64;
            self.g.launch(self.k["hc_pre"], (1, 1, 1), 256, 0, &[Arg::P(off(pb.h.ptr, hc * d)), Arg::P(off(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(off(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.rms_rows(off(pb.x.ptr, d), &self.out_norm, off(pb.x.ptr, d), d, 1, false)?;
        }
        if (!packed || all_logits) && rows.len() > 1 && rows.len() <= crate::handoff::MAXT {
            // every row of a verify pass (rows 0..tn, contiguous): one pass over the head
            self.gemv_t(&self.head, pb.x.ptr, pb.logits.ptr, rows.len())?;
            if self.defer_logits { return Ok(Some(Vec::new())); }
            let all: Vec<f32> = self.g.download(pb.logits.ptr, rows.len() * c.vocab)?;
            return Ok(Some(all.chunks(c.vocab).map(|r| r.to_vec()).collect()));
        }
        let mut out = vec![];
        for t in rows {
            self.gemv(&self.head, pb.x.ptr + (t * d * 4) as u64, pb.logits.ptr)?;
            out.push(self.g.download(pb.logits.ptr, c.vocab)?);
        }
        Ok(Some(out))
    }

    /// The layers of one prefill chunk; `rx` delivers the prefetched Engram rows (`engram_gather`) in layer order.
    fn prefill_layers(&mut self, mut pipe: Option<LayerPipe>, pb: &PrefillBufs, tn: usize, p0: usize, last: bool, all_logits: bool, rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>, spans: &[Span], mut interleave: Option<&mut dyn FnMut(&mut Self) -> Result<()>>, tiles: &[(Vec<Span>,Vec<u32>)]) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, w) = (c.dim, c.hc, c.window);
        let mut routed = None;
        if pipe.is_none() && self.verify_t == 0 && !self.skip_experts && (16..1024).contains(&tn) && (tn < 512 || (last && (p0 > 0 || !spans.is_empty())))
            && std::env::var("DSX_ROUTED_READS").is_ok_and(|v| v == "1")
        {
            if let crate::model::Source::Gguf(g) = &m.src {
                if let Ok(reader) = DirectReader::open(g) {
                    let plan: Vec<Vec<_>> = (0..c.n_layers).map(|li| {
                        (0..c.n_experts).filter(|&e| {
                            !self.exp0.as_ref().is_some_and(|s| s.has(li, e))
                                && !self.aux.iter().any(|a| a.pre.is_some() && a.exp.has(li, e))
                                && !self.arena.is_some_and(|a| a.get(li, e).is_some())
                        }).collect()
                    }).collect();
                    if plan.iter().any(|ids| !ids.is_empty()) {
                        routed = Some(RoutedReads {
                            buffer: LayerBuffer::new(m, &plan)?,
                            reader,
                            pool: rayon::ThreadPoolBuilder::new().num_threads(12).build()?,
                            bytes: 0,
                            elapsed: Default::default(),
                        });
                    }
                }
            }
        }
        // Full-cone visits shrink by one window per layer. Bounded
        // replay reuses a fixed final window at every decoder layer.
        let nv = self.n_visits();
        let extra = if interleave.is_some() && std::env::var("DSX_PP_TG_STRIDE").as_deref() == Ok("1") {
            std::env::var("DSX_PP_TG_EXTRA").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(4)
        } else { 0 };
        let replay = self.replay_enabled() && last && !all_logits && self.verify_t == 0;
        let rows_at = |vi: usize, li: usize| {
            if li <= c.cand_layer || all_logits { tn }
            else if replay { tn.min(w) }
            else { tn.min((nv-vi)*w) }
        };
        let mut encoder_wait = None;
        let count = tiles.len()+1;
        let bytes = tn*(hc*d*2+24*4);
        let native = pb.native_hc;
        let hbytes = tn*hc*d*2;
        let aux_h = count.saturating_sub(2)*hbytes;
        let need = if native { aux_h + tn*(tiles.len()*24+d)*4 } else { bytes*tiles.len() };
        anyhow::ensure!(need <= pb.keep_tail.bytes, "HC parking overflow");
        let check = if !native && count > 1 && std::env::var_os("DSX_PP_HC_CHECK").is_some() {
            Some(self.g.alloc_zeroed(4)?)
        } else { None };
        let merge = self.merge_supported(pb,tn,count);
        let profile_tail = last && self.verify_t==0 && interleave.is_none()
            && std::env::var("DSX_PP_TAIL_PROFILE").as_deref()==Ok("1");
        let mut held = None;
        for step in 0..nv*count {
            let (vi,tile) = (step/count,step%count);
            let (li, pass) = self.visit(vi);
            let enc = li <= c.cand_layer; // layers 0..=20 see every token
            if !enc && !last {
                break;
            }
            // At a tile boundary after the prior MoE drain. Keep the PP input buffer alive until
            // the normal post-MoE DMA drain; never start another read here.
            let mut early_layer = held.take();
            if let Some(poll) = interleave.as_mut() {
                if step > 0 { poll(self)?; }
                if let Some(p) = pipe.as_ref().filter(|_| tile == 0) {
                    for _ in 0..extra {
                        match p.ready.try_recv() {
                            Ok(layer) => { early_layer = Some(layer); break; }
                            Err(std::sync::mpsc::TryRecvError::Empty) => poll(self)?,
                            Err(_) => anyhow::bail!("layer prefetch stopped at layer {li}"),
                        }
                    }
                }
            }
            let spans = if tile == 0 { spans } else { &tiles[tile-1].0 };
            let hbase = if !native { pb.h.ptr } else if tile < 2 {
                pb.h.ptr + (tile*hbytes) as u64
            } else { pb.keep_tail.ptr };
            let mixbase = if !native || tile==0 { pb.mix_f.ptr } else {
                pb.keep_tail.ptr + (aux_h+(tile-1)*tn*24*4) as u64
            };
            let emb = if native && vi==0 {
                pb.keep_tail.ptr + (pb.keep_tail.bytes-tn*d*4) as u64
            } else { 0 };
            if step > 0 && count > 1 {
                if !native {
                    // The active tile is followed by a circular queue of the
                    // other tiles. Pop its front and push the old active in place.
                    let slot = pb.keep_tail.ptr + (((step-1) % tiles.len()) * bytes) as u64;
                    let len = tn*hc*d;
                    self.g.launch(self.k["pp_swap_hc"], ((len as u32).div_ceil(256),1,1),256,0,&[
                        Arg::P(pb.h.ptr),Arg::P(pb.mix_f.ptr),Arg::P(slot),Arg::I(len as i32),
                        Arg::I((tn*24) as i32),Arg::I((vi>0) as i32),Arg::P(check.as_ref().map_or(0,|b| b.ptr))])?;
                }
                if vi == 0 {
                    // Unrounded embedding input must never pass through BF16.
                    let width = if native { d } else { hc*d };
                    let mut h = vec![0f32; tn*width];
                    let mut mix = vec![0f32; tn*24];
                    for (t,&tk) in tiles[tile-1].1.iter().enumerate() {
                        let row = &mut h[t*width..(t+1)*width];
                        m.embed.dequant(tk as usize,&mut row[..d]);
                        for k in 1..width/d { row.copy_within(..d,k*d); }
                        mix[t*24]=1.;
                    }
                    self.g.htod_sync(if native { emb } else { hbase },&h)?;
                    self.g.htod_sync(mixbase,&mix)?;
                }
                for s in spans {
                    self.g.launch(self.k["pp_tile_meta"], (s.len as u32,1,1),128,0,&[
                        Arg::P(pb.pos.ptr), Arg::P(pb.winidx.ptr), Arg::I(s.base as i32),
                        Arg::I(s.pos as i32), Arg::I(w as i32)])?;
                }
            }
            if self.verify_t > 0 && !self.ev0.is_empty() {
                self.ev(li, 0)?;
            }
            let tail_start = if profile_tail && !enc {
                self.g.sync()?;
                Some(std::time::Instant::now())
            } else { None };
            // eval (logits at every position) needs the decoder on every row
            let limit = if replay { w } else { (nv-vi)*w };
            let (r0,n) = if !enc && !spans.is_empty() {
                let prev = if li == c.cand_layer+1 { usize::MAX } else if replay { w } else { limit+w };
                (0,self.compact_pp(pb,spans,prev,limit)?)
            } else {
                let n = rows_at(vi,li);
                (tn-n,n)
            };
            if replay && li == c.cand_layer+1 {
                // Row metadata stays at the original un-compacted offsets.
                // Once clipped, the same table is valid for all late layers.
                // Short continuations (< W) still have valid prior ring KV.
                let clip = |base:usize| self.g.launch(self.k["pp_replay_mask"],
                    (w as u32,1,1),128,0,&[Arg::P(pb.winidx.ptr),Arg::I(base as i32),Arg::I(w as i32)]);
                if spans.is_empty() {
                    if n == w {clip(r0)?;}
                } else {
                    for base in spans.iter().filter_map(|s| s.replay_base(w)) {
                        clip(base)?;
                    }
                }
                eprintln!("decoder replay: rows={n} window={w} routed={}",routed.is_some());
            }
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.cur_lora = self.lp.as_ref().and_then(|g| g.lora(li, pass));
            if let Some(p) = self.lp.as_ref().and_then(|g| g.enters(vi)) {
                let na = self.lp.as_ref().unwrap().na;
                anyhow::ensure!(n <= na, "loop: pass {p} needs {n} rows, the anchor kept {na}");
                self.loop_enter(p, pb.h.ptr + (r0 * hc * d * 4) as u64, pb.mix_f.ptr + (r0 * 24 * 4) as u64, n, na - n)?;
                if p + 1 == self.lp.as_ref().unwrap().lp.passes {
                    self.lp.as_mut().unwrap().np = n;
                }
            }
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                let tq = std::time::Instant::now();
                // image rows pass through untouched (model.py: the gate is shut on image tokens)
                let row = hc * d * 4;
                let saved: Vec<(usize, usize, crate::gpu::Buf)> = self
                    .img_rows
                    .iter()
                    .map(|&(lo, hi)| -> Result<_> {
                        let b = self.g.alloc((hi - lo) * row)?;
                        self.g.dtod(b.ptr, pb.h.ptr + (lo * row) as u64, (hi - lo) * row)?;
                        Ok((lo, hi, b))
                    })
                    .collect::<Result<_>>()?;
                self.prefill_engram(pb, li, eidx, tn, p0, rx, hbase)?;
                for (lo, hi, b) in &saved {
                    self.g.dtod(pb.h.ptr + (lo * row) as u64, b.ptr, (hi - lo) * row)?;
                }
                if !saved.is_empty() {
                    self.g.sync()?;
                }
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill engram").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            if let (true, Some(k), Some(b)) = (self.verify_t > 0 && !self.delta_active, self.hid_layers.iter().position(|&x| x == li), self.hid_buf.as_ref()) {
                // DSpark: a verify pass's residuals at a target layer, row t per token (as `step` does for one)
                let row = hc * d * 4;
                self.g.dtod(b.ptr + (k * crate::handoff::MAXT * row) as u64, pb.h.ptr, tn * row)?;
            }
            if let (true, Some(k), Some(b)) = ((self.verify_t == 0 || self.delta_active) && last, self.hid_layers.iter().position(|&x| x == li), self.hid_pre.as_ref()) {
                // DSpark: a prompt chunk's last <= window rows at a target layer (the cone always computes them)
                let row = hc * d * 4;
                let first = tn.saturating_sub(w).max(r0);
                self.g.dtod(b.ptr + (k * w * row) as u64, pb.h.ptr + (first * row) as u64, (tn - first) * row)?;
                self.hid_pre_span = (p0 + first, tn - first);
            }
            let hrow = |base: u64, width: usize| base + (r0 * width * 4) as u64;
            // attention half
            let l = &self.layers[li];
            let h = hrow(hbase, hc*d);
            let mix = hrow(mixbase, 24);
            let dots = if native { "hc_dots_t_bf" } else { "hc_dots_t" };
            let pre = if native { "hc_pre_bf" } else { "hc_pre" };
            let x = hrow(pb.x.ptr,d);
            let a = hrow(pb.a.ptr,d);
            let ma = hrow(pb.mix_a.ptr,24);
            let post = |m: &Self, coeff: u64, input: u64| {
                let args = [Arg::P(h),Arg::P(a),Arg::P(coeff),Arg::I(d as i32),Arg::P(input)];
                let name = if native { "hc_post_bf" } else { "hc_post" };
                m.g.launch(m.k[name], (n as u32,1,1),256,0,&args[..if native {5} else {4}])
            };
            if emb != 0 {
                self.hc_mixes_rows(&l.hc_attn, emb, ma, n, "hc_dots_t_embed")?;
                // Initial pre-mix is [1,0,0,0] over identical streams.
                self.g.dtod(x,emb,n*d*4)?;
                self.g.launch(self.k["round_bf16"], (((n*d) as u32).div_ceil(256),1,1),256,0,
                    &[Arg::P(x),Arg::I((n*d) as i32)])?;
            } else {
                self.hc_mixes_rows(&l.hc_attn,h,ma,n,dots)?;
                self.g.launch(self.k[pre],(n as u32,1,1),256,0,
                    &[Arg::P(h),Arg::P(mix),Arg::I(0),Arg::P(x),Arg::I(d as i32)])?;
            }
            self.rms_rows(hrow(pb.x.ptr, d), &l.attn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            let tq = std::time::Instant::now();
            self.loop_swap_ring(li, pass);
            let r = if !spans.is_empty() && self.batch_rows.is_empty() {
                let mut row = 0;
                for &s in spans {
                    let count = if enc { s.len } else { s.live(limit) };
                    if count == 0 { continue; }
                    let skip = s.len-count;
                    self.exchange(s.id);
                    let result = self.prefill_attention(pb,li,row,count,tn,s.pos+skip,Some(s.base+skip));
                    self.exchange(s.id);
                    result?;
                    row += count;
                }
                debug_assert_eq!(row,n);
                Ok(())
            } else if self.batch_rows.is_empty() {
                self.prefill_attention(pb, li, r0, n, tn, p0 + r0, None)
            } else {
                // All rows share Q/O weights. Only KV, index selection and sparse
                // attention need a different history per row. Tiny GEMVs never
                // touch pb.tmp, so Q can stay live even with buffer reuse.
                let layer = &self.layers[li];
                let compressed = self.m.layers[li].ratio > 0;
                self.gemm(pb, &layer.q_a, pb.x.ptr, pb.qr.ptr, tn)?;
                self.rms_rows(pb.qr.ptr, &layer.q_a_norm, pb.qr.ptr, c.q_lora, tn, true)?;
                if let Some(tp) = &self.tp {
                    tp.verify_projection(self, li, 0, pb.qr.ptr, pb.q.ptr, tn)?;
                } else {
                    self.gemm(pb, &layer.q_b, pb.qr.ptr, pb.q.ptr, tn)?;
                }
                self.rope_rows(pb.q.ptr, c.n_heads, c.head_dim, compressed, pb.pos.ptr, tn, false)?;
                if !spans.is_empty() {
                    // A pair must read the pre-write ring plus its own causal
                    // suffix. Finish attention before reusing the window scratch.
                    for s in spans {
                        self.exchange(s.id);
                        let result = self.prefill_attention(pb, li, s.base, s.len, tn, s.pos, Some(s.base));
                        self.exchange(s.id);
                        result?;
                    }
                } else {
                    use super::batch::SparsePhase;
                    let remote = if compressed && self.batch_sparse && self.batch_overlap != 0 {
                        self.peer_rows()
                    } else { 0 };
                    // Q is live through the per-slot indexer. Its peer copy can
                    // run while the primary computes KV and index scores.
                    let early = if remote != 0 && self.batch_overlap & 1 != 0 && self.batch_stage & 1 != 0 {
                        let tp = self.tp.as_ref().unwrap();
                        tp.fork(&self.g)?;
                        let (ptr, _) = tp.stage_batch(1, pb.q.ptr, [0;16], remote, tn)?;
                        self.g.bind();
                        Some(ptr)
                    } else { None };
                    // A full index copy would race with writes to local rows.
                    let split = remote != 0 && remote != (1 << tn) - 1
                        && self.batch_overlap & 2 != 0 && self.batch_stage & 4 == 0;
                    for pass in 0..=usize::from(split) {
                        for row in 0..tn {
                            if split && ((remote & (1 << row) != 0) != (pass == 0)) { continue; }
                            let id = self.batch_rows[row];
                            self.exchange(id);
                            let result = self.prefill_attention(pb, li, row, 1, tn, self.pos, None);
                            self.exchange(id);
                            result?;
                        }
                        if self.batch_sparse {
                            let t = std::time::Instant::now();
                            let phase = if !split { SparsePhase::Both } else if pass == 0 {
                                SparsePhase::Peer
                            } else { SparsePhase::Local };
                            self.multi_sparse(li, pb.q.ptr, pb.winidx.ptr, pb.compidx.ptr, pb.attn_out(), early, phase)?;
                            self.prof_mark("prefill . sparse_attn kernel", t)?;
                        }
                    }
                }
                self.attention_output(pb, li, 0, tn, 0)
            };
            self.loop_swap_ring(li, pass);
            r?;
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill attention+indexer").or_default() += tq.elapsed().as_secs_f64();
            }
            post(self, ma, emb)?;
            let attn_us = if let Some(start) = tail_start {
                self.g.sync()?;
                start.elapsed().as_micros()
            } else { 0 };
            if merge {
                // At this point the old FFN coefficients are dead. Preserve
                // the attention mix until the last tile has finished attention.
                self.g.dtod(mix, ma, tn*24*4)?;
                if tile+1 < count {
                    held = early_layer;
                    continue;
                }
                // All tiles now own their saved mixes. Service a waiting
                // decoder before the non-preemptible combined MoE dispatch.
                if let Some(poll) = interleave.as_mut() { poll(self)?; }
            } else {
                // ffn half
                let l = &self.layers[li];
                self.g.launch(self.k[pre],(n as u32,1,1),256,0,
                    &[Arg::P(h),Arg::P(ma),Arg::I(0),Arg::P(x),Arg::I(d as i32)])?;
                self.hc_mixes_rows(&l.hc_ffn,h,mix,n,dots)?;
                self.rms_rows(hrow(pb.x.ptr, d), &l.ffn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            }
            let tq = std::time::Instant::now();
            let wait_before = pipe.as_ref().map(|p|p.wait).unwrap_or_default();
            let read_before = routed.as_ref().map(|r|r.elapsed).unwrap_or_default();
            let layer = if early_layer.is_some() { early_layer } else if let Some(p) = &mut pipe {
                let start = std::time::Instant::now();
                let buffer = if merge && extra > 0 && let Some(poll) = interleave.as_mut() {
                    // Merged residuals are parked. Poll on prolonged I/O stalls
                    // only, with a blocking timeout even after streams retire.
                    loop {
                        match p.ready.recv_timeout(std::time::Duration::from_millis(30)) {
                            Ok(b) => break b,
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => poll(self)?,
                            Err(_) => anyhow::bail!("layer prefetch stopped at layer {li}"),
                        }
                    }
                } else {
                    p.ready.recv().map_err(|_| anyhow::anyhow!("layer prefetch stopped at layer {li}"))?
                };
                p.wait += start.elapsed();
                Some(buffer)
            } else { None };
            let result = if merge {
                self.merged_moe(layer.as_ref(), pb, li, tn, count)
            } else {
                self.prefill_moe(layer.as_ref(), routed.as_mut(), pb, li, r0, n)
            };
            if routed.is_some() || layer.is_some() {
                // Even on a kernel error, drain every H2D stream before overwriting its source.
                let mut drain = self.g.side_sync();
                for a in &self.aux {
                    drain = drain.and(a.g.side_sync());
                }
                self.g.bind();
                drain?;
                if li == c.cand_layer && pipe.as_ref().is_some_and(|p|p.tail_reader.is_some()) {
                    // No PP upload can still be reading the layer-20 buffer.
                    let mut p = pipe.take().unwrap();
                    encoder_wait = Some(p.wait);
                    routed = Some(RoutedReads {
                        buffer: layer.context("missing replay staging buffer")?,
                        reader: p.tail_reader.take().unwrap(),
                        pool: rayon::ThreadPoolBuilder::new().num_threads(12).build()?,
                        bytes: 0,
                        elapsed: Default::default(),
                    });
                } else if tile+1 < count { held = layer; }
                else if let (Some(p), Some(buffer)) = (&pipe, layer) { let _ = p.recycle.send(buffer); }
            }
            result?;
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill moe").or_default() += tq.elapsed().as_secs_f64();
            }
            if !merge { post(self, mix, 0)?; }
            if let Some(start) = tail_start {
                self.g.sync()?;
                let us = start.elapsed().as_micros();
                let wait_us = (pipe.as_ref().map(|p|p.wait).unwrap_or_default()-wait_before).as_micros();
                let read_us = (routed.as_ref().map(|r|r.elapsed).unwrap_or_default()-read_before).as_micros();
                eprintln!("PP tail layer={li} rows={n} total_us={us} attention_us={attn_us} wait_us={wait_us} routed_us={read_us}");
            }
            if let Some(g) = self.lp.as_ref() {
                if vi == g.anchor_visit() && last {
                    // the rows the first later pass enters with (later passes use fewer)
                    let v1 = g.first_entry_visit();
                    let na = rows_at(v1, g.visits[v1].0);
                    anyhow::ensure!(na <= g.rows, "loop: {na} rows past the anchor buffer ({}); a shorter evaluation or prefill chunk fits", g.rows);
                    self.loop_anchor(pb.h.ptr + ((tn - na) * hc * d * 4) as u64, pb.mix_f.ptr + ((tn - na) * 24 * 4) as u64, na)?;
                    self.lp.as_mut().unwrap().na = na;
                } else if g.pass_end(vi) == Some(g.lp.passes - 1) && g.lp.cd_omega != 0.0 {
                    let np = g.np;
                    self.loop_cd(hrow(pb.h.ptr, hc * d), n, np - n)?;
                }
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        if count > 1 {
            if let Some(b) = &check {
                anyhow::ensure!(self.g.download::<u32>(b.ptr,1)?[0]==0,"non-BF16 HC residual");
            }
            eprintln!("PP tiles={count} rows={tn} native={native} merge={merge} HC checked={}",check.is_some());
        }
        if let Some(r) = routed {
            eprintln!("routed reads: {tn} tokens, {:.2} GB, {:.3} s loading", r.bytes as f64 / 1e9, r.elapsed.as_secs_f64());
        }
        if let Some(wait) = pipe.map(|p|p.wait).or(encoder_wait) {
            eprintln!("layer prefetch: {:.3} s waiting for layers", wait.as_secs_f64());
        }
        Ok(())
    }

    fn prefill_engram(&mut self, pb: &PrefillBufs, li: usize, eidx: usize, tn: usize, p0: usize, rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>, hbase: u64) -> Result<()> {
        let c = &self.m.cfg;
        let t_w = std::time::Instant::now();
        let r = match rx {
            Some(rx) => rx.recv().map_err(|_| anyhow::anyhow!("engram prefetch thread ended early"))??,
            None => engram_gather(self.m, &self.engram_hist, tn, eidx)?,
        };
        anyhow::ensure!(r.eidx == eidx, "engram rows for layer index {} arrived for {eidx}", r.eidx);
        let ebuf = r.rows;
        if std::env::var_os("DSX_PROF").is_some() {
            eprintln!("engram L{li}: {} rows, {} distinct, hash {:.0} ms, gather {:.0} ms, waited {:.0} ms", r.n, r.distinct, r.hash_s * 1e3, r.gather_s * 1e3, t_w.elapsed().as_secs_f64() * 1e3);
        }
        let _ = p0;
        // Tiny GEMVs read their f32 source directly; unlike GEMM they do not pack it
        // before writing the destination. Keep Engram input separate from shared Q/tmp.
        let input = if pb.tmp.is_none() && (tn <= crate::handoff::MAXT || self.delta_active) { pb.w16.ptr } else { pb.attn_out() };
        self.g.htod_sync(input, &ebuf)?;
        let l = &self.layers[li];
        let kvw = l.engram_kv.as_ref().unwrap();
        self.gemm(pb, kvw, input, pb.tmp_ptr(), tn)?;
        self.g.launch(self.k[if pb.native_hc { "engram_gate_t_bf" } else { "engram_gate_t" }], (c.hc as u32, tn as u32, 1), 1024, 0, &[Arg::P(hbase), Arg::P(pb.tmp_ptr()), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)])
    }

    // Run both Q-B -> attention -> O-A shards on their owning devices. Only
    // the narrow, rounded O-A outputs cross back into the O-B input.
    #[allow(clippy::too_many_arguments)]
    fn pp_heads(&self, pb: &PrefillBufs, li: usize, n: usize, mr: usize, k: usize, y: u64) -> Result<bool> {
        let Some(tp) = self.tp.as_ref() else { return Ok(false) };
        let Some(aux) = self.aux.first().and_then(|a| a.pre.as_ref()) else { return Ok(false) };
        if self.cake.is_none() && tp.batch_tc.is_none() { return Ok(false); }
        let c = &self.m.cfg;
        let l = &self.layers[li];
        let compressed = self.m.layers[li].ratio > 0;
        let w = c.window;
        let (history, bytes) = if k == 0 {
            (0, 0)
        } else {
            let src = &self.layers[self.comp_src];
            (src.comp_cache.as_ref().unwrap().ptr, src.n_comp * if self.cake.is_some() { cake::EXTRA } else { 1024 })
        };
        let win_bytes = (w + mr + n) * if self.cake.is_some() { cake::MAIN } else { 1024 };
        // Each peer row needs 32*512 F32 for Q (overwritten by attention),
        // 4096 F32 for R and 4096 FP16 for a gathered projection group.
        let tile = (aux.go.bytes / 65536).min(aux.h16.bytes / 16384).min(aux.x16.bytes / 8192) / 128 * 128;
        if tile == 0
            || aux.gg.bytes < 16384 * 1280 * 2
            || aux.gu.bytes < win_bytes + n * (w + k + 1) * 4
            || (!self.remote_kv && bytes > aux.out.bytes)
            || (self.remote_kv && bytes > pb.w16.bytes)
        {
            return Ok(false);
        }
        let wi = pb.winidx.ptr + (mr * w * 4) as u64;
        let ci = pb.compidx.ptr + (mr * k * 4) as u64;
        let pos = pb.pos.ptr + (mr * 4) as u64;
        // The second half of Q is unused. Reserve a contiguous FP16 [n,8192]
        // there, disjoint from local Q, local O-A and all attention metadata.
        let packed = pb.q.ptr + (n * 65536) as u64;
        let local_r = packed + (n * 16384) as u64;
        let g = &self.g;
        let peer = tp.device();
        tp.fork(g)?;
        let wins = aux.gu.ptr;
        let pwi = wins + win_bytes as u64;
        let pci = pwi + (n * w * 4) as u64;
        let ppos = pci + (n * k * 4) as u64;
        peer.dtod(wins, pb.wins.ptr, win_bytes)?;
        peer.dtod(pwi, wi, n * w * 4)?;
        if k > 0 {
            peer.dtod(pci, ci, n * k * 4)?;
        }
        peer.dtod(ppos, pos, n * 4)?;
        // Read the compressed cache locally on the owning GPU. Only the
        // other rank needs a snapshot, bounded by the scratch checks above.
        let ph = if bytes > 0 && !self.remote_kv {
            peer.dtod(aux.out.ptr, history, bytes)?;
            aux.out.ptr
        } else {
            history
        };
        let shard = &tp.layers[li];
        let pk = &tp.k;
        let pq = aux.go.ptr;
        let act = aux.x16.ptr;
        let weight = aux.gg.ptr;
        let dq = |mat: &DMat| -> Result<()> {
            let (a, b, id) = mat.ptrs(0);
            peer.launch(
                pk["dequant_f16"],
                dq_grid(id, mat.rows, mat.cols),
                256,
                0,
                &[Arg::I(id), Arg::P(a), Arg::P(b), Arg::P(weight), Arg::I(mat.rows as i32), Arg::I(mat.cols as i32)],
            )
        };
        for offset in (0..n).step_by(tile) {
            let count = tile.min(n - offset);
            let rows = count as u32;
            let pp = ppos + (offset * 4) as u64;
            let rope = |inverse: i32| {
                peer.launch(
                    pk["rope_pos"],
                    (rows, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(pq),
                        Arg::P(tp.freq[compressed as usize].ptr),
                        Arg::I(32),
                        Arg::I(512),
                        Arg::I(c.rope_dim as i32),
                        Arg::I(16384),
                        Arg::P(pp),
                        Arg::I(inverse),
                    ],
                )
            };
            peer.launch(
                pk["pack_f16"],
                (5, rows, 1),
                256,
                0,
                &[Arg::P(pb.qr.ptr + (offset * 5120) as u64), Arg::I(1280), Arg::P(act), Arg::I(1280)],
            )?;
            dq(&shard.weights[0])?;
            peer.gemm_f16(act, weight, pq, count, 1280, 16384, 16384)?;
            rope(0)?;
            if let Some(cake) = &self.cake {
                cake.decode(peer, pq, wins, pwi + (offset*w*4) as u64, w, ph,
                    pci + (offset*k*4) as u64, k, k, shard.sinks.ptr, pq, count, &tp.part, 32)?;
            } else {
                tp.batch_tc.as_ref().unwrap().launch(
                    peer,
                    pq,
                    wins,
                    pwi + (offset * w * 4) as u64,
                    w,
                    ph,
                    pci + (offset * k * 4) as u64,
                    k,
                    shard.sinks.ptr,
                    pq,
                    count,
                    32,
                    512,
                )?;
            }
            rope(1)?;
            peer.launch(pk["fake_fp8"], (rows * 64, 1, 1), 256, 0, &[Arg::P(pq), Arg::I((count * 16384) as i32)])?;
            dq(&shard.weights[1])?;
            for group in 0..4u64 {
                peer.launch(
                    pk["pack_f16"],
                    (16, rows, 1),
                    256,
                    0,
                    &[Arg::P(pq + group * 16384), Arg::I(16384), Arg::P(act), Arg::I(4096)],
                )?;
                peer.gemm_f16(act, weight + group * 8388608, aux.h16.ptr + group * 4096, count, 4096, 1024, 4096)?;
            }
            peer.launch(
                pk["pp_pack_half"],
                (16, rows, 1),
                256,
                0,
                &[Arg::P(aux.h16.ptr), Arg::P(packed + (offset * 16384 + 8192) as u64)],
            )?;
        }
        g.bind();
        self.gemm(pb, &l.q_b, pb.qr.ptr, pb.q.ptr, n)?;
        self.rope_rows(pb.q.ptr, 32, 512, compressed, pos, n, false)?;
        let mh = if bytes > 0 && self.remote_kv {
            g.dtod(pb.w16.ptr, history, bytes)?;
            pb.w16.ptr
        } else {
            history
        };
        if let Some(cake) = &self.cake {
            cake.decode(g, pb.q.ptr, pb.wins.ptr, wi, w, mh, ci, k, k,
                l.sinks.ptr, pb.q.ptr, n, &self.attn_part, 32)?;
        } else {
            pb.attn_tc.launch(g, pb.q.ptr, pb.wins.ptr, wi, w, mh, ci, k, l.sinks.ptr, pb.q.ptr, n, 32, 512)?;
        }
        self.rope_rows(pb.q.ptr, 32, 512, compressed, pos, n, true)?;
        self.fake_fp8(pb.q.ptr, n * 16384)?;
        for group in 0..4 {
            self.gemm_group(
                pb,
                &l.o_a,
                group * 1024,
                1024,
                4096,
                pb.q.ptr + (group * 16384) as u64,
                16384,
                local_r + (group * 4096) as u64,
                4096,
                n,
            )?;
        }
        g.launch(self.k["pp_pack_half"], (16, n as u32, 1), 256, 0, &[Arg::P(local_r), Arg::P(packed)])?;
        let ob = tp.prefill_weights(g, li, 2, &l.o_b)?;
        let (a, b, id) = ob.ptrs(0);
        g.launch(
            self.k["dequant_f16"],
            dq_grid(id, ob.rows, ob.cols),
            256,
            0,
            &[Arg::I(id), Arg::P(a), Arg::P(b), Arg::P(pb.w16.ptr), Arg::I(ob.rows as i32), Arg::I(ob.cols as i32)],
        )?;
        tp.join(g)?;
        g.gemm_f16(packed, pb.w16.ptr, y, n, 8192, 5120, 5120)?;
        Ok(true)
    }

    fn prefill_attention(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, tn: usize, row_pos: usize, meta: Option<usize>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hd, nh, w) = (c.dim, c.head_dim, c.n_heads, c.window);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let rowp = |base: u64, width: usize, bytes: usize| base + (r0 * width * bytes) as u64;
        let x = rowp(pb.x.ptr, d, 4);
        // Only activations move. Position, window and candidate rows retain their original offsets.
        let mr = meta.unwrap_or(r0);
        let rowp = |base: u64, width: usize, bytes: usize| base + (mr * width * bytes) as u64;
        let posr = rowp(pb.pos.ptr, 1, 4);
        let l = &self.layers[li];
        let lora = self.cur_lora;
        let batch = !self.batch_rows.is_empty();
        // With the phase pool in decode mode index scores use w16, never
        // Q. Tiny GEMVs also bypass the PP activation scratch aliased to Q.
        let early = !batch && self.verify_t == n && n == 4 && !self.delta_active
            && pb.phase_pool && !pb.pp_live && pb.tmp.is_none() && self.tp.is_some()
            && lora.is_none() && self.cake.is_some() && self.early_qb != 0;
        if !batch {
            if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 8)?; }
            self.gemm(pb, &l.q_a, x, pb.qr.ptr, n)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_a, x, d, false, pb.qr.ptr, c.q_lora, n, super::looped::Z_WQA, lo.scale)?;
            }
            self.rms_rows(pb.qr.ptr, &l.q_a_norm, pb.qr.ptr, c.q_lora, n, true)?;
            if early {
                self.tp.as_ref().unwrap().early_qb(self, li, pb.qr.ptr, pb.q.ptr, n, self.early_qb == 2)?;
            }
            if pb.tmp.is_some() {
                if let Some(tp) = self.tp.as_ref().filter(|_| n <= crate::handoff::MAXT || self.delta_active) {
                    tp.verify_projection(self, li, 0, pb.qr.ptr, pb.q.ptr, n)?;
                } else {
                    let qb = match &self.tp {
                        Some(tp) => tp.prefill_weights(&self.g, li, 0, &l.q_b)?,
                        None => &l.q_b,
                    };
                    self.gemm(pb, qb, pb.qr.ptr, pb.q.ptr, n)?;
                }
                if let Some(lo) = &lora {
                    self.lora_add(&lo.wq_b, pb.qr.ptr, c.q_lora, false, pb.q.ptr, nh * hd, n, super::looped::Z_WQB, lo.scale)?;
                }
                self.rope_rows(pb.q.ptr, nh, hd, compressed, posr, n, false)?;
            }
        }
        if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 9)?; }
        self.gemm(pb, &l.kv, x, pb.kv.ptr, n)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wkv, x, d, false, pb.kv.ptr, hd, n, super::looped::Z_WKV, lo.scale)?;
        }
        self.rms_rows(pb.kv.ptr, &l.kv_norm, pb.kv.ptr, hd, n, false)?;
        self.rope_rows(pb.kv.ptr, 1, hd, compressed, posr, n, false)?;
        if let Some(cake) = &self.cake {
            if !batch || meta.is_some() {
                self.g.dtod(pb.wins.ptr, l.window.ptr, w*cake::MAIN)?;
            }
            cake.pack(&self.g, pb.kv.ptr, pb.wins.ptr + ((w+mr)*cake::MAIN) as u64,
                l.window.ptr, row_pos, w, n, false)?;
        } else {
            self.fake_fp8(pb.kv.ptr, n * hd)?;
            // combined window rows: [ring (W) | chunk rows]; this pass covers chunk rows r0..r0+n
            if !batch || !self.batch_sparse {
                self.g.dtod(pb.wins.ptr, l.window.ptr, w * hd * 2)?;
            }
            self.store_bf16(pb.kv.ptr, pb.wins.ptr + ((w + mr) * hd * 2) as u64, n * hd)?;
            // the ring keeps the newest W positions for decode
            self.g.launch(self.k["ring_scatter"], (n as u32, 1, 1), 128, 0, &[Arg::P(pb.wins.ptr + ((w + mr) * hd * 2) as u64), Arg::P(l.window.ptr), Arg::I(row_pos as i32), Arg::I(n as i32), Arg::I(w as i32), Arg::I(hd as i32)])?;
        }
        let mut kcomp = 0usize;
        if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 10)?; }
        if compressed {
            let is_src = c.kv_sources.contains(&li);
            let mut new_lat = 0usize; // latents appended by this chunk (pre-RoPE copies in pb.lat)
            let mut lat_pos: Vec<i32> = vec![];
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemm(pb, l.comp_kv.as_ref().unwrap(), x, pb.lat.ptr, n)?;
                    self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, n, false)?;
                    new_lat = n;
                    lat_pos = (0..n).map(|t| (row_pos + t) as i32).collect();
                } else {
                    self.gemm(pb, l.comp_kv.as_ref().unwrap(), x, pb.ckv.ptr, n)?;
                    self.gemm(pb, l.comp_gate.as_ref().unwrap(), x, pb.csc.ptr, n)?;
                    if let (true, Some(v)) = (self.verify_t > 0 && !self.delta_active, self.vrows.as_ref()) {
                        // speculative verify: keep this layer's per-token rows for keep()'s carry
                        let base = v.ptr + ((li * 2 * crate::handoff::MAXT + meta.unwrap_or(0)) * hd * 4) as u64;
                        self.g.dtod(base, pb.ckv.ptr, n * hd * 4)?;
                        self.g.dtod(base + (crate::handoff::MAXT * hd * 4) as u64, pb.csc.ptr, n * hd * 4)?;
                    }
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let off = row_pos % 2; // 1: the first group's first token is in the carried state
                    let total = off + n;
                    let groups = total / 2;
                    if groups > 0 {
                        self.g.launch(self.k["compress_pairs"], (groups as u32, 1, 1), 512, 0, &[Arg::P(pb.ckv.ptr), Arg::P(pb.csc.ptr), Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::I(off as i32), Arg::P(pb.lat.ptr), Arg::I(hd as i32)])?;
                        self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, groups, false)?;
                    }
                    // a trailing half group waits in the state (slot 0 = position with p % 2 == 0)
                    if total % 2 == 1 {
                        let last = n - 1;
                        self.g.dtod(ks.ptr, pb.ckv.ptr + (last * hd * 4) as u64, hd * 4)?;
                        self.g.dtod(ss.ptr, pb.csc.ptr + (last * hd * 4) as u64, hd * 4)?;
                    }
                    new_lat = groups;
                    // group g ends at chunk row 2g + 1 - off: position p_end; the latent sits at p_end + 1 - ratio
                    lat_pos = (0..groups).map(|gi| (row_pos + 2 * gi + 1 - off + 1 - 2) as i32).collect();
                }
                self.comp_src = li;
            }
            // index keys from this chunk's latents (owners), then queries for the n rows
            if c.index_sources.contains(&li) {
                let tq = std::time::Instant::now();
                let timed = !self.index_events.is_empty() && self.verify_t > 0 && !self.delta_active;
                if timed { self.g.record(self.index_events[li][0], false)?; }
                self.prefill_indexer(pb, li, r0, n, row_pos, new_lat, &lat_pos, meta)?;
                if timed { self.g.record(self.index_events[li][1], false)?; }
                // The following layers reuse this indexer's padded row list.
                // Track its upper bound using the index source's own ratio.
                if self.verify_t == 2 && n == 2 && !batch && meta.is_none() {
                    pb.comp_visible.set((row_pos + n) / ratio);
                }
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill . indexer").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            if new_lat > 0 {
                let l = &self.layers[li];
                self.up(pb, pb.ns.ptr, &lat_pos)?;
                self.rope_rows(pb.lat.ptr, 1, hd, true, pb.ns.ptr, new_lat, false)?;
                let nc = l.n_comp;
                let dst = l.comp_cache.as_ref().unwrap().ptr;
                if let Some(cake) = &self.cake {
                    cake.pack(&self.g, pb.lat.ptr, dst + (nc*cake::EXTRA) as u64, 0, 0, 0, new_lat, true)?;
                } else {
                    self.fake_fp4(pb.lat.ptr, new_lat * hd, 16, true)?;
                    self.store_bf16(pb.lat.ptr, dst + (nc * hd * 2) as u64, new_lat * hd)?;
                }
                self.layers[li].n_comp += new_lat;
            }
            kcomp = c.idx_topk;
        }
        // Decoder visits use a shrinking cone and different window offsets.
        // Keep those visits, verification and adapters on the original path.
        let mut reference = None;
        if li <= c.cand_layer && !batch && self.verify_t == 0 && n >= 256 && pb.tmp.is_none() && lora.is_none() {
            let mode = std::env::var("DSX_PP_HEAD_TP").unwrap_or_default();
            let dst = pb.a.ptr + (r0 * d * 4) as u64;
            if matches!(mode.as_str(), "1" | "check") && self.pp_heads(pb, li, n, mr, kcomp, dst)? {
                if std::env::var_os("DSX_PP_HEAD_LOG").is_some() {
                    eprintln!("PP head split layer={li} rows={n}");
                }
                if mode == "1" { return Ok(()); }
                reference = Some(self.g.download::<f32>(dst, n * d)?);
            }
        }
        let check_heads = |gpu: &Gpu| -> Result<()> {
            if let Some(tp) = reference {
                let base = gpu.download::<f32>(pb.a.ptr + (r0 * d * 4) as u64, n * d)?;
                let mut max = 0f32;
                let mut diff = 0;
                for (a, b) in base.iter().zip(tp) {
                    anyhow::ensure!(a.is_finite() && b.is_finite(), "nonfinite PP attention at layer {li}");
                    max = max.max((a - b).abs());
                    if *a != b { diff += 1; }
                }
                eprintln!("PP TP check layer={li} n={n} diff={diff} max={max}");
            }
            Ok(())
        };
        // Indexer queries use qr. Finish the local projection after scoring,
        // then join the upper heads before RoPE reads the entire Q buffer.
        if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 11)?; }
        if !batch && pb.tmp.is_none() {
            let l = &self.layers[li];
            if early {
                self.tp.as_ref().unwrap().finish_qb(self, li, pb.qr.ptr, pb.q.ptr, n)?;
            } else if let Some(tp) = self.tp.as_ref().filter(|_| n <= crate::handoff::MAXT || self.delta_active) {
                tp.verify_projection(self, li, 0, pb.qr.ptr, pb.q.ptr, n)?;
            } else {
                let qb = match &self.tp {
                    Some(tp) => tp.prefill_weights(&self.g, li, 0, &l.q_b)?,
                    None => &l.q_b,
                };
                self.gemm(pb, qb, pb.qr.ptr, pb.q.ptr, n)?;
            }
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, pb.qr.ptr, c.q_lora, false, pb.q.ptr, nh * hd, n, super::looped::Z_WQB, lo.scale)?;
            }
            self.rope_rows(pb.q.ptr, nh, hd, compressed, posr, n, false)?;
        }
        let _ = tn;
        if batch && self.batch_sparse && meta.is_none() { return Ok(()); }
        let l = &self.layers[li];
        let comp_ptr = if kcomp > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let cidx = rowp(pb.compidx.ptr, c.idx_topk, 4);
        if self.prof.is_some() {
            self.g.sync()?;
        }
        let tq = std::time::Instant::now();
        if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 12)?; }
        let off = if batch { (r0 * nh * hd * 4) as u64 } else { 0 };
        let q = pb.q.ptr + off;
        let out = pb.attn_out() + off;
        if let Some(cake) = &self.cake {
            let bytes = if self.remote_kv && kcomp > 0 { self.layers[self.comp_src].n_comp*cake::EXTRA } else { 0 };
            let comp_ptr = if !self.delta_active && n > 8 && bytes > 0 && bytes <= pb.w16.bytes && bytes <= n*nh*hd*8 {
                self.g.dtod(pb.w16.ptr, comp_ptr, bytes)?;
                pb.w16.ptr
            } else { comp_ptr };
            if let Some(tp) = self.tp.as_ref().filter(|tp| tp.verify_mode != 0
                && !batch && !self.delta_active && self.verify_t == n && n >= 2
                && n <= crate::handoff::MAXT && mr == 0 && row_pos + n <= tp.mirror_limit) {
                if tp.verify_attention(self, cake, li, row_pos, n, q, pb.wins.ptr, pb.winidx.ptr,
                    w, comp_ptr, cidx, kcomp, l.sinks.ptr, out, pb.r.ptr, posr)? {
                    self.prof_mark("verify . sparse_attn + O-A", tq)?;
                    return self.attention_ob(pb, li, r0, n);
                }
            } else if self.delta_active && bytes > 0 && mr == 0 && (nh, hd) == (64, 512)
                && std::env::var("DSX_DELTA_PEER_ATTN").as_deref() != Ok("0")
            {
                self.tp.as_ref().context("remote delta KV requires TP")?.delta_attention(
                    &self.g, cake, n, q, pb.wins.ptr, pb.winidx.ptr, w, comp_ptr,
                    cidx, kcomp, l.sinks.ptr, out)?;
            } else {
                cake.decode(&self.g, q, pb.wins.ptr, rowp(pb.winidx.ptr,w,4), w,
                    comp_ptr, cidx, kcomp, kcomp, l.sinks.ptr, out, n, &self.attn_part, 64)?;
            }
            self.prof_mark("prefill . sparse_attn kernel", tq)?;
            if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 13)?; }
            if batch { return Ok(()); }
            self.attention_output(pb, li, r0, n, mr)?;
            if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 15)?; }
            return check_heads(&self.g);
        }
        // In PP the Q/O projections and the sliding window live on main.
        // Stage compact history once instead of shipping Q, O, and repeated
        // window reads across PCIe. w16 is idle between projection GEMMs.
        let remote = self.remote_kv && kcomp > 0;
        let kv_bytes = if remote { self.layers[self.comp_src].n_comp * hd * 2 } else { 0 };
        let stage = remote && self.verify_t == 0 && n > 8 && kv_bytes > 0
            && kv_bytes <= pb.w16.bytes && kv_bytes <= n * nh * hd * 8
            && std::env::var("DSX_PP_STAGE_KV").map_or(true, |v| v != "0");
        let comp_ptr = if stage {
            self.g.dtod(pb.w16.ptr, comp_ptr, kv_bytes)?;
            pb.w16.ptr
        } else { comp_ptr };
        if remote && !stage {
            self.tp.as_ref().unwrap().batch_attention(&self.g,n,q,pb.wins.ptr,rowp(pb.winidx.ptr,w,4),w,comp_ptr,cidx,kcomp,l.sinks.ptr,out)?;
        } else if n > 8 {
            // many queries: tensor-core kernel (5x the CUDA-core one at 4K tokens, same results to a bf16 step)
            pb.attn_tc.launch(&self.g, q, pb.wins.ptr, rowp(pb.winidx.ptr, w, 4), w, comp_ptr, cidx, kcomp, l.sinks.ptr, out, n, nh, hd)?;
        } else {
            let visible = if self.verify_t == 2 && n == 2 && !batch && meta.is_none() {
                pb.comp_visible.get()
            } else { kcomp };
            self.sparse_attn_small(n, q, pb.wins.ptr, rowp(pb.winidx.ptr, w, 4), w, comp_ptr, cidx, kcomp, l.sinks.ptr, out, visible)?;
        }
        if self.prof.is_some() {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry("prefill . sparse_attn kernel").or_default() += tq.elapsed().as_secs_f64();
        }
        if batch { return Ok(()); }
        self.attention_output(pb, li, r0, n, mr)?;
        check_heads(&self.g)?;
        Ok(())
    }

    fn attention_output(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, mr: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let compressed = self.m.layers[li].ratio > 0;
        let posr = pb.pos.ptr + (mr*4) as u64;
        let l = &self.layers[li];
        let lora = self.cur_lora;
        if !self.batch_merge_enabled() {
            self.rope_rows(pb.attn_out(), nh, hd, compressed, posr, n, true)?;
        }
        if let Some(lo) = &lora {
            self.lora_down(&lo.wo_a, pb.attn_out(), nh * hd, false, n, super::looped::Z_WOA)?;
        }
        if !self.batch_merge_enabled() {
            self.fake_fp8(pb.attn_out(), n * nh * hd)?;
        }
        let mut compare = None;
        if self.verify_output != 0 && n == 4 && self.verify_t == n && self.batch_rows.is_empty()
            && !self.delta_active && r0 == 0 && lora.is_none() && self.batch_oa_tile8
            && (nh,hd,c.dim,c.o_groups,c.o_lora) == (64,512,5120,8,1024) {
            if let Some(tp) = &self.tp {
                if tp.verify_output4(self, li, pb.attn_out(), pb.r.ptr, pb.a.ptr)? {
                    if self.verify_output == 1 { return Ok(()); }
                    compare = Some(self.g.download::<u32>(pb.a.ptr, n*c.dim)?);
                }
            }
        }
        if let Some(tp) = self.tp.as_ref().filter(|_| n <= crate::handoff::MAXT || self.delta_active) {
            tp.verify_projection(self, li, 1, pb.attn_out(), pb.r.ptr, n)?;
        } else {
            let oa = match &self.tp {
                Some(tp) => tp.prefill_weights(&self.g, li, 1, &l.o_a)?,
                None => &l.o_a,
            };
            // grouped output projection: group gi takes o[:, gi*gsz..] -> r[:, gi*olora..]; done as per-group GEMMs
            let gsz = nh * hd / c.o_groups;
            for gi in 0..c.o_groups {
                // gather the group's columns: o is [n][nh*hd]; GEMM with ld = nh*hd needs a strided input -> copy via to_f16 per row block
                self.gemm_group(pb, oa, gi * c.o_lora, c.o_lora, gsz, pb.attn_out() + (gi * gsz * 4) as u64, nh * hd, pb.r.ptr + (gi * c.o_lora * 4) as u64, c.o_groups * c.o_lora, n)?;
            }
        }
        if self.verify_t > 0 && !self.ev0.is_empty() { self.ev(li, 14)?; }
        self.attention_ob(pb, li, r0, n)?;
        if let Some(got) = compare {
            anyhow::ensure!(got == self.g.download::<u32>(pb.a.ptr,n*c.dim)?, "verify O-B mismatch layer={li}");
            if li == 0 { eprintln!("output4 checked pos={}", self.pos); }
        }
        Ok(())
    }

    fn attention_ob(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        let l = &self.layers[li];
        let lora = self.cur_lora;
        let rowp = |base: u64, width: usize, bytes: usize| base + (r0 * width * bytes) as u64;
        let nr = n * c.o_groups * c.o_lora;
        if let Some(lo) = &lora {
            self.lora_up(&lo.wo_a, pb.r.ptr, c.o_groups * c.o_lora, n, super::looped::Z_WOA, lo.scale)?;
        }
        self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.r.ptr), Arg::I(nr as i32)])?;
        if let Some(tp) = self.tp.as_ref().filter(|_| n <= crate::handoff::MAXT || self.delta_active) {
            tp.verify_projection(self, li, 2, pb.r.ptr, rowp(pb.a.ptr, d, 4), n)?;
        } else {
            let ob = match &self.tp {
                Some(tp) => tp.prefill_weights(&self.g, li, 2, &l.o_b)?,
                None => &l.o_b,
            };
            self.gemm(pb, ob, pb.r.ptr, rowp(pb.a.ptr, d, 4), n)?;
        }
        if let Some(lo) = &lora {
            self.lora_add(&lo.wo_b, pb.r.ptr, c.o_groups * c.o_lora, false, rowp(pb.a.ptr, d, 4), d, n, super::looped::Z_WOB, lo.scale)?;
        }
        Ok(())
    }

    /// q6-plane weights: rows [r0, r0 + rows) dequantized to f16, x packed from stride ldx, y with stride ldy
    #[allow(clippy::too_many_arguments)]
    fn gemm_q6(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        let ([lo, hi, sc, d], _, dk) = w.planes(r0);
        let kk = w.cols;
        g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        g.launch(self.k[dk], ((kk as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(lo), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(kk as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// y[n][ldy] (cols y0..) = x[n][ldx] (cols x0..x0+k) . W[r0..r0+rows]^T  (strided operands for the grouped wo_a)
    #[allow(clippy::too_many_arguments)]
    fn gemm_group(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if (n <= crate::handoff::MAXT || self.delta_active) && w.q6.is_none() && k == w.cols {
            // a few rows: decode's GEMV reads the strided operands directly
            return self.gemv_rows_ld(w, r0, rows, x, ldx, y, ldy, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, r0, rows, k, x, ldx, y, ldy, n);
        }
        let g = &self.g;
        // pack x columns into act16 [n][k]
        g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        let (wp, sp, id) = w.ptrs(r0);
        g.launch(dq_kernel(&self.k, id, k), dq_grid(id, rows, k), 256, 0, &[Arg::I(id), Arg::P(wp), Arg::P(sp), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    pub(super) fn invalidate_index(&mut self) {
        for (_, valid) in self.tg_keys.values_mut() { *valid = 0; }
        for (_, valid) in self.verify_mx.iter_mut().flatten() { *valid = 0; }
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_indexer(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, row_pos: usize, new_lat: usize, lat_pos: &[i32], meta: Option<usize>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let ratio = m.layers[li].ratio;
        let (id, nhh, d) = (c.idx_dim, c.idx_heads, c.dim);
        if c.kv_sources.contains(&li) {
            if new_lat > 0 {
                let l = &self.layers[li];
                // keys from the pre-RoPE latents
                self.gemm(pb, l.idx_k.as_ref().unwrap(), pb.lat.ptr, pb.ckv.ptr, new_lat)?;
                self.rms_rows(pb.ckv.ptr, l.idx_k_norm.as_ref().unwrap(), pb.ckv.ptr, id, new_lat, false)?;
                self.up(pb, pb.ns.ptr, lat_pos)?;
                self.rope_rows(pb.ckv.ptr, 1, id, true, pb.ns.ptr, new_lat, false)?;
                self.fake_fp4(pb.ckv.ptr, new_lat * id, 32, false)?;
                let ni = l.n_idx;
                self.store_bf16(pb.ckv.ptr, l.idx_cache.as_ref().unwrap().ptr + (ni * id * 2) as u64, new_lat * id)?;
                self.layers[li].n_idx += new_lat;
            }
            self.idxk_src = li;
        }
        // A batch visits one slot at a time. If all keys fit and no
        // candidate block can be masked, ordered top-k is the identity.
        if self.batch_prefix & 2 != 0 && !self.batch_rows.is_empty() && n == 1
            && self.lp.is_none() && meta.is_none() && li != c.cand_layer
        {
            let visible = (row_pos + 1) / ratio;
            if visible <= c.idx_topk && (li < c.cand_layer ||
                (m.layers[c.cand_layer].ratio == ratio && visible.div_ceil(c.cand_block) <= c.cand_blocks))
            {
                let dst = pb.compidx.ptr + (r0 * c.idx_topk * 4) as u64;
                return self.g.launch(self.k["indexer_all"], ((c.idx_topk as u32).div_ceil(256), 1, 1), 256, 0,
                    &[Arg::P(dst), Arg::I(c.idx_topk as i32), Arg::I(visible as i32), Arg::I(-1)]);
            }
        }
        // Preserve key/cache updates above. The candidate layer must still
        // populate keep_tail. Later layers may bypass scoring only when
        // the candidate mask necessarily includes all their visible keys.
        if self.verify_t == 2 && n == 2 && r0 == 0 && meta.is_none() && self.batch_rows.is_empty()
            && li != c.cand_layer && (row_pos + n) / ratio <= c.idx_topk
        {
            let last = (row_pos + n) / ratio;
            if li < c.cand_layer || (m.layers[c.cand_layer].ratio == ratio
                && last.div_ceil(c.cand_block) <= c.cand_blocks)
            {
                return self.g.launch(self.k["indexer_all"], ((c.idx_topk as u32).div_ceil(256), 1, 1), 256, 0,
                    &[Arg::P(pb.compidx.ptr), Arg::I(c.idx_topk as i32),
                      Arg::I(((row_pos + 1) / ratio) as i32), Arg::I(last as i32)]);
            }
        }
        let l = &self.layers[li];
        let x = pb.x.ptr + (r0 * d * 4) as u64;
        let qr = if self.batch_rows.is_empty() { pb.qr.ptr } else { pb.qr.ptr + (r0 * c.q_lora * 4) as u64 };
        let r0 = meta.unwrap_or(r0);
        self.gemm(pb, l.idx_q_b.as_ref().unwrap(), qr, pb.iq.ptr, n)?;
        self.rope_rows(pb.iq.ptr, nhh, id, true, pb.pos.ptr + (r0 * 4) as u64, n, false)?;
        self.fake_fp4(pb.iq.ptr, n * nhh * id, 32, false)?;
        self.gemm(pb, l.idx_proj.as_ref().unwrap(), x, pb.iw.ptr, n)?;
        let wscale = (id as f32).powf(-0.5) * (nhh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (((n * nhh) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.iw.ptr), Arg::I((n * nhh) as i32), Arg::F(wscale)])?;
        let kc = self.layers[self.idxk_src].idx_cache.as_ref().unwrap().ptr;
        let nbmax = self.max_ctx / c.cand_block + 1;
        // During TG only the first MAXT Q rows are mapped. Index scores
        // grow with context. Reuse the idle dequant scratch before Q-B.
        let scores = if self.verify_t > 0 && (self.batch_rows.is_empty() || meta.is_some()) && pb.phase_pool && !pb.pp_live {
            anyhow::ensure!(pb.w16.bytes >= n*self.max_ctx*4, "delta index scores");
            pb.w16.ptr
        } else if pb.score.bytes < SUB*self.max_ctx*4 && self.batch_rows.is_empty() {
            anyhow::ensure!(pb.tmp.is_none() && pb.q.bytes >= SUB*self.max_ctx*4, "PP score scratch");
            pb.q.ptr
        } else {
            anyhow::ensure!(pb.score.bytes >= n.min(SUB)*self.max_ctx*4, "TG score scratch");
            pb.score.ptr
        };
        let cone = self.full_cone(); // decoder queries whose candidate masks layer 20 keeps
        let tn_all = r0 + n; // chunk length (every pass ends at the chunk's last row)
        let keep0 = if meta.is_some() { 0 } else { tn_all.saturating_sub(cone) }; // chunk row of keep_tail row 0
        let tail_start = if !pb.parking && li == c.cand_layer { keep0 } else { usize::MAX };
        // Reuse GEMM scratch after the last projection. Keep the persistent
        // BF16 keys intact for decode, prefix reuse and cache export.
        let mode = std::env::var("DSX_PP_INDEX_TC").unwrap_or_default();
        let verify = self.verify_t == n && !self.delta_active && self.batch_rows.is_empty()
            && meta.is_none() && r0 == 0 && self.slots.is_empty() && self.lp.is_none()
            && (nhh,id,c.cand_block) == (32,128,8);
        let policy = if verify { std::env::var("DSX_VERIFY_INDEX").unwrap_or_default() } else { String::new() };
        let verify_tc = matches!(policy.as_str(), "tc" | "mx");
        let tc = self.g.arch >= 80 && (nhh, id) == (32, 128) && self.batch_rows.is_empty()
            && (verify_tc || (self.delta_active && std::env::var("DSX_DELTA_INDEX_TC").as_deref() != Ok("0"))
                || (self.verify_t == 0 && matches!(mode.as_str(), "1" | "mx")));
        let nq = n * nhh;
        let nk = (row_pos + n) / ratio;
        let mx = tc && mode == "mx" && self.g.arch == 120 && n >= 128 && nk > 0
            && option_env!("CUDA_ARCHS").unwrap_or("").split(',').any(|a| a == "120a")
            && (nq + nk) * 80 <= pb.w16.bytes;
        let mut verify_mx = tc && policy == "mx" && self.g.arch == 120 && nk > 0
            && option_env!("CUDA_ARCHS").unwrap_or("").split(',').any(|a| a == "120a");
        let list_stride = c.cand_blocks + 1;
        // Reserve every source together. A partial allocation must never
        // strand the model mid-window when the expert pool fills VRAM.
        if verify_mx && self.verify_tiles.is_none() && !self.verify_mx.is_empty() {
            let scratch = crate::handoff::MAXT * (32*80 + list_stride*4);
            let sizes: Vec<usize> = self.layers.iter().enumerate().map(|(i,l)| {
                if !c.index_sources.contains(&i) { return 0; }
                l.idx_cache.as_ref().map_or(0, |b| b.bytes / (id*2) * 80)
            }).collect();
            let bytes = sizes.iter().sum::<usize>() + scratch;
            let reserve = (|| -> Result<()> {
                anyhow::ensure!(self.g.mem_info()?.0 >= bytes + (64 << 20), "insufficient MX headroom");
                for (slot, size) in self.verify_mx.iter_mut().zip(sizes) {
                    if size > 0 { *slot = Some((self.g.alloc(size)?, 0)); }
                }
                self.verify_tiles = Some(self.g.alloc(scratch)?);
                Ok(())
            })();
            if let Err(err) = reserve {
                self.verify_mx.clear();
                tracing::warn!(%err, bytes, "MX index unavailable, using BF16 tensor cores");
            }
        }
        verify_mx &= self.verify_tiles.is_some();
        let mut tiles = 0;
        let (kernel, iq, stride, kc) = if verify_mx {
            // BF16 remains authoritative across session restores and speculative rollback.
            let src = self.idxk_src;
            let capacity = self.layers[src].idx_cache.as_ref().unwrap().bytes / (id * 2);
            anyhow::ensure!(nk <= capacity, "verify index capacity");
            let (cache, valid) = self.verify_mx[src].as_mut().unwrap();
            let first = (*valid).min(row_pos / ratio).min(nk);
            if first < nk {
                self.g.launch(self.k["index_pack_mx"], (((nk-first) as u32).div_ceil(16),1,1),256,0,
                    &[Arg::P(0),Arg::P(kc+(first*id*2) as u64),Arg::P(cache.ptr+(first*80) as u64),
                      Arg::I(0),Arg::I((nk-first) as i32)])?;
            }
            *valid = row_pos / ratio;
            let query = self.verify_tiles.as_ref().unwrap().ptr;
            self.g.launch(self.k["index_pack_mx"], ((nq as u32).div_ceil(16),1,1),256,0,
                &[Arg::P(pb.iq.ptr),Arg::P(0),Arg::P(query),Arg::I(nq as i32),Arg::I(0)])?;
            if li > c.cand_layer && nk.div_ceil(16) > c.cand_blocks {
                tiles = query + (nq*80) as u64;
            }
            ("index_verify_mx", query, 80, cache.ptr)
        } else if mx {
            self.g.launch(self.k["index_pack_mx"], (((nq + nk) as u32).div_ceil(16), 1, 1), 256, 0,
                &[Arg::P(pb.iq.ptr), Arg::P(kc), Arg::P(pb.w16.ptr), Arg::I(nq as i32), Arg::I(nk as i32)])?;
            ("index_score_mx", pb.w16.ptr, 80, pb.w16.ptr + (nq * 80) as u64)
        } else {
            (if tc { "indexer_score_tc" } else { "indexer_score" }, pb.iq.ptr, id * 4, kc)
        };
        for s0 in (0..n).step_by(SUB) {
            let rows = SUB.min(n - s0);
            let ns: Vec<i32> = (0..rows).map(|t| ((row_pos + s0 + t + 1) / ratio) as i32).collect();
            let n_max = *ns.last().unwrap() as usize;
            if n_max == 0 {
                // nothing visible yet: no compressed rows for these queries
                let neg = vec![-1i32; rows * c.idx_topk];
                self.up(pb, pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64, &neg)?;
                continue;
            }
            self.up(pb, pb.ns.ptr, &ns)?;
            let compact = self.batch_index != 0 && !self.batch_rows.is_empty() && (nhh,id,c.cand_block)==(32,128,8);
            if !self.batch_rows.is_empty() && n == 1 && self.tg_index != 0 {
                let mask = if li > c.cand_layer { pb.keep_tail.ptr + ((r0-keep0)*nbmax) as u64 } else { 0 };
                if !self.tg_score(li, row_pos, n_max, pb.iq.ptr, kc, pb.iw.ptr,
                    scores, pb.ns.ptr, mask, nbmax)? {
                    self.g.launch(self.k["indexer_score"],((n_max as u32).div_ceil(8),1,1),256,0,
                        &[Arg::P(pb.iq.ptr),Arg::P(kc),Arg::P(pb.iw.ptr),Arg::P(scores),Arg::P(pb.ns.ptr),
                          Arg::I(n_max as i32),Arg::I(nhh as i32),Arg::I(id as i32)])?;
                }
            } else if verify_mx {
                let count = if tiles != 0 {
                    self.g.launch(self.k["index_tiles"], (rows as u32,1,1),256,0,
                        &[Arg::P(pb.keep_tail.ptr),Arg::I(nbmax as i32),Arg::I(n_max as i32),
                          Arg::P(tiles),Arg::I(list_stride as i32)])?;
                    c.cand_blocks * 16
                } else { n_max };
                self.g.launch(self.k[kernel], ((count as u32).div_ceil(128),rows as u32,1),256,0,
                    &[Arg::P(iq),Arg::P(kc),Arg::P(pb.iw.ptr),Arg::P(scores),Arg::P(pb.ns.ptr),
                      Arg::I(n_max as i32),Arg::P(tiles),Arg::I(list_stride as i32)])?;
            } else if compact || policy == "mask" {
                let mask = if (self.batch_index >= 2 || policy == "mask") && li > c.cand_layer {
                    pb.keep_tail.ptr + ((r0 + s0 - keep0) * nbmax) as u64
                } else { 0 };
                self.g.launch(self.k["indexer_batch"], ((n_max as u32).div_ceil(8),rows as u32,1),256,0,
                    &[Arg::P(pb.iq.ptr),Arg::P(kc),Arg::P(pb.iw.ptr),Arg::P(scores),Arg::P(pb.ns.ptr),
                      Arg::I(n_max as i32),Arg::P(mask),Arg::I(nbmax as i32)])?;
            } else {
                self.g.launch(
                    self.k[kernel],
                    ((n_max as u32).div_ceil(if tc { 128 } else { 8 }), rows as u32, 1),
                    256,
                    0,
                    &[Arg::P(iq + (s0 * nhh * stride) as u64), Arg::P(kc), Arg::P(pb.iw.ptr + (s0 * nhh * 4) as u64), Arg::P(scores), Arg::P(pb.ns.ptr), Arg::I(n_max as i32), Arg::I(nhh as i32), Arg::I(id as i32)],
                )?;
            }
            let rr = crate::topk::Rows { scores: scores, lds: n_max, rows, ns: pb.ns.ptr, n_max };
            // the top-k scratch is shared with decode: never let a pass write past it
            let need = crate::topk::TopK::topk_scratch(n_max, c.idx_topk, rows).max(if li == c.cand_layer { crate::topk::TopK::blocks_scratch(n_max, c.cand_block, c.cand_blocks, rows) } else { 0 });
            anyhow::ensure!(need <= self.topk_scratch.bytes, "top-k scratch: {need} bytes needed for {rows} rows of {n_max}, {} allocated", self.topk_scratch.bytes);
            let out = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
            if li == c.cand_layer {
                self.topk.blocks(&self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, self.topk_scratch.ptr)?;
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
                // keep the candidate masks of the decoder tail's queries for layers 24..36
                for t in 0..rows {
                    let q = r0 + s0 + t;
                    if q >= tail_start {
                        self.g.dtod(pb.keep_tail.ptr + ((q - tail_start) * nbmax) as u64, pb.keep.ptr + (t * nbmax) as u64, nbmax)?;
                    }
                }
            } else if li > c.cand_layer {
                // decoder index layers: queries are the tail rows, masks saved by layer 20
                let mask = pb.keep_tail.ptr + ((r0 + s0 - keep0) * nbmax) as u64;
                self.topk.topk(&self.g, &rr, c.idx_topk, mask, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
            } else {
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
            }
        }
        Ok(())
    }

    fn pp_shared(&self, pb: &PrefillBufs, li: usize, x:u64, n:usize, out:u64) -> Result<()> {
        let c = &self.m.cfg;
        let (d,inter) = (c.dim,c.inter);
        // shared expert over all rows -> out
        let [gate, up, sd] = self.shared_matrices(li)?;
        self.gemm(pb, gate, x, pb.gg.ptr, n)?;
        self.gemm(pb, up, x, pb.gu.ptr, n)?;
        let lora = self.cur_lora;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w1, x, d, false, pb.gg.ptr, inter, n, super::looped::Z_W1, lo.scale)?;
            self.lora_add(&lo.w3, x, d, false, pb.gu.ptr, inter, n, super::looped::Z_W3, lo.scale)?;
        }
        self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        if sd.q6.is_some() {
            // h16 is already f16: dequant + GEMM directly
            let ([lo, hi, sc, d], _, dk) = sd.planes(0);
            let kk = sd.cols;
            self.g.launch(self.k[dk], ((kk as u32).div_ceil(256), sd.rows as u32, 1), 256, 0, &[Arg::P(lo), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::P(pb.w16.ptr), Arg::I(sd.rows as i32), Arg::I(kk as i32)])?;
        }
        let (sdw, sds, sdid) = sd.ptrs(0);
        if sd.q6.is_none() {
            self.g.launch(dq_kernel(&self.k, sdid, sd.cols), dq_grid(sdid, sd.rows, sd.cols), 256, 0, &[Arg::I(sdid), Arg::P(sdw), Arg::P(sds), Arg::P(pb.w16.ptr), Arg::I(sd.rows as i32), Arg::I(sd.cols as i32)])?;
        }
        if sd.act_fp8 {
            // FP8 checkpoint: the down input is fake-quantized to FP8 first (bf16 h -> f32 -> fp8 -> f16)
            bail!("prefill with the FP8 checkpoint's shared expert is not wired (use a GGUF export)");
        }
        self.g.gemm_f16(pb.h16.ptr, pb.w16.ptr, out, n, inter, d, d)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w2, pb.h16.ptr, inter, true, out, d, n, super::looped::Z_W2, lo.scale)?;
        }
        Ok(())
    }

    fn prefill_moe(&mut self, layer: Option<&LayerBuffer>, routed: Option<&mut RoutedReads>, pb: &PrefillBufs, li: usize, r0: usize, n: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let x = pb.x.ptr + (r0 * d * 4) as u64;
        let peer_min = if self.verify_t > 0 { self.peer_verify_min() } else { None };
        if self.verify_t > 0 && peer_min.is_none() {
            // a verify pass (<= 8 tokens): experts through the decode handoff (main GPU / aux GPUs / CPU), no weight streaming
            let a = pb.a.ptr + (r0 * d * 4) as u64;
            return self.moe_fast_t(li, x, a, n);
        }
        let tp0 = std::time::Instant::now();
        let l = &self.layers[li];
        // router (exact f32)
        // inputs are bf16-rounded, so bf16 x bf16 with f32 accumulation is exact
        self.g.launch(self.k["to_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.act16.ptr), Arg::I((n * d) as i32)])?;
        self.g.gemm_bf16(pb.act16.ptr, l.gate_w.buf.ptr, pb.tmp_ptr(), n, d, c.n_experts, c.n_experts)?;
        let (sel_buf, wts_buf) = (pb.gg.ptr, pb.go.ptr); // [n][k] each; both free until the experts run
        self.g.launch(self.k["router_topk"], (n as u32, 1, 1), 32, 0, &[Arg::P(pb.tmp_ptr()), Arg::P(l.gate_bias.ptr), Arg::P(sel_buf), Arg::P(wts_buf), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        // tokens inside an image span select with the vision bias (model.py Gate: bias_vl)
        if let Some(bvl) = &l.gate_bias_vl {
            for &(lo, hi) in &self.img_rows {
                let (a, b) = (lo.max(r0), hi.min(r0 + n));
                if a >= b {
                    continue;
                }
                let t0 = a - r0;
                let (ek, k4) = ((t0 * c.n_experts * 4) as u64, (t0 * c.top_k * 4) as u64);
                self.g.launch(self.k["router_topk"], ((b - a) as u32, 1, 1), 32, 0, &[Arg::P(pb.tmp_ptr() + ek), Arg::P(bvl.ptr), Arg::P(sel_buf + k4), Arg::P(wts_buf + k4), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
            }
        }
        let sel: Vec<i32> = self.g.download(sel_buf, n * c.top_k)?;
        let wts: Vec<f32> = self.g.download(wts_buf, n * c.top_k)?;
        // routed experts grouped by expert
        let mut by: Vec<Vec<(i32, f32)>> = vec![vec![]; c.n_experts];
        for t in 0..n {
            for j in 0..c.top_k {
                by[sel[t * c.top_k + j] as usize].push((t as i32, wts[t * c.top_k + j]));
            }
        }
        let ml = &m.layers[li];
        // one upload of every expert's token rows and weights, then the per-expert kernels run without host syncs
        let mut all_rows: Vec<i32> = Vec::with_capacity(n * c.top_k);
        let mut all_w: Vec<f32> = Vec::with_capacity(n * c.top_k);
        let mut spans = vec![];
        for (e, toks) in by.iter().enumerate() {
            if !toks.is_empty() {
                spans.push((e, all_rows.len(), toks.len()));
                all_rows.extend(toks.iter().map(|x| x.0));
                all_w.extend(toks.iter().map(|x| x.1));
            }
        }
        self.g.htod_sync(pb.rows.ptr, &all_rows)?;
        self.g.htod_sync(pb.wrow.ptr, &all_w)?;
        // each aux GPU takes its resident experts; the experts on no GPU stream in over the main GPU's link and the
        // streaming aux GPUs' links, each to the GPU whose link frees up first (bytes / relative link speed, an aux
        // GPU starting with the f16 x it receives and the f32 sum it sends back). Link speeds count in quarters of the
        // main GPU's, so run-to-run noise in the startup measurement does not move experts between GPUs (which
        // changes the order of the f32 sums, and so the output in the last bits)
        let streamers: Vec<usize> = (0..self.aux.len()).filter(|&i| !self.skip_experts && self.aux[i].pre.as_ref().is_some_and(|p| !p.estage.is_empty())).collect();
        let rel = |gbs: f64| ((gbs / self.main_gbs * 4.0).round() / 4.0).max(0.25);
        let bw: Vec<f64> = std::iter::once(stream_main_weight()).chain(streamers.iter().map(|&i| rel(self.aux[i].pre.as_ref().unwrap().link_gbs))).collect();
        let mut queued: Vec<f64> = bw.iter().enumerate().map(|(j, b)| if j == 0 { 0.0 } else { (n * d * 6) as f64 / b }).collect();
        let mut aux_spans: Vec<Vec<(usize, usize, usize)>> = vec![vec![]; self.aux.len()];
        let mut main_spans = Vec::with_capacity(spans.len());
        // the CPU worker's share: of the experts no GPU holds, those with the fewest tokens, while the CPU's estimated
        // time (pre_cpu_us per expert-token) stays below what is left for the main GPU's link (a few-token expert
        // costs the link its whole weight, the CPU only a GEMV per token)
        let resident = |e: usize| self.exp0.as_ref().is_some_and(|s| s.has(li, e)) || self.aux.iter().any(|a| a.pre.is_some() && !self.skip_experts && a.exp.has(li, e));
        let mut on_cpu = vec![false; c.n_experts];
        let mut cpu_spans = vec![];
        if let Some(min) = peer_min {
            // Prioritize repeated experts for double-buffered transfers. File
            // misses remain on CPU so neither GPU's copy queue faults mmap pages.
            use std::sync::atomic::Ordering::Relaxed;
            let worker = self.worker.as_ref().unwrap();
            spans.sort_by_key(|sp| std::cmp::Reverse(sp.2));
            for &(e, _, nt) in &spans {
                let score = &worker.score[li * c.n_experts + e];
                score.store((f32::from_bits(score.load(Relaxed)) + nt as f32).to_bits(), Relaxed);
                on_cpu[e] = !resident(e) && (nt < min || self.arena.and_then(|a| a.get(li, e)).is_none());
            }
            worker.picks[0].fetch_add(sel.len() as u64, Relaxed);
            worker.picks[1].fetch_add(spans.iter().filter(|s| on_cpu[s.0]).map(|s| s.2 as u64).sum(), Relaxed);
        } else if self.worker.is_some() && prefill_cpu() && n <= prefill_cpu_max_n() {
            // the link speed in 4 GB/s steps: startup measurement noise must not move experts between the CPU and the
            // GPU (a different split changes the order of the f32 sums, and so the outputs in the last bits)
            let link = ((self.main_gbs / 4.0).round() * 4.0).max(1.0) * 1e9;
            let mut cand: Vec<(usize, usize, f64)> = spans
                .iter()
                .filter(|sp| !resident(sp.0))
                .map(|sp| {
                    let ex = &ml.experts[sp.0];
                    (sp.0, sp.2, (ex.gate.bytes().len() + ex.up.bytes().len() + ex.down.bytes().len()) as f64)
                })
                .collect();
            cand.sort_by_key(|c| c.1);
            let mut link_s: f64 = cand.iter().map(|c| c.2 / link).sum();
            let mut cpu_s = 0.0;
            for &(e, nt, bytes) in &cand {
                let (cc, cl) = (pre_cpu_cost(nt) * pre_cpu_us() * 1e-6, bytes / link);
                if cpu_s + cc > link_s - cl {
                    break;
                }
                cpu_s += cc;
                link_s -= cl;
                on_cpu[e] = true;
            }
        }
        let dry = std::env::var_os("DSX_PRE_CPU_DRY").is_some();
        let layer = if let Some(r) = routed {
            let ids: Vec<_> = spans.iter().map(|sp| sp.0).filter(|&e| {
                (dry || !on_cpu[e]) && !resident(e) && !self.arena.is_some_and(|a| a.get(li, e).is_some())
            }).collect();
            let t = std::time::Instant::now();
            r.bytes += r.pool.install(|| r.buffer.fill(m, li, &ids, Some(&r.reader)));
            r.elapsed += t.elapsed();
            Some(&r.buffer)
        } else { layer };
        for sp in spans {
            let e = sp.0;
            if on_cpu[e] {
                cpu_spans.push(sp);
            }
            if on_cpu[e] && !dry {
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                main_spans.push(sp);
            } else if let Some(i) = self.aux.iter().position(|a| a.pre.is_some() && !self.skip_experts && a.exp.has(li, e)) {
                aux_spans[i].push(sp);
            } else {
                let ex = &ml.experts[e];
                let bytes = (ex.gate.bytes().len() + ex.up.bytes().len() + ex.down.bytes().len()) as f64;
                let j = (0..bw.len()).min_by(|&i, &j| (queued[i] + bytes / bw[i]).total_cmp(&(queued[j] + bytes / bw[j]))).unwrap();
                queued[j] += bytes / bw[j];
                if peer_min.is_some() {
                    self.verify_work[if j == 0 { 3 } else { 4 }] += 1;
                    self.verify_work[5] += sp.2 as u64;
                }
                if j == 0 { main_spans.push(sp) } else { aux_spans[streamers[j - 1]].push(sp) }
            }
        }
        if peer_min.is_some() {
            self.verify_work[0] += main_spans.len() as u64;
            self.verify_work[1] += aux_spans.iter().map(|v| v.len() as u64).sum::<u64>();
            self.verify_work[2] += cpu_spans.len() as u64;
        }
        // GPU0's resident experts with few tokens: decode's T16 kernels over all their picks at once (no f16 copy of the
        // weights, ~7 launches per 64 tokens instead of ~10 per expert); the rest keep dequant + GEMM
        let ntd = pre_dev_nt();
        let (dev_spans, spans): (Vec<_>, Vec<_>) = if ntd > 0 && self.exp0.as_ref().is_some_and(|s| s.is_t16_layer(li)) {
            main_spans.into_iter().partition(|&(e, _, nt)| nt <= ntd && self.exp0.as_ref().unwrap().has(li, e))
        } else {
            (vec![], main_spans)
        };
        let k = c.top_k;
        let al = |b: usize| b.div_ceil(256) * 256;
        let (o_sel, o_wts) = (al(n * c.n_experts * 4), al(n * c.n_experts * 4) + al(n * k * 4));
        let (o_out, o_scr) = (o_wts + al(n * k * 4), o_wts + al(n * k * 4) + al(n * d * 4));
        let need = o_scr + crate::experts::T16Ptrs::bytes(PRE_DEV_TB * k, d, inter);
        let (dev_spans, spans) = if !dev_spans.is_empty() && need > pb.tmp_bytes() {
            // no room in the scratch: everything through dequant + GEMM
            let mut all = spans;
            all.extend(dev_spans);
            (vec![], all)
        } else {
            (dev_spans, spans)
        };
        // the CPU's experts start now, in windows of MAX_TOKENS rows, and run through the GPUs' whole layer
        let cpu_job = !cpu_spans.is_empty();
        if cpu_job {
            let mt = crate::cpu::moe::MAX_TOKENS;
            let mut job = crate::handoff::PrefillJob { layer: li, n, windows: vec![], x: self.g.download::<f32>(x, n * d)?, out: vec![] };
            for t0 in (0..n).step_by(mt) {
                let t = mt.min(n - t0);
                let (mut ids, mut w) = (vec![], vec![]);
                for &(e, off, nt) in &cpu_spans {
                    let rows = &all_rows[off..off + nt];
                    if !rows.iter().any(|&r| (r as usize) >= t0 && (r as usize) < t0 + t) {
                        continue;
                    }
                    let i = ids.len();
                    ids.push(e);
                    w.resize((i + 1) * t, 0.0);
                    for (k, &r) in rows.iter().enumerate() {
                        let r = r as usize;
                        if r >= t0 && r < t0 + t {
                            w[i * t + r - t0] = all_w[off + k];
                        }
                    }
                }
                job.windows.push((t0, t, ids, w));
            }
            self.worker.as_ref().unwrap().pre.submit(job);
        }
        let use_aux = aux_spans.iter().any(|v| !v.is_empty());
        let io = std::env::var("DSX_PP_PEER_IO").unwrap_or_default();
        let peer_io = self.tp.is_some() && self.aux.len() == 1 && self.verify_t == 0
            && matches!(io.as_str(), "1" | "push");
        // The attention projection workspace is free throughout MoE.
        // Push into it as soon as the last auxiliary expert completes.
        let push = peer_io && io == "push" && pb.r.bytes >= n * d * 4;
        if use_aux {
            self.prefill_ship_x(pb, x, n, peer_io)?;
        }
        let tp1 = std::time::Instant::now();
        self.pp_shared(pb,li,x,n,pb.out.ptr)?;
        if self.skip_experts {
            // profiling only: shared expert alone
            let a = pb.a.ptr + (r0 * d * 4) as u64;
            self.g.dtod(a, pb.out.ptr, n * d * 4)?;
            return Ok(());
        }
        self.prof_mark("prefill moe . router+shared+aux ship", tp0)?;
        if !dev_spans.is_empty() {
            let tpd = std::time::Instant::now();
            let s0 = self.exp0.as_ref().unwrap();
            let mut on_dev = vec![false; c.n_experts];
            for &(e, _, _) in &dev_spans {
                on_dev[e] = true;
            }
            // picks of the other experts point at one that is not resident here, so the kernels skip them
            let sentinel = (0..c.n_experts).find(|&e| !s0.has(li, e)).unwrap_or(0) as i32;
            let sel_dev: Vec<i32> = sel.iter().map(|&e| if on_dev[e as usize] { e } else { sentinel }).collect();
            let base = pb.tmp_ptr();
            self.up(pb, base + o_sel as u64, &sel_dev)?;
            self.up(pb, base + o_wts as u64, &wts)?;
            for t0 in (0..n).step_by(PRE_DEV_TB) {
                let tb = PRE_DEV_TB.min(n - t0);
                s0.run_t16_ext(&self.g, li, base + (o_sel + t0 * k * 4) as u64, base + (o_wts + t0 * k * 4) as u64, k, tb, x + (t0 * d * 4) as u64, base + (o_out + t0 * d * 4) as u64, base + o_scr as u64)?;
            }
            self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(base + o_out as u64), Arg::I((n * d) as i32)])?;
            self.prof_mark("prefill moe . resident few-token experts (decode kernels)", tpd)?;
        }
        // the aux GPUs start once x has reached pinned memory (queued ahead of the shared expert, which covers the wait)
        let mut qs = if use_aux { self.prefill_aux_begin(pb, li, n, &aux_spans, &all_rows, &all_w, peer_io)? } else { vec![] };
        let main = ExpQueue { g: &self.g, k: &self.k, gather: "gather_f16", x, rows: pb.rows.ptr, wrow: pb.wrow.ptr, gx16: pb.gx16.ptr, tx16: pb.tx16.ptr, gg: pb.gg.ptr, gu: pb.gu.ptr, h16: pb.h16.ptr, go: pb.go.ptr, w16: pb.w16.ptr, out: pb.out.ptr, store: self.exp0.as_ref(), estage: &pb.estage, ev_ready: &pb.ev_ready, ev_free: &pb.ev_free, nstaged: 0 };
        main.start()?;
        qs.insert(0, (usize::MAX, main, spans));
        // enqueue round-robin by progress through each GPU's list: a CUDA stream takes ~1K queued operations before
        // the host blocks, so queueing one GPU's whole layer first would idle the others behind it
        let mut next = vec![0usize; qs.len()];
        while let Some(j) = (0..qs.len()).filter(|&j| next[j] < qs[j].2.len()).min_by(|&a, &b| (next[a] as f64 / qs[a].2.len() as f64).total_cmp(&(next[b] as f64 / qs[b].2.len() as f64))) {
            let (e, off, nt) = qs[j].2[next[j]];
            next[j] += 1;
            self.queue_expert(layer, &mut qs[j].1, li, e, off, nt)?;
        }
        for (i, q, _) in qs.iter().skip(1) {
            if push {
                q.g.dtod(pb.r.ptr, q.out, n * d * 4)?;
                continue;
            }
            if peer_io { continue; }
            let oh = unsafe { std::slice::from_raw_parts_mut(self.aux[*i].pre.as_ref().unwrap().out_host.host_ptr() as *mut f32, n * d) };
            q.g.dtoh(oh, q.out)?;
        }
        drop(qs);
        self.g.bind();
        self.prof_mark("prefill moe . expert loops", tp1)?;
        let tp2 = std::time::Instant::now();
        for (a, sp) in self.aux.iter().zip(&aux_spans) {
            if sp.is_empty() {
                continue;
            }
            a.g.sync()?;
            self.g.bind();
            let gp = a.pre.as_ref().unwrap();
            let sum = if push {
                pb.r.ptr
            } else if peer_io {
                gp.out.ptr
            } else {
                self.g.htod(pb.go.ptr, &gp.out_host.as_slice::<f32>()[..n * d])?;
                pb.go.ptr
            };
            self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(sum), Arg::I((n * d) as i32)])?;
        }
        self.prof_mark("prefill moe . wait aux GPUs + add", tp2)?;
        if cpu_job {
            let tp3 = std::time::Instant::now();
            let job = self.worker.as_ref().unwrap().pre.wait();
            if peer_min.is_some() { self.verify_work[6] += tp3.elapsed().as_micros() as u64; }
            self.prof_mark("prefill moe . wait CPU experts", tp3)?;
            if std::env::var_os("DSX_PRE_CPU_DRY").is_some() {
                // debugging: the GPUs computed these experts too; the CPU's sums are dropped. DSX_PRE_CPU_CMP=1: the
                // CPU's experts once more on the GPU alone, into a zeroed buffer, against the CPU's sums
                if std::env::var_os("DSX_PRE_CPU_CMP").is_some() {
                    let cmp = self.g.alloc(n * d * 4)?;
                    self.g.memset(cmp.ptr, n * d * 4)?;
                    let mut q = ExpQueue { g: &self.g, k: &self.k, gather: "gather_f16", x, rows: pb.rows.ptr, wrow: pb.wrow.ptr, gx16: pb.gx16.ptr, tx16: pb.tx16.ptr, gg: pb.gg.ptr, gu: pb.gu.ptr, h16: pb.h16.ptr, go: pb.go.ptr, w16: pb.w16.ptr, out: cmp.ptr, store: self.exp0.as_ref(), estage: &pb.estage, ev_ready: &pb.ev_ready, ev_free: &pb.ev_free, nstaged: 0 };
                    q.start()?;
                    for &(e, off, nt) in &cpu_spans {
                        self.queue_expert(layer, &mut q, li, e, off, nt)?;
                    }
                    let gpu: Vec<f32> = self.g.download(cmp.ptr, n * d)?;
                    let num: f64 = job.out.iter().zip(&gpu).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = gpu.iter().map(|b| (*b as f64).powi(2)).sum();
                    let (mut worst, mut wr) = (0f64, 0usize);
                    for r in 0..n {
                        let nr: f64 = (0..d).map(|i| ((job.out[r * d + i] - gpu[r * d + i]) as f64).powi(2)).sum();
                        let dr: f64 = (0..d).map(|i| (gpu[r * d + i] as f64).powi(2)).sum();
                        if dr > 0.0 && (nr / dr).sqrt() > worst {
                            worst = (nr / dr).sqrt();
                            wr = r;
                        }
                    }
                    eprintln!("pre-cpu cmp layer {li}: r0 {r0} n {n}, {} experts on the CPU, CPU vs GPU rel {:.3e}, worst row {wr} rel {worst:.3e}", cpu_spans.len(), (num / den.max(1e-30)).sqrt());
                }
                return self.finish_moe(pb, r0, n);
            }
            // in stream order: the last experts may still be using go (a synchronous copy is not ordered against the
            // stream and overwrote it, nondeterministic outputs); from pageable memory the call returns once staged
            self.g.htod(pb.go.ptr, &job.out)?;
            self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(pb.go.ptr), Arg::I((n * d) as i32)])?;
        }
        self.finish_moe(pb, r0, n)
    }

    /// a = bf16(out)
    fn finish_moe(&self, pb: &PrefillBufs, r0: usize, n: usize) -> Result<()> {
        let d = self.m.cfg.dim;
        let a = pb.a.ptr + (r0 * d * 4) as u64;
        self.g.dtod(a, pb.out.ptr, n * d * 4)?;
        self.g.launch(self.k["round_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::I((n * d) as i32)])
    }
}

/// One Engram layer's rows for the last `tn` tokens of `hist`, in per-token order ([tn][(ngram-1)*heads][dim]).
pub(crate) struct EngramRows {
    eidx: usize,
    rows: Vec<f32>,
    n: usize,
    distinct: usize,
    hash_s: f64,
    gather_s: f64,
}

/// Hash the chunk's n-grams, read the distinct rows on 32 plain threads (deep NVMe queue; rayon's pool shares cores
/// with the spinning CPU-expert workers), then expand them back to per-token order.
pub(crate) fn engram_gather(m: &Model, hist: &[i64], tn: usize, eidx: usize) -> Result<EngramRows> {
    let base = hist.len() - tn; // history index of the chunk's first token
    let t_h = std::time::Instant::now();
    let ids: Vec<u64> = (0..tn).flat_map(|t| m.engram_hashes_for(&hist[..base + t + 1], eidx)).collect();
    let hash_s = t_h.elapsed().as_secs_f64();
    gather_ids(m,tn,eidx,&ids,hash_s)
}

fn gather_ids(m:&Model,tn:usize,eidx:usize,ids:&[u64],hash_s:f64)->Result<EngramRows> {
    let t_h = std::time::Instant::now();
    let c = &m.cfg;
    let tabs = m.engram.as_ref().ok_or_else(|| anyhow::anyhow!("engram tables not loaded"))?;
    let tab = tabs.layer(eidx, c.engram_dim)?;
    let tab = &tab;
    let hd = c.engram_dim;
    let per = (c.engram_ngram - 1) * c.engram_heads;
    anyhow::ensure!(ids.len()==tn*per, "bad Engram row count");
    let mut uniq = ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let mut ubuf = vec![0f32; uniq.len() * hd];
    let nthreads = 32;
    let per_thread = uniq.len().div_ceil(nthreads).max(1);
    std::thread::scope(|sc| {
        for (chunk, idc) in ubuf.chunks_mut(per_thread * hd).zip(uniq.chunks(per_thread)) {
            sc.spawn(move || {
                crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().all);
                for (o, &row) in chunk.chunks_mut(hd).zip(idc) {
                    tab.row(row as usize, o);
                }
            });
        }
    });
    let mut rows = vec![0f32; tn * per * hd];
    for (o, id) in rows.chunks_mut(hd).zip(ids.iter()) {
        let u = uniq.binary_search(id).unwrap();
        o.copy_from_slice(&ubuf[u * hd..(u + 1) * hd]);
    }
    let gather_s = t_h.elapsed().as_secs_f64();
    Ok(EngramRows { eidx, rows, n: ids.len(), distinct: uniq.len(), hash_s, gather_s })
}
