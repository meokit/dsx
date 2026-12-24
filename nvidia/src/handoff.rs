//! Per-layer expert handoff through mapped host memory, with no host round trips inside a token.
//!
//! GPU0 publishes each layer's picks and expert input (`publish_route`) and raises `route`. The CPU worker thread
//! (spinning on core 16) computes the RAM-resident experts and raises `cpu`. Each aux GPU's stream waits on `route`
//! (cuStreamWaitValue32), runs its resident experts and raises its own flag (`aux_flag`). GPU0 waits on all of them
//! and adds everything (`combine_experts`). Flags are sequence numbers: token k, visit v -> k * visits + v + 1 (a visit is
//! a layer, or with the loop adapter a layer on one pass).

use crate::cpu::moe::{CpuMoe, ExpertW};
use crate::cpu::pool::{Pool, pin_to, topology};
use crate::gpu::HostBuf;
use crate::model::Model;
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

pub const ROUTE: usize = 0;
pub(crate) const USB_WAKE: usize = NTOK + 32;
pub(crate) fn warm_request() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| matches!(std::env::var("DSX_PEER_WARM").as_deref(), Ok("request" | "both")))
}
pub const CPU: usize = 64;
/// aux GPU 0's flag; further aux GPUs use the free lines between WTS and X (`aux_flag`)
pub const GPU1: usize = 128;
pub const NTOK: usize = 192;
pub const SEL: usize = 256;
pub const WTS: usize = 768;
pub const X: usize = 1536;
/// tokens per handoff (verify batches)
pub const MAXT: usize = 8;
/// One causal pass can cover two GEMV tiles without adding session slots.
pub const DELTA_ROWS: usize = 16;
/// aux GPUs the exchange has flags and result slots for
pub const MAX_AUX: usize = 5;

/// flag offset of aux GPU `i`
pub fn aux_flag(i: usize) -> usize {
    assert!(i < MAX_AUX);
    if i == 0 { GPU1 } else { 1280 + 64 * (i - 1) }
}

/// result slot offset of aux GPU `i` ([DELTA_ROWS][dim] f32; combine_experts reads the same layout)
pub fn aux_y(i: usize, dim: usize) -> usize {
    X + (128 + 64 * i) * dim
}

/// DSX_DEFER: the CPU's deferred results alternate between two slots by layer (even layers here, odd in y_cpu3), after
/// the aux slots; y_cpu keeps the CPU's immediate experts
pub fn y_cpu2(dim: usize) -> usize {
    aux_y(MAX_AUX, dim)
}
pub fn y_cpu3(dim: usize) -> usize {
    y_cpu2(dim) + DELTA_ROWS * 4 * dim
}

/// Eight speculative expert IDs. Written on the routing stream before ROUTE.
pub const PRED: usize = DIAG - 192;
pub(crate) mod lookahead;
pub(crate) mod l3;
pub(crate) mod retain;
pub(crate) use lookahead::IDS as LOOK_IDS;

/// DSX_DEFER: the CPU raises this to a layer's sequence number when its deferred experts are in their slot
pub const CPUD: usize = DIAG - 128;

/// DSX_DEFER: the CPU raises this to a layer's sequence number once it has copied that layer's picks and input, so the
/// main GPU may publish the next layer over them
pub const XACK: usize = DIAG - 64;

/// DSX_DEFER=R: in decode, the CPU's experts the router ranked R or lower (0 = best of the 6) are added in layer L+1
/// instead of layer L, so the main GPU does not wait for them inside the layer; the last layer waits for everything.
/// Changes outputs (expert deferral as in KTransformers, SOSP '25, which keeps the top-ranked experts immediate).
pub fn defer() -> Option<usize> {
    static D: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DSX_DEFER").ok().and_then(|v| v.parse().ok()))
}

pub struct Xch {
    pub(crate) retain: std::sync::OnceLock<retain::Retain>,
    pub(crate) retaining: AtomicBool,
    pub(crate) look_base: std::sync::atomic::AtomicU64,
    pub(crate) spec_pair: AtomicBool,
    pub buf: HostBuf,
    pub dim: usize,
}

pub fn predict_n() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| if defer().is_some() { 0 } else { std::env::var("DSX_TG_PREDICT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(8) })
}

// The worker borrows the model until shutdown. Drain outstanding hints even on
// unwinding, before the worker joins and its caller can release the mappings.
#[derive(Default)]
struct PendingHints(Arc<AtomicU32>);

impl Drop for PendingHints {
    fn drop(&mut self) {
        while self.0.load(Ordering::Acquire) != 0 {
            std::thread::yield_now();
        }
    }
}

impl PendingHints {
    fn submit(&self, pool: &rayon::ThreadPool, f: impl FnOnce() + Send + 'static) {
        let count = self.0.clone();
        count.fetch_add(1, Ordering::Relaxed);
        pool.spawn(move || {
            f();
            count.fetch_sub(1, Ordering::AcqRel);
        });
    }
}

#[derive(Default)]
struct ReadSlot {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

impl ReadSlot {
    fn load(&mut self, reader: &crate::experts::DirectReader, src: &[u8]) {
        self.len = 0;
        self.buf.resize(src.len() + 12288, 0);
        let pad = (self.buf.as_ptr() as usize).wrapping_neg() & 4095;
        if let Ok(skip) = reader.read_aligned(src, &mut self.buf[pad..]) {
            self.start = pad + skip;
            self.len = src.len();
        }
    }
    fn data(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}

// Only a scheduling hint. A warm mapping still works if evicted after this probe.
fn cold(src: &[u8]) -> bool {
    unsafe extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    }
    let p = src.as_ptr() as usize;
    let len = (p & 4095) + src.len();
    let mut pages = vec![0u8; len.div_ceil(4096)];
    (unsafe { mincore((p & !4095) as *mut std::ffi::c_void, len, pages.as_mut_ptr()) == 0 }) && pages.iter().filter(|&&v| v & 1 != 0).count() * 2 < pages.len()
}

impl Xch {
    pub fn new(dim: usize) -> Result<Xch> {
        let end = y_cpu3(dim) + DELTA_ROWS * 4 * dim;
        anyhow::ensure!(end <= retain::BASE, "exchange: dim {dim} too large for {MAX_AUX} aux slots below DIAG");
        Ok(Xch { retain: Default::default(), retaining: AtomicBool::new(false), look_base: Default::default(), spec_pair: AtomicBool::new(false), buf: HostBuf::new(DIAG + 16 * 64)?, dim }) // 64 layers of diagnostics
    }
    pub fn at<T>(&self, off: usize) -> *mut T {
        unsafe { self.buf.host_ptr().add(off) as *mut T }
    }
    pub fn flag(&self, off: usize) -> &AtomicU32 {
        unsafe { &*(self.at::<AtomicU32>(off)) }
    }
    /// tokens in the current handoff
    pub fn ntok(&self) -> usize {
        unsafe { std::ptr::read_volatile(self.at::<i32>(NTOK)) as usize }
    }
    /// [t][k] picks / weights of `n` tokens
    pub fn sel(&self, n: usize) -> &[i32] {
        unsafe { std::slice::from_raw_parts(self.at(SEL), n) }
    }
    pub fn wts(&self, n: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(WTS), n) }
    }
    pub fn x(&self, t: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.at(X), t * self.dim) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn y_cpu(&self, t: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.at(X + 64 * self.dim), t * self.dim) }
    }
    /// deferred result slot of visit `l` under DSX_DEFER (even visits: y_cpu2, odd: y_cpu3)
    #[allow(clippy::mut_from_ref)]
    pub fn y_cpu_deferred(&self, l: usize, t: usize) -> &mut [f32] {
        let off = if l % 2 == 0 { y_cpu2(self.dim) } else { y_cpu3(self.dim) };
        unsafe { std::slice::from_raw_parts_mut(self.at(off), t * self.dim) }
    }
    #[allow(clippy::mut_from_ref)]
    pub fn y_aux(&self, i: usize, t: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.at(aux_y(i, self.dim)), t * self.dim) }
    }
}

/// A prefill layer's share of routed experts for the CPU worker (prefill_moe): token windows of at most MAX_TOKENS
/// rows, each with its experts and their [expert][t] routing weights over the window's rows; x [n][dim] in; out
/// [n][dim] = the sum of the CPU experts' outputs.
#[derive(Default)]
pub struct PrefillJob {
    pub layer: usize,
    pub n: usize,
    pub windows: Vec<(usize, usize, Vec<usize>, Vec<f32>)>,
    pub x: Vec<f32>,
    pub out: Vec<f32>,
}

/// The worker takes a submitted job between decode handoffs (prefill has none): state 0 idle, 1 submitted, 2 done.
#[derive(Default)]
pub struct PrefillChan {
    pub state: AtomicU32,
    pub job: std::sync::Mutex<PrefillJob>,
}

impl PrefillChan {
    pub fn submit(&self, job: PrefillJob) {
        *self.job.lock().unwrap() = job;
        self.state.store(1, Ordering::Release);
    }
    /// wait for the submitted job and take it back (with its out)
    pub fn wait(&self) -> PrefillJob {
        while self.state.load(Ordering::Acquire) != 2 {
            std::hint::spin_loop();
        }
        let j = std::mem::take(&mut *self.job.lock().unwrap());
        self.state.store(0, Ordering::Release);
        j
    }
}

pub struct CpuWorker {
    pub pre: Arc<PrefillChan>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    pub busy_ns: Arc<std::sync::atomic::AtomicU64>,
    /// [idle between layers, prep (copy + union), forward] in ns, summed
    pub split_ns: Arc<[std::sync::atomic::AtomicU64; 3]>,
    /// per layer: [sum of (CPU wall clock when the picks were seen - GPU globaltimer at publish) ns, count]
    pub leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>>,
    /// [layer * E + expert]: the CPU computes it (not resident on a GPU); changed only between tokens
    pub on_cpu: Arc<Vec<AtomicBool>>,
    /// [layer * E + expert]: picks, decayed x decay() (0.97) per decode pass (f32 bits), for adaptive GPU residency
    pub score: Arc<Vec<AtomicU32>>,
    /// [routed picks, picks computed by the CPU]
    pub picks: Arc<[std::sync::atomic::AtomicU64; 2]>,
}

/// u64 slots next to the flags: GPU publish time (ROUTE + 8), CPU store time (CPU + 8); per-layer GPU-side
/// handoff sums at DIAG + 16 * layer
pub const DIAG: usize = 4 << 20;

/// usage score decay per decode pass (DSX_DECAY, default 0.97)
pub fn decay() -> f32 {
    static D: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var("DSX_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.97))
}

pub fn wall_ns() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
}

impl CpuWorker {
    /// `on_cpu[l][e]`: the CPU computes expert e of layer l (not resident on a GPU).
    /// `visits`: the layer of each handoff in a token (the layers in order, or the loop adapter's walk, which visits
    /// the core layers once per pass)
    pub fn spawn(m: &'static Model, xch: &'static Xch, on_cpu: Vec<Vec<bool>>, top_k: usize, arena: Option<&'static crate::experts::Arena>, visits: Vec<usize>, device: i32) -> Result<CpuWorker> {
        let (init,wait) = std::sync::mpsc::sync_channel(1);
        let ne = m.cfg.n_experts;
        let on_cpu: Arc<Vec<AtomicBool>> = Arc::new(on_cpu.iter().flatten().map(|&b| AtomicBool::new(b)).collect());
        let score: Arc<Vec<AtomicU32>> = Arc::new((0..on_cpu.len()).map(|_| AtomicU32::new(0)).collect());
        let (oc, sc) = (on_cpu.clone(), score.clone());
        let picks: Arc<[std::sync::atomic::AtomicU64; 2]> = Arc::new(Default::default());
        let pk = picks.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let busy_ns = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let split_ns: Arc<[std::sync::atomic::AtomicU64; 3]> = Arc::new(Default::default());
        let leg1_ns: Arc<Vec<[std::sync::atomic::AtomicU64; 2]>> = Arc::new((0..m.cfg.n_layers).map(|_| Default::default()).collect());
        let (st, busy, split, leg1) = (stop.clone(), busy_ns.clone(), split_ns.clone(), leg1_ns.clone());
        let pre: Arc<PrefillChan> = Arc::new(PrefillChan::default());
        let pc = pre.clone();
        let handle = std::thread::Builder::new()
            .name("cpu-experts".into())
            .spawn(move || {
                let mut loader = if lookahead::mode()>0 {
                    match lookahead::Loader::new(m, device, arena.unwrap(), xch) {
                        Ok(loader) => Some(loader),
                        Err(e) => { let _=init.send(Err(e)); return; }
                    }
                } else { None };
                let _=init.send(Ok(()));
                let topo = topology();
                let mode = std::env::var("DSX_TG_IO").unwrap_or_default();
                let reader = match &m.src {
                    crate::model::Source::Gguf(g) if defer().is_none() && matches!(mode.as_str(), "direct" | "buffered") => crate::experts::DirectReader::open_mode(g, mode == "direct").ok(),
                    _ => None,
                };
                let hint = mode == "hint" && defer().is_none();
                let io = (hint || reader.is_some() || predict_n() > 0).then(|| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(8)
                        .thread_name(|i| format!("tg-io-{i}"))
                        .start_handler(|_| {
                            crate::cpu::pool::pin_to_set(&topology().all);
                        })
                        .build()
                        .expect("TG pool")
                });
                let mut slots: Vec<ReadSlot> = (0..top_k * 3).map(|_| ReadSlot::default()).collect();
                let pending = PendingHints::default();
                let mut prev = Vec::<i32>::new();
                let (mut hits, mut guesses, mut reads, mut failed) = (0u64, 0u64, 0u64, 0u64);
                pin_to(topo.worker);
                // reference layout: 14 threads on CPUs 0-13 (P-cores 0-6; other machines: cpu::pool::topology()): 24 ms/token of CPU experts vs 30 with 8 threads (measured on the
                // 1017 quant); CPUs 14-15 stay for the thread issuing GPU work and helpers. DSX_CPU_THREADS overrides.
                // Spin 50 ms between jobs (decode layers come every ~1 ms), then sleep so prefill gets the cores.
                // DSX_CPU_LIST=0,2,4 pins the pool to exactly those CPUs (experiments with core layouts)
                let list: Option<Vec<usize>> = std::env::var("DSX_CPU_LIST").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
                let n = std::env::var("DSX_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(topo.default_threads()).min(topo.max_threads());
                let cpus: Vec<usize> = list.unwrap_or_else(|| topo.pool[..n].to_vec());
                let mut cm = CpuMoe::new(Pool::new(&cpus, Duration::from_millis(50)));
                let nl = m.cfg.n_layers;
                let nv = visits.len();
                let d = m.cfg.dim;
                let mut seq = 0u32;
                let mut x = vec![0f32; d];
                let mut y = vec![0f32; d];
                let mut t_done = std::time::Instant::now();
                // profiling only (DSX_CPU_NOOP=1): skip the CPU experts to time the bare handoff (wrong output)
                let read_ahead = std::env::var("DSX_EXPERT_WILLNEED").is_ok_and(|v| v == "1");
                let noop = std::env::var_os("DSX_CPU_NOOP").is_some();
                // DSX_LOG_ROUTES=path: one line per (pass, layer) with every token's picks, for placement studies
                let mut route_log = std::env::var("DSX_LOG_ROUTES").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::io::BufWriter::new);
                // automatic tiering: usage counts, served-from tier, SSD-buffer copies (tier.rs)
                let tier = crate::tier::for_worker(nl, ne);
                let mut warmer = arena.filter(|_| l3::mode() != 0 && tier.is_none()
                    && lookahead::mode() == 0 && nl == 40 && ne == 384 && nv == nl)
                    .map(l3::Warmer::new);
                #[cfg(target_os = "linux")]
                let mut halo = if tier.is_none() && std::env::var_os("DSX_PEER_INDEX").is_some() {
                    crate::peer::client::Client::open(m).map_err(|e| eprintln!("halo: local fallback {e}")).ok()
                } else { None };
                loop {
                    seq += 1;
                    let vi = (seq as usize - 1) % nv;
                    let l = visits[vi];
                    #[cfg(target_os = "linux")]
                    let mut arm = halo.is_some() && warm_request();
                    while xch.flag(ROUTE).load(Ordering::Acquire) < seq {
                        if st.load(Ordering::Relaxed) {
                            return;
                        }
                        #[cfg(target_os = "linux")]
                        if arm && xch.flag(USB_WAKE).load(Ordering::Acquire) == seq {
                            arm = false;
                            if let Some(peer) = &mut halo {
                                if let Err(e) = peer.wake() {
                                    eprintln!("halo: local fallback after wake failure: {e}");
                                    halo = None;
                                }
                            }
                        }
                        if pc.state.load(Ordering::Acquire) == 1 {
                            // a prefill layer's CPU experts (no decode handoff is pending during prefill)
                            let mut job = std::mem::take(&mut *pc.job.lock().unwrap());
                            let ws = |l: usize, ids: &[usize]| -> Vec<ExpertW> {
                                ids.iter()
                                    .map(|&e| {
                                        let x = &m.layers[l].experts[e];
                                        match arena.and_then(|a| a.get(l, e)).or_else(|| tier.and_then(|t| t.ssd_get(l, e))) {
                                            Some([g, u, dn]) => ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn },
                                            None => ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() },
                                        }
                                    })
                                    .collect()
                            };
                            cm.rot = m.cfg.expert_rot[job.layer];
                            job.out.clear();
                            job.out.resize(job.n * d, 0.0);
                            for (t0, t, ids, w) in &job.windows {
                                if !ids.is_empty() && !noop {
                                    let ex = ws(job.layer, ids);
                                    cm.forward(&ex, d, &job.x[t0 * d..(t0 + t) * d], *t, w, &mut job.out[t0 * d..(t0 + t) * d]);
                                }
                            }
                            if std::env::var_os("DSX_PRE_CPU_CHECK").is_some() {
                                // debugging: the job again token by token (t = 1 calls), relative error vs the windows
                                let mut o2 = vec![0f32; job.n * d];
                                for (t0, t, ids, w) in &job.windows {
                                    if ids.is_empty() {
                                        continue;
                                    }
                                    let ex = ws(job.layer, ids);
                                    for j in 0..*t {
                                        let wj: Vec<f32> = (0..ids.len()).map(|i| w[i * t + j]).collect();
                                        let sel: Vec<usize> = (0..ids.len()).filter(|&i| wj[i] != 0.0).collect();
                                        if sel.is_empty() {
                                            continue;
                                        }
                                        let exj: Vec<ExpertW> = sel.iter().map(|&i| ex[i]).collect();
                                        let wjj: Vec<f32> = sel.iter().map(|&i| wj[i]).collect();
                                        let r = t0 + j;
                                        cm.forward(&exj, d, &job.x[r * d..(r + 1) * d], 1, &wjj, &mut o2[r * d..(r + 1) * d]);
                                    }
                                }
                                let num: f64 = job.out.iter().zip(&o2).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                                let den: f64 = o2.iter().map(|b| (*b as f64).powi(2)).sum();
                                let nexp: usize = job.windows.iter().map(|w| w.2.len()).sum();
                                let maxw = job.windows.iter().map(|w| w.2.len()).max().unwrap_or(0);
                                eprintln!("pre-cpu check layer {}: n {}, {} windows, {nexp} expert-windows (max {maxw}), windows vs single tokens rel {:.2e}", job.layer, job.n, job.windows.len(), (num / den.max(1e-30)).sqrt());
                            }
                            *pc.job.lock().unwrap() = job;
                            pc.state.store(2, Ordering::Release);
                        }
                        std::hint::spin_loop();
                    }
                    let t0 = std::time::Instant::now();
                    let gp = unsafe { std::ptr::read_volatile(xch.at::<u64>(ROUTE + 8)) };
                    leg1[l][0].fetch_add(wall_ns().wrapping_sub(gp), Ordering::Relaxed);
                    leg1[l][1].fetch_add(1, Ordering::Relaxed);
                    split[0].fetch_add((t0 - t_done).as_nanos() as u64, Ordering::Relaxed);
                    if let Some(warm) = &mut warmer { warm.cancel(seq); }
                    let nt = xch.ntok().clamp(1, DELTA_ROWS);
                    x.resize(nt * d, 0.0);
                    y.resize(nt * d, 0.0);
                    x.copy_from_slice(xch.x(nt));
                    let (sel, wts) = (xch.sel(nt * top_k).to_vec(), xch.wts(nt * top_k).to_vec());
                    if let Some(t) = tier {
                        t.note_picks(l, &sel, top_k, if nt == 1 { defer() } else { None });
                        if vi + 1 == nv {
                            t.note_decode();
                        }
                    }
                    if nt == 1 && predict_n() > 0 && tier.is_none() {
                        for id in prev.drain(..) {
                            guesses += 1;
                            hits += sel.contains(&id) as u64;
                        }
                        if l + 1 < nl {
                            let pred = unsafe { std::ptr::read_volatile(xch.at::<[i32; 8]>(PRED)) };
                            for &id in &pred[..predict_n()] {
                                let e = id as usize;
                                if e >= ne || !oc[(l + 1) * ne + e].load(Ordering::Relaxed) || arena.and_then(|a| a.get(l + 1, e)).is_some() || pending.0.load(Ordering::Relaxed) >= 8 {
                                    continue;
                                }
                                prev.push(id);
                                pending.submit(io.as_ref().unwrap(), move || {
                                    let x = &m.layers[l + 1].experts[e];
                                    for mat in [&x.gate, &x.up, &x.down] {
                                        crate::tier::will_need(mat.bytes());
                                    }
                                });
                            }
                        }
                    }
                    if io.is_some() && route_log.is_some() && vi + 1 == nv && (seq as usize / nv) % 32 == 0 {
                        eprintln!("tg-io cumulative predicted_hits={hits}/{guesses} staged={reads} fallback={failed}");
                    }
                    // inputs copied: under DSX_DEFER the main GPU may now publish the next layer over them
                    xch.flag(XACK).store(seq, Ordering::Release);
                    let defer_rank = if nt == 1 { defer() } else { None };
                    if let Some(f) = route_log.as_mut() {
                        use std::io::Write;
                        let _ = writeln!(f, "{l} {}", sel.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" "));
                        if vi + 1 == nv {
                            let _ = f.flush();
                        }
                    }
                    // distinct CPU-side experts over the tokens, with per-token weights (0 = not routed there)
                    let mut experts: Vec<usize> = vec![];
                    let mut w: Vec<f32> = vec![];
                    let (mut dexperts, mut dw): (Vec<usize>, Vec<f32>) = (vec![], vec![]);
                    for t in 0..nt {
                        for j in 0..top_k {
                            let e = sel[t * top_k + j] as usize;
                            let a = &sc[l * ne + e];
                            a.store((f32::from_bits(a.load(Ordering::Relaxed)) + 1.0).to_bits(), Ordering::Relaxed);
                            pk[0].fetch_add(1, Ordering::Relaxed);
                            if !oc[l * ne + e].load(Ordering::Relaxed) {
                                if let Some(tr) = tier {
                                    tr.note_gpu(l, e);
                                }
                                continue;
                            }
                            pk[1].fetch_add(1, Ordering::Relaxed);
                            if defer_rank.is_some_and(|r| j >= r) {
                                // nt == 1 here: each expert appears once
                                dexperts.push(e);
                                dw.push(wts[j]);
                                continue;
                            }
                            let i = match experts.iter().position(|&x| x == e) {
                                Some(i) => i,
                                None => {
                                    experts.push(e);
                                    w.extend(std::iter::repeat_n(0.0, nt));
                                    experts.len() - 1
                                }
                            };
                            w[i * nt + t] = wts[t * top_k + j];
                        }
                    }
                    if nt == 4 && l < 39 && let Some(warm) = &mut warmer {
                        let ids = unsafe { std::slice::from_raw_parts(xch.at::<i32>(LOOK_IDS), nt * 8) };
                        warm.plan(seq, l, ids, |e| oc[(l+1)*ne+e].load(Ordering::Relaxed)
                            && arena.unwrap().get(l+1,e).is_some());
                    }
                    if let Some(loader)=&mut loader {
                        loader.begin(seq,l,nt,&oc,&sc,&sel,&mut experts,&mut w);
                    }
                    y.iter_mut().for_each(|v| *v = 0.0);
                    let tf = std::time::Instant::now();
                    split[1].fetch_add((tf - t0).as_nanos() as u64, Ordering::Relaxed);
                    let weights = |ids: &[usize]| -> Vec<ExpertW> {
                        ids.iter()
                            .map(|&e| {
                                let x = &m.layers[l].experts[e];
                                match arena.and_then(|a| a.get(l, e)) {
                                    Some([g, u, dn]) => {
                                        if let Some(t) = tier {
                                            t.note_hit(crate::tier::Hit::Arena, nt as u64);
                                        }
                                        ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn }
                                    }
                                    None => match tier.and_then(|t| t.ssd_get(l, e)) {
                                        Some([g, u, dn]) => {
                                            tier.unwrap().note_hit(crate::tier::Hit::Ssd, nt as u64);
                                            ExpertW { gu: x.gate.ty, gate: g, up: u, dn: x.down.ty, down: dn }
                                        }
                                        None => {
                                            if let Some(t) = tier {
                                                t.note_hit(crate::tier::Hit::File, nt as u64);
                                            }
                                            if read_ahead {
                                                for mat in [&x.gate, &x.up, &x.down] {
                                                    crate::tier::will_need(mat.bytes());
                                                }
                                            }
                                            ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() }
                                        }
                                    },
                                }
                            })
                            .collect()
                    };
                    cm.rot = m.cfg.expert_rot[l];
                    #[cfg(target_os = "linux")]
                    let served = if let (Some(peer), false) = (&mut halo, noop) {
                        match peer.run(l, xch.spec_pair.load(Ordering::Acquire), &experts, &w, &x, &mut y, &mut cm,
                            |e| arena.and_then(|a| a.get(l,e)).is_some(), &weights) {
                            Ok(done) => done,
                            Err(err) => {
                                eprintln!("halo: local fallback at layer {l}: {err}");
                                halo = None;
                                y.fill(0.0);
                                false
                            }
                        }
                    } else { false };
                    #[cfg(not(target_os = "linux"))]
                    let served = false;
                    if !served && !experts.is_empty() && !noop {
                        let mut ex = weights(&experts);
                        // Submit current-route hints concurrently with the regular mmap path.
                        // No join: these jobs only read immutable, model data and drain on shutdown.
                        if hint && nt == 1 && tier.is_none() {
                            for &e in &experts {
                                if arena.and_then(|a| a.get(l, e)).is_some() {
                                    continue;
                                }
                                let expert = &m.layers[l].experts[e];
                                for mat in [&expert.down, &expert.gate, &expert.up] {
                                    if pending.0.load(Ordering::Relaxed) >= 24 {
                                        break;
                                    }
                                    pending.submit(io.as_ref().unwrap(), move || {
                                        crate::tier::will_need(mat.bytes());
                                    });
                                }
                            }
                        }
                        if let (Some(pool), Some(reader), 1, None) = (&io, &reader, nt, tier) {
                            let ids: Vec<_> = experts.iter().enumerate().filter_map(|(i, &e)| (arena.and_then(|a| a.get(l, e)).is_none() && cold(ex[i].gate)).then_some(i)).collect();
                            let first = ids.first().copied().unwrap_or(ex.len());
                            if !ids.is_empty() {
                                let src: Vec<_> = ids.iter().flat_map(|&i| [ex[i].gate, ex[i].up, ex[i].down]).collect();
                                // Compute the resident prefix concurrently, preserving FP accumulation order.
                                pool.in_place_scope(|scope| {
                                    for (slot, bytes) in slots.iter_mut().zip(src) {
                                        scope.spawn(move |_| slot.load(reader, bytes));
                                    }
                                    if first > 0 {
                                        cm.forward(&ex[..first], d, &x, 1, &w[..first], &mut y);
                                    }
                                });
                                for (&i, parts) in ids.iter().zip(slots.chunks_exact(3)) {
                                    if parts.iter().all(|p| p.len > 0) {
                                        ex[i].gate = parts[0].data();
                                        ex[i].up = parts[1].data();
                                        ex[i].down = parts[2].data();
                                        reads += 1;
                                    } else {
                                        failed += 1;
                                    }
                                }
                                cm.forward(&ex[first..], d, &x, 1, &w[first..], &mut y);
                            } else {
                                cm.forward(&ex, d, &x, nt, &w, &mut y);
                            }
                        } else {
                            cm.forward(&ex, d, &x, nt, &w, &mut y);
                        }
                    }
                    split[2].fetch_add(tf.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    if let Some(loader)=&mut loader {
                        loader.finish(m,l,&mut cm,&x);
                    }
                    xch.y_cpu(nt).copy_from_slice(&y);
                    unsafe { std::ptr::write_volatile(xch.at::<u64>(CPU + 8), wall_ns()) };
                    xch.flag(CPU).store(seq, Ordering::Release);
                    if let Some(warm) = &mut warmer {
                        #[cfg(target_os = "linux")]
                        let remote = if served { halo.as_ref().unwrap().last_mask } else { 0 };
                        #[cfg(not(target_os = "linux"))]
                        let remote = 0;
                        warm.finish(seq, l, &experts, remote);
                    }
                    if defer_rank.is_some() {
                        // the deferred experts, while the main GPU runs the next layer; it adds them there
                        y.iter_mut().for_each(|v| *v = 0.0);
                        if !dexperts.is_empty() && !noop {
                            cm.forward(&weights(&dexperts), d, &x, nt, &dw, &mut y);
                        }
                        xch.y_cpu_deferred(vi, nt).copy_from_slice(&y);
                        xch.flag(CPUD).store(seq, Ordering::Release);
                    }
                    if vi + 1 == nv {
                        // end of a token: decay the usage scores (after the flag, off the critical path)
                        let dk = decay();
                        for a in sc.iter() {
                            let v = f32::from_bits(a.load(Ordering::Relaxed));
                            if v != 0.0 {
                                a.store(if v < 0.01 { 0.0 } else { v * dk }.to_bits(), Ordering::Relaxed);
                            }
                        }
                    }
                    t_done = std::time::Instant::now();
                    busy.fetch_add((t_done - t0).as_nanos() as u64, Ordering::Relaxed);
                }
            })
            .expect("spawn cpu-experts");
        wait.recv()??;
        Ok(CpuWorker { pre, stop, handle: Some(handle), busy_ns, split_ns, leg1_ns, on_cpu, score, picks })
    }
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
