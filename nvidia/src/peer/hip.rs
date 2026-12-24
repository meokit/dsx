// Optional gfx1151 backend. The HIP library and its immutable weight pages
// live for the lifetime of the single-threaded peer process.
use super::*;
mod pair;
use std::ffi::{CString, c_char, c_void};
type DownSignal = (unsafe extern "C" fn(i32), unsafe extern "C" fn() -> i32);
type Submit = unsafe extern "C" fn(i32, i32, *const *const u8, *const f32, *const f32);
type BatchSubmit =
    unsafe extern "C" fn(i32, i32, i32, *const *const u8, *const f32, *const f32) -> i32;
type Finish = unsafe extern "C" fn(*mut f32) -> i32;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
}
struct Mapping<'a> {
    bytes: &'a [u8],
    unregister: unsafe extern "C" fn(*const u8),
}
impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.unregister)(self.bytes.as_ptr());
        }
    }
}
pub(super) struct Backend<'a> {
    mappings: Vec<Mapping<'a>>,
    sum_submit: Option<BatchSubmit>,
    batch8: bool,
    batch_cpu: usize,
    dynamic: bool,
    merge_pct: u8,
    bins: [[[pair::Bin; K + 1]; 2 * K + 1]; 2],
    batch_counts: [[u64; 4]; MAX_T - 1],
    batch: Option<(BatchSubmit, Finish)>,
    down: Option<DownSignal>,
    submit: Submit,
    finish: Finish,
    resident: Vec<bool>,
    buf: Vec<f32>,
    calls: u64,
    picks: u64,
    hist: [u64; 7],
    disabled: bool,
    dot4: bool,
    single: bool,
    launches: Option<unsafe extern "C" fn() -> i32>,
    fused_hist: [u64; K + 1],
    pause: Option<unsafe extern "C" fn()>,
    starts: u64,
    balance: bool,
    spin: Duration,
}
impl<'a> Backend<'a> {
    pub(super) fn load_packs(
        slots: &mut [Option<ExpertW<'_>>],
        primary: &'a [u8],
        extra: Option<&'a [u8]>,
    ) -> Result<Option<Self>> {
        let Ok(lib) = std::env::var("DSX_HALO_HIP") else {
            return Ok(None);
        };
        let handle = unsafe { dlopen(CString::new(lib)?.as_ptr(), 2) };
        ensure!(!handle.is_null(), "HIP library unavailable");
        let symbol = |name: &std::ffi::CStr| -> Result<*mut c_void> {
            let p = unsafe { dlsym(handle, name.as_ptr()) };
            ensure!(!p.is_null(), "missing {name:?}");
            Ok(p)
        };
        let alloc: unsafe extern "C" fn(usize) -> *mut u8 =
            unsafe { std::mem::transmute(symbol(c"dsx_alloc")?) };
        let persistent = std::env::var("DSX_HALO_PERSISTENT").is_ok_and(|v| v == "1");
        let launches = if persistent || std::env::var("DSX_HALO_FUSED").is_ok_and(|v| v == "1") {
            let count: unsafe extern "C" fn() -> i32 =
                unsafe { std::mem::transmute(symbol(c"dsx_launch_count")?) };
            Some(count)
        } else {
            None
        };
        let batch = if std::env::var("DSX_HALO_BATCH").is_ok_and(|s| s == "1") {
            Some(unsafe {
                (
                    std::mem::transmute::<_, BatchSubmit>(symbol(c"dsx_batch_submit")?),
                    std::mem::transmute::<_, Finish>(symbol(c"dsx_batch_finish")?),
                )
            })
        } else {
            None
        };
        let dynamic = std::env::var("DSX_HALO_BATCH_DYNAMIC").is_ok_and(|v| v == "1");
        let merge_pct = std::env::var("DSX_HALO_MERGE_PCT")
            .unwrap_or_else(|_| "0".into())
            .parse::<u8>()?;
        anyhow::ensure!(merge_pct <= 100, "DSX_HALO_MERGE_PCT must be 0..100");
        let mut backend = Self {
            dynamic,
            merge_pct,
            bins: [[[pair::Bin::default(); K + 1]; 2 * K + 1]; 2],
            mappings: Vec::new(),
            sum_submit: if std::env::var("DSX_HALO_GPU_SUM").as_deref() == Ok("1") {
                Some(unsafe { std::mem::transmute::<_, BatchSubmit>(symbol(c"dsx_batch_sum_submit")?) })
            } else { None },
            batch8: std::env::var("DSX_HALO_BATCH8").as_deref() == Ok("1"),
            batch_cpu: std::env::var("DSX_HALO_BATCH_CPU")
                .unwrap_or_else(|_| if dynamic { "3" } else { "0" }.into())
                .parse::<usize>()?
                .min(3),
            batch_counts: [[0; 4]; MAX_T - 1],
            batch,
            down: match (persistent, symbol(c"dsx_arm_down"), symbol(c"dsx_wait_down")) {
                (true, Ok(arm), Ok(wait)) => Some(unsafe {
                    (std::mem::transmute(arm), std::mem::transmute(wait))
                }),
                _ => None,
            },
            launches,
            pause: None,
            starts: 0,
            balance: std::env::var("DSX_HALO_BALANCE").is_ok_and(|v| v == "1"),
            spin: Duration::from_micros(
                std::env::var("DSX_HALO_SPIN_US")
                    .ok()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0)
                    .min(2000),
            ),
            fused_hist: [0; K + 1],
            submit: unsafe { std::mem::transmute(symbol(c"dsx_submit")?) },
            finish: unsafe { std::mem::transmute(symbol(c"dsx_finish")?) },
            resident: vec![false; slots.len()],
            buf: vec![0.; K * D],
            calls: 0,
            picks: 0,
            hist: [0; 7],
            disabled: false,
            dot4: std::env::var("DSX_HALO_DOT4").is_ok_and(|v| v == "1"),
            single: std::env::var("DSX_HALO_SINGLE").is_ok_and(|v| v == "1"),
        };
        let rank: Vec<(usize, usize, u64)> =
            serde_json::from_slice(&std::fs::read(std::env::var("DSX_HALO_RANK")?)?)?;
        let mapped = std::env::var("DSX_HALO_MAP").is_ok_and(|v| v == "1");
        let limit = std::env::var("DSX_HALO_GB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .min(if mapped { 110 } else { 54 })
            * 1_000_000_000;
        let mut used = 0;
        if mapped {
            let register: unsafe extern "C" fn(*const u8, usize) -> i32 =
                unsafe { std::mem::transmute(symbol(c"dsx_register")?) };
            let unregister: unsafe extern "C" fn(*const u8) =
                unsafe { std::mem::transmute(symbol(c"dsx_unregister")?) };
            for pack in std::iter::once(primary).chain(extra) {
                let mut size = pack.len().min(limit - used);
                while size >= 256 << 20 || (size == pack.len() && size != 0) {
                    let bytes = &pack[..size];
                    if unsafe { register(bytes.as_ptr(), size) } == 0 {
                        used += size;
                        backend.mappings.push(Mapping { bytes, unregister });
                        eprintln!("hip: registered {size}/{} bytes", pack.len());
                        break;
                    }
                    size /= 2;
                }
            }
            ensure!(used > 0, "failed to register any primary weight pages");
        }
        let mut left = 0;
        let mut addr = std::ptr::null_mut::<u8>();
        let mut checks = [0; 2];
        let mut cm = CpuMoe::new(Pool::new(&pool::P_CORES[..15], Duration::from_millis(1)));
        let x: Vec<f32> = (0..D).map(|i| (i as f32 * 0.0123).sin()).collect();
        let mut reference = vec![0.; D];
        for &(l, e, _) in rank.iter().skip(6400).chain(rank.iter().take(6400)) {
            ensure!(l < 40 && e < 384);
            let i = l * 384 + e;
            let Some(exp) = slots[i].as_mut() else {
                continue;
            };
            if backend.resident[i] {
                continue;
            }
            let Some(q @ (3 | 4)) = t16::k2(exp.gu) else {
                continue;
            };
            if t16::k2(exp.dn) != Some(q + 1) {
                continue;
            }
            let a = exp.gate.len();
            let size = 2 * a + exp.down.len();
            if mapped {
                // bank() lays out gate, up and down contiguously within a pack.
                let start = exp.gate.as_ptr() as usize;
                if !backend.mappings.iter().any(|m| {
                    let range = m.bytes.as_ptr_range();
                    start >= range.start as usize && start + size <= range.end as usize
                }) {
                    continue;
                }
            } else {
                if left < size {
                    let chunk = 256 * 1024 * 1024;
                    if used + chunk > limit {
                        break;
                    }
                    addr = unsafe { alloc(chunk) };
                    if addr.is_null() {
                        break;
                    }
                    used += chunk;
                    left = chunk;
                }
                // These slices never overlap. No allocation is freed or modified after publication.
                let block = unsafe { std::slice::from_raw_parts_mut(addr, size) };
                block[..a].copy_from_slice(exp.gate);
                block[a..2 * a].copy_from_slice(exp.up);
                block[2 * a..].copy_from_slice(exp.down);
                addr = unsafe { addr.add(size) };
                left -= size;
                exp.gate = &block[..a];
                exp.up = &block[a..2 * a];
                exp.down = &block[2 * a..];
            }
            backend.resident[i] = true;
            if checks[q - 3] < 3 {
                let wt = [0.173];
                cm.separate_t16(&[*exp], &x, &wt, &mut reference);
                unsafe {
                    (backend.submit)(q as i32, 1, &exp.gate.as_ptr(), wt.as_ptr(), x.as_ptr());
                    ensure!((backend.finish)(backend.buf.as_mut_ptr()) == 0);
                }
                if let Some(count) = backend.launches {
                    ensure!(
                        unsafe { count() } == 1,
                        "HIP cooperative kernel unavailable"
                    );
                }
                let err = reference
                    .iter()
                    .zip(&backend.buf)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f32>();
                let norm = reference.iter().map(|v| v * v).sum::<f32>();
                ensure!(err < 0.005f32.powi(2) * norm, "HIP self-test {err}/{norm}");
                if backend.batch.is_some() {
                    let mut output = vec![0.; 4 * D];
                    ensure!(backend.run_batch(
                        &mut cm,
                        &[i],
                        &[*exp],
                        &x.repeat(4),
                        &[0.173, 0., 0.173, 0.173],
                        &mut output,
                        false,
                        false,
                    ));
                    for r in 0..4 {
                        let err = output[r * D..(r + 1) * D]
                            .iter()
                            .zip(&reference)
                            .map(|(a, b)| (a - if r == 1 { 0. } else { *b }).powi(2))
                            .sum::<f32>();
                        ensure!(
                            err < 0.005f32.powi(2) * norm,
                            "HIP batch self-test {err}/{norm}"
                        );
                    }
                }
                if backend.batch.is_some() && backend.batch8 && checks[q - 3] == 0 {
                    // Validate all 96 pairs, including each four-row
                    // group of each expert. Distinct inputs catch row swaps.
                    let inputs: Vec<f32> = (0..MAX_T).flat_map(|r|
                        x.iter().cycle().skip(31*r).take(D).copied()).collect();
                    let weights = vec![wt[0]; MAX_T * K];
                    let mut expected = vec![0.; MAX_T * D];
                    cm.separate_t16(&[*exp], &inputs, &weights[..MAX_T], &mut expected);
                    let mut actual = vec![0.; MAX_T * K * D];
                    ensure!(backend.run_batch(&mut cm, &[i; K], &[*exp; K], &inputs,
                        &weights, &mut actual, true, false), "HIP batch8 submit failed");
                    let norm = expected.iter().map(|v| v*v).sum::<f32>();
                    for block in actual.chunks_exact(MAX_T * D) {
                        let err = block.iter().zip(&expected).map(|(a,b)| (a-b).powi(2)).sum::<f32>();
                        ensure!(err < 0.005f32.powi(2) * norm, "HIP batch8 self-test {err}/{norm}");
                    }
                    if backend.sum_submit.is_some() {
                        let mut summed = vec![0.; MAX_T * D];
                        ensure!(backend.run_batch(&mut cm, &[i; K], &[*exp; K], &inputs,
                            &weights, &mut summed, false, false), "HIP sum self-test submit");
                        for (j, &value) in summed.iter().enumerate() {
                            let want = actual.chunks_exact(MAX_T * D).fold(0f32, |v, row| v + row[j]);
                            ensure!(want == value, "HIP sum mismatch at {j}: {want} vs {value}");
                        }
                    }
                }
                checks[q - 3] += 1;
            }
        }
        eprintln!(
            "hip: {} shared experts, {} MiB, checks {checks:?}",
            backend.resident.iter().filter(|&&x| x).count(),
            used >> 20
        );
        ensure!(checks.iter().all(|&n| n > 0));
        if let Some(path) = std::env::var_os("DSX_HALO_RESIDENCY_OUT") {
            let flags: Vec<u8> = backend.resident.iter().map(|&yes| yes as u8).collect();
            File::create_new(path)?.write_all(&flags)?;
        }
        // Loading the managed pages can evict clean pages of the mmap.
        // Fault only the remaining CPU weights back in before serving.
        let mut sum = 0u64;
        for (i, slot) in slots.iter().enumerate() {
            if !backend.resident[i]
                && let Some(e) = slot
            {
                for matrix in [e.gate, e.up, e.down] {
                    sum += matrix.iter().step_by(4096).map(|&v| v as u64).sum::<u64>();
                }
            }
        }
        eprintln!("hip: CPU touch {sum}");
        if persistent {
            let enable: unsafe extern "C" fn() -> i32 =
                unsafe { std::mem::transmute(symbol(c"dsx_enable_persistent")?) };
            let pause: unsafe extern "C" fn() =
                unsafe { std::mem::transmute(symbol(c"dsx_pause")?) };
            ensure!(unsafe { enable() } == 0, "HIP persistent grid unavailable");
            backend.pause = Some(pause);
        }
        Ok(Some(backend))
    }
    pub(super) fn pause_if_idle(&self, io: &std::fs::File) {
        use std::os::fd::AsRawFd;
        let Some(_) = self.pause else { return };
        #[repr(C)]
        struct PollFd {
            fd: i32,
            events: i16,
            revents: i16,
        }
        unsafe extern "C" {
            fn poll(fds: *mut PollFd, n: usize, timeout: i32) -> i32;
        }
        let mut fd = PollFd {
            fd: io.as_raw_fd(),
            events: 1,
            revents: 0,
        };
        // Bounded spin between decode layers in persistent mode.
        // The caller is the only reader on this descriptor.
        if !self.spin.is_zero() {
            let start = std::time::Instant::now();
            while start.elapsed() < self.spin {
                let ready = unsafe { poll(&mut fd, 1, 0) };
                if ready > 0 && fd.revents & 1 != 0 {
                    return;
                }
                if ready != 0 {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if unsafe { poll(&mut fd, 1, 150) } <= 0 || fd.revents & 1 == 0 {
            self.pause();
        }
    }
    pub(super) fn pause(&self) {
        if let Some(pause) = self.pause {
            unsafe { pause() }
        }
    }
    pub(super) fn run_batch(
        &mut self,
        cm: &mut CpuMoe,
        ids: &[usize],
        ex: &[ExpertW],
        x: &[f32],
        w: &[f32],
        y: &mut [f32],
        split: bool,
        spec_pair: bool,
    ) -> bool {
        let Some((submit, finish)) = self.batch else {
            return false;
        };
        let t = x.len() / D;
        if self.disabled
            || cm.rot
            || !(2..=MAX_T).contains(&t)
            || (t > 4 && !self.batch8)
            || ex.is_empty()
            || ex.len() > MAX_T * K
            || ids.len() != ex.len()
            || w.len() != ex.len() * t
            || x.len() != D * t
            || y.len() != D * t * if split { ex.len() } else { 1 }
        {
            return false;
        }
        let Some(q @ (3 | 4)) = t16::k2(ex[0].gu) else {
            return false;
        };
        let mut ptrs = Vec::new();
        let mut gw = Vec::new();
        let mut local = Vec::new();
        let mut lw = Vec::new();
        let mut routes = Vec::new();
        // For a pair, run a bounded number of single-use experts on the
        // CPU while HIP processes the rest. Count compulsory CPU work first.
        // Keep shared experts on the GPU to reuse their weight loads.
        let eligible = |i: usize| self.resident[ids[i]] && ex[i].gu == ex[0].gu;
        let mut tmp = [0.; 4 * K];
        let mut omitted = None;
        let mut w = w;
        if spec_pair && t == 2 && !split && self.merge_pct > 0 && ex.len() <= 2 * K {
            if let Some((src, dst)) = pair::replacement(w, self.merge_pct, eligible) {
                tmp[..w.len()].copy_from_slice(w);
                tmp[dst] = w[src];
                tmp[src] = 0.;
                omitted = Some(src / 2);
                w = &tmp[..w.len()];
            }
        }
        let n = ex.len() - usize::from(omitted.is_some());
        let mut learn = None;
        let mut spare = 0;
        if t == 2 && self.batch_cpu > 0 {
            let forced = (0..ex.len()).filter(|&i| !eligible(i)).count();
            spare = self.batch_cpu.min(n / 2).saturating_sub(forced);
            if self.dynamic && spare > 0 && forced == 0 && n <= 2 * K {
                let shared = w
                    .chunks_exact(2)
                    .filter(|a| a[0] != 0. && a[1] != 0.)
                    .count();
                spare = spare.min(n - shared);
                if spare > 0 && shared <= K {
                    let bin = &mut self.bins[q as usize - 3][n][shared];
                    spare = bin.choose(spare);
                    learn = Some(bin);
                }
            }
        }
        let mut active = 0;
        for (i, e) in ex.iter().enumerate() {
            if omitted == Some(i) {
                routes.push((false, 0)); // zero coefficient in both rows
                continue;
            }
            let row = &w[i * t..(i + 1) * t];
            let mut use_gpu = self.resident[ids[i]] && e.gu == ex[0].gu;
            if use_gpu && spare > 0 && row.iter().filter(|&&v| v != 0.).count() == 1 {
                use_gpu = false;
                spare -= 1;
            }
            routes.push((use_gpu, local.len()));
            if use_gpu {
                ptrs.push(e.gate.as_ptr());
                gw.extend_from_slice(row);
                active += row.iter().filter(|&&v| v != 0.).count();
            } else {
                local.push(*e);
                lw.extend_from_slice(row);
            }
        }
        if active == 0 || active > MAX_T * K {
            return false;
        }
        let counts = &mut self.batch_counts[t - 2];
        counts[0] += 1;
        counts[1] += ptrs.len() as u64;
        counts[2] += local.len() as u64;
        counts[3] += active as u64;
        if counts[0] % 500 == 0 {
            eprintln!("hip batch rows={t} calls gpu cpu uses {counts:?}");
            *counts = [0; 4];
        }
        let start = learn.as_ref().map(|_| std::time::Instant::now());
        // Preserve expert-major addition order on mixed CPU/GPU layers.
        let reduce = self.sum_submit.is_some() && !split && local.is_empty();
        let submit = if reduce { self.sum_submit.unwrap() } else { submit };
        let jobs = unsafe {
            submit(
                q as i32,
                ptrs.len() as i32,
                t as i32,
                ptrs.as_ptr(),
                gw.as_ptr(),
                x.as_ptr(),
            )
        };
        if jobs < 1 {
            return false;
        }
        if reduce {
            let ok = unsafe { finish(y.as_mut_ptr()) } == 0
                && jobs as usize == t && y.iter().all(|v| v.is_finite());
            if !ok { self.disabled = true; eprintln!("HIP sum disabled after invalid result"); }
            return ok;
        }
        let size = D * (active + local.len() * t);
        self.buf.resize(size.max(K * D), 0.);
        let (gpu, cpu) = self.buf[..size].split_at_mut(active * D);
        if !local.is_empty() {
            cm.separate_t16(&local, x, &lw, cpu);
        }
        if jobs as usize != active
            || unsafe { finish(gpu.as_mut_ptr()) } != 0
            || !gpu.iter().all(|v| v.is_finite())
        {
            self.disabled = true;
            eprintln!("HIP batch disabled after invalid result");
            return false;
        }
        if let (Some(bin), Some(start)) = (learn, start) {
            bin.record(local.len(), start.elapsed().as_secs_f64() * 1e6);
        }
        y.fill(0.);
        let mut next = 0;
        for (i, (on_gpu, l)) in routes.into_iter().enumerate() {
            for r in 0..t {
                if w[i * t + r] == 0. {
                    continue;
                }
                let src = if on_gpu {
                    let j = next;
                    next += D;
                    &gpu[j..j + D]
                } else {
                    let j = (l * t + r) * D;
                    &cpu[j..j + D]
                };
                let dst = if split { i * t + r } else { r } * D;
                if split {
                    y[dst..dst + D].copy_from_slice(src)
                } else {
                    for (a, b) in y[dst..dst + D].iter_mut().zip(src) {
                        *a += *b
                    }
                }
            }
        }
        true
    }
    pub(super) fn run(
        &mut self,
        cm: &mut CpuMoe,
        ids: &[usize],
        ex: &[ExpertW],
        x: &[f32],
        w: &[f32],
        y: &mut [f32],
        split: bool,
        mut early: Option<&mut dyn FnMut(&[f32])>,
    ) -> bool {
        let n = ex.len();
        // A persistent worker can yield its grid to the batch kernels.
        // Keep the original CPU fallback for batch-only workers.
        if (self.batch.is_some() && self.pause.is_none()) || self.disabled || !(1..=K).contains(&n) || cm.rot {
            return false;
        }
        let Some(q @ (3 | 4)) = t16::k2(ex[0].gu) else {
            return false;
        };
        let target = if self.launches.is_some() {
            // One dispatch for the selected GPU-resident experts.
            // Handle gaps in the residency map with the CPU concurrently.
            let resident = ids
                .iter()
                .zip(ex)
                .filter(|(id, e)| self.resident[**id] && e.gu == ex[0].gu)
                .count();
            if resident == 0 || (n == 1 && !self.single) {
                return false;
            }
            // Let the CPU overlap a subset of resident experts. Both paths
            // still produce individual rows for the router-order reduction.
            if self.balance {
                resident.min(n.div_ceil(2))
            } else {
                resident
            }
        } else {
            if n == 1 && (!self.dot4 || !self.single || q != 4) {
                return false;
            }
            match (self.dot4, q) {
                (true, 4) => [0, 1, 2, 3, 3, 3, 3][n],
                (true, _) => [0, 0, 1, 2, 2, 3, 3][n],
                _ => [0, 0, 1, 2, 2, 2, 3][n],
            }
        };
        let mut ptrs = [std::ptr::null(); K];
        let mut weights = [0.; K];
        let mut local = Vec::with_capacity(n);
        let mut lw = Vec::with_capacity(n);
        let mut map = [0; K];
        let mut g = 0;
        for (i, &id) in ids.iter().enumerate() {
            if g < target && self.resident[id] && ex[i].gu == ex[0].gu {
                ptrs[g] = ex[i].gate.as_ptr();
                weights[g] = w[i];
                map[i] = g;
                g += 1;
            } else {
                map[i] = target + local.len();
                local.push(ex[i]);
                lw.push(w[i]);
            }
        }
        if g < target {
            return false;
        }
        // Only summed replies may publish just the header. The payload
        // remains private until validation, including on CPU fallback.
        let warm = !split && early.is_some() && self.down.is_some();
        if let Some((arm, _)) = self.down {
            unsafe { arm(i32::from(warm)) };
        }
        unsafe {
            (self.submit)(
                q as i32,
                g as i32,
                ptrs.as_ptr(),
                weights.as_ptr(),
                x.as_ptr(),
            );
        }
        // The host still expects router order. Only publish a contiguous
        // leading run of GPU rows. Validate the whole GPU batch before any
        // expert rows leave the peer, so a failed finish can still use CPU fallback.
        let prefix = map[..n].iter().take_while(|&&j| j < g).count();
        let (gpu, cpu) = self.buf[..n * D].split_at_mut(g * D);
        let finish = self.finish;
        let overlap = !local.is_empty() && early.is_some() && (warm || (split && prefix > 0));
        let mut valid = false;
        let down = self.down;
        let mut complete = || {
            if warm {
                if let (Some((_, wait)), Some(cb)) = (down, early.as_deref_mut()) {
                    if unsafe { wait() } != 0 {
                        cb(&[]);
                    }
                }
            }
            valid = unsafe { finish(gpu.as_mut_ptr()) } == 0 && gpu.iter().all(|v| v.is_finite());
            if valid && split && prefix > 0 && prefix < n {
                if let Some(cb) = early.as_deref_mut() {
                    cb(&gpu[..prefix * D]);
                }
            }
        };
        if overlap {
            cm.separate_overlap(&local, x, &lw, cpu, Some(&mut complete));
        } else {
            if !local.is_empty() {
                cm.separate_t16(&local, x, &lw, cpu);
            }
            complete();
        }
        if !valid {
            self.disabled = true;
            eprintln!("hip: failed, using CPU");
            return false;
        }
        if let Some(count) = self.launches {
            let launches = unsafe { count() };
            if launches == 1 || (launches == 0 && self.pause.is_some()) {
                self.starts += launches as u64;
                self.fused_hist[g] += 1;
            } else {
                eprintln!("hip: cooperative launch fell back to staged execution for {g} experts");
                self.disabled = true;
            }
        }
        if !split {
            y.fill(0.)
        }
        for (i, &j) in map[..n].iter().enumerate() {
            let src = &self.buf[j * D..(j + 1) * D];
            if split {
                y[i * D..(i + 1) * D].copy_from_slice(src)
            } else {
                for (a, b) in y.iter_mut().zip(src) {
                    *a += b
                }
            }
        }
        self.calls += 1;
        self.picks += g as u64;
        self.hist[n] += 1;
        if self.calls % 1000 == 0 {
            eprintln!(
                "hip: calls={} picks={} {:?} fused_by_gpu_count={:?} launches={}",
                self.calls, self.picks, self.hist, self.fused_hist, self.starts
            )
        }
        true
    }
}
