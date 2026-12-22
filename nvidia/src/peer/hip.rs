// Optional gfx1151 backend. The HIP library and its immutable weight pages
// live for the lifetime of the single-threaded peer process.
use super::*;
use std::ffi::{CString, c_char, c_void};
type Submit = unsafe extern "C" fn(i32, i32, *const *const u8, *const f32, *const f32);
type Finish = unsafe extern "C" fn(*mut f32) -> i32;
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
}
pub(super) struct Backend {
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
impl Backend {
    pub(super) fn load(slots: &mut [Option<ExpertW<'_>>]) -> Result<Option<Self>> {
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
        let mut backend = Self {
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
        let limit = std::env::var("DSX_HALO_GB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .min(54)
            * 1_000_000_000;
        let mut used = 0;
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
                checks[q - 3] += 1;
            }
        }
        eprintln!(
            "hip: {} shared experts, {} MiB, checks {checks:?}",
            backend.resident.iter().filter(|&&x| x).count(),
            used >> 20
        );
        ensure!(checks.iter().all(|&n| n > 0));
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
        if self.disabled || !(1..=K).contains(&n) || cm.rot {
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
        // bytes leave the peer, so a failed finish can still use CPU fallback.
        let prefix = map[..n].iter().take_while(|&&j| j < g).count();
        let (gpu, cpu) = self.buf[..n * D].split_at_mut(g * D);
        let finish = self.finish;
        let overlap = split && prefix > 0 && !local.is_empty() && early.is_some();
        let mut valid = false;
        let mut complete = || {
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
