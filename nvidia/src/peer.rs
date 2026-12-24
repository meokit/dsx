//! Experimental 1214 T16 decode and speculative verification on a trusted point-to-point USB4 stream.
use crate::{
    cpu::{
        moe::{CpuMoe, ExpertW},
        pool::{self, Pool},
    },
    t16,
};
use anyhow::{ensure, Result};
use std::{
    fs::File,
    io::{Read, Write},
    time::Duration,
};
pub const D: usize = 5120;
const H: usize = 64;
const S: usize = 4 * D;
// Bit 6 changes only the response payload. Legacy receivers reject
// the resulting out-of-range width before writing a mismatched reply.
const BF16_REPLY: u8 = 0x40;
fn response_bytes(rows: usize, bf16: bool) -> usize {
    H + rows * if bf16 { S / 2 } else { S }
}
const DEV: &str = "/dev/tbstream0";
const K: usize = 6;
const MAX_T: usize = 16;
// Invalid BF16 row count, so no legal request can match a wake frame.
const WAKE: [u8; H] = [0x57; H];
const EARLY_HEADER: &[u8; 8] = b"DSXDOWN1";
// Single-token requests keep the original 64-byte header. Larger windows append
// [expert ids][expert-major weights][all activations] after the header.
fn fields(t: usize, n: usize) -> (usize, usize, usize) {
    if t == 1 {
        (20, 32, H)
    } else {
        (H, H + 2 * n, H + 2 * n + 4 * t * n)
    }
}
// Multi-row frames have spare header space. Legacy clients leave zeros or
// single-token expert IDs here, neither of which can match this tag.
fn mark_pair(req: &mut [u8], spec_pair: bool, t: usize, width: usize) {
    if width > 1 {
        let tag = if spec_pair && t == 2 && width == 2 { b"SPV2" } else { &[0; 4] };
        req[20..24].copy_from_slice(tag);
    }
}
fn is_pair(req: &[u8]) -> bool {
    req[19] & !BF16_REPLY == (128 | 2) && req[18] == 0 && &req[20..24] == b"SPV2"
}
fn returned(split: bool, t: usize, w: &[f32]) -> usize {
    if !split {
        t
    } else if t == 1 {
        w.len()
    } else {
        w.iter().filter(|&&x| x != 0.).count()
    }
}
fn index(l: usize, e: usize) -> usize {
    16 + 4 * (384 * l + e)
}
fn id(hash: &str) -> Result<[u8; 8]> {
    ensure!(hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()));
    Ok(u64::from_str_radix(&hash[..16], 16)?.to_le_bytes())
}
// The width-one header can hold at most K expert ids. Do not
// compact degenerate all-zero or overfull rows into an invalid frame.
#[cfg(any(test, all(feature = "cuda", target_os = "linux")))]
fn wire_lanes(w: &[f32], t: usize, mask: u128, prune: bool) -> ([usize; MAX_T], usize) {
    let all = std::array::from_fn(|j| j);
    if !prune || t <= 1 {
        return (all, t);
    }
    let mut rows = [0; MAX_T];
    let mut n = 0;
    for j in 0..t {
        if w.chunks_exact(t)
            .enumerate()
            .any(|(i, row)| mask & (1 << i) != 0 && row[j] != 0.)
        {
            rows[n] = j;
            n += 1;
        }
    }
    if mask.count_ones() as usize > n * K {
        (all, t)
    } else {
        (rows, n)
    }
}

// Always send activations as BF16, rounding to nearest with ties to even.
// The optional BF16 wire format rounds once after FP32 peer summation.
fn pack_rounded(x: &[f32], dst: &mut [u8]) {
    for (v, b) in x.iter().zip(dst.chunks_exact_mut(2)) {
        let u = v.to_bits();
        let bits = if u & 0x7fff_ffff > 0x7f80_0000 {
            (u >> 16) | 0x40
        } else {
            u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16
        };
        b.copy_from_slice(&(bits as u16).to_le_bytes());
    }
}
fn unpack(src: &[u8], x: &mut [f32]) {
    for (v, b) in x.iter_mut().zip(src.chunks_exact(2)) {
        *v = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
    }
}
fn encode(src: &[f32], dst: &mut [u8]) {
    for (x, b) in src.iter().zip(dst.chunks_exact_mut(4)) {
        b.copy_from_slice(&x.to_le_bytes());
    }
}
fn decode(src: &[u8], dst: &mut [f32]) {
    for (x, b) in dst.iter_mut().zip(src.chunks_exact(4)) {
        *x = f32::from_le_bytes(b.try_into().unwrap());
    }
}
// A single request is in flight until the response is sent. Read up to
// one FP32 row, but never wait for more than the shortest (BF16) message
// until the header has been validated. Multi-token requests continue below.
fn read_prefix<R: Read>(
    io: &mut R,
    req: &mut Vec<u8>,
    coalesce: bool,
    on_wake: impl FnOnce(&R),
) -> std::io::Result<usize> {
    const MIN: usize = H + S / 2;
    req.resize(if coalesce { H + S } else { MIN }, 0);
    let mut got = loop {
        match io.read(req) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            result => break result?,
        }
    };
    if got < H {
        io.read_exact(&mut req[got..H])?;
        got = H;
    }
    // A wake can be fragmented, or coalesced with the next request.
    // The sender allows at most one outstanding wake, including local layers.
    if req[..H] == WAKE {
        req.copy_within(H..got, 0);
        got -= H;
        if got == 0 {
            // The router may select only local experts for the rest of
            // this generation. Give the persistent grid its idle timeout.
            on_wake(io);
        }
    }
    if got < MIN {
        io.read_exact(&mut req[got..MIN])?;
        got = MIN;
    }
    Ok(got)
}
fn bank(data: &[u8]) -> Result<Vec<Option<ExpertW<'_>>>> {
    ensure!(data.len() >= 65536 && &data[..8] == b"DSXPEER1");
    let mut off = 65536;
    let mut take = |ty, k, n| -> Result<&[u8]> {
        let size = t16::matrix_bytes(ty, k, n);
        let b = data
            .get(off..off + size)
            .ok_or_else(|| anyhow::anyhow!("short expert pack"))?;
        off += size;
        Ok(b)
    };
    let mut slots = Vec::with_capacity(15360);
    for i in 0..15360 {
        let j = 16 + 4 * i;
        if data[j] == 0 {
            slots.push(None);
            continue;
        }
        let ty = |k| t16::ty_for_k2(k as usize).ok_or_else(|| anyhow::anyhow!("bad T16 type"));
        let gu = ty(data[j])?;
        let dn = ty(data[j + 1])?;
        slots.push(Some(ExpertW {
            gu,
            dn,
            gate: take(gu, D, 2304)?,
            up: take(gu, D, 2304)?,
            down: take(dn, 2304, D)?,
        }));
    }
    ensure!(off == data.len());
    Ok(slots)
}
mod cache;
mod hip;
pub fn serve(path: &str, hash: &str) -> Result<()> {
    let tag = id(hash)?;
    let f = File::open(path)?;
    // A read-only, immutable, previously SHA256-checked pack. Fault in each page once.
    let data = unsafe { memmap2::Mmap::map(&f)? };
    let extra = std::env::var_os("DSX_PEER_EXTRA")
        .map(|path| -> Result<_> { Ok(unsafe { memmap2::Mmap::map(&File::open(path)?)? }) })
        .transpose()?;
    let mut slots = bank(&data)?;
    let mut idx = data[..65536].to_vec();
    let mut sum = 0u64;
    for pack in std::iter::once(&data).chain(extra.iter()) {
        sum += pack.iter().step_by(4096).map(|&v| v as u64).sum::<u64>();
    }
    if let Some(pack) = extra.as_ref() {
        for (i, exp) in bank(pack)?.into_iter().enumerate() {
            if exp.is_some() {
                ensure!(slots[i].is_none());
                slots[i] = exp;
                let a = 16 + 4 * i;
                idx[a..a + 4].copy_from_slice(&pack[a..a + 4]);
            }
        }
    }
    ensure!(pool::pin_to(15));
    // Keep the lazy pack out of HIP's eager scan. Its entries remain
    // CPU-only, even when the primary packs also use the HIP backend.
    let mut hip = hip::Backend::load_packs(&mut slots, &data, extra.as_deref())?;
    // Only the two primary packs are touched in full. Map the additional
    // immutable file lazily and maintain a separate recently-used set.
    let spill = std::env::var_os("DSX_PEER_SPILL")
        .map(|path| -> Result<_> { Ok(unsafe { memmap2::Mmap::map(&File::open(path)?)? }) })
        .transpose()?;
    let mut cache = None;
    if let Some(pack) = &spill {
        let more = bank(pack)?;
        let mib = std::env::var("DSX_PEER_HOT_MIB")
            .unwrap_or_else(|_| "12288".into())
            .parse()?;
        let mut c = cache::Cache::new(pack, &more, mib)?;
        for (i, exp) in more.into_iter().enumerate() {
            if exp.is_some() {
                ensure!(slots[i].is_none(), "overlap in spill pack");
                slots[i] = exp;
                let a = 16 + 4 * i;
                idx[a..a + 4].copy_from_slice(&pack[a..a + 4]);
            }
        }
        if let Some(path) = std::env::var_os("DSX_PEER_WARM_RANK") {
            c.warm(std::path::Path::new(&path))?;
        }
        cache = Some(c);
    }
    let mut cm = CpuMoe::new(Pool::new(&pool::P_CORES[..15], Duration::from_millis(50)));
    let mut req = vec![0; H + S];
    let mut res = vec![0; H];
    let mut y = Vec::new();
    let mut x = Vec::new();
    let mut w = Vec::new();
    let mut count = 0u64;
    let mut streamed = 0u64;
    let mut headers = 0u64;
    let mut timing = [[0u64; 4]; MAX_T];
    let pipeline = std::env::var("DSX_HALO_PIPE").is_ok_and(|v| v == "1");
    let coalesce = std::env::var("DSX_HALO_COALESCE").is_ok_and(|v| v == "1");
    eprintln!(
        "ready {} experts, touch {sum}",
        slots.iter().flatten().count()
    );
    loop {
        let mut io = File::options().read(true).write(true).open(DEV)?;
        let session = || -> Result<()> {
            loop {
                if let Some(h) = &hip {
                    h.pause_if_idle(&io);
                }
                let got = read_prefix(&mut io, &mut req, coalesce, |fd| {
                    if let Some(h) = &hip {
                        h.pause_if_idle(fd);
                    }
                })?;
                ensure!(req[19] & 128 != 0, "expected BF16 activation frame");
                ensure!(req[..8] == tag, "wrong pack");
                let (l, n, t) = (req[16] as usize, req[17] as usize, (req[19] & 63) as usize);
                ensure!(l < 40 && (1..=MAX_T).contains(&t) && (1..=K * t).contains(&n));
                let (eid, wt, act) = fields(t, n);
                req.resize(act + t * (S / 2), 0);
                ensure!(got <= req.len(), "unexpected trailing request data");
                io.read_exact(&mut req[got..])?;
                let received = std::time::Instant::now();
                let split = req[18] != 0;
                let bf16 = req[19] & BF16_REPLY != 0;
                ensure!(!split || !bf16, "split response must use FP32");
                let mut ex = Vec::with_capacity(n);
                let mut ids = [0; K * MAX_T];
                for b in req[eid..eid + 2 * n].chunks_exact(2) {
                    let e = u16::from_le_bytes([b[0], b[1]]) as usize;
                    ensure!(e < 384);
                    let exp =
                        slots[l * 384 + e].ok_or_else(|| anyhow::anyhow!("missing expert"))?;
                    cm.rot = idx[index(l, e) + 2] != 0;
                    ids[ex.len()] = l * 384 + e;
                    ex.push(exp);
                }
                if let Some(c) = &mut cache {
                    c.access(&ids[..n]);
                }
                w.resize(n * t, 0.);
                x.resize(D * t, 0.);
                decode(&req[wt..wt + 4 * t * n], &mut w);
                unpack(&req[act..], &mut x);
                let rows = returned(split, t, &w);
                ensure!(rows <= K * t && w.iter().all(|v| v.is_finite()));
                y.resize(if split { D * t * n } else { D * t }, 0.);
                res.resize(response_bytes(rows, bf16), 0);
                res[..H].copy_from_slice(&req[..H]);
                let warm = t == 1 && !split && &req[56..H] == EARLY_HEADER;
                let mut sent = 0;
                let mut status = Ok(());
                let mut publish = |prefix: &[f32]| {
                    sent = H + prefix.len() * 4;
                    encode(prefix, &mut res[H..sent]);
                    status = io.write_all(&res[..sent]);
                };
                let compute = std::time::Instant::now();
                let done = hip.as_mut().is_some_and(|h| {
                    if t > 1 {
                        return h.run_batch(&mut cm, &ids[..n], &ex, &x, &w, &mut y, split, is_pair(&req));
                    }
                    let cb: Option<&mut dyn FnMut(&[f32])> = if warm || (pipeline && split && n > 1) {
                        Some(&mut publish)
                    } else {
                        None
                    };
                    h.run(&mut cm, &ids[..n], &ex, &x, &w, &mut y, split, cb)
                });
                // A short/failed prefix must end this session. Never resend it.
                status?;
                if done {
                    streamed += u64::from(sent > H);
                    headers += u64::from(sent == H);
                } else if split {
                    cm.separate_t16(&ex, &x, &w, &mut y);
                } else {
                    y.fill(0.);
                    cm.forward(&ex, D, &x, t, &w, &mut y);
                }
                let computed = std::time::Instant::now();
                if bf16 {
                    ensure!(sent <= H, "unexpected BF16 partial payload");
                    pack_rounded(&y, &mut res[H..]);
                } else if !split || t == 1 {
                    let offset = sent.max(H);
                    encode(&y[(offset - H) / 4..], &mut res[offset..]);
                } else {
                    let active = y.chunks_exact(D).zip(&w).filter(|(_, v)| **v != 0.);
                    for ((src, _), dst) in active.zip(res[H..].chunks_exact_mut(S)) {
                        encode(src, dst);
                    }
                }
                io.write_all(&res[sent..])?;
                let stats = &mut timing[t - 1];
                stats[0] += 1;
                stats[1] += (compute - received).as_nanos() as u64;
                stats[2] += (computed - compute).as_nanos() as u64;
                stats[3] += computed.elapsed().as_nanos() as u64;
                if stats[0] == 500 {
                    eprintln!("worker rows={t} calls prepare_ns compute_ns submit_ns {stats:?}");
                    *stats = [0; 4];
                }
                count += 1;
                if count % 5000 == 0 {
                    if let Some(c) = &cache {
                        c.report();
                    }
                    eprintln!("peer completed {count} calls streamed={streamed} headers={headers}");
                }
            }
        };
        let mut session = session;
        if let Err(e) = session() {
            if let Some(h) = &hip {
                h.pause();
            }
            eprintln!("peer ended after {count}: {e}");
        }
        drop(io);
        std::thread::sleep(Duration::from_millis(300));
    }
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
pub mod client {
    use super::*;
    use crate::model::Model;
    use std::{
        io::ErrorKind,
        os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
        time::Instant,
    };
    pub struct Client {
        pub(crate) last_mask: u128,
        io: File,
        wake_pending: Option<Instant>,
        wake_stats: [u64; 3],
        reply_bf16: bool,
        warm_reply: bool,
        idx: Vec<u8>,
        req: Vec<u8>,
        res: Vec<u8>,
        local: Vec<f32>,
        remote: Vec<f32>,
        count: u64,
        picks: u64,
        moved: u64,
        miss: u64,
        wait: u64,
        prune: bool,
        batch_cost: usize,
        resident: Option<Vec<u8>>,
        stats: [[u64; 11]; MAX_T],
        spin: Duration,
        tail_spin: Duration,
        exact: bool,
        dynamic: bool,
        prefer_peer: bool,
        cost_pct: usize,
        verify: bool,
        batches: u64,
        batch_groups: u64,
        batch_uses: u64,
        trace: Option<File>,
    }
    #[repr(C)]
    struct Fd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fds: *mut Fd, n: usize, ms: i32) -> i32;
    }
    fn transfer(io: &mut File, mut b: &mut [u8], send: bool, mut spin: Duration, tail: Duration) -> Result<()> {
        let mut first = true;
        let start = Instant::now();
        while !b.is_empty() {
            let n = if send { io.write(b) } else { io.read(b) };
            match n {
                Ok(0) => anyhow::bail!("stream closed"),
                Ok(n) => {
                    b = &mut b[n..];
                    // Only the first short read opens a tail window. Never
                    // refresh the budget on later fragments or extend timeout.
                    if first && !send && !b.is_empty() && !tail.is_zero() {
                        spin = spin.max(start.elapsed() + tail);
                    }
                    first = false;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if !spin.is_zero() && start.elapsed() < spin {
                        std::hint::spin_loop();
                        continue;
                    }
                    let mut fd = Fd {
                        fd: io.as_raw_fd(),
                        events: if send { 4 } else { 1 },
                        revents: 0,
                    };
                    ensure!(
                        start.elapsed() < Duration::from_millis(500)
                            && unsafe { poll(&mut fd, 1, 500) } > 0
                            && fd.revents & fd.events != 0,
                        "USB4 timeout or disconnect"
                    );
                }
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
    #[test]
    fn fragmented_reply_survives_tail_expiry_and_detects_eof() {
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        for us in [0, 32] {
            let (reader, mut writer) = UnixStream::pair().unwrap();
            reader.set_nonblocking(true).unwrap();
            let mut file = File::from(OwnedFd::from(reader));
            let expected: Vec<_> = (0..H + S).map(|i| i as u8).collect();
            writer.write_all(&expected[..4096]).unwrap();
            let rest = expected[4096..].to_vec();
            let worker = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(2));
                writer.write_all(&rest).unwrap();
            });
            let mut result = vec![0; H + S];
            let tail = Duration::from_micros(us);
            transfer(&mut file, &mut result, false, Duration::ZERO, tail).unwrap();
            assert_eq!(result, expected);
            worker.join().unwrap();
            assert!(transfer(&mut file, &mut result, false, Duration::ZERO, tail).is_err());
        }
    }

    impl Client {
        pub fn open(m: &Model) -> Result<Self> {
            let idx = std::fs::read(std::env::var("DSX_PEER_INDEX")?)?;
            ensure!(
                idx.len() == 65536
                    && &idx[..8] == b"DSXPEER1"
                    && (m.cfg.n_layers, m.cfg.n_experts, m.cfg.dim, m.cfg.inter)
                        == (40, 384, D, 2304)
            );
            for l in 0..40 {
                for e in 0..384 {
                    let i = index(l, e);
                    if idx[i] != 0 {
                        let x = &m.layers[l].experts[e];
                        ensure!(
                            t16::k2(x.gate.ty) == Some(idx[i] as usize)
                                && x.up.ty == x.gate.ty
                                && t16::k2(x.down.ty) == Some(idx[i + 1] as usize)
                                && idx[i + 2] == m.cfg.expert_rot[l] as u8,
                            "pack mismatch"
                        );
                    }
                }
            }
            let resident = std::env::var_os("DSX_PEER_RESIDENCY")
                .map(std::fs::read)
                .transpose()?;
            if let Some(flags) = &resident {
                ensure!(flags.len() == 40 * 384 && flags.iter().all(|&v| v <= 1),
                        "invalid Halo residency map");
                eprintln!("halo: {} HIP experts", flags.iter().filter(|&&v| v != 0).count());
            }
            let mut req = vec![0; H + S];
            req[..8].copy_from_slice(&id(&std::env::var("DSX_PEER_SHA")?)?);
            let io = File::options()
                .read(true)
                .write(true)
                .custom_flags(0x800)
                .open(DEV)?;
            let exact = match std::env::var("DSX_PEER_SUM").as_deref() {
                Ok("0") => true,
                Ok("1") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("DSX_PEER_SUM must be 0 or 1"),
            };
            let dynamic = std::env::var("DSX_PEER_BALANCE").is_ok_and(|v| v == "1");
            let prefer_peer = std::env::var("DSX_PEER_PREFER").is_ok_and(|v| v == "1");
            let trace = std::env::var_os("DSX_PEER_TRACE")
                .map(File::create_new)
                .transpose()?;
            eprintln!("halo: connected exact={exact} dynamic={dynamic} prefer_peer={prefer_peer}");
            Ok(Self {
                io,
                wake_pending: None,
                wake_stats: [0; 3],
                reply_bf16: std::env::var("DSX_PEER_REPLY_BF16").as_deref() == Ok("1"),
                warm_reply: matches!(std::env::var("DSX_PEER_WARM").as_deref(), Ok("reply" | "both")),
                idx,
                req,
                res: vec![0; H + K * S],
                local: vec![0.; D * K],
                remote: vec![0.; D * K],
                count: 0,
                picks: 0,
                moved: 0,
                miss: 0,
                wait: 0,
                prune: std::env::var("DSX_PEER_PRUNE").is_ok_and(|v| v == "1"),
                resident,
                batch_cost: std::env::var("DSX_PEER_BATCH_COST")
                    .unwrap_or_else(|_| "100".into())
                    .parse::<usize>()?
                    .clamp(1, 400),
                last_mask: 0,
                stats: [[0; 11]; MAX_T],
                spin: Duration::from_micros(
                    std::env::var("DSX_PEER_SPIN_US")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                        .min(1000),
                ),
                tail_spin: Duration::from_micros(
                    std::env::var("DSX_PEER_TAIL_US")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                        .min(100),
                ),
                exact,
                dynamic,
                prefer_peer,
                cost_pct: std::env::var("DSX_PEER_COST_PCT")
                    .unwrap_or_else(|_| "100".into())
                    .parse::<usize>()?
                    .clamp(1, 400),
                verify: std::env::var("DSX_PEER_VERIFY").is_ok_and(|v| v == "1"),
                batches: 0,
                batch_groups: 0,
                batch_uses: 0,
                trace,
            })
        }
        pub(crate) fn wake(&mut self) -> Result<()> {
            if self.wake_pending.is_none() {
                let now = Instant::now();
                match self.io.write(&WAKE) {
                    Ok(H) => self.wake_pending = Some(now),
                    Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => (),
                    Err(e) => return Err(e.into()),
                    Ok(_) => anyhow::bail!("short USB4 warmup frame"),
                }
            }
            Ok(())
        }
        pub fn run<'a>(
            &mut self,
            l: usize,
            spec_pair: bool,
            ids: &[usize],
            w: &[f32],
            x: &[f32],
            y: &mut [f32],
            cm: &mut CpuMoe,
            hot: impl Fn(usize) -> bool,
            weights: impl Fn(&[usize]) -> Vec<ExpertW<'a>>,
        ) -> Result<bool> {
            let t = x.len() / D;
            if ids.is_empty()
                || (t > 1 && (!self.verify || self.trace.is_some()))
                || !(1..=MAX_T).contains(&t)
                || ids.len() > K * t
            {
                return Ok(false);
            }
            ensure!(ids.len() <= K * t && x.len() == D * t && y.len() == x.len() && w.len() == ids.len() * t);
            let mut mask = 0u128;
            let mut dup = vec![];
            for (i, &e) in ids.iter().enumerate() {
                if self.idx[index(l, e)] != 0 {
                    if !hot(e) {
                        mask |= 1 << i;
                    } else if self.dynamic || self.prefer_peer {
                        dup.push(i)
                    }
                } else if !hot(e) {
                    self.miss += 1;
                }
            }
            // Choose GPU-resident duplicates first. Only change placement,
            // never the wire order or which experts are evaluated.
            if (2..=4).contains(&t)
                && let Some(flags) = &self.resident
            {
                dup.sort_by_key(|&i| flags[l * 384 + ids[i]] == 0);
            }
            let cold = mask.count_ones() as usize;
            let cost = |j: usize| {
                let n = cold + j;
                let local = ids.len() - n;
                let a = if l < 20 { 115 } else { 145 };
                let b = if l < 20 { 80 } else { 93 };
                (local * a).max(if n == 0 {
                    0
                } else {
                    let remote = 110
                        + (t - 1) * 14
                        + n * b
                        + if self.exact && local > 0 {
                            (n - 1) * 11
                        } else {
                            0
                        };
                    (remote
                        * if t == 1 {
                            self.cost_pct
                        } else {
                            self.batch_cost
                        })
                    .div_ceil(100)
                })
            };
            let move_n = if self.prefer_peer {
                dup.len()
            } else {
                (0..=dup.len()).min_by_key(|&j| cost(j)).unwrap()
            };
            if let Some(trace) = &mut self.trace {
                let mut row = [u16::MAX; 10];
                row[..4].copy_from_slice(&[l as u16, mask as u16, dup.len() as u16, move_n as u16]);
                for (slot, &e) in row[4..].iter_mut().zip(ids) {
                    *slot = e as u16;
                }
                let mut bytes = [0u8; 20];
                for (dst, v) in bytes.chunks_exact_mut(2).zip(row) {
                    dst.copy_from_slice(&v.to_le_bytes());
                }
                if let Err(e) = trace.write_all(&bytes) {
                    eprintln!("halo: trace disabled: {e}");
                    self.trace = None;
                }
            }
            for &i in &dup[..move_n] {
                mask |= 1 << i;
            }
            self.last_mask = mask;
            if mask == 0 {
                return Ok(false);
            }
            let n = cold + move_n;
            self.moved += move_n as u64;
            self.count += 1;
            self.picks += n as u64;
            let split = self.exact && n < ids.len();
            let begin = Instant::now();
            // Compact only the remote sum. Local weights retain their original
            // stride and split mode retains expert-major response ordering.
            let (lanes, width) = wire_lanes(w, t, mask, self.prune && !split);
            let lanes = &lanes[..width];
            let (eid, wt, act) = fields(width, n);
            let req = &mut self.req;
            req.resize(act + width * (S / 2), 0);
            req[8..16].copy_from_slice(&self.count.to_le_bytes());
            req[16] = l as u8;
            req[17] = n as u8;
            req[18] = split as u8;
            let bf16 = self.reply_bf16 && !split;
            req[19] = 128 | width as u8 | if bf16 { BF16_REPLY } else { 0 };
            mark_pair(req, spec_pair, t, width);
            let (mut local, mut lw) = (Vec::new(), Vec::new());
            let mut rw = Vec::with_capacity(n * t);
            for (i, &e) in ids.iter().enumerate() {
                let row = &w[t * i..t * (i + 1)];
                if mask & (1 << i) != 0 {
                    let start = eid + 2 * (rw.len() / width);
                    req[start..start + 2].copy_from_slice(&(e as u16).to_le_bytes());
                    rw.extend(lanes.iter().map(|&j| row[j]));
                } else {
                    local.push(e);
                    lw.extend_from_slice(row);
                }
            }
            let rows = returned(split, width, &rw);
            ensure!(rows <= K * width);
            encode(&rw, &mut req[wt..wt + 4 * rw.len()]);
            for (&j, dst) in lanes.iter().zip(req[act..].chunks_exact_mut(S / 2)) {
                pack_rounded(&x[j * D..(j + 1) * D], dst);
            }
            // Six FP32 weights end at byte 56. Keep batch headers untouched.
            if width == 1 {
                req[56..H].fill(0);
                if self.warm_reply && t == 1 && !split {
                    req[56..H].copy_from_slice(EARLY_HEADER);
                }
            }
            if let Some(at) = self.wake_pending.take() {
                let us = at.elapsed().as_micros() as u64;
                self.wake_stats[0] += 1;
                if us < 64 {
                    self.wake_stats[1] += 1;
                    self.wake_stats[2] += us;
                }
                if self.wake_stats[0] == 5000 {
                    eprintln!("wake calls within64 total_us {:?}", self.wake_stats);
                    self.wake_stats = [0; 3];
                }
            }
            transfer(&mut self.io, req, true, Duration::ZERO, Duration::ZERO)?;
            let sent = Instant::now();
            if !local.is_empty() {
                let ex = weights(&local);
                if split {
                    self.local.resize(D * t * local.len(), 0.);
                    cm.separate_t16(&ex, x, &lw, &mut self.local);
                } else {
                    cm.forward(&ex, D, x, t, &lw, y);
                }
            }
            let start = Instant::now();
            self.res.resize(response_bytes(rows, bf16), 0);
            let tail = if t == 1 && rows == 1 { self.tail_spin } else { Duration::ZERO };
            transfer(&mut self.io, &mut self.res, false, self.spin, tail)?;
            let received = Instant::now();
            self.wait += (received - start).as_nanos() as u64;
            ensure!(req[..H] == self.res[..H], "stale reply");
            self.remote.resize(D * rows, 0.);
            if bf16 {
                unpack(&self.res[H..], &mut self.remote);
            } else {
                decode(&self.res[H..], &mut self.remote);
            }
            ensure!(
                self.remote.iter().all(|v| v.is_finite()),
                "nonfinite result"
            );
            if split {
                let mut a = self.remote.chunks_exact(D);
                let mut b = self.local.chunks_exact(D);
                for i in 0..ids.len() {
                    for (j, out) in y.chunks_exact_mut(D).enumerate() {
                        let src = if mask & (1 << i) != 0 {
                            if t > 1 && w[i * t + j] == 0. {
                                continue;
                            }
                            a.next()
                        } else {
                            b.next()
                        };
                        let src = src.ok_or_else(|| anyhow::anyhow!("missing result"))?;
                        for (v, z) in out.iter_mut().zip(src) {
                            *v += z;
                        }
                    }
                }
            } else {
                for (&j, row) in lanes.iter().zip(self.remote.chunks_exact(D)) {
                    for (v, z) in y[j * D..(j + 1) * D].iter_mut().zip(row) {
                        *v += z;
                    }
                }
            }
            {
                let sample = [
                    1,
                    (sent - begin).as_nanos() as u64,
                    (start - sent).as_nanos() as u64,
                    (received - start).as_nanos() as u64,
                    received.elapsed().as_nanos() as u64,
                    req.len() as u64,
                    self.res.len() as u64,
                    (t - width) as u64,
                    local.len() as u64,
                    n as u64,
                    rw.iter().filter(|&&v| v != 0.).count() as u64,
                ];
                let stats = &mut self.stats[t - 1];
                for (a, v) in stats.iter_mut().zip(sample) {
                    *a += v;
                }
                if stats[0] == 500 {
                    eprintln!("peer rows={t} calls tx_ns cpu_ns wait_ns merge_ns tx_B rx_B pruned local remote uses {stats:?}");
                    *stats = [0; 11];
                }
            }
            if t > 1 {
                self.batches += 1;
                self.batch_groups += n as u64;
                self.batch_uses += rw.iter().filter(|&&v| v != 0.).count() as u64;
                if self.batches == 1 || self.batches % 500 == 0 {
                    eprintln!(
                        "halo verify: rows={t} calls={} groups={} uses={} missed={}",
                        self.batches, self.batch_groups, self.batch_uses, self.miss
                    );
                }
            }
            if self.count == 1 || self.count % 1000 == 0 {
                eprintln!(
                    "halo: calls={} picks={} moved={} missed={} wait_us={:.1}",
                    self.count,
                    self.picks,
                    self.moved,
                    self.miss,
                    self.wait as f64 / 1e3 / self.count as f64,
                );
            }
            Ok(true)
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reply_layout() {
        for rows in 1..=MAX_T {
            assert_eq!(response_bytes(rows, false), H + rows * S);
            assert_eq!(response_bytes(rows, true), H + rows * D * 2);
        }
        let mut h = [0u8; H];
        h[19] = 128 | 2 | BF16_REPLY;
        mark_pair(&mut h, true, 2, 2);
        assert!(is_pair(&h));
        let mut bytes = [0; 4];
        pack_rounded(&[f32::from_bits(0x3f808000), f32::from_bits(0x3f818000)], &mut bytes);
        assert_eq!(bytes, [0x80, 0x3f, 0x82, 0x3f]);
    }
    use super::*;
    #[test]
    fn pair_tag_isolation() {
        let mut req = [0; H];
        req[19] = 128 | 2;
        assert!(!is_pair(&req));
        mark_pair(&mut req, true, 2, 2);
        assert!(is_pair(&req));
        req[18] = 1;
        assert!(!is_pair(&req));
        req[18] = 0;
        mark_pair(&mut req, false, 2, 2);
        assert!(!is_pair(&req));
        mark_pair(&mut req, true, 4, 2);
        assert!(!is_pair(&req));
        req[20..24].fill(1);
        mark_pair(&mut req, true, 2, 1);
        assert_eq!(&req[20..24], &[1; 4]);
    }
    #[test]
    fn warm_prefix_preserves_request_boundaries() {
        for coalesce in [false, true] {
            for chunk in [1, 63, 64, 65, 4096, 65536] {
                for len in [H + S / 2, H + 36 + S] {
                    let msg = vec![0x81; len];
                    let wire = [&WAKE[..], &msg].concat();
                    let mut io = std::io::BufReader::with_capacity(chunk, &wire[..]);
                    std::io::BufRead::fill_buf(&mut io).unwrap();
                    let mut req = vec![0; H + S];
                    let got = read_prefix(&mut io, &mut req, coalesce, |_| {}).unwrap();
                    req.resize(len, 0);
                    io.read_exact(&mut req[got..]).unwrap();
                    assert_eq!(req, msg);
                }
            }
            let mut req = vec![0; H + S];
            let mut idle = false;
            assert!(read_prefix(&mut &WAKE[..], &mut req, coalesce, |_| idle = true).is_err());
            assert!(idle);
        }
    }
    #[test]
    fn fragmented_requests() {
        for coalesce in [false, true] {
            let mut req = vec![0; H + S];
            for len in [H + S / 2, H + S, H + 20 + 2 * S] {
                let msg: Vec<_> = (0..len).map(|i| i as u8).collect();
                for chunk in [1, 4096, H + S / 2 + 17, len] {
                    let mut io = std::io::BufReader::with_capacity(chunk, &msg[..]);
                    // Force the first read to end at the chunk boundary.
                    std::io::BufRead::fill_buf(&mut io).unwrap();
                    let got = read_prefix(&mut io, &mut req, coalesce, |_| {}).unwrap();
                    assert!((H + S / 2..=len).contains(&got));
                    req.resize(len, 0);
                    io.read_exact(&mut req[got..]).unwrap();
                    assert_eq!(req, msg);
                }
            }
            assert!(read_prefix(&mut &[][..], &mut req, coalesce, |_| {}).is_err());
            assert!(read_prefix(&mut &[1u8; H][..], &mut req, coalesce, |_| {}).is_err());
        }
    }
    #[test]
    fn window_layout_and_sparse_results() {
        assert_eq!(fields(1, 6), (20, 32, 64));
        for t in 2..=MAX_T {
            for n in 1..=K * t {
                let (e, w, a) = fields(t, n);
                assert!(e >= H && w >= e + 2 * n && a >= w + 4 * n * t);
                let mut weights = vec![0.; t * n];
                for i in 0..n {
                    weights[i * t + (i % t)] = 1.;
                }
                assert_eq!(returned(true, t, &weights), n);
                assert_eq!(returned(false, t, &weights), t);
            }
        }
    }
    #[test]
    fn bad_pack() {
        assert!(bank(&[]).is_err());
        let mut bytes = vec![0; 65536];
        bytes[..8].copy_from_slice(b"DSXPEER1");
        bytes[index(39, 383)] = 3;
        bytes[index(39, 383) + 1] = 4;
        assert!(bank(&bytes).is_err());
    }
    #[test]
    fn sparse_wire_wide_mask() {
        let mut w = vec![0.; 96 * 16];
        w[95 * 16 + 15] = 1.;
        w[64 * 16 + 8] = 1.;
        let (rows, n) = wire_lanes(&w, 16, (1u128 << 95) | (1u128 << 64), true);
        assert_eq!(&rows[..n], &[8, 15]);
    }
    #[test]
    fn sparse_wire() {
        let w = [0., 1., 0., 2., 1., 0., 1., 0.];
        let (a, n) = wire_lanes(&w, 4, 1, true);
        assert_eq!(&a[..n], &[1, 3]);
        assert_eq!(wire_lanes(&w, 4, 3, true).1, 4);
        assert_eq!(wire_lanes(&w, 4, 1, false).1, 4);
        assert_eq!(wire_lanes(&[0.; 8], 4, 1, true).1, 4);
        let x = vec![3.25; D * 4];
        let mut packed = vec![0; S * 2];
        let mut back = vec![0.; x.len()];
        pack_rounded(&x, &mut packed);
        unpack(&packed, &mut back);
        assert_eq!(x, back);
    }
    #[test]
    fn bf16_rounding() {
        let x = [
            1.,
            -0.,
            1.1,
            -1.1,
            f32::from_bits(0x3f808000),
            f32::from_bits(0x3f818000),
            f32::INFINITY,
            f32::from_bits(0x7f800001),
        ];
        let mut b = [0; 16];
        let mut back = [0.; 8];
        pack_rounded(&x, &mut b);
        unpack(&b, &mut back);
        for i in 0..7 {
            assert_eq!(
                back[i].to_bits(),
                crate::numerics::round_bf16(x[i]).to_bits()
            );
        }
        assert!(back[7].is_nan());
    }
    #[test]
    fn packed_wire() {
        let x = [0., -0., 3.25, f32::from_bits(0x80010000)];
        let mut b = [0; 8];
        let mut y = [0.; 4];
        pack_rounded(&x, &mut b);
        unpack(&b, &mut y);
        assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
    }
    #[test]
    fn float_wire() {
        let x = [f32::MAX, -0., 1., -3.25];
        let mut b = [0; 16];
        let mut y = [0.; 4];
        encode(&x, &mut b);
        decode(&b, &mut y);
        assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits));
    }
}
