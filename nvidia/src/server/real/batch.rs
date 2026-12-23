use super::*;
use dsx_core::server::engine::{BatchEngine, Hesitation};
struct Request {
    id: u64,
    prompt: Vec<u32>,
    offset: usize,
    pending: Option<u32>,
    sampler: Sampler,
    hes: Option<Hesitation>,
}
impl Request {
    fn sample(&mut self, mut logits: Vec<f32>) -> (u64, u32) {
        if let Some(h) = &self.hes {
            for &i in h.ids.iter() {
                if let Some(v) = logits.get_mut(i as usize) {
                    *v -= h.lambda;
                }
            }
        }
        let t = self.sampler.sample(&logits);
        if self.hes.as_ref().is_some_and(|h| t == h.close) {
            self.hes = None;
        }
        self.pending = Some(t);
        (self.id, t)
    }
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Prefill,
    Generate,
}
struct Runner {
    phase: Phase,
    quantum: usize,
    credit: usize,
    collect: Option<std::time::Instant>,
    wait_ms: u64,
    pack: bool,
    model: Real,
    slots: Vec<Option<Request>>,
    cursor: usize,
    last_width: usize,
    fault: Option<String>,
    short: usize,
}
pub fn batch_engine(args: &RealEngineArgs, n: usize) -> Result<Box<dyn BatchEngine>> {
    anyhow::ensure!(
        (2..=crate::handoff::MAXT).contains(&n),
        "--batch must be 1..=8"
    );
    anyhow::ensure!(
        args.cache_sessions == 1 && args.dspark.is_none() && args.vision.is_none(),
        "batch supports text only, without DSpark or session caching"
    );
    anyhow::ensure!(args.chunk >= n, "batch requires chunk >= batch size");
    let model = load(args, n)?;
    anyhow::ensure!(
        args.chunk >= model.gm.cone().min(args.ctx),
        "chunk too small for decoder cone"
    );
    tracing::info!(slots = n, ctx = args.ctx, "CUDA continuous batching");
    Ok(Box::new(Runner {
        model,
        slots: (0..n).map(|_| None).collect(),
        cursor: 0,
        phase: Phase::Generate,
        credit: 0,
        quantum: std::env::var("DSX_TG_QUANTUM")
            .unwrap_or_else(|_| "8".into())
            .parse::<usize>()?
            .max(1),
        collect: None,
        wait_ms: std::env::var("DSX_PP_WAIT_MS")
            .unwrap_or_else(|_| "12".into())
            .parse()?,
        pack: std::env::var("DSX_PACK_PP").map_or(true, |v| v != "0"),
        last_width: 0,
        fault: None,
        short: std::env::var("DSX_BATCH_SHORT")
            .unwrap_or_else(|_| "64".to_owned())
            .parse()?,
    }))
}
impl BatchEngine for Runner {
    fn has_room(&self) -> bool {
        self.slots.iter().any(Option::is_none)
    }
    fn start(&mut self, id: u64, prompt: &[u32], p: &GenParams) -> Result<()> {
        anyhow::ensure!(self.fault.is_none(), "KV pool fault: {:?}", self.fault);
        anyhow::ensure!(
            !prompt.is_empty()
                && prompt.len().saturating_add(p.max_new) <= self.model.gm.max_ctx()
                && p.images.is_empty(),
            "invalid batch prompt"
        );
        if self.slots.iter().all(Option::is_none) {
            self.credit = 0;
            self.collect = (self.pack && prompt.len() > self.short && self.wait_ms > 0)
                .then(std::time::Instant::now);
        }
        let (i, s) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.is_none())
            .ok_or_else(|| anyhow::anyhow!("no slot"))?;
        if prompt.len() <= self.short {
            self.model.gm.reset_slot(i);
        }
        *s = Some(Request {
            id,
            prompt: prompt.to_vec(),
            offset: 0,
            pending: None,
            sampler: Sampler::from_params(p),
            hes: p.hesitation.clone(),
        });
        Ok(())
    }
    fn finish(&mut self, id: u64) {
        if let Some(i) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|r| r.id == id))
        {
            self.slots[i] = None;
            if self.fault.is_some() {
                return;
            }
            if self.slots.iter().all(Option::is_none) {
                if let Err(e) = self.model.gm.switch_pp(false) {
                    self.fault = Some(format!("phase release: {e:#}"));
                    return;
                }
            }
            if let Err(e) = self.model.gm.release_kv(i) {
                tracing::error!(slot = i, "KV release failed: {e:#}");
                self.fault = Some(format!("{e:#}"));
            }
        }
    }
    fn step(&mut self) -> Result<Vec<(u64, u32)>> {
        self.advance(None)
    }
    fn step_stream(&mut self, emit: &mut dyn FnMut(u64, u32) -> bool) -> Result<Vec<(u64, u32)>> {
        self.advance(Some(emit))
    }
}
impl Runner {
    fn advance(&mut self, mut emit: Option<&mut dyn FnMut(u64, u32) -> bool>) -> Result<Vec<(u64, u32)>> {
        anyhow::ensure!(self.fault.is_none(), "KV pool fault: {:?}", self.fault);
        let mut out = vec![];
        let (ids, tokens): (Vec<_>, Vec<_>) = self
            .slots
            .iter()
            .enumerate()
            // Short prompts can advance alongside existing streams without
            // bringing in a large working set of streamed experts.
            .filter_map(|(i, s)| {
                let r = s.as_ref()?;
                let token = r
                    .pending
                    .or_else(|| (r.prompt.len() <= self.short).then(|| r.prompt[r.offset]))?;
                Some((i, token))
            })
            .unzip();
        if let Some(start) = self.collect.take() {
            let wait =
                std::time::Duration::from_millis(self.wait_ms).saturating_sub(start.elapsed());
            if self.has_room() && !wait.is_zero() {
                // Yield once so the engine can admit arrivals from the same burst.
                std::thread::sleep(wait);
                return Ok(out);
            }
        }
        let mut prompts = Vec::new();
        let mut ready = Vec::new();
        let (before, after) = self.slots.split_at_mut(self.cursor);
        for (i, slot) in after.iter_mut().enumerate().map(|(i,s)| (self.cursor+i,s))
            .chain(before.iter_mut().enumerate())
        {
            let Some(r) = slot.as_mut() else {continue};
            if r.pending.is_some() {
                ready.push((i,r));
            } else if r.prompt.len() > self.short {
                prompts.push((i,r.prompt.as_slice(),r.offset));
            }
        }
        let phase = if !prompts.is_empty() && (ids.is_empty() || self.credit == 0) {
            Phase::Prefill
        } else {
            Phase::Generate
        };
        if let Err(e) = self.model.gm.switch_pp(phase == Phase::Prefill) {
            self.fault = Some(format!("phase switch: {e:#}"));
            return Err(e);
        }
        if phase != self.phase {
            tracing::info!(
                ?phase,
                waiting = prompts.len(),
                ready = ids.len(),
                "CUDA phase"
            );
            self.phase = phase;
        }
        if phase == Phase::Prefill {
            let now = std::time::Instant::now();
            let stride = std::env::var("DSX_PP_TG_STRIDE").ok()
                .and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
            let enable = stride > 0 && !ready.is_empty() && emit.is_some();
            let n_ready = ready.len();
            let mut layers = 0;
            let mut produced = 0;
            let mut next = 0;
            let mut poll = |gm: &mut GpuModel<'static>| -> Result<()> {
                layers += 1;
                if layers % stride != 0 { return Ok(()); }
                while !ready.is_empty() {
                    next %= ready.len();
                    let (id, r) = &mut ready[next];
                    let Some(logits) = gm.pp_token(*id, r.pending.unwrap())? else {
                        ready.remove(next);
                        continue;
                    };
                    let (job, tok) = r.sample(logits);
                    produced += 1;
                    if emit.as_mut().unwrap()(job, tok) {
                        next += 1;
                    } else {
                        ready.remove(next);
                    }
                    break;
                }
                Ok(())
            };
            let rows = self.model.gm.packed_prompt(
                if self.pack { &prompts } else { &prompts[..1] },
                if enable { Some(&mut poll) } else { None },
            )?;
            if enable { tracing::info!(produced, stride, "PP interleaved TG"); }
            let ready_count = ready.len();
            let spans: Vec<_> = rows
                .iter()
                .map(|(i, end, l)| {
                    (
                        *i,
                        end - self.slots[*i].as_ref().unwrap().offset,
                        l.is_some(),
                    )
                })
                .collect();
            tracing::info!(?spans, ms = now.elapsed().as_millis() as u64, "PP pass");
            self.cursor = (rows[0].0 + 1) % self.slots.len();
            for (i, end, logits) in rows {
                let r = self.slots[i].as_mut().unwrap();
                r.offset = end;
                if let Some(l) = logits {
                    out.push(r.sample(l));
                }
            }
            // A non-final packed pass can keep its borrowed pages if every
            // generator was served. Otherwise use the regular decode quantum.
            self.credit = if enable && n_ready == ids.len() && ready_count == n_ready
                && produced >= n_ready && out.is_empty()
            {
                0
            } else {
                self.quantum
            };
            return Ok(out);
        }
        self.credit = self.credit.saturating_sub(1);
        if !ids.is_empty() {
            if self.last_width != ids.len() {
                self.last_width = ids.len();
                tracing::info!(rows = ids.len(), "CUDA decode batch");
            }
            let logits = self.model.gm.batch_decode(&ids, &tokens)?;
            anyhow::ensure!(logits.len() == ids.len(), "missing decode rows");
            for (i, l) in ids.into_iter().zip(logits) {
                let r = self.slots[i].as_mut().unwrap();
                if r.pending.is_none() {
                    r.offset += 1;
                    if r.offset < r.prompt.len() {
                        continue;
                    }
                }
                out.push(r.sample(l));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_sampling_state_is_per_request() {
        let make = |id| Request {
            id,
            prompt: vec![1],
            offset: 1,
            pending: None,
            sampler: Sampler::new(0.0, 1.0, Some(7)),
            hes: Some(Hesitation {
                ids: std::sync::Arc::new(vec![0]),
                lambda: 2.0,
                close: 1,
            }),
        };
        let mut a = make(23);
        let mut b = make(42);
        assert_eq!(a.sample(vec![2., 1.]), (23, 1));
        assert_eq!(a.sample(vec![2., 1.]), (23, 0));
        assert_eq!(b.sample(vec![2., 1.]), (42, 1));
        assert_eq!((a.pending, b.pending), (Some(0), Some(1)));
    }
}
