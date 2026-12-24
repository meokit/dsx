use super::*;
use dsx_core::server::engine::{BatchEngine, Hesitation};
#[derive(Default)]
struct Prefix {
    tokens: Vec<u32>,
    points: Vec<(HostRewindState, Vec<f32>)>,
    used: u64,
}

impl Prefix {
    fn trim(&mut self, pos: usize, arena: &mut HostCacheArena) {
        while self.points.last().is_some_and(|(s, _)| s.pos > pos) {
            self.points.pop().unwrap().0.free(arena);
        }
    }
}

fn reusable(prompt: &[u32], tokens: &[u32], boundaries: impl Iterator<Item=usize>) -> usize {
    let common = longest_common_prefix(prompt, tokens);
    // Only the prompt checkpoint carries logits for an exact retry.
    if common == tokens.len() && common < prompt.len() {
        common
    } else {
        boundaries.filter(|&pos| pos <= common).max().unwrap_or(0)
    }
}

struct Request {
    windows: usize,
    advanced: usize,
    cached: usize,
    generated: Vec<u32>,
    valid: bool,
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
        self.accept(t)
    }

    fn accept(&mut self, t: u32) -> (u64, u32) {
        if self.hes.as_ref().is_some_and(|h| t == h.close) {
            self.hes = None;
        }
        // A sampled token enters KV only when the next step consumes it.
        if let Some(prev) = self.pending.replace(t) {
            self.generated.push(prev);
        }
        (self.id, t)
    }
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Phase {
    Prefill,
    Generate,
}
#[path="batch_policy.rs"]
mod policy;
struct Runner {
    policy: policy::Policy,
    draft_width: usize,
    pair_verify: bool,
    draft_limit: usize,
    gpu_argmax: bool,
    prefixes: Vec<Prefix>,
    arena: HostCacheArena,
    cache: bool,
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
    delta: usize,
}
pub fn batch_engine(args: &RealEngineArgs, n: usize) -> Result<Box<dyn BatchEngine>> {
    anyhow::ensure!(
        (2..=crate::handoff::MAXT).contains(&n),
        "--batch must be 1..=8"
    );
    anyhow::ensure!(
        args.cache_sessions == 1 && args.vision.is_none(),
        "batch supports text only, without multi-session parking"
    );
    anyhow::ensure!(args.chunk >= n, "batch requires chunk >= batch size");
    let mut model = load(args, n)?;
    anyhow::ensure!(
        args.chunk >= model.gm.cone().min(args.ctx),
        "chunk too small for decoder cone"
    );
    tracing::info!(slots = n, ctx = args.ctx, "CUDA continuous batching");

    let mut draft_width = 0;
    let mut draft_limit = 0;
    if let Some((dg, _)) = &model.spec {
        draft_width = std::env::var("DSX_DSPARK_FIXED").unwrap_or_else(|_| "3".into()).parse::<usize>()?
            .min(dg.block).min(crate::handoff::MAXT-1);
        draft_limit = std::env::var("DSX_BATCH_DSPARK_LIMIT").unwrap_or_else(|_| n.to_string()).parse::<usize>()?.min(n);
        for _ in 0..n { model.drafts.push(dg.session(&model.gm)?); }
        tracing::info!(slots=n, draft_width, draft_limit, "batch DSpark ready");
    }
    Ok(Box::new(Runner {
        draft_width, draft_limit,
        policy: policy::Policy::new(std::env::var("DSX_BATCH_DSPARK_DYNAMIC").as_deref()==Ok("1")),
        pair_verify: std::env::var("DSX_BATCH_DSPARK_PAIRS").as_deref()==Ok("1"),
        gpu_argmax: std::env::var("DSX_DSPARK_ARGMAX").as_deref() == Ok("1"),
        prefixes: (0..n).map(|_| Prefix::default()).collect(),
        arena: HostCacheArena::pinned(n * (64 << 20), 32 << 20),
        cache: std::env::var("DSX_BATCH_PREFIX_CACHE").map_or(true, |v| v != "0"),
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
        delta: std::env::var("DSX_DELTA_ROWS").unwrap_or_else(|_| "192".into()).parse()?,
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
        let (i, cached) = self.slots.iter().enumerate()
            .filter(|(_, slot)| slot.is_none())
            .map(|(i, _)| {
                let c = &self.prefixes[i];
                let pos = c.points.iter().map(|(state, _)| state.pos);
                (i, reusable(prompt, &c.tokens, pos))
            })
            .max_by_key(|&(i, hit)| (hit, std::cmp::Reverse(self.prefixes[i].used), std::cmp::Reverse(i)))
            .ok_or_else(|| anyhow::anyhow!("no slot"))?;
        let c = &mut self.prefixes[i];
        let live = c.tokens.len();
        c.tokens.clear();
        c.trim(cached, &mut self.arena);
        if cached == 0 {
            if let Err(e) = self.model.gm.release_kv(i) {
                self.fault = Some(format!("KV eviction: {e:#}"));
                return Err(e);
            }
            self.model.gm.reset_slot(i);
        } else if cached != live {
            let state = &c.points.last().unwrap().0;
            self.model.gm.restore_slot(i, &self.arena, state)?;
        }
        tracing::info!(id, slot=i, cached, live, tail=prompt.len()-cached, "batch prefix");
        if self.slots.iter().all(Option::is_none) {
            self.credit = 0;
            self.collect = (self.pack && prompt.len()-cached > self.short && self.wait_ms > 0)
                .then(std::time::Instant::now);
        }
        if let Some(d) = self.model.drafts.get_mut(i) { d.reset(); }
        self.slots[i] = Some(Request {
            windows: 0, advanced: 0,
            id,
            prompt: prompt.to_vec(),
            offset: cached,
            cached,
            generated: Vec::new(),
            valid: true,
            pending: None,
            sampler: Sampler::from_params(p),
            hes: p.hesitation.clone(),
        });
        Ok(())
    }
    fn cached_prompt_tokens(&self, id: u64) -> usize {
        self.slots.iter().flatten().find(|r| r.id == id).map_or(0, |r| r.cached)
    }
    fn finish(&mut self, id: u64) {
        if let Some(i) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|r| r.id == id))
        {
            let mut r = self.slots[i].take().unwrap();
            if r.windows > 0 {
                tracing::info!(id, slot=i, windows=r.windows, advanced=r.advanced, "batch DSpark done");
            }
            if self.fault.is_some() {
                return;
            }
            if self.slots.iter().all(Option::is_none) {
                if let Err(e) = self.model.gm.switch_pp(false) {
                    self.fault = Some(format!("phase release: {e:#}"));
                    return;
                }
            }
            let c = &mut self.prefixes[i];
            if self.cache && r.valid && r.pending.is_some()
                && self.model.gm.slot_pos(i) == r.prompt.len() + r.generated.len()
            {
                r.prompt.append(&mut r.generated);
                c.tokens = r.prompt;
                c.used = id;
                return;
            }
            c.trim(0, &mut self.arena);
            if let Err(e) = self.model.gm.release_kv(i) {
                tracing::error!(slot = i, "KV release failed: {e:#}");
                self.fault = Some(format!("{e:#}"));
            }
        }
    }
    fn step(&mut self) -> Result<Vec<(u64, u32)>> {
        self.run_step(None)
    }
    fn step_stream(&mut self, emit: &mut dyn FnMut(u64, u32) -> bool) -> Result<Vec<(u64, u32)>> {
        self.run_step(Some(emit))
    }
}
impl Runner {
    fn run_step(&mut self, emit: Option<&mut dyn FnMut(u64, u32) -> bool>) -> Result<Vec<(u64, u32)>> {
        let result = self.advance(emit);
        if result.is_err() {
            for r in self.slots.iter_mut().flatten() { r.valid = false; }
        }
        result
    }
    fn first_sample(&mut self, i: usize, logits: Vec<f32>) -> Result<(u64, u32)> {
        let r = self.slots[i].as_mut().unwrap();
        if self.cache {
            let c = &mut self.prefixes[i];
            // Keep one prior turn for tool retries and sibling branches.
            if c.points.len() == 2 {
                c.points.remove(0).0.free(&mut self.arena);
            }
            let state = self.model.gm.capture_slot(i, &mut self.arena)?;
            anyhow::ensure!(state.pos == r.prompt.len(), "prefix position mismatch");
            c.points.push((state, logits.clone()));
        }
        Ok(r.sample(logits))
    }
    // One window per ready request. No slot is exchanged until its
    // target rollback and draft-history update have both completed.
    fn speculate(&mut self, ids: &[usize], emit: &mut dyn FnMut(u64, u32) -> bool) -> Result<()> {
        let (dg, _) = self.model.spec.as_mut().unwrap();
        let gm = &mut self.model.gm;
        for &id in ids {
            let r = self.slots[id].as_mut().unwrap();
            let session = &mut self.model.drafts[id];
            let pos = gm.slot_pos(id);
            let width = self.draft_width.min(gm.max_ctx() - pos - 1);
            session.exchange(dg);
            let result = gm.visit_verify(id, width + 1, |gm| {
                let first = r.pending.unwrap();
                let (draft, _) = dg.draft_prefix(gm, pos - 1, first, width, false)?;
                let mut tokens = vec![first];
                tokens.extend(draft.iter().take(width).copied());
                let pb = gm.pb.take().unwrap();
                let greedy = self.gpu_argmax && r.sampler.temperature == 0.0
                    && r.hes.as_ref().is_none_or(|h| h.lambda == 0.0);
                let result = if greedy {
                    gm.verify_ids(&pb, &tokens, None, 0, false)
                } else {
                    gm.verify_spec(&pb, &tokens).map(|v| (v, Vec::new()))
                };
                gm.pb = Some(pb);
                let (logits, picks) = result?;
                let mut rows = logits.into_iter();
                let mut used = 0;
                while used < tokens.len() {
                    let (job, tok) = if greedy {
                        r.accept(picks[used])
                    } else {
                        r.sample(rows.next().context("missing verify logits")?)
                    };
                    used += 1;
                    if !emit(job, tok) || tokens.get(used) != Some(&tok) { break; }
                }
                gm.keep(used)?;
                dg.observe_span(gm, pos, 0, used)?;
                gm.after_pass(used)?;
                dg.maintain(gm)?;
                r.windows += 1;
                r.advanced += used;
                Ok(())
            });
            session.exchange(dg);
            result?;
        }
        Ok(())
    }

    fn speculate_pairs(&mut self, ids: &[usize], emit: &mut dyn FnMut(u64,u32)->bool) -> Result<()> {
        let (dg,_) = self.model.spec.as_mut().unwrap();
        let gm = &mut self.model.gm;
        let pending: Vec<_> = ids.iter().map(|&id| self.slots[id].as_ref().unwrap().pending.unwrap()).collect();
        let mode = std::env::var("DSX_BATCH_DSPARK_DRAFT").unwrap_or_else(|_| "1".into());
        let batch = mode != "0" && ids.len() <= dg.block;
        let start = std::time::Instant::now();
        let mut conf=Vec::new();
        let mut drafts = Vec::with_capacity(ids.len());
        if batch {
            (drafts,conf) = dg.draft_batch(gm, &mut self.model.drafts, ids, &pending,self.policy.enabled)?;
        }
        if !batch || mode == "check" {
            let mut serial = Vec::with_capacity(ids.len());
            for (&id,&token) in ids.iter().zip(&pending) {
                let state = &mut self.model.drafts[id];
                state.exchange(dg);
                let draft = dg.draft_prefix(gm,gm.slot_pos(id)-1,token,1,true);
                state.exchange(dg);
                let (t,c)=draft?;
                serial.push(t[0]);
                if !batch {conf.push(c[0]);}
            }
            if batch {
                tracing::info!(width=ids.len(), differences=drafts.iter().zip(&serial).filter(|(a,b)| a!=b).count(), "draft comparison");
            } else { drafts = serial; }
        }
        if std::env::var_os("DSX_DSPARK_TRACE").is_some() {
            tracing::info!(width=ids.len(),batch, draft_us=start.elapsed().as_micros() as u64, "draft batch");
        }
        anyhow::ensure!(drafts.len()==ids.len() && (!self.policy.enabled || conf.len()==ids.len()),
            "missing DSpark draft rows or confidence");
        let mask=if self.policy.enabled {self.policy.plan(&conf)} else {vec![true;ids.len()]};
        let mut tokens=Vec::new();
        for (j,t) in pending.into_iter().enumerate(){
            tokens.push(t);
            if mask[j]{tokens.push(drafts[j]);}
        }
        let mut base=0;
        let greedy = self.gpu_argmax && ids.iter().all(|&i| {
            let r = self.slots[i].as_ref().unwrap();
            r.sampler.temperature == 0.0 && r.hes.as_ref().is_none_or(|h| h.lambda == 0.0)
        });
        let (logits,picks) = gm.verify_pairs(&mask,ids,&tokens,greedy)?;
        anyhow::ensure!(logits.len()+picks.len()==tokens.len(),"missing DSpark verify rows");
        let mut rows = logits.into_iter();
        for (j,&id) in ids.iter().enumerate() {
            let len=1+usize::from(mask[j]);
            let pos = gm.slot_pos(id)-len;
            let r = self.slots[id].as_mut().unwrap();
            let (job,tok) = if greedy { r.accept(picks[base]) } else { r.sample(rows.next().unwrap()) };
            if self.policy.enabled {self.policy.observe(conf[j],tok==drafts[j]);}
            let second = (mask[j] && !greedy).then(|| rows.next().unwrap());
            let mut used = 1;
            if emit(job,tok) && mask[j] && tok == drafts[j] {
                let (_,bonus) = if let Some(second) = second { r.sample(second) } else { r.accept(picks[base+1]) };
                emit(job,bonus);
                used = 2;
            }
            if mask[j]{gm.keep_pair(id,j,base,used)?;}
            let state = &mut self.model.drafts[id];
            state.exchange(dg);
            let result = dg.observe_span(gm,pos,base,used);
            base+=len;
            state.exchange(dg);
            result?;
            r.windows += 1;
            r.advanced += used;
        }
        gm.after_pass(1)?;
        dg.maintain(gm)?;
        if self.policy.enabled {
            let us=start.elapsed().as_secs_f64()*1e6;
            self.policy.record(ids.len(),tokens.len()-ids.len(),us);
            if std::env::var_os("DSX_DSPARK_TRACE").is_some() {
                tracing::info!(width=ids.len(),rows=tokens.len(),us,"dynamic verify");
            }
        }
        Ok(())
    }

    fn advance(&mut self, mut emit: Option<&mut dyn FnMut(u64, u32) -> bool>) -> Result<Vec<(u64, u32)>> {
        anyhow::ensure!(self.fault.is_none(), "KV pool fault: {:?}", self.fault);
        let mut out = vec![];
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if let Some(r) = slot {
                if r.pending.is_none() && r.cached == r.prompt.len() {
                    out.push(r.sample(self.prefixes[i].points.last().unwrap().1.clone()));
                }
            }
        }
        if !out.is_empty() { return Ok(out); }
        if self.delta > 0 && self.slots.iter().flatten().count() == 1 {
            let i = self.slots.iter().position(Option::is_some).unwrap();
            let r = self.slots[i].as_mut().unwrap();
            let width = self.model.gm.delta_width();
            if width > 0 && r.pending.is_none() && r.cached > 0 && r.prompt.len() - r.cached <= self.delta {
                self.collect = None;
                self.model.gm.switch_pp(false)?;
                self.phase = Phase::Generate;
                let end = (r.offset + width).min(r.prompt.len());
                let logits = self.model.gm.delta_rows(i, &r.prompt[r.offset..end], end == r.prompt.len())?;
                r.offset = end;
                if let Some(logits) = logits {
                    out.push(self.first_sample(i, logits)?);
                }
                return Ok(out);
            }
        }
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
                    .or_else(|| (r.prompt.len() - r.cached <= self.short).then(|| r.prompt[r.offset]))?;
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
            } else if r.prompt.len() - r.cached > self.short {
                prompts.push((i,r.prompt.as_slice(),r.offset));
            }
        }
        let phase = if !prompts.is_empty() && (ids.is_empty() || self.credit == 0) {
            Phase::Prefill
        } else {
            Phase::Generate
        };
        let mut streamed = 0;
        let switching = phase == Phase::Generate && self.phase == Phase::Prefill
            && !ready.is_empty() && emit.is_some()
            && std::env::var("DSX_PP_TG_STRIDE").as_deref() == Ok("1");
        let result = if switching {
            self.model.gm.switch_pp_stream(false, Some(&mut |gm| {
                while !ready.is_empty() {
                    let idx = streamed % ready.len();
                    let (id, r) = &mut ready[idx];
                    let Some(logits) = gm.pp_token(*id, r.pending.unwrap())? else {
                        ready.remove(idx);
                        continue;
                    };
                    let (job, tok) = r.sample(logits);
                    streamed += 1;
                    if !emit.as_mut().unwrap()(job, tok) { ready.remove(idx); }
                    break;
                }
                Ok(())
            }))
        } else {
            self.model.gm.switch_pp(phase == Phase::Prefill)
        };
        if let Err(e) = result {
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
        // Rebuild the token snapshot after streaming. The engine also
        // retires completed requests before the next decode step.
        if streamed > 0 { return Ok(out); }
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
                    out.push(self.first_sample(i, l)?);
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
                tracing::info!(rows = ids.len(), pairs=self.pair_verify, "CUDA decode batch");
            }
            let mut plain=None;
            if self.draft_width > 0 && ids.len() <= self.draft_limit && ids.iter().all(|&i| {
                let pos = self.model.gm.slot_pos(i);
                self.slots[i].as_ref().unwrap().pending.is_some()
                    && self.model.drafts[i].ready(pos) && pos + 1 < self.model.gm.max_ctx()
            }) {
                if let Some(cb) = emit.as_deref_mut() {
                    if self.pair_verify && self.model.gm.supports_pairs(ids.len()) {
                        if self.policy.enabled && !self.policy.begin(ids.iter().map(|&i|self.slots[i].as_ref().unwrap().id).collect()) {
                            plain=Some(std::time::Instant::now());
                        } else {
                            self.speculate_pairs(&ids, cb)?;
                        }
                    } else {
                        self.speculate(&ids, cb)?;
                    }
                    if plain.is_none(){return Ok(out);}
                }
            }
            let logits = self.model.gm.batch_decode(&ids, &tokens)?;
            if let Some((dg, _)) = &mut self.model.spec {
                for (row, &i) in ids.iter().enumerate() {
                    let session = &mut self.model.drafts[i];
                    let pos = self.model.gm.slot_pos(i)-1;
                    if !session.ready(pos) { session.reset(); }
                    session.exchange(dg);
                    let result = dg.observe_row(&self.model.gm, pos, row);
                    session.exchange(dg);
                    result?;
                }
            }
            anyhow::ensure!(logits.len() == ids.len(), "missing decode rows");
            let width=ids.len();
            for (i, l) in ids.into_iter().zip(logits) {
                let r = self.slots[i].as_mut().unwrap();
                if r.pending.is_none() {
                    r.offset += 1;
                    if r.offset < r.prompt.len() {
                        continue;
                    }
                    out.push(self.first_sample(i, l)?);
                } else {
                    out.push(r.sample(l));
                }
            }
            if let Some(t)=plain {self.policy.record(width,0,t.elapsed().as_secs_f64()*1e6);}
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_boundaries() {
        let old = &[1,2,3,4];
        assert_eq!(reusable(&[1,2,3,4,5], old, [2, 4].into_iter()), 4);
        assert_eq!(reusable(old, old, [2].into_iter()), 2);
        assert_eq!(reusable(&[1,2], old, [2, 4].into_iter()), 2);
        assert_eq!(reusable(&[1,2,9], old, [2, 4].into_iter()), 2);
        assert_eq!(reusable(&[1,9], old, [2, 4].into_iter()), 0);
    }
    #[test]
    fn batch_sampling_state_is_per_request() {
        let make = |id| Request {
            windows: 0, advanced: 0,
            id,
            cached: 0, generated: vec![], valid: true,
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
        // GPU picks and CPU samples must advance exactly the same history.
        let mut gpu = make(44);
        gpu.accept(1);
        gpu.accept(0);
        assert_eq!(gpu.generated, a.generated);
        assert_eq!(gpu.pending, a.pending);
        assert!(gpu.hes.is_none());
    }
}
