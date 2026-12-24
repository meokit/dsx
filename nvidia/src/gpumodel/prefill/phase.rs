//! Whole PP passes borrow expert pages. Keep the first MAXT rows of
//! main-side decode scratch permanently mapped and the aux PP views empty.
use super::*;
use crate::experts::GpuExperts;
use crate::gpu::vmm::PAGE;
use std::sync::atomic::AtomicBool;

fn keep(bytes: usize, rows: usize) -> usize {
    (bytes / rows * crate::handoff::DELTA_ROWS.min(rows)).next_multiple_of(PAGE)
}

fn change(
    store: &mut GpuExperts,
    g: &Gpu,
    buf: &mut Buf,
    retain: usize,
    pp: bool,
    cpu: &[AtomicBool],
) -> Result<()> {
    if pp {
        let need = buf.bytes.next_multiple_of(PAGE);
        store.lend(g, buf, need, cpu)
    } else {
        store.take_back(buf, retain)
    }
}

impl GpuModel<'_> {
    pub(in crate::gpumodel) fn pp_pages(&self) -> [usize; 2] {
        let Some(b) = self.pb.as_ref().filter(|b| b.phase_pool) else {
            return [0; 2];
        };
        let main = [&b.h, &b.x, &b.a, &b.q, &b.act16, &b.keep_tail]
            .into_iter()
            .map(|x| x.bytes.next_multiple_of(PAGE) - keep(x.bytes, b.tmax))
            .sum();
        let aux = self
            .aux
            .first()
            .and_then(|a| a.pre.as_ref())
            .map_or(0, |a| {
                [&a.x16, &a.gg, &a.gu, &a.h16, &a.go, &a.out]
                    .into_iter()
                    .map(|x| x.bytes.next_multiple_of(PAGE))
                    .sum()
            });
        [main, aux]
    }

    pub(crate) fn switch_pp(&mut self, pp: bool) -> Result<()> {
        self.switch_pp_stream(pp, None)
    }

    pub(crate) fn switch_pp_stream(
        &mut self, pp: bool, mut poll: Option<&mut dyn FnMut(&mut Self) -> Result<()>>,
    ) -> Result<()> {
        if !self
            .pb
            .as_ref()
            .is_some_and(|b| b.phase_pool && b.pp_live != pp)
        {
            return Ok(());
        }
        let now = std::time::Instant::now();
        self.adapt_flush()?;
        self.g.sync()?;
        self.tp.as_ref().unwrap().device().sync()?;
        self.g.side_sync()?;
        let aux = &mut self.aux[0];
        aux.g.sync()?;
        aux.g.side_sync()?;
        let b = self.pb.as_mut().unwrap();
        let cpu = &self.worker.as_ref().unwrap().on_cpu;
        let main = self.exp0.as_mut().unwrap();
        let t = b.tmax;
        for x in [
            &mut b.h,
            &mut b.x,
            &mut b.a,
            &mut b.q,
            &mut b.act16,
            &mut b.keep_tail,
        ] {
            let limit = keep(x.bytes, t);
            change(main, &self.g, x, limit, pp, cpu)?;
        }
        if let Some(a) = aux.pre.as_mut() {
            for x in [
                &mut a.x16, &mut a.gg, &mut a.gu, &mut a.h16, &mut a.go, &mut a.out,
            ] {
                change(&mut aux.exp, &aux.g, x, 0, pp, cpu)?;
            }
        }
        let map_us = now.elapsed().as_micros();
        self.g.bind();
        b.pp_live = pp;
        if !pp {
            let budget = if poll.is_some() { 40 } else { usize::MAX };
            for secondary in [false, true] {
                loop {
                    let cpu = &self.worker.as_ref().unwrap().on_cpu;
                    let (store, g) = if secondary {
                        let a = &mut self.aux[0];
                        (&mut a.exp, &a.g)
                    } else {
                        (self.exp0.as_mut().unwrap(), &self.g)
                    };
                    g.bind();
                    let more = store.refill_slice(g, self.m, self.arena, cpu, budget)?;
                    self.g.bind();
                    if !more { break; }
                    if let Some(f) = poll.as_mut() { f(self)?; }
                }
            }
        }
        let main = self.exp0.as_ref().unwrap();
        let aux = &self.aux[0];
        eprintln!(
            "phase pool: pp={pp} main={} aux={} map_us={map_us} total_us={}",
            main.residents().count(),
            aux.exp.residents().count(),
            now.elapsed().as_micros()
        );
        Ok(())
    }
}
