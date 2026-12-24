// Index zero is ordinary decode. Index m is a draft pass plus n+m target rows.
#[derive(Default)]
pub(super) struct Policy {
    pub enabled: bool,
    costs: Vec<Vec<f64>>,
    bins: [(f64, f64); 10],
    steps: usize,
    last: Vec<u64>,
    gain: f64,
    skip: usize,
}
impl Policy {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Default::default()
        }
    }
    pub fn begin(&mut self, jobs: Vec<u64>) -> bool {
        let n = jobs.len();
        self.costs
            .resize_with(self.costs.len().max(n + 1), Vec::new);
        self.costs[n].resize(n + 1, 0.);
        if jobs != self.last {
            self.last = jobs;
            self.steps = 0;
            self.skip = 0;
            self.gain = 0.;
        }
        self.steps += 1;
        if self.skip > 0 {
            self.skip -= 1;
            return false;
        }
        self.steps % 32 != 1
    }
    pub fn record(&mut self, n: usize, m: usize, us: f64) {
        let v = &mut self.costs[n][m];
        *v = if *v == 0. {
            us
        } else {
            0.85 * *v + 0.15 * us.clamp(*v * 0.5, *v * 2.)
        };
    }
    fn prior(c: f32) -> (usize, f64) {
        let p = if c.is_finite() {
            1. / (1. + (-(c as f64)).exp())
        } else {
            0.5
        };
        ((p * 10.).min(9.) as usize, p)
    }
    pub fn observe(&mut self, c: f32, hit: bool) {
        let (a, b) = &mut self.bins[Self::prior(c).0];
        *a = *a * 0.98 + u8::from(hit) as f64;
        *b = *b * 0.98 + 1.;
    }
    pub fn plan(&mut self, conf: &[f32]) -> Vec<bool> {
        let n = conf.len();
        let mut ranked: Vec<_> = conf
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let (bin, p) = Self::prior(c);
                let (a, b) = self.bins[bin];
                (i, (a + 8. * p) / (b + 8.))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let times = &self.costs[n];
        let mut take = n;
        if let Some(m) = (1..=n).rev().find(|&m| times[m] == 0.) {
            take = m;
        } else if times[0] > 0. {
            let mut expected = n as f64;
            let mut best = 0.;
            for (k, &(_, p)) in ranked.iter().enumerate() {
                expected += p;
                let ratio = expected * times[0] / (n as f64 * times[k + 1]);
                if ratio > best {
                    best = ratio;
                    take = k + 1;
                }
            }
            // Draft cost is sunk this round. Skip future drafts on sustained losses.
            self.gain = 0.75 * self.gain + 0.25 * (best - 1.);
            if self.gain < -0.035 {
                self.skip = 7;
            }
            if self.steps % 19 == 0 {
                take = 1 + (self.steps / 19) % n;
            }
        }
        let mut mask = vec![false; n];
        for &(i, _) in &ranked[..take] {
            mask[i] = true;
        }
        mask
    }
}
#[test]
fn mixed_and_backoff() {
    let mut p = Policy::default();
    p.begin(vec![1, 2]);
    p.record(2, 0, 10.);
    p.record(2, 1, 12.);
    p.record(2, 2, 16.);
    assert_eq!(p.plan(&[-6., 6.]), [false, true]);
    for _ in 0..6 {
        p.plan(&[-8., -8.]);
    }
    assert!(!p.begin(vec![1, 2]));
    assert!(!p.begin(vec![3, 4]));
    assert!(p.begin(vec![3, 4]));
}

#[test]
fn learns_all_widths_and_calibrates_pruned_guesses() {
    let mut p = Policy::new(true);
    assert!(!p.begin(vec![1, 2, 3, 4]));
    p.record(4, 0, 10.);
    for m in (1..=4).rev() {
        assert!(p.begin(vec![1, 2, 3, 4]));
        let chosen = p.plan(&[1., 2., 3., 4.]);
        assert_eq!(chosen.iter().filter(|&&v| v).count(), m);
        assert!(chosen[4 - m..].iter().all(|&v| v));
        p.record(4, m, 10. + 2. * m as f64);
    }
    for _ in 0..64 {
        p.observe(4., false);
    }
    assert!(!p.plan(&[1., 2., 3., 4.])[3]);
}
