// The worker is single threaded. Learn end-to-end overlap time, including
// CPU execution and the HIP fence, independently for each pair shape.
#[derive(Default, Clone, Copy)]
pub(super) struct Bin {
    cost: [f64; 4],
    visits: [u32; 4],
    calls: u64,
}
impl Bin {
    pub(super) fn choose(&mut self, max: usize) -> usize {
        self.calls += 1;
        let least = (0..=max).min_by_key(|&i| self.visits[i]).unwrap();
        if self.visits[least] < 5 {
            return least;
        }
        if self.calls % 64 == 0 {
            return (self.calls / 64) as usize % (max + 1);
        }
        (0..=max)
            .min_by(|&a, &b| self.cost[a].total_cmp(&self.cost[b]))
            .unwrap()
    }
    pub(super) fn record(&mut self, i: usize, us: f64) {
        let n = self.visits[i];
        self.visits[i] = n.saturating_add(1);
        let old = self.cost[i];
        // Limit scheduler interruptions and first-launch costs.
        let sample = us.clamp(1., 1000.);
        self.cost[i] = if n < 2 {
            sample
        } else {
            old + (sample.clamp(old * 0.5, old * 2.) - old) / (n.min(16) as f64)
        };
    }
}

// Only move a singleton in row 1 onto a row-0 singleton. Compare router
// coefficients, not parameter similarity. Never reuse another row's result.
pub(super) fn replacement(
    w: &[f32],
    pct: u8,
    eligible: impl Fn(usize) -> bool,
) -> Option<(usize, usize)> {
    let total: f32 = w.iter().skip(1).step_by(2).sum();
    let mut best = None;
    let mut limit = total * (pct as f32 / 100.);
    for (i, a) in w.chunks_exact(2).enumerate() {
        if a[0] != 0. || a[1] <= 0. || a[1] > limit || !eligible(i) {
            continue;
        }
        for (j, b) in w.chunks_exact(2).enumerate() {
            if b[1] != 0. || b[0] <= 0. || !eligible(j) {
                continue;
            }
            let delta = (a[1] - b[0]).abs() / a[1].max(b[0]);
            if delta <= 0.25 && best.is_none_or(|(_, _, d)| a[1] < limit || delta < d) {
                best = Some((2 * i + 1, 2 * j + 1, delta));
                limit = a[1];
            }
        }
    }
    best.map(|(a, b, _)| (a, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget() {
        let w = [0.1, 0., 0., 0.11, 0.5, 0.49, 0., 0.4, 0.112, 0.];
        assert_eq!(replacement(&w, 12, |_| true), Some((3, 9)));
        assert_eq!(replacement(&w, 10, |_| true), None);
        assert_eq!(replacement(&w, 12, |i| i != 1), None);
        assert_eq!(replacement(&w, 12, |i| i == 1 || i == 2), None);
        assert_eq!(
            replacement(&[0.2, 0., 0., 0.1, 0.7, 0.9], 15, |_| true),
            None
        );
    }
    #[test]
    fn learns_and_revisits() {
        let mut b = Bin::default();
        for _ in 0..256 {
            let i = b.choose(3);
            b.record(i, [150., 130., 90., 180.][i]);
        }
        assert!(b.visits.iter().all(|&v| v > 5));
        assert_eq!(b.choose(3), 2);
        assert!(b.choose(1) <= 1);
        for _ in 0..4096 {
            let i = b.choose(3);
            b.record(i, [80., 130., 240., 180.][i]);
        }
        assert_eq!(b.choose(3), 0);
    }
}
