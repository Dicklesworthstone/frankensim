//! Noise of a stream through a duct of changing width: a breath in the
//! throat, a ventilation duct, a muffler, a half-open valve. Behind each
//! narrow place the stream leaves the wall as a jet and mixes again further
//! on, and its eddies push on the air there. Where a duct narrows the stream
//! stays attached and is quiet. The strength is the duct law of `jet.rs`,
//! with the speed of that jet and the section it opens into.

use crate::jet::Jet;
use std::f64::consts::PI;

/// Length over which a jet's push is spread, in heights of the step it
/// leaves. Behind an abrupt expansion a turbulent stream reattaches after
/// 5 to 8 of them (<https://arxiv.org/abs/2509.22330>, introduction). The
/// upper end is assumed here for every widening, smooth ones included.
const MIXING: f64 = 8.;
/// A place that opens by less than this makes no jet of its own (assumed).
const LEAST: f64 = 1.15;

struct Step {
    /// Section (m²) of the jet and of the duct it opens into.
    narrow: f64,
    wide: f64,
    first: usize,
    /// Amplitude at each cell from `first` on. The squares add up to one.
    share: Vec<f64>,
    eddies: Vec<f64>,
    jet: Jet,
}

impl Step {
    /// The last cell takes a part, so that a moving opening shifts the end
    /// of the mixing without a jump.
    fn spread(&mut self, narrow: f64, dx: f64) {
        self.narrow = narrow;
        let height = (self.wide / PI).sqrt() - (narrow / PI).sqrt();
        let length = (MIXING * height / dx).max(2.) + 1.;
        let length = length.min(self.share.len() as f64);
        for (i, share) in self.share.iter_mut().enumerate() {
            *share = ((length - i as f64).clamp(0., 1.) / length).sqrt();
        }
    }
}

/// One direction of flow. The first step is the opening the stream enters
/// by, whose section may move. The others belong to the duct.
pub(crate) struct Stream {
    steps: Vec<Step>,
    dx: f64,
}

impl Stream {
    /// `areas` (m²) of equal cells of length `dx` (m), in the order in which
    /// the stream meets them.
    pub fn new(areas: &[f64], dx: f64, seed: u64, density: f64) -> Self {
        let n = areas.len();
        let least = (1..n.saturating_sub(1))
            .filter(|&j| areas[j] <= areas[j - 1] && areas[j] < areas[j + 1])
            .map(|j| (j, areas[j]));
        let mut steps = Vec::new();
        for (first, narrow) in std::iter::once((0, 0.)).chain(least) {
            let climb = areas[first..].windows(2).take_while(|w| w[1] > w[0]);
            let wide = areas[first + climb.count()];
            if wide < LEAST * narrow {
                continue;
            }
            // Enough cells for the longest mixing, behind a closing slit.
            let radius = (wide / PI).sqrt();
            let height = radius - (narrow / PI).sqrt();
            let cells = (MIXING * height / dx).max(2.).ceil() as usize + 1;
            let cells = cells.min(n - first);
            let mut step = Step {
                narrow,
                wide,
                first,
                share: vec![0.; cells],
                eddies: vec![0.; cells],
                jet: Jet::row(seed + ((steps.len() as u64) << 48), radius, density, cells),
            };
            step.spread(narrow, dx);
            steps.push(step);
        }
        Self { steps, dx }
    }

    /// Pressure rise (Pa) that the eddies of a mean `flow` (m³/s) give the
    /// air in each cell, the stream entering as a jet of section `entry`
    /// (m²). Call once per audio frame while the stream runs. The eddies of
    /// different cells are independent of each other.
    pub fn pushes(&mut self, flow: f64, entry: f64, out: &mut [f64]) {
        out.fill(0.);
        for (i, step) in self.steps.iter_mut().enumerate() {
            if i == 0 && entry != step.narrow {
                step.spread(entry, self.dx);
            }
            // Shut, or as wide as the duct behind it: no jet.
            if step.narrow <= 0. || step.narrow * (1. + 1e-9) >= step.wide {
                continue;
            }
            let speed = flow / step.narrow;
            step.jet.pressures(speed, step.narrow, &mut step.eddies);
            for ((push, eddy), share) in out[step.first..]
                .iter_mut()
                .zip(&step.eddies)
                .zip(&step.share)
            {
                *push += eddy * share;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DX: f64 = 0.01;
    const RHO: f64 = 1.2;

    fn duct(parts: &[(usize, f64)]) -> Vec<f64> {
        parts
            .iter()
            .flat_map(|&(n, cm2)| std::iter::repeat_n(cm2 * 1e-4, n))
            .collect()
    }

    /// Where (first cell) and into what (m²) the stream makes noise behind
    /// its entry.
    fn places(areas: &[f64]) -> Vec<(usize, f64)> {
        let s = Stream::new(areas, DX, 1, RHO);
        s.steps[1..].iter().map(|s| (s.first, s.wide)).collect()
    }

    #[test]
    fn g3_a_ventilation_duct_is_noisy_only_where_it_widens() {
        let bend = duct(&[(10, 100.), (20, 400.)]);
        assert_eq!(places(&bend), [(9, 0.04)]);
        // The same fitting the other way round narrows. A straight duct
        // does neither.
        let back: Vec<_> = bend.iter().rev().copied().collect();
        assert!(places(&back).is_empty());
        assert!(places(&duct(&[(30, 100.)])).is_empty());
        // A two-chamber muffler has one widening into each chamber.
        let muffler = duct(&[(5, 10.), (15, 90.), (5, 10.), (15, 40.), (5, 10.)]);
        assert_eq!(places(&muffler), [(4, muffler[5]), (24, muffler[25])]);
        // No push before the widening. The mixing takes 45 cells and is
        // cut off by the end of the duct.
        let mut s = Stream::new(&bend, DX, 1, RHO);
        let mut out = vec![0.; 30];
        s.pushes(0.1, 0.01, &mut out);
        assert!(out[..9].iter().all(|&p| p == 0.));
        assert!(out[9..].iter().all(|&p| p != 0.));
        s.pushes(0., 0.01, &mut out);
        assert!(out.iter().all(|&p| p == 0.));
    }

    #[test]
    fn g2_the_places_together_are_as_loud_as_the_whole_jet() {
        // A 10 mm pipe discharging into a 20 mm one at 20 m/s, with its
        // noise spread over forty cells. The pressures of independent
        // eddies add as squares, up to that of one jet under the same law.
        let (a, b) = (0.785e-4, 3.14e-4);
        let areas = duct(&[(3, 0.785), (60, 3.14)]);
        let mut s = Stream::new(&areas, 0.001, 5, RHO);
        let mut whole = Jet::duct(9, (b / PI).sqrt(), RHO);
        let (mut one, mut all) = (0., 0.);
        let mut out = vec![0.; areas.len()];
        for _ in 0..2 * crate::SAMPLE_RATE {
            s.pushes(20. * a, b, &mut out);
            all += out.iter().map(|p| p * p).sum::<f64>();
            one += whole.pressure(20., a).powi(2);
        }
        assert!(one > 0. && (all / one - 1.).abs() < 0.1, "{all} {one}");
    }

    #[test]
    fn g3_a_closing_mouthpiece_moves_the_mixing_without_a_jump() {
        // A spirometer's port. The jet of a narrower opening mixes over a
        // longer way. The shares stay one power and move smoothly.
        let mut s = Stream::new(&duct(&[(60, 5.)]), 0.004, 3, RHO);
        let mut out = [0.; 60];
        let mut before: Option<Vec<f64>> = None;
        let mut reach = 0;
        for i in 0..=400 {
            s.pushes(0.001, 2e-4 - 4e-7 * i as f64, &mut out);
            let share = &s.steps[0].share;
            assert!((share.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 1e-12);
            if let Some(old) = &before {
                let step = old.iter().zip(share).map(|(a, b)| (a * a - b * b).abs());
                assert!(step.fold(0., f64::max) < 0.01);
            }
            before = Some(share.clone());
            let cells = share.iter().filter(|&&x| x > 0.).count();
            assert!(cells >= reach);
            reach = cells;
        }
        assert!(reach > 15);
        // An entry as wide as the duct has no jet.
        s.pushes(0.001, 5e-4, &mut out);
        assert!(out.iter().all(|&p| p == 0.));
    }
}
