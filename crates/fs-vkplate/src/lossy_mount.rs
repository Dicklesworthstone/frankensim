//! A mount that keeps the same share of the work done on it in every cycle, however fast the cycle is.
//!
//! The wool felt under a machine, the rubber of an engine mount or of a wheel's bushing, the cork under a floor, the
//! foam round something fragile: pressed to and fro, their force leads their deflection by an angle that hardly depends
//! on the frequency (J. I. Dunlop, J. Acoust. Soc. Am. 88 (1990) 911: felts of 145, 190 and 340 kg/m3 between 50 and
//! 160 Hz, tan(delta) from 0.1 at small to 0.4 at large amplitudes, "independent of frequency"). A dashpot beside the
//! spring cannot stand for that. Its angle grows with the frequency, so that one chosen for a chatter at 1 kHz leaves
//! the mount's own bobbing at 20 Hz fifty times too free.
//!
//! The law with one angle at all frequencies is a power of the frequency, `K(w) = S (i w)^a` with `a = 2 delta / pi`.
//! Its stiffness has to rise with the frequency; nothing causal keeps the angle without that. It is an integral over
//! springs in series with dashpots,
//!
//! `(i w)^a = (sin(pi a) / pi) * integral x^(a - 1) (i w / (x + i w)) dx`,   `0 < a < 1`,
//!
//! taken here on a ladder of rates `x`, two in a decade. The rungs reach a decade beyond the band at both ends, and what
//! lies below the lowest one is a spring that never relaxes. There is no fit in it: the shares are the integrand's.
//! `LossAngle::ladder` measures how far the result strays from the power law inside the band and says so.
//!
//! Time stepping: every branch remembers the force `p = A x` that its springs hold (`A` the mount's stiffness, assembled
//! from its links, so that the signed terms of `Link::affine_mount` stay one form) by the exact answer to a linear ramp,
//! `p <- a p + b A (w^n - w^(n-1))`, as the film's and the pillow's branches do.
//!
//! Not in it: a loss or a stiffness that depends on the amplitude, a mount that lifts off, and its own mass.

use crate::suspended::Carry;
use crate::{Body, Instrument, Link};
use fs_material::visco::{GeneralizedMaxwell, PronyRamp};
use fs_math::det;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ops::Range;

/// Rungs of the ladder in every decade, and the decades it reaches beyond the band at each end.
const RUNGS_PER_DECADE: f64 = 2.0;
const MARGIN_DECADES: f64 = 1.0;
/// Frequencies at which the ladder is compared with the power law.
const COMPARED: usize = 200;

/// A loss angle that holds over a band, and the frequency at which the mount's stiffness was stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossAngle {
    /// The tangent of the angle by which the force leads the deflection.
    pub tangent: f64,
    /// Where the storage stiffness is the links' own [Hz].
    pub stated_at_hz: f64,
    /// The band over which the angle holds [Hz].
    pub band_hz: (f64, f64),
}

impl LossAngle {
    /// The ladder as shares of the stated stiffness, and its largest distance from the power law inside the band as a
    /// share of that law's size.
    pub fn ladder(&self) -> Result<(GeneralizedMaxwell, f64), String> {
        let (low, high) = self.band_hz;
        if !(self.tangent > 0.0 && self.tangent <= 1.0) {
            return Err(format!("a mount's loss tangent lies above 0 and up to 1, not {}", self.tangent));
        }
        if !(low > 0.0 && low < high && high.is_finite() && (low..=high).contains(&self.stated_at_hz)) {
            return Err(format!("a mount's stiffness is stated inside its band, not at {} Hz of {low} to {high} Hz", self.stated_at_hz));
        }
        let a = 2.0 * det::atan2(self.tangent, 1.0) / PI;
        let size = 1.0 / (det::pow(2.0 * PI * self.stated_at_hz, a) * det::cos(0.5 * PI * a));
        let step = det::ln(10.0) / RUNGS_PER_DECADE;
        let first = det::ln(2.0 * PI * low) - MARGIN_DECADES * det::ln(10.0);
        let decades = det::ln(high / low) / det::ln(10.0) + 2.0 * MARGIN_DECADES;
        // A band of whole decades keeps its count whichever way its logarithm rounds.
        let rungs = (decades * RUNGS_PER_DECADE - 1e-9).ceil() as usize + 1;
        let share = size * det::sin(PI * a) / PI;
        let terms = (0..rungs)
            .map(|j| {
                let rate = det::exp(first + j as f64 * step);
                (share * step * det::pow(rate, a), 1.0 / rate)
            })
            .collect();
        let never_relaxes = share / a * det::exp(a * (first - 0.5 * step));
        let law = GeneralizedMaxwell::new(never_relaxes, terms).map_err(|e| e.to_string())?;
        let mut miss = 0.0_f64;
        for i in 0..=COMPARED {
            let w = 2.0 * PI * low * det::exp(det::ln(high / low) * i as f64 / COMPARED as f64);
            let whole = size * det::pow(w, a);
            let (storage, loss) = law.modulus(w);
            let (ds, dl) = (storage - whole * det::cos(0.5 * PI * a), loss - whole * det::sin(0.5 * PI * a));
            miss = miss.max((ds * ds + dl * dl).sqrt() / whole);
        }
        Ok((law, miss))
    }
}

/// Links that follow one ladder together, and what its branches hold.
#[derive(Clone, Debug)]
pub(crate) struct LossyMount {
    /// The nodes the links touch: body, node.
    nodes: Vec<(usize, usize)>,
    /// The links by the places of their ends in `nodes`, with the stiffness that was stated [N/m].
    pairs: Vec<(usize, Option<usize>, f64)>,
    /// Share of the stated stiffness and relaxation time [s] of every branch.
    terms: Vec<(f64, f64)>,
    clock_s: f64,
    /// `a` and `b` of the recursion, per branch.
    steps: Vec<(f64, f64)>,
    moved: Vec<f64>,
    pull: Vec<f64>,
    /// `A x` of every branch, one node after another: `held[j * nodes + i]` [N].
    held: Vec<f64>,
}

impl LossyMount {
    fn new(links: &[Link], law: &GeneralizedMaxwell) -> LossyMount {
        let mut places = BTreeMap::new();
        for link in links {
            for end in [Some(link.a), link.b].into_iter().flatten() {
                let next = places.len();
                places.entry(end).or_insert(next);
            }
        }
        let mut nodes = vec![(0, 0); places.len()];
        for (&end, &at) in &places { nodes[at] = end; }
        let pairs = links.iter().map(|l| (places[&l.a], l.b.map(|b| places[&b]), l.k)).collect();
        let n = nodes.len();
        LossyMount {
            nodes, pairs, terms: law.terms.clone(), clock_s: 0.0, steps: vec![],
            moved: vec![0.0; n], pull: vec![0.0; n], held: vec![0.0; n * law.terms.len()],
        }
    }

    /// The branches move with the bodies from the last sample to this one, and their pull joins the bodies' forces.
    pub(crate) fn step(&mut self, bodies: &mut [Body], k: f64) {
        if self.clock_s != k {
            self.steps = self.terms.iter().map(|&(_, tau)| {
                let ramp = PronyRamp::new(k / tau);
                (ramp.apply(1.0, 0.0).0, ramp.apply(0.0, 1.0).0)
            }).collect();
            self.clock_s = k;
        }
        for (moved, &(b, i)) in self.moved.iter_mut().zip(&self.nodes) { *moved = bodies[b].w[i] - bodies[b].wp[i]; }
        self.pull.fill(0.0);
        for &(a, b, stiffness) in &self.pairs {
            let q = stiffness * (self.moved[a] - b.map_or(0.0, |b| self.moved[b]));
            self.pull[a] += q;
            if let Some(b) = b { self.pull[b] -= q; }
        }
        let n = self.nodes.len();
        // `moved` has served; it gathers what the branches hold.
        self.moved.fill(0.0);
        for ((held, &(share, _)), &(a, b)) in self.held.chunks_exact_mut(n).zip(&self.terms).zip(&self.steps) {
            for ((p, pull), sum) in held.iter_mut().zip(&self.pull).zip(&mut self.moved) {
                *p = a * *p + b * pull;
                *sum += share * *p;
            }
        }
        for (sum, &(b, i)) in self.moved.iter().zip(&self.nodes) { bodies[b].f[i] -= sum; }
    }

    /// What the branches add to every link when nothing has time to relax: the ends and the stiffness [N/m].
    pub(crate) fn fast_links(&self) -> impl Iterator<Item = Link> + '_ {
        let fast: f64 = self.terms.iter().map(|t| t.0).sum();
        self.pairs.iter().map(move |&(a, b, k)| Link { a: self.nodes[a], b: b.map(|b| self.nodes[b]), k: k * fast, c: 0.0 })
    }

    /// What the branches remember, out or in (`suspended`); another law or another mount is refused.
    pub(crate) fn pass_on(&mut self, c: &mut Carry) -> Result<(), String> {
        c.same("a mount's nodes", self.nodes.len())?;
        for &(share, tau) in &self.terms {
            c.alike("a mount's branch", share)?;
            c.alike("a mount's branch", tau)?;
        }
        for &(_, _, k) in &self.pairs { c.alike("a mount's stiffness", k)?; }
        c.reals("a mount's branches", &mut self.held)
    }
}

impl Instrument {
    /// Give the links `which` this loss angle. They are one mount, as `Link::affine_mount` returns it, or several springs
    /// of one material; their stiffness so far is the storage stiffness at `loss.stated_at_hz`, and their dashpots stay.
    /// From then on `links` holds what is left of the stiffness once everything has relaxed. Before the first step only,
    /// with the bodies at rest. Returns the ladder's largest distance from the power law inside the band.
    pub fn lose_by_an_angle(&mut self, which: Range<usize>, loss: LossAngle) -> Result<f64, String> {
        if self.step_index != 0 { return Err("a mount takes its loss angle before the first step".into()); }
        let Some(links) = self.links.get(which.clone()).filter(|l| !l.is_empty()) else {
            return Err(format!("there are no links {which:?}, only {}", self.links.len()));
        };
        if self.lossy_mounts.iter().any(|(taken, _)| taken.start < which.end && which.start < taken.end) {
            return Err(format!("some of the links {which:?} have a loss angle already"));
        }
        let (law, miss) = loss.ladder()?;
        let mount = LossyMount::new(links, &law);
        for link in &mut self.links[which.clone()] { link.k *= law.e_inf; }
        self.lossy_mounts.push((which, mount));
        Ok(miss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FELT: LossAngle = LossAngle { tangent: 0.25, stated_at_hz: 90.0, band_hz: (5.0, 5000.0) };

    #[test]
    fn the_ladder_keeps_its_angle_over_the_whole_band() {
        for (tangent, allowed) in [(0.1, 0.01), (0.25, 0.02), (0.4, 0.04)] {
            let (law, miss) = LossAngle { tangent, ..FELT }.ladder().unwrap();
            assert!(miss < allowed, "tangent {tangent}: {miss}");
            assert!((law.modulus(2.0 * PI * 90.0).0 - 1.0).abs() < allowed, "the stiffness is the stated one where it is stated");
            for hz in [6.0, 27.0, 90.0, 700.0, 4500.0] {
                let seen = law.loss_factor(2.0 * PI * hz);
                assert!((seen / tangent - 1.0).abs() < 0.1, "tangent {tangent} at {hz} Hz: {seen}");
            }
        }
        for wrong in [
            LossAngle { tangent: 0.0, ..FELT }, LossAngle { tangent: f64::NAN, ..FELT }, LossAngle { tangent: 1.5, ..FELT },
            LossAngle { stated_at_hz: 2.0, ..FELT }, LossAngle { band_hz: (0.0, 5000.0), ..FELT }, LossAngle { band_hz: (90.0, 90.0), ..FELT },
        ] {
            assert!(wrong.ladder().is_err(), "{wrong:?}");
        }
    }

    /// The extremes of a machine set bobbing on its feet by a blow: step and size.
    fn swings(mass_kg: f64, foot: Link, loss: Option<LossAngle>, rate: f64, seconds: f64) -> Vec<(usize, f64)> {
        let mut ins = Instrument::new(rate);
        let machine = ins.add(Body::point("machine", mass_kg));
        ins.links.push(foot);
        if let Some(loss) = loss { ins.lose_by_an_angle(0..1, loss).unwrap(); }
        ins.bodies[machine].w[0] = 1e-3 / rate;
        let mut path = vec![0.0, ins.bodies[machine].w[0]];
        for _ in 0..(seconds * rate) as usize {
            ins.step(&mut []);
            path.push(ins.bodies[machine].w[0]);
        }
        (1..path.len() - 1)
            .filter(|&i| path[i].abs() > path[i - 1].abs() && path[i].abs() >= path[i + 1].abs())
            .map(|i| (i, path[i].abs()))
            .collect()
    }

    /// A machine on feet of one loss angle: `m s^2 + K S s^a = 0` has the root `(K S / m)^(1/(2 - a)) e^(i pi/(2 - a))`.
    /// The share lost in a cycle is the same for a heavy machine and for a light one, and a dashpot's is not.
    #[test]
    fn a_machine_on_felt_feet_loses_the_same_share_a_cycle_at_any_weight() {
        let stiffness = 1e5;
        let a = 2.0 * 0.25_f64.atan() / PI;
        let size = 1.0 / ((2.0 * PI * 90.0).powf(a) * (0.5 * PI * a).cos());
        let angle = PI / (2.0 - a);
        let share = (2.0 * PI * angle.cos() / angle.sin()).exp();
        for hz in [12.0, 50.0, 400.0] {
            let mass = stiffness / (2.0 * PI * hz).powi(2);
            let turns = (stiffness * size / mass).powf(1.0 / (2.0 - a)) * angle.sin() / (2.0 * PI);
            let rate = 48_000.0_f64.max(400.0 * hz);
            let foot = Link { a: (0, 0), b: None, k: stiffness, c: 0.0 };
            let tops = swings(mass, foot, Some(FELT), rate, 3.0 / hz);
            for pair in [0, 1] {
                let seen = rate / (tops[pair + 2].0 - tops[pair].0) as f64;
                assert!((seen / turns - 1.0).abs() < 0.01, "{hz} Hz: bobs at {seen}, the root says {turns}");
                let kept = tops[pair + 2].1 / tops[pair].1;
                assert!((kept / share - 1.0).abs() < 0.03, "{hz} Hz: keeps {kept} a cycle, the root says {share}");
            }
        }
        // The dashpot that keeps as much at 50 Hz keeps nearly everything of a slow bobbing.
        let kept = |hz: f64| {
            let mass = stiffness / (2.0 * PI * hz).powi(2);
            let tops = swings(mass, Link { a: (0, 0), b: None, k: stiffness, c: 0.25 * stiffness / (2.0 * PI * 50.0) }, None, 48_000.0, 3.0 / hz);
            tops[2].1 / tops[0].1
        };
        assert!((kept(50.0) / share - 1.0).abs() < 0.1 && kept(12.0) > 1.8 * share, "{} {}", kept(50.0), kept(12.0));
    }

    /// Under a weight that stays, the feet give at once as their fast stiffness says and creep to their slow one.
    #[test]
    fn a_lasting_load_sinks_to_what_never_relaxes() {
        let (law, _) = FELT.ladder().unwrap();
        let mut ins = Instrument::new(8_000.0);
        let machine = ins.add(Body::point("machine", 2.0));
        ins.links.push(Link { a: (machine, 0), b: None, k: 1e5, c: 0.0 });
        ins.lose_by_an_angle(0..1, FELT).unwrap();
        ins.drives.push(crate::Drive { body: machine, node: 0, knots: vec![(0.0, -50.0), (1e9, -50.0)] });
        for _ in 0..80_000 { ins.step(&mut []); }
        let sunk = ins.bodies[machine].w[0];
        assert!((sunk / (-50.0 / (1e5 * law.e_inf)) - 1.0).abs() < 1e-6, "{sunk}");
    }

    /// Signed terms of one form are one spring, and links taken twice, too late or that do not exist are refused.
    #[test]
    fn terms_of_one_mount_act_as_their_sum() {
        let go = |parts: &[f64]| {
            let mut ins = Instrument::new(48_000.0);
            ins.add(Body::point("engine", 3.0));
            ins.add(Body::point("frame", 9.0));
            for &k in parts { ins.links.push(Link { a: (0, 0), b: Some((1, 0)), k, c: 0.0 }); }
            ins.lose_by_an_angle(0..parts.len(), FELT).unwrap();
            assert!(ins.lose_by_an_angle(0..1, FELT).is_err(), "taken already");
            assert!(ins.lose_by_an_angle(5..6, FELT).is_err(), "not there");
            ins.bodies[0].w[0] = 1e-6;
            for _ in 0..4_800 { ins.step(&mut []); }
            assert!(ins.lose_by_an_angle(0..1, FELT).is_err(), "too late");
            // What the one gains the other gives: nothing pushes the two together from outside.
            let (one, other) = (&ins.bodies[0], &ins.bodies[1]);
            let pushed = 3.0 * (one.w[0] - one.wp[0]) + 9.0 * (other.w[0] - other.wp[0]);
            assert!((pushed / 3e-6 - 1.0).abs() < 1e-6, "{pushed}");
            [one.w[0], other.w[0]]
        };
        let (sum, parts) = (go(&[3e5]), go(&[10e5, -7e5]));
        for (x, y) in sum.iter().zip(&parts) { assert!((x - y).abs() < 1e-11 * sum[0].abs().max(sum[1].abs()), "{x} {y}"); }
    }

    /// The step bound is that of the fast stiffness: a clock it admits holds, one beyond it does not.
    #[test]
    fn the_clock_answers_to_the_fast_stiffness() {
        let (law, _) = FELT.ladder().unwrap();
        let fast = law.e_inf + law.terms.iter().map(|t| t.0).sum::<f64>();
        let build = |rate: f64| {
            let mut ins = Instrument::new(rate);
            ins.add(Body::point("load", 1.0));
            ins.links.push(Link { a: (0, 0), b: None, k: 1e9, c: 0.0 });
            ins.lose_by_an_angle(0..1, FELT).unwrap();
            ins
        };
        assert!((build(48_000.0).admission_rate2().0 / (1e9 * fast) - 1.0).abs() < 1e-12);
        let largest = |rate: f64| {
            let mut ins = build(rate);
            ins.bodies[0].w[0] = 1e-6;
            let mut most = 0.0_f64;
            for _ in 0..4_000 {
                ins.step(&mut []);
                most = most.max(ins.bodies[0].w[0].abs());
            }
            most
        };
        // The leapfrog step holds while (w / 2 rate)^2 < 1.
        let edge = 0.5 * (1e9 * fast).sqrt();
        assert!(largest(1.05 * edge) < 1e-4, "an admitted clock");
        assert!(largest(0.6 * edge) > 1.0, "a clock the fast stiffness refuses");
    }
}
