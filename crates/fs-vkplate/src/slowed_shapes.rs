//! A few shapes too fast for the clock, slowed by inertia of their own.
//!
//! An explicit scheme has to step faster than the fastest motion anywhere in the body. Where one small part is much
//! stiffer than the rest, that part's few shapes set the clock for everything: the boss on a machine cover, a hub on a
//! thin disc, a weld bead on a car door, the steep bell in the middle of a cymbal. Those shapes hardly move. Whatever
//! pushes the body does so slowly for them, and they give way like springs.
//!
//! The rest shapes `phi_j` of `K phi = lambda M phi` are orthogonal through the mass, so each can be given inertia
//! without the others noticing:
//!
//! ```text
//! M' = M + sum_j a_j (M phi_j)(M phi_j)',     lambda_j' = lambda_j / (1 + a_j)
//! ```
//!
//! With `a_j = lambda_j / limit - 1` the shape turns exactly at the limit. Every other shape keeps its frequency, its
//! loss and its form, rigid motion among them, and the body gives way under a steady force as it did, because `K` is
//! untouched. Finite-element codes call this selective mass scaling (L. Olovsson, K. Simonsson, M. Unosson, Int. J.
//! Numer. Meth. Engng 63 (2005) 1436); there the shapes are the elements' own, here they are the body's.
//!
//! A slowed shape would ring at a pitch that is not its own. So one that turned faster than the caller can use at all
//! is damped critically at its new frequency: it follows its force, as it really does for every slower push, and does
//! not ring. One that turned between the limit and there goes on ringing at the limit and falls as fast as it did.
//!
//! What it changes: the pitch of the shapes between the two bounds; what the shapes above both would send back after a
//! large bend or a blow has fed them (it is lost at once); and the first instant of a push shorter than the new period.
//! Inertia and resistance are taken in the implicit part of the step ([`crate::radiation::ModalAirLoad`]).

use crate::Body;
use crate::radiation::ModalAirLoad;
use crate::shell_radiation::rest_modes;
use std::f64::consts::PI;

/// At most one shape in this many may be slowed. Past that it is no longer a small part of the body that is too fast,
/// and the answer is a finer clock or a coarser grid.
const FEW: usize = 16;

/// The bounds a body's fastest shapes were given.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slowed {
    /// The square of the fastest angular frequency left [1/s^2].
    pub(crate) limit2: f64,
    /// Shapes that turned faster than this [rad/s] no longer ring.
    ring: f64,
}

impl Slowed {
    /// How many times its former inertia a ringing shape of angular frequency `omega` now has. A loss that is given to
    /// a shape's motion later on has to grow by as much to take the energy at the same rate.
    pub(crate) fn inertia_of(&self, omega: f64) -> f64 {
        if omega > self.ring { 1.0 } else { (omega * omega / self.limit2).max(1.0) }
    }
}

/// What [`Body::slow_shapes_past`] found and did.
#[derive(Clone, Debug)]
pub struct SlowedShapes {
    /// The frequencies the slowed shapes had [Hz], rising. They all turn at the limit now.
    pub were_hz: Vec<f64>,
    /// How many of them, the fastest, follow their force without ringing.
    pub following: usize,
}

impl Body {
    /// Give this body's rest shapes that turn faster than `limit_hz` so much inertia that they turn at `limit_hz` (this
    /// file). Those that were above `ring_to_hz` are damped critically there; infinity lets them all ring.
    ///
    /// It comes after the body is built and before it steps or takes an air load or a loss made from its shapes.
    /// Refused then, a second time, for bounds that are not positive and in order, for a law whose stiffness grows with
    /// speed, when more than one shape in sixteen would be slowed, and by every refusal of the rest-shape solve. Where
    /// no shape is too fast nothing changes.
    pub fn slow_shapes_past(&mut self, limit_hz: f64, ring_to_hz: f64) -> Result<SlowedShapes, String> {
        let name = self.name.clone();
        if !(limit_hz > 0.0 && limit_hz.is_finite() && ring_to_hz >= limit_hz) {
            return Err(format!("{name}: shapes are slowed to a positive frequency and ring up to one that is no lower, not {limit_hz} and {ring_to_hz} Hz"));
        }
        if self.slowed.is_some() {
            return Err(format!("{name}: its fastest shapes were slowed before"));
        }
        if !self.cf.is_empty() || self.head_radiation.is_some() || self.shape_damping.is_some() {
            return Err(format!("{name}: its fastest shapes are slowed before it steps and before it takes an air load or a loss made from its shapes"));
        }
        if self.film.is_some() || self.edge.is_some() || self.pillow.is_some() {
            return Err(format!("{name}: a relaxing law stiffens with speed, so its fastest shapes are not those at rest"));
        }
        let (limit, ring) = (2.0 * PI * limit_hz, 2.0 * PI * ring_to_hz);
        let fast: Vec<(f64, Vec<f64>, usize)> = rest_modes(self, f64::INFINITY)?.modes.into_iter().filter(|m| m.0 > limit).collect();
        let were_hz: Vec<f64> = fast.iter().map(|m| m.0 / (2.0 * PI)).collect();
        let following = fast.iter().filter(|m| m.0 > ring).count();
        if fast.is_empty() {
            return Ok(SlowedShapes { were_hz, following });
        }
        if fast.len() * FEW > self.n {
            return Err(format!(
                "{name}: {} of its {} shapes turn faster than {limit_hz:.0} Hz. Only a few may be slowed, one in {FEW}: take a finer clock or a coarser grid",
                fast.len(), self.n
            ));
        }
        let (mut on, mut inertia, mut resistance) = (vec![], vec![], vec![]);
        for (omega, phi, _) in &fast {
            let whole = (omega / limit).powi(2);
            let own = 2.0 * self.loss_on(phi);
            // The rate `own` of the body's losses belongs to the former inertia, 1, of a shape with phi' M phi = 1.
            let kept = (whole - 1.0) * own;
            let critical = 2.0 * limit * whole - own;
            on.push(phi.iter().zip(&self.mass).map(|(p, m)| p * m).collect());
            inertia.push(whole - 1.0);
            resistance.push(if *omega > ring { critical.max(kept) } else { kept });
        }
        self.head_radiation = Some(Box::new(ModalAirLoad::on_shapes(on, inertia, resistance, (limit_hz, limit_hz))));
        self.slowed = Some(Slowed { limit2: limit * limit, ring });
        Ok(SlowedShapes { were_hz, following })
    }
}

#[cfg(test)]
mod tests {
    use crate::shell_radiation::{CLUSTER_OVERLAP, rest_modes};
    use crate::{Body, Drive, Edge, Instrument, Nonlinear, PlateSpec, dot, standard_gas};
    use std::f64::consts::PI;

    /// A machine's round cover of sheet steel, 1 mm thick and 0.48 m across, with a boss 6 mm thick for a bearing.
    const PITCH: f64 = 0.02;
    const RADIUS: f64 = 0.24;
    const CLOCK: f64 = 24_000.0;

    fn spec(boss_m: f64) -> impl Fn(f64) -> f64 {
        move |r| if r < 0.021 { boss_m } else { 1.0e-3 }
    }

    fn cover(boss_m: f64, lossy: bool) -> Body {
        let thickness = spec(boss_m);
        let spec = PlateSpec {
            radius: RADIUS, hole: 0.0, grid: PITCH, edge: Edge::Free, thickness: &thickness, rest_height: &|_| 0.0,
            young: 2.0e11, poisson: 0.3, density: 7800.0, tension: 0.0, bending: true, nonlinear: Nonlinear::None,
            t60: [(100.0, 2.0), (4000.0, 0.5)], support: None, muffle: None,
        };
        if lossy { Body::plate("cover", &spec) } else { Body::plate_without_surface_loss("cover", &spec) }.unwrap()
    }

    /// The frequency whose square is this share of the explicit scheme's own bound at a clock.
    fn limit_hz(share: f64, clock: f64) -> f64 {
        2.0 * clock * share.sqrt() / (2.0 * PI)
    }

    fn alone(body: Body, clock: f64) -> Instrument {
        let mut ins = Instrument::new(clock);
        ins.add(body);
        ins.validate_head_radiation().unwrap();
        ins
    }

    fn middle(body: &Body) -> usize {
        body.xy.iter().position(|p| p[0].abs() + p[1].abs() < 1e-9).unwrap()
    }

    fn set(ins: &mut Instrument, shape: &[f64]) {
        ins.bodies[0].w.copy_from_slice(shape);
        ins.bodies[0].wp.copy_from_slice(shape);
        ins.bodies[0].sync();
    }

    /// The leapfrog moves a lone shape of angular frequency omega, let go from rest, as `cos((n + 1/2) theta) / cos(theta / 2)`
    /// with `sin(theta / 2) = omega k / 2`. That is the oracle for the shapes left alone and for the slowed ones.
    #[test]
    fn a_boss_no_longer_sets_the_clock_of_its_cover_and_every_other_shape_moves_as_before() {
        let (plain, mut held) = (cover(6.0e-3, false), cover(6.0e-3, false));
        let limit = limit_hz(0.58, CLOCK);
        let slowed = held.slow_shapes_past(limit, f64::INFINITY).unwrap();
        assert!((8..=20).contains(&slowed.were_hz.len()) && slowed.following == 0, "{slowed:?}");
        assert!(slowed.were_hz.last().unwrap() > &(4.0 * limit), "the boss is far too fast: {slowed:?}");
        let clock = |body: &Body| {
            let mut ins = Instrument::new(CLOCK);
            ins.add(body.clone());
            ins.select_substeps(CLOCK, &[1, 2, 3, 4, 6, 8], 0.6).unwrap()
        };
        assert!(clock(&plain) >= 4 && clock(&held) == 1, "{} and {}", clock(&plain), clock(&held));

        let rest = rest_modes(&mut plain.clone(), f64::INFINITY).unwrap().modes;
        let kept = rest.len() - slowed.were_hz.len();
        let k = 1.0 / CLOCK;
        for which in [0, kept / 2, kept - 1, kept, rest.len() - 1] {
            let (omega, phi, _) = &rest[which];
            let turns = if which < kept { *omega } else { 2.0 * PI * limit };
            let theta = 2.0 * (0.5 * turns * k).asin();
            let mut ins = alone(held.clone(), CLOCK);
            let start: Vec<f64> = phi.iter().map(|p| 1e-6 * p).collect();
            set(&mut ins, &start);
            let through: Vec<f64> = phi.iter().zip(&plain.mass).map(|(p, m)| 1e6 * p * m).collect();
            let largest = start.iter().fold(0.0_f64, |a, p| a.max(p.abs()));
            for step in 1..=240 {
                ins.step(&mut []);
                let w = &ins.bodies[0].w;
                let part = dot(&through, w);
                let exact = ((step as f64 + 0.5) * theta).cos() / (0.5 * theta).cos();
                assert!((part - exact).abs() < 1e-8, "shape {which}, step {step}: {part} against {exact}");
                let astray = w.iter().zip(&start).map(|(w, s)| (w - part * s).abs()).fold(0.0_f64, f64::max);
                assert!(astray < 1e-8 * largest, "shape {which}, step {step}: another shape moves by {}", astray / largest);
            }
        }
        // Left as it was, the cover flies apart at this clock.
        let mut ins = alone(plain, CLOCK);
        let boss = middle(&ins.bodies[0]);
        ins.bodies[0].w[boss] = 1e-6;
        for _ in 0..15 { ins.step(&mut []); }
        assert!(!(ins.bodies[0].w[boss].abs() < 1.0));
    }

    /// Eight times as fine a clock, with the boss as it is, is the reference for a push on the boss itself.
    #[test]
    fn a_push_on_the_boss_moves_the_cover_as_on_a_much_finer_clock() {
        let pushed = |held: bool, length_s: f64| {
            let mut body = cover(6.0e-3, false);
            let clock = if held { CLOCK } else { 8.0 * CLOCK };
            if held {
                let slowed = body.slow_shapes_past(limit_hz(0.58, clock), 0.5 * clock).unwrap();
                assert!(slowed.following >= 3 && slowed.following < slowed.were_hz.len(), "{slowed:?}");
            }
            let node = middle(&body);
            let mut ins = alone(body, clock);
            ins.drives.push(Drive { body: 0, node, knots: vec![(0.0, 0.0), (0.5 * length_s, 10.0), (length_s, 0.0)] });
            for _ in 0..(4e-3 * clock).round() as usize { ins.step(&mut []); }
            ins.bodies[0].w.clone()
        };
        for (length_s, allowed) in [(2e-3, 0.002), (5e-4, 0.012)] {
            let (fine, held) = (pushed(false, length_s), pushed(true, length_s));
            let largest = fine.iter().fold(0.0_f64, |a, w| a.max(w.abs()));
            let off = fine.iter().zip(&held).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(largest > 1e-5 && off < allowed * largest, "a push of {length_s} s: off by {} of {largest} m", off / largest);
        }
    }

    #[test]
    fn what_the_followers_lose_is_counted_and_a_slowed_shape_falls_as_fast_as_it_did() {
        let limit = limit_hz(0.58, CLOCK);
        let mut held = cover(6.0e-3, false);
        held.slow_shapes_past(limit, 0.5 * CLOCK).unwrap();
        let boss = middle(&held);
        let mut ins = alone(held, CLOCK);
        let mut start = vec![0.0; ins.bodies[0].n];
        start[boss] = 1e-5;
        set(&mut ins, &start);
        let k = 1.0 / CLOCK;
        let first = ins.bodies[0].discrete_energy(k);
        for _ in 0..480 {
            ins.step(&mut []);
            let (stored, lost) = (ins.bodies[0].discrete_energy(k), ins.bodies[0].head_radiated_j());
            assert!(((stored + lost) / first - 1.0).abs() < 1e-10, "{stored} J and {lost} J of {first} J");
        }
        assert!(ins.bodies[0].head_radiated_j() > 0.5 * first, "most of a blow on the boss went into shapes that cannot ring");

        let (plain, mut held) = (cover(6.0e-3, true), cover(6.0e-3, true));
        let slowed = held.slow_shapes_past(limit, 0.5 * CLOCK).unwrap();
        let rest = rest_modes(&mut plain.clone(), f64::INFINITY).unwrap().modes;
        let ringing = rest.len() - slowed.following - 1;
        let (omega, phi, _) = &rest[ringing];
        assert!(*omega > 1.5 * 2.0 * PI * limit, "a shape that was slowed by much");
        let rate = plain.loss_on(phi);
        let mut ins = alone(held, CLOCK);
        set(&mut ins, &phi.iter().map(|p| 1e-6 * p).collect::<Vec<f64>>());
        let turn = 1.0 - 0.5 * (2.0 * PI * limit * k).powi(2);
        let size = |body: &Body| {
            let part = |w: &[f64]| phi.iter().zip(&plain.mass).zip(w).map(|((p, m), w)| p * m * w).sum::<f64>();
            let (now, before) = (part(&body.w), part(&body.wp));
            (now * now + before * before - 2.0 * turn * now * before).sqrt()
        };
        ins.step(&mut []);
        let before = size(&ins.bodies[0]);
        let steps = (0.5 / (rate * k)) as usize;
        for _ in 0..steps { ins.step(&mut []); }
        let fell = (before / size(&ins.bodies[0])).ln() / (steps as f64 * k);
        assert!((fell / rate - 1.0).abs() < 0.03, "falls at {fell} 1/s, before it was slowed at {rate}");
    }

    /// The sound a slowed shape sends out takes its energy at the rate it took before.
    #[test]
    fn a_loss_by_radiation_grows_with_the_inertia_of_the_shape_it_is_on() {
        let gas = standard_gas();
        let limit = limit_hz(0.58, CLOCK);
        let rates = |hold: bool| {
            let mut body = cover(6.0e-3, true);
            if hold { body.slow_shapes_past(limit, 0.5 * CLOCK).unwrap(); }
            body.attach_shell_radiation(&gas, RADIUS, 1000.0, 2000.0, CLUSTER_OVERLAP).unwrap();
            body.extend_shell_radiation(&gas, RADIUS, 1000.0).unwrap();
            let loss = body.shape_damping.unwrap();
            (loss.two_sigma, loss.rate_bound)
        };
        let ((plain, bound), (held, held_bound)) = (rates(false), rates(true));
        assert!((held_bound / bound - 1.0).abs() < 1e-6, "the inertia grew as the force did: {held_bound} and {bound} 1/s");
        assert_eq!(plain.len(), held.len());
        let mut body = cover(6.0e-3, true);
        let slowed = body.slow_shapes_past(limit, 0.5 * CLOCK).unwrap();
        let (fast, all) = (slowed.were_hz.len(), plain.len());
        assert!(plain[..all - fast].iter().zip(&held).all(|(a, b)| (a - b).abs() <= 1e-9 * a), "the shapes left alone lose as before");
        for (i, hz) in slowed.were_hz.iter().enumerate() {
            let at = all - fast + i;
            let grown = if *hz > 0.5 * CLOCK { 1.0 } else { (hz / limit).powi(2) };
            assert!((held[at] / plain[at] / grown - 1.0).abs() < 1e-6, "{hz} Hz: {} against {grown}", held[at] / plain[at]);
        }
        let reached = body.attach_shell_radiation(&gas, RADIUS, 7000.0, 7000.0, CLUSTER_OVERLAP).unwrap_err();
        assert!(reached.contains("were slowed"), "{reached}");
        assert!(body.attach_shell_radiation(&gas, RADIUS, 1000.0, 2000.0, CLUSTER_OVERLAP).is_ok());
        assert!(body.attach_shell_radiation(&gas, RADIUS, 1000.0, 2000.0, CLUSTER_OVERLAP).is_err(), "a second time");
    }

    #[test]
    fn more_than_a_few_shapes_or_a_body_in_use_is_refused() {
        let mut body = cover(6.0e-3, false);
        for (limit, ring) in [(0.0, 1.0), (f64::NAN, 1e4), (5000.0, 4000.0), (5000.0, f64::NAN), (f64::INFINITY, f64::INFINITY)] {
            assert!(body.slow_shapes_past(limit, ring).is_err(), "{limit} {ring}");
        }
        assert!(body.slow_shapes_past(3000.0, 12_000.0).unwrap_err().contains("one in 16"));
        // Every refusal and a clock with room to spare leave the cover as it was.
        assert!(body.slow_shapes_past(40_000.0, 50_000.0).unwrap().were_hz.is_empty());
        assert!(body.head_radiation.is_none() && body.slowed.is_none());
        body.slow_shapes_past(6000.0, 12_000.0).unwrap();
        assert!(body.slow_shapes_past(6000.0, 12_000.0).unwrap_err().contains("before"));
        let mut lossy = cover(6.0e-3, true);
        lossy.attach_shell_radiation(&standard_gas(), RADIUS, 1000.0, 2000.0, CLUSTER_OVERLAP).unwrap();
        assert!(lossy.slow_shapes_past(6000.0, 12_000.0).is_err());
        let mut ins = alone(cover(6.0e-3, false), 8.0 * CLOCK);
        ins.step(&mut []);
        assert!(ins.bodies[0].slow_shapes_past(6000.0, 12_000.0).is_err());
    }
}
