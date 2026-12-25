//! Gas that sways sideways through an opening as wide as its vessel.
//!
//! The spinning waves in an aircraft engine's inlet, the gas sloshing in an
//! open tank or a wide stack, the mouth of a horn and a membrane over an open
//! tube are one case: standing waves of the enclosed gas whose pressure changes
//! sign across the opening. Such a wave moves no net volume, so a vent that is
//! one air plug ([`crate::Port`]) does not feel it, and the rigid wall that the
//! enclosed waves are expanded in would stay shut for it. The wave would then
//! ring as if a lid closed the vessel, and none of it would leave.
//!
//! Here the opening also moves in shapes: `y f(r) cos(m theta)` and its partner
//! with the sine, where `f = J_m(alpha r / a) / J_m(alpha)` and `J_m'(alpha) = 0`
//! is a sideways shape of the opening itself, one at the rim. `y` is the outward
//! displacement there [m]. Every kept wave `j` of the same order takes the volume
//! `G_j y` and pushes back with `G_j p_j`, `G_j = int psi_j f cos dS` [m^2].
//! The waves above the kept band answer such slow motion as a mass:
//!
//! ```text
//! m_in = rho S - sum_j kappa_j G_j^2 / omega_j^2,
//! ```
//!
//! where `rho S` is what the whole enclosed gas opposes to the shape when it
//! moves slowly ([`Grip::still`]).
//!
//! The outside gas loads each shape with one passive circuit: a mass, and in
//! series with it a second mass beside a resistance that begins with a spring,
//!
//! ```text
//! Z / (rho c A) = s m0 + 1 / (1/(s m1) + 1/(r + 1/(s e))),   s = i omega a / c,
//! ```
//!
//! `A = int f^2 cos^2 dS`. Well below the shape's cut-on it is all mass and the
//! wave stays inside; above, the opening lets it go. The four numbers per shape
//! are computed: least squares on a boundary-element solve of a thin-walled can,
//! open at one end and 1.6 radii deep, from a third of the cut-on to one and a
//! half times it ([`LOADS`]). For the first shape a can of three radii changes
//! that solve by less than two parts in a hundred.
//!
//! The circuit is stepped implicitly with the opening's own mass, so it brings
//! no limit on the step, and it can only take energy.
//!
//! No claim: a flange or a floor near the opening, a flow through it, the
//! pressure that one shape makes on another outside, waves whose shape is not
//! in the table (refused).

use crate::cylinder::bessel_jprime_zeros;
use crate::radiation::bessel_j;
use crate::{GasState, Instrument, microphone_delay_taps};
use fs_math::det;
use fs_math::quadrature::gauss_legendre;
use std::f64::consts::PI;

/// Order, number and the load `[m0, m1, r, e]` of every shape with a cut-on
/// below `omega a / c` = 10. Largest error of a fit against its boundary solve:
/// 6 to 12 % of the impedance for the shapes that cut on below 7.6, except 20 %
/// and 17 % for the two rings of order 0, and up to 36 % for the last six.
const LOADS: [(usize, usize, [f64; 4]); 16] = [
    (0, 1, [0.0100, 0.2290, 0.9132, 0.2545]),
    (0, 2, [0.0470, 0.0906, 0.2991, 0.1714]),
    (1, 1, [0.0100, 0.2929, 1.0537, 0.4449]),
    (1, 2, [0.0236, 0.1458, 0.5528, 0.1881]),
    (1, 3, [0.0470, 0.0697, 0.2385, 0.1515]),
    (2, 1, [0.0100, 0.1922, 0.7117, 0.2639]),
    (2, 2, [0.0341, 0.1053, 0.4019, 0.1642]),
    (2, 3, [0.0458, 0.0551, 0.1934, 0.1392]),
    (3, 1, [0.0260, 0.1294, 0.4570, 0.2293]),
    (3, 2, [0.0428, 0.0775, 0.2808, 0.1537]),
    (4, 1, [0.0328, 0.0957, 0.3343, 0.2078]),
    (4, 2, [0.0422, 0.0634, 0.2374, 0.1401]),
    (5, 1, [0.0358, 0.0747, 0.2609, 0.1920]),
    (6, 1, [0.0372, 0.0604, 0.2124, 0.1798]),
    (7, 1, [0.0360, 0.0517, 0.1909, 0.1653]),
    (8, 1, [0.0356, 0.0444, 0.1691, 0.1555]),
];

/// Radial and angular points of the integral over the opening that a receiver hears.
const RINGS: usize = 12;
const SPOKES: usize = 48;

/// A circular opening across the axis z.
#[derive(Clone, Copy, Debug)]
pub struct Mouth {
    pub radius: f64,
    pub center: [f64; 3],
    /// 1 if the outside lies along +z, -1 if along -z.
    pub facing: f64,
}

/// One sideways shape of a circular opening, without its angle.
#[derive(Clone, Copy, Debug)]
pub struct MouthShape {
    pub order: usize,
    /// Counted from one along the order's positive zeros.
    pub nth: usize,
    pub alpha: f64,
    load: [f64; 4],
}

impl MouthShape {
    /// The slowest shape of an order and all others that cut on up to `ka`.
    ///
    /// # Errors
    /// Refuses a shape whose outside load is not tabulated.
    pub fn below(order: usize, ka: f64) -> Result<Vec<MouthShape>, String> {
        let ka = ka * (1.0 + 1e-9);
        bessel_jprime_zeros(order, ka.max(order as f64 + 4.0))
            .into_iter()
            .enumerate()
            .filter(|&(i, alpha)| i == 0 || alpha <= ka)
            .map(|(i, alpha)| {
                let nth = i + 1;
                let load = LOADS.iter().find(|l| (l.0, l.1) == (order, nth)).map(|l| l.2).ok_or_else(|| {
                    format!("opening waves: no outside load is tabulated for shape {nth} of order {order}; keep fewer waves of the enclosed gas")
                })?;
                Ok(MouthShape { order, nth, alpha, load })
            })
            .collect()
    }

    /// The shape at `rho` radii from the axis; one at the rim.
    #[must_use]
    pub fn at(&self, rho: f64) -> f64 {
        bessel_j(self.order, self.alpha * rho) / bessel_j(self.order, self.alpha)
    }

    /// Integral over the angle of `cos^2`, or of one for order 0.
    fn turn(&self) -> f64 {
        if self.order == 0 { 2.0 * PI } else { PI }
    }

    /// `int f^2 cos^2 dS` over the square of the opening's radius.
    #[must_use]
    pub fn area(&self) -> f64 {
        0.5 * self.turn() * (1.0 - (self.order as f64 / self.alpha).powi(2))
    }

    /// `int g(r) f(r) cos^2(m theta) dS` [m^2] over an opening of this radius [m].
    pub fn over(&self, radius: f64, mut g: impl FnMut(f64) -> f64) -> f64 {
        let (x, w) = gauss_legendre(24);
        let sum: f64 = x
            .iter()
            .zip(&w)
            .map(|(&x, &w)| {
                let rho = 0.5 * (x + 1.0);
                0.5 * w * rho * self.at(rho) * g(rho * radius)
            })
            .sum();
        self.turn() * radius * radius * sum
    }
}

/// What the enclosed gas does on one shape of the opening.
#[derive(Clone, Debug)]
pub struct Grip {
    pub shape: MouthShape,
    /// Which of the two partners: `sin(m theta)` instead of `cos(m theta)`.
    pub sine: bool,
    /// `int psi_j f cos dS` [m^2] of every kept wave, in the solver's order.
    pub waves: Vec<f64>,
    /// `S` [m^3]: the mass that all of the enclosed gas opposes to a slow motion
    /// of the shape, over the gas density.
    pub still: f64,
}

/// One shape in motion. Pairs are the value now and one step before.
#[derive(Clone, Debug)]
struct Sway {
    grip: Grip,
    /// Own mass, the outside load's second mass [1/kg], its resistance [N s/m] and spring [N/m].
    inverse_mass: f64,
    inverse_through: f64,
    resistance: f64,
    spring: f64,
    /// Displacement [m] and its parts through the second mass and through the resistance.
    y: [f64; 2],
    through: [f64; 2],
    arm: [f64; 2],
    /// At the last step's time [m/s^2, m/s].
    acceleration: f64,
    velocity: f64,
    radiated_j: f64,
}

impl Sway {
    /// One leapfrog step under the inside push [N], with the load solved at the same time.
    fn advance(&mut self, push: f64, k: f64) {
        let kk = k * k;
        let (r, s) = (0.5 * self.resistance / k, 0.5 * self.spring);
        let kept = (r - s) / (r + s) * self.arm[1];
        let free = 2.0 * self.y[0] - self.y[1] + kk * self.inverse_mass * push;
        let coast = 2.0 * self.through[0] - self.through[1];
        let load = (free - coast - kept) / (kk * (self.inverse_mass + self.inverse_through) + 1.0 / (r + s));
        let through = coast + kk * self.inverse_through * load;
        let arm = kept + load / (r + s);
        let next = through + arm;
        self.radiated_j += self.resistance * (arm - self.arm[1]).powi(2) / (4.0 * k);
        self.acceleration = (next - 2.0 * self.y[0] + self.y[1]) / kk;
        self.velocity = (next - self.y[1]) / (2.0 * k);
        self.y = [next, self.y[0]];
        self.through = [through, self.through[0]];
        self.arm = [arm, self.arm[0]];
    }

    /// Energy in the two masses and the spring [J].
    fn stored_j(&self, k: f64) -> f64 {
        0.5 * ((self.y[0] - self.y[1]) / k).powi(2) / self.inverse_mass
            + 0.5 * ((self.through[0] - self.through[1]) / k).powi(2) / self.inverse_through
            + 0.25 * self.spring * (self.arm[0].powi(2) + self.arm[1].powi(2))
    }
}

/// The sideways shapes of one opening and the set of enclosed waves behind it.
#[derive(Clone, Debug)]
pub struct OpeningWaves {
    air: usize,
    mouth: Mouth,
    sways: Vec<Sway>,
}

/// What one receiver hears of one shape: weights from `first` steps on, for the
/// shape's acceleration and, if the receiver has a direction, its velocity.
#[derive(Clone, Debug)]
pub(crate) struct SwayTaps {
    pub(crate) set: usize,
    pub(crate) sway: usize,
    pub(crate) first: usize,
    pub(crate) push: Vec<f64>,
    pub(crate) flow: Vec<f64>,
}

impl OpeningWaves {
    /// The set of enclosed waves it belongs to.
    pub(crate) fn air(&self) -> usize {
        self.air
    }

    /// Adds the volume that every kept wave takes [m^3].
    pub(crate) fn drive(&self, volumes: &mut [f64]) {
        for sway in &self.sways {
            for (v, g) in volumes.iter_mut().zip(&sway.grip.waves) {
                *v += g * sway.y[0];
            }
        }
    }

    /// One step under the waves' pressures [Pa].
    pub(crate) fn advance(&mut self, pressures: &[f64], k: f64) {
        for sway in &mut self.sways {
            let push = sway.grip.waves.iter().zip(pressures).map(|(g, p)| g * p).sum();
            sway.advance(push, k);
        }
    }

    /// `G_k G_l / m` summed over the shapes [m^4/kg], for the stability bound.
    pub(crate) fn quickening(&self, k: usize, l: usize) -> f64 {
        self.sways.iter().map(|s| s.grip.waves[k] * s.grip.waves[l] * s.inverse_mass).sum()
    }

    /// Acceleration and velocity of a shape at the last step's time.
    pub(crate) fn motion(&self, sway: usize) -> (f64, f64) {
        (self.sways[sway].acceleration, self.sways[sway].velocity)
    }

    /// Everything the opening remembers, out or in (`suspended`).
    pub(crate) fn pass_on(&mut self, c: &mut crate::suspended::Carry) -> Result<(), String> {
        c.same("shapes of an opening", self.sways.len())?;
        for s in &mut self.sways {
            for x in s.y.iter_mut().chain(&mut s.through).chain(&mut s.arm).chain([&mut s.radiated_j]) {
                c.real(x)?;
            }
        }
        Ok(())
    }

    /// The paths from every shape to a receiver: Rayleigh's integral over the
    /// opening, as for a vent. A receiver on the vessel's side hears nothing.
    pub(crate) fn heard(
        &self,
        set: usize,
        (at, front, alpha): ([f64; 3], [f64; 3], f64),
        gas: &GasState,
        rate: f64,
    ) -> Vec<SwayTaps> {
        if (at[2] - self.mouth.center[2]) * self.mouth.facing <= 0.0 {
            return vec![];
        }
        let (x, w) = gauss_legendre(RINGS);
        let mut points = Vec::with_capacity(RINGS * SPOKES);
        for (&x, &w) in x.iter().zip(&w) {
            let rho = 0.5 * (x + 1.0);
            let patch = 0.5 * w * rho * self.mouth.radius.powi(2) * 2.0 * PI / SPOKES as f64;
            for spoke in 0..SPOKES {
                let angle = 2.0 * PI * spoke as f64 / SPOKES as f64;
                let (r, c) = (rho * self.mouth.radius, self.mouth.center);
                let d = [at[0] - c[0] - r * det::cos(angle), at[1] - c[1] - r * det::sin(angle), at[2] - c[2]];
                let far = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let toward = (0..3).map(|j| front[j] * d[j] / far).sum::<f64>();
                let (step, weights) = microphone_delay_taps(far / gas.sound_speed * rate);
                points.push((rho, angle, gas.density * patch / (2.0 * PI * far), far, toward, step, weights));
            }
        }
        let first = points.iter().map(|p| p.5).min().unwrap_or(0);
        let last = points.iter().map(|p| p.5 + 4).max().unwrap_or(0);
        let away = 1.0 - alpha;
        self.sways
            .iter()
            .enumerate()
            .map(|(sway, s)| {
                let shape = s.grip.shape;
                let mut taps = SwayTaps {
                    set,
                    sway,
                    first,
                    push: vec![0.0; last - first],
                    flow: vec![0.0; if away == 0.0 { 0 } else { last - first }],
                };
                for &(rho, angle, gain, far, toward, step, weights) in &points {
                    let turned = shape.order as f64 * angle;
                    let gain = gain * shape.at(rho) * if s.grip.sine { det::sin(turned) } else { det::cos(turned) };
                    for (i, weight) in weights.into_iter().enumerate() {
                        taps.push[step - first + i] += gain * weight * (alpha - away * toward);
                        if away != 0.0 {
                            taps.flow[step - first + i] -= gain * weight * away * gas.sound_speed * toward / far;
                        }
                    }
                }
                taps
            })
            .collect()
    }
}

impl Instrument {
    /// Free an opening for the sideways motion of the gas behind it. `air` is
    /// the set of enclosed waves (the index that [`crate::pressure_basis::PressureBasis::attach`]
    /// returned) and `grips` what they do on each shape. Shapes that no kept
    /// wave moves should be left out: nothing would ever drive them.
    ///
    /// # Errors
    /// Refuses a started instrument, a missing set of waves or one that has an
    /// opening already, and grips that would leave the gas in the opening
    /// without a positive mass.
    pub fn attach_opening_waves(&mut self, air: usize, mouth: Mouth, grips: Vec<Grip>) -> Result<(), String> {
        let refuse = |what: &str| Err(format!("opening waves: {what}"));
        if self.step_index != 0 {
            return refuse("attach them before the first step");
        }
        let Some(waves) = self.air_modes.get(air) else {
            return refuse("no such set of enclosed waves");
        };
        if self.opening_waves.iter().any(|o| o.air == air) {
            return refuse("this gas has its opening already");
        }
        if !(mouth.radius.is_finite() && mouth.radius > 0.0 && mouth.facing.abs() == 1.0 && mouth.center.iter().all(|x| x.is_finite())) {
            return refuse("need a finite place, a positive radius and a facing of 1 or -1");
        }
        let (rho, c, a) = (self.gas.density, self.gas.sound_speed, mouth.radius);
        let mut sways = Vec::with_capacity(grips.len());
        for grip in grips {
            if grip.waves.len() != waves.kappa.len() || !grip.waves.iter().all(|g| g.is_finite()) || !(grip.still.is_finite() && grip.still > 0.0) {
                return refuse("need one finite grip per kept wave and a positive slow mass");
            }
            let [own, through, resistance, arm] = grip.shape.load;
            let area = grip.shape.area() * a * a;
            // At its own frequency a kept wave has exactly the clock's `wt2`.
            let kept: f64 = grip.waves.iter().zip(&waves.kappa).zip(&waves.wt2).map(|((g, kappa), wt2)| kappa * g * g / wt2).sum();
            let inside = rho * grip.still - kept;
            if inside < -1e-3 * rho * grip.still {
                return refuse("the kept waves weigh more on a shape than all of the gas does");
            }
            sways.push(Sway {
                grip,
                inverse_mass: 1.0 / (inside.max(0.0) + own * rho * area * a),
                inverse_through: 1.0 / (through * rho * area * a),
                resistance: resistance * rho * c * area,
                spring: rho * c * c * area / (a * arm),
                y: [0.0; 2],
                through: [0.0; 2],
                arm: [0.0; 2],
                acceleration: 0.0,
                velocity: 0.0,
                radiated_j: 0.0,
            });
        }
        self.opening_waves.push(OpeningWaves { air, mouth, sways });
        self.prepared = false;
        Ok(())
    }

    /// How many sideways shapes the openings move in, both partners counted.
    #[must_use]
    pub fn opening_shapes(&self) -> usize {
        self.opening_waves.iter().map(|o| o.sways.len()).sum()
    }

    /// Energy that has left through the openings' sideways motion [J].
    #[must_use]
    pub fn opening_radiated_j(&self) -> f64 {
        self.opening_waves.iter().flat_map(|o| &o.sways).map(|s| s.radiated_j).sum()
    }

    /// Energy held by the gas in and before the openings, beyond what the
    /// enclosed waves hold [J].
    #[must_use]
    pub fn opening_stored_j(&self) -> f64 {
        let k = 1.0 / self.rate;
        self.opening_waves.iter().flat_map(|o| &o.sways).map(|s| s.stored_j(k)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cylinder::Cylinder;
    use crate::{Cavity, Port, standard_gas};

    const RATE: f64 = 48_000.0;

    /// A duct closed at one end and open at the other, with nothing in it that moves but the gas.
    fn duct(radius: f64, depth: f64, top: f64, loss: bool) -> Instrument {
        let mut ins = Instrument::new(RATE);
        let mut port = Port::new(radius * (1.0 - 1e-12), 0.0, [0.0, 0.0, -depth], -1.0);
        port.exterior_end_correction = 0.6133 * radius;
        port.length = port.interior_end_correction + port.exterior_end_correction;
        ins.cavities.push(Cavity { heads: vec![], volume: PI * radius * radius * depth, port: Some(port) });
        Cylinder { radius, depth }.attach(&mut ins, 0, top, loss).unwrap();
        ins
    }

    fn sway(ins: &mut Instrument, order: usize, nth: usize, sine: bool) -> &mut Sway {
        ins.opening_waves[0]
            .sways
            .iter_mut()
            .find(|s| (s.grip.shape.order, s.grip.shape.nth, s.grip.sine) == (order, nth, sine))
            .unwrap()
    }

    /// An engine inlet: a spinning wave in a duct 0.6 m wide and 0.5 m deep.
    ///
    /// Oracle: gas in a hard duct opposes a shape of order m at its open end
    /// with `i w rho A coth(q L) / q`, `q^2 = (alpha/a)^2 - (w/c)^2`, whatever
    /// waves it is expanded in. A knock on the opening then accelerates it by
    /// `i w / (Z_in + Z_out)` at every frequency, below the cut-on at 556 Hz
    /// and above it. (Nothing pulls back gas that sways as an incompressible
    /// flow, so the knock leaves a drift, and only the acceleration dies out.)
    /// Both partners a quarter turn apart make the wave spin.
    #[test]
    fn a_spinning_wave_leaves_a_duct_as_the_ducts_impedance_says() {
        let (radius, depth, knock) = (0.3, 0.5, 1e-6);
        let gas = standard_gas();
        let k = 1.0 / RATE;
        let worst = |top: f64| -> f64 {
            let mut ins = duct(radius, depth, top, false);
            let frequencies = [300.0, 450.0, 540.0, 610.0, 640.0, 760.0];
            sway(&mut ins, 2, 1, false).advance(knock / k, k);
            let mut sums = [[0.0f64; 2]; 6];
            for n in 0..40_000 {
                let a = sway(&mut ins, 2, 1, false).acceleration;
                for (sum, f) in sums.iter_mut().zip(frequencies) {
                    let turn = 2.0 * PI * f * n as f64 * k;
                    sum[0] += k * a * turn.cos();
                    sum[1] -= k * a * turn.sin();
                }
                ins.step(&mut []);
            }
            let plane = ins.cavities[0].port.as_ref().unwrap();
            assert!(plane.x == 0.0 && plane.u == 0.0, "a sideways wave must not move the plug");
            assert_eq!(sway(&mut ins, 2, 1, true).y, [0.0; 2], "the partner must stay at rest");
            let shape = MouthShape::below(2, 1.0).unwrap()[0];
            let [m0, m1, r, e] = shape.load;
            let area = shape.area() * radius * radius;
            let mut worst = 0.0f64;
            for (sum, f) in sums.iter().zip(frequencies) {
                let w = 2.0 * PI * f;
                let s = w * radius / gas.sound_speed;
                let q2 = (shape.alpha / radius).powi(2) - (w / gas.sound_speed).powi(2);
                let q = q2.abs().sqrt();
                let slow = if q2 > 0.0 { 1.0 / ((q * depth).tanh() * q) } else { -1.0 / ((q * depth).tan() * q) };
                // 1/(i s m1) + 1/(r - i/(s e)) = g + i b
                let size = r * r + 1.0 / (s * e).powi(2);
                let (g, b) = (r / size, 1.0 / (s * e) / size - 1.0 / (s * m1));
                let scale = gas.density * gas.sound_speed * area;
                let resistance = scale * g / (g * g + b * b);
                let reactance = scale * (s * m0 - b / (g * g + b * b)) + w * gas.density * area * slow;
                // knock i w / (resistance + i reactance)
                let size = (resistance * resistance + reactance * reactance) / (knock * w);
                let exact = [reactance / size, resistance / size];
                let miss = (sum[0] - exact[0]).hypot(sum[1] - exact[1]) / exact[0].hypot(exact[1]);
                worst = worst.max(miss);
            }
            worst
        };
        let (narrow, wide) = (worst(1000.0), worst(1500.0));
        assert!(wide < 0.03, "{wide}");
        assert!(wide < 0.3 * narrow, "more waves must come closer: {wide} against {narrow}");
    }

    /// What the enclosed waves and the opening lose is what has been radiated.
    #[test]
    fn what_leaves_is_what_the_gas_loses() {
        let mut ins = duct(0.08, 0.15, 4_000.0, false);
        let k = 1.0 / RATE;
        // Squeezed gas at rest, in every wave that moves no net volume.
        let air = &mut ins.air_modes[0];
        for j in 0..air.kappa.len() {
            if air.ports[0].1[j].abs() < 1e-9 {
                air.x[j] = 1e-9 * (1.0 + (j % 3) as f64);
                air.xp[j] = air.x[j];
            }
        }
        // Leapfrog energy between two steps, with the waves' springs taken across them.
        let energy = |ins: &Instrument, before: &[f64], after: &[f64]| -> f64 {
            let air = &ins.air_modes[0];
            let waves: f64 = (0..air.kappa.len())
                .map(|j| {
                    let v = (air.x[j] - air.xp[j]) / k;
                    0.5 * air.kappa[j] * (v * v / air.wt2[j] + (after[j] - air.x[j]) * (before[j] - air.xp[j]))
                })
                .sum();
            waves + ins.opening_stored_j()
        };
        let volumes = |ins: &Instrument| {
            let mut v = vec![0.0; ins.air_modes[0].kappa.len()];
            ins.opening_waves[0].drive(&mut v);
            v
        };
        let mut before = vec![0.0; ins.air_modes[0].kappa.len()];
        let mut after = volumes(&ins);
        let start = energy(&ins, &before, &after) + ins.opening_radiated_j();
        let mut left = start;
        for step in 0..9_600 {
            ins.step(&mut []);
            before = after;
            after = volumes(&ins);
            left = energy(&ins, &before, &after);
            let total = left + ins.opening_radiated_j();
            assert!((total / start - 1.0).abs() < 1e-9, "step {step}: {total} J of {start}");
        }
        assert!(left > 0.0 && left < 1e-3 * start, "{left} J of {start} are still there");
    }

    /// Oracle: `int J_m(alpha r) J_m(beta r) r dr = beta J_m(alpha) J_m'(beta) / (alpha^2 - beta^2)`
    /// gives the far field of a swaying opening, `beta = k a sin(angle)`.
    #[test]
    fn a_swaying_opening_is_heard_beside_its_axis() {
        let gas = standard_gas();
        let mut ins = duct(0.08, 0.15, 4_000.0, false);
        let shape = sway(&mut ins, 1, 1, false).grip.shape;
        let place = ins.opening_waves[0].sways.iter().position(|s| (s.grip.shape.order, s.grip.shape.nth, s.grip.sine) == (1, 1, false)).unwrap();
        let (hz, far) = (3000.0, 40.0);
        let heard = |angle: f64, height: f64| {
            let at = [far * angle.sin(), 0.0, -0.15 - height * far * angle.cos()];
            let taps = ins.opening_waves[0].heard(0, (at, [0.0, 0.0, 1.0], 1.0), &gas, RATE);
            taps.get(place).map_or(0.0, |t| {
                assert!(t.flow.is_empty());
                let sum = |g: fn(f64) -> f64| t.push.iter().enumerate().map(|(i, w)| w * g(2.0 * PI * hz * i as f64 / RATE)).sum::<f64>();
                sum(f64::cos).hypot(sum(f64::sin))
            })
        };
        let peak = heard(0.9, 1.0);
        for angle in [0.3, 0.9, 1.4] {
            let beta = 2.0 * PI * hz / gas.sound_speed * 0.08 * f64::sin(angle);
            let slope = 0.5 * (bessel_j(0, beta) - bessel_j(2, beta));
            let integral = 2.0 * PI * 0.08 * 0.08 * beta * slope / (shape.alpha.powi(2) - beta * beta);
            let exact = gas.density * integral.abs() / (2.0 * PI * far);
            assert!((heard(angle, 1.0) / exact - 1.0).abs() < 0.03, "{angle}: {} against {exact}", heard(angle, 1.0));
        }
        assert!(heard(0.0, 1.0) < 1e-6 * peak, "nothing on the axis");
        assert_eq!(heard(0.9, -1.0), 0.0, "nothing behind the opening");
    }

    /// The circuit against the boundary solve it was fitted to, first shape,
    /// thin can of 1.6 radii: mass over `rho A a` and resistance over `rho c A`.
    #[test]
    fn the_first_shapes_load_is_the_boundary_solves() {
        let [m0, m1, r, e] = MouthShape::below(1, 1.0).unwrap()[0].load;
        for (ka, mass, loss) in [(0.79f64, 0.325, 0.011), (1.64, 0.352, 0.126), (2.22, 0.353, 0.325), (2.79, 0.313, 0.682)] {
            let size = r * r + 1.0 / (ka * e).powi(2);
            let (g, b) = (r / size, 1.0 / (ka * e) / size - 1.0 / (ka * m1));
            let (got_loss, got_mass) = (g / (g * g + b * b), m0 - b / (g * g + b * b) / ka);
            let miss = (got_loss - loss).hypot(ka * (got_mass - mass)) / loss.hypot(ka * mass);
            assert!(miss < 0.11, "ka {ka}: {got_mass} {got_loss} against {mass} {loss}");
        }
    }

    #[test]
    fn what_cannot_be_right_is_refused() {
        let shape = MouthShape::below(1, 1.0).unwrap()[0];
        let mouth = Mouth { radius: 0.08, center: [0.0, 0.0, -0.15], facing: -1.0 };
        let mut ins = duct(0.08, 0.15, 4_000.0, true);
        let waves = ins.air_modes[0].kappa.len();
        let grip = |waves: Vec<f64>| Grip { shape, sine: false, waves, still: 1e-6 };
        assert!(ins.attach_opening_waves(0, mouth, vec![]).unwrap_err().contains("already"));
        assert!(ins.attach_opening_waves(1, mouth, vec![]).unwrap_err().contains("no such set"));
        ins.opening_waves.clear();
        assert!(ins.attach_opening_waves(0, mouth, vec![grip(vec![0.0; waves + 1])]).unwrap_err().contains("one finite grip"));
        assert!(ins.attach_opening_waves(0, mouth, vec![grip(vec![1.0; waves])]).unwrap_err().contains("weigh more"));
        assert!(ins.attach_opening_waves(0, Mouth { facing: 0.0, ..mouth }, vec![]).unwrap_err().contains("facing"));
        // A band that asks for shapes beyond the table.
        assert!(Cylinder { radius: 0.3, depth: 0.5 }.modes(343.0, 2_200.0).is_ok());
        let mut wide = Instrument::new(RATE);
        let mut port = Port::new(0.3 * (1.0 - 1e-12), 0.0, [0.0, 0.0, -0.5], -1.0);
        port.exterior_end_correction = 0.18;
        port.length = port.interior_end_correction + port.exterior_end_correction;
        wide.cavities.push(Cavity { heads: vec![], volume: PI * 0.3 * 0.3 * 0.5, port: Some(port) });
        assert!(Cylinder { radius: 0.3, depth: 0.5 }.attach(&mut wide, 0, 2_200.0, false).unwrap_err().contains("tabulated"));
        ins.step(&mut []);
        assert!(ins.attach_opening_waves(0, mouth, vec![]).unwrap_err().contains("before the first step"));
    }
}
