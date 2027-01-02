//! Staggered Webster line with pressure at nodes and volume flow on edges.
//! The local gas and clipped geometry determine every compliance and mass.
use crate::Voicing;
use crate::bell::Bell;
use crate::mutual::Exterior;
use crate::profile::{Gas, HOLES, Hole, Profile};
use crate::reed::quadratic;
use fs_biomech::airway::BuccalReservoir;
use std::f64::consts::{PI, TAU};
mod cheeks;
#[cfg(not(target_arch = "wasm32"))]
mod sleeve;
// Same disk law as the branched duct. Here the full lift is known,
// including travel beyond the equal-area opening.
#[path = "../../fs-duct/src/covered_vent.rs"]
mod covered_vent;

// The same passive spectrum as fs-phs::ZkDiffusive, fitted to the circular
// Bessel laws. Share just the dimensionless data in this standalone build.
#[path = "../../fs-phs/src/zk/diffusive/wide_band.rs"]
mod spectrum;
const POLES: usize = 8;

// Positive rational Krylov projection of bᵀ(sI+P)⁻¹b, b² = residue,
// P = diagonal decay rates. Include zero for the static moment and
// logarithmically spaced shifts across the audio band. No instrument
// resonances enter the projection. All of this runs at construction.
fn compress(basis: &[(f64, f64); spectrum::POLE_COUNT], inv_tau: f64) -> [(f64, f64); POLES] {
    let poles = basis.map(|(p, _)| p * inv_tau);
    let b = basis.map(|(p, w)| (p * inv_tau * w).sqrt());
    let mut q = [[0.0; spectrum::POLE_COUNT]; POLES];
    let mut a = [[0.0; POLES]; POLES];
    let mut v = [0.0; POLES];
    for i in 0..POLES {
        let shift = if i == 0 {
            0.0
        } else {
            TAU * 50.0 * (24_000.0_f64 / 50.0).powf((i - 1) as f64 / (POLES - 2) as f64)
        };
        let mut u: [f64; spectrum::POLE_COUNT] = std::array::from_fn(|j| b[j] / (poles[j] + shift));
        for _ in 0..2 {
            for prev in &q[..i] {
                let dot: f64 = u.iter().zip(prev).map(|(x, y)| x * y).sum();
                for (x, y) in u.iter_mut().zip(prev) {
                    *x -= dot * y;
                }
            }
        }
        let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        q[i] = u.map(|x| x / norm);
        v[i] = q[i].iter().zip(b).map(|(x, y)| x * y).sum();
        for j in 0..=i {
            a[i][j] = q[i]
                .iter()
                .zip(q[j])
                .zip(poles)
                .map(|((x, y), p)| x * y * p)
                .sum();
            a[j][i] = a[i][j];
        }
    }
    // Diagonalise just this tiny symmetric matrix by plane rotations.
    // Rotate the drive alongside it so the residues stay squares.
    for _ in 0..12 {
        let mut converged = true;
        for i in 0..POLES {
            for j in i + 1..POLES {
                let d = a[i][j];
                if d.abs() < 1e-13 * (a[i][i] * a[j][j]).sqrt() {
                    continue;
                }
                converged = false;
                let t = (a[j][j] - a[i][i]) / (2.0 * d);
                let t = t.signum() / (t.abs() + (1.0 + t * t).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let rotate = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
                (v[i], v[j]) = rotate(v[i], v[j]);
                a[i][i] -= t * d;
                a[j][j] += t * d;
                a[i][j] = 0.0;
                a[j][i] = 0.0;
                for k in 0..POLES {
                    if k == i || k == j {
                        continue;
                    }
                    (a[k][i], a[k][j]) = rotate(a[k][i], a[k][j]);
                    a[i][k] = a[k][i];
                    a[j][k] = a[k][j];
                }
            }
        }
        if converged {
            break;
        }
    }
    std::array::from_fn(|i| (a[i][i], v[i].powi(2) / a[i][i]))
}

#[test]
fn g0_wall_projection_preserves_static_moment_and_audio_band() {
    for radius in [0.00135, 0.0025, 0.005, 0.0073, 0.016, 0.028, 0.03] {
        for (basis, pr) in [(&spectrum::SERIES, 1.0), (&spectrum::THERMAL, 0.71)] {
            let inv_tau = Gas::room().nu / (pr * radius * radius);
            let full = basis.map(|(p, w)| (p * inv_tau, w));
            let reduced = compress(basis, inv_tau);
            assert!(reduced.iter().all(|&(p, w)| p > 0.0 && w > 0.0));
            assert!((reduced.iter().map(|a| a.1).sum::<f64>() - 1.0).abs() < 1e-8);
            let evaluate = |arms: &[(f64, f64)], omega: f64| {
                let mut z = [0.0; 2];
                for &(p, w) in arms {
                    let c = w * p * omega / (p * p + omega * omega);
                    z[0] += c * omega;
                    z[1] += c * p;
                }
                z
            };
            for i in 0..=96 {
                let omega = TAU * 80.0 * 200.0_f64.powf(i as f64 / 96.0);
                let [r, x] = evaluate(&full, omega);
                let [a, b] = evaluate(&reduced, omega);
                assert!((a - r).hypot(b - x) < 0.005 * r.hypot(x));
                assert!((a / r - 1.0).abs() < 0.008 && (b / x - 1.0).abs() < 0.008);
            }
        }
    }
}

struct Storage {
    y: f64,
    gain: f64,
    drag: f64,
    rate: [f64; POLES],
    weights: [f64; POLES],
    memories: [f64; POLES],
}

impl Storage {
    // The moving air in a length correction has inertia but no wetted wall.
    fn series(mass: f64, r: f64, gas: Gas, dt: f64, wetted: f64) -> Self {
        let inv_tau = gas.nu / (r * r);
        Self::new(
            mass,
            dt,
            &spectrum::SERIES,
            inv_tau,
            wetted / 3.0,
            8.0 * wetted * inv_tau,
        )
    }

    fn shunt(compliance: f64, r: f64, gas: Gas, dt: f64, wetted: f64) -> Self {
        let inv_tau = gas.nu / (0.71 * r * r);
        Self::new(
            compliance,
            dt,
            &spectrum::THERMAL,
            inv_tau,
            wetted * (gas.bulk / 101_325.0 - 1.0),
            0.0,
        )
    }

    // Solve the trapezoidal memory equations simultaneously with the
    // storage update. Eliminate each positive arm g*s/(s+p) analytically.
    fn new(
        size: f64,
        dt: f64,
        basis: &[(f64, f64); spectrum::POLE_COUNT],
        inv_tau: f64,
        scale: f64,
        dc: f64,
    ) -> Self {
        Self::passive(size, dt, compress(basis, inv_tau), scale, dc)
    }

    // Fritz & Wolfe, Eqs. 2-5. Series operator s+r. Shunt operator
    // s+sqrt(q*s) plus the moving wall. Integrate sqrt(s)=(2/pi) *
    // integral s/(s+x²) dx from zero to infinity with x=a*tan(theta).
    // Every term is passive. Center the quadrature over 80 Hz – 3 kHz.
    fn sqrt_loss(size: f64, dt: f64, c1: f64) -> Self {
        let a = (TAU * (80.0_f64 * 3000.).sqrt()).sqrt();
        let arms = std::array::from_fn(|i| {
            let t = PI / 2. * (i as f64 + 0.5) / POLES as f64;
            let pole = (a * t.tan()).powi(2);
            (
                pole,
                a * c1.sqrt() / (POLES as f64 * t.cos().powi(2) * pole),
            )
        });
        Self::passive(size, dt, arms, 1., 0.)
    }

    fn passive(size: f64, dt: f64, arms: [(f64, f64); POLES], scale: f64, dc: f64) -> Self {
        let mut weights = [0.0; POLES];
        let mut rate = [0.0; POLES];
        let mut sum = dt * dc;
        for (i, (pole, weight)) in arms.into_iter().enumerate() {
            let h = pole * dt;
            rate[i] = h / (1.0 + 0.5 * h);
            weights[i] = rate[i] * weight * scale;
            sum += weights[i];
        }
        let inverse = 1.0 / (1.0 + 0.5 * sum);
        Self {
            y: 0.0,
            gain: dt * inverse / size,
            drag: sum * inverse,
            rate,
            weights: weights.map(|w| w * inverse),
            memories: [0.0; POLES],
        }
    }

    #[inline]
    fn loss(&self) -> f64 {
        let mut sum = 0.0;
        for i in 0..POLES {
            sum += self.weights[i] * self.memories[i];
        }
        sum - self.drag * self.y
    }

    #[inline]
    fn advance(&mut self, dy: f64) {
        let mid = self.y + 0.5 * dy;
        for i in 0..POLES {
            self.memories[i] += self.rate[i] * (mid - self.memories[i]);
        }
        self.y += dy;
    }
}

// Low-ka radiation load, an inertance in parallel with a resistance.
// Match Im(Z/Zc) = end*k and Re(Z/Zc) = coeff*(kr)^2 at low frequency.
#[derive(Default)]
pub(super) struct Rim {
    mass_step: f64,
    resistance: f64,
    pub(super) flow: f64,
}

impl Rim {
    fn impedance(&self) -> f64 {
        self.resistance / (1.0 + 0.5 * self.mass_step * self.resistance)
    }

    pub(super) fn advance(&mut self, impedance: f64, mean: f64) {
        self.flow += self.mass_step * impedance * (mean - self.flow);
    }

    /// A compact aperture in a plane baffle. When the changing end mass
    /// entrains still gas, conserve momentum. Shed gas leaves at speed.
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub(super) fn baffled(&mut self, radius: f64, dt: f64) -> f64 {
        let mut next = Self::new(radius, 8. * radius / (3. * PI), 0.5, dt);
        next.flow = self.flow;
        if next.mass_step < self.mass_step {
            next.flow *= next.mass_step / self.mass_step;
        }
        *self = next;
        self.impedance()
    }

    fn new(radius: f64, end: f64, coeff: f64, dt: f64) -> Self {
        let air = Gas::room();
        let area = PI * radius * radius;
        Self {
            mass_step: dt * area / (air.density * end),
            resistance: air.c() * air.density / area * (end / radius).powi(2) / coeff,
            flow: 0.0,
        }
    }
}

/// Extra series inertance of the air which has to turn under a raised
/// key. Dalmont & Nederveen (2001), Eq. 48, as reproduced by Lefebvre
/// (2010), Eq. 1.3.35. Low-frequency disk approximation, not a pad seal.
struct Cover {
    hole: Hole,
    per_metre: f64,
    fixed: f64,
    last: f64,
    extra: f64,
    fraction: f64,
}

impl Cover {
    fn move_to(&mut self, lift: f64, flow: &mut f64) {
        if self.last == lift {
            return;
        }
        self.last = lift;
        let b = self.hole.radius;
        let h = self.hole.rise * lift;
        let ratio = h / b;
        // Curtain area 2πbh is in series with the chimney itself.
        self.fraction = (2. * ratio).min(1.);
        let length =
            covered_vent::added_length(b, h, self.hole.pad_radius, crate::profile::RIM_WIDTH);
        let next = self.per_metre * length;
        covered_vent::entrain(flow, self.fixed, self.extra, next);
        self.extra = next;
    }
}

#[test]
fn g0_moving_cover_preserves_or_removes_kinetic_energy() {
    let mut p = crate::profile::ORIGINAL.lower(false);
    p.set_rise(crate::PadModel::EqualArea);
    assert_eq!(p.holes.iter().filter(|h| h.pad_radius > 0.).count(), 17);
    for hole in p.holes.into_iter().filter(|h| h.pad_radius > 0.) {
        assert!(hole.pad_radius > hole.radius);
        let mut c = Cover {
            hole,
            per_metre: 1.,
            fixed: 0.5 * hole.chimney,
            last: 0.,
            extra: 0.,
            fraction: 0.,
        };
        let mut flow = -1.;
        c.move_to(1., &mut flow);
        assert_eq!(c.fraction, 1.);
        let mut energy = (c.fixed + c.extra) * flow * flow;
        for i in (1..480).rev().chain(2..=480) {
            let last = c.last;
            let old = c.extra;
            c.move_to(f64::from(i) / 480., &mut flow);
            assert_eq!(c.last < last, c.extra > old);
            let remaining = (c.fixed + c.extra) * flow * flow;
            assert!(remaining <= energy && remaining > 0.);
            energy = remaining;
        }
    }
}

struct Branch {
    substeps: usize,
    emitted: f64,
    node: usize,
    fraction: f64,
    incoming: Storage,
    pressure: Storage,
    out: Storage,
    pad_loss: f64,
    shunt_drag: f64,
    series_drag: f64,
    speed_squared: f64,
    aperture: f64,
    rim: Rim,
    rim_decay: f64,
    impedance: f64,
    cover: Option<Cover>,
}

impl Branch {
    fn new(h: Hole, air: Gas, dx: f64, dt: f64, setup: crate::Setup, series: &mut [f64]) -> Self {
        let (b, t, a) = (h.radius, h.chimney, h.bore);
        // Resolve both half-chimney transits of a short vent locally.
        // The bore holds pressure over dt and receives the integral of
        // the inlet flow, so the exchanged volume and port work agree.
        // A full chimney cell with two half-length inertances has
        // omega <= 2c/t before coupling (the end masses only lower it).
        // Keep it synchronous below 1/sqrt(2) of the leapfrog limit
        // on the long duct. Holding the parent pressure over two short
        // steps there can pump a closed side branch at the split rate.
        let synchronous =
            setup.description.folded() && air.c() * dt <= t * std::f64::consts::FRAC_1_SQRT_2;
        let substeps = if setup.description.paired() && !synchronous {
            (2. * air.c() * dt / t).ceil().max(1.) as usize
        } else {
            1
        };
        let dt = dt / substeps as f64;
        let area = PI * b * b;
        let position = h.x / dx;
        let node = position.floor() as usize;
        // As in fs-duct::profiled_tone_hole_junction, the bore sees the
        // inside mouth. Radiation and the pad see the smaller outer one.
        let j = h.inlet;
        let d = j / a;
        // Compact, low-ka limit of fs-duct/src/hole_lengths.rs, Eqs. 8,
        // 11, 31 and 34. Keep the closed-hole series term through pad motion.
        let (matching, inner, end) = if setup.corrected_holes {
            let series_m = (-0.12 - 0.17 * (2.4 * t / j).tanh()) * j * d * d;
            let correction = air.density * series_m / (PI * a * a);
            for (i, weight) in [
                (node - 1, 0.5 * (1.0 - position.fract())),
                (node, 0.5),
                (node + 1, 0.5 * position.fract()),
            ] {
                series[i] += correction * weight;
            }
            (
                j * d * (1.0 + 0.207 * d.powi(3)) / 8.0,
                j * (0.822 + d * (-0.095 + d * (-1.566 + d * (2.138 + d * (-1.64 + d * 0.502))))),
                b * (0.822 - 0.47 * (b / (a + t)).powf(0.8)),
            )
        } else {
            (0.0, 0.0, 0.8216 * b)
        };
        // The entire flare is in the inner half-cell. Refer the junction
        // lengths to area πb², separately for inertance and compliance.
        let (extra, reduction) = h.cut_lengths();
        let k = j / b;
        let length = t + matching / (k * k);
        let volume_length = t + extra + matching * k * k;
        // With this end correction, the rim dissipates at least the
        // self-radiation of the shell used by the mutual field.
        assert!(!setup.interaction || end >= 0.5 * b);
        let rim = Rim::new(b, end, 0.5, dt);
        let impedance = rim.impedance();
        let inlet = 0.5 * length + inner / (k * k) - reduction;
        let wet = 0.5 * t - reduction;
        // Effective loss radii preserve the leading wide-tube integrals:
        // ∫r⁻²/∫r⁻³ for flow and ∫r²/∫r for heat, excluding end corrections.
        let (viscous, thermal) = if h.cut > 0. {
            let cube = 0.5 * t - h.cut + h.cut * (1. + k) / (2. * k * k);
            (
                b * wet / cube,
                b * (t + extra) / (t + 0.5 * h.cut * (k - 1.)),
            )
        } else {
            (b, b)
        };
        Self {
            substeps,
            emitted: 0.,
            node,
            fraction: position.fract(),
            incoming: Storage::series(air.density * inlet / area, viscous, air, dt, wet / inlet),
            out: Storage::series(air.density * 0.5 * length / area, b, air, dt, t / length),
            pressure: Storage::shunt(
                area * volume_length / air.bulk,
                thermal,
                air,
                dt,
                (t + extra) / volume_length,
            ),
            // Same sharp-edged vena-contracta convention (1/C_vc² = 2.69)
            // as the offline orifice ports. Edge rounding is unmeasured.
            pad_loss: 0.5 * 2.69 * air.density / (area * area),
            // Szwarcberg et al. (2024), Eqs. 10–11, 29, using Dalmont's
            // side-hole measurements for sharp edges. Zc/c = rho/S.
            // Keep the two impedances distinct. These are PVC analogues.
            shunt_drag: if setup.side_loss {
                (0.5 + 0.1 * (b / a) * (b / a)) * air.density / area
            } else {
                0.0
            },
            series_drag: if setup.side_loss {
                0.4 * air.density / (PI * a * a)
            } else {
                0.0
            },
            speed_squared: 0.0,
            aperture: area,
            rim_decay: if setup.interaction {
                1. - rim.mass_step * impedance
            } else {
                0.
            },
            rim,
            impedance,
            cover: (h.pad_radius > 0. && !matches!(setup.pads, crate::PadModel::Unloaded))
                .then_some(Cover {
                    hole: h,
                    per_metre: Gas::room().density / (area * dt),
                    fixed: air.density * 0.5 * length / (area * dt),
                    last: 0.,
                    extra: 0.,
                    fraction: 0.,
                }),
        }
    }

    #[inline]
    fn step(&mut self, p: f64, lift: f64, memory: f64, exterior: f64) -> f64 {
        self.incoming
            .advance(self.incoming.gain * (p - self.pressure.y) + self.incoming.loss());
        let mean = if lift > 0.0 {
            let (fraction, inertia) = if let Some(c) = &mut self.cover {
                c.move_to(lift, &mut self.out.y);
                (c.fraction, 2. * c.extra)
            } else {
                (lift, 0.)
            };
            // Midpoint loss solves the quadratic pressure drop across a
            // moving aperture, including the parallel radiation inertance.
            let force = (2.0 * self.out.y + self.out.loss()) / self.out.gain
                + self.pressure.y
                + self.impedance * self.rim.flow
                + inertia * self.out.y
                - exterior;
            // The moving pad adds only excess constriction loss, avoiding
            // a second fully open orifice in series with the side hole.
            let pad = self.pad_loss
                * (fraction.recip().powi(2) - if self.shunt_drag > 0.0 { 1.0 } else { 0.0 });
            let mean = quadratic(
                force,
                2.0 / self.out.gain
                    + self.impedance
                    + self.shunt_drag * self.speed_squared.sqrt()
                    + inertia,
                pad,
            );
            self.speed_squared += memory * ((mean / self.aperture).powi(2) - self.speed_squared);
            self.rim.advance(self.impedance, mean);
            self.out.advance(2.0 * (mean - self.out.y));
            mean
        } else {
            if self.out.y != 0.0 || self.speed_squared != 0.0 {
                self.out.y = 0.0;
                self.out.memories.fill(0.0);
            }
            // The external air continues to relax at zero port flow even
            // if the key reopens before the last wave has reached a neighbour.
            self.rim.flow *= self.rim_decay;
            if self.rim.flow.is_subnormal() {
                self.rim.flow = 0.;
            }
            self.speed_squared = 0.0;
            0.
        };
        self.pressure
            .advance(self.pressure.gain * (self.incoming.y - self.out.y) + self.pressure.loss());
        mean
    }
}

/// Acoustic deviation from the player's regulated blowing pressure. Same
/// pressure/flow convention as the bore, with the reed at the opposite end.
pub(crate) struct Tract {
    pocket: Option<BuccalReservoir>,
    pocket_bias: f64,
    // A separately supplied wall tension leaves the glottis open.
    // The pressure bias then carries the steady head, in Pa.
    tension_n: Option<f64>,
    half_density: f64,
    bulk: f64,
    outlet_gain: f64,
    pairs: Option<lanes::AirwayPairs>,
    cells: Vec<Storage>,
    paths: Vec<Storage>,
    skins: Vec<Skin>,
    load: f64,
    glottis: f64,
    glottis_edge: usize,
    glottis_area: f64,
    glottis_flow: f64,
    length: f64,
    lower_length: f64,
    dc_flow: f64,
    lung_gain: f64,
    lung_pressure: f64,
    feed_gain: f64,
    vent: f64,
    free: f64,
    outlet: usize,
    end_z: f64,
    end_flow: f64,
    areas: Vec<f64>,
    // Forces on the air of the upper airway: the pressure rise (Pa) toward
    // the lips over the element before each cell. Empty without any.
    thrust: Vec<f64>,
    head: Vec<f64>,
}

// Fritz & Wolfe (JASA 118, 2005, doi:10.1121/1.2041287), Figs. 10-11.
// Approximate reads of the solid curves for two clarinettists. These are
// *inverse estimates* in cm², upstream to downstream, not measured anatomy.
// The two plotted glottis segments are combined in the input inertance.
const EE: [f64; 44] = [
    0.27, 0.25, 0.29, 0.30, 0.40, 0.83, 1.43, 2.02, 2.02, 1.90, 2.18, 2.46, 2.70, 3.02, 3.09, 3.10,
    3.21, 3.27, 3.31, 3.27, 3.06, 2.70, 2.49, 2.14, 1.82, 1.53, 1.26, 1.07, 0.80, 0.67, 0.60, 0.55,
    0.48, 0.47, 0.46, 0.45, 0.43, 0.38, 0.42, 0.91, 1.62, 1.96, 1.96, 1.55,
];
const AW: [f64; 44] = [
    0.19, 0.52, 0.53, 0.58, 0.57, 0.33, 0.34, 0.38, 0.61, 0.65, 0.67, 0.63, 0.64, 0.52, 0.52, 0.52,
    0.53, 0.51, 0.64, 0.97, 1.17, 1.41, 1.59, 1.91, 2.38, 2.69, 2.85, 2.94, 3.49, 4.37, 5.00, 5.97,
    6.49, 6.37, 6.29, 5.98, 5.36, 4.75, 3.98, 3.44, 2.68, 2.33, 2.04, 1.80,
];

// Yielding-wall surface mass [kg/m²], spring [Pa/m] and resistance
// [Pa s/m]. Each wall displaces its own wetted area.
struct Skin {
    speed: f64,
    position: f64,
    area: f64,
    mass: f64,
    resistance: f64,
    spring: f64,
}

impl Tract {
    pub fn new(air: Gas, dt: f64, shape: Voicing, mri_airway: bool) -> Option<Self> {
        use Voicing::*;
        // Kaburagi et al. (2021), Figs 4–5. Short and long refer to
        // the measurement tube only. No tube or played pitch enters here.
        const TRACTS: &str = include_str!(
            "../../../data/instruments/descriptions/players/kaburagi2021-saxophonists-tract-area-functions.tsv"
        );
        let column = match shape {
            Reservoir => return None,
            Aw | Ee => 0,
            AShortLow => 1,
            AShortMid => 2,
            AShortHigh => 3,
            Open => 4,
            Mid => 5,
            High => 6,
            BShortLow => 7,
            BShortMid => 8,
            BShortHigh => 9,
            BLongLow => 10,
            BLongMid => 11,
            BLongHigh => 12,
        };
        let read = |line: &str, i| line.split('\t').nth(i).unwrap().parse::<f64>().unwrap();
        let areas = match shape {
            Aw => AW.to_vec(),
            Ee => EE.to_vec(),
            _ => TRACTS
                .lines()
                .filter(|line| line.starts_with(|c: char| c.is_ascii_digit()))
                .map(|row| read(row, column))
                .collect(),
        };
        let fitted = column == 0;
        // Fritz & Wolfe IV B-D: use 174 mm from the captions. For MRI
        // shapes take length from Table 1 and use each participant's
        // own glottis across all six postures, as in section 4.2.
        let (length, thickness, glottis_area) = if fitted {
            (0.174, 0.0047, 1.5e-5)
        } else {
            let line = |prefix: &str| TRACTS.lines().find(|s| s.starts_with(prefix)).unwrap();
            let l = read(line("# tract_length_cm"), column);
            let g = line(if column <= 6 {
                "# glottis\tA_"
            } else {
                "# glottis\tB_"
            });
            (l / 100., read(g, 2) / 100., read(g, 3) / 10_000.)
        };
        let n = areas.len();
        assert_eq!(n, if fitted { 44 } else { 40 });
        let dx = length / n as f64;
        let tree = mri_airway && !fitted;
        let (lower_length, lung) = if tree {
            // The many parallel end branches couple a large cell to a
            // smaller terminal volume. Use Courant <= 1/2 in this line.
            crate::profile::lower_airway(2. * air.c() * dt)
        } else {
            (0., Vec::new())
        };
        let glottis_edge = lung.len();
        let count = n + glottis_edge;
        let mut cells = Vec::with_capacity(count);
        let mut paths = Vec::with_capacity(count);
        let mut skins = Vec::with_capacity(count);
        let mut previous = 0.;
        let lung_c = 0.0005 / air.bulk;
        let mut static_c = lung_c;
        for [volume, left, right] in lung {
            let c = volume / air.bulk;
            let m = air.density * (previous + left);
            cells.push(Storage::sqrt_loss(c, dt, 16.));
            paths.push(Storage::sqrt_loss(m, dt, 16.));
            // One displacement coordinate for the aggregate wall volume.
            // Its area cancels out of the acoustic admittance.
            let mass = 1. / (c * (406. * PI).powi(2));
            static_c += c + 1. / (mass * (30. * PI).powi(2));
            skins.push(Skin {
                speed: 0.,
                position: 0.,
                area: 1.,
                mass,
                resistance: mass * 780. * PI,
                spring: mass * (30. * PI).powi(2),
            });
            previous = right;
        }
        // Keep the short glottis as an inertance. Combine the series
        // loss coefficients on either side in proportion to their mass.
        previous += thickness / glottis_area;
        for &value in &areas {
            let area = value * 1e-4;
            let radius = (area / PI).sqrt();
            let half = 0.5 * dx / area;
            let c = area * dx / air.bulk;
            let m = air.density * (previous + half);
            if fitted || tree {
                cells.push(Storage::sqrt_loss(c, dt, 4.));
                paths.push(if fitted {
                    Storage::passive(m, dt, [(0., 0.); POLES], 0., 408.)
                } else {
                    // Kaburagi et al. section 4.1 uses sqrt(c1*s) in
                    // both the series and parallel elements.
                    let c1 = if paths.len() == glottis_edge {
                        ((4. * previous + 2. * half) / (previous + half)).powi(2)
                    } else {
                        4.
                    };
                    Storage::sqrt_loss(m, dt, c1)
                });
            } else {
                cells.push(Storage::shunt(c, radius, air, dt, 1.0));
                paths.push(Storage::series(m, radius, air, dt, 1.0));
            }
            // For Fritz & Wolfe use Sondhi's uniform transverse angular
            // frequency (IV A). B × perimeter / (area × mass) = omega_t².
            // Kaburagi et al. use omega0=406 pi and a=130 pi.
            let (mass, resistance, spring) = if fitted || tree {
                let (frequency, decay) = if fitted {
                    (200., 408.)
                } else {
                    (203., 130. * PI)
                };
                let m = 2. * air.bulk / (radius * (TAU * frequency).powi(2));
                (m, m * decay, m * (TAU * 15.).powi(2))
            } else {
                (15.4, 6.22e3, 3.79e5)
            };
            skins.push(Skin {
                speed: 0.0,
                position: 0.0,
                area: TAU * radius * dx,
                mass,
                resistance,
                spring,
            });
            previous = half;
        }
        // The last two cells beyond the reed form a sealed parallel branch.
        // Series end correction at the reed is a trapezoidal mass M:
        // p = 2 M/dt (U_mid - U_old). The 1.5 MPa s/m³ glottal AC resistance
        // is the paper's fit. Do not add the nonlinear glottal loss to it.
        let r = 0.0039;
        Some(Self {
            pocket: None,
            pocket_bias: 0.,
            tension_n: None,
            half_density: air.density * 0.5,
            bulk: air.bulk,
            outlet_gain: 0.,
            pairs: tree
                .then(|| lanes::AirwayPairs::pack(&paths, &cells, &skins, dt))
                .filter(|bank| !bank.p.is_empty()),
            cells,
            paths,
            skins,
            areas,
            thrust: Vec::new(),
            head: Vec::new(),
            dc_flow: 0.0,
            // Eq. 4: the AC terminal compliance of 500 ml of air.
            lung_gain: if tree { dt / lung_c } else { 0. },
            lung_pressure: 0.,
            // The 20 ms breathing regulator acts on the static compliance
            // of the whole lower airway. Ignoring the yielding walls here
            // produces a spurious several-second pressure oscillation.
            // Parallel inertance tau²/C and conductance 2C/tau are
            // critically damped in the uniform-pressure, low-frequency limit.
            feed_gain: dt * static_c / 0.02_f64.powi(2),
            vent: dt * (2. * static_c / 0.02) / lung_c,
            free: 0.0,
            outlet: if fitted { count - 3 } else { count - 1 },
            end_z: if fitted {
                2.0 * air.density * 0.85 / (PI * r * dt)
            } else {
                0.0
            },
            end_flow: 0.0,
            // Resistive tracheal termination, 18 mm diameter. Mean flow
            // follows the same authored 20 ms regulation as the wind cards.
            load: if tree {
                0.
            } else {
                air.density * air.c() / (PI * 0.009f64.powi(2)) + if fitted { 1.5e6 } else { 0.0 }
            },
            glottis_edge,
            glottis_area,
            glottis_flow: 0.,
            length,
            lower_length,
            glottis: if fitted {
                0.0
            } else {
                air.density * 0.5 / glottis_area.powi(2)
            },
        })
    }

    fn cell_pressure(&self, i: usize) -> f64 {
        if let Some(p) = self.pairs.as_ref().and_then(|bank| bank.p.get(i)) {
            return *p;
        }
        self.cells[i].y
    }

    fn path_flow(&self, i: usize) -> f64 {
        if let Some(bank) = &self.pairs && i < bank.p.len() {
            return bank.q[i];
        }
        self.paths[i].y
    }

    // Exchange the pressures of the upper airway with `head`.
    fn exchange(&mut self) {
        let paired = self.pairs.as_ref().map_or(0, |bank| bank.p.len());
        for (i, h) in self.head.iter_mut().enumerate() {
            let j = self.glottis_edge + i;
            let p = match &mut self.pairs {
                Some(bank) if j < paired => &mut bank.p[j],
                _ => &mut self.cells[j].y,
            };
            std::mem::swap(p, h);
        }
    }

    pub fn prepare(&mut self, dt: f64) -> (f64, f64) {
        // A force on the air acts like a step of pressure between two
        // cells. Take the sum of the steps so far off each pressure while
        // the flows advance, and put the pressures back untouched.
        let driven = !self.thrust.is_empty();
        if driven {
            debug_assert_eq!(self.thrust.len(), self.areas.len());
            let mut total = 0.;
            self.head.clear();
            for i in 0..self.thrust.len() {
                total += self.thrust[i];
                let p = self.cell_pressure(self.glottis_edge + i);
                self.head.push(p - total);
            }
            self.exchange();
        }
        let mut upstream = self.lung_pressure;
        // Posterior constriction in the 40-section open MRI profile.
        let seal = self.pocket.as_ref().map_or(cheeks::Seal::OPEN, |c| {
            cheeks::Seal::new(self.glottis_edge + 14, self.areas[14] * 1e-4, self.half_density, c.closure)
        });
        let start = if let Some(bank) = &mut self.pairs {
            // Only the MRI load has a compliant lung and zero fitted
            // series resistance. Its glottis lies before the scalar tail.
            bank.flow(&self.paths, upstream, self.glottis_edge,
                self.glottis, &mut self.glottis_flow, seal);
            upstream = bank.p[bank.p.len() - 1];
            bank.p.len()
        } else { 0 };
        for (j, (q, p)) in self.paths.iter_mut().zip(&self.cells).enumerate().skip(start) {
            let mut delta = q.gain * (upstream - p.y) + q.loss();
            if j == self.glottis_edge {
                // The pressure drop at the constriction remains even
                // when the tracheal resistance is replaced by the tree.
                let mean = quadratic(
                    q.y + 0.5 * (delta + q.gain * self.load * self.dc_flow),
                    1.0 + 0.5 * q.gain * self.load,
                    0.5 * q.gain * self.glottis,
                );
                delta = 2.0 * (mean - q.y);
                self.glottis_flow = mean;
                if self.lung_gain == 0. {
                    self.dc_flow += dt / 0.02 * (mean - self.dc_flow);
                }
            }
            if j == seal.index {
                delta = seal.change(q.y, q.gain, delta);
            }
            q.advance(delta);
            upstream = p.y;
        }
        if driven {
            self.exchange();
        }
        if self.lung_gain > 0. {
            self.dc_flow -= self.feed_gain * self.lung_pressure;
            let net = self.dc_flow - self.path_flow(0);
            self.lung_pressure +=
                (self.lung_gain * net - self.vent * self.lung_pressure) / (1. + 0.5 * self.vent);
        }
        if let Some(bank) = &mut self.pairs {
            bank.pressure(self.paths[start].y, dt);
        }
        for (j, (p, skin)) in self.cells.iter_mut().zip(&mut self.skins).enumerate().skip(start) {
            skin.speed +=
                dt / skin.mass * (p.y - skin.spring * skin.position - skin.resistance * skin.speed);
            skin.position += dt * skin.speed;
            let mut dp = p.loss() + p.gain * (self.paths[j].y - skin.area * skin.speed);
            if let Some(next) = self.paths.get(j + 1) {
                dp -= p.gain * next.y;
            }
            if j == self.outlet {
                self.free = dp;
            } else {
                p.advance(dp);
            }
        }
        let p = &self.cells[self.outlet];
        self.outlet_gain = p.gain;
        if let Some(c) = &mut self.pocket {
            let (wall_flow, volume) = match self.tension_n {
                Some(tension) => c.distend(p.y + self.pocket_bias, tension, dt),
                None => c.step(p.y + self.pocket_bias, self.glottis_flow, dt),
            };
            // A compact pocket shares the oral pressure. In addition to
            // moving the wall, its air takes V/K * dp/dt of the net flow.
            // Eliminate that term before coupling the reed. The original
            // cell and its thermal memories keep their own dimensions.
            let fraction = 1. / (1. + p.gain * volume / (self.bulk * dt));
            self.free = (self.free - p.gain * wall_flow) * fraction;
            self.outlet_gain *= fraction;
        }
        (
            p.y + 0.5 * self.free + self.end_z * self.end_flow,
            0.5 * self.outlet_gain + self.end_z,
        )
    }

    pub fn accept(&mut self, flow: f64) {
        let p = &mut self.cells[self.outlet];
        p.advance(self.free - self.outlet_gain * flow);
        if self.end_z > 0.0 {
            self.end_flow = 2.0 * flow - self.end_flow;
        }
    }

    fn rest(&mut self) {
        self.pocket = None;
        self.pocket_bias = 0.;
        self.tension_n = None;
        if let Some(bank) = &mut self.pairs {
            bank.rest();
        }
        for s in self.cells.iter_mut().chain(&mut self.paths) {
            s.y = 0.;
            s.memories.fill(0.);
        }
        for skin in &mut self.skins {
            skin.speed = 0.;
            skin.position = 0.;
        }
        self.dc_flow = 0.;
        self.glottis_flow = 0.;
        self.lung_pressure = 0.;
        self.end_flow = 0.;
        self.thrust.clear();
    }
}

/// Pressure relative to the blowing drive in the dominant vocal load.
/// Both iterators return cell-centre samples, ordered toward the mouthpiece.
pub struct Airway<'a> {
    pub shape: Voicing,
    pub weight: f64,
    pub length_m: f64,
    pub lower_length_m: f64,
    pub glottis_area_m2: f64,
    pub glottis_flow_m3_s: f64,
    tract: Option<&'a Tract>,
}

impl Airway<'_> {
    /// Upper airway (area in m², pressure in Pa) starting at the glottis.
    pub fn oral(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.tract.into_iter().flat_map(|m| {
            m.areas
                .iter()
                .enumerate()
                .map(move |(i, &cm2)| (cm2 * 1e-4, m.cell_pressure(m.glottis_edge + i)))
        })
    }

    /// Pressure (Pa) from the lung end through the trachea, when present.
    pub fn lower(&self) -> impl Iterator<Item = f64> + '_ {
        self.tract
            .into_iter()
            .flat_map(|m| (0..m.glottis_edge).map(move |i| m.cell_pressure(i)))
    }
}

/// Change a load through two ideal transformers. The reed feels a*p1+b*p2
/// and sends a*U and b*U, so instantaneous power is identical on both sides.
/// The squared turns ratios sum to one. This interpolates impedances, not
/// sound recordings or an imagined trajectory of the player's tongue.
pub(crate) struct Airways {
    models: [Option<Tract>; 15],
    current: Voicing,
    next: Voicing,
    request: Voicing,
    angle: f64,
    weights: [f64; 2],
}

impl Airways {
    #[cfg(feature="fine-grid")]
    pub fn breathe(&mut self,pressure:f64,requested:f64,controls:[f64;3],dt:f64){
        if let Some(m)=&mut self.models[Voicing::Open as usize]{
            // The player braces for the requested pressure, keeping the
            // brace until the pressure has fallen on release. A spent
            // breath can thus have effort even at zero delivered head.
            // The wall still feels only the actual gas load. Translate
            // its pressure deviation to the reservoir's effort reference.
            let effort = pressure.max(requested);
            m.pocket_bias = pressure - effort;
            m.pocket.get_or_insert_default().activate(effort,controls,dt);
        }
    }

    #[cfg(feature="fine-grid")]
    pub fn cheek_state(&self) -> [f64; 6] {
        self.models[Voicing::Open as usize]
            .as_ref()
            .and_then(|m| {
                let c = m.pocket.as_ref()?;
                Some(cheeks::probe(c, m.path_flow(m.glottis_edge + 14)))
            })
            .unwrap_or_default()
    }

    pub fn new<const SWITCHABLE: bool>(
        gas: Gas,
        dt: f64,
        current: Voicing,
        mri_airway: bool,
    ) -> Self {
        use Voicing::*;
        let models = [
            Reservoir, Open, Mid, High, Aw, Ee, AShortLow, AShortMid, AShortHigh, BShortLow,
            BShortMid, BShortHigh, BLongLow, BLongMid, BLongHigh,
        ]
        .map(|v| {
            if SWITCHABLE || v == current {
                Tract::new(gas, dt, v, mri_airway)
            } else {
                None
            }
        });
        Self {
            models,
            current,
            next: current,
            request: current,
            angle: 0.,
            weights: [1., 0.],
        }
    }

    /// Forces on the air along the airway in use, as the pressure rise (Pa)
    /// toward the lips over the element before each cell of `Airway::oral`.
    /// They act until they are replaced. Empty means none.
    #[cfg(all(feature = "fine-grid", not(target_arch = "wasm32")))]
    pub fn thrust(&mut self) -> Option<&mut Vec<f64>> {
        let m = self.models[self.current as usize].as_mut()?;
        Some(&mut m.thrust)
    }

    pub fn change(&mut self, target: Voicing) {
        debug_assert!(target == Voicing::Reservoir || self.models[target as usize].is_some());
        self.request = target;
    }

    pub fn prepare(&mut self, dt: f64) -> (f64, f64) {
        if self.current == self.next {
            self.next = self.request;
        }
        let (p, z) = self.models[self.current as usize]
            .as_mut()
            .map_or((0., 0.), |m| m.prepare(dt));
        if self.next == self.current {
            return (p, z);
        }
        // Authored 35 ms transition, over the same window as an articulation.
        // Queue rapid changes until the old load is fully disconnected.
        self.angle = (self.angle + dt / 0.035).min(1.);
        let u = self.angle * self.angle * (3. - 2. * self.angle);
        let norm = (u * u + (1. - u) * (1. - u)).sqrt();
        let (a, b) = ((1. - u) / norm, u / norm);
        self.weights = [a, b];
        let (q, w) = self.models[self.next as usize]
            .as_mut()
            .map_or((0., 0.), |m| m.prepare(dt));
        (a * p + b * q, a * a * z + b * b * w)
    }

    pub fn accept(&mut self, flow: f64) {
        if let Some(m) = &mut self.models[self.current as usize] {
            m.accept(self.weights[0] * flow);
        }
        if self.current == self.next {
            return;
        }
        if let Some(m) = &mut self.models[self.next as usize] {
            m.accept(self.weights[1] * flow);
        }
        if self.angle >= 1. {
            if let Some(old) = &mut self.models[self.current as usize] {
                old.rest();
            }
            self.current = self.next;
            self.angle = 0.;
            self.weights = [1., 0.];
        }
    }

    // Show the true pressure and cross section of the dominant load. Never
    // combine spatial samples from different people into a fictitious duct.
    pub fn probe(&self) -> Airway<'_> {
        let [a, b] = self.weights;
        let v = if a >= b { self.current } else { self.next };
        let tract = self.models[v as usize].as_ref();
        Airway {
            shape: v,
            weight: a.max(b).powi(2),
            length_m: tract.map_or(0., |m| m.length),
            lower_length_m: tract.map_or(0., |m| m.lower_length),
            glottis_area_m2: tract.map_or(0., |m| m.glottis_area),
            glottis_flow_m3_s: tract.map_or(0., |m| m.glottis_flow),
            tract,
        }
    }
}

// Adjacent cells have independent wall memories during each staggered
// half-step. Vectorise across cells, never across poles. This keeps the
// order of the dot product and the full eight relaxation times per cell,
// bit-for-bit identical to scalar `Storage::loss` + `Storage::advance` while
// folding the previous midpoint update into the loss pass (one memory walk
// per step instead of two).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod lanes {
    use super::{POLES, Storage, Skin, quadratic};
    use std::arch::wasm32::*;

    pub(super) const W: usize = 2;

    // Adjacent path fluxes and then adjacent pressures can be advanced
    // together. Store their values contiguously, as in Column. The scalar
    // tail includes the outlet which couples to both blades. The last
    // element of q holds the first scalar flow for the pressure sweep.
    pub(super) struct AirwayPairs {
        pub(super) p: Vec<f64>,
        pub(super) q: Vec<f64>,
        flux: Vec<Pair>,
        pressure: Vec<Pair>,
        walls: Vec<Wall>,
    }
    struct Wall {
        area: v128, dt_m: v128, resistance: v128, spring: v128,
        speed: v128, position: v128,
    }
    impl AirwayPairs {
        pub(super) fn pack(q: &[Storage], p: &[Storage], skins: &[Skin], dt: f64) -> Self {
            let n = (p.len() - 1) / 2 * 2;
            let walls = skins[..n].chunks_exact(2).map(|s| Wall {
                area:f64x2(s[0].area,s[1].area),
                dt_m:f64x2(dt/s[0].mass,dt/s[1].mass),
                resistance:f64x2(s[0].resistance,s[1].resistance),
                spring:f64x2(s[0].spring,s[1].spring),
                position:f64x2_splat(0.),speed:f64x2_splat(0.),
            }).collect();
            Self {
                p: vec![0.; n], q: vec![0.; n + 1],
                flux: Pair::pack(&q[..n]), pressure: Pair::pack(&p[..n]), walls,
            }
        }

        pub(super) fn rest(&mut self) {
            self.p.fill(0.);
            self.q.fill(0.);
            for p in self.flux.iter_mut().chain(&mut self.pressure) {
                p.memory.fill(f64x2_splat(0.));
                p.midpoint=f64x2_splat(0.);
            }
            for w in &mut self.walls {
                w.position=f64x2_splat(0.);
                w.speed=f64x2_splat(0.);
            }
        }

        pub(super) fn flow(&mut self, paths:&[Storage],
            mut upstream:f64, index:usize, glottis:f64, sample:&mut f64,seal:super::cheeks::Seal) {
            for (j,((pair,q),p)) in self.flux.iter_mut().zip(self.q.as_chunks_mut::<2>().0)
                .zip(self.p.as_chunks::<2>().0).enumerate() {
                let y=f64x2(q[0],q[1]);
                let d=f64x2(upstream-p[0],p[0]-p[1]);
                let mut delta=f64x2_add(f64x2_mul(pair.gain,d),pair.loss(y));
                if j==index/2 {
                    let k=index%2;
                    let x=if k==0{f64x2_extract_lane::<0>(delta)}else{f64x2_extract_lane::<1>(delta)};
                    *sample=quadratic(q[k]+0.5*x,1.,0.5*paths[index].gain*glottis);
                    let drop=2.*(*sample-q[k]);
                    delta=if k==0{f64x2_replace_lane::<0>(delta,drop)}else{f64x2_replace_lane::<1>(delta,drop)};
                }
                if j==seal.index/2 {
                    let k=seal.index%2;
                    let x=if k==0{f64x2_extract_lane::<0>(delta)}else{f64x2_extract_lane::<1>(delta)};
                    let change=seal.change(q[k],paths[seal.index].gain,x);
                    delta=if k==0{f64x2_replace_lane::<0>(delta,change)}else{f64x2_replace_lane::<1>(delta,change)};
                }
                pair.advance(q,y,delta);
                upstream=p[1];
            }
        }

        pub(super) fn pressure(&mut self, downstream:f64, dt:f64) {
            self.q[self.p.len()] = downstream;
            for (((pair,w),p),q) in self.pressure.iter_mut().zip(&mut self.walls)
                .zip(self.p.as_chunks_mut::<2>().0).zip(self.q.windows(3).step_by(2)) {
                let y=f64x2(p[0],p[1]);
                let load=f64x2_sub(f64x2_sub(y,f64x2_mul(w.spring,w.position)),f64x2_mul(w.resistance,w.speed));
                w.speed=f64x2_add(w.speed,f64x2_mul(w.dt_m,load));
                w.position=f64x2_add(w.position,f64x2_mul(f64x2_splat(dt),w.speed));
                let net=f64x2_sub(f64x2(q[0],q[1]),f64x2_mul(w.area,w.speed));
                let free=f64x2_add(pair.loss(y),f64x2_mul(pair.gain,net));
                let delta=f64x2_sub(free,f64x2_mul(pair.gain,f64x2(q[1],q[2])));
                pair.advance(p,y,delta);
            }
        }
    }

    // Adjacent cells in a taper need different coefficients. Keep
    // them inline beside the eight histories. Both sweeps then walk
    // a contiguous array, even when every section is different.
    struct Spectrum {
        weights: [v128; POLES],
        rate: [v128; POLES],
    }

    pub(super) struct Pair {
        gain: v128,
        drag: v128,
        spectrum: Spectrum,
        memory: [v128; POLES],
        midpoint: v128,
    }

    impl Pair {
        #[inline(always)]
        fn loss(&mut self, y:v128) -> v128 {
            // Fold the previous midpoint into each history just before
            // using it. The first update is zero. This keeps one history
            // live at a time without changing the trapezoidal recurrence
            // or the order of the dot product.
            let mut v=f64x2_splat(0.);
            for j in 0..POLES {
                let m=self.memory[j];
                self.memory[j]=f64x2_add(m,f64x2_mul(self.spectrum.rate[j],f64x2_sub(self.midpoint,m)));
                v=f64x2_add(v,f64x2_mul(self.spectrum.weights[j],self.memory[j]));
            }
            f64x2_sub(v,f64x2_mul(self.drag,y))
        }
        #[inline(always)]
        fn integrate(&mut self,y:v128,dy:v128) -> v128 {
            self.midpoint=f64x2_add(y,f64x2_mul(f64x2_splat(0.5),dy));
            f64x2_add(y,dy)
        }
        #[inline(always)]
        fn advance(&mut self, values:&mut [f64;2],y:v128,dy:v128) {
            let next=self.integrate(y,dy);
            values[0]=f64x2_extract_lane::<0>(next);
            values[1]=f64x2_extract_lane::<1>(next);
        }
        pub(super) fn pack(cells: &[Storage]) -> Vec<Self> {
            cells
                .chunks_exact(2)
                .map(|c| {
                    let spectrum = Spectrum {
                        weights: std::array::from_fn(|j| f64x2(c[0].weights[j], c[1].weights[j])),
                        rate: std::array::from_fn(|j| f64x2(c[0].rate[j], c[1].rate[j])),
                    };
                    Self {
                        gain: f64x2(c[0].gain, c[1].gain),
                        drag: f64x2(c[0].drag, c[1].drag),
                        spectrum,
                        memory: [f64x2_splat(0.); POLES],
                        midpoint: f64x2_splat(0.),
                    }
                })
                .collect()
        }

        #[inline(always)]
        pub(super) fn sweep<const SERIES: bool>(
            pairs: &mut [Self],
            cells: &mut [f64],
            other: &[f64],
            load: &[f64],
        ) {
            // Each staggered difference spans two overlapping pairs.
            // The packed length excludes any scalar tail and the bell.
            let left = other.as_chunks::<2>().0;
            let right = other[1..].as_chunks::<2>().0;
            for ((((pair, cell), l), r), h) in pairs
                .iter_mut()
                .zip(cells.as_chunks_mut::<2>().0)
                .zip(left)
                .zip(right)
                .zip(load.as_chunks::<2>().0)
            {
                pair.step::<SERIES>(cell, l, r, h);
            }
        }

        #[inline(always)]
        fn step<const SERIES: bool>(
            &mut self,
            cells: &mut [f64; 2],
            left: &[f64; 2],
            right: &[f64; 2],
            load: &[f64; 2],
        ) {
            let y = f64x2(cells[0], cells[1]);
            let d = f64x2_sub(f64x2(left[0], left[1]), f64x2(right[0], right[1]));
            let h = f64x2(load[0], load[1]);
            let loss = self.loss(y);
            let force = f64x2_sub(d, if SERIES { f64x2_mul(h, y) } else { h });
            let mut dy = f64x2_add(f64x2_mul(self.gain, force), loss);
            let half = f64x2_splat(0.5);
            // Away from open holes both loads are +0, so both divisors are exactly 1.
            if SERIES && v128_any_true(h) {
                let drag = f64x2_mul(f64x2_mul(half, self.gain), h);
                dy = f64x2_div(dy, f64x2_add(f64x2_splat(1.), drag));
            }
            let next = self.integrate(y,dy);
            cells[0] = f64x2_extract_lane::<0>(next);
            cells[1] = f64x2_extract_lane::<1>(next);
        }
    }
}

// Native 4-wide safe SIMD kernel (strict mode, bit-for-bit identical to
// scalar `Storage::loss` + `Storage::advance`). Four adjacent independent
// cells advance together so two 128-bit NEON / one 256-bit AVX register hide
// the 8-pole serial sum latency without reassociating any cell's pole sum.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod lanes {
    use super::{POLES, Skin, Storage, quadratic};

    pub(super) const W: usize = 4;

    pub(super) struct AirwayPairs {
        pub(super) p: Vec<f64>,
        pub(super) q: Vec<f64>,
        flux: Vec<Pair>,
        pressure: Vec<Pair>,
        walls: Vec<Wall>,
    }

    #[repr(align(32))]
    struct Wall {
        area: [f64; W],
        dt_m: [f64; W],
        resistance: [f64; W],
        spring: [f64; W],
        speed: [f64; W],
        position: [f64; W],
    }

    impl AirwayPairs {
        pub(super) fn pack(q: &[Storage], p: &[Storage], skins: &[Skin], dt: f64) -> Self {
            let n = (p.len() - 1) / W * W;
            let walls = skins[..n]
                .chunks_exact(W)
                .map(|s| Wall {
                    area: std::array::from_fn(|k| s[k].area),
                    dt_m: std::array::from_fn(|k| dt / s[k].mass),
                    resistance: std::array::from_fn(|k| s[k].resistance),
                    spring: std::array::from_fn(|k| s[k].spring),
                    position: [0.; W],
                    speed: [0.; W],
                })
                .collect();
            Self {
                p: vec![0.; n],
                q: vec![0.; n + 1],
                flux: Pair::pack(&q[..n]),
                pressure: Pair::pack(&p[..n]),
                walls,
            }
        }

        pub(super) fn rest(&mut self) {
            self.p.fill(0.);
            self.q.fill(0.);
            for p in self.flux.iter_mut().chain(&mut self.pressure) {
                p.memory = [[0.; W]; POLES];
                p.midpoint = [0.; W];
            }
            for w in &mut self.walls {
                w.position = [0.; W];
                w.speed = [0.; W];
            }
        }

        pub(super) fn flow(
            &mut self,
            paths: &[Storage],
            mut upstream: f64,
            index: usize,
            glottis: f64,
            sample: &mut f64,
            seal: super::cheeks::Seal,
        ) {
            for (j, ((pair, q), p)) in self
                .flux
                .iter_mut()
                .zip(self.q.as_chunks_mut::<W>().0)
                .zip(self.p.as_chunks::<W>().0)
                .enumerate()
            {
                let y = *q;
                let d = [upstream - p[0], p[0] - p[1], p[1] - p[2], p[2] - p[3]];
                let loss = pair.loss(y);
                let mut delta = std::array::from_fn(|k| pair.gain[k] * d[k] + loss[k]);
                if j == index / W {
                    let k = index % W;
                    *sample = quadratic(
                        y[k] + 0.5 * (delta[k] + 0.0),
                        1.0,
                        0.5 * paths[index].gain * glottis,
                    );
                    delta[k] = 2.0 * (*sample - y[k]);
                }
                if j == seal.index / W {
                    let k = seal.index % W;
                    delta[k] = seal.change(y[k], paths[seal.index].gain, delta[k]);
                }
                pair.advance(q, y, delta);
                upstream = p[W - 1];
            }
        }

        pub(super) fn pressure(&mut self, downstream: f64, dt: f64) {
            self.q[self.p.len()] = downstream;
            for (((pair, w), p), q) in self
                .pressure
                .iter_mut()
                .zip(&mut self.walls)
                .zip(self.p.as_chunks_mut::<W>().0)
                .zip(self.q.windows(W + 1).step_by(W))
            {
                let y = *p;
                let loss = pair.loss(y);
                let mut delta = [0.0; W];
                for k in 0..W {
                    let load = y[k] - w.spring[k] * w.position[k] - w.resistance[k] * w.speed[k];
                    w.speed[k] += w.dt_m[k] * load;
                    w.position[k] += dt * w.speed[k];
                    let free = loss[k] + pair.gain[k] * (q[k] - w.area[k] * w.speed[k]);
                    delta[k] = free - pair.gain[k] * q[k + 1];
                }
                pair.advance(p, y, delta);
            }
        }
    }

    #[repr(align(32))]
    struct Spectrum {
        weights: [[f64; W]; POLES],
        rate: [[f64; W]; POLES],
    }

    #[repr(align(32))]
    pub(super) struct Pair {
        gain: [f64; W],
        drag: [f64; W],
        spectrum: Spectrum,
        memory: [[f64; W]; POLES],
        midpoint: [f64; W],
    }

    impl Pair {
        #[inline(always)]
        fn loss(&mut self, y: [f64; W]) -> [f64; W] {
            let mut v = [0.0; W];
            let mid = self.midpoint;
            for j in 0..POLES {
                let m = self.memory[j];
                let r = self.spectrum.rate[j];
                let w = self.spectrum.weights[j];
                let next = std::array::from_fn(|k| m[k] + r[k] * (mid[k] - m[k]));
                self.memory[j] = next;
                for k in 0..W {
                    v[k] += w[k] * next[k];
                }
            }
            std::array::from_fn(|k| v[k] - self.drag[k] * y[k])
        }

        #[inline(always)]
        fn integrate(&mut self, y: [f64; W], dy: [f64; W]) -> [f64; W] {
            self.midpoint = std::array::from_fn(|k| y[k] + 0.5 * dy[k]);
            std::array::from_fn(|k| y[k] + dy[k])
        }

        #[inline(always)]
        fn advance(&mut self, values: &mut [f64; W], y: [f64; W], dy: [f64; W]) {
            *values = self.integrate(y, dy);
        }

        pub(super) fn pack(cells: &[Storage]) -> Vec<Self> {
            cells
                .chunks_exact(W)
                .map(|c| {
                    let spectrum = Spectrum {
                        weights: std::array::from_fn(|j| std::array::from_fn(|k| c[k].weights[j])),
                        rate: std::array::from_fn(|j| std::array::from_fn(|k| c[k].rate[j])),
                    };
                    Self {
                        gain: std::array::from_fn(|k| c[k].gain),
                        drag: std::array::from_fn(|k| c[k].drag),
                        spectrum,
                        memory: [[0.0; W]; POLES],
                        midpoint: [0.0; W],
                    }
                })
                .collect()
        }

        #[inline(always)]
        pub(super) fn sweep<const SERIES: bool>(
            pairs: &mut [Self],
            cells: &mut [f64],
            other: &[f64],
            load: &[f64],
        ) {
            let left = other.as_chunks::<W>().0;
            let right = other[1..].as_chunks::<W>().0;
            for ((((pair, cell), l), r), h) in pairs
                .iter_mut()
                .zip(cells.as_chunks_mut::<W>().0)
                .zip(left)
                .zip(right)
                .zip(load.as_chunks::<W>().0)
            {
                pair.step::<SERIES>(cell, l, r, h);
            }
        }

        #[inline(always)]
        fn step<const SERIES: bool>(
            &mut self,
            cells: &mut [f64; W],
            left: &[f64; W],
            right: &[f64; W],
            load: &[f64; W],
        ) {
            let y = *cells;
            let loss = self.loss(y);
            let mut dy = std::array::from_fn(|k| {
                let d = left[k] - right[k];
                let force = if SERIES {
                    d - load[k] * y[k]
                } else {
                    d - load[k]
                };
                self.gain[k] * force + loss[k]
            });
            if SERIES && load.iter().any(|&h| h.to_bits() != 0) {
                for k in 0..W {
                    dy[k] /= 1.0 + 0.5 * self.gain[k] * load[k];
                }
            }
            *cells = self.integrate(y, dy);
        }
    }
}

pub(crate) struct Column {
    paired: [Vec<lanes::Pair>; 2],
    p: Vec<f64>,
    q: Vec<f64>,
    nodes: Vec<Storage>,
    edges: Vec<Storage>,
    drive: Vec<f64>,
    shunt: Vec<f64>,
    /// Force along the duct on the air of each cell, over its section, Pa.
    /// Counted from the closed end, as a fan or a mixing jet exerts it.
    pub thrust: Vec<f64>,
    still: Vec<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    rings: Vec<sleeve::Ring>,
    memory: f64,
    branches: Vec<Branch>,
    exterior: Option<Exterior>,
    bell: Bell,
    low_ka: Option<Rim>,
    pub bell_flow: f64,
    pub bell_incident: f64,
}

impl Column {
    pub fn new(profile: &Profile, cells: usize, dt: f64, setup: crate::Setup) -> Self {
        let dx = profile.length / cells as f64;
        let gas = |x| {
            if setup.room_air {
                Gas::room()
            } else {
                profile.medium(x)
            }
        };
        let mut series = vec![0.0; cells];
        let branches = profile.holes[..profile.ports]
            .iter()
            .map(|&h| Branch::new(h, gas(h.x), dx, dt, setup, &mut series))
            .collect();
        // Approximate the first-mode period by four transits of the
        // closed-open tube, with no note labels or keyed time constants.
        let period = (0..cells)
            .map(|i| 4.0 * dx / gas((i as f64 + 0.5) * dx).c())
            .sum::<f64>();
        let memory = -(-dt / period).exp_m1();
        let mut nodes = Vec::with_capacity(cells + 1);
        let mut edges = Vec::with_capacity(cells);
        for i in 0..=cells {
            let x = i as f64 * dx;
            let air = gas(x);
            let volume = profile.integrals(x - 0.5 * dx, x + 0.5 * dx).0;
            let span = if i == 0 || i == cells { 0.5 * dx } else { dx };
            let r = (volume / (PI * span)).sqrt();
            // Keep the actual volume. Only the wall diffusion time
            // changes when the section is flattened.
            let r = profile.oval_loss(x).map_or(r, |(wall, _)| r / wall.sqrt());
            nodes.push(Storage::shunt(volume / air.bulk, r, air, dt, 1.0));
        }
        for (i, extra) in series.into_iter().enumerate() {
            let x = i as f64 * dx;
            let air = gas(x + 0.5 * dx);
            let (v, inv) = profile.integrals(x, x + dx);
            let r = (v / (PI * dx)).sqrt();
            let inertance = air.density * inv + extra;
            assert!(inertance > 0.0);
            if let Some((wall, dc)) = profile.oval_loss(x + 0.5 * dx) {
                let wetted = air.density * inv / inertance;
                let inv_tau = air.nu / (r * r);
                edges.push(Storage::new(
                    inertance,
                    dt,
                    &spectrum::SERIES,
                    inv_tau * wall,
                    wetted / 3.,
                    8. * wetted * inv_tau * dc,
                ));
                continue;
            }
            edges.push(Storage::series(
                inertance,
                r,
                air,
                dt,
                air.density * inv / inertance,
            ));
        }
        let r = profile.pieces.last().unwrap().r1;
        let bell = Bell::new(r, dt);
        let low_ka = (!setup.broadband_bell).then(|| Rim::new(r, 0.6133 * r, 0.25, dt));
        let drive = if setup.tapered_chamber {
            profile.window_weights(dx)
        } else {
            vec![1.]
        };
        Self {
            paired: [
                lanes::Pair::pack(&edges),
                lanes::Pair::pack(&nodes[drive.len()..cells]),
            ],
            p: vec![0.; cells + 1],
            q: vec![0.; cells],
            nodes,
            edges,
            drive,
            branches,
            exterior: setup.interaction.then(|| Exterior::new(&profile.holes, dt)),
            memory,
            shunt: vec![0.; cells + 1],
            thrust: Vec::new(),
            still: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            rings: Vec::new(),
            bell,
            low_ka,
            bell_flow: 0.0,
            bell_incident: 0.0,
        }
    }

    /// Cells of the resolved pocket in which an entering jet mixes. Zero
    /// where the inflow meets a single node.
    pub fn pocket(&self) -> usize {
        self.drive.len() - 1
    }

    /// Let forces act on the air of the first cells, all zero until set.
    pub fn expose(&mut self, cells: usize) {
        assert!(cells <= self.edges.len());
        self.thrust = vec![0.; cells];
        self.still = vec![0.; cells];
    }

    /// The part of those forces that the inflow itself meets, Pa. The port
    /// spreads one entering stream over the pocket. What joins the column
    /// beyond a cell has crossed that cell's force on its way there.
    pub fn crossed(&self) -> f64 {
        let mut beyond = 1.;
        self.thrust
            .iter()
            .zip(&self.drive)
            .map(|(&push, &joined)| {
                beyond -= joined;
                push * beyond
            })
            .sum()
    }

    #[inline(always)]
    fn use_paired(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.rings.is_empty()
        }
        #[cfg(target_arch = "wasm32")]
        {
            true
        }
    }

    pub fn pressure(&self, index: usize) -> f64 {
        if self.use_paired() {
            self.p[index]
        } else {
            self.nodes[index].y
        }
    }

    pub fn axial_flow(&self, edge: usize) -> f64 {
        if self.use_paired() {
            self.q[edge]
        } else {
            self.edges[edge].y
        }
    }

    pub fn flow(&self, index: usize) -> f64 {
        self.branches.get(index).map_or(0., |h| h.emitted)
    }

    pub fn chimney_pressure(&self, index: usize) -> f64 {
        self.branches[index].pressure.y
    }

    /// One exchange with the inlet law. The returned source pressure is a
    /// midpoint value, conjugate to the incoming volume flow at this step.
    #[inline]
    pub fn step(
        &mut self,
        lifts: &[f64; HOLES],
        inlet: impl FnOnce(f64, f64) -> Option<f64>,
    ) -> Option<f64> {
        // Scatter equal half-series resistances as for the reactive
        // length correction. Midpoint drag cannot do positive work.
        self.shunt.fill(0.0);
        for (hole, &lift) in self.branches.iter().zip(lifts) {
            if lift == 0.0 {
                continue;
            }
            let half = 0.5 * hole.series_drag * hole.speed_squared.sqrt();
            let (i, t) = (hole.node, hole.fraction);
            self.shunt[i - 1] += half * (1.0 - t);
            self.shunt[i] += half;
            self.shunt[i + 1] += half * t;
        }
        let paired = self.use_paired();
        // A force on the air of cell i is a pressure step across its
        // momentum edge. Carry the steps as one potential that is zero
        // beyond the last of them. The flow equation alone sees it.
        let mut head = 0.;
        for i in (0..self.thrust.len()).rev() {
            head += self.thrust[i];
            let p = if paired {
                &mut self.p[i]
            } else {
                &mut self.nodes[i].y
            };
            self.still[i] = *p;
            *p += head;
        }
        if paired {
            lanes::Pair::sweep::<true>(&mut self.paired[0], &mut self.q, &self.p, &self.shunt);
            let e_tail = lanes::W * self.paired[0].len();
            for i in e_tail..self.edges.len() {
                let edge = &mut self.edges[i];
                let load = self.shunt[i];
                let delta = (edge.gain * (self.p[i] - self.p[i + 1] - load * edge.y) + edge.loss())
                    / (1.0 + 0.5 * edge.gain * load);
                edge.advance(delta);
                self.q[i] = edge.y;
            }
        } else {
            for ((edge, pair), &load) in self
                .edges
                .iter_mut()
                .zip(self.nodes.windows(2))
                .zip(&self.shunt)
            {
                let delta = (edge.gain * (pair[0].y - pair[1].y - load * edge.y) + edge.loss())
                    / (1.0 + 0.5 * edge.gain * load);
                edge.advance(delta);
            }
        }
        for (i, &p) in self.still.iter().enumerate() {
            if paired {
                self.p[i] = p;
            } else {
                self.nodes[i].y = p;
            }
        }
        self.shunt.fill(0.0);
        let radiation = self
            .exterior
            .as_ref()
            .map_or([0.; HOLES], |r| r.pressure(lifts));
        let mut flows = [0.; HOLES];
        for (j, (hole, &lift)) in self.branches.iter_mut().zip(lifts).enumerate() {
            let (i, t) = (hole.node, hole.fraction);
            let p = if paired {
                (1.0 - t) * self.p[i] + t * self.p[i + 1]
            } else {
                (1.0 - t) * self.nodes[i].y + t * self.nodes[i + 1].y
            };
            let (mut incoming, mut emitted) = (0., 0.);
            for _ in 0..hole.substeps {
                flows[j] = hole.step(p, lift, self.memory / hole.substeps as f64, radiation[j]);
                incoming += hole.incoming.y;
                emitted += hole.out.y;
            }
            incoming /= hole.substeps as f64;
            hole.emitted = emitted / hole.substeps as f64;
            // Scatter flow with the transpose of the pressure interpolant:
            // the power taken from both nodes is exactly p * incoming.
            self.shunt[i] += (1.0 - t) * incoming;
            self.shunt[i + 1] += t * incoming;
        }
        if let Some(r) = &mut self.exterior {
            r.emit(&flows);
        }
        // Work-conjugate pressure/flow transfer. The jet and moving reed
        // see a common port. Eliminate all its nodes before the reed solve.
        let mut pressure = 0.;
        let mut impedance = 0.;
        let mut prev = 0.;
        for (i, &a) in self.drive.iter().enumerate() {
            let node = &self.nodes[i];
            let free = node.loss() + node.gain * (prev - self.axial_flow(i) - self.shunt[i]);
            prev = self.axial_flow(i);
            self.shunt[i] = free;
            pressure += a * (node.y + 0.5 * free);
            impedance += 0.5 * node.gain * a * a;
        }
        let q = inlet(pressure, impedance)?;
        let mut source = 0.;
        for (i, &a) in self.drive.iter().enumerate() {
            let node = &mut self.nodes[i];
            let dp = self.shunt[i] + node.gain * a * q;
            source += a * (node.y + 0.5 * dp);
            node.advance(dp);
            if paired {
                self.p[i] = node.y;
            }
        }
        let n = self.drive.len();
        if paired {
            lanes::Pair::sweep::<false>(
                &mut self.paired[1],
                &mut self.p[n..],
                &self.q[n - 1..],
                &self.shunt[n..],
            );
            let tail_start = n + lanes::W * self.paired[1].len();
            for i in tail_start..self.edges.len() {
                let c = &mut self.nodes[i];
                c.advance(c.gain * (self.q[i - 1] - self.q[i] - self.shunt[i]) + c.loss());
                self.p[i] = c.y;
            }
        } else {
            // An optional compliant lining occupies the tail of the
            // interior nodes. Keep the rigid sweep branch-free.
            #[cfg(not(target_arch = "wasm32"))]
            let rigid_end = self.edges.len() - self.rings.len();
            #[cfg(target_arch = "wasm32")]
            let rigid_end = self.edges.len();
            for ((cell, edges), hole) in self.nodes[n..rigid_end]
                .iter_mut()
                .zip(self.edges[n - 1..].windows(2))
                .zip(&self.shunt[n..])
            {
                let dp = cell.gain * (edges[0].y - edges[1].y - hole) + cell.loss();
                cell.advance(dp);
            }
            #[cfg(not(target_arch = "wasm32"))]
            for (j, ring) in self.rings.iter_mut().enumerate() {
                let i = rigid_end + j;
                let cell = &mut self.nodes[i];
                let net = self.edges[i - 1].y - self.edges[i].y - self.shunt[i];
                let dp = cell.gain * net + cell.loss();
                cell.advance(ring.load(cell.y, dp));
            }
        }
        let incoming = self.axial_flow(self.edges.len() - 1);
        let end = self.nodes.last_mut().unwrap();
        let dp;
        if let Some(rim) = &mut self.low_ka {
            rim.flow += rim.mass_step * end.y;
            let net = incoming - rim.flow - end.y / rim.resistance;
            dp = (end.gain * net + end.loss()) / (1.0 + 0.5 * end.gain / rim.resistance);
            self.bell_flow = rim.flow + (end.y + 0.5 * dp) / rim.resistance;
        } else {
            let g = self.bell.conductance;
            let net = incoming - self.bell.history - g * end.y;
            dp = (end.gain * net + end.loss()) / (1.0 + 0.5 * end.gain * g);
            self.bell_flow = self.bell.accept(end.y + 0.5 * dp);
        }
        // Twice the incident plane wave expressed as volume flow.
        self.bell_incident = self.bell_flow + self.bell.characteristic * (end.y + 0.5 * dp);
        end.advance(dp);
        if paired {
            *self.p.last_mut().unwrap() = end.y;
        }
        Some(source)
    }
}

#[cfg(test)]
mod fused_diffusive_lane_tests {
    use super::*;

    fn next_rand(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) as f64 / u64::MAX as f64) * 2.0 - 1.0
    }

    #[test]
    fn fused_paired_column_sweeps_match_scalar_storage_bitwise_on_1000_random_inputs() {
        let gas = Gas::room();
        let dt = 1.0 / (48_000.0 * 6.0);
        let n_cells = 16;
        let mut scalar_edges: Vec<Storage> = (0..n_cells)
            .map(|i| {
                let r = 0.004 + 0.0005 * i as f64;
                let area = PI * r * r;
                Storage::series(gas.density * 0.002 / area, r, gas, dt, 0.95)
            })
            .collect();
        let mut scalar_nodes: Vec<Storage> = (0..n_cells)
            .map(|i| {
                let r = 0.004 + 0.0005 * i as f64;
                let vol = PI * r * r * 0.002;
                Storage::shunt(vol / gas.bulk, r, gas, dt, 1.0)
            })
            .collect();
        let mut paired_edges = lanes::Pair::pack(&scalar_edges);
        let mut paired_nodes = lanes::Pair::pack(&scalar_nodes);
        let mut q = vec![0.0; n_cells];
        let mut p = vec![0.0; n_cells + 1];
        let mut seed = 0x243f_6a88_85a3_08d3_u64;

        for step in 0..1_000 {
            let p_in: Vec<f64> = (0..=n_cells).map(|_| 500.0 * next_rand(&mut seed)).collect();
            let series_load: Vec<f64> = (0..n_cells)
                .map(|i| {
                    if (step + i) % 5 == 0 {
                        1.0e5 * (next_rand(&mut seed) + 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            let shunt_load: Vec<f64> = (0..n_cells)
                .map(|_| 1.0e-5 * next_rand(&mut seed))
                .collect();

            // Scalar reference: series edges
            for i in 0..n_cells {
                let load = series_load[i];
                let e = &mut scalar_edges[i];
                let delta = (e.gain * (p_in[i] - p_in[i + 1] - load * e.y) + e.loss())
                    / (1.0 + 0.5 * e.gain * load);
                e.advance(delta);
            }
            // Fused lane sweep: series edges
            lanes::Pair::sweep::<true>(&mut paired_edges, &mut q, &p_in, &series_load);
            for i in 0..n_cells {
                assert_eq!(
                    q[i].to_bits(),
                    scalar_edges[i].y.to_bits(),
                    "series edge mismatch at step {step} cell {i}"
                );
            }

            // Scalar reference: shunt nodes
            let q_in: Vec<f64> = (0..=n_cells).map(|_| 1.0e-4 * next_rand(&mut seed)).collect();
            for i in 0..n_cells {
                let c = &mut scalar_nodes[i];
                let dp = c.gain * (q_in[i] - q_in[i + 1] - shunt_load[i]) + c.loss();
                c.advance(dp);
            }
            // Fused lane sweep: shunt nodes
            lanes::Pair::sweep::<false>(&mut paired_nodes, &mut p[..n_cells], &q_in, &shunt_load);
            for i in 0..n_cells {
                assert_eq!(
                    p[i].to_bits(),
                    scalar_nodes[i].y.to_bits(),
                    "shunt node mismatch at step {step} cell {i}"
                );
            }
        }
    }

    #[test]
    fn fused_airway_pairs_match_scalar_tract_bitwise_on_1000_random_inputs() {
        let gas = Gas::room();
        let dt = 1.0 / (48_000.0 * 6.0);
        let mut fused = Tract::new(gas, dt, Voicing::Open, true).expect("mri tract");
        let mut scalar = Tract::new(gas, dt, Voicing::Open, true).expect("mri tract");
        assert!(fused.pairs.is_some());
        scalar.pairs = None;

        let mut seed = 0x1319_8a2e_0370_7344_u64;
        for step in 0..1_000 {
            // A stretch with forces on the air, new ones at every step.
            for tract in [&mut fused, &mut scalar] {
                tract.thrust.clear();
            }
            if (300..700).contains(&step) {
                for _ in 0..fused.areas.len() {
                    let push = 5.0 * next_rand(&mut seed);
                    fused.thrust.push(push);
                    scalar.thrust.push(push);
                }
            }
            let (p_f, z_f) = fused.prepare(dt);
            let (p_s, z_s) = scalar.prepare(dt);
            assert_eq!(p_f.to_bits(), p_s.to_bits(), "tract pressure mismatch at step {step}");
            assert_eq!(z_f.to_bits(), z_s.to_bits(), "tract impedance mismatch at step {step}");
            let flow = 2.0e-4 * next_rand(&mut seed);
            fused.accept(flow);
            scalar.accept(flow);
            for i in 0..scalar.cells.len() {
                assert_eq!(
                    fused.cell_pressure(i).to_bits(),
                    scalar.cell_pressure(i).to_bits(),
                    "cell pressure mismatch at step {step} cell {i}"
                );
                assert_eq!(
                    fused.path_flow(i).to_bits(),
                    scalar.path_flow(i).to_bits(),
                    "path flow mismatch at step {step} edge {i}"
                );
            }
        }
    }

    #[test]
    fn g1_fans_in_a_closed_duct_hold_their_static_pressure() {
        // Two fans in a duct shut at its far end, the second blowing back.
        // At rest each has raised the pressure beyond it and nowhere else.
        let dt = 1.0 / (48_000.0 * 6.0);
        let mut duct = Tract::new(Gas::room(), dt, Voicing::Open, true).expect("mri tract");
        duct.thrust = vec![0.; duct.areas.len()];
        duct.thrust[12] = 3.;
        duct.thrust[30] = -1.;
        let settle = |duct: &mut Tract| {
            for _ in 0..144_000 {
                duct.prepare(dt);
                duct.accept(0.);
            }
        };
        settle(&mut duct);
        for i in 0..duct.areas.len() {
            let expected = [0., 3., 2.][usize::from(i >= 12) + usize::from(i >= 30)];
            let p = duct.cell_pressure(duct.glottis_edge + i);
            assert!((p - expected).abs() < 0.003, "cell {i}: {p} Pa");
        }
        // Switched off, the air comes to rest again.
        duct.thrust.clear();
        settle(&mut duct);
        for i in 0..duct.cells.len() {
            assert!(duct.cell_pressure(i).abs() < 0.003);
        }
    }
}
