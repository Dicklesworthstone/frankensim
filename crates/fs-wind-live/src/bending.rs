//! Nonuniform Euler–Bernoulli cantilever, contacting the curved lay along
//! its length. Positive deflection is towards the facing. The hydrodynamic
//! port uses actual integrated blade velocity, never an inferred tip area.
//! Avanzini & van Walstijn (2004), Eqs. 1, 5, 6, 8 and Table I, with the
//! selected blade cross section and material. See CONTRACT.md.
use super::blade::Cut;
use super::profile::Profile;
use super::reed::{Reading, Slit, Touch};

pub const N: usize = 34;
const TIP: usize = N - 1;
type Row = [f64; N];
const ZERO: Row = [0.; N];
const DX: f64 = 0.034 / N as f64;
const ETA: f64 = 6e-7;
pub(super) const MIN_REST: f64 = 0.00025;
const STEP: f64 = 0.000025;

// Symmetric pentadiagonal stiffness built from the curvature energy.
#[derive(Clone, Copy)]
struct Bands {
    main: Row,
    near: Row,
    far: Row,
}
impl Bands {
    fn times(&self, x: &Row) -> Row {
        let mut y = ZERO;
        for i in 0..N {
            y[i] += self.main[i] * x[i];
            if i + 1 < N {
                y[i] += self.near[i] * x[i + 1];
                y[i + 1] += self.near[i] * x[i];
            }
            if i + 2 < N {
                y[i] += self.far[i] * x[i + 2];
                y[i + 2] += self.far[i] * x[i];
            }
        }
        y
    }

    // Eliminate two loads together. Pressure remains a free variable
    // until the nonlinear slot and both air columns agree on one flow.
    fn solve(mut self, mut a: Row, mut b: Row) -> (Row, Row) {
        for i in 0..N {
            let inv = self.main[i].recip();
            a[i] *= inv;
            b[i] *= inv;
            let u = self.near[i];
            let v = self.far[i];
            self.near[i] *= inv;
            self.far[i] *= inv;
            if i + 1 < N {
                self.main[i + 1] -= u * self.near[i];
                self.near[i + 1] -= u * self.far[i];
                a[i + 1] -= u * a[i];
                b[i + 1] -= u * b[i];
            }
            if i + 2 < N {
                self.main[i + 2] -= v * self.far[i];
                a[i + 2] -= v * a[i];
                b[i + 2] -= v * b[i];
            }
        }
        for i in (0..TIP).rev() {
            a[i] -= self.near[i] * a[i + 1];
            b[i] -= self.near[i] * b[i + 1];
            if i + 2 < N {
                a[i] -= self.far[i] * a[i + 2];
                b[i] -= self.far[i] * b[i + 2];
            }
        }
        (a, b)
    }
}

pub(crate) struct Beam {
    pub area: f64,
    pub tongue: f64,
    pub minimum_rest: f64,
    pub lip_start: f64,
    pub lip_end: f64,
    dt: f64,
    eta: f64,
    k: Bands,
    mass: Row,
    fluid: Row,
    lip: Row,
    facing: Row,
    seat: Row,
    air: Row,
    patch: Row,
    phi: Row,
    thickness: Row,
    controls: [f64; 17],
    equilibrium: Row,
    lip_origin: f64,
    y: Row,
    speed: Row,
    touching: [bool; N],
    added: f64,
    pub gap: Row,
    pub reaction: Row,
}

impl Beam {
    /// Displacement toward the facing at the two soft contacts, in m.
    /// Use the same spatial weights that distribute tongue force and
    /// lip support. These are displacements from the preloaded state.
    #[cfg(all(target_arch = "wasm32", not(feature = "fine-grid")))]
    pub(crate) fn bearing_motion(&self) -> [f64; 2] {
        let mut tip = 0.;
        let mut lip = 0.;
        let mut stiffness = 0.;
        for i in 0..N {
            tip += self.patch[i] * self.y[i];
            lip += self.lip[i] * self.y[i];
            stiffness += self.lip[i];
        }
        [tip, lip / stiffness]
    }

    pub fn new(p: &Profile, dt: f64, lip_center_m: Option<f64>) -> Option<Self> {
        let blade = &p.blade;
        let (young, density) = match blade.cut {
            // Table I. The authors fitted E to their 1.4 kHz free reed.
            Cut::Plasticover => (5.6e9, 500.),
            // Three-point bending of soaked cane (doi:10.3390/ma13204566).
            // Water-saturated cane density proxy (Bucur 2019, Table 4).
            Cut::Cane => (3.1e9, 1078.),
            // Yoshinaga et al. (2024), Table 1, Eq. 4 and 8. For the
            // lip use their 1D text dimensions, not Fig. 1's arrow.
            Cut::Forestone => (5.5e9, 1140.),
        };
        let (young, density) = blade
            .alloy
            .map_or((young, density), |g| (g.young, g.density));
        let synthetic = blade.cut == Cut::Forestone;
        let (mut start_lip, mut end_lip, stiffness) = if synthetic {
            (0.009, 0.014, 1.7e5)
        } else {
            (0.0075, 0.0165, 6.5e4)
        };
        if let Some(center) = lip_center_m {
            // Translate the whole support. Do not alter stiffness, damping
            // or the player's requested zero-pressure opening to match a note.
            let half = 0.5 * (end_lip - start_lip);
            start_lip = center - half;
            end_lip = center + half;
            if !(0.003..=0.015).contains(&start_lip) {
                return None;
            }
        }
        let mut b = Self {
            area: 0.,
            tongue: 0.,
            minimum_rest: MIN_REST,
            lip_start: start_lip,
            lip_end: end_lip,
            dt,
            eta: ETA,
            k: Bands {
                main: ZERO,
                near: ZERO,
                far: ZERO,
            },
            mass: ZERO,
            fluid: ZERO,
            lip: ZERO,
            facing: ZERO,
            seat: ZERO,
            air: ZERO,
            patch: ZERO,
            phi: ZERO,
            thickness: ZERO,
            controls: [0.; 17],
            equilibrium: ZERO,
            lip_origin: 0.,
            y: ZERO,
            speed: ZERO,
            touching: [false; N],
            added: 0.,
            gap: ZERO,
            reaction: ZERO,
        };
        // The clamp is eliminated. Its half cell imposes zero slope by a
        // reflected ghost point. The last cell carries no applied moment.
        b.k.main[0] = 2. * young * blade.section(0.034)[1] / DX.powi(3);
        let mut remaining = blade.patch;
        for i in (0..N).rev() {
            let x = (TIP - i) as f64 * DX;
            let start = (x - 0.5 * DX).max(0.);
            let end = x + 0.5 * DX;
            let step = end - start;
            let center = 0.5 * (start + end);
            let lip = ((end.min(end_lip) - start.max(start_lip)).max(0.)).min(step);
            let active = 2. * blade.half_width(center) * step;
            b.air[i] = active;
            b.patch[i] = active.min(remaining) / blade.patch;
            remaining = (remaining - active).max(0.);
            b.phi[i] = blade.displacement(x);
            b.area += active * b.phi[i];
            b.tongue += b.patch[i] * b.phi[i];
            b.mass[i] = density * blade.section(center)[0] * step;
            // Keep external drag per wetted length when the solid changes.
            let wet = blade.alloy.map_or(b.mass[i], |g| {
                b.mass[i] * 1140. / (density * g.gauge * g.area)
            });
            b.fluid[i] = wet
                * if synthetic {
                    4000.
                } else {
                    100. + 16_000. * lip / step
                };
            b.facing[i] = blade.facing(x);
            b.seat[i] = 1e8 * step;
            b.lip[i] = stiffness * lip;
            b.thickness[i] = blade.thickness(x, 0.);
            if i == TIP {
                continue;
            }
            let k = young * blade.section(x)[1] / DX.powi(3);
            b.k.main[i] += 4. * k;
            b.k.main[i + 1] += k;
            b.k.near[i] -= 2. * k;
            if i > 0 {
                b.k.main[i - 1] += k;
                b.k.near[i - 1] -= 2. * k;
                b.k.far[i - 1] += k;
            }
        }
        if let Some(g) = blade.alloy {
            // Kelvin–Voigt loss equals the card value at this blade's
            // first free bending mode. No bore or score frequency here.
            b.eta = g.loss / b.free_omega();
        }
        // Continue from the open end of the static response. When a new
        // contact acts as a pivot the tip can lift as the lip presses.
        // Stop at the first fold. Never jump to the high-force branch.
        for i in (0..b.controls.len()).rev() {
            let gap = MIN_REST + i as f64 * STEP;
            let trial = b.statics(Some(gap), 0.);
            if let Some((y, pos)) = trial
                && b.controls.get(i + 1).is_none_or(|&prev| pos > prev)
            {
                b.controls[i] = pos;
                b.touching = std::array::from_fn(|j| y[j] > b.facing[j]);
            } else {
                if i + 2 >= b.controls.len() {
                    return None;
                }
                // Match a decimal control value entered in micrometres.
                b.minimum_rest = (250 + 25 * (i + 1)) as f64 / 1e6;
                break;
            }
        }
        b.lip_origin = b.lip_position(p.reed[0].max(b.minimum_rest));
        b.equilibrium = b.statics(None, 0.)?.0;
        b.touching = std::array::from_fn(|i| b.equilibrium[i] > b.facing[i]);
        Some(b)
    }

    pub(super) fn blade_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    pub(super) fn free_omega(&self) -> f64 {
        let mut u = [1.; N];
        let mut omega_sq = 0.;
        for _ in 0..16 {
            let mu = std::array::from_fn(|i| self.mass[i] * u[i]);
            let (v, _) = self.k.solve(mu, ZERO);
            omega_sq = v[TIP].recip();
            u = v.map(|x| x * omega_sq);
        }
        omega_sq.sqrt()
    }

    fn lip_position(&self, gap: f64) -> f64 {
        let q = ((gap - MIN_REST) / STEP).clamp(0., 16.);
        let i = (q as usize).min(15);
        self.controls[i] + (q - i as f64) * (self.controls[i + 1] - self.controls[i])
    }

    fn statics(&self, gap: Option<f64>, pressure: f64) -> Option<(Row, f64)> {
        let mut active = self.touching;
        for _ in 0..N {
            let mut a = self.k;
            let mut f = ZERO;
            for i in 0..N {
                let lay = if active[i] { self.seat[i] } else { 0. };
                a.main[i] += self.lip[i] + lay;
                f[i] =
                    pressure * self.air[i] + self.lip[i] * self.thickness[i] + lay * self.facing[i];
            }
            let (free, slope) = a.solve(f, self.lip);
            if gap.is_some() && slope[TIP] <= 0. {
                return None;
            }
            let pos = gap.map_or(self.lip_origin, |g| {
                (self.facing[TIP] - g - free[TIP]) / slope[TIP]
            });
            let y = std::array::from_fn(|i| free[i] + pos * slope[i]);
            let next = std::array::from_fn(|i| y[i] > self.facing[i]);
            if active == next {
                return Some((y, pos));
            }
            active = next;
        }
        None
    }

    /// Midpoint inertia, curvature, loss and lip force. Use the *end*
    /// penetration for unilateral contact, so spring work dominates the
    /// change of stored contact energy even on first impact or release.
    pub fn step(
        &mut self,
        slit: &Slit,
        drive: f64,
        z: f64,
        rest: f64,
        load: Touch,
        fluctuation: f64,
    ) -> Option<Reading> {
        let h = 0.5 * self.dt;
        let lip = self.lip_position(rest) - self.lip_origin;
        let elastic = self.k.times(&self.y);
        let mut matrix = self.k;
        let mut rhs = ZERO;
        let mut gaps = ZERO;
        let mut mass = 0.;
        for i in 0..N {
            let m = self.mass[i] + self.patch[i] * load.mass;
            let c = self.fluid[i] + self.patch[i] * load.drag;
            if load.mass > self.added {
                self.speed[i] *= (self.mass[i] + self.patch[i] * self.added) / m;
            }
            mass += m * self.phi[i] * self.phi[i];
            let gap0 = self.facing[i] - self.equilibrium[i];
            gaps[i] = gap0 - self.y[i];
            matrix.main[i] = m / h + c + (h + self.eta) * self.k.main[i] + h * self.lip[i];
            matrix.near[i] *= h + self.eta;
            matrix.far[i] *= h + self.eta;
            // Variables relative to the static equilibrium give exact
            // numerical silence even in the presence of a large preload.
            rhs[i] = m / h * self.speed[i] - elastic[i]
                + self.patch[i] * load.force
                + self.lip[i] * (lip - self.y[i])
                + self.seat[i] * (-gap0).max(0.);
        }
        self.added = load.mass;
        for _ in 0..10 {
            let mut a = matrix;
            let mut f = rhs;
            for i in 0..N {
                if self.touching[i] {
                    a.main[i] += self.dt * self.seat[i];
                    f[i] += self.seat[i] * gaps[i];
                }
            }
            let (v, d) = a.solve(f, self.air);
            let (mut flow, mut derivative) = (0., 0.);
            for i in 0..N {
                flow += self.air[i] * v[i];
                derivative += self.air[i] * d[i];
            }
            let (mut out, dp) = slit.solve(drive, z, fluctuation, |p| {
                let speed = v[TIP] + d[TIP] * p;
                // The lay may close only part of a rail. Use positive
                // clearances and their active pressure derivatives.
                let (mut area, mut da) = (0., 0.);
                if slit.has_rails() {
                    for (j, w) in slit.side_weights() {
                        let i = TIP - j;
                        let gap = gaps[i] - h * (v[i] + d[i] * p);
                        if gap > 0. {
                            area += w * gap;
                            da -= w * h * d[i];
                        }
                    }
                }
                (
                    Reading {
                        mass,
                        rail_gap: area / slit.span_mm,
                        gap: gaps[TIP] - h * speed,
                        velocity: -speed,
                        swept: flow + derivative * p,
                        pressure_force: -self.area * p,
                        tongue: -self.tongue * load.force,
                        ..Reading::default()
                    },
                    -h * d[TIP],
                    derivative,
                    da / slit.span_mm,
                )
            })?;
            let mid: Row = std::array::from_fn(|i| v[i] + d[i] * dp);
            let next = std::array::from_fn(|i| gaps[i] < self.dt * mid[i]);
            if self.touching != next {
                self.touching = next;
                continue;
            }
            // Project the actual forces onto one common unit-tip shape
            // for display. No projection is used for the sound.
            let kv = self.k.times(&mid);
            for i in 0..N {
                let shape = self.phi[i];
                // Absolute load on the blade at the same midpoint as the
                // spring term, including the preload cancelled in the solve.
                let position = self.equilibrium[i] + self.y[i] + h * mid[i];
                out.lip_force +=
                    self.lip[i] * (self.thickness[i] + self.lip_origin + lip - position);
                out.spring +=
                    shape * (elastic[i] + h * kv[i] + self.lip[i] * (self.y[i] + h * mid[i] - lip));
                out.damping += shape
                    * ((self.fluid[i] + self.patch[i] * load.drag) * mid[i] + self.eta * kv[i]);
                self.gap[i] = gaps[i] - h * mid[i];
                self.reaction[i] = self.seat[i] * (self.dt * mid[i] - gaps[i]).max(0.);
                out.contact += shape
                    * (self.reaction[i]
                        - self.seat[i] * (self.equilibrium[i] - self.facing[i]).max(0.));
                self.y[i] += self.dt * mid[i];
                self.speed[i] = 2. * mid[i] - self.speed[i];
            }
            return Some(out);
        }
        None
    }
}

// G1: the free 34 mm specimen, before fitting the lip or touching the lay.
// Independent Rayleigh–Ritz calculation: integrate Legendre polynomials
// twice from the clamp to approximate displacement, and apply 48-point
// Gauss quadrature to EI y''² and rho A y². Degrees 15 and 23 agree
// within 0.001 Hz. The paper's 1.4 kHz was used to fit E, so this checks
// the discretisation and the taper, not independent material validity.
#[test]
fn free_reed_resonance() {
    // Forestone, Eq. 7 and Table 1. Rayleigh–Ritz with 64 points,
    // 14 and 22 basis functions gives 724.73926 and 724.73916 Hz.
    for (cut, target) in [(Cut::Plasticover, 1410.835), (Cut::Forestone, 724.739)] {
        let mut profile = crate::profile::ORIGINAL.lower(false);
        profile.blade.select_cut(cut);
        let b = Beam::new(&profile, crate::DT, None).unwrap();
        let hz = b.free_omega() / std::f64::consts::TAU;
        assert!((hz - target).abs() < 1., "{hz} Hz");
    }
}

// G0/G1. The static problem contains no time discretisation or fluid solver.
// Compare the driven response to it, and check both virtual work identities
// at every sample including changes in the set of contacting sections.
#[test]
fn cantilever_balance_and_swept_volume() {
    use crate::{ReedModel, Setup, Voice, profile};
    for description in [profile::ORIGINAL, profile::HYBRID.yamaha_4c()] {
        for reed_model in [
            ReedModel::Bending,
            ReedModel::Plasticover,
            ReedModel::Forestone,
        ] {
            for lip_center_m in [None, Some(0.010)] {
                let mut voice = Voice::new(Setup {
                    description,
                    reed_model,
                    lip_center_m,
                    ..Setup::default()
                })
                .unwrap();
                check_load(&mut voice);
            }
        }
    }
}

#[cfg(test)]
fn check_load(voice: &mut crate::Voice) {
    use crate::DT;
    let reed = &mut voice.reed;
    let rest = reed.rest;
    let quiet = reed.step(0., 0., rest, 0., 0.).unwrap();
    assert_eq!(
        (quiet.velocity, quiet.jet, quiet.swept, quiet.resultant()),
        (0., 0., 0., 0.)
    );
    assert!((quiet.gap - rest).abs() < 1e-12);
    let beam = reed.beam.as_mut().unwrap();
    let preload: f64 = (0..N)
        .map(|j| beam.lip[j] * (beam.lip_origin + beam.thickness[j] - beam.equilibrium[j]))
        .sum();
    assert!(preload > 0. && (quiet.lip_force - preload).abs() < 1e-12);
    let origin = beam.lip_origin;
    let mut last = f64::INFINITY;
    for j in 0..beam.controls.len() {
        let gap = (250 + 25 * j) as f64 / 1e6;
        if gap < beam.minimum_rest {
            continue;
        }
        let pos = beam.lip_position(gap);
        assert!(pos < last);
        last = pos;
        // Check static force balance independently of the controlled tip
        // solve, including traversal in the opposite direction.
        beam.lip_origin = pos;
        let (y, _) = beam.statics(None, 0.).unwrap();
        assert!((beam.facing[TIP] - y[TIP] - gap).abs() < 1e-12);
    }
    beam.lip_origin = origin;
    let (target, _) = beam.statics(None, 1000.).unwrap();
    let loaded = beam.facing[TIP] - target[TIP];
    assert!((0.0..rest).contains(&loaded));
    let mut changed = false;
    for i in 0..8000 * crate::RESOLUTION {
        let beam = reed.beam.as_ref().unwrap();
        let (old_speed, old_y, old_set) = (beam.speed, beam.y, beam.touching);
        let s = reed
            .step(
                if i < 100 * crate::RESOLUTION {
                    5000.
                } else {
                    1000.
                },
                0.,
                rest,
                0.,
                0.,
            )
            .unwrap();
        let beam = reed.beam.as_ref().unwrap();
        changed |= old_set != beam.touching;
        let force: f64 = (0..N)
            .map(|j| beam.mass[j] * beam.phi[j] * (old_speed[j] - beam.speed[j]) / DT)
            .sum();
        let swept: f64 = (0..N)
            .map(|j| beam.air[j] * (beam.y[j] - old_y[j]) / DT)
            .sum();
        assert!((force - s.resultant()).abs() < 1e-9);
        assert!((swept - s.swept).abs() < 1e-14);
        assert_eq!(s.gap, beam.gap[TIP]);
    }
    assert!(changed);
    let actual = reed.beam.as_ref().unwrap().gap[TIP];
    assert!((actual - loaded).abs() < 1e-8, "{actual} vs {loaded}");
}
