//! Woodhouse–Galluzzo sliding film with bounded memory. A logarithmic
//! quadrature of diffusion rates replaces the complete Green history.
//! This reduction is for sliding patches on reciprocal supports.
//! It does not replace the full history owner's calibration or bounds.
use std::f64::consts::PI;

#[path = "coupled_patches.rs"]
pub mod coupled_patches;

const N: usize = 36;
const GRID: usize = 1024;

// Eq. 13, shared by the instantaneous and thermally resolved owners.
pub(crate) const COEFFICIENT: f64 = 0.2;
pub(crate) const OFFSET_M_S: f64 = 0.011;
pub(crate) const EXPONENT: f64 = 0.4;

/// Steady coefficient at a sliding speed in m/s. The empirical fit
/// extrapolates above 0.3 m/s and provides no dynamic friction by itself.
#[must_use]
pub fn steady(speed: f64) -> f64 {
    COEFFICIENT * (speed.abs() + OFFSET_M_S).powf(-EXPONENT)
}

/// Thermal inputs for a circular layer between two half spaces.
/// The area varies linearly with load. Effusivity is sqrt(k ρ c).
#[derive(Clone, Copy, Debug)]
pub struct Layer {
    /// Radius at one newton, in metres.
    pub radius_m: f64,
    /// Areal heat capacity of the deforming layer in J/(m² K).
    pub capacity: f64,
    /// Stationary and moving solid effusivities in W √s/(m² K).
    pub effusivity: [f64; 2],
}

impl Layer {
    /// Galluzzo et al. (2017), Table 2 and Woodhouse (2003), Table I.
    /// Infer moving effusivity from the 26.2 K rise where steady and
    /// transient curves cross. The active film is 1 µm thick.
    #[must_use]
    pub fn reference() -> Self {
        let radius_m = 250e-6;
        let capacity = 1010. * 250. * 1e-6;
        let pressure = 1. / (PI * radius_m * radius_m);
        let ratio = 0.4_f64.powf(2.5);
        let v = (0.27 * ratio - OFFSET_M_S) / (1. - ratio);
        let moving = (pressure * steady(v) / 26.2 - capacity / (PI * radius_m))
            * (8. * radius_m * v / 3.).sqrt();
        Self {
            radius_m,
            capacity,
            effusivity: [(1.4_f64 * 3000. * 1000.).sqrt(), moving],
        }
    }

    fn pressure(self) -> f64 {
        1. / (PI * self.radius_m * self.radius_m)
    }

    /// Steady moving-layer temperature rise above ambient in K, with
    /// the stationary half space thermally equilibrated.
    #[must_use]
    pub fn equilibrium(self, speed: f64) -> f64 {
        let root = speed.abs().sqrt();
        self.pressure() * steady(speed) * root
            / (self.capacity * root / (PI * self.radius_m)
                + self.effusivity[1] * (3. / (8. * self.radius_m)).sqrt())
    }
}

/// Prepared shifted-power law with bounded diffusive storage.
pub struct Law {
    rate: f64,
    layer: Layer,
    pressure: f64,
    drag: [[f64; 2]; 9 * 32],
    strength: [f64; GRID + 1],
    scale: f64,
    rates: [(f64, f64, f64); N],
    cooling_diag: f64,
}

// Share a midpoint while adjacent grid indices have the same bracket.
// Only the indices need to be ordered, even if the curve turns back.
fn bisect_grid(
    out: &mut [f64],
    first: usize,
    mut lo: f64,
    mut hi: f64,
    steps: usize,
    scaled: &impl Fn(f64) -> f64,
) {
    let last = first + out.len() - 1;
    for remaining in (0..steps).rev() {
        let mid = (lo + hi) * 0.5;
        let x = scaled(mid);
        if x < first as f64 {
            lo = mid;
        } else if x < last as f64 {
            // first <= x < last. Equality keeps hi = mid, so split strictly above x.
            let split = x as usize + 1;
            let (left, right) = out.split_at_mut(split - first);
            bisect_grid(left, first, lo, mid, remaining, scaled);
            bisect_grid(right, split, mid, hi, remaining, scaled);
            return;
        } else {
            hi = mid;
        }
    }
    out.fill(hi);
}

impl Law {
    /// Prepare the diffusion poles for a fixed integration rate in Hz.
    /// Returns None for invalid or unrepresentable rates.
    #[must_use]
    pub fn new(rate: f64) -> Option<Self> {
        Self::prepare(rate, Layer::reference())
    }

    /// Prepare a specified thermal interface at a fixed rate in Hz.
    /// Returns None if any pressure, heat sink or time scale is unresolved.
    #[must_use]
    pub fn prepare(rate: f64, layer: Layer) -> Option<Self> {
        Self::calibrate(rate, layer, false)
    }

    fn calibrate(rate: f64, layer: Layer, direct: bool) -> Option<Self> {
        let pressure = layer.pressure();
        let scale = GRID as f64 / layer.equilibrium(5.);
        if [
            rate,
            layer.radius_m,
            layer.capacity,
            pressure,
            scale,
            layer.effusivity[1],
        ]
        .iter()
        .any(|&x| !x.is_normal() || x <= 0.)
            || !layer.effusivity[0].is_finite()
            || layer.effusivity[0] < 0.
        {
            return None;
        }
        let mut strength = [0.; GRID + 1];
        if direct {
            // In the higher precision reduction, compare temperatures in K
            // before scaling. Changing which side is rounded moves a bound.
            let maximum = layer.equilibrium(5.);
            for (i, target) in strength.iter_mut().enumerate() {
                let rise = i as f64 * maximum / GRID as f64;
                let (mut lo, mut hi) = (0., 5.);
                for _ in 0..48 {
                    let mid = (lo + hi) / 2.;
                    if layer.equilibrium(mid) < rise {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                *target = hi;
            }
        } else {
            bisect_grid(&mut strength, 0, 0., 5., 42, &|mid| {
                layer.equilibrium(mid) * scale
            });
        }
        for value in &mut strength {
            let hi = *value;
            *value = steady(hi) / (0.5 * (hi + 0.27).powf(-0.4));
        }
        let step = 0.5 * std::f64::consts::LN_10;
        let rates = std::array::from_fn(|i| {
            let r = ((i as f64 - 11.5) * step).exp();
            let weight = step * r.sqrt() / PI;
            (r, weight, weight * layer.effusivity[0] / (rate + r))
        });
        // During separation the moving solid carries its heat away.
        let mut cooling_diag = rate * layer.capacity;
        for &(_, _, a) in &rates {
            cooling_diag += rate * a;
        }
        if !cooling_diag.is_normal() {
            return None;
        }
        let drag = std::array::from_fn(|i| {
            let mid = f64::from_bits(0.25_f64.to_bits() + ((2 * i as u64 + 1) << 46));
            [mid.recip(), mid.powf(-0.4)]
        });
        Some(Self {
            rate,
            layer,
            pressure,
            drag,
            strength,
            scale,
            rates,
            cooling_diag,
        })
    }

    // Fractional power in every sliding iteration. Centre 32 intervals
    // per binary octave, then expand (1+t)^(-2/5) with |t| <= 1/65.
    // First omitted term < 6e-18. Use the original law outside the table.
    fn drag(&self, x: f64) -> f64 {
        let i = (x.to_bits().wrapping_sub(0.25_f64.to_bits()) >> 47) as usize;
        let Some(&[inv, scale]) = self.drag.get(i) else {
            return x.powf(-0.4);
        };
        let t = x * inv - 1.;
        let mut p = 0.127531008;
        for c in [
            -0.13787136,
            0.1507968,
            -0.167552,
            0.1904,
            -0.224,
            0.28,
            -0.4,
            1.,
        ] {
            p = p * t + c;
        }
        scale * p
    }
}

/// Local film state. Keep one per moving contact.
#[derive(Clone)]
pub struct Rosin {
    /// Temperature rise above ambient (K).
    pub rise: f64,
    sliding: bool,
    film: [[f64; 2]; N],
}
impl Default for Rosin {
    fn default() -> Self {
        Self::new()
    }
}
impl Rosin {
    /// Unloaded and at ambient temperature.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rise: 0.,
            sliding: false,
            film: [[0.; 2]; N],
        }
    }
    // Positive traction times relative slip is heat. Follow the fast
    // branch until the turning point, then stick within the static cone.
    fn slip(sliding: &mut bool, law: &Law, delta: f64, a: f64) -> f64 {
        Self::root(sliding, delta, a, 12, 1e-9, |x| law.drag(x))
    }

    #[inline]
    fn root(
        sliding: &mut bool,
        delta: f64,
        a: f64,
        steps: usize,
        tolerance: f64,
        power: impl Fn(f64) -> f64,
    ) -> f64 {
        let v = delta.abs();
        let b = 0.27_f64;
        if v <= a * b.powf(-0.4)
            && (!*sliding || {
                let turn = (0.4 * a).powf(1. / 1.4) - b;
                turn <= 0. || v < turn + (turn + b) / 0.4
            })
        {
            *sliding = false;
            return 0.;
        }
        *sliding = true;
        let mut u = v;
        for _ in 0..steps {
            let drag = a * power(u + b);
            let change = (u + drag - v) / (1. - 0.4 * drag / (u + b)).max(1e-12);
            u = (u - change).clamp(0., v);
            if change.abs() < tolerance {
                break;
            }
        }
        u.copysign(delta)
    }

    fn strength(&self, law: &Law) -> f64 {
        let x = (self.rise * law.scale).clamp(0., GRID as f64);
        law.strength_at(x)
    }
}

impl Law {
    fn strength_at(&self, x: f64) -> f64 {
        let i = (x as usize).min(GRID - 1);
        self.strength[i] + (x - i as f64) * (self.strength[i + 1] - self.strength[i])
    }
}

impl Rosin {
    /// Two Coulomb constraints sharing a reciprocal mobility matrix with
    /// identical diagonal entries. Loads are in N, velocities in m/s and
    /// mobilities in (m/s)/N. Returns tractions (N), or None on refusal.
    /// The two slip branches remain independent under partial separation.
    /// A refused solve commits neither branch nor either heat history.
    pub fn pair(
        film: &mut [Self; 2],
        law: &Law,
        loads: [f64; 2],
        free: [f64; 2],
        mobility: f64,
        cross: f64,
    ) -> Option<[f64; 2]> {
        if !mobility.is_finite()
            || !cross.is_finite()
            || cross.abs() >= mobility
            || loads.iter().any(|&n| !n.is_finite() || n < 0.)
            || !free.iter().all(|x| x.is_finite())
        {
            return None;
        }
        let mut branch = film.each_ref().map(|p| p.sliding);
        let mut slip = [0.; 2];
        let mut force = [0.; 2];
        // Either edge can lift independently. With just one in contact
        // there is no opposing force to eliminate from its mobility.
        if loads[0] == 0. || loads[1] == 0. {
            for i in 0..2 {
                if loads[i] == 0. {
                    branch[i] = false;
                } else {
                    let bound = 0.5 * loads[i] * mobility * film[i].strength(law);
                    if !bound.is_finite() {
                        return None;
                    }
                    slip[i] = Self::slip(&mut branch[i], law, free[i], bound);
                    force[i] = (free[i] - slip[i]) / mobility;
                }
            }
            return Self::commit(film, law, loads, force, slip, branch);
        }
        let coupling = cross / mobility;
        let effective = mobility - coupling * cross;
        let bounds: [f64; 2] =
            std::array::from_fn(|i| 0.5 * loads[i] * effective * film[i].strength(law));
        if effective <= 0. || !bounds.iter().all(|x| x.is_finite()) {
            return None;
        }
        for step in 0..64 {
            let old = slip[1];
            for i in 0..2 {
                let delta = free[i] - coupling * (free[1 - i] - slip[1 - i]);
                slip[i] = Self::slip(&mut branch[i], law, delta, bounds[i]);
                force[i] = (delta - slip[i]) / effective;
            }
            if (coupling * (old - slip[1])).abs() < 1e-10 {
                return Self::commit(film, law, loads, force, slip, branch);
            }
            // Accelerate only a stable sliding pair. Differentiate the
            // two slip equations to predict the next far-edge iterate.
            // Still require the same residual on a fresh traction solve.
            if step < 8 && slip[0] != 0. && slip[1] != 0. {
                let slope =
                    |i: usize| 1. - 0.4 * force[i].abs() * effective / (slip[i].abs() + 0.27);
                let gain = coupling * coupling / (slope(0) * slope(1));
                if (0.0..0.5).contains(&gain) {
                    let correction = (slip[1] - old) * gain / (1. - gain);
                    if correction.abs() < slip[1].abs() {
                        slip[1] += correction;
                    }
                }
            }
        }
        // Never use an unbalanced pair to drive the adjacent bodies.
        None
    }

    fn commit(
        film: &mut [Self; 2],
        law: &Law,
        loads: [f64; 2],
        force: [f64; 2],
        slip: [f64; 2],
        branch: [bool; 2],
    ) -> Option<[f64; 2]> {
        let mut next = [(0., 0.); 2];
        for i in 0..2 {
            let (rise, turnover) = film[i].thermal_step(law, loads[i], force[i], slip[i], 1e-5);
            if !force[i].is_finite() || !turnover.is_finite() || !rise.is_finite() || rise < 0. {
                return None;
            }
            next[i] = (rise, turnover);
        }
        for (i, patch) in film.iter_mut().enumerate() {
            patch.sliding = branch[i];
            if loads[i] == 0. && patch.rise < 1e-5 {
                continue;
            }
            patch.accept(law, loads[i], next[i]);
        }
        Some(force)
    }

    fn accept(&mut self, law: &Law, load: f64, (rise, turnover): (f64, f64)) {
        self.rise = rise;
        for (&(r, _, _), [x, y]) in law.rates.iter().zip(&mut self.film) {
            *x = (law.rate * *x + r * rise) / (law.rate + r);
            *y = if load > 0. {
                (law.rate * *y + r * rise) / (law.rate + r + turnover)
            } else {
                0.
            };
        }
    }

    // Each half-space contributes e sqrt(s). In the moving solid
    // material turns over at 3 |v| / (8 a). Eliminate both histories
    // implicitly, then update them only if the entire contact closes.
    fn thermal_step(
        &self,
        law: &Law,
        load: f64,
        force: f64,
        slip: f64,
        idle_limit: f64,
    ) -> (f64, f64) {
        let rate = law.rate;
        let mut rhs = rate * law.layer.capacity * self.rise;
        let mut diag = rate * law.layer.capacity;
        let (turnover, moving) = if load > 0. {
            let travel = slip.abs() / (law.layer.radius_m * load.sqrt());
            rhs += law.pressure * force * slip / load;
            diag += law.layer.capacity * travel / PI;
            (0.375 * travel, law.layer.effusivity[1])
        } else {
            if self.rise < idle_limit {
                return (self.rise, 0.);
            }
            for (&(_, _, a), &[x, _]) in law.rates.iter().zip(&self.film) {
                rhs += rate * (a * x);
            }
            return (rhs / law.cooling_diag, 0.);
        };
        for (&(r, weight, a), &[x, y]) in law.rates.iter().zip(&self.film) {
            let b = weight * moving / (rate + r + turnover);
            diag += rate * a + (rate + turnover) * b;
            rhs += rate * (a * x + b * y);
        }
        (rhs / diag, turnover)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_refused_two_pad_drive_does_not_commit_a_partial_lift() {
        let law = Law::new(96_000.).unwrap();
        let mut pads = [Rosin::new(), Rosin::new()];
        Rosin::pair(&mut pads, &law, [0.1; 2], [1.; 2], 2., 0.).unwrap();
        let before = pads.clone();
        assert!(Rosin::pair(&mut pads, &law, [0., f64::MAX], [0.; 2], 10., 0.).is_none());
        for i in 0..2 {
            assert_eq!(pads[i].sliding, before[i].sliding);
            assert_eq!(pads[i].rise.to_bits(), before[i].rise.to_bits());
            assert_eq!(pads[i].film, before[i].film);
        }
    }

    #[test]
    fn g1_coated_roller_partial_slip_against_a_free_edge() {
        let layer = Layer {
            radius_m: 0.0004,
            capacity: 0.5,
            effusivity: [940., 300.],
        };
        let law = Law::prepare(48_000., layer).unwrap();
        let mut pads = [Rosin::new(), Rosin::new()];
        let [f, lifted] = Rosin::pair(&mut pads, &law, [2., 0.], [0.05, 0.], 0.25, 0.19).unwrap();
        assert_eq!((f, lifted), (0.2, 0.));
        assert_eq!(pads[0].rise, 0.);
        assert!(
            Law::prepare(
                48_000.,
                Layer {
                    capacity: -1.,
                    ..layer
                }
            )
            .is_none()
        );
    }

    #[test]
    fn g1_sliding_power_matches_the_direct_law() {
        let law = Law::new(96_000.).unwrap();
        for i in 0..=9216 {
            let x = 0.25 * (i as f64 / 1024.).exp2();
            assert!((law.drag(x) / x.powf(-0.4) - 1.).abs() < 1e-15);
        }
    }

    #[test]
    fn g3_either_edge_can_keep_gripping_when_its_neighbour_lifts() {
        let law = Law::new(96_000.).unwrap();
        for i in 0..2 {
            let mut film = [Rosin::new(), Rosin::new()];
            let mut load = [0.; 2];
            load[i] = 0.8;
            let mut free = [2.; 2];
            free[i] = 0.1;
            let f = Rosin::pair(&mut film, &law, load, free, 2., 0.4).unwrap();
            assert_eq!(f[i], 0.05);
            assert_eq!(f[1 - i], 0.);
        }
    }

    #[test]
    fn g0_slip_heats_only_the_moving_strip() {
        let law = Law::new(96_000.).unwrap();
        let mut pair = [Rosin::new(), Rosin::new()];
        let load = [0.2, 0.8];
        let free = [1.3, 0.1];
        let strength = pair[0].strength(&law);
        let [a, b] = Rosin::pair(&mut pair, &law, load, free, 2., 0.4).unwrap();
        let slip = free[0] - 2. * a - 0.4 * b;
        assert!(
            slip > 0. && (a - 0.5 * load[0] * strength * (0.27 + slip).powf(-0.4)).abs() < 1e-10
        );
        assert!((free[1] - 0.4 * a - 2. * b).abs() < 1e-10);
        assert!(pair[0].rise > 0. && pair[1].rise == 0.);
        assert_eq!(
            Rosin::pair(&mut pair, &law, [0.; 2], free, 2., 0.4),
            Some([0.; 2])
        );
    }
}
