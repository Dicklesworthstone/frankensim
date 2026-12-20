//! Woodhouse/Galluzzo thermal law as in tools/bowed_strings.rs.
//! One yield curve, independent temperatures at the two ribbon stations.
use super::RATE;
use std::f64::consts::PI;

const AREA_RADIUS: f64 = 0.00025;
const CAPACITY: f64 = 1010. * 250. * 1e-6;
const PRESSURE: f64 = 1. / (PI * AREA_RADIUS * AREA_RADIUS);
const N: usize = 36;
const GRID: usize = 1024;

pub struct Law {
    drag: [[f64; 2]; 9 * 32],
    strength: [f64; GRID + 1],
    scale: f64,
    bow: f64,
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
    pub fn new() -> Self {
        let steady = |v: f64| 0.2 * (v + 0.011).powf(-0.4);
        let ratio = 0.4_f64.powf(2.5);
        let v = (0.27 * ratio - 0.011) / (1. - ratio);
        let bow = (PRESSURE * steady(v) / 26.2 - CAPACITY / (PI * AREA_RADIUS))
            * (8. * AREA_RADIUS * v / 3.).sqrt();
        let equilibrium = |v: f64| {
            PRESSURE * steady(v) * v.sqrt()
                / (CAPACITY * v.sqrt() / (PI * AREA_RADIUS)
                    + bow * (3. / (8. * AREA_RADIUS)).sqrt())
        };
        let scale = GRID as f64 / equilibrium(5.);
        let mut strength = [0.; GRID + 1];
        bisect_grid(&mut strength, 0, 0., 5., 42, &|mid| {
            equilibrium(mid) * scale
        });
        for value in &mut strength {
            let hi = *value;
            *value = steady(hi) / (0.5 * (hi + 0.27).powf(-0.4));
        }
        let step = 0.5 * std::f64::consts::LN_10;
        let rates = std::array::from_fn(|i| {
            let r = ((i as f64 - 11.5) * step).exp();
            let weight = step * r.sqrt() / PI;
            (
                r,
                weight,
                weight * (1.4_f64 * 3000. * 1000.).sqrt() / (RATE + r),
            )
        });
        // With the bow lifted, b is zero at every rate. Keep the solve's sum order.
        let mut cooling_diag = RATE * CAPACITY;
        for &(_, _, a) in &rates {
            cooling_diag += RATE * a;
        }
        let drag = std::array::from_fn(|i| {
            let mid = f64::from_bits(0.25_f64.to_bits() + ((2 * i as u64 + 1) << 46));
            [mid.recip(), mid.powf(-0.4)]
        });
        Self {
            drag,
            strength,
            scale,
            bow,
            rates,
            cooling_diag,
        }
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

#[derive(Clone)]
pub struct Rosin {
    pub rise: f64,
    sliding: bool,
    film: [[f64; 2]; N],
}
impl Rosin {
    pub fn new() -> Self {
        Self {
            rise: 0.,
            sliding: false,
            film: [[0.; 2]; N],
        }
    }
    // Positive traction times relative slip is heat. Follow the fast
    // branch until the turning point, then stick within the static cone.
    fn slip(&mut self, law: &Law, delta: f64, a: f64) -> f64 {
        let v = delta.abs();
        let b = 0.27_f64;
        if v <= a * b.powf(-0.4)
            && (!self.sliding || {
                let turn = (0.4 * a).powf(1. / 1.4) - b;
                turn <= 0. || v < turn + (turn + b) / 0.4
            })
        {
            self.sliding = false;
            return 0.;
        }
        self.sliding = true;
        let mut u = v;
        for _ in 0..12 {
            let drag = a * law.drag(u + b);
            let change = (u + drag - v) / (1. - 0.4 * drag / (u + b)).max(1e-12);
            u = (u - change).clamp(0., v);
            if change.abs() < 1e-9 {
                break;
            }
        }
        u.copysign(delta)
    }

    fn strength(&self, law: &Law) -> f64 {
        let x = (self.rise * law.scale).clamp(0., GRID as f64);
        let i = (x as usize).min(GRID - 1);
        law.strength[i] + (x - i as f64) * (law.strength[i + 1] - law.strength[i])
    }

    // Eliminate the other traction at fixed slip (bowed_strings::tractions).
    // Both strips have equal mobility. Twist crosses the ribbon in less
    // than one step so the off-diagonal term acts in this same solve.
    pub fn pair(
        film: &mut [Self; 2],
        law: &Law,
        loads: [f64; 2],
        free: [f64; 2],
        mobility: f64,
        cross: f64,
    ) -> Option<[f64; 2]> {
        // Either edge can lift independently. With just one in contact
        // there is no opposing force to eliminate from its mobility.
        if loads[0] == 0. || loads[1] == 0. {
            let mut force = [0.; 2];
            for i in 0..2 {
                if loads[i] == 0. {
                    film[i].heat(law, 0., 0., 0.);
                } else {
                    let bound = 0.5 * loads[i] * mobility * film[i].strength(law);
                    let slip = film[i].slip(law, free[i], bound);
                    force[i] = (free[i] - slip) / mobility;
                    film[i].heat(law, loads[i], force[i], slip);
                }
            }
            return Some(force);
        }
        let coupling = cross / mobility;
        let effective = mobility - coupling * cross;
        let bounds: [f64; 2] =
            std::array::from_fn(|i| 0.5 * loads[i] * effective * film[i].strength(law));
        let mut slip = [0.; 2];
        let mut force = [0.; 2];
        for step in 0..64 {
            let old = slip[1];
            for i in 0..2 {
                let delta = free[i] - coupling * (free[1 - i] - slip[1 - i]);
                slip[i] = film[i].slip(law, delta, bounds[i]);
                force[i] = (delta - slip[i]) / effective;
            }
            if (coupling * (old - slip[1])).abs() < 1e-10 {
                for i in 0..2 {
                    film[i].heat(law, loads[i], force[i], slip[i]);
                }
                return Some(force);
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
        // Never use an unbalanced pair to drive the instrument.
        None
    }

    fn heat(&mut self, law: &Law, load: f64, force: f64, slip: f64) {
        let mut rhs = RATE * CAPACITY * self.rise;
        let mut diag = RATE * CAPACITY;
        let (turnover, bow) = if load > 0. {
            let travel = slip.abs() / (AREA_RADIUS * load.sqrt());
            rhs += PRESSURE * force * slip / load;
            diag += CAPACITY * travel / PI;
            (0.375 * travel, law.bow)
        } else {
            self.sliding = false;
            if self.rise < 1e-5 {
                return;
            }
            for (&(_, _, a), &[x, y]) in law.rates.iter().zip(&self.film) {
                rhs += RATE * (a * x + 0. * y);
            }
            self.rise = rhs / law.cooling_diag;
            for (&(r, _, _), [x, y]) in law.rates.iter().zip(&mut self.film) {
                *x = (RATE * *x + r * self.rise) / (RATE + r);
                *y = 0.;
            }
            return;
        };
        for (&(r, weight, a), &[x, y]) in law.rates.iter().zip(&self.film) {
            let b = weight * bow / (RATE + r + turnover);
            diag += RATE * a + (RATE + turnover) * b;
            rhs += RATE * (a * x + b * y);
        }
        self.rise = rhs / diag;
        for (&(r, _, _), [x, y]) in law.rates.iter().zip(&mut self.film) {
            *x = (RATE * *x + r * self.rise) / (RATE + r);
            *y = if bow > 0. {
                (RATE * *y + r * self.rise) / (RATE + r + turnover)
            } else {
                0.
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_sliding_power_matches_the_direct_law() {
        let law = Law::new();
        for i in 0..=9216 {
            let x = 0.25 * (i as f64 / 1024.).exp2();
            assert!((law.drag(x) / x.powf(-0.4) - 1.).abs() < 1e-15);
        }
    }

    #[test]
    fn g3_either_edge_can_keep_gripping_when_its_neighbour_lifts() {
        let law = Law::new();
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
        let law = Law::new();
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
