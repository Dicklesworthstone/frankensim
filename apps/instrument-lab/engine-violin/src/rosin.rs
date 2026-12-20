//! Single-station version of the Woodhouse/Galluzzo thermal law used in
//! tools/bowed_strings.rs. One common yield curve, four independent heat stores.
use super::RATE;
use std::f64::consts::PI;

const AREA_RADIUS: f64 = 0.00025;
const CAPACITY: f64 = 1010. * 250. * 1e-6;
const PRESSURE: f64 = 1. / (PI * AREA_RADIUS * AREA_RADIUS);
const N: usize = 36;
const GRID: usize = 1024;

pub struct Law {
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
        Self {
            strength,
            scale,
            bow,
            rates,
            cooling_diag,
        }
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
    fn slip(&mut self, delta: f64, a: f64) -> f64 {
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
            let drag = a * (u + b).powf(-0.4);
            let change = (u + drag - v) / (1. - 0.4 * drag / (u + b)).max(1e-12);
            u = (u - change).clamp(0., v);
            if change.abs() < 1e-9 {
                break;
            }
        }
        u.copysign(delta)
    }

    pub fn contact(&mut self, law: &Law, load: f64, delta: f64, mobility: f64) -> f64 {
        let mut rhs = RATE * CAPACITY * self.rise;
        let mut diag = RATE * CAPACITY;
        let (force, turnover, bow) = if load > 1e-7 {
            let x = (self.rise * law.scale).clamp(0., GRID as f64);
            let i = (x as usize).min(GRID - 1);
            let strength =
                law.strength[i] + (x - i as f64) * (law.strength[i + 1] - law.strength[i]);
            let slip = self.slip(delta, 0.5 * load * mobility * strength);
            let force = (delta - slip) / mobility;
            let travel = slip.abs() / (AREA_RADIUS * load.sqrt());
            rhs += PRESSURE * force * slip / load;
            diag += CAPACITY * travel / PI;
            (force, 0.375 * travel, law.bow)
        } else {
            self.sliding = false;
            if self.rise < 1e-5 {
                return 0.;
            }
            for (&(_, _, a), &[x, y]) in law.rates.iter().zip(&self.film) {
                rhs += RATE * (a * x + 0. * y);
            }
            self.rise = rhs / law.cooling_diag;
            for (&(r, _, _), [x, y]) in law.rates.iter().zip(&mut self.film) {
                *x = (RATE * *x + r * self.rise) / (RATE + r);
                *y = 0.;
            }
            return 0.;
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
        force
    }
}
