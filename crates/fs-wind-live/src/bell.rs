//! Unflanged circular exit, local plane-wave approximation. The measured
//! flare upstream remains in the Webster line. Positive frequency is +iω.
use crate::profile::Gas;
use fs_math::{c64::C64, special::bessel_j1};
use std::f64::consts::PI;

// R. M. Aarts, https://arxiv.org/abs/2612.01816 §V A and ancillary
// README.txt, network_check.py. Fitted to the Levine–Schwinger radiation
// impedance, not an instrument. Use the series RL limit for the first
// correction. Normalized (L, R, 1/C), time in a/c, flow in S/(ρc).
const SHUNT: f64 = 0.5921888160931409;
const ARMS: [(f64, f64, f64); 5] = [
    (0.6127010359298, 0., 0.),
    (23.70496, 14.37382, 0.),
    (0.47334, 2.94771, 1. / 0.11137),
    (0.11465, 0., 1. / 0.02924),
    (4.55798, 5.52536, 1. / 0.01160),
];

struct Arm {
    inertia: f64,
    gain: f64,
    stiffness: f64,
    flow: f64,
    pressure: f64,
}

pub(crate) struct Bell {
    arms: [Arm; 5],
    pub characteristic: f64,
    pub conductance: f64,
    pub history: f64,
}

impl Bell {
    pub fn new(radius: f64, dt: f64) -> Self {
        let air = Gas::room();
        let h = dt * air.c() / radius;
        let characteristic = PI * radius.powi(2) / (air.density * air.c());
        let arms = ARMS.map(|(l, r, k)| {
            let inertia = 2. * l / h;
            let stiffness = h * k;
            Arm {
                inertia,
                gain: 1. / (inertia + r + 0.5 * stiffness),
                stiffness,
                flow: 0.,
                pressure: 0.,
            }
        });
        Self {
            conductance: characteristic * (SHUNT + arms.iter().map(|b| b.gain).sum::<f64>()),
            characteristic,
            arms,
            history: 0.,
        }
    }

    // Implicit midpoint, including the lossless off-band resonator. Each
    // arm absorbs h·p·u = Δ(Lu²/2 + Cp_c²/2) + h·R·u². The affine pressure
    // term is eliminated together with the bore's last half cell.
    pub fn accept(&mut self, midpoint_pa: f64) -> f64 {
        let flow = self.history + self.conductance * midpoint_pa;
        let mut next = 0.;
        for b in &mut self.arms {
            let mean = b.gain * (midpoint_pa + b.inertia * b.flow - b.pressure);
            b.flow = 2. * mean - b.flow;
            b.pressure += b.stiffness * mean;
            next += b.gain * (b.inertia * b.flow - b.pressure);
        }
        self.history = self.characteristic * next;
        flow
    }
}

// Reflection of a plane wave at the same network, evaluated once at setup.
fn reflection(x: f64) -> C64 {
    let mut y = C64::from_re(SHUNT);
    for (l, r, k) in ARMS {
        y = y + C64::new(r, x * l - k / x).recip();
    }
    (C64::ONE - y) / (C64::ONE + y)
}

// Propagating part of the unflanged kernel, -K = π J1 (Y1 + i J1).
fn kernel(x: f64, at_direction: Option<f64>) -> C64 {
    // DLMF 10.8.1 for Y1 below the first positive J1 zero.
    let mut term = 0.5 * x;
    let mut j = term;
    let mut harmonic = 0.;
    let mut sum = term;
    for i in 1..20 {
        let n = i as f64;
        term *= -0.25 * x * x / (n * (n + 1.));
        j += term;
        harmonic += 1. / n;
        sum += term * (2. * harmonic + 1. / (n + 1.));
    }
    // The same terms give J1 at the quadrature nodes. At the receiver
    // angle reuse the high precision value already needed by the pattern.
    let j = at_direction.unwrap_or(j);
    let y = (2. * ((0.5 * x).ln() + std::f64::consts::EULER_GAMMA) * j - 2. / x - sum) / PI;
    C64::new(y, j).scale(PI * j)
}

// Evanescent part, log(2 I1 K1). DLMF 10.31.1 at small arguments,
// 10.40.1–2 with the exponentials cancelled at large arguments.
fn evanescent(x: f64) -> f64 {
    if x >= 6. {
        let (mut a, mut b, mut term) = (1., 1., 1.);
        for k in 1..=10 {
            let m = (2 * k - 1) as f64;
            term *= (4. - m * m) / (8. * k as f64 * x);
            a += if k % 2 == 0 { term } else { -term };
            b += term;
        }
        return (a * b / x).ln();
    }
    let mut term = 0.5 * x;
    let (mut i, mut sum, mut h) = (term, term, 0.);
    for n in 1..22 {
        let n = n as f64;
        term *= 0.25 * x * x / (n * (n + 1.));
        i += term;
        h += 1. / n;
        sum += term * (2. * h + 1. / (n + 1.));
    }
    let k = 1. / x + ((0.5 * x).ln() + std::f64::consts::EULER_GAMMA) * i - 0.5 * sum;
    (2. * i * k).ln()
}

fn log_kernel(x: f64) -> C64 {
    let k = kernel(x, None);
    C64::new(k.abs().ln(), (-k.im).atan2(-k.re))
}

// Levine & Schwinger (1948) V.15, VI. Direction cosine u, normalized
// axial wavenumber s. Subtract the value at s=|u| on BOTH intervals:
// PV ∫₀^∞ ds/(u²−s²) = 0. Flatten the branch point at s=1 by using
// s=1−t² and s=1+(t/(1−t))². The odd part vanishes at broadside.
fn odd(x: f64, u: f64) -> C64 {
    static RULE: std::sync::LazyLock<(Vec<f64>, Vec<f64>)> =
        std::sync::LazyLock::new(|| fs_math::quadrature::gauss_legendre(24));
    let pole = log_kernel(x * (1. - u * u).sqrt());
    let mut h = C64::ZERO;
    for (&node, &weight) in RULE.0.iter().zip(&RULE.1) {
        let t = 0.5 * (node + 1.);
        let a = 1. - t * t;
        let b = 1. + (t / (1. - t)).powi(2);
        let y = x * (1. - a * a).sqrt();
        let d = u * u - a * a;
        let p = if d.abs() < 1e-10 {
            // Limit of the divided difference at a quadrature point.
            (log_kernel(y * 1.000001) - log_kernel(y * 0.999999)).scale(0.5e6 / (1. - a * a))
        } else {
            (log_kernel(y) - pole).scale(1. / d)
        };
        let q = C64::from_re(evanescent(x * (b * b - 1.).sqrt())) - pole;
        h = h + (p + q.scale(1. / ((u * u - b * b) * (1. - t).powi(3)))).scale(t * weight);
    }
    let (sin, cos) = (h.re * u / PI).sin_cos();
    C64::new(cos, sin).scale((-h.im * u / PI).exp())
}

// Pressure relative to the axis at the same range. Retain the complex
// phase for interference with the holes. At 90° the two factors of the
// even kernel coincide. Stop at the first axisymmetric mode cutoff.
fn directivity(x: f64, u: f64) -> C64 {
    if x == 0. {
        return C64::ONE;
    }
    if x >= 3.8317059702075125 {
        return C64::ZERO;
    }
    if u >= 1. {
        return C64::ONE;
    }
    if u <= -1. {
        return reflection(x).scale(-1.);
    }
    let y = x * (1. - u * u).sqrt();
    let j = bessel_j1(y);
    let even = (reflection(x) / kernel(y, Some(j)))
        .sqrt()
        .scale(2. * j / y);
    if u == 0. { even } else { even * odd(x, u) }
}

// One millisecond on either side of the geometrical arrival. Count
// integration steps, not cells. On the five-step clock a spatial scale
// of two would put the leading tap before emission at a 38 cm receiver.
pub(crate) const LEAD: usize = 48 * crate::STEPS;
pub(crate) fn pattern(radius: f64, dt: f64, cosine: f64) -> Vec<f64> {
    const SIZE: usize = 1024 * crate::RESOLUTION;
    let mut taps = vec![1.; 2 * LEAD + 1];
    let dk = 2. * PI / (SIZE as f64);
    for i in 1..SIZE / 2 {
        let w = dk * (i as f64);
        let directivity = directivity(w * radius / (dt * Gas::room().c()), cosine);
        if directivity == C64::ZERO {
            break;
        }
        let (s, c) = w.sin_cos();
        let (si, co) = (-w * LEAD as f64).sin_cos();
        let mut z = directivity * C64::new(co, si);
        for a in &mut taps {
            *a += 2. * z.re;
            z = z * C64::new(c, s);
        }
    }
    // Cosine taper of the outer quarter preserves the arrival.
    for (i, a) in taps.iter_mut().enumerate() {
        let t = (4. * i.abs_diff(LEAD) as f64 / LEAD as f64 - 3.).max(0.);
        *a *= 0.5 + 0.5 * (PI * t).cos();
    }
    let total = taps.iter().sum::<f64>();
    for a in &mut taps {
        *a /= total;
    }
    taps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g2_off_axis_gain_and_phase() {
        // Independent real power integral, Aarts (4–5), at 60° and 120°.
        // Phase in radians from V.15 using an 80-node rule, scaled Bessel
        // functions and the tabulated reflection instead of the fit.
        for (x, r, g60, g120, p60, p120) in [
            (0.5, 0.8964414, 1.072436, 0.890546, -0.092008, -0.363376),
            (1., 0.6951022, 1.209323, 0.683270, -0.105390, -0.539999),
            (2., 0.3461760, 1.283406, 0.287299, -0.024129, -0.501752),
            (3., 0.1543283, 0.859227, 0.072372, 0.103828, -0.003944),
            (3.5, 0.1008589, 0.535167, 0.027494, 0.115743, 0.553623),
        ] {
            for (u, g, phase) in [(0.5, g60, p60), (-0.5, g120, p120)] {
                let d = directivity(x, u);
                let gain = x * x * d.norm_sq() / (1. - r * r);
                assert!((gain - g).abs() < 0.003, "{x} {u}: {gain} vs {g}");
                assert!((d.im.atan2(d.re) - phase).abs() < 0.003, "{x} {u}: {d:?}");
            }
        }
    }

    #[test]
    fn g2_unflanged_reflection_and_power_pattern() {
        // |R| and l/a from the independent 35-digit integration in
        // fs-duct/src/levine_schwinger.rs. G(π/2) from a separate real
        // quadrature of Aarts (4)–(5), not the complex kernel above.
        let radius = 0.028;
        let mut bell = Bell::new(radius, crate::DT);
        let h = crate::DT * Gas::room().c() / radius;
        let side_fir = pattern(radius, crate::DT, 0.);
        let mut response = Vec::new();
        for i in 0..16384 {
            let incoming = if i == 0 { 1. } else { 0. };
            let p = (2. * incoming * bell.characteristic - bell.history)
                / (bell.conductance + bell.characteristic);
            let q = bell.accept(p);
            assert!((p + q / bell.characteristic - 2. * incoming).abs() < 1e-14);
            response.push(p - incoming);
        }
        for (x, r, ell, g) in [
            (0.5, 0.8964414, 0.5818364, 0.94415),
            (1., 0.6951022, 0.5274308, 0.84043),
            (2., 0.3461760, 0.4169443, 0.49237),
            (3., 0.1543283, 0.3082755, 0.14538),
            (3.5, 0.1008589, 0.2421581, 0.041201),
        ] {
            let transfer = |data: &[f64], w: f64, lead: usize| {
                data.iter().enumerate().fold(C64::ZERO, |sum, (i, &a)| {
                    let (s, c) = (w * (lead as f64 - i as f64)).sin_cos();
                    sum + C64::new(c, s).scale(a)
                })
            };
            let (s, c) = (-2.0_f64 * x * ell).sin_cos();
            let exact = C64::new(c, s).scale(-r);
            // Account for the midpoint rule frequency map, then check
            // the unwarped, actual time-step error separately.
            let mapped = transfer(&response, 2. * (0.5 * x * h).atan(), 0);
            let observed = transfer(&response, x * h, 0);
            assert!((mapped - exact).abs() < 0.0005, "ka={x}: {mapped:?}");
            assert!((observed - exact).abs() < 0.006, "ka={x}: {observed:?}");
            let pattern = transfer(&side_fir, x * h, LEAD);
            let gain = x * x * pattern.norm_sq() / (1. - r * r);
            assert!((gain - g).abs() < 0.005, "ka={x}: {gain} vs {g}");
        }
    }
}
