//! Proximity effect of parallel round conductors (B-W1-LINE-PROX): what the
//! currents of a bundle's conductors do to each other's current distribution.
//!
//! **Model.** Infinitely long, parallel, round, nonmagnetic conductors in
//! the plane, each of uniform resistivity, under `exp(+j w t)`. A conductor
//! of radius `a` lies in the field of the others. Around its axis that field
//! is `sum_n P_n (r/a)^n e^(j n theta) + Q_n (r/a)^n e^(-j n theta)`, and its
//! eddy currents answer each term with `-g_n P_n (a/r)^n`, where
//!
//! `g_n = I_(n+1)(x) / I_(n-1)(x)`, `x = a sqrt(j w mu0 / rho)`,
//!
//! from the diffusion equation inside and a continuous vector potential and
//! its derivative at the surface (`I_n` the modified Bessel function). `g_n`
//! is `j rv^2 / (4 n (n + 1))` for a thin conductor, with `rv = |x|`, and
//! tends to one where the field no longer enters.
//!
//! Every answer is part of the field of all the others. The terms of every
//! conductor up to one order make one linear system, solved directly. The
//! order doubles until the impedance no longer changes. The mean of the
//! reaction field around a conductor's axis is what it adds to the series
//! impedance.
//!
//! **Skin and proximity separate.** A conductor's own current makes the
//! `n = 0` term, which is the skin effect that
//! [`super::internal_impedance_per_metre`] gives, and no `n >= 1` term
//! changes it. The losses of different `n` add up, so a conductor's
//! proximity loss is the sum over `n >= 1`, a Hermitian form in the
//! bundle's currents.
//!
//! **Stranded conductors** are taken as one round conductor of the outer
//! radius whose resistivity gives the stated DC resistance. That is the
//! equal-area skin effect too: `rv` is the same. Strands insulated from each
//! other carry less eddy current than this.

use super::{LineError, MU_0_H_PER_M};
use core::f64::consts::{FRAC_1_SQRT_2, PI};
use fs_la::eigen_complex::lu_complex_with_cancel;
use fs_math::c64::C64;
use fs_math::det;

/// Largest skin-effect argument `a sqrt(w mu0 / rho)` for which the
/// proximity effect is computed.
pub const MAX_PROXIMITY_ARGUMENT: f64 = 1.0e3;

/// Largest order of the field around a conductor.
pub const MAX_PROXIMITY_ORDER: usize = 64;

/// Largest number of unknowns: two for each order of each conductor.
const MAX_UNKNOWNS: usize = 1024;

/// Largest number of conductors: each keeps at least eight orders.
pub const MAX_PROXIMITY_CONDUCTORS: usize = MAX_UNKNOWNS / 16;

/// The order is high enough when doubling it moved no entry of the
/// impedance by more than this, relative to the DC resistances of its two
/// conductors.
const ORDER_TOLERANCE: f64 = 1.0e-8;

/// What the proximity effect adds to one metre of a bundle.
pub(super) struct Reaction {
    /// Added series impedance [ohm/m], `k x k`, row-major, symmetric.
    pub z: Vec<C64>,
    /// Conductor `i`'s proximity loss [W/m] for currents `c` (RMS) is
    /// `sum conj(c_p) loss[i k k + p k + q] c_q`.
    pub loss: Vec<C64>,
    /// The order the field around each conductor was taken to.
    pub order: usize,
}

/// `g_1 ..= g_order` of a conductor with skin-effect argument `rv`; index 0
/// is unused.
fn reaction_factors(rv: f64, order: usize) -> Vec<C64> {
    let x = C64::new(rv * FRAC_1_SQRT_2, rv * FRAC_1_SQRT_2);
    // r_m = I_m / I_(m-1) = 1 / (2 m / x + r_(m+1)), from far above the
    // argument, where the start no longer matters.
    let start = order + 32 + (2.0 * rv) as usize;
    let mut ratios = vec![C64::ZERO; order + 2];
    let mut ratio = C64::ZERO;
    for m in (1..=start).rev() {
        ratio = (C64::from_re(2.0 * m as f64) / x + ratio).recip();
        if m <= order + 1 {
            ratios[m] = ratio;
        }
    }
    let mut g = vec![C64::ZERO; order + 1];
    for n in 1..=order {
        g[n] = ratios[n] * ratios[n + 1];
    }
    g
}

/// `1, z, z^2 ..= z^order`.
fn powers(z: C64, order: usize) -> Vec<C64> {
    let mut out = Vec::with_capacity(order + 1);
    let mut p = C64::ONE;
    for _ in 0..=order {
        out.push(p);
        p = p * z;
    }
    out
}

/// The reaction with the field around every conductor taken to `order`, or
/// `None` where the system has no finite solution.
fn at_order(
    positions: &[[f64; 2]],
    radii: &[f64],
    arguments: &[f64],
    omega: f64,
    order: usize,
) -> Option<Reaction> {
    let k = positions.len();
    let size = 2 * k * order;
    // Unknowns: the answer of conductor i at order n to the terms in
    // e^(-j n theta) (side 0) and e^(j n theta) (side 1).
    let at = |i: usize, n: usize, side: usize| 2 * (i * order + n - 1) + side;
    let offset = |i: usize, j: usize, side: usize| {
        let d = C64::new(
            positions[i][0] - positions[j][0],
            positions[i][1] - positions[j][1],
        );
        if side == 0 { d.conj() } else { d }
    };
    let factors: Vec<Vec<C64>> = arguments
        .iter()
        .map(|&rv| reaction_factors(rv, order))
        .collect();
    let mut a = vec![C64::ZERO; size * size];
    let mut b = vec![vec![C64::ZERO; size]; k];
    for unknown in 0..size {
        a[unknown * size + unknown] = C64::ONE;
    }
    for i in 0..k {
        for j in (0..k).filter(|&j| j != i) {
            for side in 0..2 {
                let d = offset(i, j, side);
                let own = powers(C64::from_re(-radii[i]) / d, order);
                let other = powers(C64::from_re(radii[j]) / d, order);
                for n in 1..=order {
                    let row = at(i, n, side);
                    let g = factors[i][n];
                    b[j][row] =
                        b[j][row] - (g * own[n]).scale(MU_0_H_PER_M / (4.0 * PI * n as f64));
                    // binomial(m + n - 1, n), by its ratio in m.
                    let mut binomial = 1.0;
                    for m in 1..=order {
                        a[row * size + at(j, m, 1 - side)] =
                            (g * own[n] * other[m]).scale(binomial);
                        binomial *= (m + n) as f64 / m as f64;
                    }
                }
            }
        }
    }
    let lu = lu_complex_with_cancel(&a, size, || false).ok()?;
    for column in &mut b {
        lu.solve_with_cancel(column, || false).ok()?;
    }
    let mut z = vec![C64::ZERO; k * k];
    for i in 0..k {
        for j in (0..k).filter(|&j| j != i) {
            for side in 0..2 {
                // The answer kept under `side` falls off with the other side's offset.
                let reach = powers(C64::from_re(radii[j]) / offset(i, j, 1 - side), order);
                for (c, column) in b.iter().enumerate() {
                    for m in 1..=order {
                        z[i * k + c] = z[i * k + c] + column[at(j, m, side)] * reach[m];
                    }
                }
            }
        }
    }
    let j_omega = C64::new(0.0, omega);
    for value in &mut z {
        *value = *value * j_omega;
    }
    // Reciprocity holds to rounding; the stamp is made exactly symmetric.
    for i in 0..k {
        for c in i + 1..k {
            let mean = (z[i * k + c] + z[c * k + i]).scale(0.5);
            z[i * k + c] = mean;
            z[c * k + i] = mean;
        }
    }
    let mut loss = vec![C64::ZERO; k * k * k];
    for i in 0..k {
        for (n, g) in factors[i].iter().enumerate().skip(1) {
            let size_sq = g.norm_sq();
            if size_sq == 0.0 {
                continue;
            }
            let weight = 4.0 * PI * omega / MU_0_H_PER_M * n as f64 * g.im / size_sq;
            for side in 0..2 {
                let row = at(i, n, side);
                for p in 0..k {
                    for q in 0..k {
                        let entry = &mut loss[(i * k + p) * k + q];
                        *entry = *entry + (b[p][row].conj() * b[q][row]).scale(weight);
                    }
                }
            }
        }
    }
    let finite = |v: &C64| v.re.is_finite() && v.im.is_finite();
    (z.iter().all(finite) && loss.iter().all(finite)).then_some(Reaction { z, loss, order })
}

/// The proximity effect of conductors at `positions` with outer radii
/// `radii` and uniform resistivities `resistivity_ohm_m` over those radii.
/// The caller has checked that no two of them overlap.
pub(super) fn reaction(
    positions: &[[f64; 2]],
    radii: &[f64],
    resistivity_ohm_m: &[f64],
    omega: f64,
) -> Result<Reaction, LineError> {
    let k = positions.len();
    if k > MAX_PROXIMITY_CONDUCTORS {
        return Err(LineError::TooMany {
            count: k,
            limit: MAX_PROXIMITY_CONDUCTORS,
        });
    }
    let mut arguments = Vec::with_capacity(k);
    for (segment, (&a, &rho)) in radii.iter().zip(resistivity_ohm_m).enumerate() {
        let rv = a * det::sqrt(omega * MU_0_H_PER_M / rho);
        if !(rv <= MAX_PROXIMITY_ARGUMENT) {
            return Err(LineError::ProximityOutsideRange { segment, rv });
        }
        arguments.push(rv);
    }
    if k < 2 {
        return Ok(Reaction {
            z: vec![C64::ZERO; k * k],
            loss: vec![C64::ZERO; k * k * k],
            order: 0,
        });
    }
    let dc: Vec<f64> = radii
        .iter()
        .zip(resistivity_ohm_m)
        .map(|(a, rho)| det::sqrt(rho / (PI * a * a)))
        .collect();
    let largest = MAX_PROXIMITY_ORDER.min(MAX_UNKNOWNS / (2 * k));
    let mut order = 4;
    let mut last: Option<Reaction> = None;
    let mut change = f64::INFINITY;
    while order <= largest {
        let next = at_order(positions, radii, &arguments, omega, order)
            .ok_or(LineError::ProximityNotResolved { order, change })?;
        if let Some(last) = &last {
            change = (0..k * k)
                .map(|e| (next.z[e] - last.z[e]).abs() / (dc[e / k] * dc[e % k]))
                .fold(0.0, f64::max);
            if change <= ORDER_TOLERANCE {
                return Ok(next);
            }
        }
        last = Some(next);
        order *= 2;
    }
    Err(LineError::ProximityNotResolved {
        order: order / 2,
        change,
    })
}

#[cfg(test)]
mod tests {
    use super::{C64, reaction_factors};

    /// `I_1 / I_0` makes the skin effect too, so the same recurrence must
    /// give `fs_phs`'s Bessel ratio `F = 2 I_1(x) / (x I_0(x))`.
    #[test]
    fn the_recurrence_gives_the_skin_effects_bessel_ratio() {
        for rv in [1e-3, 0.3, 2.5, 7.0, 40.0, 900.0] {
            let x = C64::new(
                rv * core::f64::consts::FRAC_1_SQRT_2,
                rv * core::f64::consts::FRAC_1_SQRT_2,
            );
            // g_1 = r_1 r_2, and r_1 = 1 / (2 / x + r_2): solve for r_1.
            let g = reaction_factors(rv, 1)[1];
            // r_1 (2 / x) = 1 - g_1, so F = 2 r_1 / x = 1 - g_1.
            let ours = C64::ONE - g;
            let theirs = fs_phs::zwikker_kosten_f(rv).unwrap();
            assert!(
                (ours - theirs).abs() <= 1e-12 * theirs.abs().max(1e-3),
                "rv {rv}: {ours:?} against {theirs:?} at {x:?}"
            );
        }
    }

    /// A thin conductor: `g_n = j rv^2 / (4 n (n + 1))`. A thick one: one.
    #[test]
    fn both_limits_of_the_answer() {
        let rv = 1e-2;
        for (n, g) in reaction_factors(rv, 5).iter().enumerate().skip(1) {
            let thin = rv * rv / (4.0 * (n * (n + 1)) as f64);
            assert!((g.im / thin - 1.0).abs() < 1e-4 && g.re.abs() < 1e-4 * thin);
        }
        let thick = reaction_factors(1e3, 1)[1];
        assert!((thick - C64::ONE).abs() < 3e-3, "{thick:?}");
    }
}
