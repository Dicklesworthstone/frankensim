//! The general multi-winding coupled unit (FE B-W1-ACNET-03, §6.3.1): one
//! core's windings, the leakage impedance of every winding pair on the test
//! base it was measured on, and an optional magnetizing branch. Every
//! transformer form is a configuration of this one primitive (L-10).
//!
//! # Stamp
//!
//! Per unit on the unit's rated apparent power `S` and each winding's own
//! voltage `V_k = v_rated_v * tap` (rated voltage times the operating tap):
//!
//! - The pair leakage `z_ij` (per unit) is the short-circuit impedance seen
//!   from winding `i` with winding `j` shorted and every other winding open.
//!   A pair's `%Z` on its test apparent power `S_t` converts exactly to the
//!   unit base: `z_ij = (r_pct + j x_pct) / 100 * S / S_t`.
//! - With winding 0 as reference, the reduced leakage matrix over windings
//!   `1..n` is `Zb[i][j] = (z_0i + z_0j - z_ij) / 2` (so `Zb[i][i] = z_0i`).
//!   It is the open-circuit impedance matrix of the winding currents
//!   `i_1..i_{n-1}` with `i_0 = -(i_1 + ... + i_{n-1})` (ampere-turn
//!   balance of an ideal core).
//! - The winding admittance `Y_w = A^T Zb^-1 A` with `A = [-1 | I]` relates
//!   the per-unit winding voltages to the per-unit winding currents. The
//!   magnetizing admittance `(g_pct - j b_pct) / 100`, per unit on `S`, adds
//!   to the diagonal entry of the winding it is across.
//! - The terminal matrix in siemens is `Y_terminal = S C^T Y_w C`, where row
//!   `k` of the real matrix `C` is `+1/V_k` at winding `k`'s positive
//!   terminal and `-1/V_k` at its negative terminal.
//!
//! `Y_w` is complex symmetric and `C` is real, so `Y_terminal` is complex
//! symmetric for every connection and clock number [R05]; this module
//! restores that symmetry exactly after the inverse.
//!
//! # Passivity
//!
//! A unit is passive when both the real and the imaginary part of `Zb` are
//! positive semidefinite (the property does not depend on which winding is
//! the reference: another choice is a congruence by a unimodular matrix).
//! A pairwise set can fail it: two half windings each at `0.9 X` of the full
//! winding imply a negative half-to-half leakage reactance. Such a unit is
//! still exact for a fault that loads one pair, so the linear entry points
//! admit it and report [`LeakagePassivity`]; the nonlinear steady state and
//! continuation, which load every winding at once, refuse it
//! ([`AcNetError::NonPassiveLeakage`]).
//!
//! # No claims
//!
//! Winding resistance is used at the reference temperature its pair states
//! (no `rho(T)` correction), and a `%Z` measured at one tap position is never
//! applied at another ([`AcNetError::LeakageOffTestTap`]).

use fs_math::c64::C64;

use crate::{AcNetError, SplitPart};

/// Largest number of windings on one core.
pub const MAX_WINDINGS: usize = 16;

/// Relative tolerance of the passivity test: the smallest eigenvalue of
/// `Re(Zb)` or `Im(Zb)` may be as low as `-LEAKAGE_PSD_REL_TOL * max|Zb|`
/// (rounding on a singular boundary), and no lower.
pub const LEAKAGE_PSD_REL_TOL: f64 = 1e-12;

/// One core: its windings, every pair's leakage and its magnetizing branch.
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledUnit {
    /// The unit's rated apparent power, in volt-amperes: the per-unit base
    /// every pair's `%Z` is converted to.
    pub s_rated_va: f64,
    /// The windings, at least two. Terminals are each winding's `[pos, neg]`
    /// in this order.
    pub windings: Vec<Winding>,
    /// Exactly one entry for every unordered pair of windings.
    pub leakage: Vec<LeakagePair>,
    /// Optional magnetizing branch; `None` is an open magnetizing path.
    pub magnetizing: Option<Magnetizing>,
}

/// One winding of a core.
#[derive(Debug, Clone, PartialEq)]
pub struct Winding {
    /// Winding name, unique within its unit.
    pub id: String,
    /// Positive (dotted) terminal.
    pub pos: String,
    /// Negative terminal.
    pub neg: String,
    /// Rated voltage across the winding, in volts.
    pub v_rated_v: f64,
    /// Operating tap as a ratio of turns to rated turns (1 is rated).
    pub tap: f64,
}

/// The leakage impedance of one winding pair on its test base.
#[derive(Debug, Clone, PartialEq)]
pub struct LeakagePair {
    /// The two windings, by id.
    pub windings: [String; 2],
    /// Resistance, in percent on the test base.
    pub r_pct: f64,
    /// Reactance, in percent on the test base.
    pub x_pct: f64,
    /// Where it was measured.
    pub base: TestBase,
}

/// The base a pair's `%Z` was measured on (FE plan, R08).
#[derive(Debug, Clone, PartialEq)]
pub struct TestBase {
    /// Test apparent power, in volt-amperes.
    pub s_va: f64,
    /// The taps of the pair's two windings (in [`LeakagePair::windings`]
    /// order) during the test.
    pub taps: [f64; 2],
    /// The temperature the resistance is stated at, in degrees Celsius.
    /// Echoed, never corrected.
    pub reference_temperature_c: f64,
}

/// A magnetizing (core) branch across one winding.
#[derive(Debug, Clone, PartialEq)]
pub struct Magnetizing {
    /// The winding it is across, by id.
    pub winding: String,
    /// Core-loss conductance, in percent on the unit base.
    pub g_pct: f64,
    /// Magnetizing susceptance magnitude (inductive), in percent on the
    /// unit base.
    pub b_pct: f64,
}

/// One pair's leakage as stamped: per unit on the unit base.
#[derive(Debug, Clone, PartialEq)]
pub struct StampedPair {
    /// The two windings, by id, in the declared order.
    pub windings: [String; 2],
    /// `z_ij` per unit on [`CoupledUnit::s_rated_va`].
    pub z_pu: C64,
    /// The declared resistance, in percent on `base`.
    pub r_pct: f64,
    /// The declared reactance, in percent on `base`.
    pub x_pct: f64,
    /// The test base it was declared on (power, taps, and the reference
    /// temperature the resistance holds at, echoed and never corrected).
    pub base: TestBase,
}

/// The smallest eigenvalue of one part of the reduced leakage matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartCheck {
    /// Smallest eigenvalue, per unit.
    pub min_eigenvalue: f64,
    /// The admitted shortfall below zero, `LEAKAGE_PSD_REL_TOL * max|Zb|`.
    pub tolerance: f64,
}

impl PartCheck {
    /// Whether this part is positive semidefinite within its tolerance.
    #[must_use]
    pub fn passes(&self) -> bool {
        self.min_eigenvalue >= -self.tolerance
    }
}

/// A stamped pair with a negative resistance or reactance.
#[derive(Debug, Clone, PartialEq)]
pub struct NegativePair {
    /// The two windings, by id.
    pub windings: [String; 2],
    /// The negative part.
    pub part: SplitPart,
    /// Its value, per unit on the unit base.
    pub value_pu: f64,
}

/// Whether a unit's leakage is passive, part by part.
#[derive(Debug, Clone, PartialEq)]
pub struct LeakagePassivity {
    /// `Re(Zb)`.
    pub resistance: PartCheck,
    /// `Im(Zb)`.
    pub reactance: PartCheck,
    /// Stamped pairs with a negative part, in declared order.
    pub negative_pairs: Vec<NegativePair>,
}

impl LeakagePassivity {
    /// Whether both parts pass.
    #[must_use]
    pub fn passive(&self) -> bool {
        self.resistance.passes() && self.reactance.passes()
    }

    /// The first failing part (resistance before reactance).
    #[must_use]
    pub fn failing(&self) -> Option<(SplitPart, PartCheck)> {
        if !self.resistance.passes() {
            Some((SplitPart::Resistance, self.resistance))
        } else if !self.reactance.passes() {
            Some((SplitPart::Reactance, self.reactance))
        } else {
            None
        }
    }
}

/// A validated unit: its pair impedances on the unit base, by winding index.
struct Checked {
    /// `z[i][j]` per unit, `n x n` row-major, zero on the diagonal.
    z: Vec<C64>,
    /// The winding the magnetizing branch is across, and its admittance.
    magnetizing: Option<(usize, C64)>,
}

pub(crate) fn bad(element: &str, reason: &'static str, windings: &[&str]) -> AcNetError {
    AcNetError::BadCoupledUnit {
        element: element.to_string(),
        reason,
        windings: windings.iter().map(|w| (*w).to_string()).collect(),
    }
}

pub(crate) fn non_finite(element: &str, field: &'static str) -> AcNetError {
    AcNetError::NonFinite {
        element: element.to_string(),
        field,
    }
}

pub(crate) fn positive(value: f64, element: &str, field: &'static str) -> Result<(), AcNetError> {
    if !value.is_finite() {
        return Err(non_finite(element, field));
    }
    if value > 0.0 {
        Ok(())
    } else {
        Err(bad(element, field, &[]))
    }
}

impl CoupledUnit {
    /// Terminal node names: each winding's `[pos, neg]`, in winding order.
    #[must_use]
    pub fn terminals(&self) -> Vec<&str> {
        self.windings
            .iter()
            .flat_map(|w| [w.pos.as_str(), w.neg.as_str()])
            .collect()
    }

    fn winding_index(&self, name: &str) -> Option<usize> {
        self.windings.iter().position(|w| w.id == name)
    }

    /// Every check of the description, and the pair impedances by index.
    fn check(&self, element: &str) -> Result<Checked, AcNetError> {
        self.check_windings(element)?;
        let n = self.windings.len();
        let mut z = vec![C64::ZERO; n * n];
        let mut seen = vec![false; n * n];
        for p in &self.leakage {
            let (i, j, v) = self.check_pair(p, element)?;
            if seen[i * n + j] {
                return Err(bad(
                    element,
                    "a winding pair has two leakage entries",
                    &[&p.windings[0], &p.windings[1]],
                ));
            }
            seen[i * n + j] = true;
            seen[j * n + i] = true;
            z[i * n + j] = v;
            z[j * n + i] = v;
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if !seen[i * n + j] {
                    return Err(bad(
                        element,
                        "a winding pair has no leakage entry",
                        &[&self.windings[i].id, &self.windings[j].id],
                    ));
                }
            }
        }
        Ok(Checked {
            z,
            magnetizing: self.check_magnetizing(element)?,
        })
    }

    /// The winding count, the rating and each winding's own fields.
    fn check_windings(&self, element: &str) -> Result<(), AcNetError> {
        let n = self.windings.len();
        if n < 2 {
            return Err(bad(
                element,
                "a coupled unit needs at least two windings",
                &[],
            ));
        }
        if n > MAX_WINDINGS {
            return Err(AcNetError::TooLarge {
                what: "windings on one coupled unit",
                count: n,
                limit: MAX_WINDINGS,
            });
        }
        positive(self.s_rated_va, element, "s_rated_va")?;
        for (k, w) in self.windings.iter().enumerate() {
            if w.id.is_empty() {
                return Err(bad(element, "a winding has an empty id", &[]));
            }
            if self.windings[..k].iter().any(|o| o.id == w.id) {
                return Err(bad(element, "a winding id is declared twice", &[&w.id]));
            }
            if w.pos == w.neg {
                return Err(bad(
                    element,
                    "a winding's two terminals are the same node",
                    &[&w.id],
                ));
            }
            positive(w.v_rated_v, element, "windings.v_rated_v")?;
            positive(w.tap, element, "windings.tap")?;
        }
        Ok(())
    }

    /// One pair's windings by index and its impedance per unit on the unit
    /// base.
    fn check_pair(
        &self,
        p: &LeakagePair,
        element: &str,
    ) -> Result<(usize, usize, C64), AcNetError> {
        let [a, b] = [&p.windings[0], &p.windings[1]];
        let (Some(i), Some(j)) = (self.winding_index(a), self.winding_index(b)) else {
            return Err(bad(
                element,
                "a leakage pair names a winding the unit does not have",
                &[a, b],
            ));
        };
        if i == j {
            return Err(bad(element, "a leakage pair names one winding twice", &[a]));
        }
        if !(p.r_pct.is_finite() && p.x_pct.is_finite()) {
            return Err(non_finite(element, "leakage.z_pct"));
        }
        positive(p.base.s_va, element, "leakage.base.s_va")?;
        for t in p.base.taps {
            positive(t, element, "leakage.base.taps")?;
        }
        if !p.base.reference_temperature_c.is_finite() {
            return Err(non_finite(element, "leakage.base.reference_temperature_c"));
        }
        let operating = [self.windings[i].tap, self.windings[j].tap];
        // Tap positions are discrete settings: the test tap either is the
        // operating tap or it is not.
        #[allow(clippy::float_cmp)]
        let same_tap = operating == p.base.taps;
        if !same_tap {
            return Err(AcNetError::LeakageOffTestTap {
                element: element.to_string(),
                windings: [a.clone(), b.clone()],
                operating,
                test: p.base.taps,
            });
        }
        // Exact base conversion: scaling the test power and the %Z by one
        // power of two leaves every stamped bit unchanged.
        let f = (self.s_rated_va / p.base.s_va) / 100.0;
        Ok((i, j, C64::new(p.r_pct * f, p.x_pct * f)))
    }

    /// The magnetizing branch's winding index and admittance per unit.
    fn check_magnetizing(&self, element: &str) -> Result<Option<(usize, C64)>, AcNetError> {
        let Some(m) = &self.magnetizing else {
            return Ok(None);
        };
        let Some(k) = self.winding_index(&m.winding) else {
            return Err(bad(
                element,
                "the magnetizing branch names a winding the unit does not have",
                &[&m.winding],
            ));
        };
        if !(m.g_pct.is_finite() && m.b_pct.is_finite()) {
            return Err(non_finite(element, "magnetizing"));
        }
        if m.g_pct < 0.0 || m.b_pct < 0.0 || (m.g_pct == 0.0 && m.b_pct == 0.0) {
            return Err(bad(
                element,
                "magnetizing g_pct and b_pct must be non-negative and not both zero",
                &[&m.winding],
            ));
        }
        Ok(Some((k, C64::new(m.g_pct, -m.b_pct).scale(0.01))))
    }

    /// Every pair as stamped, per unit on the unit base, with its declared
    /// `%R`, `%X` and test base, in declared order (L-9: the set the result
    /// was computed from).
    ///
    /// # Errors
    /// Any description error of the unit.
    pub fn stamped_pairs(&self, element: &str) -> Result<Vec<StampedPair>, AcNetError> {
        let checked = self.check(element)?;
        let n = self.windings.len();
        Ok(self
            .leakage
            .iter()
            .map(|p| {
                let i = self.winding_index(&p.windings[0]).unwrap_or(0);
                let j = self.winding_index(&p.windings[1]).unwrap_or(0);
                StampedPair {
                    windings: p.windings.clone(),
                    z_pu: checked.z[i * n + j],
                    r_pct: p.r_pct,
                    x_pct: p.x_pct,
                    base: p.base.clone(),
                }
            })
            .collect())
    }

    /// The passivity of the unit's leakage.
    ///
    /// # Errors
    /// Any description error of the unit.
    pub fn passivity(&self, element: &str) -> Result<LeakagePassivity, AcNetError> {
        let zb = reduced(&self.check(element)?.z, self.windings.len());
        let k = self.windings.len() - 1;
        let scale = zb.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let tolerance = LEAKAGE_PSD_REL_TOL * scale;
        let part = |f: fn(&C64) -> f64| PartCheck {
            min_eigenvalue: min_eigenvalue(zb.iter().map(f).collect(), k),
            tolerance,
        };
        let mut negative_pairs = Vec::new();
        for p in self.stamped_pairs(element)? {
            for (part, value) in [
                (SplitPart::Resistance, p.z_pu.re),
                (SplitPart::Reactance, p.z_pu.im),
            ] {
                if value < 0.0 {
                    negative_pairs.push(NegativePair {
                        windings: p.windings.clone(),
                        part,
                        value_pu: value,
                    });
                }
            }
        }
        Ok(LeakagePassivity {
            resistance: part(|v| v.re),
            reactance: part(|v| v.im),
            negative_pairs,
        })
    }

    /// `Ok` for a passive unit; otherwise [`AcNetError::NonPassiveLeakage`]
    /// with the first failing part and the negative pairs.
    pub(crate) fn require_passive(&self, element: &str) -> Result<(), AcNetError> {
        let p = self.passivity(element)?;
        let Some((part, check)) = p.failing() else {
            return Ok(());
        };
        let mut negative_pairs: Vec<[String; 2]> = Vec::new();
        for n in p.negative_pairs {
            if !negative_pairs.contains(&n.windings) {
                negative_pairs.push(n.windings);
            }
        }
        Err(AcNetError::NonPassiveLeakage {
            element: element.to_string(),
            part,
            min_eigenvalue: check.min_eigenvalue,
            negative_pairs,
        })
    }

    /// The unit's winding branches, whose terminal admittance is
    /// [`CoupledUnit::terminal_admittance`].
    ///
    /// # Errors
    /// Any description error of the unit.
    pub(crate) fn winding_branches(&self, element: &str) -> Result<WindingBranches, AcNetError> {
        let checked = self.check(element)?;
        let n = self.windings.len();
        let zb = reduced(&checked.z, n);
        let volts: Vec<f64> = self.windings.iter().map(|w| w.v_rated_v * w.tap).collect();
        let mut z = vec![C64::ZERO; n * n];
        for a in 1..n {
            for b in 1..n {
                z[a * n + b] =
                    zb[(a - 1) * (n - 1) + b - 1].scale(volts[a] * volts[b] / self.s_rated_va);
            }
        }
        let magnetizing = checked
            .magnetizing
            .map(|(w, y)| (w, y.scale(self.s_rated_va / (volts[w] * volts[w]))));
        Ok(WindingBranches {
            volts,
            z,
            magnetizing,
        })
    }

    /// The terminal admittance matrix `S C^T Y_w C` in siemens, `2n x 2n`
    /// row-major over [`CoupledUnit::terminals`], exactly symmetric.
    ///
    /// # Errors
    /// Any description error, or [`AcNetError::SingularLeakage`].
    pub(crate) fn terminal_admittance(&self, element: &str) -> Result<Vec<C64>, AcNetError> {
        let checked = self.check(element)?;
        let n = self.windings.len();
        let k = n - 1;
        let zb = reduced(&checked.z, n);
        let mut yb = crate::solve::invert(&zb, k).ok_or_else(|| AcNetError::SingularLeakage {
            element: element.to_string(),
        })?;
        // Zb is symmetric by construction; the LU column solves round each
        // side of its inverse differently, so restore the exact symmetry.
        for r in 0..k {
            for c in (r + 1)..k {
                let m = (yb[r * k + c] + yb[c * k + r]).scale(0.5);
                yb[r * k + c] = m;
                yb[c * k + r] = m;
            }
        }
        // Y_w = A^T Yb A with A = [-1 | I]: winding 0 carries minus the sum
        // of the others' currents.
        let mut yw = vec![C64::ZERO; n * n];
        for r in 0..k {
            for c in 0..k {
                let v = yb[r * k + c];
                yw[(r + 1) * n + (c + 1)] = yw[(r + 1) * n + (c + 1)] + v;
                yw[c + 1] = yw[c + 1] - v;
                yw[(r + 1) * n] = yw[(r + 1) * n] - v;
                yw[0] = yw[0] + v;
            }
        }
        if let Some((w, y)) = checked.magnetizing {
            yw[w * n + w] = yw[w * n + w] + y;
        }
        let volts: Vec<f64> = self.windings.iter().map(|w| w.v_rated_v * w.tap).collect();
        let t = 2 * n;
        let mut y = vec![C64::ZERO; t * t];
        for a in 0..n {
            for b in 0..n {
                // V_a * V_b == V_b * V_a exactly, so the stamp keeps Y_w's
                // exact symmetry.
                let f = self.s_rated_va / (volts[a] * volts[b]);
                let v = yw[a * n + b].scale(f);
                y[(2 * a) * t + 2 * b] = v;
                y[(2 * a + 1) * t + (2 * b + 1)] = v;
                y[(2 * a) * t + (2 * b + 1)] = -v;
                y[(2 * a + 1) * t + 2 * b] = -v;
            }
        }
        if !y.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Err(non_finite(element, "terminal admittance"));
        }
        Ok(y)
    }
}

/// A unit as one branch per winding: with `i_w` into each `pos` terminal,
/// the ampere-turn balance is `sum_w volts_w i_w = 0`, and winding `w`'s
/// voltage is `volts_w e + sum_v z_wv i_v` for one core voltage `e`.
pub(crate) struct WindingBranches {
    /// Each winding's rated voltage times its tap, in volts.
    pub(crate) volts: Vec<f64>,
    /// `z_wv` in ohms, `n x n` row-major; winding 0's row and column are
    /// zero, its share being in the others.
    pub(crate) z: Vec<C64>,
    /// The winding the magnetizing branch is across, and its admittance in
    /// siemens.
    pub(crate) magnetizing: Option<(usize, C64)>,
}

/// `Zb[i][j] = (z_0i + z_0j - z_ij) / 2` over windings `1..n`, row-major.
fn reduced(z: &[C64], n: usize) -> Vec<C64> {
    let k = n - 1;
    let mut zb = vec![C64::ZERO; k * k];
    for i in 0..k {
        for j in 0..k {
            let (a, b) = (i + 1, j + 1);
            zb[i * k + j] = (z[a] + z[b] - z[a * n + b]).scale(0.5);
        }
    }
    zb
}

/// Smallest eigenvalue of a small real symmetric `k x k` matrix (row-major),
/// by cyclic Jacobi rotations.
pub(crate) fn min_eigenvalue(mut m: Vec<f64>, k: usize) -> f64 {
    for _ in 0..100 {
        let off: f64 = (0..k)
            .flat_map(|p| ((p + 1)..k).map(move |q| (p, q)))
            .map(|(p, q)| m[p * k + q] * m[p * k + q])
            .sum();
        let all: f64 = m.iter().map(|v| v * v).sum();
        if off <= f64::EPSILON * f64::EPSILON * all {
            break;
        }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = m[p * k + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (m[q * k + q] - m[p * k + p]) / (2.0 * apq);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + theta.mul_add(theta, 1.0).sqrt())
                };
                let c = 1.0 / t.mul_add(t, 1.0).sqrt();
                let s = t * c;
                for r in 0..k {
                    let (rp, rq) = (m[r * k + p], m[r * k + q]);
                    m[r * k + p] = c * rp - s * rq;
                    m[r * k + q] = s * rp + c * rq;
                }
                for r in 0..k {
                    let (pr, qr) = (m[p * k + r], m[q * k + r]);
                    m[p * k + r] = c * pr - s * qr;
                    m[q * k + r] = s * pr + c * qr;
                }
            }
        }
    }
    (0..k).map(|i| m[i * k + i]).fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_min_eigenvalue_of_known_matrices() {
        // [[0.9, 1.1], [1.1, 0.9]] has eigenvalues -0.2 and 2.0.
        let e = min_eigenvalue(vec![0.9, 1.1, 1.1, 0.9], 2);
        assert!((e + 0.2).abs() < 1e-15, "{e}");
        // diag(3, 1, 2) and a rotated 3x3 with eigenvalues 1, 2, 4.
        assert!(
            (min_eigenvalue(vec![3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0], 3) - 1.0).abs()
                < 1e-15
        );
        let a = vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 4.0]; // eig 1, 3, 4
        assert!((min_eigenvalue(a, 3) - 1.0).abs() < 1e-14);
        // A 1x1 matrix is its own eigenvalue, bit for bit.
        assert_eq!(min_eigenvalue(vec![5.0], 1).to_bits(), 5.0_f64.to_bits());
    }
}
