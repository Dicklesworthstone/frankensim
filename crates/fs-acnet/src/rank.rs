//! The numerical rank-loss diagnosis (FE B-W1-ACNET-13, plan §6.3.1 step
//! 3): a nodal matrix, or a fault's `Z_F + A^T Z_bus A`, that after
//! canonicalization and gauge fixing is singular or singular to working
//! precision.
//!
//! - The condition estimate is Higham's 1-norm estimate on the matrix's own
//!   LU factor ([`LuComplex::condition_1`]). A factor whose estimate exceeds
//!   [`CONDITION_LIMIT`] is refused. A pivot that is exactly zero needs no
//!   estimate: κ₁ is infinite.
//! - The near-null vector comes from inverse iteration on that factor or,
//!   when a pivot was exactly zero, on the factor of the matrix shifted by
//!   `u·‖A‖₁` on its diagonal (`u` the unit roundoff). Its large entries
//!   name the terminals.
//! - `lossless_resonance_suspected` holds when no part of the matrix (an
//!   element's stamp; a fault impedance or the network seen by the fault)
//!   dissipates in that mode: the Hermitian part of each part's quadratic
//!   form vanishes on it. Taking the parts one by one keeps a negative
//!   resistance that cancels a positive one from reading as lossless.

use fs_la::eigen_complex::{
    LuComplex, LuComplexError, declared_workers, lu_complex_blocked_with_cancel,
};
use fs_math::c64::C64;

/// The largest 1-norm condition estimate at which a factor is used: 2⁵³,
/// the reciprocal of the unit roundoff. Above it the matrix is singular to
/// working precision, the test LAPACK's xGESVX reports as `INFO = N+1`
/// (`RCOND` below the machine epsilon). The matrix is not equilibrated
/// first, so rows whose scales differ by about 2⁵³ are refused too; a
/// per-unit statement of the network removes such a spread.
pub const CONDITION_LIMIT: f64 = 9_007_199_254_740_992.0;

/// The share of the mode's largest magnitude at which a node takes part.
const TERMINAL_SHARE: f64 = 1e-6;
/// The mode is lossless when its parts' summed |dissipation| is at most
/// this share of their summed |exchange|.
const LOSSLESS_SHARE: f64 = 1e-9;
/// Inverse-iteration steps: each multiplies a near-null mode's lead by the
/// ratio of the next smallest singular value to the smallest.
const INVERSE_ITERATIONS: usize = 3;
/// Diagonal shifts, in units of `u·‖A‖₁`, tried in turn for an exactly
/// singular matrix.
pub(crate) const SHIFTS: [f64; 3] = [1.0, 1e3, 1e6];
pub(crate) const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// How a [`RankLoss`]'s condition estimate was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionMethod {
    /// An elimination pivot was exactly zero: the matrix is singular and
    /// κ₁ is infinite. Nothing is estimated.
    ExactZeroPivot,
    /// Higham's 1-norm estimate (Hager's method in its complex form, as
    /// LAPACK ZLACON) on the LU factor: a lower bound on κ₁.
    HagerHigham1Norm,
}

impl ConditionMethod {
    /// The method's stable name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ExactZeroPivot => "exact_zero_pivot",
            Self::HagerHigham1Norm => "hager_higham_1norm",
        }
    }
}

/// Why a matrix was refused as numerically singular. A numerical refusal,
/// not a physical diagnosis: a shorted ideal source has already been found
/// structurally (`InconsistentIdealSource`) before any factor is formed.
#[derive(Debug, Clone, PartialEq)]
pub struct RankLoss {
    /// κ₁ = ‖A‖₁·‖A⁻¹‖₁ as `method` obtained it: infinite for
    /// [`ConditionMethod::ExactZeroPivot`], above [`CONDITION_LIMIT`] for
    /// [`ConditionMethod::HagerHigham1Norm`].
    pub condition_estimate: f64,
    /// How `condition_estimate` was obtained.
    pub method: ConditionMethod,
    /// The nodes (for a fault, the terminals of its branches) on which the
    /// near-null vector carries at least `1e-6` of its largest magnitude,
    /// sorted. Empty only when no shifted factor could be formed.
    pub terminals: Vec<String>,
    /// No part of the matrix dissipates in the near-null mode, so a purely
    /// reactive path resonant at the solve frequency is suspected. A hint,
    /// never a diagnosis.
    pub lossless_resonance_suspected: bool,
}

impl core::fmt::Display for RankLoss {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.method {
            ConditionMethod::ExactZeroPivot => {
                f.write_str("an elimination pivot is exactly zero")?;
            }
            ConditionMethod::HagerHigham1Norm => write!(
                f,
                "1-norm condition estimate {:e} ({}) exceeds {CONDITION_LIMIT:e}",
                self.condition_estimate,
                self.method.name()
            )?,
        }
        write!(f, "; near-null vector on {:?}", self.terminals)?;
        if self.lossless_resonance_suspected {
            f.write_str(
                "; no part dissipates in that mode, so a lossless path resonant at the solve frequency is suspected",
            )?;
        }
        Ok(())
    }
}

/// A matrix refused as numerically singular, before its terminals are
/// named and its parts examined.
#[derive(Debug)]
pub(crate) struct Singular {
    condition_estimate: f64,
    method: ConditionMethod,
    /// The near-null vector, scaled so its largest entry is 1; empty when no
    /// factor could be formed.
    pub(crate) mode: Vec<C64>,
}

impl Singular {
    pub(crate) const fn new(
        condition_estimate: f64,
        method: ConditionMethod,
        mode: Vec<C64>,
    ) -> Self {
        Self {
            condition_estimate,
            method,
            mode,
        }
    }

    /// The refusal's diagnosis: the names each entry of the mode stands
    /// for, and the quadratic form `uᴴ·Y·u` of each part of the matrix on
    /// the mode.
    pub(crate) fn diagnose<'a>(
        self,
        names: impl Iterator<Item = (&'a str, C64)>,
        parts: impl Iterator<Item = C64>,
    ) -> RankLoss {
        let entries: Vec<(&str, C64)> = names.collect();
        let peak = entries.iter().fold(0.0_f64, |m, (_, v)| m.max(v.abs()));
        let mut terminals: Vec<String> = entries
            .iter()
            .filter(|(_, v)| peak > 0.0 && v.abs() >= TERMINAL_SHARE * peak)
            .map(|(name, _)| (*name).to_string())
            .collect();
        terminals.sort_unstable();
        terminals.dedup();
        let (loss, exchange) = parts.fold((0.0_f64, 0.0_f64), |(l, e), q| {
            (l + q.re.abs(), e + q.abs())
        });
        RankLoss {
            condition_estimate: self.condition_estimate,
            method: self.method,
            terminals,
            lossless_resonance_suspected: exchange > 0.0 && loss <= LOSSLESS_SHARE * exchange,
        }
    }
}

/// Factor the n x n row-major `a`: the factor, or why it is singular,
/// exactly or to working precision.
///
/// # Errors
/// [`LuComplexError::Cancelled`] only.
pub(crate) fn factor(
    a: &[C64],
    n: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Result<LuComplex, Singular>, LuComplexError> {
    // The same bits as the row-by-row elimination for every worker count.
    let workers = declared_workers();
    match lu_complex_blocked_with_cancel(a, n, workers, &mut *cancelled) {
        Ok(lu) => {
            let condition_estimate = lu.condition_1(a, &mut *cancelled)?;
            if condition_estimate <= CONDITION_LIMIT {
                return Ok(Ok(lu));
            }
            Ok(Err(Singular {
                condition_estimate,
                method: ConditionMethod::HagerHigham1Norm,
                mode: near_null(n, |b| lu.solve_with_cancel(b, &mut *cancelled))?,
            }))
        }
        Err(LuComplexError::Singular { .. }) => {
            let norm = (0..n)
                .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
                .fold(0.0_f64, f64::max);
            let unit = if norm > 0.0 {
                norm * UNIT_ROUNDOFF
            } else {
                1.0
            };
            let mut mode = Vec::new();
            for shift in SHIFTS {
                let mut shifted = a.to_vec();
                for i in 0..n {
                    shifted[i * n + i] = shifted[i * n + i] + C64::from_re(unit * shift);
                }
                match lu_complex_blocked_with_cancel(&shifted, n, workers, &mut *cancelled) {
                    Ok(lu) => {
                        mode = near_null(n, |b| lu.solve_with_cancel(b, &mut *cancelled))?;
                        break;
                    }
                    Err(LuComplexError::Singular { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            Ok(Err(Singular {
                condition_estimate: f64::INFINITY,
                method: ConditionMethod::ExactZeroPivot,
                mode,
            }))
        }
        Err(e) => Err(e),
    }
}

/// Inverse iteration by `solve`, an in-place solve with the matrix's factor,
/// from a deterministic start with no structure (so no
/// mode is orthogonal to it by symmetry), each step scaled so its largest
/// entry is 1. A step that overflows keeps the previous vector.
pub(crate) fn near_null<E>(
    n: usize,
    mut solve: impl FnMut(&mut [C64]) -> Result<(), E>,
) -> Result<Vec<C64>, E> {
    const GOLDEN: f64 = 0.618_033_988_749_894_9;
    const ROOT_TWO: f64 = 0.414_213_562_373_095_1;
    let mut x: Vec<C64> = (0..n)
        .map(|i| {
            let t = i as f64;
            C64::new(1.0 + (t * GOLDEN).fract(), (t * ROOT_TWO).fract())
        })
        .collect();
    for _ in 0..INVERSE_ITERATIONS {
        let mut y = x.clone();
        solve(&mut y)?;
        let Some(top) = y
            .iter()
            .copied()
            .reduce(|m, v| if v.abs() > m.abs() { v } else { m })
            .filter(|t| t.abs().is_finite() && t.abs() > 0.0)
        else {
            break;
        };
        x = y.iter().map(|&v| v / top).collect();
    }
    Ok(x)
}
