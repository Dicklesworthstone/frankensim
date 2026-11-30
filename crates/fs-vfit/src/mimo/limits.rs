//! Admission limits for delayed multiport fitting and residue repair.

use super::{
    DelayedMimoModel, MimoFitReport, MimoRepairReport, delayed_mimo_vector_fit, frobenius,
    repair_with,
};
use crate::{
    mimo::band_passivity::{exact_reciprocity, validate_delayed_model},
    passivity::PassivityError,
    vf::{FitOptions, VfError},
};
use fs_math::c64::C64;

/// Maximum number of residue updates in one MIMO repair.
pub const MAX_MIMO_REPAIR_ROUNDS: usize = 12;

/// Limits on the repair's work and the change to the original operator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MimoRepairLimits {
    /// Maximum residue updates. Zero allows checking the input without updating it.
    pub max_rounds: usize,
    /// Maximum repair working-payload bytes, excluding caller-owned inputs.
    pub max_working_bytes: usize,
    /// Inclusive maximum relative Frobenius change on the repair band's grid.
    pub max_relative_change: f64,
}

/// A model failed the declared admission limits.
#[derive(Debug, Clone, PartialEq)]
pub enum MimoLimitError {
    /// A limit or the declared band is outside the supported domain.
    InvalidLimits,
    /// Input validation or the numerical fitter failed.
    Fit(VfError),
    /// No tested order at or below the declared cap met the tolerance.
    OrderCap {
        /// Highest admitted trial order.
        max_order: usize,
        /// Lowest finite error among stable trials, if any.
        best_relative_error: Option<f64>,
    },
    /// Certification or repair work failed.
    Repair(PassivityError),
    /// The successful repair would move the operator by too much.
    RepairPerturbation {
        /// Declared inclusive limit.
        maximum: f64,
        /// Measured relative Frobenius change.
        observed: f64,
    },
}

impl core::fmt::Display for MimoLimitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidLimits => f.write_str("invalid delayed MIMO limits"),
            Self::Fit(e) => write!(f, "delayed MIMO fit failed: {e}"),
            Self::OrderCap {
                max_order,
                best_relative_error,
            } => write!(
                f,
                "order cap reached before tolerance (cap {max_order}, best error {best_relative_error:?})"
            ),
            Self::Repair(e) => write!(f, "delayed MIMO repair failed: {e}"),
            Self::RepairPerturbation { maximum, observed } => write!(
                f,
                "unrepairable within budget (observed {observed}, maximum {maximum})"
            ),
        }
    }
}

impl std::error::Error for MimoLimitError {}

/// Try ascending orders through `options.order` and return the lowest stable
/// delayed fit within the inclusive matrix-relative tolerance on the samples.
///
/// # Errors
/// Refuses invalid limits, malformed samples and caps that cannot meet tolerance.
/// A fit returned here still requires the caller's causality, validation and
/// passivity gates.
pub fn fit_delayed_mimo_with_limit(
    omega: &[f64],
    data: &[Vec<C64>],
    ports: usize,
    delays: &[f64],
    options: &FitOptions,
    reciprocal: bool,
    max_relative_error: f64,
) -> Result<(DelayedMimoModel, MimoFitReport), MimoLimitError> {
    if !max_relative_error.is_finite()
        || max_relative_error < 0.0
        || options.order == 0
        || options.order > omega.len().saturating_sub(2)
    {
        return Err(MimoLimitError::InvalidLimits);
    }
    let entries = ports
        .checked_mul(ports)
        .ok_or(MimoLimitError::InvalidLimits)?;
    if entries == 0 || data.len() != omega.len() || delays.len() != entries {
        return Err(MimoLimitError::Fit(VfError::BadSample { index: 0 }));
    }
    for (index, row) in data.iter().enumerate() {
        let norm = frobenius(row);
        if row.len() != entries || !norm.is_finite() || norm <= 0.0 {
            return Err(MimoLimitError::Fit(VfError::BadSample { index }));
        }
    }
    let mut best_relative_error = None;
    let mut last_failure = None;
    for order in 1..=options.order {
        let trial = FitOptions { order, ..*options };
        let (model, report) =
            match delayed_mimo_vector_fit(omega, data, ports, delays, &trial, reciprocal) {
                Ok(result) => result,
                Err(
                    error @ (VfError::BadOrder { .. } | VfError::Eig(_) | VfError::SigmaCollapse),
                ) => {
                    last_failure = Some(error);
                    continue;
                }
                Err(error) => return Err(MimoLimitError::Fit(error)),
            };
        let error = report.max_relative_error;
        if model.model.order() != order
            || !model.model.is_stable()
            || !error.is_finite()
            || !report.rms_relative_error.is_finite()
        {
            continue;
        }
        if error > max_relative_error {
            best_relative_error =
                Some(best_relative_error.map_or(error, |old: f64| old.min(error)));
            continue;
        }
        if omega.iter().all(|&w| {
            model
                .eval_iw(w)
                .iter()
                .all(|z| z.re.is_finite() && z.im.is_finite())
        }) {
            return Ok((model, report));
        }
    }
    if best_relative_error.is_none() {
        if let Some(error) = last_failure {
            return Err(MimoLimitError::Fit(error));
        }
    }
    Err(MimoLimitError::OrderCap {
        max_order: options.order,
        best_relative_error,
    })
}

/// Repair a delayed model with inclusive response, work and round limits.
///
/// The returned repair report contains the existing grid passivity diagnostic.
/// The finite-band enclosure is a separate check.
///
/// # Errors
/// Refuses invalid input, exhausted work or rounds, and a required response
/// change above the limit. A refusal returns no fitted model.
pub fn repair_delayed_mimo_with_limits(
    delayed: &DelayedMimoModel,
    band: (f64, f64),
    limits: MimoRepairLimits,
) -> Result<(DelayedMimoModel, MimoRepairReport), MimoLimitError> {
    if !band.0.is_finite()
        || !band.1.is_finite()
        || band.0 <= 0.0
        || band.1 <= band.0
        || !(band.1 / band.0).is_finite()
        || limits.max_rounds > MAX_MIMO_REPAIR_ROUNDS
        || !limits.max_relative_change.is_finite()
        || limits.max_relative_change < 0.0
    {
        return Err(MimoLimitError::InvalidLimits);
    }
    validate_delayed_model(delayed).map_err(MimoLimitError::Repair)?;
    if delayed.model.reciprocal && !exact_reciprocity(delayed) {
        return Err(MimoLimitError::Repair(PassivityError::InvalidModel {
            what: "reciprocal repair requires mirrored coefficients and delays",
        }));
    }
    let (model, report) = repair_with(
        &delayed.model,
        Some(&delayed.delays),
        band,
        Some(limits.max_working_bytes),
        limits.max_rounds,
    )
    .map_err(MimoLimitError::Repair)?;
    let change = report.max_relative_change;
    if !change.is_finite() || change > limits.max_relative_change {
        return Err(MimoLimitError::RepairPerturbation {
            maximum: limits.max_relative_change,
            observed: change,
        });
    }
    Ok((
        DelayedMimoModel {
            delays: delayed.delays.clone(),
            model,
        },
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{mimo::MimoModel, model::PoleTerm};

    #[test]
    fn delayed_repair_accepts_the_round_ceiling_and_refuses_cap_plus_one() {
        let model = DelayedMimoModel {
            delays: vec![0.0],
            model: MimoModel {
                ports: 1,
                poles: vec![PoleTerm::Real {
                    pole: -30.0,
                    residue: 0.0,
                }],
                residues: vec![vec![C64::from_re(-31.0)]],
                d: vec![1.0],
                e: vec![0.0],
                reciprocal: true,
            },
        };
        let band = (1.0, 1000.0);
        let limits = MimoRepairLimits {
            max_rounds: MAX_MIMO_REPAIR_ROUNDS,
            max_working_bytes: 64 << 20,
            max_relative_change: 10.0,
        };
        let (_, report) = repair_delayed_mimo_with_limits(&model, band, limits).unwrap();
        assert!(report.rounds > 0 && report.rounds <= MAX_MIMO_REPAIR_ROUNDS);
        assert!(matches!(
            repair_delayed_mimo_with_limits(
                &model,
                band,
                MimoRepairLimits {
                    max_rounds: MAX_MIMO_REPAIR_ROUNDS + 1,
                    ..limits
                }
            ),
            Err(MimoLimitError::InvalidLimits)
        ));
        assert!(matches!(
            repair_delayed_mimo_with_limits(
                &model,
                band,
                MimoRepairLimits {
                    max_rounds: 0,
                    ..limits
                }
            ),
            Err(MimoLimitError::Repair(PassivityError::RepairFailed {
                rounds: 0
            }))
        ));
        assert!(matches!(
            repair_delayed_mimo_with_limits(
                &model,
                band,
                MimoRepairLimits {
                    max_working_bytes: 0,
                    ..limits
                },
            ),
            Err(MimoLimitError::Repair(PassivityError::MemoryBudget {
                allowed_bytes: 0,
                ..
            }))
        ));
    }
}
