//! Moving-conductor magnetoquasistatics (A-phi / Eulerian & co-moving frame),
//! A-002 MQS regime monitoring, PO-13 three-way power closure receipts,
//! 2.5-D multislice + skew + end-correction escalation ladder, and analytical
//! moving-slab / induction-rotor / Dowell skin-proximity oracles
//! (`frankensim-ext-em-moving-conductor-jven`, `e4.em_moving_conductor`).
//!
//! This module composes `fs-em`'s native 2-D (`planar::eddy::moving`,
//! `planar::eddy::harmonic::solid`) and 3-D (`spatial::vector_potential::induction`,
//! `spatial::vector_potential::induction::harmonic`) field owners without duplicating
//! PDE assembly or adding any external dependencies.

#![forbid(unsafe_code)]

use core::fmt;

use fs_math::det;

use crate::{
    loss::{LossMechanism, LossOwnershipReceipt, LossResolution},
    planar::eddy::{EddyStep, moving::MovingEddyStep},
    spatial::vector_potential::induction::{
        SpatialInductionStep, harmonic::SpatialHarmonicInductionBalance,
    },
};

/// Vacuum speed of light `c_0` [m/s] (exact SI 2019).
pub const SPEED_OF_LIGHT_M_S: f64 = 299_792_458.0;
/// Vacuum permeability `mu_0` [H/m].
pub const MU_0_H_M: f64 = 4.0e-7 * core::f64::consts::PI;
/// Vacuum permittivity `eps_0 = 1 / (mu_0 * c_0^2)` [F/m].
pub const EPS_0_F_M: f64 = 1.0 / (MU_0_H_M * SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S);

/// Maximum number of axial 2-D slices admitted by the 2.5-D multislice ladder.
pub const MAX_MULTISLICE_COUNT: usize = 256;

/// Authority level for moving-conductor and 2.5-D multislice evaluations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovingConductorAuthority {
    /// Analytical closed-form benchmark oracle (moving slab, induction rotor, Dowell).
    AnalyticOracle,
    /// Discrete 2-D / 3-D finite-element MQS solution with closed PO-13 power ledger.
    DiscreteMqsEstimate,
    /// 2.5-D multislice + skew + calibrated end-correction engineering model.
    Multislice25DEstimate,
}

/// Typed refusal surface for moving-conductor MQS regime checks, PO-13 power closure,
/// frame agreement, and 2.5-D multislice escalation.
#[derive(Debug, Clone, PartialEq)]
pub enum MovingConductorError {
    /// Non-finite, negative, empty, or structurally invalid parameter.
    InvalidInput(&'static str),
    /// Passive Ohmic dissipation was negative beyond numerical noise.
    NegativeOhmicLoss {
        /// Observed Ohmic heat or power [J or W].
        observed: f64,
    },
    /// PO-13 three-way power closure failed (`|dW + Q_ohmic + W_mech - W_source| > tol`).
    PowerClosureViolated {
        /// Signed imbalance [J or W].
        residual: f64,
        /// Admitted tolerance [J or W].
        tolerance: f64,
    },
    /// A-002 MQS regime violated (displacement current or electrical size requires EQS / full-wave).
    MqsRegimeViolated {
        /// Machine-readable reason code.
        reason: &'static str,
        /// Observed dimensionless monitor value.
        observed: f64,
        /// Admitted MQS ceiling.
        limit: f64,
    },
    /// ALE/lab-frame and rotating/co-moving-frame overlap fixture disagreed beyond tolerance.
    FrameDisagreement {
        /// Relative difference in conductor-frame Ohmic dissipation.
        ohmic_rel_diff: f64,
        /// Relative difference in electromagnetic force/torque work or thrust.
        force_rel_diff: f64,
        /// Admitted relative tolerance.
        tolerance: f64,
    },
    /// Cooperative cancellation observed before completion.
    Cancelled,
}

impl fmt::Display for MovingConductorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "moving-conductor MQS error: {self:?}")
    }
}

impl std::error::Error for MovingConductorError {}

fn finite_nonneg(x: f64, msg: &'static str) -> Result<f64, MovingConductorError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(MovingConductorError::InvalidInput(msg))
    }
}

fn finite_pos(x: f64, msg: &'static str) -> Result<f64, MovingConductorError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(MovingConductorError::InvalidInput(msg))
    }
}

fn det_sinh(x: f64) -> f64 {
    if x.abs() < 1.0e-4 {
        let x2 = x * x;
        x * (1.0 + x2 / 6.0 + x2 * x2 / 120.0)
    } else {
        0.5 * (det::exp(x) - det::exp(-x))
    }
}

fn det_cosh(x: f64) -> f64 {
    0.5 * (det::exp(x) + det::exp(-x))
}

/// Physical parameters characterizing a moving-conductor MQS operating point (Assumption A-002).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MqsRegimeInput {
    /// Characteristic excitation/slip electrical frequency `f` [Hz] (`>= 0`).
    pub frequency_hz: f64,
    /// Characteristic device / conductor length `L` [m] (`> 0`).
    pub characteristic_length_m: f64,
    /// Maximum conductor velocity magnitude `|v|` [m/s] (`>= 0`).
    pub conductor_speed_m_s: f64,
    /// Electrical conductivity `sigma` [S/m] (`>= 0`; 0 for insulating gap).
    pub conductivity_s_m: f64,
    /// Relative magnetic permeability `mu_r` (`>= 1`).
    pub relative_permeability: f64,
    /// Relative dielectric permittivity `eps_r` (`>= 1`).
    pub relative_permittivity: f64,
    /// Maximum mesh cell diameter `h_max` in conducting zone [m] (`> 0`).
    pub max_cell_diameter_m: f64,
}

/// Admissible A-002 MQS dimensionless regime limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MqsRegimeLimits {
    /// Maximum relativistic velocity ratio `|v| / c_0` (default `1e-3`).
    pub max_beta_velocity: f64,
    /// Maximum electrical size `L / lambda_em` before full-wave escalation (default `0.05`).
    pub max_electrical_size: f64,
    /// Maximum displacement-to-conduction ratio `omega * eps / sigma` in conductors (default `1e-2`).
    pub max_displacement_to_conduction: f64,
    /// Maximum unstabilized cell magnetic Peclet number `0.5 * mu * sigma * |v| * h` (default `1.0`).
    pub max_cell_magnetic_peclet: f64,
}

impl Default for MqsRegimeLimits {
    fn default() -> Self {
        Self {
            max_beta_velocity: 1.0e-3,
            max_electrical_size: 0.05,
            max_displacement_to_conduction: 1.0e-2,
            max_cell_magnetic_peclet: 1.0,
        }
    }
}

/// Outcome of the A-002 MQS regime & mesh-resolution monitor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MqsRegimeStatus {
    /// Strictly within non-relativistic MQS displacement-current, wavelength, and Peclet bounds.
    AdmittedMqs,
    /// Displacement current, electrical size, or velocity violates MQS; escalate to separate EQS / full-wave `[M]` regime.
    EscalateToFullWaveOrEqs {
        /// Machine-readable escalation trigger reason.
        reason: &'static str,
    },
    /// MQS PDE regime is valid, but spatial mesh cell magnetic Peclet exceeds unstabilized limit.
    MeshRefinementRequired {
        /// Machine-readable refinement trigger reason.
        reason: &'static str,
    },
}

/// Auditable A-002 MQS regime receipt with all dimensionless monitors logged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MqsRegimeReceipt {
    /// Relativistic speed ratio `|v| / c_0`.
    pub beta_velocity: f64,
    /// Electrical size `L / lambda_em = f * L * sqrt(mu * eps)`.
    pub electrical_size: f64,
    /// Displacement-to-conduction current ratio `omega * eps / sigma` (`None` in lossless insulator `sigma == 0`).
    pub displacement_to_conduction: Option<f64>,
    /// Magnetic Reynolds number `Re_m = mu * sigma * |v| * L`.
    pub magnetic_reynolds: f64,
    /// Electromagnetic skin depth `delta = sqrt(2 / (omega * mu * sigma))` [m] (`None` at DC or insulator).
    pub skin_depth_m: Option<f64>,
    /// Cell magnetic Peclet number `Pe_m = 0.5 * mu * sigma * |v| * h_max`.
    pub cell_magnetic_peclet: f64,
    /// Regime admission or explicit escalation trigger.
    pub status: MqsRegimeStatus,
}

/// Evaluate A-002 MQS dimensionless regime monitors and classify admission vs escalation.
pub fn evaluate_mqs_regime(
    input: MqsRegimeInput,
    limits: MqsRegimeLimits,
) -> Result<MqsRegimeReceipt, MovingConductorError> {
    finite_nonneg(input.frequency_hz, "frequency_hz must be finite non-negative")?;
    finite_pos(
        input.characteristic_length_m,
        "characteristic_length_m must be finite positive",
    )?;
    finite_nonneg(
        input.conductor_speed_m_s,
        "conductor_speed_m_s must be finite non-negative",
    )?;
    finite_nonneg(
        input.conductivity_s_m,
        "conductivity_s_m must be finite non-negative",
    )?;
    finite_pos(
        input.relative_permeability,
        "relative_permeability must be finite positive",
    )?;
    finite_pos(
        input.relative_permittivity,
        "relative_permittivity must be finite positive",
    )?;
    if input.relative_permeability < 1.0 || input.relative_permittivity < 1.0 {
        return Err(MovingConductorError::InvalidInput(
            "relative_permeability and relative_permittivity must be >= 1.0",
        ));
    }
    finite_pos(
        input.max_cell_diameter_m,
        "max_cell_diameter_m must be finite positive",
    )?;
    finite_pos(limits.max_beta_velocity, "max_beta_velocity must be positive")?;
    finite_pos(
        limits.max_electrical_size,
        "max_electrical_size must be positive",
    )?;
    finite_pos(
        limits.max_displacement_to_conduction,
        "max_displacement_to_conduction must be positive",
    )?;
    finite_pos(
        limits.max_cell_magnetic_peclet,
        "max_cell_magnetic_peclet must be positive",
    )?;

    let mu = input.relative_permeability * MU_0_H_M;
    let eps = input.relative_permittivity * EPS_0_F_M;
    let omega = 2.0 * core::f64::consts::PI * input.frequency_hz;
    let beta_velocity = input.conductor_speed_m_s / SPEED_OF_LIGHT_M_S;
    let electrical_size = input.frequency_hz * input.characteristic_length_m * det::sqrt(mu * eps);
    let displacement_to_conduction = if input.conductivity_s_m > 0.0 {
        Some(omega * eps / input.conductivity_s_m)
    } else {
        None
    };
    let magnetic_reynolds =
        mu * input.conductivity_s_m * input.conductor_speed_m_s * input.characteristic_length_m;
    let skin_depth_m = if omega > 0.0 && input.conductivity_s_m > 0.0 {
        Some(det::sqrt(2.0 / (omega * mu * input.conductivity_s_m)))
    } else {
        None
    };
    let cell_magnetic_peclet =
        0.5 * mu * input.conductivity_s_m * input.conductor_speed_m_s * input.max_cell_diameter_m;

    let status = if beta_velocity > limits.max_beta_velocity {
        MqsRegimeStatus::EscalateToFullWaveOrEqs {
            reason: "relativistic_velocity_ratio_exceeded",
        }
    } else if electrical_size > limits.max_electrical_size {
        MqsRegimeStatus::EscalateToFullWaveOrEqs {
            reason: "wavelength_electrical_size_exceeds_mqs_a002",
        }
    } else if displacement_to_conduction
        .is_some_and(|ratio| ratio > limits.max_displacement_to_conduction)
    {
        MqsRegimeStatus::EscalateToFullWaveOrEqs {
            reason: "displacement_current_exceeds_mqs_a002",
        }
    } else if cell_magnetic_peclet > limits.max_cell_magnetic_peclet {
        MqsRegimeStatus::MeshRefinementRequired {
            reason: "cell_magnetic_peclet_exceeds_limit",
        }
    } else {
        MqsRegimeStatus::AdmittedMqs
    };

    Ok(MqsRegimeReceipt {
        beta_velocity,
        electrical_size,
        displacement_to_conduction,
        magnetic_reynolds,
        skin_depth_m,
        cell_magnetic_peclet,
        status,
    })
}

/// Strictly enforce A-002 MQS admission, returning a typed refusal if escalation is triggered.
pub fn admit_mqs_regime(
    input: MqsRegimeInput,
    limits: MqsRegimeLimits,
) -> Result<MqsRegimeReceipt, MovingConductorError> {
    let rcpt = evaluate_mqs_regime(input, limits)?;
    match rcpt.status {
        MqsRegimeStatus::AdmittedMqs => Ok(rcpt),
        MqsRegimeStatus::EscalateToFullWaveOrEqs { reason } => {
            let (observed, limit) = match reason {
                "relativistic_velocity_ratio_exceeded" => {
                    (rcpt.beta_velocity, limits.max_beta_velocity)
                }
                "wavelength_electrical_size_exceeds_mqs_a002" => {
                    (rcpt.electrical_size, limits.max_electrical_size)
                }
                _ => (
                    rcpt.displacement_to_conduction.unwrap_or(f64::INFINITY),
                    limits.max_displacement_to_conduction,
                ),
            };
            Err(MovingConductorError::MqsRegimeViolated {
                reason,
                observed,
                limit,
            })
        }
        MqsRegimeStatus::MeshRefinementRequired { reason } => {
            Err(MovingConductorError::MqsRegimeViolated {
                reason,
                observed: rcpt.cell_magnetic_peclet,
                limit: limits.max_cell_magnetic_peclet,
            })
        }
    }
}

/// Distinct thermal-only export for `fs-thermal` (PO-13): carries ONLY conductor-frame
/// irreversible Ohmic dissipation `q = J · (E + v x B) >= 0`, NEVER Lorentz mechanical power!
#[derive(Debug, Clone, PartialEq)]
pub struct ConductorThermalExport {
    /// Step duration `dt` [s] (`None` for steady time-harmonic cycle-mean power).
    pub interval_s: Option<f64>,
    /// Irreversible conductor-frame Ohmic heat deposited over the interval [J] (`0.0` for steady harmonic).
    pub ohmic_heat_j: f64,
    /// Mean irreversible Ohmic dissipation power [W] (`>= 0`).
    pub mean_ohmic_power_w: f64,
}

impl ConductorThermalExport {
    /// Convert this resolved conductor-frame Ohmic export into a PO-2 [`LossOwnershipReceipt`]
    /// so `fs-thermal` and [`crate::loss::LossOwnershipLedger`] cannot double-count eddy loss.
    pub fn into_loss_ownership_receipt(
        &self,
        loss_id: impl Into<String>,
        region_id: impl Into<String>,
    ) -> LossOwnershipReceipt {
        let region_id = region_id.into();
        LossOwnershipReceipt {
            loss_id: loss_id.into(),
            exclusions: vec![
                format!("steinmetz_or_bertotti_eddy_excluded_on_{region_id}"),
                "lorentz_mechanical_work_strictly_excluded_from_thermal_credit".to_string(),
            ],
            region_id,
            mechanism: LossMechanism::CoreEddy,
            resolved_or_modelled: LossResolution::ResolvedFieldPhysics,
            upstream_debit_w: self.mean_ohmic_power_w,
            thermal_credit_w: self.mean_ohmic_power_w,
        }
    }
}

/// Distinct mechanical-only export for `fs-mbd` / mechanical receivers (PO-13):
/// carries ONLY Lorentz electromagnetic-to-mechanical transfer `(J x B) · v`, NEVER Ohmic heat!
#[derive(Debug, Clone, PartialEq)]
pub struct LorentzMechanicalExport {
    /// Step duration `dt` [s] (`None` for steady time-harmonic cycle-mean power).
    pub interval_s: Option<f64>,
    /// Electromagnetic work delivered to prescribed motion over the interval [J].
    /// Positive = motoring (field pushes conductor); negative = generating (motion drives currents).
    pub lorentz_mechanical_work_j: f64,
    /// Mean electromagnetic-to-mechanical power [W].
    pub mean_mechanical_power_w: f64,
}

/// Audited PO-13 three-way electromagnetic power-closure receipt:
/// `delta_stored + q_ohmic + w_mechanical = w_source` with distinct thermal and mechanical exports.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreeWayPowerClosureReceipt {
    /// Human-readable origin tag (e.g., `"planar_moving_eddy"`, `"spatial_3d_aphi"`, `"spatial_harmonic_3d"`).
    pub formulation: &'static str,
    /// Change in magnetic stored energy `W_after - W_before` [J] (`0.0` for steady harmonic).
    pub delta_stored_j: f64,
    /// Total electrical + boundary + parameter supply work [J] (or mean power [W] in harmonic mode).
    pub total_supplied_work_or_power: f64,
    /// Signed three-way closure residual [J] (or [W] in harmonic mode).
    pub closure_residual: f64,
    /// Distinct conductor-frame Ohmic export (ONLY this enters `fs-thermal`).
    pub thermal_export: ConductorThermalExport,
    /// Distinct Lorentz mechanical work export (ONLY this enters mechanical receivers).
    pub mechanical_export: LorentzMechanicalExport,
    /// Authority tag.
    pub authority: MovingConductorAuthority,
}

impl ThreeWayPowerClosureReceipt {
    /// Audit PO-13 three-way closure directly from a 2-D `PlanarEddy::step_with_eulerian_velocity_candidate` step.
    pub fn from_planar_moving_step(
        step: &MovingEddyStep,
        dt_s: f64,
        tolerance_j: f64,
    ) -> Result<Self, MovingConductorError> {
        finite_pos(dt_s, "dt_s must be finite positive")?;
        finite_pos(tolerance_j, "tolerance_j must be finite positive")?;
        if !step.heat_j.is_finite() || step.heat_j < -1.0e-15 {
            return Err(MovingConductorError::NegativeOhmicLoss {
                observed: step.heat_j,
            });
        }
        let heat_j = step.heat_j.max(0.0);
        let delta_stored_j = step.stored_after_j - step.stored_before_j;
        let residual =
            (delta_stored_j + heat_j + step.mechanical_work_j) - step.supplied_work_j;
        if !residual.is_finite() || residual.abs() > tolerance_j {
            return Err(MovingConductorError::PowerClosureViolated {
                residual,
                tolerance: tolerance_j,
            });
        }
        let mean_ohmic_power_w = heat_j / dt_s;
        let mean_mechanical_power_w = step.mechanical_work_j / dt_s;
        if !mean_ohmic_power_w.is_finite() || !mean_mechanical_power_w.is_finite() {
            return Err(MovingConductorError::InvalidInput(
                "mean power overflowed representable finite range",
            ));
        }
        Ok(Self {
            formulation: "planar_moving_eddy",
            delta_stored_j,
            total_supplied_work_or_power: step.supplied_work_j,
            closure_residual: residual,
            thermal_export: ConductorThermalExport {
                interval_s: Some(dt_s),
                ohmic_heat_j: heat_j,
                mean_ohmic_power_w,
            },
            mechanical_export: LorentzMechanicalExport {
                interval_s: Some(dt_s),
                lorentz_mechanical_work_j: step.mechanical_work_j,
                mean_mechanical_power_w,
            },
            authority: MovingConductorAuthority::DiscreteMqsEstimate,
        })
    }

    /// Audit PO-13 three-way closure directly from a 3-D `SpatialInduction` `A-phi` step.
    pub fn from_spatial_induction_step(
        step: &SpatialInductionStep,
        dt_s: f64,
        tolerance_j: f64,
    ) -> Result<Self, MovingConductorError> {
        finite_pos(dt_s, "dt_s must be finite positive")?;
        finite_pos(tolerance_j, "tolerance_j must be finite positive")?;
        if !step.heat_j.is_finite() || step.heat_j < -1.0e-15 {
            return Err(MovingConductorError::NegativeOhmicLoss {
                observed: step.heat_j,
            });
        }
        let heat_j = step.heat_j.max(0.0);
        let delta_stored_j = step.stored_after_j - step.stored_before_j;
        let supplied = step.impressed_work_j
            + step.terminal_work_j
            + step.magnetic_boundary_work_j
            + step.parameter_work_j;
        let residual = (delta_stored_j + heat_j + step.mechanical_work_j) - supplied;
        if !residual.is_finite() || residual.abs() > tolerance_j {
            return Err(MovingConductorError::PowerClosureViolated {
                residual,
                tolerance: tolerance_j,
            });
        }
        let mean_ohmic_power_w = heat_j / dt_s;
        let mean_mechanical_power_w = step.mechanical_work_j / dt_s;
        if !mean_ohmic_power_w.is_finite() || !mean_mechanical_power_w.is_finite() {
            return Err(MovingConductorError::InvalidInput(
                "mean power overflowed representable finite range",
            ));
        }
        Ok(Self {
            formulation: "spatial_3d_aphi",
            delta_stored_j,
            total_supplied_work_or_power: supplied,
            closure_residual: residual,
            thermal_export: ConductorThermalExport {
                interval_s: Some(dt_s),
                ohmic_heat_j: heat_j,
                mean_ohmic_power_w,
            },
            mechanical_export: LorentzMechanicalExport {
                interval_s: Some(dt_s),
                lorentz_mechanical_work_j: step.mechanical_work_j,
                mean_mechanical_power_w,
            },
            authority: MovingConductorAuthority::DiscreteMqsEstimate,
        })
    }

    /// Audit PO-13 cycle-mean three-way power closure directly from a 3-D harmonic `A-phi` response.
    pub fn from_spatial_harmonic_balance(
        balance: &SpatialHarmonicInductionBalance,
        tolerance_w: f64,
    ) -> Result<Self, MovingConductorError> {
        finite_pos(tolerance_w, "tolerance_w must be finite positive")?;
        if !balance.mean_ohmic_power_w.is_finite() || balance.mean_ohmic_power_w < -1.0e-15 {
            return Err(MovingConductorError::NegativeOhmicLoss {
                observed: balance.mean_ohmic_power_w,
            });
        }
        let ohmic_w = balance.mean_ohmic_power_w.max(0.0);
        let residual =
            (ohmic_w + balance.mean_mechanical_power_w) - balance.mean_supplied_power_w;
        if !residual.is_finite() || residual.abs() > tolerance_w {
            return Err(MovingConductorError::PowerClosureViolated {
                residual,
                tolerance: tolerance_w,
            });
        }
        Ok(Self {
            formulation: "spatial_harmonic_3d_aphi",
            delta_stored_j: 0.0,
            total_supplied_work_or_power: balance.mean_supplied_power_w,
            closure_residual: residual,
            thermal_export: ConductorThermalExport {
                interval_s: None,
                ohmic_heat_j: 0.0,
                mean_ohmic_power_w: ohmic_w,
            },
            mechanical_export: LorentzMechanicalExport {
                interval_s: None,
                lorentz_mechanical_work_j: 0.0,
                mean_mechanical_power_w: balance.mean_mechanical_power_w,
            },
            authority: MovingConductorAuthority::DiscreteMqsEstimate,
        })
    }

    /// Audit PO-13 closure for a stationary co-moving-frame `EddyStep` (zero conductor velocity in frame).
    pub fn from_stationary_eddy_step(
        step: &EddyStep,
        dt_s: f64,
        tolerance_j: f64,
    ) -> Result<Self, MovingConductorError> {
        finite_pos(dt_s, "dt_s must be finite positive")?;
        finite_pos(tolerance_j, "tolerance_j must be finite positive")?;
        if !step.heat_j.is_finite() || step.heat_j < -1.0e-15 {
            return Err(MovingConductorError::NegativeOhmicLoss {
                observed: step.heat_j,
            });
        }
        let heat_j = step.heat_j.max(0.0);
        let delta_stored_j = step.stored_after_j - step.stored_before_j;
        let supplied = step.supplied_work_j + step.parameter_work_j;
        let residual = (delta_stored_j + heat_j) - supplied;
        if !residual.is_finite() || residual.abs() > tolerance_j {
            return Err(MovingConductorError::PowerClosureViolated {
                residual,
                tolerance: tolerance_j,
            });
        }
        let mean_ohmic_power_w = heat_j / dt_s;
        if !mean_ohmic_power_w.is_finite() {
            return Err(MovingConductorError::InvalidInput(
                "mean Ohmic power overflowed representable finite range",
            ));
        }
        Ok(Self {
            formulation: "planar_comoving_eddy",
            delta_stored_j,
            total_supplied_work_or_power: supplied,
            closure_residual: residual,
            thermal_export: ConductorThermalExport {
                interval_s: Some(dt_s),
                ohmic_heat_j: heat_j,
                mean_ohmic_power_w,
            },
            mechanical_export: LorentzMechanicalExport {
                interval_s: Some(dt_s),
                lorentz_mechanical_work_j: 0.0,
                mean_mechanical_power_w: 0.0,
            },
            authority: MovingConductorAuthority::DiscreteMqsEstimate,
        })
    }
}

/// Receipt verifying ALE / lab-frame vs co-moving / rotating-frame equivalence on an overlap fixture.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameAgreementReceipt {
    /// Conductor-frame Ohmic heat/power in Eulerian / lab frame [J or W].
    pub lab_frame_ohmic: f64,
    /// Conductor-frame Ohmic heat/power in co-moving / rotating frame [J or W].
    pub comoving_frame_ohmic: f64,
    /// Relative discrepancy in conductor-frame Ohmic dissipation.
    pub ohmic_rel_diff: f64,
    /// Electromagnetic force/torque/thrust in Eulerian / lab frame [N or N m].
    pub lab_frame_force_or_torque: f64,
    /// Electromagnetic force/torque/thrust in co-moving / rotating frame [N or N m].
    pub comoving_frame_force_or_torque: f64,
    /// Relative discrepancy in electromagnetic force/torque.
    pub force_rel_diff: f64,
    /// Admitted relative tolerance.
    pub tolerance: f64,
}

/// Metamorphic gate verifying that Eulerian/lab-frame (`v != 0`) and co-moving/rotating-frame
/// (`v = 0` with Doppler-shifted slip/transported excitation) agree on physical Ohmic dissipation
/// and electromagnetic force/torque within `rel_tolerance`.
pub fn verify_frame_agreement(
    lab_frame_ohmic: f64,
    comoving_frame_ohmic: f64,
    lab_frame_force_or_torque: f64,
    comoving_frame_force_or_torque: f64,
    rel_tolerance: f64,
) -> Result<FrameAgreementReceipt, MovingConductorError> {
    finite_nonneg(lab_frame_ohmic, "lab_frame_ohmic must be non-negative")?;
    finite_nonneg(
        comoving_frame_ohmic,
        "comoving_frame_ohmic must be non-negative",
    )?;
    if !lab_frame_force_or_torque.is_finite() || !comoving_frame_force_or_torque.is_finite() {
        return Err(MovingConductorError::InvalidInput(
            "force/torque values must be finite",
        ));
    }
    finite_pos(rel_tolerance, "rel_tolerance must be finite positive")?;

    let ohmic_scale = lab_frame_ohmic.abs().max(comoving_frame_ohmic.abs()).max(1.0e-30);
    let ohmic_rel_diff = (lab_frame_ohmic - comoving_frame_ohmic).abs() / ohmic_scale;
    let force_scale = lab_frame_force_or_torque
        .abs()
        .max(comoving_frame_force_or_torque.abs())
        .max(1.0e-30);
    let force_rel_diff =
        (lab_frame_force_or_torque - comoving_frame_force_or_torque).abs() / force_scale;

    if ohmic_rel_diff > rel_tolerance || force_rel_diff > rel_tolerance {
        return Err(MovingConductorError::FrameDisagreement {
            ohmic_rel_diff,
            force_rel_diff,
            tolerance: rel_tolerance,
        });
    }
    Ok(FrameAgreementReceipt {
        lab_frame_ohmic,
        comoving_frame_ohmic,
        ohmic_rel_diff,
        lab_frame_force_or_torque,
        comoving_frame_force_or_torque,
        force_rel_diff,
        tolerance: rel_tolerance,
    })
}

/// Parameters for the exact 1-D travelling-wave moving conducting slab oracle
/// (ideal iron backing at `y = d`, tangential `H_x(x, 0, t) = H_0 cos(omega t - k x)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingSlabAnalyticSpec {
    /// Conducting slab thickness `d` [m] (`> 0`).
    pub thickness_m: f64,
    /// Slab conductivity `sigma` [S/m] (`> 0`).
    pub conductivity_s_m: f64,
    /// Slab magnetic permeability `mu` [H/m] (`> 0`).
    pub permeability_h_m: f64,
    /// Travelling-wave wavenumber `k = 2*pi / lambda_pole` [1/m] (`> 0`).
    pub wavenumber_per_m: f64,
    /// Stator electrical angular frequency `omega` [rad/s] (`> 0`).
    pub electrical_omega_rad_s: f64,
    /// Conductor velocity along wave propagation direction `v` [m/s] (signed).
    pub conductor_velocity_m_s: f64,
    /// Peak tangential surface magnetic field amplitude `H_0` [A/m] (`> 0`).
    pub surface_h_peak_a_m: f64,
    /// Active surface area `A = L_x * L_z` [m^2] (`> 0`).
    pub active_area_m2: f64,
}

/// Exact analytical moving-slab induction solution with three-way power closure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingSlabAnalyticSolution {
    /// Synchronous travelling-wave phase speed `v_s = omega / k` [m/s].
    pub wave_speed_m_s: f64,
    /// Per-unit slip `s = (v_s - v) / v_s` (`1` = locked, `0` = sync, `< 0` = generator).
    pub slip: f64,
    /// Slip angular frequency `omega_slip = omega - k v` [rad/s].
    pub slip_omega_rad_s: f64,
    /// Electromagnetic airgap power entering slab [W] (`< 0` in generator regime).
    pub airgap_power_w: f64,
    /// Conductor-frame irreversible Ohmic power [W] (ALWAYS `>= 0`).
    pub ohmic_power_w: f64,
    /// Lorentz electromagnetic-to-mechanical shaft power `F_x * v` [W].
    pub mechanical_power_w: f64,
    /// Total tangential Lorentz thrust force `F_x` [N].
    pub thrust_force_n: f64,
    /// Exact three-way power closure defect `|(P_ohmic + P_mech) - P_airgap|` [W].
    pub power_closure_residual_w: f64,
    /// Authority tag (`AnalyticOracle`).
    pub authority: MovingConductorAuthority,
}

/// Evaluate the exact analytical 1-D moving conducting slab using pure real `f64` math.
pub fn solve_moving_slab_analytic(
    spec: MovingSlabAnalyticSpec,
) -> Result<MovingSlabAnalyticSolution, MovingConductorError> {
    finite_pos(spec.thickness_m, "thickness_m must be finite positive")?;
    finite_pos(
        spec.conductivity_s_m,
        "conductivity_s_m must be finite positive",
    )?;
    finite_pos(
        spec.permeability_h_m,
        "permeability_h_m must be finite positive",
    )?;
    finite_pos(
        spec.wavenumber_per_m,
        "wavenumber_per_m must be finite positive",
    )?;
    finite_pos(
        spec.electrical_omega_rad_s,
        "electrical_omega_rad_s must be finite positive",
    )?;
    if !spec.conductor_velocity_m_s.is_finite() {
        return Err(MovingConductorError::InvalidInput(
            "conductor_velocity_m_s must be finite",
        ));
    }
    finite_pos(
        spec.surface_h_peak_a_m,
        "surface_h_peak_a_m must be finite positive",
    )?;
    finite_pos(spec.active_area_m2, "active_area_m2 must be finite positive")?;

    let k = spec.wavenumber_per_m;
    let omega = spec.electrical_omega_rad_s;
    let v = spec.conductor_velocity_m_s;
    let v_s = omega / k;
    let omega_slip = omega - k * v;
    let slip = omega_slip / omega;

    let k2 = k * k;
    let imag_term = spec.permeability_h_m * spec.conductivity_s_m * omega_slip;
    let r = k2.hypot(imag_term);
    let alpha = det::sqrt(0.5 * (r + k2));
    // Exact cancellation-free imaginary wave number from 2 * alpha * beta = mu * sigma * omega_slip:
    let beta = imag_term / (2.0 * alpha);

    let u = alpha * spec.thickness_m;
    let w = beta * spec.thickness_m;
    // Overflow-safe, cancellation-free exact coth(u + i w) = c_re + i c_im
    // using cosh(2u) - cos(2w) = 2 * (sinh^2(u) + sin^2(w)):
    let (c_re, c_im, denom) = if u > 25.0 {
        (1.0, 0.0, 0.0)
    } else {
        let su = det_sinh(u);
        let sw = det::sin(w);
        let denom = 2.0 * (su * su + sw * sw);
        if !denom.is_finite() || denom <= 0.0 {
            return Err(MovingConductorError::InvalidInput(
                "degenerate thin-slab wave denominator",
            ));
        }
        (det_sinh(2.0 * u) / denom, -det::sin(2.0 * w) / denom, denom)
    };

    let alpha2_beta2 = alpha * alpha + beta * beta;
    let h0_sq = spec.surface_h_peak_a_m * spec.surface_h_peak_a_m;
    let z_re = omega * spec.permeability_h_m * (c_re * beta - c_im * alpha) / alpha2_beta2;
    let airgap_power_w = 0.5 * h0_sq * z_re * spec.active_area_m2;
    let thrust_force_n = airgap_power_w / v_s;
    let mechanical_power_w = thrust_force_n * v;

    // Independent direct volume integral of conductor-frame Ohmic dissipation 0.5 * sigma * int |E'_z|^2 dy:
    let ohmic_power_w = if omega_slip == 0.0 {
        0.0
    } else if u > 25.0 {
        0.5 * h0_sq
            * spec.permeability_h_m
            * omega_slip
            * beta
            / alpha2_beta2
            * spec.active_area_m2
    } else {
        let two_w = 2.0 * w;
        let sin_term = if two_w.abs() < 1.0e-7 {
            spec.thickness_m * (1.0 - two_w * two_w / 6.0)
        } else {
            det::sin(two_w) / (2.0 * beta)
        };
        let integral_factor = det_sinh(2.0 * u) / (2.0 * alpha) + sin_term;
        0.5 * spec.conductivity_s_m
            * omega_slip
            * omega_slip
            * (spec.permeability_h_m * spec.surface_h_peak_a_m).powi(2)
            / alpha2_beta2
            * (integral_factor / denom)
            * spec.active_area_m2
    };
    let power_closure_residual_w = ((ohmic_power_w + mechanical_power_w) - airgap_power_w).abs();
    if !airgap_power_w.is_finite()
        || !ohmic_power_w.is_finite()
        || !mechanical_power_w.is_finite()
        || !thrust_force_n.is_finite()
        || !power_closure_residual_w.is_finite()
    {
        return Err(MovingConductorError::InvalidInput(
            "moving-slab analytical solution overflowed representable finite range",
        ));
    }

    Ok(MovingSlabAnalyticSolution {
        wave_speed_m_s: v_s,
        slip,
        slip_omega_rad_s: omega_slip,
        airgap_power_w,
        ohmic_power_w,
        mechanical_power_w,
        thrust_force_n,
        power_closure_residual_w,
        authority: MovingConductorAuthority::AnalyticOracle,
    })
}

/// Parameters for a cylindrical solid/cage induction rotor torque-slip oracle: a closed form
/// for a thin conducting shell, not the published TEAM 30a motor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InductionRotorEnvelopeSpec {
    /// Rotor outer active radius `R` [m] (`> 0`).
    pub rotor_radius_m: f64,
    /// Conducting shell / rotor bar effective radial depth `d` [m] (`> 0`, `< R`).
    pub conducting_shell_thickness_m: f64,
    /// Axial active stack length `L` [m] (`> 0`).
    pub stack_length_m: f64,
    /// Number of magnetic pole pairs `p` (`>= 1`).
    pub pole_pairs: usize,
    /// Rotor conductor electrical conductivity `sigma` [S/m] (`> 0`).
    pub conductivity_s_m: f64,
    /// Rotor conductor permeability `mu` [H/m] (`> 0`).
    pub permeability_h_m: f64,
    /// Stator electrical angular frequency `omega_e` [rad/s] (`> 0`).
    pub stator_omega_rad_s: f64,
    /// Rotor mechanical angular speed `omega_r` [rad/s] (signed).
    pub rotor_omega_rad_s: f64,
    /// Peak stator travelling current-sheet tangential field `H_0` [A/m] (`> 0`).
    pub airgap_h_peak_a_m: f64,
}

/// Induction-rotor torque, rotor loss, shaft power, and power closure envelope point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InductionRotorEnvelopePoint {
    /// Synchronous mechanical speed `omega_s = omega_e / p` [rad/s].
    pub synchronous_omega_rad_s: f64,
    /// Per-unit slip `s = (omega_s - omega_r) / omega_s`.
    pub slip: f64,
    /// Electromagnetic shaft torque `T` [N m] (`> 0` motoring, `= 0` sync, `< 0` generating).
    pub torque_nm: f64,
    /// Electromagnetic airgap power `P_ag = T * omega_s` [W].
    pub airgap_power_w: f64,
    /// Rotor conductor Ohmic loss `P_cu = s * P_ag >= 0` [W].
    pub rotor_ohmic_loss_w: f64,
    /// Shaft mechanical power `P_mech = T * omega_r = (1 - s) * P_ag` [W].
    pub shaft_mechanical_power_w: f64,
    /// Three-way power closure residual [W].
    pub power_closure_residual_w: f64,
    /// Authority tag (`AnalyticOracle`).
    pub authority: MovingConductorAuthority,
}

/// Evaluate the unwrapped cylindrical induction rotor torque-slip & power envelope.
pub fn evaluate_induction_rotor_envelope(
    spec: InductionRotorEnvelopeSpec,
) -> Result<InductionRotorEnvelopePoint, MovingConductorError> {
    finite_pos(spec.rotor_radius_m, "rotor_radius_m must be finite positive")?;
    finite_pos(
        spec.conducting_shell_thickness_m,
        "conducting_shell_thickness_m must be finite positive",
    )?;
    if spec.conducting_shell_thickness_m >= spec.rotor_radius_m {
        return Err(MovingConductorError::InvalidInput(
            "conducting_shell_thickness_m must be strictly less than rotor_radius_m",
        ));
    }
    finite_pos(spec.stack_length_m, "stack_length_m must be finite positive")?;
    if spec.pole_pairs == 0 {
        return Err(MovingConductorError::InvalidInput(
            "pole_pairs must be >= 1",
        ));
    }
    finite_pos(
        spec.conductivity_s_m,
        "conductivity_s_m must be finite positive",
    )?;
    finite_pos(
        spec.permeability_h_m,
        "permeability_h_m must be finite positive",
    )?;
    finite_pos(
        spec.stator_omega_rad_s,
        "stator_omega_rad_s must be finite positive",
    )?;
    if !spec.rotor_omega_rad_s.is_finite() {
        return Err(MovingConductorError::InvalidInput(
            "rotor_omega_rad_s must be finite",
        ));
    }
    finite_pos(
        spec.airgap_h_peak_a_m,
        "airgap_h_peak_a_m must be finite positive",
    )?;

    let p = spec.pole_pairs as f64;
    let k = p / spec.rotor_radius_m;
    let v_rotor = spec.rotor_radius_m * spec.rotor_omega_rad_s;
    let active_area_m2 = 2.0 * core::f64::consts::PI * spec.rotor_radius_m * spec.stack_length_m;
    let slab = solve_moving_slab_analytic(MovingSlabAnalyticSpec {
        thickness_m: spec.conducting_shell_thickness_m,
        conductivity_s_m: spec.conductivity_s_m,
        permeability_h_m: spec.permeability_h_m,
        wavenumber_per_m: k,
        electrical_omega_rad_s: spec.stator_omega_rad_s,
        conductor_velocity_m_s: v_rotor,
        surface_h_peak_a_m: spec.airgap_h_peak_a_m,
        active_area_m2,
    })?;
    let sync_omega = spec.stator_omega_rad_s / p;
    let torque_nm = slab.thrust_force_n * spec.rotor_radius_m;
    Ok(InductionRotorEnvelopePoint {
        synchronous_omega_rad_s: sync_omega,
        slip: slab.slip,
        torque_nm,
        airgap_power_w: slab.airgap_power_w,
        rotor_ohmic_loss_w: slab.ohmic_power_w,
        shaft_mechanical_power_w: slab.mechanical_power_w,
        power_closure_residual_w: slab.power_closure_residual_w,
        authority: MovingConductorAuthority::AnalyticOracle,
    })
}

/// Dowell (1966) analytical skin-and-proximity AC-to-DC winding resistance ratio `F_R = R_ac / R_dc`
/// for `layers` (`m >= 1`) rectangular foil/slot layers of radial height `layer_height_m` and skin depth
/// `skin_depth_m`, evaluated in pure real `f64` arithmetic.
pub fn dowell_ac_resistance_ratio(
    layer_height_m: f64,
    skin_depth_m: f64,
    layers: usize,
) -> Result<f64, MovingConductorError> {
    finite_pos(layer_height_m, "layer_height_m must be finite positive")?;
    finite_pos(skin_depth_m, "skin_depth_m must be finite positive")?;
    if layers == 0 {
        return Err(MovingConductorError::InvalidInput("layers must be >= 1"));
    }
    let m = layers as f64;
    let delta = layer_height_m / skin_depth_m;
    if delta < 1.0e-3 {
        let d2 = delta * delta;
        return Ok(1.0 + ((5.0 * m * m - 1.0) / 45.0) * d2 * d2);
    }
    let (m_term, d_term) = if delta > 25.0 {
        (1.0, 1.0)
    } else {
        let sh = det_sinh(delta);
        let sn = det::sin(delta);
        let m_num = det_sinh(2.0 * delta) + det::sin(2.0 * delta);
        let m_den = 2.0 * (sh * sh + sn * sn);
        let d_num = sh - sn;
        let d_den = det_cosh(delta) + det::cos(delta);
        (m_num / m_den, d_num / d_den)
    };
    let fr = delta * (m_term + (2.0 / 3.0) * (m * m - 1.0) * d_term);
    if !fr.is_finite() || fr < 1.0 - 1.0e-12 {
        return Err(MovingConductorError::InvalidInput(
            "non-finite or sub-unity Dowell AC resistance factor",
        ));
    }
    Ok(fr.max(1.0))
}

/// Per-slice 2-D electromagnetic quantities entering the 2.5-D multislice + skew aggregator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultisliceSliceResult {
    /// Axial slice length `L_k` [m] (`> 0`).
    pub slice_length_m: f64,
    /// Mechanical skew angle applied to this slice `alpha_k` [rad].
    pub skew_angle_rad: f64,
    /// Slice electromagnetic torque [N m].
    pub torque_nm: f64,
    /// Slice active-length Ohmic loss [W] (`>= 0`).
    pub active_ohmic_loss_w: f64,
    /// Slice active magnetic energy [J] (`>= 0`).
    pub magnetic_energy_j: f64,
}

/// Calibrated end-ring / end-winding correction parameters for a 2.5-D multislice machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultisliceEndCorrection {
    /// Airgap bore diameter `D` [m] (`> 0`).
    pub airgap_diameter_m: f64,
    /// Calibrated end-ring + end-winding Ohmic loss [W] (`>= 0`).
    pub end_ohmic_loss_w: f64,
    /// Calibrated end-winding / end-ring leakage inductance `L_end` [H] (`>= 0`).
    pub end_leakage_inductance_h: f64,
    /// Active 2-D stack magnetizing/slot inductance `L_active` [H] (`> 0`).
    pub active_inductance_h: f64,
    /// Total mechanical skew angle across stack [rad] (`>= 0`).
    pub total_skew_rad: f64,
}

/// Quantitative escalation policy deciding when 2.5-D multislice is valid vs must escalate to full 3-D `A-phi`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultisliceEscalationPolicy {
    /// Minimum stack aspect ratio `L_stack / D_airgap` admitted without 3-D end-field escalation.
    pub min_aspect_ratio_l_over_d: f64,
    /// Maximum end-ring/end-winding fraction of total Ohmic loss `P_end / (P_active + P_end)`.
    pub max_end_loss_fraction: f64,
    /// Maximum end-leakage fraction of total inductance `L_end / (L_active + L_end)`.
    pub max_end_leakage_fraction: f64,
}

impl Default for MultisliceEscalationPolicy {
    fn default() -> Self {
        Self {
            min_aspect_ratio_l_over_d: 0.40,
            max_end_loss_fraction: 0.25,
            max_end_leakage_fraction: 0.25,
        }
    }
}

/// Escalation disposition of the 2.5-D multislice ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultisliceEscalationStatus {
    /// 2.5-D multislice + calibrated end corrections are admitted within policy tolerances.
    AdmittedMultislice25D,
    /// End-field / end-ring effects exceed 2.5-D validity; escalate to full 3-D `A-phi` (`spatial::vector_potential::induction`).
    EscalateTo3DAphi {
        /// Machine-readable escalation trigger reason.
        reason: &'static str,
    },
}

/// Aggregated 2.5-D multislice + skew + end-correction receipt with 3-D escalation trigger.
#[derive(Debug, Clone, PartialEq)]
pub struct MultisliceEvaluationReceipt {
    /// Number of aggregated axial slices.
    pub slice_count: usize,
    /// Total axial stack length `sum_k L_k` [m].
    pub total_stack_length_m: f64,
    /// Stack aspect ratio `L_stack / D_airgap`.
    pub aspect_ratio_l_over_d: f64,
    /// Aggregated electromagnetic torque across all skewed slices [N m].
    pub total_torque_nm: f64,
    /// Active stack Ohmic loss [W].
    pub active_ohmic_loss_w: f64,
    /// Aggregated active stack magnetic energy across all slices [J].
    pub active_magnetic_energy_j: f64,
    /// Calibrated end-ring / end-winding Ohmic loss [W].
    pub end_ohmic_loss_w: f64,
    /// Combined active + end Ohmic loss [W].
    pub total_ohmic_loss_w: f64,
    /// End-loss share `P_end / (P_active + P_end)`.
    pub end_loss_fraction: f64,
    /// End-leakage inductance share `L_end / (L_active + L_end)`.
    pub end_leakage_fraction: f64,
    /// Fundamental skew factor `sin(alpha/2)/(alpha/2)` (1.0 when unskewed).
    pub fundamental_skew_factor: f64,
    /// Admission or explicit 3-D `A-phi` escalation trigger.
    pub escalation_status: MultisliceEscalationStatus,
    /// Bounded authority (`Multislice25DEstimate`).
    pub authority: MovingConductorAuthority,
}

/// Exact analytical skew reduction factor `k_skew(nu) = sin(nu * alpha / 2) / (nu * alpha / 2)`.
pub fn skew_harmonic_factor(harmonic_order: usize, total_skew_rad: f64) -> Result<f64, MovingConductorError> {
    if harmonic_order == 0 {
        return Err(MovingConductorError::InvalidInput(
            "harmonic_order must be >= 1",
        ));
    }
    finite_nonneg(total_skew_rad, "total_skew_rad must be finite non-negative")?;
    let x = 0.5 * (harmonic_order as f64) * total_skew_rad;
    if x < 1.0e-8 {
        Ok(1.0 - x * x / 6.0)
    } else {
        Ok(det::sin(x) / x)
    }
}

/// Aggregate axial 2-D slice solves with calibrated end corrections and evaluate the
/// quantitative 3-D `A-phi` escalation trigger.
pub fn evaluate_multislice_skew_machine(
    slices: &[MultisliceSliceResult],
    end: MultisliceEndCorrection,
    policy: MultisliceEscalationPolicy,
) -> Result<MultisliceEvaluationReceipt, MovingConductorError> {
    if slices.is_empty() || slices.len() > MAX_MULTISLICE_COUNT {
        return Err(MovingConductorError::InvalidInput(
            "slices must contain 1..=MAX_MULTISLICE_COUNT entries",
        ));
    }
    finite_pos(end.airgap_diameter_m, "airgap_diameter_m must be positive")?;
    finite_nonneg(end.end_ohmic_loss_w, "end_ohmic_loss_w must be non-negative")?;
    finite_nonneg(
        end.end_leakage_inductance_h,
        "end_leakage_inductance_h must be non-negative",
    )?;
    finite_pos(
        end.active_inductance_h,
        "active_inductance_h must be positive",
    )?;
    finite_nonneg(end.total_skew_rad, "total_skew_rad must be non-negative")?;
    finite_pos(
        policy.min_aspect_ratio_l_over_d,
        "min_aspect_ratio_l_over_d must be positive",
    )?;
    finite_pos(
        policy.max_end_loss_fraction,
        "max_end_loss_fraction must be positive",
    )?;
    finite_pos(
        policy.max_end_leakage_fraction,
        "max_end_leakage_fraction must be positive",
    )?;
    if policy.max_end_loss_fraction > 1.0 || policy.max_end_leakage_fraction > 1.0 {
        return Err(MovingConductorError::InvalidInput(
            "max_end_loss_fraction and max_end_leakage_fraction must be <= 1.0",
        ));
    }

    let mut total_stack_length_m = 0.0_f64;
    let mut total_torque_nm = 0.0_f64;
    let mut active_ohmic_loss_w = 0.0_f64;
    let mut active_magnetic_energy_j = 0.0_f64;
    for s in slices {
        finite_pos(s.slice_length_m, "slice_length_m must be positive")?;
        if !s.skew_angle_rad.is_finite() || !s.torque_nm.is_finite() {
            return Err(MovingConductorError::InvalidInput(
                "slice skew_angle_rad and torque_nm must be finite",
            ));
        }
        finite_nonneg(
            s.active_ohmic_loss_w,
            "slice active_ohmic_loss_w must be non-negative",
        )?;
        finite_nonneg(
            s.magnetic_energy_j,
            "slice magnetic_energy_j must be non-negative",
        )?;
        total_stack_length_m += s.slice_length_m;
        total_torque_nm += s.torque_nm;
        active_ohmic_loss_w += s.active_ohmic_loss_w;
        active_magnetic_energy_j += s.magnetic_energy_j;
    }

    let aspect_ratio_l_over_d = total_stack_length_m / end.airgap_diameter_m;
    let total_ohmic_loss_w = active_ohmic_loss_w + end.end_ohmic_loss_w;
    if !total_stack_length_m.is_finite()
        || !total_torque_nm.is_finite()
        || !active_ohmic_loss_w.is_finite()
        || !active_magnetic_energy_j.is_finite()
        || !aspect_ratio_l_over_d.is_finite()
        || !total_ohmic_loss_w.is_finite()
    {
        return Err(MovingConductorError::InvalidInput(
            "multislice aggregation overflowed representable finite range",
        ));
    }
    let end_loss_fraction = if total_ohmic_loss_w > 0.0 {
        end.end_ohmic_loss_w / total_ohmic_loss_w
    } else {
        0.0
    };
    let end_leakage_fraction =
        end.end_leakage_inductance_h / (end.active_inductance_h + end.end_leakage_inductance_h);
    let fundamental_skew_factor = skew_harmonic_factor(1, end.total_skew_rad)?;

    let escalation_status = if aspect_ratio_l_over_d < policy.min_aspect_ratio_l_over_d {
        MultisliceEscalationStatus::EscalateTo3DAphi {
            reason: "short_stack_aspect_ratio_requires_3d_end_fields",
        }
    } else if end_loss_fraction > policy.max_end_loss_fraction {
        MultisliceEscalationStatus::EscalateTo3DAphi {
            reason: "end_ring_or_end_winding_loss_exceeds_25d_threshold",
        }
    } else if end_leakage_fraction > policy.max_end_leakage_fraction {
        MultisliceEscalationStatus::EscalateTo3DAphi {
            reason: "end_leakage_inductance_exceeds_25d_threshold",
        }
    } else {
        MultisliceEscalationStatus::AdmittedMultislice25D
    };

    Ok(MultisliceEvaluationReceipt {
        slice_count: slices.len(),
        total_stack_length_m,
        aspect_ratio_l_over_d,
        total_torque_nm,
        active_ohmic_loss_w,
        active_magnetic_energy_j,
        end_ohmic_loss_w: end.end_ohmic_loss_w,
        total_ohmic_loss_w,
        end_loss_fraction,
        end_leakage_fraction,
        fundamental_skew_factor,
        escalation_status,
        authority: MovingConductorAuthority::Multislice25DEstimate,
    })
}
