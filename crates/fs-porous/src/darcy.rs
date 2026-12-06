//! Darcy and Darcy--Forchheimer porous-medium flow element (`DarcyBed`) behind
//! the frozen `fs-ports::Component` v1 contract with `PortTangent` (bead
//! `frankensim-rc-1109-root-3gc12.9.5`).
//!
//! Models steady incompressible/quasi-steady single-phase flow through a
//! homogeneous porous bed of cross-sectional area `A` [m^2], length `L` [m],
//! intrinsic permeability `K` [m^2], dynamic viscosity `mu` [Pa s], and
//! optional Forchheimer quadratic inertial coefficient `beta` [1/m] and fluid
//! density `rho` [kg/m^3]:
//!
//! - Pure Darcy (`beta == 0`): `Q = (K A / (mu L)) * (P_a - P_b)`
//! - Darcy--Forchheimer (`beta > 0`):
//!   `(mu L / (K A)) * Q + (beta rho L / A^2) * |Q| * Q = P_a - P_b`,
//!   solved in closed form via the exact non-cancelling quadratic root.
//!
//! Viscous pressure-drop dissipation `P_diss = (P_a - P_b) * Q >= 0` leaves
//! through `heat` (`-P_diss`), generating exact entropy `dt * P_diss / T >= 0`.
//! Warm `propose`, `jvp`, and `vjp` allocate zero heap bytes.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use crate::PorousError;

/// Codec/identity magic tag for [`DarcyBed`].
const DARCY_BED_TAG: u64 = 0x4653_4441_5243_0001;

/// Darcy / Darcy--Forchheimer porous flow [`Component`] v1.
///
/// Ports in order:
/// 0. `a` (`FluidPressureFlux`, `EffortIn`, width 1): receives `P_a`, returns `+Q`
/// 1. `b` (`FluidPressureFlux`, `EffortIn`, width 1): receives `P_b`, returns `-Q`
/// 2. `heat` (`Heat`, `EffortIn`, width 1): receives `T [K]`, returns `-P_diss [W]`
#[derive(Debug, Clone)]
pub struct DarcyBed {
    permeability_m2: f64,
    viscosity_pa_s: f64,
    area_m2: f64,
    length_m: f64,
    forchheimer_beta_per_m: f64,
    density_kg_m3: f64,
    /// Linear hydraulic resistance `r_lin = mu * L / (K * A)` [Pa s / m^3].
    r_lin: f64,
    /// Quadratic Forchheimer resistance `r_quad = beta * rho * L / A^2` [Pa s^2 / m^6].
    r_quad: f64,
    ports: [PortSpec; 3],
}

fn check_pos(parameter: &'static str, value: f64) -> Result<f64, PorousError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(PorousError::InvalidScalar {
            quantity: parameter,
            value,
            reason: "must be positive finite",
        })
    }
}

impl DarcyBed {
    /// Construct a linear Darcy porous bed (`beta = 0`):
    /// `Q = (K A / (mu L)) * (P_a - P_b)`.
    ///
    /// # Errors
    /// Refuses nonpositive or nonfinite `permeability_m2`, `viscosity_pa_s`,
    /// `area_m2`, or `length_m`.
    pub fn darcy(
        permeability_m2: f64,
        viscosity_pa_s: f64,
        area_m2: f64,
        length_m: f64,
    ) -> Result<Self, PorousError> {
        Self::darcy_forchheimer(permeability_m2, viscosity_pa_s, area_m2, length_m, 0.0, 1.0)
    }

    /// Construct a Darcy--Forchheimer porous bed with quadratic inertial drag
    /// coefficient `forchheimer_beta_per_m >= 0` [1/m] and fluid `density_kg_m3 > 0`.
    ///
    /// # Errors
    /// Refuses invalid physical parameters or overflowed hydraulic resistances.
    pub fn darcy_forchheimer(
        permeability_m2: f64,
        viscosity_pa_s: f64,
        area_m2: f64,
        length_m: f64,
        forchheimer_beta_per_m: f64,
        density_kg_m3: f64,
    ) -> Result<Self, PorousError> {
        check_pos("permeability_m2", permeability_m2)?;
        check_pos("viscosity_pa_s", viscosity_pa_s)?;
        check_pos("area_m2", area_m2)?;
        check_pos("length_m", length_m)?;
        check_pos("density_kg_m3", density_kg_m3)?;
        if !forchheimer_beta_per_m.is_finite() || forchheimer_beta_per_m < 0.0 {
            return Err(PorousError::InvalidScalar {
                quantity: "forchheimer_beta_per_m",
                value: forchheimer_beta_per_m,
                reason: "must be nonnegative finite",
            });
        }
        let r_lin = (viscosity_pa_s * length_m) / (permeability_m2 * area_m2);
        let r_quad = (forchheimer_beta_per_m * density_kg_m3 * length_m) / (area_m2 * area_m2);
        if !r_lin.is_finite() || r_lin <= 0.0 || !r_quad.is_finite() || r_quad < 0.0 {
            return Err(PorousError::InvalidConfig {
                parameter: "hydraulic_resistance",
                reason: "Darcy/Forchheimer hydraulic resistance is not representable",
            });
        }
        let mk_hyd = |name: &'static str| {
            PortSpec::power(
                StableId::new(name).expect("static port id"),
                PortKind::FluidPressureFlux,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(PorousError::PortContract)
        };
        let heat = PortSpec::heat(
            StableId::new("heat").expect("static port id heat"),
            PortRole::EffortIn,
        )
        .map_err(PorousError::PortContract)?;
        Ok(Self {
            permeability_m2,
            viscosity_pa_s,
            area_m2,
            length_m,
            forchheimer_beta_per_m,
            density_kg_m3,
            r_lin,
            r_quad,
            ports: [mk_hyd("a")?, mk_hyd("b")?, heat],
        })
    }

    /// Linear Darcy hydraulic conductance `K A / (mu L)` [m^3 / (Pa s)].
    #[must_use]
    pub fn darcy_conductance_m3_pa_s(&self) -> f64 {
        1.0 / self.r_lin
    }

    /// Evaluate `(Q, dQ/d(dp))` for pressure drop `dp = P_a - P_b`.
    fn eval_flow(&self, dp: f64) -> Result<(f64, f64), PorousError> {
        if self.r_quad == 0.0 {
            let g = 1.0 / self.r_lin;
            let q = g * dp;
            if !q.is_finite() {
                return Err(PorousError::InvalidScalar {
                    quantity: "darcy_flow",
                    value: q,
                    reason: "overflowed",
                });
            }
            return Ok((q, g));
        }
        // Solve r_quad * |q|^2 + r_lin * |q| - |dp| = 0 using the stable root
        // |q| = 2 |dp| / (r_lin + sqrt(r_lin^2 + 4 * r_quad * |dp|)).
        let abs_dp = dp.abs();
        let disc = self.r_lin * self.r_lin + 4.0 * self.r_quad * abs_dp;
        let root = disc.sqrt();
        if !root.is_finite() || root <= 0.0 {
            return Err(PorousError::InvalidScalar {
                quantity: "forchheimer_discriminant",
                value: disc,
                reason: "overflowed",
            });
        }
        let abs_q = (2.0 * abs_dp) / (self.r_lin + root);
        let q = dp.signum() * abs_q;
        let dq_ddp = 1.0 / (self.r_lin + 2.0 * self.r_quad * abs_q);
        if !q.is_finite() || !dq_ddp.is_finite() {
            return Err(PorousError::InvalidScalar {
                quantity: "forchheimer_flow",
                value: q,
                reason: "overflowed",
            });
        }
        Ok((q, dq_ddp))
    }
}

impl Component for DarcyBed {
    type State = ();
    type Error = PorousError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-porous::darcy::DarcyBed",
        state_family: "stateless",
        schema_grammar: "()",
        codec_grammar: "no words",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, (): &()) -> Result<f64, PorousError> {
        Ok(0.0)
    }

    fn propose(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        (): &mut (),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, PorousError> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        check_pos("dt_s", dt_s)?;
        let &[p_a, p_b, temperature_k] = inputs else {
            return Err(PorousError::InvalidConfig {
                parameter: "inputs",
                reason: "DarcyBed expects [p_a, p_b, temperature_k]",
            });
        };
        if outputs.len() != 3 || ![p_a, p_b, temperature_k].iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "ports",
                reason: "DarcyBed requires finite inputs and 3 outputs",
            });
        }
        check_pos("temperature_k", temperature_k)?;
        let dp = p_a - p_b;
        let (q, _) = self.eval_flow(dp)?;
        let p_diss = dp * q;
        let dissipated_j = dt_s * p_diss;
        let entropy_generated_j_per_k = dissipated_j / temperature_k;
        if ![p_diss, dissipated_j, entropy_generated_j_per_k]
            .iter()
            .all(|v| v.is_finite())
            || p_diss < 0.0
        {
            return Err(PorousError::InvalidScalar {
                quantity: "darcy_dissipation",
                value: p_diss,
                reason: "unrepresentable",
            });
        }
        outputs[0] = q;
        outputs[1] = -q;
        outputs[2] = -p_diss;
        let scale = dt_s * (p_a.abs() + p_b.abs()) * q.abs() + dissipated_j + 1.0e-30;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, (): &(), _words: &mut Vec<u64>) -> bool {
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<()> {
        words.is_empty().then_some(())
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(DARCY_BED_TAG);
        words.extend(
            [
                self.permeability_m2,
                self.viscosity_pa_s,
                self.area_m2,
                self.length_m,
                self.forchheimer_beta_per_m,
                self.density_kg_m3,
            ]
            .map(f64::to_bits),
        );
    }
}

impl PortTangent for DarcyBed {
    fn jvp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), PorousError> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        check_pos("dt_s", dt_s)?;
        let (&[p_a, p_b, temperature_k], &[dp_a, dp_b, _dt_k]) = (inputs, d_inputs) else {
            return Err(PorousError::InvalidConfig {
                parameter: "jvp",
                reason: "DarcyBed jvp expects 3 inputs and 3 tangent inputs",
            });
        };
        if d_outputs.len() != 3 || !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "jvp_outputs",
                reason: "invalid tangent slice",
            });
        }
        check_pos("temperature_k", temperature_k)?;
        let dp = p_a - p_b;
        let (q, dq_ddp) = self.eval_flow(dp)?;
        let d_dp = dp_a - dp_b;
        let dq = dq_ddp * d_dp;
        let d_pdiss = d_dp * q + dp * dq;
        d_outputs[0] = dq;
        d_outputs[1] = -dq;
        d_outputs[2] = -d_pdiss;
        Ok(())
    }

    fn vjp(
        &self,
        (): &(),
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), PorousError> {
        cx.checkpoint().map_err(PorousError::Cancelled)?;
        check_pos("dt_s", dt_s)?;
        let (&[p_a, p_b, temperature_k], &[b0, b1, b2]) = (inputs, bar_outputs) else {
            return Err(PorousError::InvalidConfig {
                parameter: "vjp",
                reason: "DarcyBed vjp expects 3 inputs and 3 adjoint outputs",
            });
        };
        if bar_inputs.len() != 3 || !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(PorousError::InvalidConfig {
                parameter: "vjp_inputs",
                reason: "invalid adjoint slice",
            });
        }
        check_pos("temperature_k", temperature_k)?;
        let dp = p_a - p_b;
        let (q, dq_ddp) = self.eval_flow(dp)?;
        let bq = b0 - b1;
        let bp = -b2;
        let bar_dp = bq * dq_ddp + bp * (q + dp * dq_ddp);
        bar_inputs[0] = bar_dp;
        bar_inputs[1] = -bar_dp;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}
