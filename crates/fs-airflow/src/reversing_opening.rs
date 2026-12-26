//! Passive reversing flow-separation pressure port at finite openings
//! (`frankensim-0vpnf`).
//!
//! Models unsteady reversing fluid flow through a finite aperture/vent/orifice
//! with measured edge geometry, single-counted end-correction inertance,
//! linear viscous neck resistance, and excursion-gated vortex-shedding /
//! vena-contracta flow separation loss:
//!
//! ```text
//!   M_port * dQ/dt + [R_visc + sigma(excursion) * (rho / (2 * C_d(sgn Q)^2 * A^2)) * |Q|] * Q = Delta P
//! ```
//!
//! # Key Physical Guarantees
//! 1. **Exact Passivity & Discrete First-Law Closure:** The nonlinear effective
//!    resistance `R_eff(Q, sigma) >= 0` guarantees `Delta P_loss * Q >= 0` for
//!    every flow sign, amplitude, and asymmetric discharge pair `(C_d+, C_d-)`.
//!    Implicit midpoint stepping admits a unique closed-form quadratic root for
//!    `Q_mid` with exact discrete energy balance
//!    `Delta E_kin + D_visc + D_sep == W_port` to machine precision.
//! 2. **Single-Counted End Correction:** [`EndCorrectionOwnership`] makes clear
//!    whether inner and/or outer end-correction inertance is owned locally or
//!    already supplied by an exterior/interior solver (`fs-bem`, `fs-feec`,
//!    cavity modal model), preventing double-counting of aperture end mass.
//! 3. **Exact Asymptotic Limits:**
//!    - *Vanishing-amplitude limit (`|xi| / D_h -> 0`)*: separation vanishes
//!      smoothly (`sigma -> 0`) and the port collapses to the exact linear
//!      aperture impedance `Z(omega) = R_visc + i * omega * M_port`.
//!    - *Steady large-excursion limit (`|xi| / D_h >> l_sep`)*: separation
//!      saturates (`sigma -> 1`) and recovers the steady Bernoulli / DG orifice
//!      law `Delta P = R_visc * Q + (rho / (2 * C_d^2 * A^2)) * |Q| * Q`.
//! 4. **Bidirectional Couplings:** Includes exact closed-form simultaneous
//!    implicit-midpoint couplings for:
//!    - [`PistonCavityVentSystem`]: driven piston + compressible cavity + finite vent.
//!    - [`FlexibleBoundaryVentSystem`]: compliant structural wall + cavity + finite vent
//!      with bidirectional wall-pressure-vent feedback and exact 3-way energy closure.
//!
//! # Explicit No-Claim Boundaries
//! - Lumped one-dimensional slug inertance and quasi-steady excursion-gated
//!   separation loss; does not resolve 3-D vortex ring trajectories, acoustic
//!   whistling/aeroacoustic feedback, or compressible choking (`Ma >= 0.3`).
//! - Caller supplies measured edge geometry, discharge coefficients, fluid
//!   properties, and end-correction ownership; no performance tuning or hidden
//!   empirical fitting is performed.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::PI;
use core::fmt;

use fs_math::det;

/// Declares which side(s) of the aperture end-correction inertance are owned by
/// this port versus already accounted for by coupled interior/exterior solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EndCorrectionOwnership {
    /// Both inner and outer end-correction lengths `[m]` are added locally once.
    LocalOnly {
        /// Inner (cavity-side) end-correction length `[m]` (`>= 0`).
        inner_end_length_m: f64,
        /// Outer (exterior-side) end-correction length `[m]` (`>= 0`).
        outer_end_length_m: f64,
    },
    /// Interior solver already includes inner end inertance; only outer end
    /// correction `[m]` is added locally.
    ExternalInnerProvided {
        /// Outer (exterior-side) end-correction length `[m]` (`>= 0`).
        outer_end_length_m: f64,
    },
    /// Exterior solver already includes outer end inertance; only inner end
    /// correction `[m]` is added locally.
    ExternalOuterProvided {
        /// Inner (cavity-side) end-correction length `[m]` (`>= 0`).
        inner_end_length_m: f64,
    },
    /// Both inner and outer end inertances are owned by external field solvers;
    /// this port retains only geometric neck length `neck_length_m` (zero extra end length).
    ExternalBothProvided,
}

impl EndCorrectionOwnership {
    /// Validate nonnegativity and finiteness of declared local end lengths.
    pub fn validate(self) -> Result<(), ReversingOpeningError> {
        match self {
            Self::LocalOnly {
                inner_end_length_m,
                outer_end_length_m,
            } => {
                check_nonnegative("inner_end_length_m", inner_end_length_m)?;
                check_nonnegative("outer_end_length_m", outer_end_length_m)?;
            }
            Self::ExternalInnerProvided { outer_end_length_m } => {
                check_nonnegative("outer_end_length_m", outer_end_length_m)?;
            }
            Self::ExternalOuterProvided { inner_end_length_m } => {
                check_nonnegative("inner_end_length_m", inner_end_length_m)?;
            }
            Self::ExternalBothProvided => {}
        }
        Ok(())
    }

    /// Total local end-correction length `[m]` contributed by this port.
    #[must_use]
    pub const fn local_end_length_m(self) -> f64 {
        match self {
            Self::LocalOnly {
                inner_end_length_m,
                outer_end_length_m,
            } => inner_end_length_m + outer_end_length_m,
            Self::ExternalInnerProvided { outer_end_length_m } => outer_end_length_m,
            Self::ExternalOuterProvided { inner_end_length_m } => inner_end_length_m,
            Self::ExternalBothProvided => 0.0,
        }
    }
}

/// Measured finite-opening geometry and directional separation parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReversingOpeningSpec {
    /// Cross-sectional flow area `A` `[m^2]` (`> 0`).
    pub area_m2: f64,
    /// Hydraulic diameter `D_h = 4 A / P_wet` `[m]` (`> 0`).
    pub hydraulic_diameter_m: f64,
    /// Geometric wall/neck thickness `L_neck` `[m]` (`>= 0`).
    pub neck_length_m: f64,
    /// Measured edge radius ratio `r_edge / D_h` (`>= 0`; `0` = sharp edge).
    pub edge_radius_ratio: f64,
    /// Ownership of acoustic/hydraulic end-correction lengths (prevents double counting).
    pub end_correction: EndCorrectionOwnership,
    /// Fluid density `rho` `[kg/m^3]` (`> 0`).
    pub fluid_density_kg_m3: f64,
    /// Linear viscous resistance `R_visc` `[Pa*s/m^3]` (`>= 0`).
    pub linear_viscous_resistance_pa_s_m3: f64,
    /// Discharge coefficient for positive (`Q > 0`, outflow) separation in `(0, 1]`.
    pub cd_outflow: f64,
    /// Discharge coefficient for negative (`Q < 0`, inflow) separation in `(0, 1]`.
    pub cd_inflow: f64,
    /// Characteristic dimensionless excursion `l_sep = |xi_char| / D_h` (`> 0`)
    /// over which a separating shear layer develops after flow reversal
    /// (typically `0.4..1.0` for sharp edges; higher for rounded edges).
    pub separation_formation_dh: f64,
    /// Whether flow separation loss is enabled (`false` yields the exact linear
    /// aperture limit for A/B comparison).
    pub separation_enabled: bool,
}

impl ReversingOpeningSpec {
    /// Validate every physical and geometric parameter.
    pub fn validate(&self) -> Result<(), ReversingOpeningError> {
        check_positive("area_m2", self.area_m2)?;
        check_positive("hydraulic_diameter_m", self.hydraulic_diameter_m)?;
        check_nonnegative("neck_length_m", self.neck_length_m)?;
        check_nonnegative("edge_radius_ratio", self.edge_radius_ratio)?;
        self.end_correction.validate()?;
        check_positive("fluid_density_kg_m3", self.fluid_density_kg_m3)?;
        check_nonnegative(
            "linear_viscous_resistance_pa_s_m3",
            self.linear_viscous_resistance_pa_s_m3,
        )?;
        check_cd("cd_outflow", self.cd_outflow)?;
        check_cd("cd_inflow", self.cd_inflow)?;
        check_positive("separation_formation_dh", self.separation_formation_dh)?;
        if self.effective_inertance_length_m() <= 0.0 {
            return Err(ReversingOpeningError::InvalidInput(
                "total effective inertance length (neck + local end correction) must be positive",
            ));
        }
        Ok(())
    }

    /// Single-counted effective acoustic/hydraulic length `L_eff = L_neck + delta_local` `[m]`.
    #[must_use]
    pub const fn effective_inertance_length_m(&self) -> f64 {
        self.neck_length_m + self.end_correction.local_end_length_m()
    }

    /// Acoustic/hydraulic inertance `M_port = rho * L_eff / A` `[kg/m^4]`.
    #[must_use]
    pub fn inertance_kg_m4(&self) -> f64 {
        self.fluid_density_kg_m3 * self.effective_inertance_length_m() / self.area_m2
    }

    /// Steady quadratic separation loss coefficient `K_sep = rho / (2 * C_d^2 * A^2)` `[Pa*s^2/m^6]`
    /// for positive (`outflow = true`) or negative (`outflow = false`) flow direction.
    #[must_use]
    pub fn steady_separation_coeff(&self, outflow: bool) -> f64 {
        if !self.separation_enabled {
            return 0.0;
        }
        let cd = if outflow {
            self.cd_outflow
        } else {
            self.cd_inflow
        };
        let denom = 2.0 * cd * cd * self.area_m2 * self.area_m2;
        self.fluid_density_kg_m3 / denom
    }

    /// Exact linear small-amplitude aperture impedance `(Re Z, Im Z)` `[Pa*s/m^3]`
    /// at frequency `freq_hz` `[Hz]`: `Z(omega) = R_visc + i * omega * M_port`.
    pub fn linear_impedance_at_hz(&self, freq_hz: f64) -> Result<[f64; 2], ReversingOpeningError> {
        check_nonnegative("freq_hz", freq_hz)?;
        let omega = 2.0 * PI * freq_hz;
        Ok([
            self.linear_viscous_resistance_pa_s_m3,
            omega * self.inertance_kg_m4(),
        ])
    }

    /// Exact steady Bernoulli/DG orifice pressure drop `[Pa]` for steady volume flow `q_m3_s`:
    /// `Delta P = R_visc * Q + K_sep(sgn Q) * |Q| * Q`.
    #[must_use]
    pub fn steady_orifice_pressure_drop_pa(&self, q_m3_s: f64) -> f64 {
        let k = self.steady_separation_coeff(q_m3_s >= 0.0);
        self.linear_viscous_resistance_pa_s_m3 * q_m3_s + k * q_m3_s.abs() * q_m3_s
    }
}

/// Dynamic state of the passive reversing flow-separation port.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReversingOpeningState {
    /// Current volume flow rate `Q` `[m^3/s]` (positive = outflow).
    pub volume_flow_m3_s: f64,
    /// Signed slug displacement since the most recent flow reversal `[m]`.
    pub stroke_displacement_m: f64,
    /// Dimensionless separation development factor `sigma in [0, 1]`.
    /// Approaches `0` at vanishing displacement (`|xi| / D_h -> 0`) and `1`
    /// under sustained unidirectional flow (`|xi| / D_h >> l_sep`).
    pub separation_fraction: f64,
}

impl ReversingOpeningState {
    /// Resting zero-flow, unseparated initial state.
    #[must_use]
    pub const fn rest() -> Self {
        Self {
            volume_flow_m3_s: 0.0,
            stroke_displacement_m: 0.0,
            separation_fraction: 0.0,
        }
    }

    /// Dimensionless excursion since last reversal `|stroke_displacement_m| / D_h`.
    #[must_use]
    pub fn excursion_dh(&self, hydraulic_diameter_m: f64) -> f64 {
        self.stroke_displacement_m.abs() / hydraulic_diameter_m
    }
}

/// Receipt emitted by one accepted step of [`ReversingOpeningPort`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpeningStepReceipt {
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Midpoint volume flow rate `Q_mid = (Q_0 + Q_1) / 2` `[m^3/s]`.
    pub midpoint_flow_m3_s: f64,
    /// Post-step volume flow rate `Q_1` `[m^3/s]`.
    pub end_flow_m3_s: f64,
    /// Separation development factor `sigma in [0, 1]` used during the step.
    pub active_separation_fraction: f64,
    /// Dimensionless stroke excursion `|xi| / D_h` at step end.
    pub end_excursion_dh: f64,
    /// Work supplied by applied pressure differential `dt * Delta P_mid * Q_mid` `[J]`.
    pub port_work_j: f64,
    /// Change in stored port slug kinetic energy `0.5 * M * (Q_1^2 - Q_0^2)` `[J]`.
    pub delta_kinetic_energy_j: f64,
    /// Linear viscous dissipation `dt * R_visc * Q_mid^2 >= 0` `[J]`.
    pub viscous_dissipation_j: f64,
    /// Nonlinear vortex-separation dissipation `dt * sigma * K_sep * |Q_mid|^3 >= 0` `[J]`.
    pub separation_dissipation_j: f64,
    /// Discrete First-Law balance residual
    /// `(delta_kinetic_energy_j + viscous_dissipation_j + separation_dissipation_j) - port_work_j` `[J]`.
    pub energy_balance_residual_j: f64,
}

/// What an opening took from the flow of a connected network in one step, see
/// [`ReversingOpeningPort::resist`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResistanceReceipt {
    /// Volume flow through the opening `[m^3/s]`.
    pub flow_m3_s: f64,
    /// Pressure drop along that flow `[Pa]`: its sign is that of the flow.
    pub pressure_drop_pa: f64,
    /// Separation development factor `sigma in [0, 1]` used during the step.
    pub active_separation_fraction: f64,
    /// Linear viscous dissipation `dt * R_visc * Q^2 >= 0` `[J]`.
    pub viscous_dissipation_j: f64,
    /// Nonlinear vortex-separation dissipation `dt * sigma * K_sep * |Q|^3 >= 0` `[J]`.
    pub separation_dissipation_j: f64,
}

/// Standalone passive reversing flow-separation pressure port.
#[derive(Debug, Clone, PartialEq)]
pub struct ReversingOpeningPort {
    spec: ReversingOpeningSpec,
    state: ReversingOpeningState,
}

impl ReversingOpeningPort {
    /// Construct a validated port at rest.
    pub fn new(spec: ReversingOpeningSpec) -> Result<Self, ReversingOpeningError> {
        spec.validate()?;
        Ok(Self {
            spec,
            state: ReversingOpeningState::rest(),
        })
    }

    /// Borrow the validated opening specification.
    #[must_use]
    pub const fn spec(&self) -> &ReversingOpeningSpec {
        &self.spec
    }

    /// Current port flow and separation state.
    #[must_use]
    pub const fn state(&self) -> ReversingOpeningState {
        self.state
    }

    /// Stored fluid slug kinetic energy `0.5 * M_port * Q^2` `[J]`.
    #[must_use]
    pub fn kinetic_energy_j(&self) -> f64 {
        let q = self.state.volume_flow_m3_s;
        0.5 * self.spec.inertance_kg_m4() * q * q
    }

    /// Advance the port by `dt_s` under midpoint driving pressure differential
    /// `delta_p_pa` (`p_in - p_out`, positive drives positive outflow `Q > 0`).
    ///
    /// Transactional: refuses invalid `dt_s` or non-finite pressure without
    /// modifying `self`.
    pub fn step(
        &mut self,
        delta_p_pa: f64,
        dt_s: f64,
    ) -> Result<OpeningStepReceipt, ReversingOpeningError> {
        check_positive("dt_s", dt_s)?;
        check_finite("delta_p_pa", delta_p_pa)?;

        let m = self.spec.inertance_kg_m4();
        let r_visc = self.spec.linear_viscous_resistance_pa_s_m3;
        let q0 = self.state.volume_flow_m3_s;

        // Predict direction & excursion-gated separation factor `sigma in [0, 1]`
        // for this step without breaking strict passivity.
        let b_rhs = delta_p_pa + (2.0 * m / dt_s) * q0;
        let sigma_step = predict_step_separation(&self.spec, self.state, b_rhs, dt_s, m, r_visc);
        let k_pos = sigma_step * self.spec.steady_separation_coeff(true);
        let k_neg = sigma_step * self.spec.steady_separation_coeff(false);

        let a_lin = 2.0 * m / dt_s + r_visc;
        let q_mid = solve_passive_quadratic_flow(a_lin, k_pos, k_neg, b_rhs);
        let q1 = 2.0 * q_mid - q0;

        let next_state = update_separation_state(&self.spec, self.state, q_mid, q1, dt_s);
        let k_active = if q_mid >= 0.0 { k_pos } else { k_neg };
        let delta_ke = 0.5 * m * (q1 * q1 - q0 * q0);
        let d_visc = dt_s * r_visc * q_mid * q_mid;
        let d_sep = dt_s * k_active * q_mid.abs() * q_mid * q_mid;
        let work = dt_s * delta_p_pa * q_mid;
        let residual = (delta_ke + d_visc + d_sep) - work;

        self.state = next_state;
        Ok(OpeningStepReceipt {
            dt_s,
            midpoint_flow_m3_s: q_mid,
            end_flow_m3_s: q1,
            active_separation_fraction: sigma_step,
            end_excursion_dh: next_state.excursion_dh(self.spec.hydraulic_diameter_m),
            port_work_j: work,
            delta_kinetic_energy_j: delta_ke,
            viscous_dissipation_j: d_visc,
            separation_dissipation_j: d_sep,
            energy_balance_residual_j: residual,
        })
    }

    /// Resist the flow that a connected network drives through this opening.
    ///
    /// For an air plug whose mass, neck included, already moves in that
    /// network (coupled modes of a cavity and its walls, a duct, a field
    /// solver). Only the two losses belong to the port here, so none of
    /// [`ReversingOpeningSpec::inertance_kg_m4`] is used. `open_flow_m3_s` is
    /// the flow there would be in this step without a loss, `mobility_m3_s_pa`
    /// what one pascal against it takes away, both at the time where the
    /// network takes its load. The network then gets `-pressure_drop_pa`.
    ///
    /// Transactional: refuses invalid input without modifying `self`.
    pub fn resist(
        &mut self,
        open_flow_m3_s: f64,
        mobility_m3_s_pa: f64,
        dt_s: f64,
    ) -> Result<ResistanceReceipt, ReversingOpeningError> {
        check_positive("dt_s", dt_s)?;
        check_finite("open_flow_m3_s", open_flow_m3_s)?;
        check_positive("mobility_m3_s_pa", mobility_m3_s_pa)?;
        let r_visc = self.spec.linear_viscous_resistance_pa_s_m3;
        let a_lin = 1.0 / mobility_m3_s_pa + r_visc;
        let drive = open_flow_m3_s / mobility_m3_s_pa;
        let sigma = predict_step_separation(&self.spec, self.state, drive, dt_s, 0.0, a_lin);
        let k_pos = sigma * self.spec.steady_separation_coeff(true);
        let k_neg = sigma * self.spec.steady_separation_coeff(false);
        let q = solve_passive_quadratic_flow(a_lin, k_pos, k_neg, drive);
        let separated = if q >= 0.0 { k_pos } else { k_neg } * q.abs();
        self.state = update_separation_state(&self.spec, self.state, q, q, dt_s);
        Ok(ResistanceReceipt {
            flow_m3_s: q,
            pressure_drop_pa: (r_visc + separated) * q,
            active_separation_fraction: sigma,
            viscous_dissipation_j: dt_s * r_visc * q * q,
            separation_dissipation_j: dt_s * separated * q * q,
        })
    }
}

/// Compressible control-volume specification for cavity-vent and wall-cavity-vent
/// assemblies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ControlVolumeSpec {
    /// Cavity volume `V_0` `[m^3]` (`> 0`).
    pub volume_m3: f64,
    /// Fluid density `rho` `[kg/m^3]` (`> 0`).
    pub fluid_density_kg_m3: f64,
    /// Isentropic speed of sound `c` `[m/s]` (`> 0`).
    pub speed_of_sound_mps: f64,
}

impl ControlVolumeSpec {
    /// Validate positive volume, density, and sound speed.
    pub fn validate(&self) -> Result<(), ReversingOpeningError> {
        check_positive("volume_m3", self.volume_m3)?;
        check_positive("fluid_density_kg_m3", self.fluid_density_kg_m3)?;
        check_positive("speed_of_sound_mps", self.speed_of_sound_mps)?;
        Ok(())
    }

    /// Acoustic compliance `C_cav = V_0 / (rho * c^2)` `[m^3/Pa]`.
    #[must_use]
    pub fn compliance_m3_per_pa(&self) -> f64 {
        let bulk = self.fluid_density_kg_m3 * self.speed_of_sound_mps * self.speed_of_sound_mps;
        self.volume_m3 / bulk
    }
}

/// Step receipt for [`PistonCavityVentSystem`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PistonCavityStepReceipt {
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Post-step cavity acoustic gauge pressure `p_1` `[Pa]`.
    pub cavity_pressure_pa: f64,
    /// Midpoint cavity gauge pressure `p_mid` `[Pa]`.
    pub midpoint_cavity_pressure_pa: f64,
    /// Post-step vent volume flow `Q_1` `[m^3/s]`.
    pub vent_flow_m3_s: f64,
    /// Midpoint vent volume flow `Q_mid` `[m^3/s]`.
    pub midpoint_vent_flow_m3_s: f64,
    /// Active separation fraction `sigma in [0, 1]`.
    pub active_separation_fraction: f64,
    /// End-of-step dimensionless slug excursion `|xi| / D_h`.
    pub end_excursion_dh: f64,
    /// Mechanical work supplied by the driven piston `dt * p_mid * Q_piston` `[J]`.
    pub piston_work_j: f64,
    /// Work supplied by exterior pressure `-dt * p_ext * Q_mid` `[J]`.
    pub exterior_work_j: f64,
    /// Change in stored cavity compression energy `[J]`.
    pub delta_cavity_energy_j: f64,
    /// Change in stored vent slug kinetic energy `[J]`.
    pub delta_vent_kinetic_energy_j: f64,
    /// Viscous vent dissipation `[J]` (`>= 0`).
    pub viscous_dissipation_j: f64,
    /// Separation vent dissipation `[J]` (`>= 0`).
    pub separation_dissipation_j: f64,
    /// Global discrete First-Law residual `[J]`.
    pub energy_balance_residual_j: f64,
}

/// Driven piston + compressible control volume + passive reversing finite vent.
#[derive(Debug, Clone, PartialEq)]
pub struct PistonCavityVentSystem {
    cavity: ControlVolumeSpec,
    vent: ReversingOpeningPort,
    cavity_pressure_pa: f64,
}

impl PistonCavityVentSystem {
    /// Construct a validated piston-cavity-vent system at rest (`p = 0`, `Q = 0`).
    pub fn new(
        cavity: ControlVolumeSpec,
        vent_spec: ReversingOpeningSpec,
    ) -> Result<Self, ReversingOpeningError> {
        cavity.validate()?;
        let vent = ReversingOpeningPort::new(vent_spec)?;
        Ok(Self {
            cavity,
            vent,
            cavity_pressure_pa: 0.0,
        })
    }

    /// Exact linear Helmholtz resonance frequency `f_H = 1 / (2*pi*sqrt(M_port * C_cav))` `[Hz]`.
    #[must_use]
    pub fn linear_helmholtz_frequency_hz(&self) -> f64 {
        let m = self.vent.spec.inertance_kg_m4();
        let c = self.cavity.compliance_m3_per_pa();
        1.0 / (2.0 * PI * det::sqrt(m * c))
    }

    /// Current cavity gauge pressure `[Pa]`.
    #[must_use]
    pub const fn cavity_pressure_pa(&self) -> f64 {
        self.cavity_pressure_pa
    }

    /// Borrow the coupled vent port.
    #[must_use]
    pub const fn vent(&self) -> &ReversingOpeningPort {
        &self.vent
    }

    /// Stored cavity compression energy `0.5 * C_cav * p^2` `[J]`.
    #[must_use]
    pub fn cavity_energy_j(&self) -> f64 {
        0.5 * self.cavity.compliance_m3_per_pa() * self.cavity_pressure_pa * self.cavity_pressure_pa
    }

    /// Total stored acoustic energy `E_cav + E_kin,vent` `[J]`.
    #[must_use]
    pub fn total_energy_j(&self) -> f64 {
        self.cavity_energy_j() + self.vent.kinetic_energy_j()
    }

    /// Advance the simultaneous piston-cavity-vent implicit midpoint system by `dt_s`
    /// with piston volume injection rate `piston_flow_m3_s` and exterior pressure `exterior_pressure_pa`.
    pub fn step(
        &mut self,
        piston_flow_m3_s: f64,
        exterior_pressure_pa: f64,
        dt_s: f64,
    ) -> Result<PistonCavityStepReceipt, ReversingOpeningError> {
        check_positive("dt_s", dt_s)?;
        check_finite("piston_flow_m3_s", piston_flow_m3_s)?;
        check_finite("exterior_pressure_pa", exterior_pressure_pa)?;

        let c_cav = self.cavity.compliance_m3_per_pa();
        let m = self.vent.spec.inertance_kg_m4();
        let r_visc = self.vent.spec.linear_viscous_resistance_pa_s_m3;
        let p0 = self.cavity_pressure_pa;
        let q0 = self.vent.state.volume_flow_m3_s;

        // Eliminate p_mid = p0 + (dt / (2 * C_cav)) * (Q_piston - Q_mid) into vent midpoint law:
        let z_cav = 0.5 * dt_s / c_cav;
        let p_th = p0 + z_cav * piston_flow_m3_s;
        let b_rhs = (p_th - exterior_pressure_pa) + (2.0 * m / dt_s) * q0;
        let a_lin = (2.0 * m / dt_s) + r_visc + z_cav;

        let sigma_step = predict_step_separation(
            &self.vent.spec,
            self.vent.state,
            b_rhs,
            dt_s,
            m,
            r_visc + z_cav,
        );
        let k_pos = sigma_step * self.vent.spec.steady_separation_coeff(true);
        let k_neg = sigma_step * self.vent.spec.steady_separation_coeff(false);

        let q_mid = solve_passive_quadratic_flow(a_lin, k_pos, k_neg, b_rhs);
        let q1 = 2.0 * q_mid - q0;
        let p_mid = p_th - z_cav * q_mid;
        let p1 = 2.0 * p_mid - p0;

        let next_vent_state =
            update_separation_state(&self.vent.spec, self.vent.state, q_mid, q1, dt_s);
        let k_active = if q_mid >= 0.0 { k_pos } else { k_neg };

        let delta_e_cav = 0.5 * c_cav * (p1 * p1 - p0 * p0);
        let delta_e_vent = 0.5 * m * (q1 * q1 - q0 * q0);
        let d_visc = dt_s * r_visc * q_mid * q_mid;
        let d_sep = dt_s * k_active * q_mid.abs() * q_mid * q_mid;
        let w_piston = dt_s * p_mid * piston_flow_m3_s;
        let w_ext = -dt_s * exterior_pressure_pa * q_mid;
        let residual = (delta_e_cav + delta_e_vent + d_visc + d_sep) - (w_piston + w_ext);

        self.cavity_pressure_pa = p1;
        self.vent.state = next_vent_state;

        Ok(PistonCavityStepReceipt {
            dt_s,
            cavity_pressure_pa: p1,
            midpoint_cavity_pressure_pa: p_mid,
            vent_flow_m3_s: q1,
            midpoint_vent_flow_m3_s: q_mid,
            active_separation_fraction: sigma_step,
            end_excursion_dh: next_vent_state.excursion_dh(self.vent.spec.hydraulic_diameter_m),
            piston_work_j: w_piston,
            exterior_work_j: w_ext,
            delta_cavity_energy_j: delta_e_cav,
            delta_vent_kinetic_energy_j: delta_e_vent,
            viscous_dissipation_j: d_visc,
            separation_dissipation_j: d_sep,
            energy_balance_residual_j: residual,
        })
    }
}

/// Compliant structural boundary (flexible plate/diaphragm/piston) coupled
/// bidirectionally to a compressible cavity and passive reversing vent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlexibleBoundarySpec {
    /// Effective modal/wall mass `m_w` `[kg]` (`> 0`).
    pub mass_kg: f64,
    /// Effective structural stiffness `k_w` `[N/m]` (`> 0`).
    pub stiffness_n_per_m: f64,
    /// Structural viscous damping `c_w` `[N*s/m]` (`>= 0`).
    pub damping_n_s_per_m: f64,
    /// Effective coupling area `A_w` `[m^2]` (`> 0`), positive inward into the cavity.
    pub coupling_area_m2: f64,
}

impl FlexibleBoundarySpec {
    /// Validate positive mass, stiffness, coupling area, and nonnegative damping.
    pub fn validate(&self) -> Result<(), ReversingOpeningError> {
        check_positive("wall.mass_kg", self.mass_kg)?;
        check_positive("wall.stiffness_n_per_m", self.stiffness_n_per_m)?;
        check_nonnegative("wall.damping_n_s_per_m", self.damping_n_s_per_m)?;
        check_positive("wall.coupling_area_m2", self.coupling_area_m2)?;
        Ok(())
    }
}

/// Step receipt for [`FlexibleBoundaryVentSystem`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlexibleBoundaryStepReceipt {
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Post-step flexible wall displacement `x_1` `[m]` (positive inward into cavity).
    pub wall_displacement_m: f64,
    /// Post-step flexible wall velocity `v_1` `[m/s]`.
    pub wall_velocity_mps: f64,
    /// Post-step cavity gauge pressure `p_1` `[Pa]`.
    pub cavity_pressure_pa: f64,
    /// Post-step vent volume flow `Q_1` `[m^3/s]`.
    pub vent_flow_m3_s: f64,
    /// Active separation fraction `sigma in [0, 1]`.
    pub active_separation_fraction: f64,
    /// End-of-step dimensionless slug excursion `|xi| / D_h`.
    pub end_excursion_dh: f64,
    /// External mechanical work supplied to the flexible wall `[J]`.
    pub wall_external_work_j: f64,
    /// Exterior acoustic work supplied at the vent mouth `[J]`.
    pub vent_exterior_work_j: f64,
    /// Change in wall mechanical energy (kinetic + elastic) `[J]`.
    pub delta_wall_energy_j: f64,
    /// Change in cavity compression energy `[J]`.
    pub delta_cavity_energy_j: f64,
    /// Change in vent kinetic energy `[J]`.
    pub delta_vent_kinetic_energy_j: f64,
    /// Structural wall viscous dissipation `[J]` (`>= 0`).
    pub wall_dissipation_j: f64,
    /// Vent linear viscous dissipation `[J]` (`>= 0`).
    pub vent_viscous_dissipation_j: f64,
    /// Vent nonlinear flow-separation dissipation `[J]` (`>= 0`).
    pub vent_separation_dissipation_j: f64,
    /// Exact 3-way discrete First-Law energy residual `[J]`.
    pub energy_balance_residual_j: f64,
}

/// Bidirectionally coupled flexible structural boundary + compressible cavity +
/// passive reversing flow-separation vent.
#[derive(Debug, Clone, PartialEq)]
pub struct FlexibleBoundaryVentSystem {
    wall: FlexibleBoundarySpec,
    cavity: ControlVolumeSpec,
    vent: ReversingOpeningPort,
    wall_displacement_m: f64,
    wall_velocity_mps: f64,
    cavity_pressure_pa: f64,
}

impl FlexibleBoundaryVentSystem {
    /// Construct a validated 3-way coupled flexible-boundary-cavity-vent system at rest.
    pub fn new(
        wall: FlexibleBoundarySpec,
        cavity: ControlVolumeSpec,
        vent_spec: ReversingOpeningSpec,
    ) -> Result<Self, ReversingOpeningError> {
        wall.validate()?;
        cavity.validate()?;
        let vent = ReversingOpeningPort::new(vent_spec)?;
        Ok(Self {
            wall,
            cavity,
            vent,
            wall_displacement_m: 0.0,
            wall_velocity_mps: 0.0,
            cavity_pressure_pa: 0.0,
        })
    }

    /// Set initial wall displacement and velocity (for passive ringdown experiments).
    pub fn set_wall_state(
        &mut self,
        displacement_m: f64,
        velocity_mps: f64,
    ) -> Result<(), ReversingOpeningError> {
        check_finite("wall_displacement_m", displacement_m)?;
        check_finite("wall_velocity_mps", velocity_mps)?;
        self.wall_displacement_m = displacement_m;
        self.wall_velocity_mps = velocity_mps;
        Ok(())
    }

    /// Current wall displacement `[m]`.
    #[must_use]
    pub const fn wall_displacement_m(&self) -> f64 {
        self.wall_displacement_m
    }

    /// Current wall velocity `[m/s]`.
    #[must_use]
    pub const fn wall_velocity_mps(&self) -> f64 {
        self.wall_velocity_mps
    }

    /// Current cavity gauge pressure `[Pa]`.
    #[must_use]
    pub const fn cavity_pressure_pa(&self) -> f64 {
        self.cavity_pressure_pa
    }

    /// Borrow the coupled vent port.
    #[must_use]
    pub const fn vent(&self) -> &ReversingOpeningPort {
        &self.vent
    }

    /// Stored wall mechanical energy `0.5 * m_w * v^2 + 0.5 * k_w * x^2` `[J]`.
    #[must_use]
    pub fn wall_energy_j(&self) -> f64 {
        0.5 * self.wall.mass_kg * self.wall_velocity_mps * self.wall_velocity_mps
            + 0.5 * self.wall.stiffness_n_per_m * self.wall_displacement_m * self.wall_displacement_m
    }

    /// Stored cavity compression energy `0.5 * C_cav * p^2` `[J]`.
    #[must_use]
    pub fn cavity_energy_j(&self) -> f64 {
        0.5 * self.cavity.compliance_m3_per_pa() * self.cavity_pressure_pa * self.cavity_pressure_pa
    }

    /// Total stored 3-way coupled energy `E_wall + E_cav + E_vent` `[J]`.
    #[must_use]
    pub fn total_energy_j(&self) -> f64 {
        self.wall_energy_j() + self.cavity_energy_j() + self.vent.kinetic_energy_j()
    }

    /// Advance the simultaneous 3-way bidirectionally coupled implicit-midpoint
    /// system by `dt_s` under external wall force `wall_force_n` and exterior
    /// vent pressure `exterior_pressure_pa`.
    pub fn step(
        &mut self,
        wall_force_n: f64,
        exterior_pressure_pa: f64,
        dt_s: f64,
    ) -> Result<FlexibleBoundaryStepReceipt, ReversingOpeningError> {
        check_positive("dt_s", dt_s)?;
        check_finite("wall_force_n", wall_force_n)?;
        check_finite("exterior_pressure_pa", exterior_pressure_pa)?;

        let mw = self.wall.mass_kg;
        let kw = self.wall.stiffness_n_per_m;
        let cw = self.wall.damping_n_s_per_m;
        let aw = self.wall.coupling_area_m2;
        let c_cav = self.cavity.compliance_m3_per_pa();
        let m_port = self.vent.spec.inertance_kg_m4();
        let r_visc = self.vent.spec.linear_viscous_resistance_pa_s_m3;

        let x0 = self.wall_displacement_m;
        let v0 = self.wall_velocity_mps;
        let p0 = self.cavity_pressure_pa;
        let q0 = self.vent.state.volume_flow_m3_s;

        // 1. Wall midpoint Schur elimination:
        //    Z_w * v_mid = F_ext + (2*m_w/dt)*v0 - k_w*x0 - A_w * p_mid
        let z_w = 2.0 * mw / dt_s + cw + 0.5 * dt_s * kw;
        let gamma_w = 1.0 / z_w;
        let v_free = gamma_w * (wall_force_n + (2.0 * mw / dt_s) * v0 - kw * x0);

        // 2. Cavity midpoint Schur elimination:
        //    (2*C_cav/dt + gamma_w * A_w^2) * p_mid = (2*C_cav/dt)*p0 + A_w * v_free - Q_mid
        let y_cav_eq = 2.0 * c_cav / dt_s + gamma_w * aw * aw;
        let z_cav_eq = 1.0 / y_cav_eq;
        let p_th = z_cav_eq * ((2.0 * c_cav / dt_s) * p0 + aw * v_free);

        // 3. Exact closed-form passive quadratic root for Q_mid:
        let b_rhs = (p_th - exterior_pressure_pa) + (2.0 * m_port / dt_s) * q0;
        let a_lin = (2.0 * m_port / dt_s) + r_visc + z_cav_eq;
        let sigma_step = predict_step_separation(
            &self.vent.spec,
            self.vent.state,
            b_rhs,
            dt_s,
            m_port,
            r_visc + z_cav_eq,
        );
        let k_pos = sigma_step * self.vent.spec.steady_separation_coeff(true);
        let k_neg = sigma_step * self.vent.spec.steady_separation_coeff(false);

        let q_mid = solve_passive_quadratic_flow(a_lin, k_pos, k_neg, b_rhs);
        let q1 = 2.0 * q_mid - q0;

        // 4. Exact back-substitution for cavity pressure and wall state:
        let p_mid = p_th - z_cav_eq * q_mid;
        let p1 = 2.0 * p_mid - p0;
        let v_mid = v_free - gamma_w * aw * p_mid;
        let v1 = 2.0 * v_mid - v0;
        let x1 = x0 + dt_s * v_mid;

        let next_vent_state =
            update_separation_state(&self.vent.spec, self.vent.state, q_mid, q1, dt_s);
        let k_active = if q_mid >= 0.0 { k_pos } else { k_neg };

        // 5. Exact 3-way First-Law accounting:
        let e_wall_0 = 0.5 * mw * v0 * v0 + 0.5 * kw * x0 * x0;
        let e_wall_1 = 0.5 * mw * v1 * v1 + 0.5 * kw * x1 * x1;
        let delta_wall = e_wall_1 - e_wall_0;
        let delta_cav = 0.5 * c_cav * (p1 * p1 - p0 * p0);
        let delta_vent = 0.5 * m_port * (q1 * q1 - q0 * q0);
        let d_wall = dt_s * cw * v_mid * v_mid;
        let d_visc = dt_s * r_visc * q_mid * q_mid;
        let d_sep = dt_s * k_active * q_mid.abs() * q_mid * q_mid;
        let w_wall = dt_s * wall_force_n * v_mid;
        let w_vent_ext = -dt_s * exterior_pressure_pa * q_mid;
        let residual =
            (delta_wall + delta_cav + delta_vent + d_wall + d_visc + d_sep) - (w_wall + w_vent_ext);

        self.wall_displacement_m = x1;
        self.wall_velocity_mps = v1;
        self.cavity_pressure_pa = p1;
        self.vent.state = next_vent_state;

        Ok(FlexibleBoundaryStepReceipt {
            dt_s,
            wall_displacement_m: x1,
            wall_velocity_mps: v1,
            cavity_pressure_pa: p1,
            vent_flow_m3_s: q1,
            active_separation_fraction: sigma_step,
            end_excursion_dh: next_vent_state.excursion_dh(self.vent.spec.hydraulic_diameter_m),
            wall_external_work_j: w_wall,
            vent_exterior_work_j: w_vent_ext,
            delta_wall_energy_j: delta_wall,
            delta_cavity_energy_j: delta_cav,
            delta_vent_kinetic_energy_j: delta_vent,
            wall_dissipation_j: d_wall,
            vent_viscous_dissipation_j: d_visc,
            vent_separation_dissipation_j: d_sep,
            energy_balance_residual_j: residual,
        })
    }
}

/// Refusal surface for passive reversing flow-separation openings and couplings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReversingOpeningError {
    /// Invalid geometry, fluid, boundary, or timestep input.
    InvalidInput(&'static str),
}

impl fmt::Display for ReversingOpeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "reversing opening invalid input: {msg}"),
        }
    }
}

impl std::error::Error for ReversingOpeningError {}

/// Compute the smooth excursion-gated separation factor `sigma(s / l_sep) = 1 - exp(-(s / l_sep)^2)`
/// in `[0, 1]`: vanishes quadratically at zero excursion (preserving the exact linear
/// aperture limit at vanishing amplitude) and saturates smoothly to `1` for sustained flow!
#[inline]
fn separation_curve(excursion_dh: f64, formation_dh: f64) -> f64 {
    let ratio = excursion_dh.abs() / formation_dh;
    let r2 = ratio * ratio;
    if r2 >= 40.0 {
        1.0
    } else if r2 <= 1.0e-18 {
        r2
    } else {
        1.0 - det::exp(-r2)
    }
}

/// Predict the step-local separation fraction `sigma_step in [0, 1]` using the
/// linear-trial midpoint excursion (so small-amplitude and reversing steps stay
/// smooth and free of artificial lag while never violating passivity).
fn predict_step_separation(
    spec: &ReversingOpeningSpec,
    state: ReversingOpeningState,
    b_rhs: f64,
    dt_s: f64,
    m_port: f64,
    r_lin_total: f64,
) -> f64 {
    if !spec.separation_enabled {
        return 0.0;
    }
    let a_lin = 2.0 * m_port / dt_s + r_lin_total;
    let q_trial = if a_lin > 0.0 { b_rhs / a_lin } else { 0.0 };
    let d_xi = (q_trial / spec.area_m2) * dt_s;
    let reversed = (state.stroke_displacement_m > 0.0 && d_xi < 0.0)
        || (state.stroke_displacement_m < 0.0 && d_xi > 0.0);
    let mid_stroke = if reversed {
        0.5 * d_xi
    } else {
        state.stroke_displacement_m + 0.5 * d_xi
    };
    let exc_dh = mid_stroke.abs() / spec.hydraulic_diameter_m;
    separation_curve(exc_dh, spec.separation_formation_dh)
}

/// Update stroke excursion and separation fraction after accepting `(q_mid, q1)`.
fn update_separation_state(
    spec: &ReversingOpeningSpec,
    state: ReversingOpeningState,
    q_mid: f64,
    q1: f64,
    dt_s: f64,
) -> ReversingOpeningState {
    let d_xi = (q_mid / spec.area_m2) * dt_s;
    let reversed = (state.stroke_displacement_m > 0.0 && d_xi < 0.0)
        || (state.stroke_displacement_m < 0.0 && d_xi > 0.0);
    let next_stroke = if reversed {
        d_xi
    } else {
        state.stroke_displacement_m + d_xi
    };
    let next_sigma = if spec.separation_enabled {
        separation_curve(
            next_stroke.abs() / spec.hydraulic_diameter_m,
            spec.separation_formation_dh,
        )
    } else {
        0.0
    };
    ReversingOpeningState {
        volume_flow_m3_s: q1,
        stroke_displacement_m: next_stroke,
        separation_fraction: next_sigma,
    }
}

/// Closed-form unique passive root of:
///   `a_lin * q + k(sgn q) * |q| * q = b_rhs`
/// with `a_lin > 0`, `k_pos >= 0`, `k_neg >= 0`.
#[inline]
fn solve_passive_quadratic_flow(a_lin: f64, k_pos: f64, k_neg: f64, b_rhs: f64) -> f64 {
    if b_rhs == 0.0 {
        return 0.0;
    }
    let sign = if b_rhs > 0.0 { 1.0 } else { -1.0 };
    let abs_b = b_rhs.abs();
    let k = if b_rhs > 0.0 { k_pos } else { k_neg };
    if k <= 0.0 {
        return b_rhs / a_lin;
    }
    let disc = det::sqrt(a_lin * a_lin + 4.0 * k * abs_b);
    sign * (2.0 * abs_b) / (a_lin + disc)
}

#[inline]
fn check_finite(field: &'static str, v: f64) -> Result<(), ReversingOpeningError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(ReversingOpeningError::InvalidInput(field))
    }
}

#[inline]
fn check_positive(field: &'static str, v: f64) -> Result<(), ReversingOpeningError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(ReversingOpeningError::InvalidInput(field))
    }
}

#[inline]
fn check_nonnegative(field: &'static str, v: f64) -> Result<(), ReversingOpeningError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(ReversingOpeningError::InvalidInput(field))
    }
}

#[inline]
fn check_cd(field: &'static str, v: f64) -> Result<(), ReversingOpeningError> {
    if v.is_finite() && v > 0.0 && v <= 1.0 {
        Ok(())
    } else {
        Err(ReversingOpeningError::InvalidInput(field))
    }
}
