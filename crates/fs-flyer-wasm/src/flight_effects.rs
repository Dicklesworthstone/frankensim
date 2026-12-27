//! Coupled flight effects wired into [`crate::system::FlyerFlightSystem`] from
//! existing FrankenSim owner crates (Bead `frankensim-rc-1109-root-3gc12.29.53`):
//!
//! 1. **Overbalanced mechanical canard elevator** — delegates directly to
//!    [`fs_wing::hinge::hinge_load_with_incident`] (coupled circulatory +
//!    section pitching moment about the declared canard hinge axes),
//!    [`fs_wing::control_linkage::CanardMechanism`] (1-DOF inertia, regularized
//!    Coulomb + viscous friction, penetration-spring ±30° stops, cable stretch,
//!    and stick-free release when the pilot lets go), and
//!    [`fs_wing::free_control::free_control_analysis`].
//! 2. **Boundary-layer wind near the ground** — delegates directly to
//!    [`fs_atmo::FlatSiteLogLaw`] (height-dependent mean wind shear growing
//!    with altitude above Kitty Hawk sand) and
//!    [`fs_atmo::mann_field::HomogeneousMannField::sample_wall_blocked`] with
//!    [`fs_atmo::mann_field::wall::MannPlaneWall`] (spatially correlated,
//!    divergence-free Mann turbulence with an explicit integral length scale
//!    and identically zero vertical penetration at the sand `h = 0`).
//!
//! Every effect is opt-in (`None` leaves the baseline flight bit-for-bit
//! unchanged) and tracks its exact mechanical/energy closure.

use fs_atmo::mann::{MANN_TARGET_V1, MannParams};
use fs_atmo::mann_field::wall::MannPlaneWall;
use fs_atmo::mann_field::{
    HomogeneousMannField, MannQuadrature, MannQuadratureRule, MannSpectralModel,
};
use fs_atmo::{FlatSiteLogLaw, TICK_HZ};
use fs_flyer::Refusal as EvidenceRefusal;
use fs_flyer::aircraft::OpenLoopDesign;
use fs_math::det;
use fs_wing::component::{SectionModel, ThinAirfoilSection};
use fs_wing::control_linkage::{CANARD_MECH_V1, CanardMechanism, MechState, StepReceipt};
use fs_wing::free_control::{FreeControlReport, SweepSpec, free_control_analysis};
use fs_wing::hinge::{HingeAxis, HingeLoadReport, SectionCouple, hinge_load_with_incident};
use fs_wing::nonlinear::StripSpec;
use fs_wing::{Panel, SurfaceId};

use crate::system::{
    FlyerSystemError, MAX_WIND_MPS, v3_add, v3_cross, v3_dot, v3_sub,
};

/// Default finite wire/linkage stiffness holding the 1903 canard against its
/// overbalanced aerodynamic hinge load [N*m/rad] (declared engineering estimate).
pub const DEFAULT_CABLE_STIFFNESS_NM_PER_RAD: f64 = 350.0;

/// Default cable/hand damping while holding the canard lever [N*m*s/rad]
/// (declared engineering estimate).
pub const DEFAULT_CABLE_DAMPING_NM_S: f64 = 25.0;

/// Nominal Kitty Hawk camp anemometer reference height [m] for log-law shear.
pub const KITTY_HAWK_ANEMOMETER_HEIGHT_M: f64 = 3.0;

/// Default open-sand roughness length `z0` [m] inside `air-state-v1` prior `[3e-4, 1e-2]`.
pub const KITTY_HAWK_SAND_Z0_M: f64 = 0.003;

/// Reference wind speed [m/s] (27 mph) at which `MANN_TARGET_V1` spectral level applies.
const MANN_REF_WIND_MPS: f64 = 12.07;

/// Specification for the mechanical overbalanced canard elevator linkage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanardLinkageSpec {
    /// Underlying `fs-wing` 1-DOF canard hinge mechanism (inertia, lever gain,
    /// Coulomb/viscous friction, travel stops, and `[25, 50]%` hinge-axis prior).
    pub mechanism: CanardMechanism,
    /// Elastic cable/linkage torsional stiffness between lever and canard [N*m/rad].
    pub cable_stiffness_nm_per_rad: f64,
    /// Cable/pilot-arm torsional damping while holding the lever [N*m*s/rad].
    pub cable_damping_nm_s: f64,
    /// When `true`, the pilot has let go of the lever (`pilot_force_n = 0`):
    /// the canard moves freely under aerodynamic hinge load, friction, and stops.
    pub lever_released: bool,
}

impl CanardLinkageSpec {
    /// Registered 1903 Wright Flyer canard mechanism (`CANARD_MECH_V1`, 40% chord hinge,
    /// finite elastic cable stiffness, pilot holding the lever).
    #[must_use]
    pub const fn wright_1903_default() -> Self {
        Self {
            mechanism: CANARD_MECH_V1,
            cable_stiffness_nm_per_rad: DEFAULT_CABLE_STIFFNESS_NM_PER_RAD,
            cable_damping_nm_s: DEFAULT_CABLE_DAMPING_NM_S,
            lever_released: false,
        }
    }

    /// Admit mechanism constants, hinge-axis prior `[25, 50]%`, and cable stiffness.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on any `fs-wing` admission refusal or
    /// non-positive cable stiffness / negative damping.
    pub fn admit(&self) -> Result<(), FlyerSystemError> {
        self.mechanism
            .admit()
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        if !self.cable_stiffness_nm_per_rad.is_finite() || self.cable_stiffness_nm_per_rad <= 0.0 {
            return Err(FlyerSystemError::InvalidCard(format!(
                "cable_stiffness_nm_per_rad {} must be finite and > 0",
                self.cable_stiffness_nm_per_rad
            )));
        }
        if !self.cable_damping_nm_s.is_finite() || self.cable_damping_nm_s < 0.0 {
            return Err(FlyerSystemError::InvalidCard(format!(
                "cable_damping_nm_s {} must be finite and >= 0",
                self.cable_damping_nm_s
            )));
        }
        Ok(())
    }
}

/// Coupled aerodynamic hinge load integrated across both biplane canard planes.
#[derive(Clone, Debug, PartialEq)]
pub struct CanardHingeLoad {
    /// Lower canard plane report from [`fs_wing::hinge::hinge_load_with_incident`].
    pub lower: HingeLoadReport,
    /// Upper canard plane report from [`fs_wing::hinge::hinge_load_with_incident`].
    pub upper: HingeLoadReport,
    /// Combined circulatory hinge moment about the parallel hinge axes [N*m].
    pub circulatory_nm: f64,
    /// Combined quasi-steady section pitching couple about the hinge axes [N*m].
    pub section_nm: f64,
    /// Grand total aerodynamic hinge moment [N*m] (+ = nose-up = `+delta_canard`).
    pub total_nm: f64,
    /// Net circulatory aerodynamic force on both canard planes [N].
    pub force_n: [f64; 3],
}

/// Immutable aircraft canard geometry retained from `LiftingSurfaceComponent`
/// construction so `fs_wing::hinge::hinge_load_with_incident` consumes the exact
/// same panels, strips, airfoil section, and slipstream map as the flight solver.
#[derive(Clone, Debug)]
pub(crate) struct CanardGeometry {
    panels: Vec<Panel>,
    strips: Vec<StripSpec>,
    wing_canard: ThinAirfoilSection,
    rho_kg_m3: f64,
    mu_pa_s: f64,
    canard_x_le_m: f64,
    canard_chord_m: f64,
    canard_z_m: [f64; 2],
    /// Row-major `(3 * n_strips) x 2` slipstream wash map (`DiskAxes::wash_factors`).
    slipstream_map: Vec<f64>,
    /// Panel-index -> strip-index lookup.
    panel_to_strip: Vec<usize>,
    /// Panel chordwise count within its strip (1 for canard planes).
    strip_panel_count: Vec<usize>,
    /// Precomputed strip bound-midpoint body arms relative to CG [m].
    strip_arms_m: Vec<[f64; 3]>,
    /// Precomputed panel bound-midpoint body arms relative to CG [m].
    panel_arms_m: Vec<[f64; 3]>,
}

impl CanardGeometry {
    pub(crate) fn new(
        design: &OpenLoopDesign,
        panels: Vec<Panel>,
        strips: Vec<StripSpec>,
        wing_canard: ThinAirfoilSection,
        rho_kg_m3: f64,
        mu_pa_s: f64,
        slipstream_map: Vec<f64>,
    ) -> Self {
        let mut panel_to_strip = vec![0_usize; panels.len()];
        let mut strip_panel_count = vec![1_usize; strips.len()];
        let mut strip_arms_m = vec![[0.0; 3]; strips.len()];
        for (s, strip) in strips.iter().enumerate() {
            let count = strip.panel_indices.len().max(1);
            strip_panel_count[s] = count;
            let mut sum = [0.0; 3];
            for &p_idx in &strip.panel_indices {
                panel_to_strip[p_idx] = s;
                let p = &panels[p_idx];
                let mid = [
                    0.5 * (p.a[0] + p.b[0]),
                    0.5 * (p.a[1] + p.b[1]),
                    0.5 * (p.a[2] + p.b[2]),
                ];
                sum = v3_add(sum, v3_sub(mid, design.cg_m));
            }
            let inv = 1.0 / count as f64;
            strip_arms_m[s] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
        }
        let panel_arms_m = panels
            .iter()
            .map(|p| {
                let mid = [
                    0.5 * (p.a[0] + p.b[0]),
                    0.5 * (p.a[1] + p.b[1]),
                    0.5 * (p.a[2] + p.b[2]),
                ];
                v3_sub(mid, design.cg_m)
            })
            .collect();
        Self {
            panels,
            strips,
            wing_canard,
            rho_kg_m3,
            mu_pa_s,
            canard_x_le_m: design.canard_x_le_m,
            canard_chord_m: design.canard_chord_m,
            canard_z_m: design.canard_z_m,
            slipstream_map,
            panel_to_strip,
            strip_panel_count,
            strip_arms_m,
            panel_arms_m,
        }
    }

    /// Parallel hinge axes for the lower and upper biplane canard planes in FRD body coordinates.
    pub(crate) fn axes(&self, hinge_axis_pct_chord: f64) -> Result<[HingeAxis; 2], FlyerSystemError> {
        let x_h = self.canard_x_le_m - (hinge_axis_pct_chord / 100.0) * self.canard_chord_m;
        let lower = HingeAxis {
            point_m: [x_h, 0.0, self.canard_z_m[0]],
            axis_unit: [0.0, 1.0, 0.0],
        };
        let upper = HingeAxis {
            point_m: [x_h, 0.0, self.canard_z_m[1]],
            axis_unit: [0.0, 1.0, 0.0],
        };
        lower
            .admit()
            .and_then(|()| upper.admit())
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
        Ok([lower, upper])
    }

    /// Evaluate the exact coupled-solution biplane canard hinge load via
    /// [`fs_wing::hinge::hinge_load_with_incident`].
    pub(crate) fn evaluate_hinge_load(
        &self,
        hinge_axis_pct_chord: f64,
        gamma_strips: &[f64],
        v_rel_body_mps: [f64; 3],
        omega_body_rad_s: [f64; 3],
        rotor_induction_mps: [f64; 2],
        delta_canard_rad: f64,
    ) -> Result<CanardHingeLoad, FlyerSystemError> {
        if gamma_strips.len() != self.strips.len() {
            return Err(FlyerSystemError::AeroRefusal(format!(
                "gamma strip length {} != {}",
                gamma_strips.len(),
                self.strips.len()
            )));
        }
        let [axis_lower, axis_upper] = self.axes(hinge_axis_pct_chord)?;

        let mut gamma_panels = vec![0.0_f64; self.panels.len()];
        let mut incident_panels = vec![[0.0_f64; 3]; self.panels.len()];
        for (p_idx, _) in self.panels.iter().enumerate() {
            let s = self.panel_to_strip[p_idx];
            // Each canard strip has 1 chordwise panel (`strip_panel_count[s] == 1`),
            // so its panel circulation equals the coupled strip circulation identically.
            gamma_panels[p_idx] = gamma_strips[s] / self.strip_panel_count[s] as f64;
            let wash = self.strip_wash(s, rotor_induction_mps);
            incident_panels[p_idx] = v3_add(
                v3_add(v_rel_body_mps, v3_cross(omega_body_rad_s, self.panel_arms_m[p_idx])),
                wash,
            );
        }

        // Quasi-steady section pitching couples for each canard strip (lower & upper separately).
        let mut lower_couples = Vec::new();
        let mut upper_couples = Vec::new();
        let inv_mu = 1.0 / self.mu_pa_s;
        for (s, strip) in self.strips.iter().enumerate() {
            let p0 = &self.panels[strip.panel_indices[0]];
            let is_lower = p0.surface == SurfaceId::CanardLower;
            let is_upper = p0.surface == SurfaceId::CanardUpper;
            if !is_lower && !is_upper {
                continue;
            }
            let wash = self.strip_wash(s, rotor_induction_mps);
            let v_loc = v3_add(
                v3_add(v_rel_body_mps, v3_cross(omega_body_rad_s, self.strip_arms_m[s])),
                wash,
            );
            let u_c = v_loc[0];
            let u_n = v_loc[2];
            let v_eff = det::sqrt(u_c * u_c + u_n * u_n);
            if u_c <= 0.0 || v_eff <= 0.0 || !v_eff.is_finite() {
                continue;
            }
            let re = self.rho_kg_m3 * v_eff * strip.chord_m * inv_mu;
            let alpha_eff = det::atan2(u_n, u_c) + strip.twist_rad + delta_canard_rad;
            if let Ok(samp) = self.wing_canard.eval(s, alpha_eff, re)
                && samp.cm != 0.0
                && samp.cm.is_finite()
            {
                let area_m2 = p0.width_m * strip.chord_m;
                let moment_nm =
                    0.5 * self.rho_kg_m3 * v_eff * v_eff * area_m2 * strip.chord_m * samp.cm;
                let couple = SectionCouple {
                    moment_nm,
                    span_unit: [0.0, 1.0, 0.0],
                };
                if is_lower {
                    lower_couples.push(couple);
                } else {
                    upper_couples.push(couple);
                }
            }
        }

        let lower = hinge_load_with_incident(
            &self.panels,
            &gamma_panels,
            &incident_panels,
            self.rho_kg_m3,
            &[SurfaceId::CanardLower],
            &axis_lower,
            &lower_couples,
        )
        .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
        let upper = hinge_load_with_incident(
            &self.panels,
            &gamma_panels,
            &incident_panels,
            self.rho_kg_m3,
            &[SurfaceId::CanardUpper],
            &axis_upper,
            &upper_couples,
        )
        .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;

        let circulatory_nm = lower.circulatory_nm + upper.circulatory_nm;
        let section_nm = lower.section_nm + upper.section_nm;
        let total_nm = lower.total_nm + upper.total_nm;
        let force_n = v3_add(lower.force_n, upper.force_n);
        Ok(CanardHingeLoad {
            lower,
            upper,
            circulatory_nm,
            section_nm,
            total_nm,
            force_n,
        })
    }

    #[inline]
    fn strip_wash(&self, strip: usize, rotor_induction_mps: [f64; 2]) -> [f64; 3] {
        if self.slipstream_map.is_empty() {
            return [0.0; 3];
        }
        let base = 3 * strip;
        [
            self.slipstream_map[base * 2] * rotor_induction_mps[0]
                + self.slipstream_map[base * 2 + 1] * rotor_induction_mps[1],
            self.slipstream_map[(base + 1) * 2] * rotor_induction_mps[0]
                + self.slipstream_map[(base + 1) * 2 + 1] * rotor_induction_mps[1],
            self.slipstream_map[(base + 2) * 2] * rotor_induction_mps[0]
                + self.slipstream_map[(base + 2) * 2 + 1] * rotor_induction_mps[1],
        ]
    }
}

/// Live 1-DOF mechanical state and cumulative energy ledger for the overbalanced
/// canard linkage (`fs_wing::control_linkage::CanardMechanism`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanardLinkageRuntime {
    spec: CanardLinkageSpec,
    state: MechState,
    initial_mech_energy_j: f64,
    cumulative_friction_j: f64,
    cumulative_stop_dissipation_j: f64,
    cumulative_drive_work_j: f64,
    last_aero_hinge_moment_nm: f64,
    last_pilot_force_n: f64,
    last_receipt: Option<StepReceipt>,
}

impl CanardLinkageRuntime {
    /// Initialize at `initial_delta_rad` with zero angular velocity.
    ///
    /// # Errors
    /// Propagates [`CanardLinkageSpec::admit`] or rejects non-finite `initial_delta_rad`.
    pub fn new(spec: CanardLinkageSpec, initial_delta_rad: f64) -> Result<Self, FlyerSystemError> {
        spec.admit()?;
        if !initial_delta_rad.is_finite() {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let state = MechState {
            delta_rad: initial_delta_rad,
            rate_rad_s: 0.0,
        };
        let initial_mech_energy_j = mech_energy_j(&spec.mechanism, state);
        Ok(Self {
            spec,
            state,
            initial_mech_energy_j,
            cumulative_friction_j: 0.0,
            cumulative_stop_dissipation_j: 0.0,
            cumulative_drive_work_j: 0.0,
            last_aero_hinge_moment_nm: 0.0,
            last_pilot_force_n: 0.0,
            last_receipt: None,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> CanardLinkageSpec {
        self.spec
    }

    #[must_use]
    pub const fn state(&self) -> MechState {
        self.state
    }

    #[must_use]
    pub const fn last_aero_hinge_moment_nm(&self) -> f64 {
        self.last_aero_hinge_moment_nm
    }

    #[must_use]
    pub const fn last_pilot_force_n(&self) -> f64 {
        self.last_pilot_force_n
    }

    #[must_use]
    pub const fn last_receipt(&self) -> Option<StepReceipt> {
        self.last_receipt
    }

    #[must_use]
    pub const fn cumulative_friction_j(&self) -> f64 {
        self.cumulative_friction_j
    }

    #[must_use]
    pub const fn cumulative_stop_dissipation_j(&self) -> f64 {
        self.cumulative_stop_dissipation_j
    }

    #[must_use]
    pub const fn cumulative_drive_work_j(&self) -> f64 {
        self.cumulative_drive_work_j
    }

    pub fn set_lever_released(&mut self, released: bool) {
        self.spec.lever_released = released;
    }

    pub(crate) fn set_observed_aero_hinge_moment_nm(&mut self, m_aero_nm: f64) {
        if m_aero_nm.is_finite() {
            self.last_aero_hinge_moment_nm = m_aero_nm;
        }
    }

    /// Mechanical energy `1/2 I_c rate^2 + U_stop(delta)` [J].
    #[must_use]
    pub fn mechanical_energy_j(&self) -> f64 {
        mech_energy_j(&self.spec.mechanism, self.state)
    }

    /// Exact discrete First-Law energy residual of the 1-DOF mechanism:
    /// `(E(t) - E(0)) + Q_friction + Q_stop - W_drive` [J].
    #[must_use]
    pub fn energy_residual_j(&self) -> f64 {
        (self.mechanical_energy_j() - self.initial_mech_energy_j)
            + self.cumulative_friction_j
            + self.cumulative_stop_dissipation_j
            - self.cumulative_drive_work_j
    }

    /// Advance the 1-DOF canard mechanism by `dt_s` under held aerodynamic hinge moment
    /// `m_aero_nm` and either elastic cable hold toward `target_delta_rad` or zero pilot
    /// force when `spec.lever_released` is `true`.
    ///
    /// When the pilot holds the elastic cable (`!lever_released`), the cable spring-damper
    /// (`k_cable`, `c_cable`) is evaluated at the implicit midpoint state across substeps
    /// chosen so `omega_n * h <= 0.15` and `(c_cable / I_c) * h <= 0.15`, avoiding
    /// zero-order-hold ringing while feeding each substep into [`CanardMechanism::step`]
    /// so its discrete First-Law energy balance stays exact to machine precision.
    pub fn advance(
        &mut self,
        m_aero_nm: f64,
        target_delta_rad: f64,
        dt_s: f64,
    ) -> Result<MechState, FlyerSystemError> {
        if !(m_aero_nm.is_finite() && target_delta_rad.is_finite() && dt_s.is_finite() && dt_s > 0.0)
        {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let m = self.spec.mechanism;
        let (n_sub, k_cable, c_cable) = if self.spec.lever_released {
            (1_usize, 0.0_f64, 0.0_f64)
        } else {
            let k = self.spec.cable_stiffness_nm_per_rad;
            let c = self.spec.cable_damping_nm_s;
            let omega_n = det::sqrt(k / m.inertia_kg_m2);
            let damp_rate = c / m.inertia_kg_m2;
            let req = ((omega_n * dt_s) / 0.15)
                .max((damp_rate * dt_s) / 0.15)
                .ceil();
            let n = if req.is_finite() && req >= 1.0 {
                (req as usize).clamp(1, 64)
            } else {
                1
            };
            (n, k, c)
        };
        let h = dt_s / n_sub as f64;
        let mut weighted_pilot_n = 0.0_f64;
        let mut last_receipt = None;
        for _ in 0..n_sub {
            let pilot_force_n = if self.spec.lever_released {
                0.0
            } else {
                // Unconditionally A-stable midpoint estimate for the elastic cable torque:
                // (2 I / h + c + 0.5 h k) v_mid = (2 I / h) v0 + M_aero + k (target - delta0).
                let two_i_h = 2.0 * m.inertia_kg_m2 / h;
                let denom = two_i_h + c_cable + 0.5 * h * k_cable;
                let numer = two_i_h * self.state.rate_rad_s
                    + m_aero_nm
                    + k_cable * (target_delta_rad - self.state.delta_rad);
                let rate_mid = numer / denom;
                let delta_mid = self.state.delta_rad + 0.5 * h * rate_mid;
                let m_cable = k_cable * (target_delta_rad - delta_mid) - c_cable * rate_mid;
                m_cable / m.lever_gain_nm_per_n
            };
            let (next, receipt) = m
                .step(self.state, m_aero_nm, pilot_force_n, h)
                .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
            self.state = next;
            self.cumulative_friction_j += receipt.friction_dissipation_j;
            self.cumulative_stop_dissipation_j += receipt.stop_dissipation_j;
            self.cumulative_drive_work_j += receipt.drive_work_j;
            weighted_pilot_n += pilot_force_n;
            last_receipt = Some(receipt);
        }
        self.last_aero_hinge_moment_nm = m_aero_nm;
        self.last_pilot_force_n = weighted_pilot_n / n_sub as f64;
        self.last_receipt = last_receipt;
        Ok(self.state)
    }
}

#[inline]
fn mech_energy_j(m: &CanardMechanism, st: MechState) -> f64 {
    let ke = 0.5 * m.inertia_kg_m2 * st.rate_rad_s * st.rate_rad_s;
    let pen_pos = (st.delta_rad - m.stop_rad).max(0.0);
    let pen_neg = (-st.delta_rad - m.stop_rad).max(0.0);
    let u_stop = 0.5 * m.stop_stiffness_nm_per_rad * (pen_pos * pen_pos + pen_neg * pen_neg);
    ke + u_stop
}

/// Evaluate [`fs_wing::free_control::free_control_analysis`] over a caller-supplied
/// coupled hinge-moment sweep `delta_rad -> m_aero_nm` using the mechanism's declared
/// stops and Coulomb stiction threshold.
///
/// # Errors
/// Propagates [`fs_wing::free_control::free_control_analysis`] refusals.
pub fn run_free_control_sweep(
    mechanism: &CanardMechanism,
    samples: usize,
    moment_fn: &dyn Fn(f64) -> Result<f64, EvidenceRefusal>,
) -> Result<FreeControlReport, FlyerSystemError> {
    let spec = SweepSpec {
        delta_min_rad: -mechanism.stop_rad,
        delta_max_rad: mechanism.stop_rad,
        samples,
        stiction_nm: mechanism.coulomb_nm,
    };
    free_control_analysis(moment_fn, &spec)
        .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))
}

// ============================================================================
// Effect 2: Boundary-layer wind (FlatSiteLogLaw + wall-blocked Mann turbulence)
// ============================================================================

/// Parameters for spatially correlated wall-blocked Mann turbulence (`fs-atmo`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MannTurbulenceSpec {
    /// Deterministic Philox seed (separately hashed for geometry vs OU paths).
    pub seed: u64,
    /// Mann (1994) sheared spectral tensor parameters `(alpha_eps23, length_m, gamma)`.
    pub params: MannParams,
    /// Even mode count in `2..=256` for [`MannQuadratureRule::BalancedEnergyV1`].
    pub n_modes: usize,
    /// Lower dimensionless wavenumber cutoff `|k| L`.
    pub min_kl: f64,
    /// Upper dimensionless wavenumber cutoff `|k| L`.
    pub max_kl: f64,
    /// Stationary OU modal correlation time [s] (`> 0`).
    pub correlation_time_s: f64,
    /// Apply Hunt & Graham (1978) harmonic no-penetration wall blocking at `h = 0`.
    pub wall_blocked: bool,
}

impl MannTurbulenceSpec {
    /// Registered Kitty Hawk neutral-surface-layer Mann turbulence scaled quadratically
    /// with reference headwind (`MANN_TARGET_V1` at 27 mph / `12.07 m/s`).
    #[must_use]
    pub fn kitty_hawk_scaled(seed: u64, headwind_mps: f64, length_m: f64) -> Self {
        let ratio = (headwind_mps.abs() / MANN_REF_WIND_MPS).max(1.0e-3);
        let scale = ratio * ratio;
        Self {
            seed,
            params: MannParams {
                alpha_eps23: MANN_TARGET_V1.alpha_eps23 * scale,
                length_m,
                gamma: MANN_TARGET_V1.gamma,
            },
            n_modes: 32,
            min_kl: 0.1,
            max_kl: 12.0,
            correlation_time_s: 3.0,
            wall_blocked: true,
        }
    }

    /// Admit all Mann spectral & quadrature parameters through `fs-atmo`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if any parameter fails `fs-atmo` admission.
    pub fn admit(&self) -> Result<(), FlyerSystemError> {
        self.params
            .admit()
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        if self.n_modes < 2 || self.n_modes > fs_atmo::MAX_MODES || self.n_modes % 2 != 0 {
            return Err(FlyerSystemError::InvalidCard(format!(
                "Mann n_modes {} must be even in 2..={}",
                self.n_modes,
                fs_atmo::MAX_MODES
            )));
        }
        if !self.correlation_time_s.is_finite() || self.correlation_time_s <= 0.0 {
            return Err(FlyerSystemError::InvalidCard(format!(
                "Mann correlation_time_s {} must be finite and > 0",
                self.correlation_time_s
            )));
        }
        Ok(())
    }
}

/// Specification for height-dependent Kitty Hawk boundary-layer wind + optional
/// wall-blocked Mann turbulence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundaryLayerWindSpec {
    /// Log-law vertical mean wind profile `U(h) = (u*/kappa) ln((h - d)/z0)`.
    pub profile: FlatSiteLogLaw,
    /// Unit horizontal wind direction in world NED `[dir_x, dir_y]` (`[-1, 0]` = headwind).
    pub wind_dir_ned: [f64; 2],
    /// Optional spatially correlated Mann turbulence added atop the mean profile.
    pub turbulence: Option<MannTurbulenceSpec>,
}

impl BoundaryLayerWindSpec {
    /// Kitty Hawk December 17 neutral open-sand boundary layer (`z0 = 0.003 m`,
    /// `h_ref = 3.0 m`, optional wall-blocked Mann turbulence with explicit length scale).
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on non-finite or out-of-range inputs.
    pub fn kitty_hawk_dec17(
        headwind_mps: f64,
        mann_seed: Option<u64>,
        mann_length_m: f64,
    ) -> Result<Self, FlyerSystemError> {
        if !headwind_mps.is_finite() || headwind_mps.abs() > MAX_WIND_MPS {
            return Err(FlyerSystemError::InvalidCard(format!(
                "headwind {headwind_mps} m/s outside +/-{MAX_WIND_MPS} m/s"
            )));
        }
        let dir = if headwind_mps < 0.0 {
            [1.0, 0.0]
        } else {
            [-1.0, 0.0]
        };
        let profile = FlatSiteLogLaw {
            scenario_effective_z0_m: KITTY_HAWK_SAND_Z0_M,
            displacement_height_m: 0.0,
            reference_height_m: KITTY_HAWK_ANEMOMETER_HEIGHT_M,
            reference_speed_mps: headwind_mps.abs(),
        };
        let turbulence = mann_seed
            .filter(|_| headwind_mps.abs() > 0.0)
            .map(|seed| MannTurbulenceSpec::kitty_hawk_scaled(seed, headwind_mps, mann_length_m));
        let spec = Self {
            profile,
            wind_dir_ned: dir,
            turbulence,
        };
        spec.admit()?;
        Ok(spec)
    }

    /// Admit log-law profile, horizontal direction, and optional Mann turbulence.
    pub fn admit(&self) -> Result<(), FlyerSystemError> {
        self.profile
            .admit()
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        if self.profile.reference_speed_mps > MAX_WIND_MPS {
            return Err(FlyerSystemError::InvalidCard(format!(
                "reference speed {} exceeds {MAX_WIND_MPS} m/s",
                self.profile.reference_speed_mps
            )));
        }
        let n = det::hypot(self.wind_dir_ned[0], self.wind_dir_ned[1]);
        if !n.is_finite() || (n - 1.0).abs() > 1.0e-6 {
            return Err(FlyerSystemError::InvalidCard(format!(
                "wind_dir_ned {:?} must be unit length",
                self.wind_dir_ned
            )));
        }
        if let Some(turb) = &self.turbulence {
            turb.admit()?;
        }
        Ok(())
    }
}

/// Live runtime for height-dependent log-law mean wind + wall-blocked Mann turbulence.
/// Keeps a pre-allocated trial clone so Newton retries and multi-port wind callbacks
/// allocate nothing per step and never mutate committed OU history on a refused step.
#[derive(Clone, Debug)]
pub(crate) struct BoundaryLayerWindRuntime {
    spec: BoundaryLayerWindSpec,
    committed: Option<HomogeneousMannField>,
    probe: Option<HomogeneousMannField>,
    wall: MannPlaneWall,
    cached_query: Option<(i64, [u64; 3], [f64; 3])>,
}

impl BoundaryLayerWindRuntime {
    pub(crate) fn new(
        spec: BoundaryLayerWindSpec,
        start_time_s: f64,
    ) -> Result<Self, FlyerSystemError> {
        spec.admit()?;
        let wall = MannPlaneWall::new(0.0)
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let committed = match spec.turbulence {
            Some(turb) => {
                let advection = [spec.profile.reference_speed_mps.max(0.0), 0.0, 0.0];
                let model = MannSpectralModel::build_with_rule(
                    turb.seed,
                    turb.params,
                    MannQuadrature {
                        n_modes: turb.n_modes,
                        min_kl: turb.min_kl,
                        max_kl: turb.max_kl,
                    },
                    advection,
                    MannQuadratureRule::BalancedEnergyV1,
                )
                .map_err(|r| {
                    FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message))
                })?;
                let mut field = HomogeneousMannField::at_anchor(
                    model,
                    turb.seed ^ 0x5749_4E44_5F45_564F, // "WIND_EVO"
                    vec![turb.correlation_time_s; turb.n_modes],
                )
                .map_err(|r| {
                    FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message))
                })?;
                let start_tick = (start_time_s * TICK_HZ).round() as i64;
                if start_tick > field.tick() {
                    advance_mann_bounded(&mut field, start_tick)?;
                }
                Some(field)
            }
            None => None,
        };
        let probe = committed.clone();
        Ok(Self {
            spec,
            committed,
            probe,
            wall,
            cached_query: None,
        })
    }

    #[must_use]
    pub(crate) const fn spec(&self) -> BoundaryLayerWindSpec {
        self.spec
    }

    /// Sample total world NED wind `[wx, wy, wz]` [m/s] at `pos_world_m` and `time_s`.
    /// Pure read against committed state (advances `probe` only when `target_tick > committed.tick()`).
    pub(crate) fn sample_at(
        &mut self,
        pos_world_m: [f64; 3],
        time_s: f64,
    ) -> Result<[f64; 3], FlyerSystemError> {
        if !pos_world_m.iter().all(|v| v.is_finite()) || !time_s.is_finite() {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let h_m = (-pos_world_m[2]).max(0.0);
        let target_tick = match &self.committed {
            Some(c) => ((time_s * TICK_HZ).round() as i64).max(c.tick()),
            None => 0,
        };
        let pos_bits = [
            pos_world_m[0].to_bits(),
            pos_world_m[1].to_bits(),
            pos_world_m[2].to_bits(),
        ];
        if let Some((ct, cp, cw)) = self.cached_query
            && ct == target_tick
            && cp == pos_bits
        {
            return Ok(cw);
        }

        let u_mean = self.spec.profile.speed(h_m);
        let dir = self.spec.wind_dir_ned;
        let mut w_ned = [u_mean * dir[0], u_mean * dir[1], 0.0];

        if let (Some(turb), Some(committed), Some(probe)) =
            (&self.spec.turbulence, &self.committed, &mut self.probe)
        {
            // Atmospheric frame: +x_atm along mean wind direction (`dir`), +y_atm along
            // `right = [dy, -dx]` (so `dir x right = up = (0, 0, -1)` in NED, right-handed!),
            // and +z_atm UP = h_m. For headwind `dir = [-1, 0]`:
            //   x_atm = -x_world, y_atm = +y_world, z_atm = h_m,
            //   w_ned = [-u_along, +u_cross, -u_up]
            // (matches `fs_flyer::atmosphere::mann_flight::sample_world` bit-for-bit).
            let [dx, dy] = dir;
            let right_x = dy;
            let right_y = -dx;
            let x_atm = pos_world_m[0] * dx + pos_world_m[1] * dy;
            let y_atm = pos_world_m[0] * right_x + pos_world_m[1] * right_y;
            let pt_atm = [x_atm, y_atm, h_m];

            let field = if target_tick == committed.tick() {
                committed
            } else {
                probe
                    .copy_temporal_state_from(committed)
                    .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
                advance_mann_bounded(probe, target_tick)?;
                &*probe
            };
            let sample = if turb.wall_blocked {
                field.sample_wall_blocked(pt_atm, self.wall)
            } else {
                field.sample(pt_atm)
            }
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;

            let [u_along, u_cross, u_up] = sample.u;
            w_ned[0] += u_along * dx + u_cross * right_x;
            w_ned[1] += u_along * dy + u_cross * right_y;
            w_ned[2] += -u_up;
        }

        let speed = det::sqrt(v3_dot(w_ned, w_ned));
        if !speed.is_finite() {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        // Keep physical wind inside the lattice admission cap.
        if speed > MAX_WIND_MPS {
            let s = MAX_WIND_MPS / speed;
            w_ned = [w_ned[0] * s, w_ned[1] * s, w_ned[2] * s];
        }
        self.cached_query = Some((target_tick, pos_bits, w_ned));
        Ok(w_ned)
    }

    /// Commit OU turbulence clock to `time_s` after an accepted `fs_system::System` step.
    pub(crate) fn commit_to_time(&mut self, time_s: f64) {
        if let Some(committed) = self.committed.as_mut() {
            let target = (time_s * TICK_HZ).round() as i64;
            if target > committed.tick() {
                let _ = advance_mann_bounded(committed, target);
            }
        }
        self.cached_query = None;
    }
}

fn advance_mann_bounded(
    field: &mut HomogeneousMannField,
    target_tick: i64,
) -> Result<(), FlyerSystemError> {
    while field.tick() < target_tick {
        let next = (field.tick() + fs_atmo::ou::MAX_ADVANCE_TICKS).min(target_tick);
        field
            .advance_to(next)
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
    }
    Ok(())
}
