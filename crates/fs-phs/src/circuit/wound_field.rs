//! Reciprocal six-state wound-field synchronous machine (WFSM / EESM) on the
//! shared port-Hamiltonian discrete-gradient engine (`frankensim-rc-1109-root-3gc12.29.46`).
//!
//! # State & Port Layout
//!
//! Six states `x = [lambda_alpha, lambda_beta, lambda_f, theta, p_r, p_s]`:
//! - `lambda_alpha, lambda_beta`: power-invariant stator flux linkages [Wb],
//! - `lambda_f`: rotor field-winding flux linkage [Wb],
//! - `theta`: relative mechanical rotor-minus-stator angle [rad],
//! - `p_r, p_s`: absolute rotor and stator angular momenta [N·m·s].
//!
//! Five power ports:
//! - Inputs: `[v_alpha, v_beta, v_f, tau_rotor, tau_stator]`,
//! - Outputs: `[i_alpha, i_beta, i_f, omega_rotor, omega_stator]`.
//!
//! # Exact Conservation & Permanent-Magnet Equivalence
//!
//! Magnetic storage uses the positive-definite coupled `(d, f)` inductance
//! matrix `L_df = [[L_d, M_df], [M_df, L_f]]` (`L_d * L_f > M_df^2`) plus `L_q > 0`:
//! ```text
//!   H_mag = 0.5 * [lam_d, lam_f] L_df^-1 [lam_d, lam_f]^T + 0.5 * lam_q^2 / L_q
//! ```
//! Its exact angle derivative yields
//! `tau_em = p * (lam_d * i_q - lam_q * i_d) = p * (M_df * i_f * i_q + (L_d - L_q) * i_d * i_q)`.
//! When field current is held constant at `i_f = psi_pm / M_df`, every stator
//! flux, speed voltage, and electromagnetic torque equals [`super::synchronous::SynchronousMotor`]
//! with `pm_flux_linkage_wb = psi_pm`.
//!
//! The symmetric constitutive discrete gradient preserves exact discrete energy
//! balance across stator electrical, field electrical, shaft mechanical, copper
//! Ohmic (stator + field), and bearing viscous dissipation ports with zero
//! fitted torque maps or separate integrators.

#![forbid(unsafe_code)]

use crate::{
    ConstitutiveDiscreteGradient, ContinuousStorageTangent, PhsError, PortHamiltonian,
    PreparedStepError, PreparedStepRecord, ResistanceWitness, SolveBudget, StepWorkspace, Storage,
};
use fs_math::{dd::Dd, det};

use super::synchronous::SynchronousMotorParameters;

/// Frozen physical parameters of a six-state wound-field synchronous machine (SI).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WoundFieldParameters {
    /// Stator d-axis self-inductance `L_d` [H] (`> 0`).
    pub d_inductance_h: f64,
    /// Stator q-axis self-inductance `L_q` [H] (`> 0`).
    pub q_inductance_h: f64,
    /// Rotor field-winding self-inductance `L_f` [H] (`> 0`).
    pub field_inductance_h: f64,
    /// Power-invariant d-axis-to-field mutual inductance `M_df` [H]
    /// (`M_df^2 < L_d * L_f` strictly for positive-definite magnetic energy).
    pub mutual_df_inductance_h: f64,
    /// Per-phase (and power-invariant alpha/beta) stator resistance `R_s` [Ω] (`>= 0`).
    pub stator_resistance_ohm: f64,
    /// Rotor field-winding resistance `R_f` [Ω] (`>= 0`).
    pub field_resistance_ohm: f64,
    /// Number of magnetic pole pairs `p` (`>= 1`).
    pub pole_pairs: u32,
    /// Rotor shaft moment of inertia `J_r` [kg·m²] (`> 0`).
    pub rotor_inertia_kg_m2: f64,
    /// Stator frame moment of inertia `J_s` [kg·m²] (`> 0`).
    pub stator_inertia_kg_m2: f64,
    /// Internal rotor-to-stator viscous bearing drag `b` [N·m·s/rad] (`>= 0`).
    pub bearing_drag_nm_s_per_rad: f64,
}

impl WoundFieldParameters {
    /// Build an equivalent permanent-magnet [`SynchronousMotorParameters`] whose
    /// `pm_flux_linkage_wb = M_df * field_current_a` matches this wound-field
    /// machine at constant field excitation `field_current_a`.
    #[must_use]
    pub fn equivalent_pm_parameters(&self, field_current_a: f64) -> SynchronousMotorParameters {
        SynchronousMotorParameters {
            d_inductance_h: self.d_inductance_h,
            q_inductance_h: self.q_inductance_h,
            winding_resistance_ohm: self.stator_resistance_ohm,
            pm_flux_linkage_wb: self.mutual_df_inductance_h * field_current_a,
            pole_pairs: self.pole_pairs,
            rotor_inertia_kg_m2: self.rotor_inertia_kg_m2,
            stator_inertia_kg_m2: self.stator_inertia_kg_m2,
            bearing_drag_nm_s_per_rad: self.bearing_drag_nm_s_per_rad,
        }
    }
}

/// Instantaneous physical observables of a wound-field synchronous machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WoundFieldOperatingPoint {
    /// Power-invariant stator alpha/beta currents [A].
    pub current_alpha_beta_a: [f64; 2],
    /// Power-invariant stator d/q currents [A].
    pub current_dq_a: [f64; 2],
    /// Balanced three-phase a,b,c stator currents [A].
    pub phase_current_a: [f64; 3],
    /// Rotor field-winding current `i_f` [A].
    pub field_current_a: f64,
    /// Power-invariant stator d/q flux linkages [Wb].
    pub flux_dq_wb: [f64; 2],
    /// Rotor field-winding flux linkage `lambda_f` [Wb].
    pub field_flux_wb: f64,
    /// Equivalent field-induced d-axis flux `M_df * i_f` [Wb].
    pub field_excitation_flux_wb: f64,
    /// Absolute `[rotor, stator]` angular speeds [rad/s].
    pub shaft_speed_rad_s: [f64; 2],
    /// Electromagnetic torque ON the rotor [N·m] (stator receives its negative).
    pub electromagnetic_torque_nm: f64,
    /// Speed-voltage terms `[-omega_e * lambda_q, omega_e * lambda_d]` [V].
    pub speed_voltage_dq_v: [f64; 2],
}

/// One accepted discrete-gradient step of a wound-field synchronous machine.
#[derive(Clone, Debug)]
pub struct WoundFieldStep {
    /// Underlying native port-Hamiltonian step record and energy balance.
    pub native: PreparedStepRecord,
    /// Signed electrical work entering `[alpha, beta]` stator ports [J].
    pub stator_electrical_work_j: [f64; 2],
    /// Signed electrical work entering the rotor field-winding port [J].
    pub field_electrical_work_j: f64,
    /// Signed external mechanical work entering `[rotor, stator]` shafts [J].
    pub shaft_work_j: [f64; 2],
    /// Stator copper Joule heat `dt * R_s * (i_alpha^2 + i_beta^2)` [J].
    pub stator_copper_heat_j: f64,
    /// Rotor field-winding Joule heat `dt * R_f * i_f^2` [J].
    pub field_copper_heat_j: f64,
    /// Bearing viscous drag heat `dt * b * (omega_r - omega_s)^2` [J].
    pub bearing_heat_j: f64,
    /// Discrete electromagnetic angular impulse ON the rotor [N·m·s].
    pub electromagnetic_angular_impulse_nm_s: f64,
    /// Discrete bearing drag angular impulse ON the rotor [N·m·s].
    pub bearing_angular_impulse_nm_s: f64,
    /// Absolute `[rotor, stator]` shaft angle increments [rad].
    pub shaft_angle_increment_rad: [f64; 2],
}

fn invalid(what: &'static str) -> PhsError {
    PhsError::Dimension { what }
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), PreparedStepError> {
    if cancelled() {
        Err(PreparedStepError::Cancelled)
    } else {
        Ok(())
    }
}

fn complete(values: &[f64]) -> bool {
    values.len() == 6 && values.iter().all(|v| v.is_finite())
}

fn to_dq(sine: f64, cosine: f64, value: [f64; 2]) -> [f64; 2] {
    [
        cosine * value[0] + sine * value[1],
        -sine * value[0] + cosine * value[1],
    ]
}

fn to_ab(sine: f64, cosine: f64, value: [f64; 2]) -> [f64; 2] {
    [
        cosine * value[0] - sine * value[1],
        sine * value[0] + cosine * value[1],
    ]
}

#[derive(Clone, Copy)]
struct WoundFieldStorage {
    parameters: WoundFieldParameters,
    gamma_dd: f64,
    gamma_df: f64,
    gamma_ff: f64,
    gamma_q: f64,
    inv_jr: f64,
    inv_js: f64,
    pole_pairs: f64,
}

struct Pair6 {
    sine: f64,
    cosine: f64,
    half_angle: f64,
    sine_half: f64,
    cosine_half: f64,
    sinc_half: f64,
    mean: [f64; 2],
    delta: [f64; 2],
    mean_f: f64,
    delta_f: f64,
    mean_reluctivity: [f64; 2],
}

impl WoundFieldStorage {
    fn new(p: WoundFieldParameters) -> Result<Self, PhsError> {
        let pos_scalars = [
            p.d_inductance_h,
            p.q_inductance_h,
            p.field_inductance_h,
            p.rotor_inertia_kg_m2,
            p.stator_inertia_kg_m2,
        ];
        if pos_scalars.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || !p.mutual_df_inductance_h.is_finite()
            || p.pole_pairs == 0
        {
            return Err(invalid(
                "wound-field machine requires positive finite Ld/Lq/Lf/inertias, finite M_df, and pole_pairs >= 1",
            ));
        }
        let det_df =
            p.d_inductance_h * p.field_inductance_h - p.mutual_df_inductance_h * p.mutual_df_inductance_h;
        if !det_df.is_finite() || det_df <= 0.0 {
            return Err(invalid(
                "wound-field coupled (d, f) inductance matrix must be strictly positive definite (Ld*Lf > M_df^2)",
            ));
        }
        let gamma_dd = p.field_inductance_h / det_df;
        let gamma_df = -p.mutual_df_inductance_h / det_df;
        let gamma_ff = p.d_inductance_h / det_df;
        let gamma_q = 1.0 / p.q_inductance_h;
        let inv_jr = 1.0 / p.rotor_inertia_kg_m2;
        let inv_js = 1.0 / p.stator_inertia_kg_m2;
        if [gamma_dd, gamma_df, gamma_ff, gamma_q, inv_jr, inv_js]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "wound-field inverse inductance or inertia coefficients overflowed",
            ));
        }
        Ok(Self {
            parameters: p,
            gamma_dd,
            gamma_df,
            gamma_ff,
            gamma_q,
            inv_jr,
            inv_js,
            pole_pairs: f64::from(p.pole_pairs),
        })
    }

    fn pair(&self, a: &[f64], b: &[f64]) -> Option<Pair6> {
        if !complete(a) || !complete(b) {
            return None;
        }
        let middle_angle = self.pole_pairs * f64::midpoint(a[3], b[3]);
        let half_angle = (0.5 * self.pole_pairs) * (b[3] - a[3]);
        let (sine, cosine) = det::sin_cos(middle_angle);
        let (sine_half, cosine_half) = det::sin_cos(half_angle);
        let mean = to_dq(
            sine,
            cosine,
            [f64::midpoint(a[0], b[0]), f64::midpoint(a[1], b[1])],
        );
        let delta = to_dq(sine, cosine, [b[0] - a[0], b[1] - a[1]]);
        let mean_f = f64::midpoint(a[2], b[2]);
        let delta_f = b[2] - a[2];
        let sinc_half = if half_angle == 0.0 {
            1.0
        } else {
            sine_half / half_angle
        };
        let cc = cosine_half * cosine_half;
        let ss = sine_half * sine_half;
        let mean_reluctivity = [
            self.gamma_dd * cc + self.gamma_q * ss,
            self.gamma_dd * ss + self.gamma_q * cc,
        ];
        if [
            middle_angle,
            half_angle,
            sine,
            cosine,
            sine_half,
            cosine_half,
            sinc_half,
            mean_f,
            delta_f,
        ]
        .iter()
        .chain(&mean)
        .chain(&delta)
        .chain(&mean_reluctivity)
        .any(|v| !v.is_finite())
        {
            return None;
        }
        Some(Pair6 {
            sine,
            cosine,
            half_angle,
            sine_half,
            cosine_half,
            sinc_half,
            mean,
            delta,
            mean_f,
            delta_f,
            mean_reluctivity,
        })
    }

    fn magnetic_effort(&self, pair: &Pair6) -> ([f64; 2], f64, f64) {
        let dq = [
            pair.mean_reluctivity[0] * pair.mean[0]
                + self.gamma_df * pair.mean_f * pair.cosine_half,
            pair.mean_reluctivity[1] * pair.mean[1],
        ];
        let eff_f = self.gamma_df
            * (pair.cosine_half * pair.mean[0] + 0.5 * pair.sine_half * pair.delta[1])
            + self.gamma_ff * pair.mean_f;
        let product_mean = pair.mean[0] * pair.mean[1] + 0.25 * pair.delta[0] * pair.delta[1];
        let angle = self.pole_pairs
            * pair.sinc_half
            * ((self.gamma_dd - self.gamma_q) * pair.cosine_half * product_mean
                + self.gamma_df * pair.mean_f * pair.mean[1]);
        (dq, eff_f, angle)
    }

    fn energy_change(&self, a: &[f64], b: &[f64], pair: &Pair6) -> Dd {
        let mean_d = pair.cosine_half * pair.mean[0] + 0.5 * pair.sine_half * pair.delta[1];
        let mean_q = pair.cosine_half * pair.mean[1] - 0.5 * pair.sine_half * pair.delta[0];
        let delta_d = pair.cosine_half * pair.delta[0] + 2.0 * pair.sine_half * pair.mean[1];
        let delta_q = pair.cosine_half * pair.delta[1] - 2.0 * pair.sine_half * pair.mean[0];

        let mut change = Dd::from_f64(self.gamma_dd) * Dd::from_f64(mean_d) * Dd::from_f64(delta_d)
            + Dd::from_f64(self.gamma_q) * Dd::from_f64(mean_q) * Dd::from_f64(delta_q)
            + Dd::from_f64(self.gamma_df)
                * (Dd::from_f64(pair.mean_f) * Dd::from_f64(delta_d)
                    + Dd::from_f64(mean_d) * Dd::from_f64(pair.delta_f))
            + Dd::from_f64(self.gamma_ff)
                * Dd::from_f64(pair.mean_f)
                * Dd::from_f64(pair.delta_f);

        let mean_pr = Dd::from_f64(0.5 * a[4]) + Dd::from_f64(0.5 * b[4]);
        let mean_ps = Dd::from_f64(0.5 * a[5]) + Dd::from_f64(0.5 * b[5]);
        change = change
            + Dd::from_f64(self.inv_jr) * mean_pr * Dd::from_f64(b[4] - a[4])
            + Dd::from_f64(self.inv_js) * mean_ps * Dd::from_f64(b[5] - a[5]);
        change
    }
}

impl Storage for WoundFieldStorage {
    fn shared_clone(&self) -> Option<Box<dyn Storage>> {
        Some(Box::new(*self))
    }
    fn discrete_gradient_rule(&self) -> Option<&dyn ConstitutiveDiscreteGradient> {
        Some(self)
    }
    fn continuous_tangent(&self) -> Option<&dyn ContinuousStorageTangent> {
        Some(self)
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        if !complete(x) {
            return f64::NAN;
        }
        let (s, c) = det::sin_cos(self.pole_pairs * x[3]);
        let flux = to_dq(s, c, [x[0], x[1]]);
        let lam_d = flux[0];
        let lam_q = flux[1];
        let lam_f = x[2];
        0.5 * (self.gamma_dd * lam_d * lam_d
            + 2.0 * self.gamma_df * lam_d * lam_f
            + self.gamma_ff * lam_f * lam_f
            + self.gamma_q * lam_q * lam_q
            + self.inv_jr * x[4] * x[4]
            + self.inv_js * x[5] * x[5])
    }

    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        self.evaluate(x, x, x, out);
    }

    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        let Some(pair) = self.pair(a, b) else {
            return Some(f64::NAN);
        };
        let mut gradient = [0.0; 6];
        self.gradient(mid, &mut gradient);
        let mut remainder = self.energy_change(a, b, &pair);
        for i in 0..6 {
            remainder = remainder - Dd::from_f64(gradient[i]) * Dd::from_f64(b[i] - a[i]);
        }
        Some(remainder.to_f64())
    }
}

impl ConstitutiveDiscreteGradient for WoundFieldStorage {
    fn evaluate(&self, a: &[f64], b: &[f64], _mid: &[f64], out: &mut [f64]) {
        out.fill(f64::NAN);
        if out.len() != 6 {
            return;
        }
        let Some(pair) = self.pair(a, b) else {
            return;
        };
        let (dq, eff_f, angle) = self.magnetic_effort(&pair);
        out[..2].copy_from_slice(&to_ab(pair.sine, pair.cosine, dq));
        out[2] = eff_f;
        out[3] = angle;
        out[4] = f64::midpoint(a[4], b[4]) * self.inv_jr;
        out[5] = f64::midpoint(a[5], b[5]) * self.inv_js;
    }

    fn end_jacobian_action(
        &self,
        a: &[f64],
        b: &[f64],
        direction: &[f64],
        out: &mut [f64],
    ) -> bool {
        if !complete(direction) || out.len() != 6 {
            return false;
        }
        let Some(pair) = self.pair(a, b) else {
            return false;
        };
        let dangle = (0.5 * self.pole_pairs) * direction[3];
        let flux_dir = to_dq(pair.sine, pair.cosine, [direction[0], direction[1]]);
        let dmean = [
            0.5 * flux_dir[0] + dangle * pair.mean[1],
            0.5 * flux_dir[1] - dangle * pair.mean[0],
        ];
        let ddelta = [
            flux_dir[0] + dangle * pair.delta[1],
            flux_dir[1] - dangle * pair.delta[0],
        ];
        let dmean_f = 0.5 * direction[2];
        let dreluctivity =
            2.0 * (self.gamma_q - self.gamma_dd) * pair.cosine_half * pair.sine_half * dangle;
        let (dq, _, _) = self.magnetic_effort(&pair);
        let ddq = [
            pair.mean_reluctivity[0] * dmean[0]
                + dreluctivity * pair.mean[0]
                + self.gamma_df * (dmean_f * pair.cosine_half - pair.mean_f * pair.sine_half * dangle)
                - dq[1] * dangle,
            pair.mean_reluctivity[1] * dmean[1] - dreluctivity * pair.mean[1] + dq[0] * dangle,
        ];
        out[..2].copy_from_slice(&to_ab(pair.sine, pair.cosine, ddq));
        out[2] = self.gamma_df
            * (pair.cosine_half * dmean[0] - pair.sine_half * dangle * pair.mean[0]
                + 0.5 * (pair.sine_half * ddelta[1] + pair.cosine_half * dangle * pair.delta[1]))
            + self.gamma_ff * dmean_f;

        let product = pair.mean[0] * pair.mean[1] + 0.25 * pair.delta[0] * pair.delta[1];
        let dproduct = dmean[0] * pair.mean[1]
            + pair.mean[0] * dmean[1]
            + 0.25 * (ddelta[0] * pair.delta[1] + pair.delta[0] * ddelta[1]);
        let inv_diff = self.gamma_dd - self.gamma_q;
        let angular =
            inv_diff * pair.cosine_half * product + self.gamma_df * pair.mean_f * pair.mean[1];
        let dangular = inv_diff
            * (pair.cosine_half * dproduct - pair.sine_half * dangle * product)
            + self.gamma_df * (dmean_f * pair.mean[1] + pair.mean_f * dmean[1]);
        let sinc_deriv = if pair.half_angle.abs() < 0.01 {
            let sq = pair.half_angle * pair.half_angle;
            pair.half_angle
                * (-1.0 / 3.0 + sq * (1.0 / 30.0 + sq * (-1.0 / 840.0 + sq / 45360.0)))
        } else {
            (pair.cosine_half - pair.sinc_half) / pair.half_angle
        };
        out[3] = self.pole_pairs * (sinc_deriv * dangle * angular + pair.sinc_half * dangular);
        out[4] = 0.5 * self.inv_jr * direction[4];
        out[5] = 0.5 * self.inv_js * direction[5];
        out.iter().all(|v| v.is_finite())
    }
}

impl ContinuousStorageTangent for WoundFieldStorage {
    fn apply(&self, state: &[f64], direction: &[f64], out: &mut [f64]) -> bool {
        if !self.end_jacobian_action(state, state, direction, out) {
            return false;
        }
        for v in out.iter_mut() {
            *v *= 2.0;
        }
        out.iter().all(|v| v.is_finite())
    }
}

/// Six-state nonlinear port-Hamiltonian wound-field synchronous machine.
pub struct WoundFieldSynchronousMotor {
    parameters: WoundFieldParameters,
    storage: WoundFieldStorage,
    system: PortHamiltonian,
}

impl WoundFieldSynchronousMotor {
    /// Construct and validate the six-state port-Hamiltonian wound-field machine.
    ///
    /// # Errors
    /// [`PhsError::Dimension`] if inductances are non-PD (`L_d * L_f <= M_df^2`),
    /// inertias/pole pairs are non-positive, or resistances/drag are negative.
    pub fn new(parameters: WoundFieldParameters) -> Result<Self, PhsError> {
        let storage = WoundFieldStorage::new(parameters)?;
        let rs = parameters.stator_resistance_ohm;
        let rf = parameters.field_resistance_ohm;
        let b = parameters.bearing_drag_nm_s_per_rad;
        if [rs, rf, b].iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(invalid(
                "wound-field stator resistance, field resistance, and bearing drag must be finite and >= 0",
            ));
        }

        // Skew-symmetric J (6x6): theta_dot = omega_r - omega_s, p_r_dot = tau_em, p_s_dot = -tau_em.
        let mut j = vec![0.0; 36];
        j[3 * 6 + 4] = 1.0;
        j[3 * 6 + 5] = -1.0;
        j[4 * 6 + 3] = -1.0;
        j[5 * 6 + 3] = 1.0;

        // Symmetric PSD R (6x6): stator copper, field copper, and rotor-stator bearing drag.
        let mut resistance = vec![0.0; 36];
        resistance[0] = rs;
        resistance[7] = rs;
        resistance[14] = rf;
        resistance[28] = b;
        resistance[29] = -b;
        resistance[34] = -b;
        resistance[35] = b;

        let s_rs = det::sqrt(rs);
        let s_rf = det::sqrt(rf);
        let s_b = det::sqrt(b);
        let witness = ResistanceWitness::try_from_source_rows(
            6,
            resistance.clone(),
            vec![
                s_rs, 0.0, 0.0, 0.0, 0.0, 0.0, // stator alpha copper
                0.0, s_rs, 0.0, 0.0, 0.0, 0.0, // stator beta copper
                0.0, 0.0, s_rf, 0.0, 0.0, 0.0, // rotor field copper
                0.0, 0.0, 0.0, 0.0, s_b, -s_b, // relative shaft bearing drag
            ],
        )?;

        // Input port matrix G (6x5): [v_alpha, v_beta, v_f, tau_r, tau_s].
        let mut g = vec![0.0; 30];
        g[0] = 1.0;
        g[6] = 1.0;
        g[12] = 1.0;
        g[23] = 1.0;
        g[29] = 1.0;

        let system = PortHamiltonian::new(6, 5, j, resistance, g, Box::new(storage))?
            .with_resistance_witness(witness)?;
        Ok(Self {
            parameters,
            storage,
            system,
        })
    }

    /// Frozen machine parameters.
    #[must_use]
    pub const fn parameters(&self) -> WoundFieldParameters {
        self.parameters
    }

    /// Underlying six-state port-Hamiltonian system.
    #[must_use]
    pub fn system(&self) -> &PortHamiltonian {
        &self.system
    }

    /// Consume into the underlying port-Hamiltonian system for generic interconnection.
    #[must_use]
    pub fn into_system(self) -> PortHamiltonian {
        self.system
    }

    /// Initialize state `[lambda_alpha, lambda_beta, lambda_f, theta, p_r, p_s]`
    /// from power-invariant stator d/q currents, field current, relative mechanical
    /// angle, and `[rotor, stator]` speeds.
    ///
    /// # Errors
    /// [`PhsError::Dimension`] if any input or computed flux/energy is non-finite.
    pub fn state(
        &self,
        current_dq_a: [f64; 2],
        field_current_a: f64,
        relative_angle_rad: f64,
        shaft_speed_rad_s: [f64; 2],
    ) -> Result<[f64; 6], PhsError> {
        let p = self.parameters;
        let (s, c) = det::sin_cos(f64::from(p.pole_pairs) * relative_angle_rad);
        let lam_d = p.d_inductance_h * current_dq_a[0] + p.mutual_df_inductance_h * field_current_a;
        let lam_q = p.q_inductance_h * current_dq_a[1];
        let lam_f =
            p.mutual_df_inductance_h * current_dq_a[0] + p.field_inductance_h * field_current_a;
        let lam_ab = to_ab(s, c, [lam_d, lam_q]);
        let state = [
            lam_ab[0],
            lam_ab[1],
            lam_f,
            relative_angle_rad,
            p.rotor_inertia_kg_m2 * shaft_speed_rad_s[0],
            p.stator_inertia_kg_m2 * shaft_speed_rad_s[1],
        ];
        if current_dq_a
            .iter()
            .chain(&[field_current_a, relative_angle_rad])
            .chain(&shaft_speed_rad_s)
            .chain(&state)
            .any(|v| !v.is_finite())
            || !self.system.hamiltonian(&state).is_finite()
        {
            return Err(invalid(
                "wound-field initial current, angle, momentum or energy is unrepresentable",
            ));
        }
        Ok(state)
    }

    /// Evaluate exact instantaneous currents, fluxes, torque, and speed voltage at `state`.
    ///
    /// # Errors
    /// [`PhsError::Dimension`] on non-finite state or overflow.
    pub fn operating_point(&self, state: &[f64; 6]) -> Result<WoundFieldOperatingPoint, PhsError> {
        if !complete(state) {
            return Err(invalid("wound-field state contains non-finite value"));
        }
        let p = self.parameters;
        let st = &self.storage;
        let (s, c) = det::sin_cos(f64::from(p.pole_pairs) * state[3]);
        let flux_dq_wb = to_dq(s, c, [state[0], state[1]]);
        let field_flux_wb = state[2];
        let i_d = st.gamma_dd * flux_dq_wb[0] + st.gamma_df * field_flux_wb;
        let i_q = st.gamma_q * flux_dq_wb[1];
        let field_current_a = st.gamma_df * flux_dq_wb[0] + st.gamma_ff * field_flux_wb;
        let current_dq_a = [i_d, i_q];
        let current_alpha_beta_a = to_ab(s, c, current_dq_a);
        let phase_a = det::sqrt(2.0 / 3.0) * current_alpha_beta_a[0];
        let quad = det::sqrt(0.5) * current_alpha_beta_a[1];
        let phase_current_a = [phase_a, -0.5 * phase_a + quad, -0.5 * phase_a - quad];
        let shaft_speed_rad_s = [state[4] * st.inv_jr, state[5] * st.inv_js];
        let omega_e = f64::from(p.pole_pairs) * (shaft_speed_rad_s[0] - shaft_speed_rad_s[1]);
        let electromagnetic_torque_nm =
            f64::from(p.pole_pairs) * (flux_dq_wb[0] * i_q - flux_dq_wb[1] * i_d);
        let speed_voltage_dq_v = [-omega_e * flux_dq_wb[1], omega_e * flux_dq_wb[0]];
        let field_excitation_flux_wb = p.mutual_df_inductance_h * field_current_a;
        if current_alpha_beta_a
            .iter()
            .chain(&current_dq_a)
            .chain(&phase_current_a)
            .chain(&flux_dq_wb)
            .chain(&shaft_speed_rad_s)
            .chain(&speed_voltage_dq_v)
            .chain(&[
                field_current_a,
                field_flux_wb,
                field_excitation_flux_wb,
                electromagnetic_torque_nm,
            ])
            .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "wound-field operating point is unrepresentable",
            ));
        }
        Ok(WoundFieldOperatingPoint {
            current_alpha_beta_a,
            current_dq_a,
            phase_current_a,
            field_current_a,
            flux_dq_wb,
            field_flux_wb,
            field_excitation_flux_wb,
            shaft_speed_rad_s,
            electromagnetic_torque_nm,
            speed_voltage_dq_v,
        })
    }

    /// Rotate power-invariant d/q stator voltages into the stator alpha/beta frame.
    ///
    /// # Errors
    /// [`PhsError::Dimension`] if inputs or outputs are non-finite.
    pub fn voltage_from_dq(
        &self,
        relative_angle_rad: f64,
        voltage_dq_v: [f64; 2],
    ) -> Result<[f64; 2], PhsError> {
        let (s, c) = det::sin_cos(f64::from(self.parameters.pole_pairs) * relative_angle_rad);
        let v_ab = to_ab(s, c, voltage_dq_v);
        if !relative_angle_rad.is_finite()
            || voltage_dq_v.iter().chain(&v_ab).any(|v| !v.is_finite())
        {
            return Err(invalid(
                "wound-field d/q voltage transform is unrepresentable",
            ));
        }
        Ok(v_ab)
    }

    /// Allocate native six-state discrete-gradient Newton scratch once.
    ///
    /// # Errors
    /// Propagates workspace or cancellation errors.
    pub fn prepare_controlled(
        self,
        budget: SolveBudget,
        backtracking_halvings: u8,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedWoundFieldMotor, PreparedStepError> {
        poll(&mut cancelled)?;
        let mut workspace = StepWorkspace::new(&self.system)?;
        workspace.set_solve_budget(budget)?;
        workspace.set_backtracking_limit(backtracking_halvings)?;
        poll(&mut cancelled)?;
        Ok(PreparedWoundFieldMotor {
            model: self,
            workspace,
        })
    }
}

/// Reusable prepared six-state wound-field discrete-gradient stepper (zero warm allocs).
pub struct PreparedWoundFieldMotor {
    model: WoundFieldSynchronousMotor,
    workspace: StepWorkspace,
}

impl PreparedWoundFieldMotor {
    /// Underlying port-Hamiltonian system.
    #[must_use]
    pub fn system(&self) -> &PortHamiltonian {
        &self.model.system
    }

    /// Frozen machine parameters.
    #[must_use]
    pub const fn parameters(&self) -> WoundFieldParameters {
        self.model.parameters
    }

    /// Evaluate instantaneous operating point at `state`.
    ///
    /// # Errors
    /// Propagates [`WoundFieldSynchronousMotor::operating_point`].
    pub fn operating_point(&self, state: &[f64; 6]) -> Result<WoundFieldOperatingPoint, PhsError> {
        self.model.operating_point(state)
    }

    /// Advance all six states over `duration_s` with held port inputs
    /// `inputs = [v_alpha, v_beta, v_f, tau_rotor, tau_stator]`, returning
    /// work-conjugate discrete port outputs `[i_alpha, i_beta, i_f, omega_rotor, omega_stator]`.
    ///
    /// # Errors
    /// Propagates solver, validation, or cancellation errors without mutating `next`/`outputs`.
    pub fn step_controlled(
        &mut self,
        initial: &[f64; 6],
        inputs: &[f64; 5],
        duration_s: f64,
        next: &mut [f64; 6],
        outputs: &mut [f64; 5],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<WoundFieldStep, PreparedStepError> {
        poll(&mut cancelled)?;
        let (mut candidate, mut effort_ports) = ([0.0; 6], [0.0; 5]);
        let native = self.workspace.step_into_controlled(
            &self.model.system,
            initial,
            inputs,
            duration_s,
            &mut candidate,
            &mut effort_ports,
            &mut cancelled,
        )?;
        let effort = self
            .workspace
            .last_step_discrete_effort()
            .ok_or_else(|| invalid("wound-field accepted constitutive effort is unavailable"))?;
        let p = self.model.parameters;
        let stator_electrical_work_j = [
            duration_s * effort_ports[0] * inputs[0],
            duration_s * effort_ports[1] * inputs[1],
        ];
        let field_electrical_work_j = duration_s * effort_ports[2] * inputs[2];
        let shaft_angle_increment_rad =
            [duration_s * effort_ports[3], duration_s * effort_ports[4]];
        let shaft_work_j = [
            shaft_angle_increment_rad[0] * inputs[3],
            shaft_angle_increment_rad[1] * inputs[4],
        ];
        let relative_speed = effort[4] - effort[5];
        let stator_copper_heat_j = duration_s
            * p.stator_resistance_ohm
            * (effort[0] * effort[0] + effort[1] * effort[1]);
        let field_copper_heat_j = duration_s * p.field_resistance_ohm * effort[2] * effort[2];
        let bearing_heat_j =
            duration_s * p.bearing_drag_nm_s_per_rad * relative_speed * relative_speed;
        let electromagnetic_angular_impulse_nm_s = -duration_s * effort[3];
        let bearing_angular_impulse_nm_s =
            -duration_s * p.bearing_drag_nm_s_per_rad * relative_speed;
        if stator_electrical_work_j
            .iter()
            .chain(&shaft_work_j)
            .chain(&shaft_angle_increment_rad)
            .chain(&[
                field_electrical_work_j,
                stator_copper_heat_j,
                field_copper_heat_j,
                bearing_heat_j,
                electromagnetic_angular_impulse_nm_s,
                bearing_angular_impulse_nm_s,
            ])
            .any(|v| !v.is_finite())
        {
            return Err(
                invalid("wound-field work, heat, or angular impulse is unrepresentable").into(),
            );
        }
        poll(&mut cancelled)?;
        next.copy_from_slice(&candidate);
        outputs.copy_from_slice(&effort_ports);
        Ok(WoundFieldStep {
            native,
            stator_electrical_work_j,
            field_electrical_work_j,
            shaft_work_j,
            stator_copper_heat_j,
            field_copper_heat_j,
            bearing_heat_j,
            electromagnetic_angular_impulse_nm_s,
            bearing_angular_impulse_nm_s,
            shaft_angle_increment_rad,
        })
    }
}
