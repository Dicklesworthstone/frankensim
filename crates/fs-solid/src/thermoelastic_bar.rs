//! Discrete-gradient 1-D thermo-elasto-plastic bar (`ThermoelasticPlasticBar`)
//! behind the frozen `fs-ports::Component` v1 contract (bead
//! `frankensim-rc-1109-root-3gc12.9.5`).
//!
//! # Exact Coleman--Noll thermodynamics
//!
//! With bar length `L`, area `A`, volume `V = A L`, Young's modulus `E`,
//! thermal expansion coefficient `alpha >= 0`, reference temperature `T_0 > 0`,
//! volumetric constant-strain heat capacity `c_V > 0`, yield stress `sigma_y > 0`,
//! and linear isotropic hardening modulus `H >= 0`, the Helmholtz free energy is:
//!
//! ```text
//! Psi(eps, eps_p, gamma_p, T) = V * [
//!     0.5 * E * (eps - eps_p)^2
//!     - E * alpha * (T - T_0) * (eps - eps_p)
//!     + 0.5 * H * gamma_p^2
//!     + c_V * ((T - T_0) - T * ln(T / T_0))
//! ]
//! ```
//!
//! From exact partial derivatives:
//! - Stress: `sigma = E * (eps - eps_p) - E * alpha * (T - T_0)`
//! - Entropy: `S = V * [E * alpha * (eps - eps_p) + c_V * ln(T / T_0)]`
//! - Internal energy: `U = Psi + T * S = V * [0.5 * E * eps_e^2 + E * alpha * T_0 * eps_e + 0.5 * H * gamma_p^2 + c_V * (T - T_0)]`
//!
//! Returning the logarithmic mean temperature `T_m = logmean(T_old, T_new)` on
//! the `heat` port and the work-conjugate mean stress on mechanical ports `a`
//! and `b` satisfies BOTH the first law (`U_1 - U_0 == W_mech + dt * Q_in`)
//! AND the second law (`S_1 - S_0 == dt * Q_in / T_m + V * D_p / T_m`, with
//! `D_p >= 0` vanishing identically on elastic steps) to floating-point
//! precision, while recovering exact closed-form free thermal expansion
//! (`dL = alpha * L * dT`), clamped thermal stress (`sigma = -E * alpha * dT`),
//! reversible Gough--Joule adiabatic heating/cooling, and irreversible
//! J2 plastic self-heating. Warm `propose` allocates zero heap bytes.

use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{Class, Component, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

/// Codec/identity magic tag for [`ThermoelasticPlasticBar`].
const BAR_CODEC_TAG: u64 = 0x4653_5445_5042_0001;

/// Refusal from constructing or stepping [`ThermoelasticPlasticBar`].
#[derive(Debug, Clone, PartialEq)]
pub enum ThermoelasticBarError {
    /// Invalid material/geometry parameter or port input.
    Invalid(&'static str),
    /// Implicit scalar thermal-plastic step failed to converge or left positive Kelvin domain.
    NonConverged,
    /// Step cancelled via `Cx`.
    Cancelled,
}

impl fmt::Display for ThermoelasticBarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) => write!(f, "thermoelastic bar invalid: {msg}"),
            Self::NonConverged => write!(f, "thermoelastic bar thermal-plastic solve did not converge"),
            Self::Cancelled => write!(f, "thermoelastic bar cancelled"),
        }
    }
}

impl std::error::Error for ThermoelasticBarError {}

fn check_pos(val: f64, msg: &'static str) -> Result<f64, ThermoelasticBarError> {
    if val.is_finite() && val > 0.0 {
        Ok(val)
    } else {
        Err(ThermoelasticBarError::Invalid(msg))
    }
}

fn check_nonneg(val: f64, msg: &'static str) -> Result<f64, ThermoelasticBarError> {
    if val.is_finite() && val >= 0.0 {
        Ok(val)
    } else {
        Err(ThermoelasticBarError::Invalid(msg))
    }
}

/// Stable logarithmic mean `(b - a) / ln(b / a)` for positive `a, b`.
fn log_mean(a: f64, b: f64) -> f64 {
    let diff = b - a;
    if diff == 0.0 {
        return a;
    }
    let ratio_m1 = diff / a;
    if ratio_m1.abs() <= 1.0e-3 {
        diff / ratio_m1.ln_1p()
    } else {
        diff / (b / a).ln()
    }
}

/// Accepted Markov state of a [`ThermoelasticPlasticBar`] (`Copy`, zero-alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermoelasticBarState {
    /// Total engineering axial strain `Delta L / L` [dimensionless].
    pub strain: f64,
    /// Accumulated plastic axial strain `eps_p` [dimensionless].
    pub plastic_strain: f64,
    /// Accumulated equivalent plastic strain `gamma_p >= 0` (isotropic hardening state).
    pub equivalent_plastic_strain: f64,
    /// Absolute bar temperature `T` [K].
    pub temperature_k: f64,
}

impl ThermoelasticBarState {
    /// Stress-free undeformed state at `temperature_k`.
    #[must_use]
    pub const fn stress_free(temperature_k: f64) -> Self {
        Self {
            strain: 0.0,
            plastic_strain: 0.0,
            equivalent_plastic_strain: 0.0,
            temperature_k,
        }
    }
}

/// Discrete-gradient 1-D thermo-elasto-plastic bar [`Component`] v1.
///
/// Ports in order:
/// 0. `a` (`MechanicalForceVelocity`, `FlowIn`, width 1): axial end `a` (extension `+v_a - v_b`)
/// 1. `b` (`MechanicalForceVelocity`, `FlowIn`, width 1): axial end `b`
/// 2. `heat` (`Heat`, `FlowIn`, width 1): receives external heat rate `Q_in [W]`,
///    returns logarithmic mean temperature `T_m [K]`
/// 3. `diagnostics` (`SignalOut`, width 3): publishes accepted `[stress_pa, strain, plastic_strain]`
#[derive(Debug, Clone)]
pub struct ThermoelasticPlasticBar {
    length_m: f64,
    area_m2: f64,
    young_modulus_pa: f64,
    thermal_expansion_per_k: f64,
    reference_temperature_k: f64,
    volumetric_heat_capacity_j_m3_k: f64,
    yield_stress_pa: f64,
    hardening_modulus_pa: f64,
    ports: [PortSpec; 4],
}

impl ThermoelasticPlasticBar {
    /// Construct a validated 1-D thermo-elasto-plastic bar.
    ///
    /// # Errors
    /// Refuses nonpositive length, area, modulus, reference temperature, heat
    /// capacity, or yield stress, or negative thermal expansion / hardening.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        length_m: f64,
        area_m2: f64,
        young_modulus_pa: f64,
        thermal_expansion_per_k: f64,
        reference_temperature_k: f64,
        volumetric_heat_capacity_j_m3_k: f64,
        yield_stress_pa: f64,
        hardening_modulus_pa: f64,
    ) -> Result<Self, ThermoelasticBarError> {
        check_pos(length_m, "length_m")?;
        check_pos(area_m2, "area_m2")?;
        check_pos(young_modulus_pa, "young_modulus_pa")?;
        check_nonneg(thermal_expansion_per_k, "thermal_expansion_per_k")?;
        check_pos(reference_temperature_k, "reference_temperature_k")?;
        check_pos(
            volumetric_heat_capacity_j_m3_k,
            "volumetric_heat_capacity_j_m3_k",
        )?;
        check_pos(yield_stress_pa, "yield_stress_pa")?;
        check_nonneg(hardening_modulus_pa, "hardening_modulus_pa")?;
        let mk_mech = |name: &'static str| {
            PortSpec::power(
                StableId::new(name).expect("static port id"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(|_| ThermoelasticBarError::Invalid("invalid mechanical port"))
        };
        let heat = PortSpec::heat(
            StableId::new("heat").expect("static port id heat"),
            PortRole::FlowIn,
        )
        .map_err(|_| ThermoelasticBarError::Invalid("invalid heat port"))?;
        let diag = PortSpec::signal_out(
            StableId::new("diagnostics").expect("static port id diagnostics"),
            NonZeroUsize::new(3).expect("width 3"),
        );
        Ok(Self {
            length_m,
            area_m2,
            young_modulus_pa,
            thermal_expansion_per_k,
            reference_temperature_k,
            volumetric_heat_capacity_j_m3_k,
            yield_stress_pa,
            hardening_modulus_pa,
            ports: [mk_mech("a")?, mk_mech("b")?, heat, diag],
        })
    }

    /// Bar volume `V = A * L` [m^3].
    #[must_use]
    pub fn volume_m3(&self) -> f64 {
        self.area_m2 * self.length_m
    }

    /// Total constant-strain heat capacity `C_0 = V * c_V` [J/K].
    #[must_use]
    pub fn heat_capacity_j_k(&self) -> f64 {
        self.volume_m3() * self.volumetric_heat_capacity_j_m3_k
    }

    /// Instantaneous axial stress `sigma = E (eps - eps_p) - E alpha (T - T_0)` [Pa].
    #[must_use]
    pub fn stress_pa(&self, state: &ThermoelasticBarState) -> f64 {
        let eps_e = state.strain - state.plastic_strain;
        self.young_modulus_pa * eps_e
            - self.young_modulus_pa
                * self.thermal_expansion_per_k
                * (state.temperature_k - self.reference_temperature_k)
    }

    fn validate_state(&self, state: &ThermoelasticBarState) -> Result<(), ThermoelasticBarError> {
        if ![
            state.strain,
            state.plastic_strain,
            state.equivalent_plastic_strain,
            state.temperature_k,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(ThermoelasticBarError::Invalid("nonfinite bar state"));
        }
        if state.equivalent_plastic_strain < 0.0 || state.temperature_k <= 0.0 {
            return Err(ThermoelasticBarError::Invalid(
                "negative plastic strain or nonpositive temperature",
            ));
        }
        Ok(())
    }

    /// Closed-form 1-D J2 radial return at candidate strain `eps_1` and
    /// discrete-gradient logarithmic mean temperature `t_m`.
    ///
    /// Splitting the step into an elastic trial `(eps_e0 -> eps_e_tr)` followed
    /// by an isoconfigurational plastic return `(eps_e_tr -> eps_e1)` gives an
    /// unconditional positive discrete plastic dissipation
    /// `D_p = (sigma_y + 0.5 * (E + H) * d_gamma) * d_gamma >= 0` that closes
    /// BOTH the first law and the second law to machine precision for all
    /// inputs, including clamped thermal yielding (`d_len == 0`).
    ///
    /// Returns `(eps_p1, gamma_p1, sigma_1_m, d_eps_p, d_plastic_j_m3)`.
    fn radial_return(
        &self,
        old: &ThermoelasticBarState,
        eps_1: f64,
        t_m: f64,
    ) -> (f64, f64, f64, f64, f64) {
        let e = self.young_modulus_pa;
        let h = self.hardening_modulus_pa;
        let sigma_tr = e * (eps_1 - old.plastic_strain)
            - e * self.thermal_expansion_per_k * (t_m - self.reference_temperature_k);
        let radius = self.yield_stress_pa + h * old.equivalent_plastic_strain;
        let f = sigma_tr.abs() - radius;
        if f <= 0.0 {
            (
                old.plastic_strain,
                old.equivalent_plastic_strain,
                sigma_tr,
                0.0,
                0.0,
            )
        } else {
            let d_gamma = f / (e + h);
            let d_eps_p = sigma_tr.signum() * d_gamma;
            let eps_p1 = old.plastic_strain + d_eps_p;
            let gamma_p1 = old.equivalent_plastic_strain + d_gamma;
            let sigma_1_m = sigma_tr - e * d_eps_p;
            // Exact isoconfigurational discrete plastic dissipation:
            // [0.5 * (sigma_tr + sigma_1_m)] * d_eps_p - 0.5 * H * (gamma_1^2 - gamma_0^2)
            // = (sigma_y + 0.5 * (E + H) * d_gamma) * d_gamma > 0 identically.
            let d_p = (self.yield_stress_pa + 0.5 * (e + h) * d_gamma) * d_gamma;
            (eps_p1, gamma_p1, sigma_1_m, d_eps_p, d_p)
        }
    }
}

impl Component for ThermoelasticPlasticBar {
    type State = ThermoelasticBarState;
    type Error = ThermoelasticBarError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-solid::thermoelastic_bar::ThermoelasticPlasticBar",
        state_family: "thermoelastic-plastic-bar-1d-v1",
        schema_grammar: "strain f64; plastic_strain f64; equivalent_plastic_strain f64; temperature_k f64 [K]",
        codec_grammar: "five u64 words: codec tag, strain, plastic_strain, equivalent_plastic_strain, temperature_k",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &ThermoelasticBarState) -> Result<f64, ThermoelasticBarError> {
        self.validate_state(state)?;
        let eps_e = state.strain - state.plastic_strain;
        let u_dens = 0.5 * self.young_modulus_pa * eps_e * eps_e
            + self.young_modulus_pa
                * self.thermal_expansion_per_k
                * self.reference_temperature_k
                * eps_e
            + 0.5 * self.hardening_modulus_pa * state.equivalent_plastic_strain.powi(2)
            + self.volumetric_heat_capacity_j_m3_k
                * (state.temperature_k - self.reference_temperature_k);
        let u = self.volume_m3() * u_dens;
        if !u.is_finite() {
            return Err(ThermoelasticBarError::Invalid("stored energy overflowed"));
        }
        Ok(u)
    }

    fn stored_entropy_j_per_k(
        &self,
        state: &ThermoelasticBarState,
    ) -> Result<Option<f64>, ThermoelasticBarError> {
        self.validate_state(state)?;
        let eps_e = state.strain - state.plastic_strain;
        // Absolute 1 K entropy datum so S(T) carries the true thermal scale
        // c_0 * ln(T) while dS = S_1 - S_0 = V * [E * alpha * d_eps_e + c_V * ln(T_1 / T_0)]
        // is invariant to the datum.
        let s_dens = self.young_modulus_pa * self.thermal_expansion_per_k * eps_e
            + self.volumetric_heat_capacity_j_m3_k * state.temperature_k.ln();
        let s = self.volume_m3() * s_dens;
        if !s.is_finite() {
            return Err(ThermoelasticBarError::Invalid("stored entropy overflowed"));
        }
        Ok(Some(s))
    }

    fn propose(
        &self,
        old: &ThermoelasticBarState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ThermoelasticBarState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ThermoelasticBarError> {
        cx.checkpoint()
            .map_err(|_| ThermoelasticBarError::Cancelled)?;
        check_pos(dt_s, "dt_s")?;
        self.validate_state(old)?;
        let &[v_a, v_b, q_in] = inputs else {
            return Err(ThermoelasticBarError::Invalid(
                "ThermoelasticPlasticBar expects 3 inputs [v_a, v_b, q_in]",
            ));
        };
        if outputs.len() != 6 || ![v_a, v_b, q_in].iter().all(|v| v.is_finite()) {
            return Err(ThermoelasticBarError::Invalid(
                "invalid port inputs or outputs",
            ));
        }

        let vol = self.volume_m3();
        let c0 = self.heat_capacity_j_k();
        let e = self.young_modulus_pa;
        let alpha = self.thermal_expansion_per_k;
        let d_len = dt_s * (v_a - v_b);
        let d_eps = d_len / self.length_m;
        let eps_1 = old.strain + d_eps;
        if !d_len.is_finite() || !eps_1.is_finite() {
            return Err(ThermoelasticBarError::Invalid("strain update overflowed"));
        }
        let eps_e0 = old.strain - old.plastic_strain;

        // Solve scalar implicit thermal balance for T_1 > 0:
        // R(T_1) = C_0*(T_1 - T_old) - dt*Q_in + V*E*alpha*T_m*d_eps_e(T_m) - V*D_p(T_m) = 0
        let eval_residual = |t_1: f64| -> (f64, f64, f64, f64, f64, f64) {
            let t_m = log_mean(old.temperature_k, t_1);
            let (eps_p1, gamma_p1, sigma_1_m, d_eps_p, d_p) = self.radial_return(old, eps_1, t_m);
            let eps_e1 = eps_1 - eps_p1;
            let d_eps_e = eps_e1 - eps_e0;
            let r = c0 * (t_1 - old.temperature_k) - dt_s * q_in
                + vol * e * alpha * t_m * d_eps_e
                - vol * d_p;
            (r, eps_p1, gamma_p1, sigma_1_m, d_eps_p, d_p)
        };

        let mut t_1 = (old.temperature_k + dt_s * q_in / c0).max(1.0e-3 * old.temperature_k);
        let tol_abs = 64.0 * f64::EPSILON * (c0 * old.temperature_k + (dt_s * q_in).abs() + 1.0);
        let mut converged = false;
        let mut final_vals = (0.0, 0.0, 0.0, 0.0, 0.0);

        for _ in 0..48 {
            let (r, eps_p1, gamma_p1, sigma_1, d_eps_p, d_p) = eval_residual(t_1);
            final_vals = (eps_p1, gamma_p1, sigma_1, d_eps_p, d_p);
            let step_scale = c0 * (t_1 - old.temperature_k).abs()
                + (dt_s * q_in).abs()
                + vol * d_p
                + 1.0e-30;
            let tol = (32.0 * f64::EPSILON * step_scale).max(1.0e-15 * c0 * old.temperature_k);
            if r.abs() <= tol {
                converged = true;
                break;
            }
            let h_fd = (1.0e-7 * t_1).max(1.0e-10);
            let (r_p, ..) = eval_residual(t_1 + h_fd);
            let dr_dt = (r_p - r) / h_fd;
            if !dr_dt.is_finite() || dr_dt.abs() <= 1.0e-30 {
                return Err(ThermoelasticBarError::NonConverged);
            }
            let step = r / dr_dt;
            let t_next = t_1 - step;
            if !t_next.is_finite() || t_next <= 0.0 {
                t_1 *= 0.5;
            } else {
                t_1 = t_next;
            }
            if step.abs() <= 4.0 * f64::EPSILON * t_1.max(1.0) {
                let (r2, eps_p2, gamma_p2, sigma_2, d_eps_p2, d_p2) = eval_residual(t_1);
                final_vals = (eps_p2, gamma_p2, sigma_2, d_eps_p2, d_p2);
                if r2.abs() <= tol_abs {
                    converged = true;
                    break;
                }
            }
        }
        if !converged || !(t_1.is_finite() && t_1 > 0.0) {
            return Err(ThermoelasticBarError::NonConverged);
        }

        let (eps_p1, gamma_p1, _sigma_1_m, _d_eps_p, d_p) = final_vals;
        let t_m = log_mean(old.temperature_k, t_1);
        let eps_e_tr = eps_1 - old.plastic_strain;

        // Exact work-conjugate mean stress along the elastic-trial leg
        // (continuous at d_len == 0, closes the first law identically for both
        // elastic and plastic steps):
        // W = A * sigma_work * d_len = V * [0.5*E*(eps_e_tr + eps_e0) - E*alpha*(T_m - T_0)] * d_eps
        let sigma_work = 0.5 * e * (eps_e_tr + eps_e0)
            - e * alpha * (t_m - self.reference_temperature_k);
        let force_mean = self.area_m2 * sigma_work;

        let candidate = ThermoelasticBarState {
            strain: eps_1,
            plastic_strain: eps_p1,
            equivalent_plastic_strain: gamma_p1,
            temperature_k: t_1,
        };
        let u_old = self.stored_energy_j(old)?;
        let u_new = self.stored_energy_j(&candidate)?;
        let stored_change_j = u_new - u_old;
        let dissipated_j = vol * d_p;
        let entropy_generated_j_per_k = dissipated_j / t_m;

        if ![
            force_mean,
            t_m,
            stored_change_j,
            dissipated_j,
            entropy_generated_j_per_k,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return Err(ThermoelasticBarError::Invalid(
                "bar step quantities overflowed",
            ));
        }

        outputs[0] = force_mean;
        outputs[1] = -force_mean;
        outputs[2] = t_m;
        outputs[3] = self.stress_pa(&candidate);
        outputs[4] = candidate.strain;
        outputs[5] = candidate.plastic_strain;

        let scale = u_old.abs()
            + u_new.abs()
            + dt_s * force_mean.abs() * (v_a.abs() + v_b.abs())
            + (dt_s * q_in).abs()
            + dissipated_j
            + c0 * t_1
            + 1.0e-30;
        *new = candidate;
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k,
            energy_tolerance_j: 256.0 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }

    fn encode_state(&self, state: &ThermoelasticBarState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.extend([
            BAR_CODEC_TAG,
            state.strain.to_bits(),
            state.plastic_strain.to_bits(),
            state.equivalent_plastic_strain.to_bits(),
            state.temperature_k.to_bits(),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ThermoelasticBarState> {
        let &[tag, s, sp, gp, tk] = words else {
            return None;
        };
        if tag != BAR_CODEC_TAG {
            return None;
        }
        let state = ThermoelasticBarState {
            strain: f64::from_bits(s),
            plastic_strain: f64::from_bits(sp),
            equivalent_plastic_strain: f64::from_bits(gp),
            temperature_k: f64::from_bits(tk),
        };
        self.validate_state(&state).ok()?;
        Some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(BAR_CODEC_TAG);
        words.extend(
            [
                self.length_m,
                self.area_m2,
                self.young_modulus_pa,
                self.thermal_expansion_per_k,
                self.reference_temperature_k,
                self.volumetric_heat_capacity_j_m3_k,
                self.yield_stress_pa,
                self.hardening_modulus_pa,
            ]
            .map(f64::to_bits),
        );
    }
}
