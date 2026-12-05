//! Executable [`fs_ports::component::Component`] adapter for Zener (1937) /
//! Lifshitz--Roukes (2000) / Norris--Photiadis (2005) thermoelastic bending
//! damping of a homogeneous beam/slab.
//!
//! Uses [`SlabThermoelasticBending::new_coupled`] for the exact coupled
//! fixed-strain relaxation strength and [`SlabThermoelasticBending::lower_to_prony`]
//! for the certified outward-rounded through-thickness odd thermal-diffusion
//! Prony spectrum `w_j = 96 / (pi^4 (2j+1)^4)`, `tau_j = tau_0 / (2j+1)^2`.
//!
//! # Port Contract
//! - `a` (`MechanicalForceVelocity`, `PortRole::FlowIn`, width 1): receives
//!   generalized modal velocity `v` [m/s], returns midpoint restoring force
//!   `F = k_iso q + sum_j k_j e_j` [N].
//! - `heat` (`Carrier::Heat`, `PortRole::EffortIn`, width 1): receives beam
//!   temperature `T` [K], returns negative irreversible thermoelastic heat
//!   rate `-P_ted = -sum_j (k_j / tau_j) e_j^2 <= 0` [W].
//!
//! # Discrete Conservation
//! Implicit midpoint integration eliminates every thermal branch `e_j` in
//! closed form with zero heap allocations and satisfies the exact discrete
//! first-law identity `Delta H + dt * P_ted = dt * F * v` and non-negative
//! discrete entropy production `Delta S_gen = dt * P_ted / T >= 0` for every
//! positive step size `dt > 0`.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt, StageResidual,
};
use fs_ports::{PortKind, StableId};

use super::{SlabPronySpectrum, SlabThermoelasticBending, ViscoError, slab_relaxation_response};

/// Maximum number of retained odd through-thickness thermal-diffusion modes
/// stored inline in [`ZenerBeamState`] for zero-allocation stepping.
pub const MAX_BEAM_BRANCHES: usize = 16;

const STATE_CODEC_TAG: u64 = 0x4653_5A45_4E45_5201;

fn invalid(what: &'static str) -> ViscoError {
    ViscoError::Parameters { what }
}

fn poll(cx: &Cx<'_>) -> Result<(), ViscoError> {
    cx.checkpoint()
        .map_err(|_| invalid("thermoelastic beam cancelled"))
}

fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64), ViscoError> {
    match inputs {
        [v, t_k] if v.is_finite() && t_k.is_finite() && *t_k > 0.0 => Ok((*v, *t_k)),
        _ => Err(invalid(
            "thermoelastic beam requires finite velocity [m/s] and positive temperature [K]",
        )),
    }
}

/// Physical and spectral parameters defining one [`ZenerThermoelasticBeam`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZenerBeamSpec {
    /// Isothermal Young's modulus `E` [Pa].
    pub young_modulus_pa: f64,
    /// Isothermal Poisson's ratio `nu in (-1, 0.5)`.
    pub poisson_ratio: f64,
    /// Linear coefficient of thermal expansion `alpha` [1/K] (`0.0` allowed for ablation).
    pub thermal_expansion_per_k: f64,
    /// Mass density `rho` [kg/m^3].
    pub density_kg_m3: f64,
    /// Constant-stress specific heat capacity `c_p` [J/(kg K)].
    pub specific_heat_j_kg_k: f64,
    /// Through-thickness thermal conductivity `k` [W/(m K)].
    pub conductivity_w_m_k: f64,
    /// Reference temperature `T_0` [K] for linearized thermoelastic coupling.
    pub reference_temperature_k: f64,
    /// Bending thickness `h` [m] across which thermal diffusion occurs.
    pub thickness_m: f64,
    /// Isothermal generalized modal bending stiffness `k_iso` [N/m].
    pub isothermal_stiffness_n_m: f64,
    /// Angular-frequency band `(omega_lo, omega_hi)` [rad/s] over which Prony
    /// truncation error is certified.
    pub band_rad_s: (f64, f64),
    /// Maximum allowed normalized complex-response truncation error.
    pub truncation_tolerance: f64,
    /// Maximum retained odd thermal-diffusion modes (`1..=MAX_BEAM_BRANCHES`).
    pub max_branches: usize,
}

/// Inline zero-allocation state of [`ZenerThermoelasticBeam`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZenerBeamState {
    /// Generalized modal displacement `q` [m].
    pub displacement_m: f64,
    /// Internal thermal-diffusion Maxwell branch stretches `e_j` [m].
    pub branch_stretch_m: [f64; MAX_BEAM_BRANCHES],
    /// Number of active thermal-diffusion modes (`1..=MAX_BEAM_BRANCHES`).
    pub active_branches: u8,
}

impl ZenerBeamState {
    /// Rest state (`q = 0`, all thermal branch stretches `0`) for `active_branches`.
    ///
    /// # Errors
    /// Refuses `active_branches == 0` or `active_branches > MAX_BEAM_BRANCHES`.
    pub fn zeros(active_branches: usize) -> Result<Self, ViscoError> {
        if active_branches == 0 || active_branches > MAX_BEAM_BRANCHES {
            return Err(invalid(
                "thermoelastic beam active branch count must lie in 1..=16",
            ));
        }
        Ok(Self {
            displacement_m: 0.0,
            branch_stretch_m: [0.0; MAX_BEAM_BRANCHES],
            active_branches: active_branches as u8,
        })
    }

    /// Initial displaced state at thermal equilibrium (`e_j = 0`, isothermal
    /// preload `q_0` with relaxed through-thickness temperature gradient).
    ///
    /// # Errors
    /// Refuses nonfinite `displacement_m` or out-of-range `active_branches`.
    pub fn at_displacement(displacement_m: f64, active_branches: usize) -> Result<Self, ViscoError> {
        if !displacement_m.is_finite() {
            return Err(invalid("thermoelastic beam displacement must be finite"));
        }
        let mut st = Self::zeros(active_branches)?;
        st.displacement_m = displacement_m;
        Ok(st)
    }
}

/// Passive Zener / Lifshitz--Roukes / Norris--Photiadis thermoelastic bending
/// stiffness component with irreversible thermal-diffusion dissipation.
#[derive(Clone, Debug)]
pub struct ZenerThermoelasticBeam {
    k_iso: f64,
    delta_e: f64,
    tau_0_s: f64,
    normalized_error_bound: f64,
    n_branches: usize,
    branch_k: [f64; MAX_BEAM_BRANCHES],
    branch_tau: [f64; MAX_BEAM_BRANCHES],
    ports: [PortSpec; 2],
}

impl ZenerThermoelasticBeam {
    /// Construct and certify a [`ZenerThermoelasticBeam`] from physical
    /// thermoelastic properties and a target frequency band.
    ///
    /// # Errors
    /// Propagates [`SlabThermoelasticBending::new_coupled`] and
    /// [`SlabThermoelasticBending::lower_to_prony`] refusals, or refuses
    /// invalid stiffness / branch-count bounds.
    pub fn new(spec: ZenerBeamSpec) -> Result<Self, ViscoError> {
        let ZenerBeamSpec {
            young_modulus_pa: e,
            poisson_ratio: nu,
            thermal_expansion_per_k: alpha,
            density_kg_m3: rho,
            specific_heat_j_kg_k: cp,
            conductivity_w_m_k: k_th,
            reference_temperature_k: t0,
            thickness_m: h,
            isothermal_stiffness_n_m: k_iso,
            band_rad_s,
            truncation_tolerance,
            max_branches,
        } = spec;
        if !(e.is_finite()
            && e > 0.0
            && nu.is_finite()
            && nu > -1.0
            && nu < 0.5
            && alpha.is_finite()
            && rho.is_finite()
            && rho > 0.0
            && cp.is_finite()
            && cp > 0.0
            && k_th.is_finite()
            && k_th > 0.0
            && t0.is_finite()
            && t0 > 0.0
            && h.is_finite()
            && h > 0.0
            && k_iso.is_finite()
            && k_iso > 0.0)
        {
            return Err(invalid(
                "thermoelastic beam requires positive finite moduli, thermal properties, thickness, stiffness and nu in (-1, 0.5)",
            ));
        }
        if max_branches == 0 || max_branches > MAX_BEAM_BRANCHES {
            return Err(invalid(
                "thermoelastic beam max_branches must lie in 1..=16",
            ));
        }
        let q_iso = e / (1.0 - nu * nu);
        let g_iso = e / (2.0 * (1.0 + nu));
        let plane_stress_pa = [
            q_iso,
            nu * q_iso,
            0.0,
            nu * q_iso,
            q_iso,
            0.0,
            0.0,
            0.0,
            g_iso,
        ];
        let vol_cp = rho * cp;
        let slab = SlabThermoelasticBending::new_coupled(
            plane_stress_pa,
            [alpha, alpha, 0.0],
            t0,
            vol_cp,
            k_th,
            h,
        )?;
        let spectrum: SlabPronySpectrum =
            slab.lower_to_prony(band_rad_s, truncation_tolerance, max_branches)?;
        // Uniaxial stress-free anticlastic beam bending has kappa = [1, -nu, 0].
        let f = slab.relaxation_factor();
        let f_beam = f[0] - nu * f[1];
        let delta_d = f_beam * f_beam;
        let d_iso = e * (h * h * h) / 12.0;
        let delta_e = delta_d / d_iso;
        if !(delta_e.is_finite() && delta_e >= 0.0) {
            return Err(invalid(
                "thermoelastic relaxation strength is unrepresentable",
            ));
        }
        let terms = spectrum.terms();
        let n_branches = terms.len();
        if n_branches == 0 || n_branches > MAX_BEAM_BRANCHES {
            return Err(invalid(
                "lowered Prony spectrum branch count exceeds inline capacity",
            ));
        }
        let mut branch_k = [0.0; MAX_BEAM_BRANCHES];
        let mut branch_tau = [1.0; MAX_BEAM_BRANCHES];
        for (idx, term) in terms.iter().enumerate() {
            let kj = k_iso * delta_e * term.weight();
            let tj = term.relaxation_time_s();
            if !(kj.is_finite() && kj >= 0.0 && tj.is_finite() && tj > 0.0) {
                return Err(invalid("thermoelastic branch stiffness or time invalid"));
            }
            branch_k[idx] = kj;
            branch_tau[idx] = tj;
        }
        Ok(Self {
            k_iso,
            delta_e,
            tau_0_s: slab.first_relaxation_time_s(),
            normalized_error_bound: spectrum.normalized_error_bound(),
            n_branches,
            branch_k,
            branch_tau,
            ports: [
                PortSpec::power(
                    StableId::new("a").expect("static port name"),
                    PortKind::MechanicalForceVelocity,
                    PortRole::FlowIn,
                    NonZeroUsize::MIN,
                )
                .expect("scalar mechanical power port"),
                PortSpec::heat(
                    StableId::new("heat").expect("static port name"),
                    PortRole::EffortIn,
                )
                .expect("scalar heat port"),
            ],
        })
    }

    /// Isothermal modal stiffness `k_iso` [N/m].
    #[must_use]
    pub const fn isothermal_stiffness_n_m(&self) -> f64 {
        self.k_iso
    }

    /// Coupled thermoelastic relaxation strength `Delta_E = E alpha^2 T_0 / C_eps`.
    #[must_use]
    pub const fn relaxation_strength(&self) -> f64 {
        self.delta_e
    }

    /// Fundamental through-thickness thermal relaxation time `tau_0` [s].
    #[must_use]
    pub const fn first_relaxation_time_s(&self) -> f64 {
        self.tau_0_s
    }

    /// Certified outward upper bound on the normalized complex-response
    /// truncation error over the declared frequency band.
    #[must_use]
    pub const fn normalized_error_bound(&self) -> f64 {
        self.normalized_error_bound
    }

    /// Number of retained thermal-diffusion Prony branches.
    #[must_use]
    pub const fn branch_count(&self) -> usize {
        self.n_branches
    }

    /// Default zero state matching [`Self::branch_count`].
    #[must_use]
    pub fn zero_state(&self) -> ZenerBeamState {
        ZenerBeamState {
            displacement_m: 0.0,
            branch_stretch_m: [0.0; MAX_BEAM_BRANCHES],
            active_branches: self.n_branches as u8,
        }
    }

    /// Complex modal stiffness `(Re K*(omega), Im K*(omega))` [N/m] of the
    /// retained finite Prony realization at angular frequency `omega_rad_s`.
    #[must_use]
    pub fn complex_stiffness(&self, omega_rad_s: f64) -> (f64, f64) {
        let mut re = self.k_iso;
        let mut im = 0.0;
        for j in 0..self.n_branches {
            let wt = omega_rad_s * self.branch_tau[j];
            let denom = 1.0 + wt * wt;
            re += self.branch_k[j] * (wt * wt) / denom;
            im += self.branch_k[j] * wt / denom;
        }
        (re, im)
    }

    /// Internal friction / loss factor `Q^-1(omega) = Im K*(omega) / Re K*(omega)`
    /// of the retained Prony model.
    #[must_use]
    pub fn loss_factor(&self, omega_rad_s: f64) -> f64 {
        let (re, im) = self.complex_stiffness(omega_rad_s);
        im / re
    }

    /// Exact infinite-series Lifshitz--Roukes / Norris--Photiadis loss factor
    /// `Q^-1(omega) = (Delta_E * Im H(omega)) / (1 + Delta_E * Re H(omega))`.
    #[must_use]
    pub fn exact_slab_loss_factor(&self, omega_rad_s: f64) -> f64 {
        let h = slab_relaxation_response(omega_rad_s, self.tau_0_s);
        (self.delta_e * h.im) / (1.0 + self.delta_e * h.re)
    }

    fn validate_state(&self, state: &ZenerBeamState) -> Result<(), ViscoError> {
        if usize::from(state.active_branches) != self.n_branches {
            return Err(invalid(
                "thermoelastic beam state branch count mismatches component",
            ));
        }
        if !state.displacement_m.is_finite() {
            return Err(invalid("thermoelastic beam displacement is nonfinite"));
        }
        for j in 0..self.n_branches {
            if !state.branch_stretch_m[j].is_finite() {
                return Err(invalid("thermoelastic beam branch stretch is nonfinite"));
            }
        }
        for j in self.n_branches..MAX_BEAM_BRANCHES {
            if state.branch_stretch_m[j].to_bits() != 0 {
                return Err(invalid(
                    "thermoelastic beam inactive branch slot must be zero",
                ));
            }
        }
        Ok(())
    }

    fn step_eval(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        v: f64,
        t_k: f64,
    ) -> Result<(ZenerBeamState, f64, f64, Receipt), ViscoError> {
        self.validate_state(old)?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(invalid("thermoelastic beam requires positive finite dt"));
        }
        let q_old = old.displacement_m;
        let q_new = q_old + dt_s * v;
        let q_mid = 0.5 * (q_old + q_new);
        let mut next = *old;
        next.displacement_m = q_new;

        let mut force_mid = self.k_iso * q_mid;
        let mut p_ted = 0.0_f64;
        let mut de = 0.5 * self.k_iso * (q_new * q_new - q_old * q_old);
        let mut energy_scale =
            0.5 * self.k_iso * (q_old * q_old + q_new * q_new) + (dt_s * force_mid * v).abs();

        for j in 0..self.n_branches {
            let kj = self.branch_k[j];
            let tj = self.branch_tau[j];
            let gamma = 0.5 * dt_s / tj;
            let denom = 1.0 + gamma;
            let e_old = old.branch_stretch_m[j];
            let e_new = ((1.0 - gamma) * e_old + dt_s * v) / denom;
            let e_mid = 0.5 * (e_old + e_new);
            next.branch_stretch_m[j] = e_new;

            force_mid += kj * e_mid;
            let pj = (kj / tj) * e_mid * e_mid;
            p_ted += pj;
            de += 0.5 * kj * (e_new * e_new - e_old * e_old);
            energy_scale += 0.5 * kj * (e_old * e_old + e_new * e_new) + dt_s * pj;
        }
        let dissipated_j = dt_s * p_ted;
        let entropy_generated = dissipated_j / t_k;
        energy_scale += (dt_s * force_mid * v).abs() + dissipated_j;
        if !(q_new.is_finite()
            && force_mid.is_finite()
            && p_ted.is_finite()
            && p_ted >= 0.0
            && de.is_finite()
            && dissipated_j.is_finite()
            && entropy_generated.is_finite()
            && energy_scale.is_finite())
        {
            return Err(invalid("thermoelastic beam step is unrepresentable"));
        }
        let receipt = Receipt {
            stored_change_j: de,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: entropy_generated,
            energy_tolerance_j: 128.0 * f64::EPSILON * energy_scale.max(1.0),
            residual: 0.0,
            tolerance: 0.0,
        };
        Ok((next, force_mid, p_ted, receipt))
    }

    fn sensitivities(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        v: f64,
    ) -> Result<(f64, f64), ViscoError> {
        self.validate_state(old)?;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(invalid("thermoelastic beam requires positive finite dt"));
        }
        let mut df_dv = 0.5 * dt_s * self.k_iso;
        let mut dneg_p_dv = 0.0_f64;
        for j in 0..self.n_branches {
            let kj = self.branch_k[j];
            let tj = self.branch_tau[j];
            let gamma = 0.5 * dt_s / tj;
            let denom = 1.0 + gamma;
            let e_old = old.branch_stretch_m[j];
            let e_new = ((1.0 - gamma) * e_old + dt_s * v) / denom;
            let e_mid = 0.5 * (e_old + e_new);
            let de_mid_dv = 0.5 * dt_s / denom;
            df_dv += kj * de_mid_dv;
            dneg_p_dv -= 2.0 * (kj / tj) * e_mid * de_mid_dv;
        }
        if !(df_dv.is_finite() && dneg_p_dv.is_finite()) {
            return Err(invalid("thermoelastic beam tangent is unrepresentable"));
        }
        Ok((df_dv, dneg_p_dv))
    }
}

impl Component for ZenerThermoelasticBeam {
    type State = ZenerBeamState;
    type Error = ViscoError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-material::visco::slab_ted::component::ZenerThermoelasticBeam",
        state_family: "zener-thermoelastic-beam-v1",
        schema_grammar: "active thermal-diffusion branch count, generalized modal displacement q [m], and K internal thermal-diffusion Maxwell stretches e_j [m] in coherent SI",
        codec_grammar: "little-endian u64 words: codec tag, active_branches, q.to_bits(), then active_branches f64 bits of branch_stretch_m",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        match output_port {
            0 | 1 => 0b01,
            _ => 0,
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        match output_port {
            // Mechanical restoring force F(v) is exact affine in step velocity v.
            0 => 0b00,
            // Irreversible thermoelastic heat rate -P_ted(v) is quadratic in v.
            1 => 0b01,
            _ => 0,
        }
    }

    fn stored_energy_j(&self, state: &ZenerBeamState) -> Result<f64, ViscoError> {
        self.validate_state(state)?;
        let mut h = 0.5 * self.k_iso * state.displacement_m * state.displacement_m;
        for j in 0..self.n_branches {
            let ej = state.branch_stretch_m[j];
            h += 0.5 * self.branch_k[j] * ej * ej;
        }
        if !h.is_finite() {
            return Err(invalid(
                "thermoelastic beam stored energy is unrepresentable",
            ));
        }
        Ok(h)
    }

    fn stored_entropy_j_per_k(&self, state: &ZenerBeamState) -> Result<Option<f64>, ViscoError> {
        self.validate_state(state)?;
        Ok(Some(0.0))
    }

    fn propose(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ZenerBeamState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, ViscoError> {
        poll(cx)?;
        if outputs.len() != 2 {
            return Err(invalid("thermoelastic beam expects two output slots"));
        }
        let (v, t_k) = parse_inputs(inputs)?;
        let (next, force_mid, p_ted, receipt) = self.step_eval(old, dt_s, v, t_k)?;
        poll(cx)?;
        *new = next;
        outputs[0] = force_mid;
        outputs[1] = -p_ted;
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &ZenerBeamState, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        words.push(STATE_CODEC_TAG);
        words.push(u64::from(state.active_branches));
        words.push(state.displacement_m.to_bits());
        for j in 0..self.n_branches {
            words.push(state.branch_stretch_m[j].to_bits());
        }
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ZenerBeamState> {
        if words.len() != 3 + self.n_branches {
            return None;
        }
        if words[0] != STATE_CODEC_TAG || words[1] != self.n_branches as u64 {
            return None;
        }
        let mut st = self.zero_state();
        st.displacement_m = f64::from_bits(words[2]);
        for j in 0..self.n_branches {
            st.branch_stretch_m[j] = f64::from_bits(words[3 + j]);
        }
        self.validate_state(&st).ok().map(|()| st)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(STATE_CODEC_TAG);
        words.push(self.k_iso.to_bits());
        words.push(self.delta_e.to_bits());
        words.push(self.tau_0_s.to_bits());
        words.push(self.n_branches as u64);
        for j in 0..self.n_branches {
            words.push(self.branch_k[j].to_bits());
            words.push(self.branch_tau[j].to_bits());
        }
    }
}

impl PortTangent for ZenerThermoelasticBeam {
    fn jvp(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ViscoError> {
        poll(cx)?;
        if d_inputs.len() != 2
            || d_outputs.len() != 2
            || !d_inputs.iter().all(|x| x.is_finite())
        {
            return Err(invalid("thermoelastic beam jvp expects two finite directions"));
        }
        let (v, _) = parse_inputs(inputs)?;
        let (df_dv, dneg_p_dv) = self.sensitivities(old, dt_s, v)?;
        let dv = d_inputs[0];
        let out0 = df_dv * dv;
        let out1 = dneg_p_dv * dv;
        if !(out0.is_finite() && out1.is_finite()) {
            return Err(invalid("thermoelastic beam jvp output is unrepresentable"));
        }
        poll(cx)?;
        d_outputs[0] = out0;
        d_outputs[1] = out1;
        Ok(())
    }

    fn vjp(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ViscoError> {
        poll(cx)?;
        if bar_outputs.len() != 2
            || bar_inputs.len() != 2
            || !bar_outputs.iter().all(|x| x.is_finite())
        {
            return Err(invalid("thermoelastic beam vjp expects two finite weights"));
        }
        let (v, _) = parse_inputs(inputs)?;
        let (df_dv, dneg_p_dv) = self.sensitivities(old, dt_s, v)?;
        let bar_v = df_dv * bar_outputs[0] + dneg_p_dv * bar_outputs[1];
        if !bar_v.is_finite() {
            return Err(invalid("thermoelastic beam vjp output is unrepresentable"));
        }
        poll(cx)?;
        bar_inputs[0] = bar_v;
        bar_inputs[1] = 0.0;
        Ok(())
    }
}

impl StageResidual for ZenerThermoelasticBeam {
    fn unknowns(&self) -> usize {
        0
    }

    fn initial_guess(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        z: &mut [f64],
    ) -> Result<(), ViscoError> {
        self.validate_state(old)?;
        if !z.is_empty() || !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(invalid(
                "thermoelastic beam stage has zero internal unknowns and requires positive dt",
            ));
        }
        let _ = parse_inputs(inputs)?;
        Ok(())
    }

    fn residual(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        r: &mut [f64],
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ViscoError> {
        poll(cx)?;
        if !z.is_empty() || !r.is_empty() || outputs.len() != 2 {
            return Err(invalid("thermoelastic beam stage residual extent mismatch"));
        }
        let (v, t_k) = parse_inputs(inputs)?;
        let (_, force_mid, p_ted, _) = self.step_eval(old, dt_s, v, t_k)?;
        poll(cx)?;
        outputs[0] = force_mid;
        outputs[1] = -p_ted;
        Ok(())
    }

    fn jvp_z(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        dz: &[f64],
        dr: &mut [f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ViscoError> {
        poll(cx)?;
        self.validate_state(old)?;
        if !z.is_empty()
            || !dz.is_empty()
            || !dr.is_empty()
            || d_outputs.len() != 2
            || !(dt_s.is_finite() && dt_s > 0.0)
        {
            return Err(invalid("thermoelastic beam stage jvp_z extent mismatch"));
        }
        let _ = parse_inputs(inputs)?;
        d_outputs.fill(0.0);
        Ok(())
    }

    fn vjp_z(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        bar_r: &[f64],
        bar_outputs: &[f64],
        bar_z: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), ViscoError> {
        poll(cx)?;
        self.validate_state(old)?;
        if !z.is_empty()
            || !bar_r.is_empty()
            || !bar_z.is_empty()
            || bar_outputs.len() != 2
            || !bar_outputs.iter().all(|x| x.is_finite())
            || !(dt_s.is_finite() && dt_s > 0.0)
        {
            return Err(invalid("thermoelastic beam stage vjp_z extent mismatch"));
        }
        let _ = parse_inputs(inputs)?;
        Ok(())
    }

    fn accept(
        &self,
        old: &ZenerBeamState,
        dt_s: f64,
        inputs: &[f64],
        z: &[f64],
        new: &mut ZenerBeamState,
        cx: &Cx<'_>,
    ) -> Result<Receipt, ViscoError> {
        poll(cx)?;
        if !z.is_empty() {
            return Err(invalid("thermoelastic beam stage has zero internal unknowns"));
        }
        let (v, t_k) = parse_inputs(inputs)?;
        let (next, _, _, receipt) = self.step_eval(old, dt_s, v, t_k)?;
        poll(cx)?;
        *new = next;
        Ok(receipt)
    }
}
