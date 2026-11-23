//! Population-balance breakage/selection ODE comminution model for S-blade bowl
//! food processors (`[S]`, 1–3 HP, ~1,725 RPM, KM5.1).
//!
//! # Modeling Scope (Explicit No-Claim Boundary)
//!
//! This component solves the deterministic binned **population-balance ODE**
//! `dm_i/dt = sum_{j > i} b_ij * S_j * m_j - S_i * m_i` coupled to viscous/impeller
//! shaft-power shear heating `Delta T_shear = eta_mech * P_shaft * dt / (m * c_p)`
//! (less exact surface fracture energy `G_c * Delta_A`). It makes **ZERO claim**
//! of discrete-element (DEM) individual particle collision or blade-impact trajectory
//! tracking.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::f64::consts::PI;

use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;

use super::{
    CuttingError, FoodCuttingParams, canonical_f64_word, decode_finite_f64_word, require_nonneg,
    require_pos,
};

/// Reference commercial S-blade processor angular velocity (`1725 RPM` in rad/s).
pub const NOMINAL_SBLADE_OMEGA_RAD_S: f64 = 2.0 * PI * 1_725.0 / 60.0;

/// Configuration for a commercial S-blade bowl food processor population-balance model.
#[derive(Debug, Clone, PartialEq)]
pub struct ComminutionBatchConfig {
    /// Strictly ascending representative bin particle diameters `d_0 < d_1 < ... < d_{N-1}` [m].
    pub bin_diameters_m: Vec<f64>,
    /// Reference selection rate `S_ref` [s^-1] at `d_ref` and `NOMINAL_SBLADE_OMEGA_RAD_S`.
    pub selection_rate_ref_inv_s: f64,
    /// Reference particle diameter `d_ref` [m] (`> 0`).
    pub selection_ref_diameter_m: f64,
    /// Austin selection-rate diameter exponent `gamma_S` (`> 0`, typically `0.8..1.8`).
    pub selection_exponent: f64,
    /// Austin cumulative breakage fine-branch weight `phi in (0, 1]`.
    pub breakage_phi: f64,
    /// Austin cumulative breakage fine exponent `gamma_B` (`> 0`).
    pub breakage_gamma: f64,
    /// Austin cumulative breakage coarse exponent `beta_B` (`>= breakage_gamma`).
    pub breakage_beta: f64,
    /// Blade shaft rotational speed [RPM] (`> 0`, typically `1500..3000 RPM`).
    pub shaft_rpm: f64,
    /// Rated mechanical shaft power delivered at blade hub [W] (`> 0`, e.g. 746..2238 W).
    pub shaft_power_w: f64,
    /// Mechanical-to-bowl viscous/impeller dissipation efficiency `eta_mech in (0, 1]`.
    pub mechanical_efficiency: f64,
    /// Thermal degradation ceiling [K] (e.g. emulsion break / pesto browning ~313.15 K / 40 C).
    pub thermal_degradation_limit_k: f64,
}

impl ComminutionBatchConfig {
    /// Validate bin ordering, Austin breakage/selection exponents, and motor power bounds.
    pub fn validate(&self) -> Result<(), CuttingError> {
        if self.bin_diameters_m.len() < 2 {
            return Err(CuttingError::InvalidInput {
                field: "bin_diameters_m",
                detail: "at least 2 strictly ascending size bins are required".to_string(),
            });
        }
        for (i, &d) in self.bin_diameters_m.iter().enumerate() {
            require_pos("bin_diameters_m", d)?;
            if i > 0 && d <= self.bin_diameters_m[i - 1] {
                return Err(CuttingError::InvalidInput {
                    field: "bin_diameters_m",
                    detail: format!("bin diameters must be strictly ascending at index {i}"),
                });
            }
        }
        require_pos("selection_rate_ref_inv_s", self.selection_rate_ref_inv_s)?;
        require_pos("selection_ref_diameter_m", self.selection_ref_diameter_m)?;
        require_pos("selection_exponent", self.selection_exponent)?;
        if !(self.breakage_phi.is_finite() && self.breakage_phi > 0.0 && self.breakage_phi <= 1.0) {
            return Err(CuttingError::InvalidInput {
                field: "breakage_phi",
                detail: format!("must be in (0, 1], got {}", self.breakage_phi),
            });
        }
        require_pos("breakage_gamma", self.breakage_gamma)?;
        if !(self.breakage_beta.is_finite() && self.breakage_beta >= self.breakage_gamma) {
            return Err(CuttingError::InvalidInput {
                field: "breakage_beta",
                detail: "breakage_beta must be finite and >= breakage_gamma".to_string(),
            });
        }
        require_pos("shaft_rpm", self.shaft_rpm)?;
        require_pos("shaft_power_w", self.shaft_power_w)?;
        if !(self.mechanical_efficiency.is_finite()
            && self.mechanical_efficiency > 0.0
            && self.mechanical_efficiency <= 1.0)
        {
            return Err(CuttingError::InvalidInput {
                field: "mechanical_efficiency",
                detail: format!("must be in (0, 1], got {}", self.mechanical_efficiency),
            });
        }
        require_pos(
            "thermal_degradation_limit_k",
            self.thermal_degradation_limit_k,
        )?;
        Ok(())
    }

    /// Shaft angular velocity `omega` [rad/s].
    #[must_use]
    pub fn omega_rad_s(&self) -> f64 {
        2.0 * PI * self.shaft_rpm / 60.0
    }
}

/// Stateful binned PSD mass vector and thermal ledger for one processor batch.
#[derive(Debug, Clone, PartialEq)]
pub struct ComminutionBatchState {
    /// Mass in each size bin [kg] (`len == bin_diameters_m.len()`, all `>= 0`).
    pub bin_masses_kg: Vec<f64>,
    /// Uniform well-mixed batch temperature [K].
    pub temperature_k: f64,
    /// Cumulative elapsed processing time [s].
    pub elapsed_s: f64,
    /// Cumulative shaft mechanical work absorbed by batch [J].
    pub cumulative_work_j: f64,
    /// Cumulative surface fracture energy debited [J].
    pub cumulative_fracture_j: f64,
}

impl ComminutionBatchState {
    /// Literal state identity charter registered against `xtask check-state-charters`.
    pub const STATE_CHARTER: StateIdentityCharterV2 = StateIdentityCharterV2 {
        owner: "fs-solid::cutting::comminution::ComminutionBatchComponent",
        state_family: "population-balance-psd-comminution-v1",
        schema_grammar: "bin_count:u64, bin_masses_kg:[f64;N], temperature_k:f64, elapsed_s:f64, cumulative_work_j:f64, cumulative_fracture_j:f64",
        codec_grammar: "length-prefixed little-endian u64 words (bin count + N mass words + four scalar f64 words)",
        codec_version: 1,
    };

    /// Construct a validated initial batch state.
    pub fn new(bin_masses_kg: Vec<f64>, initial_temp_k: f64) -> Result<Self, CuttingError> {
        if bin_masses_kg.len() < 2 {
            return Err(CuttingError::InvalidInput {
                field: "bin_masses_kg",
                detail: "at least 2 size bins required".to_string(),
            });
        }
        let mut total = 0.0;
        for &m in &bin_masses_kg {
            require_nonneg("bin_masses_kg", m)?;
            total += m;
        }
        require_pos("total_mass_kg", total)?;
        require_pos("initial_temp_k", initial_temp_k)?;
        Ok(Self {
            bin_masses_kg,
            temperature_k: initial_temp_k,
            elapsed_s: 0.0,
            cumulative_work_j: 0.0,
            cumulative_fracture_j: 0.0,
        })
    }

    /// Total batch mass across all size bins [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.bin_masses_kg.iter().copied().sum()
    }

    /// Append length-prefixed canonical `u64` words into `words`.
    pub fn encode_state(&self, words: &mut Vec<u64>) {
        words.push(self.bin_masses_kg.len() as u64);
        for &m in &self.bin_masses_kg {
            words.push(canonical_f64_word(m));
        }
        words.extend_from_slice(&[
            canonical_f64_word(self.temperature_k),
            canonical_f64_word(self.elapsed_s),
            canonical_f64_word(self.cumulative_work_j),
            canonical_f64_word(self.cumulative_fracture_j),
        ]);
    }

    /// Decode and validate canonical `u64` state words.
    pub fn decode_state(words: &[u64]) -> Result<Self, CuttingError> {
        let owner = Self::STATE_CHARTER.owner;
        if words.len() < 7 {
            return Err(CuttingError::StateDecode {
                owner,
                detail: format!("state requires at least 7 words, found {}", words.len()),
            });
        }
        let n = usize::try_from(words[0]).map_err(|_| CuttingError::StateDecode {
            owner,
            detail: "bin count overflows usize".to_string(),
        })?;
        if n < 2 || words.len() != 1 + n + 4 {
            return Err(CuttingError::StateDecode {
                owner,
                detail: format!(
                    "expected {} words for {n} bins, found {}",
                    1 + n + 4,
                    words.len()
                ),
            });
        }
        let mut masses = Vec::with_capacity(n);
        let mut total_mass = 0.0_f64;
        for &w in &words[1..=n] {
            let m = decode_finite_f64_word(owner, "bin_mass_kg", w)?;
            if m < 0.0 {
                return Err(CuttingError::StateDecode {
                    owner,
                    detail: "negative bin mass in encoded state".to_string(),
                });
            }
            total_mass += m;
            masses.push(m);
        }
        if !(total_mass.is_finite() && total_mass > 0.0) {
            return Err(CuttingError::StateDecode {
                owner,
                detail: "decoded batch total mass must be finite and positive".to_string(),
            });
        }
        let base = 1 + n;
        let temperature_k = decode_finite_f64_word(owner, "temperature_k", words[base])?;
        let elapsed_s = decode_finite_f64_word(owner, "elapsed_s", words[base + 1])?;
        let cumulative_work_j =
            decode_finite_f64_word(owner, "cumulative_work_j", words[base + 2])?;
        let cumulative_fracture_j =
            decode_finite_f64_word(owner, "cumulative_fracture_j", words[base + 3])?;
        if temperature_k <= 0.0
            || elapsed_s < 0.0
            || cumulative_work_j < 0.0
            || cumulative_fracture_j < 0.0
        {
            return Err(CuttingError::StateDecode {
                owner,
                detail: "decoded invalid scalar batch state".to_string(),
            });
        }
        Ok(Self {
            bin_masses_kg: masses,
            temperature_k,
            elapsed_s,
            cumulative_work_j,
            cumulative_fracture_j,
        })
    }
}

/// Summary PSD metrics derived from binned masses & diameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComminutionMetrics {
    /// Total batch mass [kg].
    pub total_mass_kg: f64,
    /// Mass-median particle diameter `d_50` [m].
    pub d50_m: f64,
    /// Sauter mean diameter `d_32 = sum(m_i) / sum(m_i / d_i)` [m].
    pub d32_m: f64,
    /// Specific surface-area-to-volume ratio `A/V = 6 / d_32` [m^-1].
    pub surface_to_volume_inv_m: f64,
    /// Effective diffusion characteristic length `L_c = d_32 / 6` [m].
    pub characteristic_length_m: f64,
}

/// Outcome of advancing the S-blade population-balance ODE over interval `dt_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComminutionStepOutcome {
    /// Updated PSD metrics after the step.
    pub metrics: ComminutionMetrics,
    /// Shaft mechanical work absorbed during the step `W_mech = eta_mech * P_shaft * dt` [J].
    pub mechanical_work_j: f64,
    /// Surface fracture energy debited during the step `G_c * Delta_A` [J].
    pub fracture_work_j: f64,
    /// Viscous/impeller thermal heating deposited into batch `Q_thermal = W_mech - W_frac` [J].
    pub thermal_heat_j: f64,
    /// Batch temperature increment `Delta T_shear` [K].
    pub delta_temp_k: f64,
    /// Updated batch temperature [K].
    pub temperature_k: f64,
    /// Relative mass closure residual `|M_after - M_before| / M_before`.
    pub relative_mass_error: f64,
    /// True when batch temperature exceeds `thermal_degradation_limit_k` (emulsion break/browning).
    pub thermal_degradation_exceeded: bool,
}

/// `[S]` Population-balance S-blade food processor comminution component
/// (explicitly population-balance; zero DEM individual-particle trajectory claim).
#[derive(Debug, Clone, PartialEq)]
pub struct ComminutionBatchComponent {
    /// Processor geometry, Austin breakage/selection kinetics, and shaft power.
    pub config: ComminutionBatchConfig,
    /// Food fracture & bulk thermal properties.
    pub food: FoodCuttingParams,
    /// Precomputed selection rate vector `S_i` [s^-1] (`S_0 = 0`).
    selection_rates: Vec<f64>,
    /// Precomputed lower-triangular column-stochastic breakage matrix `b_ij` (`i < j`).
    breakage_cols: Vec<Vec<f64>>,
}

impl ComminutionBatchComponent {
    /// Build and validate a population-balance comminution component, precomputing
    /// deterministic `S_j` and exact column-stochastic `b_ij` matrices.
    pub fn new(
        config: ComminutionBatchConfig,
        food: FoodCuttingParams,
    ) -> Result<Self, CuttingError> {
        config.validate()?;
        food.validate()?;
        let n = config.bin_diameters_m.len();
        let speed_ratio = config.omega_rad_s() / NOMINAL_SBLADE_OMEGA_RAD_S;

        let mut selection_rates = vec![0.0_f64; n];
        for (j, rate) in selection_rates.iter_mut().enumerate().skip(1) {
            let ratio = config.bin_diameters_m[j] / config.selection_ref_diameter_m;
            let val = config.selection_rate_ref_inv_s
                * speed_ratio
                * det::exp(config.selection_exponent * det::ln(ratio));
            require_nonneg("selection_rate", val)?;
            *rate = val;
        }

        let mut breakage_cols = Vec::with_capacity(n);
        breakage_cols.push(Vec::new()); // j = 0 finest bin never breaks
        for j in 1..n {
            let dj = config.bin_diameters_m[j];
            let mut cum = vec![0.0_f64; j + 1];
            cum[j] = 1.0;
            for (i, c_slot) in cum.iter_mut().enumerate().take(j).skip(1) {
                let r = config.bin_diameters_m[i] / dj;
                let ln_r = det::ln(r);
                let b_cum = config.breakage_phi * det::exp(config.breakage_gamma * ln_r)
                    + (1.0 - config.breakage_phi) * det::exp(config.breakage_beta * ln_r);
                *c_slot = b_cum.clamp(0.0, 1.0);
            }
            let mut col = vec![0.0_f64; j];
            col[0] = cum[1];
            for i in 1..j {
                col[i] = (cum[i + 1] - cum[i]).max(0.0);
            }
            let col_sum: f64 = col.iter().copied().sum();
            if col_sum <= 0.0 || !col_sum.is_finite() {
                col[j - 1] = 1.0;
            } else {
                for entry in &mut col {
                    *entry /= col_sum;
                }
            }
            breakage_cols.push(col);
        }

        Ok(Self {
            config,
            food,
            selection_rates,
            breakage_cols,
        })
    }

    /// Compute PSD summary metrics `(d_50, d_32, A/V, L_c)` for `state`.
    pub fn metrics(
        &self,
        state: &ComminutionBatchState,
    ) -> Result<ComminutionMetrics, CuttingError> {
        self.metrics_for_masses(&state.bin_masses_kg)
    }

    fn metrics_for_masses(
        &self,
        bin_masses_kg: &[f64],
    ) -> Result<ComminutionMetrics, CuttingError> {
        if bin_masses_kg.len() != self.config.bin_diameters_m.len() {
            return Err(CuttingError::InvalidInput {
                field: "bin_masses_kg",
                detail: "state bin count disagrees with component bin_diameters_m".to_string(),
            });
        }
        let mut total = 0.0_f64;
        let mut inv_d_sum = 0.0_f64;
        for (&m, &d) in bin_masses_kg.iter().zip(&self.config.bin_diameters_m) {
            require_nonneg("bin_masses_kg", m)?;
            total += m;
            inv_d_sum += m / d;
        }
        require_pos("total_mass_kg", total)?;
        require_pos("inv_d_sum", inv_d_sum)?;
        let d32_m = total / inv_d_sum;
        require_pos("d32_m", d32_m)?;
        let av = 6.0 / d32_m;
        let d50_m = compute_d50(bin_masses_kg, &self.config.bin_diameters_m, total);
        Ok(ComminutionMetrics {
            total_mass_kg: total,
            d50_m,
            d32_m,
            surface_to_volume_inv_m: av,
            characteristic_length_m: d32_m / 6.0,
        })
    }

    /// Advance the population-balance ODE and viscous/impeller shear heating over `dt_s` [s].
    pub fn step(
        &self,
        state: &mut ComminutionBatchState,
        dt_s: f64,
    ) -> Result<ComminutionStepOutcome, CuttingError> {
        require_pos("dt_s", dt_s)?;
        require_pos("state.temperature_k", state.temperature_k)?;
        require_nonneg("state.elapsed_s", state.elapsed_s)?;
        require_nonneg("state.cumulative_work_j", state.cumulative_work_j)?;
        require_nonneg("state.cumulative_fracture_j", state.cumulative_fracture_j)?;
        let before = self.metrics(state)?;
        let m0 = before.total_mass_kg;

        // Stability-bounded RK4 substepping: h * max(S_j) <= 0.2 ensures positivity & accuracy.
        let max_s = self.selection_rates.iter().copied().fold(0.0_f64, f64::max);
        let raw_substeps = (max_s * dt_s / 0.2).ceil();
        if !raw_substeps.is_finite() || raw_substeps > 1_000_000.0 {
            return Err(CuttingError::InvalidInput {
                field: "dt_s",
                detail: format!(
                    "required RK4 substeps ({raw_substeps}) exceed safe step budget (1_000_000)"
                ),
            });
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let substeps = (raw_substeps as u32).max(1);
        let h = dt_s / f64::from(substeps);
        let n = state.bin_masses_kg.len();

        // Integrate into a local buffer so any conservation/numeric failure leaves `state` unchanged.
        let mut masses = state.bin_masses_kg.clone();
        let mut k1 = vec![0.0_f64; n];
        let mut k2 = vec![0.0_f64; n];
        let mut k3 = vec![0.0_f64; n];
        let mut k4 = vec![0.0_f64; n];
        let mut tmp = vec![0.0_f64; n];

        for _ in 0..substeps {
            self.eval_rhs(&masses, &mut k1);
            for i in 0..n {
                tmp[i] = masses[i] + 0.5 * h * k1[i];
            }
            self.eval_rhs(&tmp, &mut k2);
            for i in 0..n {
                tmp[i] = masses[i] + 0.5 * h * k2[i];
            }
            self.eval_rhs(&tmp, &mut k3);
            for i in 0..n {
                tmp[i] = masses[i] + h * k3[i];
            }
            self.eval_rhs(&tmp, &mut k4);
            for i in 0..n {
                let dm = (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                masses[i] = (masses[i] + dm).max(0.0);
            }
        }

        let after = self.metrics_for_masses(&masses)?;
        let rel_mass_err = (after.total_mass_kg - m0).abs() / m0;
        if rel_mass_err > 1e-12 {
            return Err(CuttingError::ConservationViolation {
                quantity: "mass",
                residual: rel_mass_err,
            });
        }

        let mechanical_work_j =
            self.config.mechanical_efficiency * self.config.shaft_power_w * dt_s;
        let vol_m3 = m0 / self.food.density_kg_m3;
        let delta_area =
            ((after.surface_to_volume_inv_m - before.surface_to_volume_inv_m) * vol_m3).max(0.0);
        let fracture_work_j =
            (self.food.fracture_toughness_gc_j_m2 * delta_area).min(mechanical_work_j);
        let thermal_heat_j = mechanical_work_j - fracture_work_j;
        let delta_temp_k = thermal_heat_j / (m0 * self.food.specific_heat_j_kg_k);
        let next_temp_k = state.temperature_k + delta_temp_k;
        require_nonneg("delta_temp_k", delta_temp_k)?;
        require_pos("next_temperature_k", next_temp_k)?;

        state.bin_masses_kg = masses;
        state.temperature_k = next_temp_k;
        state.elapsed_s += dt_s;
        state.cumulative_work_j += mechanical_work_j;
        state.cumulative_fracture_j += fracture_work_j;

        Ok(ComminutionStepOutcome {
            metrics: after,
            mechanical_work_j,
            fracture_work_j,
            thermal_heat_j,
            delta_temp_k,
            temperature_k: state.temperature_k,
            relative_mass_error: rel_mass_err,
            thermal_degradation_exceeded: state.temperature_k
                > self.config.thermal_degradation_limit_k,
        })
    }

    /// Evaluate exact mass-conserving RHS `dm_i/dt = sum_{j>i} b_ij S_j m_j - S_i m_i`.
    fn eval_rhs(&self, masses: &[f64], rhs: &mut [f64]) {
        for slot in rhs.iter_mut() {
            *slot = 0.0;
        }
        for (j, (&mj, &sj)) in masses.iter().zip(&self.selection_rates).enumerate().skip(1) {
            let rate = sj * mj;
            rhs[j] -= rate;
            for (i, &bij) in self.breakage_cols[j].iter().enumerate() {
                rhs[i] += bij * rate;
            }
        }
    }

    /// Verify column-stochasticity of breakage matrix (`max_j |sum_{i<j} b_ij - 1|`).
    #[must_use]
    pub fn max_breakage_column_error(&self) -> f64 {
        let mut max_err = 0.0_f64;
        for col in self.breakage_cols.iter().skip(1) {
            let s: f64 = col.iter().copied().sum();
            max_err = max_err.max((s - 1.0).abs());
        }
        max_err
    }
}

fn compute_d50(masses: &[f64], diams: &[f64], total: f64) -> f64 {
    let half = 0.5 * total;
    let mut cum = 0.0;
    for (i, (&m, &d)) in masses.iter().zip(diams).enumerate() {
        let prev = cum;
        cum += m;
        if cum >= half {
            if i == 0 || m <= 0.0 {
                return d;
            }
            let frac = ((half - prev) / m).clamp(0.0, 1.0);
            return diams[i - 1] + frac * (d - diams[i - 1]);
        }
    }
    diams.last().copied().unwrap_or(0.0)
}
