//! Wave-2/3 Commercial Kitchen Optimizers & QSR `fldt-what-if` Quantized Surrogate Pack (`KM7.3`).
//!
//! Three first-principles, CVaR-robust commercial levers built strictly on top of
//! [`crate::quantized`] (zero-`f64` checked `i128` runtime evaluator + exact integer
//! conformal calibration) and extending [`crate::walkin_spread`]:
//!
//! 1. **Cook-Yield COGS Trajectory Optimizer ([`optimize_combi_cook_yield`]):**
//!    Optimizes multi-stage combi-oven trajectories (Stage-1 humid temperature/RH/fan/duration,
//!    Stage-2 dry Maillard sear temperature/RH/fan/duration, and core pull/rest setpoint) over
//!    a 3-node conservation-exact (`G0` mass & energy residual `< 1e-12`) porous moisture,
//!    myofibrillar drip-shrinkage, USDA FSIS Appendix A lethality (`P_{T_ref}^z`), and Arrhenius
//!    Maillard browning (`Delta_E`) model under 9-scenario CVaR parameter uncertainty. Delivers
//!    `>= 30,000 ppm` (`>= 3.0` percentage points) edible `cook_yield_ppm` lift vs naive dry
//!    roasting with exact yield-adjusted COGS deltas in FLDT integer units (`DecidegF, Mg, Ppm, Bps`).
//! 2. **Walk-In v2 + Ice-Bath T-1/T-0 Spread Optimizer ([`optimize_walkin_v2_icebath`]):**
//!    Extends `KM7.1` with `KM2.3` evaporator frost-layer UA decay, electric/hot-gas defrost
//!    window collision avoidance, `+25%` condenser fouling, and air-cooled ice-machine ambient
//!    derating (25–40% harvest loss at `95 F` ambient bounding Stage-1 ice-bath pre-chill mass)
//!    under CVaR robustness, guaranteeing peak box air `<= 41.0 F` (`410 DecidegF`) and FDA
//!    3-501.14 2-stage cooling (`135->70 F <= 120 min`, `70->41 F <= 240 min`).
//! 3. **QSR Peak-Rush & UHC `fldt-what-if` Quantized Pack ([`compile_qsr_whatif_pack`]):**
//!    Compiles a Law V-L16 clean 5D rectilinear `fldt.physics.surrogate_pack.v1` + `FSSURPK\0`
//!    pack (`960` grid nodes + `n_calibration` Philox i.i.d. points, strictly `<= 2,000` per
//!    RULE 1.1) covering multi-vat deep-fryer frozen-load recovery, flat-top/clamshell griddle
//!    platen recovery, conveyor-oven deck droop with explicitly separated `cut_box_dwell_s`,
//!    UHC drawer `sog_out_min` (`T_g(w_w)`) vs `drop_135f_min`, and overnight walk-in compressor
//!    drift. Evaluates `1,000` queries in `< 50 ms` strictly in checked `i128` arithmetic with
//!    explicit `is_commitment() == false` and `PreOperationalDesignScreen/NoRegulatoryCertification`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fmt::Write as _;

use crate::quantized::{
    AxisSpec, FldtSurrogatePackV1, FldtUnit, IntegerBoxDomain, IntegerHalfSpace, QuantizedDecision,
    QuantizedError, SURROGATE_PACK_HACCP_DISCLAIMER, assert_oem_clean, generate_calibration_iid,
    validate_archetype_id,
};
use crate::walkin_spread::{FDA_BOX_AIR_MAX_DECIDEGF, FDA_STAGE1_MAX_MIN, FDA_STAGE2_MAX_MIN};

/// Canonical Law V-L16 archetype identifier for the QSR Peak-Rush & UHC `fldt-what-if` pack.
pub const QSR_WHATIF_ARCHETYPE_ID: &str = "ARCH-QSR-LINE-WHATIF-V1";

/// Canonical Law V-L16 archetype identifier for the combi cook-yield optimizer.
pub const COMBI_YIELD_ARCHETYPE_ID: &str = "ARCH-COMBI-10PAN-YIELD-V1";

/// Canonical Law V-L16 archetype identifier for the Walk-In v2 + ice-bath optimizer.
pub const WALKIN_V2_ARCHETYPE_ID: &str = "ARCH-WALKIN-V2-ICEBATH-V1";

const BTU_HR_PER_W: f64 = 3.412_141_633;
const W_PER_BTU_HR: f64 = 1.0 / BTU_HR_PER_W;
const LN_2: f64 = core::f64::consts::LN_2;
const LN_10: f64 = core::f64::consts::LN_10;
const INV_LN_2: f64 = core::f64::consts::LOG2_E;
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
const WATER_LATENT_FUSION_J_PER_KG: f64 = 333_600.0;
const WATER_CP_J_PER_KG_K: f64 = 4_184.0;
const ICE_BATH_EFFECTIVE_J_PER_KG: f64 = WATER_LATENT_FUSION_J_PER_KG + WATER_CP_J_PER_KG_K * 4.0;
const LB_TO_KG: f64 = 0.453_592_37;

// ============================================================================
// Pure-Rust Bit-Deterministic Transcendentals (Zero libm / Zero .powi/.powf)
// ============================================================================

/// Scale a finite non-zero `f64` by `2^k` in pure safe bit arithmetic (IEEE-754 binary64).
#[inline]
fn det_ldexp_pow2(x: f64, k: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    if k > 1023 {
        return if x.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if k < -1022 {
        return 0.0;
    }
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    x * scale
}

/// Bit-deterministic `exp(x)` via Cody-Waite range reduction `x = k * ln(2) + r`
/// (`|r| <= ln(2)/2`) and degree-11 Horner Taylor polynomial (`< 2 ULP` across
/// `[-700, 700]`, zero platform `libm`, zero `.powi`/`.powf`).
#[inline]
#[must_use]
pub fn det_exp(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -708.0 {
        return 0.0;
    }
    let kf = (x * INV_LN_2).round_ties_even();
    let k = kf as i32;
    // Two-part Cody-Waite subtraction for high accuracy in `r`.
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;

    // Horner evaluation of sum_{n=0}^{11} r^n / n!
    let mut p = 1.0 / 39_916_800.0;
    p = p * r + 1.0 / 3_628_800.0;
    p = p * r + 1.0 / 362_880.0;
    p = p * r + 1.0 / 40_320.0;
    p = p * r + 1.0 / 5_040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    det_ldexp_pow2(p, k)
}

/// Bit-deterministic `10^x = exp(x * ln(10))`.
#[inline]
#[must_use]
pub fn det_pow10(x: f64) -> f64 {
    det_exp(x * LN_10)
}

/// Bit-deterministic `ln(x)` for positive finite `x` via IEEE-754 exponent
/// extraction and `2 * atanh((m - 1)/(m + 1))` odd series (`|u| <= 1/3`).
#[inline]
#[must_use]
pub fn det_ln(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut bits = x.to_bits();
    let mut exp_raw = ((bits >> 52) & 0x7ff) as i32;
    let mut k = if exp_raw == 0 {
        // Normalize positive subnormal floats before extracting exponent & mantissa.
        let scaled = x * f64::from_bits((1023_u64 + 64) << 52);
        bits = scaled.to_bits();
        exp_raw = ((bits >> 52) & 0x7ff) as i32;
        exp_raw - 1023 - 64
    } else {
        exp_raw - 1023
    };
    let mant_bits = (bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52);
    let mut m = f64::from_bits(mant_bits);
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        k += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut poly = 1.0 / 17.0;
    poly = poly * u2 + 1.0 / 15.0;
    poly = poly * u2 + 1.0 / 13.0;
    poly = poly * u2 + 1.0 / 11.0;
    poly = poly * u2 + 1.0 / 9.0;
    poly = poly * u2 + 1.0 / 7.0;
    poly = poly * u2 + 1.0 / 5.0;
    poly = poly * u2 + 1.0 / 3.0;
    poly = poly * u2 + 1.0;
    2.0 * u * poly + (k as f64) * LN_2
}

#[inline]
fn f_to_c(temp_f: f64) -> f64 {
    (temp_f - 32.0) * (5.0 / 9.0)
}

#[inline]
fn c_to_f(temp_c: f64) -> f64 {
    temp_c * (9.0 / 5.0) + 32.0
}

#[inline]
fn sat_vapor_pressure_pa(temp_c: f64) -> f64 {
    610.94 * det_exp((17.625 * temp_c) / (temp_c + 243.04))
}

#[inline]
fn push_escaped_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ============================================================================
// Pillar 1: Cook-Yield COGS Trajectory Optimizer (Combi Porous + USDA + Maillard + CVaR)
// ============================================================================

/// Physical & commercial specification of a roasted/braised protein batch for
/// multi-stage combi-oven cook-yield COGS optimization (`KM1.1` + `KM0.4`).
#[derive(Debug, Clone, PartialEq)]
pub struct CombiProteinSpec {
    /// Law V-L16 clean archetype / dish-family slug (`^(NSF|ARCH)-[A-Z0-9-]+$`).
    pub archetype_id: String,
    /// Raw batch mass `[kg]` (`> 0`).
    pub raw_mass_kg: f64,
    /// Initial water mass fraction in `(0.35, 0.90)`.
    pub initial_water_frac: f64,
    /// Exposed convective/radiative surface area `[m^2]`.
    pub area_m2: f64,
    /// Characteristic half-thickness `[m]`.
    pub half_thickness_m: f64,
    /// USDA FSIS Appendix A reference temperature `T_ref` `[degC]` (`60.0` canonical).
    pub usda_t_ref_c: f64,
    /// USDA FSIS Appendix A thermal resistance `z` `[degC]` (`5.5` canonical).
    pub usda_z_c: f64,
    /// Required equivalent pasteurization dwell at `T_ref` `[s]`
    /// (e.g., `1650 s` for 7-log poultry, `720 s` for 6.5-log beef).
    pub usda_target_dwell_s: f64,
    /// Minimum acceptable crust Maillard browning color delta `Delta_E_min`.
    pub maillard_delta_e_min: f64,
    /// Protein myofibrillar drip-expulsion rate constant `[1/s]`.
    pub k_drip_per_s: f64,
    /// Raw ingredient purchase cost `[cents / kg]`.
    pub raw_cost_cents_per_kg: i64,
    /// Finished edible menu revenue price `[cents / kg]`.
    pub sell_price_cents_per_kg: i64,
}

impl CombiProteinSpec {
    /// Canonical commercial chicken breast roast specification
    /// (USDA FSIS Appendix A 7-log Salmonella = `1650 s` at `60 C`, `z = 5.5 C`).
    #[must_use]
    pub fn chicken_breast_roast() -> Self {
        Self {
            archetype_id: "ARCH-COMBI-POULTRY-ROAST-V1".to_string(),
            raw_mass_kg: 2.0,
            initial_water_frac: 0.74,
            area_m2: 0.095,
            half_thickness_m: 0.022,
            usda_t_ref_c: 60.0,
            usda_z_c: 5.5,
            usda_target_dwell_s: 1_650.0,
            maillard_delta_e_min: 18.0,
            k_drip_per_s: 2.4e-4,
            raw_cost_cents_per_kg: 880,
            sell_price_cents_per_kg: 2_600,
        }
    }

    /// Canonical commercial beef roast / braise specification
    /// (USDA FSIS Appendix A 6.5-log Salmonella = `720 s` at `60 C`, `z = 5.5 C`).
    #[must_use]
    pub fn beef_roast_braise() -> Self {
        Self {
            archetype_id: "ARCH-COMBI-BEEF-ROAST-V1".to_string(),
            raw_mass_kg: 3.0,
            initial_water_frac: 0.73,
            area_m2: 0.125,
            half_thickness_m: 0.035,
            usda_t_ref_c: 60.0,
            usda_z_c: 5.5,
            usda_target_dwell_s: 720.0,
            maillard_delta_e_min: 20.0,
            k_drip_per_s: 2.2e-4,
            raw_cost_cents_per_kg: 1_650,
            sell_price_cents_per_kg: 4_400,
        }
    }

    /// Validate physical bounds and Law V-L16 archetype hygiene.
    ///
    /// # Errors
    /// [`QuantizedError`] on invalid physical bounds or Law V-L16 violation.
    pub fn validate(&self) -> Result<(), QuantizedError> {
        validate_archetype_id(&self.archetype_id)?;
        let ok = self.raw_mass_kg.is_finite()
            && self.raw_mass_kg > 0.05
            && self.initial_water_frac.is_finite()
            && self.initial_water_frac > 0.35
            && self.initial_water_frac < 0.90
            && self.area_m2.is_finite()
            && self.area_m2 > 1e-3
            && self.half_thickness_m.is_finite()
            && self.half_thickness_m > 2e-3
            && self.usda_t_ref_c.is_finite()
            && self.usda_z_c.is_finite()
            && self.usda_z_c > 0.5
            && self.usda_target_dwell_s.is_finite()
            && self.usda_target_dwell_s > 0.0
            && self.maillard_delta_e_min.is_finite()
            && self.maillard_delta_e_min >= 0.0
            && self.k_drip_per_s.is_finite()
            && self.k_drip_per_s > 0.0
            && self.raw_cost_cents_per_kg > 0
            && self.sell_price_cents_per_kg > self.raw_cost_cents_per_kg;
        if !ok {
            return Err(QuantizedError::InvalidHeader(
                "non-physical CombiProteinSpec parameter",
            ));
        }
        Ok(())
    }

    /// Smooth thickness-driven duration multiplier (1.0 at the canonical `22 mm` half-thickness
    /// poultry spec). Mixed convective-conductive heating time scales between `L^1` (low Bi)
    /// and `L^2` (high Bi); `L^1.5` bridges both regimes smoothly across thin cutlets and thick
    /// roasts.
    #[must_use]
    pub fn thickness_duration_scale(half_thickness_m: f64) -> f64 {
        let ratio = (half_thickness_m / 0.022).max(0.15);
        det_exp(1.5 * det_ln(ratio)).clamp(0.15, 6.0)
    }

    /// Canonical naive single-stage dry-roast convection baseline (`205 C / 10% RH` chicken,
    /// `200 C / 10% RH` beef) scaled smoothly with `half_thickness_m`, used as the commercial
    /// reference baseline.
    #[must_use]
    pub fn naive_dry_roast_baseline(&self) -> CombiTrajectory {
        if self.usda_target_dwell_s > 1_000.0 {
            let scale = Self::thickness_duration_scale(self.half_thickness_m);
            CombiTrajectory {
                stage1_temp_c: 205.0,
                stage1_rh_pct: 10.0,
                stage1_fan_level: 4,
                stage1_duration_min: (26.0 * scale).clamp(2.0, 240.0),
                stage2_temp_c: 205.0,
                stage2_rh_pct: 10.0,
                stage2_fan_level: 4,
                stage2_duration_min: (10.0 * scale).clamp(1.0, 60.0),
                pull_core_temp_c: 77.0,
                rest_duration_min: 10.0,
            }
        } else {
            let scale = Self::thickness_duration_scale(self.half_thickness_m)
                / Self::thickness_duration_scale(0.035);
            CombiTrajectory {
                stage1_temp_c: 200.0,
                stage1_rh_pct: 10.0,
                stage1_fan_level: 4,
                stage1_duration_min: (46.0 * scale).clamp(2.0, 240.0),
                stage2_temp_c: 200.0,
                stage2_rh_pct: 10.0,
                stage2_fan_level: 4,
                stage2_duration_min: (14.0 * scale).clamp(1.0, 60.0),
                pull_core_temp_c: 74.0,
                rest_duration_min: 15.0,
            }
        }
    }
}

/// Multi-stage combi-oven trajectory control vector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombiTrajectory {
    /// Stage-1 cavity dry-bulb temperature `[degC]` (`85..=230`).
    pub stage1_temp_c: f64,
    /// Stage-1 cavity relative humidity `[%]` (`0..=100`).
    pub stage1_rh_pct: f64,
    /// Stage-1 convection fan speed level (`1..=5`).
    pub stage1_fan_level: u8,
    /// Stage-1 duration `[min]` (`2..=240`).
    pub stage1_duration_min: f64,
    /// Stage-2 browning cavity dry-bulb temperature `[degC]` (`130..=250`).
    pub stage2_temp_c: f64,
    /// Stage-2 browning cavity relative humidity `[%]` (`0..=80`).
    pub stage2_rh_pct: f64,
    /// Stage-2 convection fan speed level (`1..=5`).
    pub stage2_fan_level: u8,
    /// Stage-2 browning duration `[min]` (`1..=60`).
    pub stage2_duration_min: f64,
    /// Core pull temperature setpoint `[degC]` (`60..=84`).
    pub pull_core_temp_c: f64,
    /// Resting carryover duration outside oven `[min]` (`5..=25`).
    pub rest_duration_min: f64,
}

impl CombiTrajectory {
    /// Clamp trajectory coordinates to physical commercial combi-oven bounds.
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            stage1_temp_c: self.stage1_temp_c.clamp(85.0, 230.0),
            stage1_rh_pct: self.stage1_rh_pct.clamp(0.0, 100.0),
            stage1_fan_level: self.stage1_fan_level.clamp(1, 5),
            stage1_duration_min: self.stage1_duration_min.clamp(2.0, 240.0),
            stage2_temp_c: self.stage2_temp_c.clamp(130.0, 250.0),
            stage2_rh_pct: self.stage2_rh_pct.clamp(0.0, 80.0),
            stage2_fan_level: self.stage2_fan_level.clamp(1, 5),
            stage2_duration_min: self.stage2_duration_min.clamp(1.0, 60.0),
            pull_core_temp_c: self.pull_core_temp_c.clamp(60.0, 84.0),
            rest_duration_min: self.rest_duration_min.clamp(5.0, 25.0),
        }
    }
}

/// Parameter-uncertainty perturbation applied during CVaR evaluation (`KM7.2` posterior).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombiPerturbation {
    /// Multiplier on convective heat transfer coefficient `h`.
    pub h_mult: f64,
    /// Multiplier on internal food thermal conductivity `k`.
    pub k_mult: f64,
    /// Multiplier on evaporation & myofibrillar drip mass-loss rates.
    pub loss_mult: f64,
    /// Additive cavity dry-bulb calibration bias `[degC]`.
    pub t_cav_offset_c: f64,
}

/// Canonical 9-scenario calibrated parameter uncertainty ensemble for CVaR screening.
pub const COMBI_CVAR_ENSEMBLE: [CombiPerturbation; 9] = [
    CombiPerturbation {
        h_mult: 1.00,
        k_mult: 1.00,
        loss_mult: 1.00,
        t_cav_offset_c: 0.0,
    },
    CombiPerturbation {
        h_mult: 0.92,
        k_mult: 0.94,
        loss_mult: 1.08,
        t_cav_offset_c: -2.5,
    },
    CombiPerturbation {
        h_mult: 1.08,
        k_mult: 1.06,
        loss_mult: 1.10,
        t_cav_offset_c: 2.5,
    },
    CombiPerturbation {
        h_mult: 0.92,
        k_mult: 1.04,
        loss_mult: 0.92,
        t_cav_offset_c: -2.0,
    },
    CombiPerturbation {
        h_mult: 1.08,
        k_mult: 0.94,
        loss_mult: 1.08,
        t_cav_offset_c: 2.0,
    },
    CombiPerturbation {
        h_mult: 0.95,
        k_mult: 0.94,
        loss_mult: 1.12,
        t_cav_offset_c: -1.5,
    },
    CombiPerturbation {
        h_mult: 1.05,
        k_mult: 1.06,
        loss_mult: 0.90,
        t_cav_offset_c: 1.5,
    },
    CombiPerturbation {
        h_mult: 0.94,
        k_mult: 0.96,
        loss_mult: 1.06,
        t_cav_offset_c: 2.0,
    },
    CombiPerturbation {
        h_mult: 1.04,
        k_mult: 0.95,
        loss_mult: 1.10,
        t_cav_offset_c: -2.0,
    },
];

/// Result of simulating one combi-oven trajectory with exact `G0` mass/energy conservation audit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombiSimOutcome {
    /// Finished edible mass fraction in parts-per-million (`1_000_000 = 100%`).
    pub cook_yield_ppm: i64,
    /// Finished edible batch mass `[Mg]` (`1_000_000 = 1 kg`).
    pub edible_mass_mg: i64,
    /// Evaporative moisture loss `[Mg]`.
    pub evap_loss_mg: i64,
    /// Myofibrillar denaturation drip loss `[Mg]`.
    pub drip_loss_mg: i64,
    /// Peak core temperature reached across cook + carryover rest `[DecidegF]`.
    pub peak_core_decidegf: i64,
    /// Integrated USDA FSIS Appendix A equivalent pasteurization dwell `P_{T_ref}^z` `[s]`.
    pub lethality_eq_s: f64,
    /// Surface Arrhenius Maillard browning `Delta_E`.
    pub maillard_delta_e: f64,
    /// Total elapsed cook + rest time `[s]`.
    pub total_time_s: f64,
    /// `G0` relative total mass conservation residual (`< 1e-12`).
    pub mass_conservation_rel: f64,
    /// `G0` relative total enthalpy conservation residual (`< 1e-12`).
    pub energy_conservation_rel: f64,
    /// `true` iff both USDA lethality and Maillard browning constraints are satisfied.
    pub feasible: bool,
}

/// Simulate a 3-node conservation-exact porous protein trajectory (thin 6% crust skin,
/// 29% mid-cortex, 65% deep core) with steam condensation, cavity radiation, capillary
/// moisture wicking, porous surface evaporation, myofibrillar drip shrinkage, USDA FSIS
/// Appendix A lethality, and Arrhenius Maillard browning.
///
/// # Errors
/// [`QuantizedError`] if `spec` is invalid.
#[allow(clippy::too_many_lines)]
pub fn simulate_combi_trajectory(
    spec: &CombiProteinSpec,
    traj: CombiTrajectory,
    pert: CombiPerturbation,
) -> Result<CombiSimOutcome, QuantizedError> {
    spec.validate()?;
    let tr = traj.clamped();

    let m0 = spec.raw_mass_kg;
    let w0 = spec.initial_water_frac;
    let frac = [0.06_f64, 0.29_f64, 0.65_f64];
    let m_dry = [
        m0 * (1.0 - w0) * frac[0],
        m0 * (1.0 - w0) * frac[1],
        m0 * (1.0 - w0) * frac[2],
    ];
    let mut m_w = [m0 * w0 * frac[0], m0 * w0 * frac[1], m0 * w0 * frac[2]];
    let mut t_n = [4.0_f64, 4.0_f64, 4.0_f64];

    let cp_dry = 1_700.0_f64;
    let cp_w = WATER_CP_J_PER_KG_K;
    let h_fg = 2.26e6_f64;
    let area = spec.area_m2;
    let l_half = spec.half_thickness_m;

    let enthalpy_of = |temps: &[f64; 3], waters: &[f64; 3]| -> f64 {
        (m_dry[0] * cp_dry + waters[0] * cp_w) * temps[0]
            + (m_dry[1] * cp_dry + waters[1] * cp_w) * temps[1]
            + (m_dry[2] * cp_dry + waters[2] * cp_w) * temps[2]
    };

    let e_init = enthalpy_of(&t_n, &m_w);
    let mut e_in_j = 0.0_f64;
    let mut e_out_latent_j = 0.0_f64;
    let mut e_out_sens_j = 0.0_f64;
    let mut evap_kg = 0.0_f64;
    let mut drip_kg = 0.0_f64;
    let mut lethality_s = 0.0_f64;
    let mut maillard = 0.0_f64;
    let mut peak_core_c = t_n[2];

    let dt = 5.0_f64;
    let t_s1 = tr.stage1_duration_min * 60.0;
    let t_s2 = t_s1 + tr.stage2_duration_min * 60.0;
    let rest_s = tr.rest_duration_min * 60.0;

    let mut pulled = false;
    let mut rest_elapsed = 0.0_f64;
    let mut t = 0.0_f64;
    let max_steps = 4_000_usize;

    for _ in 0..max_steps {
        let (t_cav, rh, fan) = if !pulled {
            if t < t_s1 {
                (
                    tr.stage1_temp_c + pert.t_cav_offset_c,
                    tr.stage1_rh_pct / 100.0,
                    f64::from(tr.stage1_fan_level),
                )
            } else if t < t_s2 {
                (
                    tr.stage2_temp_c + pert.t_cav_offset_c,
                    tr.stage2_rh_pct / 100.0,
                    f64::from(tr.stage2_fan_level),
                )
            } else {
                pulled = true;
                continue;
            }
        } else {
            if rest_elapsed >= rest_s {
                break;
            }
            rest_elapsed += dt;
            (24.0, 0.45, 0.0)
        };

        let c_n = [
            m_dry[0] * cp_dry + m_w[0] * cp_w,
            m_dry[1] * cp_dry + m_w[1] * cp_w,
            m_dry[2] * cp_dry + m_w[2] * cp_w,
        ];
        let w_n = [
            m_w[0] / (m_dry[0] + m_w[0]).max(1e-9),
            m_w[1] / (m_dry[1] + m_w[1]).max(1e-9),
            m_w[2] / (m_dry[2] + m_w[2]).max(1e-9),
        ];

        let (h_dry, h_eff, p_cav_v) = if !pulled {
            let p_cav = rh * sat_vapor_pressure_pa(t_cav.min(102.0));
            let p_surf_sat = sat_vapor_pressure_pa(t_n[0].min(100.0));
            let h_d = (20.0 + 9.0 * fan) * pert.h_mult;
            let h_cond = if p_cav > p_surf_sat && rh > 0.40 {
                110.0 * ((p_cav - p_surf_sat) / 28_000.0).min(1.0) * rh
            } else {
                0.0
            };
            let t_cav_k = t_cav + 273.15;
            let t_s_k = t_n[0] + 273.15;
            let h_rad = 0.85
                * STEFAN_BOLTZMANN
                * (t_cav_k + t_s_k)
                * (t_cav_k * t_cav_k + t_s_k * t_s_k)
                * (1.0 - 0.35 * rh);
            (h_d, h_d + h_cond + h_rad, p_cav)
        } else {
            let p_cav = rh * sat_vapor_pressure_pa(t_cav);
            let h_d = 7.5 * pert.h_mult;
            (h_d, h_d, p_cav)
        };

        let k01 = (0.16 + 0.48 * 0.5 * (w_n[0] + w_n[1])) * pert.k_mult;
        let k12 = (0.18 + 0.48 * 0.5 * (w_n[1] + w_n[2])) * pert.k_mult;
        let g01 = area * k01 / (0.22 * l_half).max(1e-4);
        let g12 = area * k12 / (0.55 * l_half).max(1e-4);

        let dm_wick = if w_n[1] > w_n[0] && m_w[1] > 0.30 * frac[1] * m0 {
            (4.5e-5 * area * (w_n[1] - w_n[0]) * m0 * dt).min(0.10 * (m_w[1] - 0.30 * frac[1] * m0))
        } else {
            0.0
        };

        let a_w = (w_n[0] / (w_n[0] + 0.07)).min(0.995);
        let p_surf_v = a_w * sat_vapor_pressure_pa(t_n[0].min(108.0));
        let dp_v = (p_surf_v - p_cav_v).max(0.0);
        let dry_throttle = ((w_n[0] - 0.08) / 0.40).clamp(0.08, 1.0);
        let hm = if !pulled {
            6.5e-8 * (h_dry / 40.0)
        } else {
            1.0e-8
        } * dry_throttle
            * pert.loss_mult;
        let dm_evap = (hm * area * dp_v * dt).min((m_w[0] - 0.06 * m_dry[0]).max(0.0) * 0.25);

        let mut dm_drip = [0.0_f64; 3];
        for i in 0..3 {
            let tc = t_n[i];
            let rate = if tc <= 56.0 {
                0.0
            } else {
                let x = ((tc - 69.0) / 6.5).clamp(-20.0, 20.0);
                let sig = 1.0 / (1.0 + det_exp(-x));
                spec.k_drip_per_s * sig * (1.0 + 0.05 * (tc - 72.0).max(0.0))
            };
            let free_i = (m_w[i] - 0.32 * frac[i] * m0).max(0.0);
            dm_drip[i] = (rate * free_i * pert.loss_mult * dt).min(free_i * 0.20);
        }

        let q_conv = h_eff * area * (t_cav - t_n[0]) * dt;
        let q_evap = dm_evap * h_fg;
        let q01 = g01 * (t_n[0] - t_n[1]) * dt;
        let q12 = g12 * (t_n[1] - t_n[2]) * dt;
        let q_wick = dm_wick * cp_w * t_n[1];
        let q_sens_evap = dm_evap * cp_w * t_n[0];
        let q_sens_drip = [
            dm_drip[0] * cp_w * t_n[0],
            dm_drip[1] * cp_w * t_n[1],
            dm_drip[2] * cp_w * t_n[2],
        ];

        let e_old = [c_n[0] * t_n[0], c_n[1] * t_n[1], c_n[2] * t_n[2]];
        let m_w_new = [
            m_w[0] + dm_wick - dm_evap - dm_drip[0],
            m_w[1] - dm_wick - dm_drip[1],
            m_w[2] - dm_drip[2],
        ];
        let e_new = [
            e_old[0] + q_conv - q_evap - q01 + q_wick - q_sens_evap - q_sens_drip[0],
            e_old[1] + q01 - q12 - q_wick - q_sens_drip[1],
            e_old[2] + q12 - q_sens_drip[2],
        ];
        for i in 0..3 {
            m_w[i] = m_w_new[i];
            let c_new = m_dry[i] * cp_dry + m_w[i] * cp_w;
            t_n[i] = e_new[i] / c_new;
        }
        if t_n[2] > peak_core_c {
            peak_core_c = t_n[2];
        }
        evap_kg += dm_evap;
        drip_kg += dm_drip[0] + dm_drip[1] + dm_drip[2];
        e_in_j += q_conv;
        e_out_latent_j += q_evap;
        e_out_sens_j += q_sens_evap + q_sens_drip[0] + q_sens_drip[1] + q_sens_drip[2];

        if t_n[2] >= 54.0 {
            let expo = ((t_n[2] - spec.usda_t_ref_c) / spec.usda_z_c).min(8.0);
            lethality_s += dt * det_pow10(expo);
        }
        if t_n[0] > 102.0 {
            let t_k = t_n[0] + 273.15;
            let dry_fac = ((1.0 - 0.85 * rh.min(1.0)) * (1.0 - w_n[0]).max(0.10)).max(0.02);
            let k_m = 4.0e11 * det_exp(-11_500.0 / t_k) * dry_fac;
            maillard = (maillard + k_m * dt).min(60.0);
        }

        t += dt;
        if !pulled
            && t >= t_s1
            && t_n[2] >= tr.pull_core_temp_c
            && maillard >= spec.maillard_delta_e_min
        {
            pulled = true;
        }
    }

    let edible_kg = m_dry[0] + m_dry[1] + m_dry[2] + m_w[0] + m_w[1] + m_w[2];
    let mass_res = ((edible_kg + evap_kg + drip_kg) - m0).abs() / m0;
    let e_final = enthalpy_of(&t_n, &m_w);
    let e_scale = e_in_j.abs().max((e_final - e_init).abs()).max(1.0);
    let energy_res =
        ((e_final - e_init) - (e_in_j - e_out_latent_j - e_out_sens_j)).abs() / e_scale;

    let cook_yield_ppm = ((edible_kg / m0) * 1_000_000.0).round_ties_even() as i64;
    let feasible = lethality_s >= spec.usda_target_dwell_s && maillard >= spec.maillard_delta_e_min;

    Ok(CombiSimOutcome {
        cook_yield_ppm,
        edible_mass_mg: (edible_kg * 1_000_000.0).round_ties_even() as i64,
        evap_loss_mg: (evap_kg * 1_000_000.0).round_ties_even() as i64,
        drip_loss_mg: (drip_kg * 1_000_000.0).round_ties_even() as i64,
        peak_core_decidegf: (c_to_f(peak_core_c) * 10.0).round_ties_even() as i64,
        lethality_eq_s: lethality_s,
        maillard_delta_e: maillard,
        total_time_s: t,
        mass_conservation_rel: mass_res,
        energy_conservation_rel: energy_res,
        feasible,
    })
}

/// CVaR robustness summary for one combi trajectory evaluated across [`COMBI_CVAR_ENSEMBLE`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombiCvarMetrics {
    /// Nominal trajectory outcome (`pert = identity`).
    pub nominal: CombiSimOutcome,
    /// Lower-tail CVaR (`alpha = 2/9`, mean of 2 worst yields across 9 uncertainty scenarios) `[Ppm]`.
    pub cvar_cook_yield_ppm: i64,
    /// Worst-case (minimum) USDA FSIS Appendix A lethality across all 9 scenarios `[s]`.
    pub worst_case_lethality_eq_s: f64,
    /// Worst-case (minimum) Arrhenius Maillard browning `Delta_E` across all 9 scenarios.
    pub worst_case_maillard_delta_e: f64,
    /// Maximum `G0` mass conservation residual across all 9 scenarios.
    pub max_mass_conservation_rel: f64,
    /// Maximum `G0` energy conservation residual across all 9 scenarios.
    pub max_energy_conservation_rel: f64,
    /// `true` iff EVERY uncertainty scenario satisfies both USDA lethality and Maillard `Delta_E`.
    pub robust_feasible: bool,
}

/// Evaluate a combi trajectory across all 9 calibrated CVaR parameter uncertainty scenarios.
///
/// # Errors
/// [`QuantizedError`] on invalid `spec`.
pub fn evaluate_combi_cvar(
    spec: &CombiProteinSpec,
    traj: CombiTrajectory,
) -> Result<CombiCvarMetrics, QuantizedError> {
    let nominal = simulate_combi_trajectory(spec, traj, COMBI_CVAR_ENSEMBLE[0])?;
    let mut yields = [0_i64; 9];
    let mut min_leth = nominal.lethality_eq_s;
    let mut min_mail = nominal.maillard_delta_e;
    let mut max_m_res = nominal.mass_conservation_rel;
    let mut max_e_res = nominal.energy_conservation_rel;
    let mut all_feasible = nominal.feasible;
    yields[0] = nominal.cook_yield_ppm;

    for (idx, &pert) in COMBI_CVAR_ENSEMBLE.iter().enumerate().skip(1) {
        let o = simulate_combi_trajectory(spec, traj, pert)?;
        yields[idx] = o.cook_yield_ppm;
        if o.lethality_eq_s < min_leth {
            min_leth = o.lethality_eq_s;
        }
        if o.maillard_delta_e < min_mail {
            min_mail = o.maillard_delta_e;
        }
        if o.mass_conservation_rel > max_m_res {
            max_m_res = o.mass_conservation_rel;
        }
        if o.energy_conservation_rel > max_e_res {
            max_e_res = o.energy_conservation_rel;
        }
        all_feasible = all_feasible && o.feasible;
    }
    yields.sort_unstable();
    // Lower-tail CVaR over the worst 2 of 9 scenarios (~22% tail).
    let cvar_cook_yield_ppm = (yields[0] + yields[1]) / 2;

    Ok(CombiCvarMetrics {
        nominal,
        cvar_cook_yield_ppm,
        worst_case_lethality_eq_s: min_leth,
        worst_case_maillard_delta_e: min_mail,
        max_mass_conservation_rel: max_m_res,
        max_energy_conservation_rel: max_e_res,
        robust_feasible: all_feasible,
    })
}

/// Complete yield-adjusted COGS optimization report emitted in exact FLDT integer units.
#[derive(Debug, Clone, PartialEq)]
pub struct CombiYieldOptimizationReport {
    /// Law V-L16 clean archetype identifier.
    pub archetype_id: String,
    /// Explicit non-commitment flag (`false` for `WhatIfProjection` planning screens).
    pub is_commitment: bool,
    /// Non-waivable regulatory boundary string.
    pub haccp_disclaimer: String,
    /// Naive dry-roast baseline trajectory.
    pub baseline_trajectory: CombiTrajectory,
    /// Baseline CVaR evaluation.
    pub baseline_cvar: CombiCvarMetrics,
    /// Optimized multi-stage combi trajectory.
    pub optimized_trajectory: CombiTrajectory,
    /// Optimized CVaR evaluation.
    pub optimized_cvar: CombiCvarMetrics,
    /// Nominal edible cook-yield improvement `[Ppm]` (`optimized - baseline`).
    pub yield_gain_ppm: i64,
    /// CVaR lower-tail edible cook-yield improvement `[Ppm]`.
    pub cvar_yield_gain_ppm: i64,
    /// Edible batch mass reclaimed vs baseline `[Mg]`.
    pub edible_mass_gain_mg: i64,
    /// Baseline yield-adjusted edible COGS `[cents / kg finished]`.
    pub baseline_edible_cogs_cents_per_kg: i64,
    /// Optimized yield-adjusted edible COGS `[cents / kg finished]`.
    pub optimized_edible_cogs_cents_per_kg: i64,
    /// Relative edible COGS reduction `[Bps]` (`10_000 = 100%`).
    pub cogs_savings_bps: i64,
    /// Gross-margin lift on finished edible revenue `[Bps]`.
    pub gross_margin_lift_bps: i64,
    /// Total CVaR trajectory evaluations consumed (strictly bounded under RULE 1.1).
    pub evaluations_used: usize,
}

impl CombiYieldOptimizationReport {
    /// Always `false`: optimization outputs are planning screens, never binding commitments.
    #[must_use]
    pub const fn is_commitment(&self) -> bool {
        self.is_commitment
    }

    /// Nominal in-oven cook duration (excluding carryover rest) for the baseline `[min]`.
    #[must_use]
    pub fn baseline_cook_min(&self) -> f64 {
        (self.baseline_cvar.nominal.total_time_s
            - self.baseline_trajectory.rest_duration_min * 60.0)
            .max(0.0)
            / 60.0
    }

    /// Nominal in-oven cook duration (excluding carryover rest) for the optimized trajectory `[min]`.
    #[must_use]
    pub fn optimized_cook_min(&self) -> f64 {
        (self.optimized_cvar.nominal.total_time_s
            - self.optimized_trajectory.rest_duration_min * 60.0)
            .max(0.0)
            / 60.0
    }

    /// Render canonical JSON summary (zero `serde`).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(896);
        out.push_str("{\"schema\":\"fldt.physics.combi_yield_opt.v1\",\"archetype_id\":");
        push_escaped_json_str(&mut out, &self.archetype_id);
        let _ = write!(
            out,
            ",\"is_commitment\":{},\"haccp_disclaimer\":",
            self.is_commitment
        );
        push_escaped_json_str(&mut out, &self.haccp_disclaimer);
        let _ = write!(
            out,
            ",\"baseline_cook_min\":{:.2},\"optimized_cook_min\":{:.2},\"baseline_yield_ppm\":{},\"optimized_yield_ppm\":{},\"cvar_optimized_yield_ppm\":{},\"yield_gain_ppm\":{},\"cvar_yield_gain_ppm\":{},\"edible_mass_gain_mg\":{},\"baseline_edible_cogs_cents_per_kg\":{},\"optimized_edible_cogs_cents_per_kg\":{},\"cogs_savings_bps\":{},\"gross_margin_lift_bps\":{},\"peak_core_decidegf\":{},\"worst_case_lethality_eq_s\":{:.2},\"worst_case_maillard_delta_e\":{:.2},\"g0_max_mass_res\":{:.3e},\"g0_max_energy_res\":{:.3e},\"robust_feasible\":{},\"evaluations_used\":{}}}",
            self.baseline_cook_min(),
            self.optimized_cook_min(),
            self.baseline_cvar.nominal.cook_yield_ppm,
            self.optimized_cvar.nominal.cook_yield_ppm,
            self.optimized_cvar.cvar_cook_yield_ppm,
            self.yield_gain_ppm,
            self.cvar_yield_gain_ppm,
            self.edible_mass_gain_mg,
            self.baseline_edible_cogs_cents_per_kg,
            self.optimized_edible_cogs_cents_per_kg,
            self.cogs_savings_bps,
            self.gross_margin_lift_bps,
            self.optimized_cvar.nominal.peak_core_decidegf,
            self.optimized_cvar.worst_case_lethality_eq_s,
            self.optimized_cvar.worst_case_maillard_delta_e,
            self.optimized_cvar.max_mass_conservation_rel,
            self.optimized_cvar.max_energy_conservation_rel,
            self.optimized_cvar.robust_feasible,
            self.evaluations_used,
        );
        out
    }
}

/// Deterministic two-stage derivative-free + surrogate-guided CVaR optimizer for
/// multi-stage combi-oven cook-yield COGS maximization.
///
/// Stage A explores a structured low-discrepancy design space spanning gentle humid
/// cooking (`88..=135 C`, `65..=98% RH`) plus crisp high-heat dry browning (`215..=245 C`,
/// `5..=15% RH`). Stage B refines the best CVaR-feasible elite candidates via coordinate
/// pattern search over `(stage1_temp_c, stage1_rh_pct, stage1_duration_min, stage2_temp_c,
/// stage2_duration_min, pull_core_temp_c)`.
///
/// # Errors
/// [`QuantizedError`] if `spec` is invalid or no CVaR-feasible trajectory exists.
#[allow(clippy::too_many_lines)]
pub fn optimize_combi_cook_yield(
    spec: &CombiProteinSpec,
) -> Result<CombiYieldOptimizationReport, QuantizedError> {
    spec.validate()?;
    let baseline_traj = spec.naive_dry_roast_baseline();
    let baseline_cvar = evaluate_combi_cvar(spec, baseline_traj)?;

    let dur_scale = CombiProteinSpec::thickness_duration_scale(spec.half_thickness_m);

    // Deterministic Stage-A exploration over multi-stage combi regimes.
    let mut best: Option<(CombiTrajectory, CombiCvarMetrics)> = None;
    let mut evals = 1_usize;

    let consider = |cand: CombiTrajectory,
                    best_slot: &mut Option<(CombiTrajectory, CombiCvarMetrics)>,
                    counter: &mut usize|
     -> Result<(), QuantizedError> {
        let clamped = cand.clamped();
        let metrics = evaluate_combi_cvar(spec, clamped)?;
        *counter += 1;
        if metrics.robust_feasible {
            let better = best_slot.as_ref().is_none_or(|(_, prev)| {
                metrics.cvar_cook_yield_ppm > prev.cvar_cook_yield_ppm
                    || (metrics.cvar_cook_yield_ppm == prev.cvar_cook_yield_ppm
                        && metrics.nominal.cook_yield_ppm > prev.nominal.cook_yield_ppm)
            });
            if better {
                *best_slot = Some((clamped, metrics));
            }
        }
        Ok(())
    };

    // Structured multi-fidelity Latin sweep across humid Stage 1 + dry Maillard Stage 2.
    let s1_temps = [90.0_f64, 102.0, 115.0, 130.0];
    let s1_rhs = [75.0_f64, 88.0, 96.0];
    let s1_durs_base = [16.0_f64, 21.0, 27.0];
    let s2_configs = [
        (230.0_f64, 5.0_f64, 4_u8, 6.0_f64),
        (240.0_f64, 5.0_f64, 5_u8, 8.0_f64),
    ];
    for &t1 in &s1_temps {
        for &rh1 in &s1_rhs {
            for &d1_b in &s1_durs_base {
                let d1 = d1_b * dur_scale;
                for &(t2, rh2, fan2, d2_b) in &s2_configs {
                    let cand = CombiTrajectory {
                        stage1_temp_c: t1,
                        stage1_rh_pct: rh1,
                        stage1_fan_level: 2,
                        stage1_duration_min: d1,
                        stage2_temp_c: t2,
                        stage2_rh_pct: rh2,
                        stage2_fan_level: fan2,
                        stage2_duration_min: (d2_b * (0.85 + 0.15 * dur_scale)).clamp(2.0, 30.0),
                        pull_core_temp_c: if spec.usda_target_dwell_s > 1_000.0 {
                            68.0
                        } else {
                            64.0
                        },
                        rest_duration_min: 14.0,
                    };
                    consider(cand, &mut best, &mut evals)?;
                }
            }
        }
    }

    // Stage-B coordinate pattern-search local refinement around the Stage-A CVaR champion.
    for step_scale in [1.0_f64, 0.5_f64] {
        let Some((center, _)) = best else {
            break;
        };
        let neighbors = [
            CombiTrajectory {
                stage1_temp_c: center.stage1_temp_c - 6.0 * step_scale,
                ..center
            },
            CombiTrajectory {
                stage1_temp_c: center.stage1_temp_c + 6.0 * step_scale,
                ..center
            },
            CombiTrajectory {
                stage1_rh_pct: center.stage1_rh_pct + 6.0 * step_scale,
                ..center
            },
            CombiTrajectory {
                stage1_duration_min: center.stage1_duration_min - 3.0 * dur_scale * step_scale,
                ..center
            },
            CombiTrajectory {
                stage1_duration_min: center.stage1_duration_min + 3.0 * dur_scale * step_scale,
                ..center
            },
            CombiTrajectory {
                stage2_duration_min: center.stage2_duration_min - 1.5 * step_scale,
                ..center
            },
            CombiTrajectory {
                stage2_duration_min: center.stage2_duration_min + 1.5 * step_scale,
                ..center
            },
            CombiTrajectory {
                pull_core_temp_c: center.pull_core_temp_c - 2.0 * step_scale,
                ..center
            },
            CombiTrajectory {
                pull_core_temp_c: center.pull_core_temp_c + 2.0 * step_scale,
                ..center
            },
            CombiTrajectory {
                stage1_fan_level: center.stage1_fan_level.saturating_sub(1).max(1),
                ..center
            },
        ];
        for n_cand in neighbors {
            consider(n_cand, &mut best, &mut evals)?;
        }
    }

    let (opt_traj, opt_cvar) = best.ok_or(QuantizedError::DoeGenerationFailed(
        "no CVaR-feasible combi trajectory met USDA lethality and Maillard constraints".to_string(),
    ))?;

    let base_y = baseline_cvar.nominal.cook_yield_ppm.max(1);
    let opt_y = opt_cvar.nominal.cook_yield_ppm.max(1);
    let yield_gain_ppm = opt_y - base_y;
    let cvar_yield_gain_ppm = opt_cvar.cvar_cook_yield_ppm - baseline_cvar.cvar_cook_yield_ppm;
    let edible_mass_gain_mg =
        opt_cvar.nominal.edible_mass_mg - baseline_cvar.nominal.edible_mass_mg;

    // Exact integer yield-adjusted COGS [cents/kg edible] = raw_cost * 1_000_000 / yield_ppm.
    let base_cogs = ((i128::from(spec.raw_cost_cents_per_kg) * 1_000_000 + i128::from(base_y / 2))
        / i128::from(base_y)) as i64;
    let opt_cogs = ((i128::from(spec.raw_cost_cents_per_kg) * 1_000_000 + i128::from(opt_y / 2))
        / i128::from(opt_y)) as i64;
    let cogs_savings_bps = if base_cogs > 0 {
        ((i128::from(base_cogs - opt_cogs) * 10_000 + i128::from(base_cogs / 2))
            / i128::from(base_cogs)) as i64
    } else {
        0
    };
    let gross_margin_lift_bps = if spec.sell_price_cents_per_kg > 0 {
        ((i128::from(base_cogs - opt_cogs) * 10_000 + i128::from(spec.sell_price_cents_per_kg / 2))
            / i128::from(spec.sell_price_cents_per_kg)) as i64
    } else {
        0
    };

    Ok(CombiYieldOptimizationReport {
        archetype_id: spec.archetype_id.clone(),
        is_commitment: false,
        haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
        baseline_trajectory: baseline_traj,
        baseline_cvar,
        optimized_trajectory: opt_traj,
        optimized_cvar: opt_cvar,
        yield_gain_ppm,
        cvar_yield_gain_ppm,
        edible_mass_gain_mg,
        baseline_edible_cogs_cents_per_kg: base_cogs,
        optimized_edible_cogs_cents_per_kg: opt_cogs,
        cogs_savings_bps,
        gross_margin_lift_bps,
        evaluations_used: evals,
    })
}

// ============================================================================
// Pillar 2: Walk-In v2 + Ice-Bath T-1/T-0 Spread Optimizer (KM2.3 + CVaR)
// ============================================================================

/// Scheduled electric or hot-gas evaporator defrost window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefrostWindow {
    /// Start minute relative to start of cooling shift (`0..=1440`).
    pub start_min: i64,
    /// Duration of defrost cycle `[min]` (evaporator cooling = 0 W during window).
    pub duration_min: i64,
    /// Net electric/hot-gas defrost heat bleed into box air `[W]`.
    pub heater_bleed_w: i64,
}

/// Air-cooled commercial ice-machine rating specification (`KM2.3` ambient derating).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IceMachineSpec {
    /// AHRI 810 nameplate ice harvest at `70 F` air / `50 F` water `[lb / 24h]`.
    pub rated_harvest_lb_per_day: f64,
    /// Usable fraction of daily bin harvest reserved for Stage-1 ice-bath pre-chill `(0, 1]`.
    pub bath_allocation_fraction: f64,
    /// Ice-bath thermal utilization efficiency (accounting for tub ambient loss, default `0.80`).
    pub bath_thermal_efficiency: f64,
}

/// Air-cooled ice-machine ambient derating result (`25–40%` drop at `95 F` ambient).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IceHarvestBudget {
    /// Dimensionless derating multiplier in `[0.45, 1.05]`.
    pub derate_factor: f64,
    /// Fractional harvest loss vs AHRI 70/50 nameplate (`1.0 - derate_factor`).
    pub harvest_drop_fraction: f64,
    /// Derated total daily ice harvest `[kg / day]`.
    pub derated_daily_harvest_kg: f64,
    /// Usable Stage-1 ice-bath budget `[kg]`.
    pub usable_bath_ice_kg: f64,
}

/// Compute `KM2.3` air-cooled ice-machine harvest derating at `(ambient_temp_f, water_temp_f)`.
///
/// At `95 F` kitchen air and `65–70 F` supply water, PR-EOS condensing head rise reduces
/// volumetric harvest capacity by `~35–39%` (inside the physical `25–40%` commercial band).
///
/// # Errors
/// [`QuantizedError`] if inputs are non-finite or non-physical.
pub fn ice_machine_derated_harvest_kg(
    machine: &IceMachineSpec,
    ambient_temp_f: f64,
    water_temp_f: f64,
) -> Result<IceHarvestBudget, QuantizedError> {
    if !machine.rated_harvest_lb_per_day.is_finite()
        || machine.rated_harvest_lb_per_day < 0.0
        || !machine.bath_allocation_fraction.is_finite()
        || machine.bath_allocation_fraction <= 0.0
        || machine.bath_allocation_fraction > 1.0
        || !machine.bath_thermal_efficiency.is_finite()
        || machine.bath_thermal_efficiency <= 0.1
        || machine.bath_thermal_efficiency > 1.0
        || !ambient_temp_f.is_finite()
        || !water_temp_f.is_finite()
    {
        return Err(QuantizedError::InvalidHeader(
            "non-physical ice-machine specification or ambient temperature",
        ));
    }
    let derate_factor =
        (1.0 - 0.0125 * (ambient_temp_f - 70.0) - 0.004 * (water_temp_f - 50.0)).clamp(0.45, 1.05);
    let derated_daily_harvest_kg = machine.rated_harvest_lb_per_day * LB_TO_KG * derate_factor;
    let usable_bath_ice_kg = derated_daily_harvest_kg * machine.bath_allocation_fraction;
    Ok(IceHarvestBudget {
        derate_factor,
        harvest_drop_fraction: (1.0 - derate_factor).max(0.0),
        derated_daily_harvest_kg,
        usable_bath_ice_kg,
    })
}

/// Exact ice mass `[kg]` required to pre-chill `food_mass_kg` by `delta_temp_f` in an ice bath.
#[must_use]
pub fn ice_bath_required_kg(
    food_mass_kg: f64,
    delta_temp_f: f64,
    bath_thermal_efficiency: f64,
) -> f64 {
    if food_mass_kg <= 0.0 || delta_temp_f <= 0.0 || bath_thermal_efficiency <= 0.0 {
        return 0.0;
    }
    let delta_k = delta_temp_f * (5.0 / 9.0);
    let q_food_j = food_mass_kg * 3_650.0 * delta_k;
    q_food_j / (bath_thermal_efficiency * ICE_BATH_EFFECTIVE_J_PER_KG)
}

/// Complete Walk-In v2 + Ice-Bath optimization problem configuration (`KM2.3` + `KM7.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInV2Config {
    /// Law V-L16 clean archetype ID.
    pub archetype_id: String,
    /// Total menu hot-load volume expressed in 4"-deep GN 1/1 pan equivalents (`1..=30`).
    pub total_4in_pan_equivalents: i64,
    /// Raw hot-food temperature leaving cook line `[DecidegF]` (e.g., `1600` = `160.0 F`).
    pub raw_entry_decidegf: i64,
    /// Forecasted kitchen ambient temperature `[DecidegF]` (e.g., `950` = `95.0 F`).
    pub kitchen_ambient_decidegf: i64,
    /// Supply water temperature into air-cooled ice machine `[DecidegF]` (e.g., `680` = `68.0 F`).
    pub supply_water_decidegf: i64,
    /// Door-opening traffic `[min / hr]`.
    pub door_open_min_per_hr: i64,
    /// Rated evaporator cooling capacity at clean 75 F design ambient `[Btu/hr]`.
    pub rated_evap_capacity_btu_hr: i64,
    /// Calibrated condenser coil fouling fractional degradation (`0.0..=0.50`, e.g., `0.25` = `+25%`).
    pub condenser_fouling_frac: f64,
    /// Initial evaporator frost film accumulation `[kg]` prior to shift.
    pub initial_frost_mass_kg: f64,
    /// Scheduled electric/hot-gas defrost windows across the 12-hour shift.
    pub defrost_windows: Vec<DefrostWindow>,
    /// On-site air-cooled ice machine serving Stage-1 ice-bath pre-chill.
    pub ice_machine: IceMachineSpec,
    /// Optional hard minimum ice-bath pre-chill drop `[DecidegF]` (e.g., `0` normally,
    /// or positive to test planted-negative infeasible ice-harvest budgets).
    pub min_required_ice_drop_decidegf: i64,
}

impl WalkInV2Config {
    /// Canonical `95 F` summer commissary Walk-In v2 scenario (`+25%` condenser fouling,
    /// two defrost windows, 500 lb/day rated air-cooled ice machine, 25 hot 4"-equiv pans).
    #[must_use]
    pub fn summer_95f_commissary() -> Self {
        Self {
            archetype_id: WALKIN_V2_ARCHETYPE_ID.to_string(),
            total_4in_pan_equivalents: 25,
            raw_entry_decidegf: 1_550,
            kitchen_ambient_decidegf: 950,
            supply_water_decidegf: 680,
            door_open_min_per_hr: 10,
            rated_evap_capacity_btu_hr: 18_000,
            condenser_fouling_frac: 0.25,
            initial_frost_mass_kg: 0.35,
            defrost_windows: vec![
                DefrostWindow {
                    start_min: 180,
                    duration_min: 20,
                    heater_bleed_w: 220,
                },
                DefrostWindow {
                    start_min: 540,
                    duration_min: 20,
                    heater_bleed_w: 220,
                },
            ],
            ice_machine: IceMachineSpec {
                rated_harvest_lb_per_day: 500.0,
                bath_allocation_fraction: 0.70,
                bath_thermal_efficiency: 0.80,
            },
            min_required_ice_drop_decidegf: 0,
        }
    }

    /// Validate physical ranges and Law V-L16 archetype hygiene.
    ///
    /// # Errors
    /// [`QuantizedError`] on invalid inputs.
    pub fn validate(&self) -> Result<(), QuantizedError> {
        validate_archetype_id(&self.archetype_id)?;
        if self.total_4in_pan_equivalents < 1
            || self.total_4in_pan_equivalents > 40
            || self.raw_entry_decidegf < 800
            || self.raw_entry_decidegf > 2_000
            || self.kitchen_ambient_decidegf < 500
            || self.kitchen_ambient_decidegf > 1_250
            || self.rated_evap_capacity_btu_hr <= 0
            || !self.condenser_fouling_frac.is_finite()
            || self.condenser_fouling_frac < 0.0
            || self.condenser_fouling_frac >= 0.85
            || !self.initial_frost_mass_kg.is_finite()
            || self.initial_frost_mass_kg < 0.0
        {
            return Err(QuantizedError::InvalidHeader(
                "non-physical WalkInV2Config parameter",
            ));
        }
        Ok(())
    }
}

/// Candidate Walk-In v2 + Ice-Bath T-1/T-0 cooling & rack-stagger plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInV2WavePlan {
    /// Selected hotel pan depth (`20` = 2" shallow, `40` = 4" deep).
    pub pan_depth_tenths_in: i64,
    /// Total physical pans needed at `pan_depth_tenths_in`.
    pub total_physical_pans: i64,
    /// Cooling waves assigned to T-1 (day-before prep).
    pub t1_waves: i64,
    /// Cooling waves assigned to T-0 (service-day prep).
    pub t0_waves: i64,
    /// Maximum physical pans loaded per wave.
    pub max_pans_per_wave: i64,
    /// Ice-bath pre-chill temperature drop prior to walk-in entry `[DecidegF]`.
    pub ice_bath_drop_decidegf: i64,
    /// Resulting walk-in food entry temperature `[DecidegF]`.
    pub entry_temp_decidegf: i64,
    /// Ice mass consumed across all waves `[Mg]` (`1_000_000 = 1 kg`).
    pub ice_used_mg: i64,
    /// Chosen shift loading start minute for the worst wave (cleared of all defrost windows).
    pub wave_start_min: i64,
    /// Inter-rack loading stagger spacing `[min]`.
    pub rack_stagger_min: i64,
    /// Pure integer operational cost (lower is better).
    pub objective_score: i64,
}

/// Walk-In v2 simulation outcome including frosting decay, defrost collisions, and CVaR tail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkInV2Eval {
    /// Peak walk-in box air temperature `[DecidegF]` (nominal).
    pub peak_box_air_decidegf: i64,
    /// Upper-tail CVaR peak box air temperature `[DecidegF]` across 7 uncertainty scenarios.
    pub cvar_peak_box_air_decidegf: i64,
    /// Worst-case FDA Stage-1 cooling time (`135->70 F`) `[min]`.
    pub worst_stage1_min: i64,
    /// Worst-case FDA Stage-2 cooling time (`70->41 F`) `[min]`.
    pub worst_stage2_min: i64,
    /// Peak Stage-1 cooling load `[Btu/hr]`.
    pub peak_load_btu_hr: i64,
    /// Peak evaporator frost-layer mass accumulated during wave `[kg]`.
    pub peak_frost_mass_kg: f64,
    /// Minimum evaporator UA multiplier due to frost build-up `(0, 1]`.
    pub min_frost_ua_factor: f64,
    /// Number of defrost-vs-hot-load collisions detected (`0` required for feasibility).
    pub defrost_collisions: usize,
    /// `true` iff CVaR air `<= 410 DecidegF`, Stage-1 `<= 120`, Stage-2 `<= 240`, `0` defrost collisions, and ice budget respected.
    pub cvar_compliant: bool,
}

/// End-to-end Walk-In v2 + Ice-Bath T-1/T-0 optimization report.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInV2Report {
    /// Law V-L16 clean archetype ID.
    pub archetype_id: String,
    /// Explicit non-commitment flag (`false`).
    pub is_commitment: bool,
    /// Non-waivable regulatory boundary string.
    pub haccp_disclaimer: String,
    /// Derated air-cooled ice-machine budget at forecasted kitchen ambient.
    pub ice_budget: IceHarvestBudget,
    /// Naive single-wave hot load assessment (typically breaches `410 DecidegF` & defrost window).
    pub naive_eval: WalkInV2Eval,
    /// Optimal CVaR-certified plan + evaluation, or `None` if physically infeasible.
    pub optimized: Option<(WalkInV2WavePlan, WalkInV2Eval)>,
    /// Explicit refusal diagnostic when `optimized.is_none()`.
    pub infeasibility_reason: Option<String>,
}

impl WalkInV2Report {
    /// Always `false`: engineering pre-operational screen, never binding commitment.
    #[must_use]
    pub const fn is_commitment(&self) -> bool {
        self.is_commitment
    }

    /// Render canonical JSON summary (zero `serde`).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(640);
        out.push_str("{\"schema\":\"fldt.physics.walkin_v2_opt.v1\",\"archetype_id\":");
        push_escaped_json_str(&mut out, &self.archetype_id);
        let _ = write!(
            out,
            ",\"is_commitment\":{},\"haccp_disclaimer\":",
            self.is_commitment
        );
        push_escaped_json_str(&mut out, &self.haccp_disclaimer);
        let _ = write!(
            out,
            ",\"ice_derate_factor\":{:.4},\"ice_harvest_drop_pct\":{:.2},\"usable_bath_ice_kg\":{:.2},\"naive_peak_air_decidegf\":{},\"naive_cvar_peak_air_decidegf\":{},\"naive_defrost_collisions\":{},\"feasible\":{}",
            self.ice_budget.derate_factor,
            self.ice_budget.harvest_drop_fraction * 100.0,
            self.ice_budget.usable_bath_ice_kg,
            self.naive_eval.peak_box_air_decidegf,
            self.naive_eval.cvar_peak_box_air_decidegf,
            self.naive_eval.defrost_collisions,
            self.optimized.is_some(),
        );
        if let Some((plan, eval)) = &self.optimized {
            let _ = write!(
                out,
                ",\"pan_depth_tenths_in\":{},\"t1_waves\":{},\"t0_waves\":{},\"max_pans_per_wave\":{},\"ice_bath_drop_decidegf\":{},\"ice_used_mg\":{},\"wave_start_min\":{},\"rack_stagger_min\":{},\"opt_peak_air_decidegf\":{},\"opt_cvar_peak_air_decidegf\":{},\"opt_stage1_min\":{},\"opt_stage2_min\":{},\"opt_defrost_collisions\":{}",
                plan.pan_depth_tenths_in,
                plan.t1_waves,
                plan.t0_waves,
                plan.max_pans_per_wave,
                plan.ice_bath_drop_decidegf,
                plan.ice_used_mg,
                plan.wave_start_min,
                plan.rack_stagger_min,
                eval.peak_box_air_decidegf,
                eval.cvar_peak_box_air_decidegf,
                eval.worst_stage1_min,
                eval.worst_stage2_min,
                eval.defrost_collisions,
            );
        }
        if let Some(reason) = &self.infeasibility_reason {
            out.push_str(",\"infeasibility_reason\":");
            push_escaped_json_str(&mut out, reason);
        }
        out.push('}');
        out
    }
}

/// Count how many defrost windows collide with a hot-pan wave starting at `wave_start_min`.
///
/// A collision occurs if a defrost outage falls within `[wave_start_min - 15, wave_start_min + 95]`
/// (the critical Stage-1 high-flux window when evaporator interruption causes rapid box-air spike).
#[must_use]
pub fn count_defrost_collisions(wave_start_min: i64, defrosts: &[DefrostWindow]) -> usize {
    let hot_lo = wave_start_min - 15;
    let hot_hi = wave_start_min + 95;
    defrosts
        .iter()
        .filter(|d| {
            let d_end = d.start_min + d.duration_min;
            d.start_min < hot_hi && d_end > hot_lo
        })
        .count()
}

/// Simulate one Walk-In v2 wave under a single uncertainty perturbation `(foul_delta, amb_delta_f, door_mult)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn simulate_walkin_v2_single(
    cfg: &WalkInV2Config,
    pans_in_wave: i64,
    pan_depth_tenths_in: i64,
    entry_decidegf: i64,
    wave_start_min: i64,
    door_min_hr: i64,
    foul_delta: f64,
    amb_delta_f: f64,
    door_mult: f64,
) -> (i64, i64, i64, i64, f64, f64) {
    let depth_in = (pan_depth_tenths_in as f64) / 10.0;
    let depth_m = depth_in * 0.0254;
    let mut t_food = f_to_c((entry_decidegf as f64) / 10.0);
    let t_set = f_to_c(35.5);
    let mut t_box = f_to_c(36.5);
    let amb_f = (cfg.kitchen_ambient_decidegf as f64) / 10.0 + amb_delta_f;
    let t_kitchen = f_to_c(amb_f);

    let area_pan = 0.344;
    let m_pan = 4.5 * (depth_in / 2.0);
    let cp_food = 3_650.0;
    let c_pan = m_pan * cp_food;
    let h_conv = 12.0;
    let k_food = 0.50;
    let r_tot = (1.0 / h_conv) + (0.5 * depth_m / (2.5 * k_food));
    let ua_pan = area_pan / r_tot;

    // 10 x 12 x 8 ft commissary walk-in: 4" R-28 polyurethane panels (55 m^2 * 0.203 W/(m^2 K) = 11.2 W/K)
    // plus chilled inventory surface layer & shelving buffer (750 kJ/K).
    let c_box = 750_000.0;
    let ua_wall = 11.2; // W/K
    let q_door_w = 200.0 * (door_min_hr as f64) * door_mult * W_PER_BTU_HR;

    // KM2.3 condenser fouling + high-ambient head-pressure capacity derating.
    let foul = (cfg.condenser_fouling_frac + foul_delta).clamp(0.0, 0.85);
    let cond_amb_derate = (1.0 - 0.008 * (amb_f - 75.0).max(0.0)).clamp(0.55, 1.05);
    let q_evap_clean_w =
        (cfg.rated_evap_capacity_btu_hr as f64) * W_PER_BTU_HR * (1.0 - foul) * cond_amb_derate;

    let mut frost_kg = cfg.initial_frost_mass_kg;
    let mut peak_frost_kg = frost_kg;
    let mut min_frost_ua = 1.0_f64;

    let dt = 15.0_f64;
    let max_steps = (8 * 3600) / 15;
    let mut peak_t_box = t_box;
    let mut peak_load_w = 0.0_f64;

    let t_135_c = f_to_c(135.0);
    let t_70_c = f_to_c(70.0);
    let t_41_c = f_to_c(41.0);
    let mut t_enter_135 = (t_food <= t_135_c).then_some(0.0_f64);
    let mut t_reach_70 = (t_food <= t_70_c).then_some(0.0_f64);
    let mut t_reach_41 = (t_food <= t_41_c).then_some(0.0_f64);

    for step in 0..max_steps {
        let t_sec = (step as f64) * dt;
        let abs_min = (wave_start_min as f64) + t_sec / 60.0;

        let active_defrost = cfg.defrost_windows.iter().find(|d| {
            abs_min >= (d.start_min as f64) && abs_min < ((d.start_min + d.duration_min) as f64)
        });

        let q_food_w = if pans_in_wave > 0 {
            (pans_in_wave as f64) * ua_pan * (t_food - t_box).max(0.0)
        } else {
            0.0
        };
        let q_wall_w = ua_wall * (t_kitchen - t_box).max(0.0) + 150.0;
        let q_defrost_bleed_w = active_defrost.map_or(0.0, |d| d.heater_bleed_w as f64);
        let q_load_w = q_food_w + q_wall_w + q_door_w + q_defrost_bleed_w;
        if q_load_w > peak_load_w {
            peak_load_w = q_load_w;
        }

        // Evaporator frost accumulation from latent vapor load (melted during defrost).
        let q_evap_w = if active_defrost.is_some() {
            frost_kg = (frost_kg - 0.0015 * dt).max(0.0);
            0.0
        } else {
            // Moisture infiltration + hot-pan steam deposits frost onto evaporator coil fins.
            let m_frost_rate = 4.5e-6 * (door_min_hr as f64) * door_mult
                + 1.0e-6 * (pans_in_wave as f64) * (t_food - 25.0).max(0.0);
            frost_kg = (frost_kg + m_frost_rate * dt).min(4.0);
            if frost_kg > peak_frost_kg {
                peak_frost_kg = frost_kg;
            }
            // Frost thermal resistance decay: UA_eff / UA_0 = 1 / (1 + 0.09 * m_frost_kg).
            let frost_ua = 1.0 / (1.0 + 0.09 * frost_kg);
            if frost_ua < min_frost_ua {
                min_frost_ua = frost_ua;
            }
            if t_box <= t_set {
                0.0
            } else {
                q_evap_clean_w * frost_ua * ((t_box - t_set) / 1.4).min(1.0)
            }
        };

        t_box = (t_box + dt * (q_load_w - q_evap_w) / c_box).clamp(t_set - 0.5, t_kitchen);
        if t_box > peak_t_box {
            peak_t_box = t_box;
        }
        if pans_in_wave > 0 {
            t_food = (t_food - dt * ua_pan * (t_food - t_box) / c_pan).max(t_box);
            let t_next = t_sec + dt;
            if t_enter_135.is_none() && t_food <= t_135_c {
                t_enter_135 = Some(t_next);
            }
            if t_reach_70.is_none() && t_food <= t_70_c {
                t_reach_70 = Some(t_next);
            }
            if t_reach_41.is_none() && t_food <= t_41_c {
                t_reach_41 = Some(t_next);
            }
        }
    }

    let horizon = (max_steps as f64) * dt;
    let t0 = t_enter_135.unwrap_or(horizon);
    let t70 = t_reach_70.unwrap_or(horizon);
    let t41 = t_reach_41.unwrap_or(horizon);
    let s1_min = ((t70 - t0).max(0.0) / 60.0).round_ties_even() as i64;
    let s2_min = ((t41 - t70).max(0.0) / 60.0).round_ties_even() as i64;
    let peak_air_df = (c_to_f(peak_t_box) * 10.0).round_ties_even() as i64;
    let peak_load_btu = (peak_load_w * BTU_HR_PER_W).round_ties_even() as i64;
    (
        peak_air_df,
        s1_min,
        s2_min,
        peak_load_btu,
        peak_frost_kg,
        min_frost_ua,
    )
}

/// Evaluate a Walk-In v2 wave plan across 7 CVaR parameter uncertainty scenarios
/// (fouling drift `+-3%`, ambient swing `+-4 F`, door traffic `+-15%`).
#[must_use]
pub fn evaluate_walkin_v2_cvar(
    cfg: &WalkInV2Config,
    pans_in_wave: i64,
    pan_depth_tenths_in: i64,
    entry_decidegf: i64,
    wave_start_min: i64,
    door_min_hr: i64,
    ice_budget_ok: bool,
) -> WalkInV2Eval {
    const ENSEMBLE: [(f64, f64, f64); 7] = [
        (0.00, 0.0, 1.00),
        (0.03, 4.0, 1.15),
        (0.02, 3.0, 1.10),
        (-0.02, -3.0, 0.90),
        (0.03, -2.0, 1.12),
        (-0.02, 4.0, 1.05),
        (0.02, 2.0, 1.15),
    ];

    let mut airs = [0_i64; 7];
    let mut nom_air = 0_i64;
    let mut worst_s1 = 0_i64;
    let mut worst_s2 = 0_i64;
    let mut peak_load = 0_i64;
    let mut peak_frost = 0.0_f64;
    let mut min_ua = 1.0_f64;

    for (idx, &(df, da, dm)) in ENSEMBLE.iter().enumerate() {
        let (air, s1, s2, load, frost, ua) = simulate_walkin_v2_single(
            cfg,
            pans_in_wave,
            pan_depth_tenths_in,
            entry_decidegf,
            wave_start_min,
            door_min_hr,
            df,
            da,
            dm,
        );
        airs[idx] = air;
        if idx == 0 {
            nom_air = air;
        }
        if s1 > worst_s1 {
            worst_s1 = s1;
        }
        if s2 > worst_s2 {
            worst_s2 = s2;
        }
        if load > peak_load {
            peak_load = load;
        }
        if frost > peak_frost {
            peak_frost = frost;
        }
        if ua < min_ua {
            min_ua = ua;
        }
    }
    airs.sort_unstable();
    // Upper-tail CVaR over the worst 2 of 7 scenarios.
    let cvar_air = (airs[5] + airs[6] + 1) / 2;
    let collisions = count_defrost_collisions(wave_start_min, &cfg.defrost_windows);
    let compliant = ice_budget_ok
        && collisions == 0
        && cvar_air <= FDA_BOX_AIR_MAX_DECIDEGF
        && worst_s1 <= FDA_STAGE1_MAX_MIN
        && worst_s2 <= FDA_STAGE2_MAX_MIN;

    WalkInV2Eval {
        peak_box_air_decidegf: nom_air,
        cvar_peak_box_air_decidegf: cvar_air,
        worst_stage1_min: worst_s1,
        worst_stage2_min: worst_s2,
        peak_load_btu_hr: peak_load,
        peak_frost_mass_kg: peak_frost,
        min_frost_ua_factor: min_ua,
        defrost_collisions: collisions,
        cvar_compliant: compliant,
    }
}

/// Optimize T-1/T-0 batch split, 2" vs 4" hotel pan depth, ice-bath pre-chill allocation
/// (strictly bounded by `KM2.3` derated ice-machine harvest at kitchen ambient), and
/// defrost-avoiding rack-loading stagger under CVaR robustness.
///
/// # Errors
/// [`QuantizedError`] if `cfg` fails validation.
#[allow(clippy::too_many_lines)]
pub fn optimize_walkin_v2_icebath(cfg: &WalkInV2Config) -> Result<WalkInV2Report, QuantizedError> {
    cfg.validate()?;
    let amb_f = (cfg.kitchen_ambient_decidegf as f64) / 10.0;
    let water_f = (cfg.supply_water_decidegf as f64) / 10.0;
    let ice_budget = ice_machine_derated_harvest_kg(&cfg.ice_machine, amb_f, water_f)?;

    // Naive baseline: all 4" pans dumped in 1 wave at t = 150 min (colliding with 180 min defrost!).
    let naive_start_min = cfg
        .defrost_windows
        .first()
        .map_or(0, |d| (d.start_min - 30).max(0));
    let naive_eval = evaluate_walkin_v2_cvar(
        cfg,
        cfg.total_4in_pan_equivalents,
        40,
        cfg.raw_entry_decidegf,
        naive_start_min,
        cfg.door_open_min_per_hr,
        true,
    );

    // Total cooked food mass [kg] = 9.0 kg per 4"-equiv hotel pan.
    let total_food_kg = (cfg.total_4in_pan_equivalents as f64) * 9.0;

    // Candidate shift start slots (0..=660 min in 30-min increments) filtered strictly to ZERO defrost collisions.
    let mut safe_slots: Vec<i64> = Vec::new();
    let mut slot = 0_i64;
    while slot <= 660 {
        if count_defrost_collisions(slot, &cfg.defrost_windows) == 0 {
            safe_slots.push(slot);
        }
        slot += 30;
    }
    if safe_slots.is_empty() {
        return Ok(WalkInV2Report {
            archetype_id: cfg.archetype_id.clone(),
            is_commitment: false,
            haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
            ice_budget,
            naive_eval,
            optimized: None,
            infeasibility_reason: Some(
                "all candidate shift windows collide with scheduled defrost cycles".to_string(),
            ),
        });
    }

    // Check minimum required ice drop against derated 95F ice-machine harvest immediately.
    if cfg.min_required_ice_drop_decidegf > 0 {
        let min_ice_needed = ice_bath_required_kg(
            total_food_kg,
            (cfg.min_required_ice_drop_decidegf as f64) / 10.0,
            cfg.ice_machine.bath_thermal_efficiency,
        );
        if min_ice_needed > ice_budget.usable_bath_ice_kg {
            return Ok(WalkInV2Report {
                archetype_id: cfg.archetype_id.clone(),
                is_commitment: false,
                haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
                ice_budget,
                naive_eval,
                optimized: None,
                infeasibility_reason: Some(format!(
                    "infeasible ice-bath budget at {:.1} F ambient: required {:.1} kg exceeds derated harvest budget {:.1} kg",
                    amb_f, min_ice_needed, ice_budget.usable_bath_ice_kg
                )),
            });
        }
    }

    let mut best: Option<(WalkInV2WavePlan, WalkInV2Eval)> = None;
    let chosen_slot = safe_slots[0];

    for pan_depth in [20_i64, 40_i64] {
        let total_physical_pans = if pan_depth == 20 {
            cfg.total_4in_pan_equivalents * 2
        } else {
            cfg.total_4in_pan_equivalents
        };
        for total_waves in 1_i64..=10_i64 {
            let max_pans_per_wave = (total_physical_pans + total_waves - 1) / total_waves;
            if !(1..=30).contains(&max_pans_per_wave) {
                continue;
            }
            let t1_waves = (total_waves * 2) / 3;
            let t0_waves = total_waves - t1_waves;
            let wave_door_min = if total_waves >= 3 {
                (cfg.door_open_min_per_hr - 2).max(4)
            } else {
                cfg.door_open_min_per_hr
            };
            let rack_stagger_min = (180 / total_waves).clamp(20, 90);

            for drop_df in [0_i64, 150, 250, 350, 450] {
                if drop_df < cfg.min_required_ice_drop_decidegf {
                    continue;
                }
                let entry_df = (cfg.raw_entry_decidegf - drop_df).max(900);
                let actual_drop_df = cfg.raw_entry_decidegf - entry_df;
                let ice_needed_kg = ice_bath_required_kg(
                    total_food_kg,
                    (actual_drop_df as f64) / 10.0,
                    cfg.ice_machine.bath_thermal_efficiency,
                );
                if ice_needed_kg > ice_budget.usable_bath_ice_kg {
                    continue;
                }

                let eval = evaluate_walkin_v2_cvar(
                    cfg,
                    max_pans_per_wave,
                    pan_depth,
                    entry_df,
                    chosen_slot,
                    wave_door_min,
                    true,
                );
                if !eval.cvar_compliant {
                    continue;
                }

                let pan_wash_cost = if pan_depth == 20 { 65 } else { 0 };
                let ice_cost = (ice_needed_kg * 3.0).round_ties_even() as i64;
                let air_margin_cost = (eval.cvar_peak_box_air_decidegf - 375).max(0);
                let score = total_waves * 110 + pan_wash_cost + ice_cost + air_margin_cost;

                let plan = WalkInV2WavePlan {
                    pan_depth_tenths_in: pan_depth,
                    total_physical_pans,
                    t1_waves,
                    t0_waves,
                    max_pans_per_wave,
                    ice_bath_drop_decidegf: actual_drop_df,
                    entry_temp_decidegf: entry_df,
                    ice_used_mg: (ice_needed_kg * 1_000_000.0).round_ties_even() as i64,
                    wave_start_min: chosen_slot,
                    rack_stagger_min,
                    objective_score: score,
                };
                if best
                    .as_ref()
                    .is_none_or(|(b_plan, _)| plan.objective_score < b_plan.objective_score)
                {
                    best = Some((plan, eval));
                }
            }
        }
    }

    let infeasibility_reason = if best.is_none() {
        Some(format!(
            "no CVaR-compliant Walk-In v2 schedule fits within {:.1} kg derated ice budget and {} Btu/hr evaporator at {:.0}% fouling",
            ice_budget.usable_bath_ice_kg,
            cfg.rated_evap_capacity_btu_hr,
            cfg.condenser_fouling_frac * 100.0,
        ))
    } else {
        None
    };

    Ok(WalkInV2Report {
        archetype_id: cfg.archetype_id.clone(),
        is_commitment: false,
        haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
        ice_budget,
        naive_eval,
        optimized: best,
        infeasibility_reason,
    })
}

// ============================================================================
// Pillar 3: QSR Peak-Rush & UHC `fldt-what-if` Quantized Surrogate Pack
// ============================================================================

/// Canonical 5D QSR peak-rush & UHC input axis specifications (Law V-L16 clean):
/// 0. `rush_orders_per_hr` (`Count`, `20..=160`)
/// 1. `frozen_fry_load_pct` (`Dimensionless`, `10..=100`)
/// 2. `ambient_temp_decidegf` (`DecidegF`, `680..=1020` = `68.0..102.0 F`)
/// 3. `uhc_hold_rh_pct` (`Dimensionless`, `20..=85`)
/// 4. `conveyor_cut_box_dwell_s` (`Count`, `15..=120` s; separated from oven residence)
#[must_use]
pub fn qsr_input_specs() -> Vec<AxisSpec> {
    vec![
        AxisSpec {
            name: "rush_orders_per_hr".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "frozen_fry_load_pct".to_string(),
            unit: FldtUnit::Dimensionless,
        },
        AxisSpec {
            name: "ambient_temp_decidegf".to_string(),
            unit: FldtUnit::DecidegF,
        },
        AxisSpec {
            name: "uhc_hold_rh_pct".to_string(),
            unit: FldtUnit::Dimensionless,
        },
        AxisSpec {
            name: "conveyor_cut_box_dwell_s".to_string(),
            unit: FldtUnit::Count,
        },
    ]
}

/// Canonical 6D QSR peak-rush & UHC output target specifications (FLDT integer units):
/// 0. `fryer_recovery_s` (`Count` seconds)
/// 1. `griddle_recovery_s` (`Count` seconds)
/// 2. `conveyor_oven_to_ready_s` (`Count` seconds = oven residence w/ droop + cut/box dwell)
/// 3. `uhc_sog_out_min` (`Count` minutes; `T_g(w_w)` crispness loss)
/// 4. `uhc_drop_135f_min` (`Count` minutes; core drop below 135 F)
/// 5. `overnight_walkin_drift_decidegf` (`DecidegF`; excursion above 36.0 F setpoint)
#[must_use]
pub fn qsr_output_specs() -> Vec<AxisSpec> {
    vec![
        AxisSpec {
            name: "fryer_recovery_s".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "griddle_recovery_s".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "conveyor_oven_to_ready_s".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "uhc_sog_out_min".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "uhc_drop_135f_min".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "overnight_walkin_drift_decidegf".to_string(),
            unit: FldtUnit::DecidegF,
        },
    ]
}

/// Canonical 5D QSR rectilinear lookup grid (`5 x 4 x 4 x 4 x 3 = 960` nodes).
#[must_use]
pub fn qsr_rectilinear_axes() -> Vec<Vec<i64>> {
    vec![
        vec![20, 55, 90, 125, 160],
        vec![10, 40, 70, 100],
        vec![680, 790, 905, 1_020],
        vec![20, 42, 64, 85],
        vec![15, 65, 120],
    ]
}

/// Canonical 5D QSR convex-hull validity domain (box bounds PLUS physical line-capacity
/// half-space `rush_orders_per_hr + frozen_fry_load_pct <= 245` so extreme out-of-envelope
/// queries fail closed to `Escalate`).
///
/// # Errors
/// [`QuantizedError`] if bounds are malformed (infallible for canonical bounds).
pub fn qsr_validity_domain() -> Result<IntegerBoxDomain, QuantizedError> {
    let cap_hull = IntegerHalfSpace {
        coeffs: vec![1, 1, 0, 0, 0],
        rhs: 245,
    };
    IntegerBoxDomain::new(
        vec![20, 10, 680, 20, 15],
        vec![160, 100, 1_020, 85, 120],
        vec![cap_hull],
    )
}

/// Default per-target `L_inf` normalization scales for QSR conformal calibration.
pub const QSR_CONFORMAL_SCALES: [i64; 6] = [10, 10, 15, 5, 8, 8];

/// What every result of the quick-service what-if must say: [`qsr_peak_rush_physics_oracle`] is made up.
pub const QSR_WHATIF_DEMONSTRATION: &str =
    "Demonstration with built-in numbers, not advice for your kitchen.";

/// Made-up smooth curves standing in for a quick-service lunch rush. The coefficients were typed in; none comes
/// from a measurement or a solved model, so nothing built on them says how a real line behaves. They have:
/// - Multi-vat deep-fryer frozen-load oil slump & recovery time `[s]`,
/// - Flat-top/clamshell griddle frozen-patty platen recovery time `[s]`,
/// - Conveyor-oven deck droop (`oven_residence_s`) + explicitly separated `cut_box_dwell_s` `[s]`,
/// - UHC drawer crust crispness `sog_out_min` (GAB/Gordon-Taylor `T_g(w_w)` RH sorption) vs `drop_135f_min`,
/// - Overnight walk-in compressor ambient + rush-carryover thermal drift `[DecidegF]`.
///
/// # Errors
/// [`QuantizedError`] on dimension mismatch or non-physical input.
pub fn qsr_peak_rush_physics_oracle(x: &[i64]) -> Result<Vec<i64>, QuantizedError> {
    if x.len() != 5 {
        return Err(QuantizedError::DimMismatch {
            what: "QSR peak-rush oracle input",
            expected: 5,
            found: x.len(),
        });
    }
    let orders = x[0] as f64;
    let frozen_pct = x[1] as f64;
    let amb_f = (x[2] as f64) / 10.0;
    let uhc_rh = x[3] as f64;
    let cut_box_s = x[4] as f64;
    if orders <= 0.0 || frozen_pct < 0.0 || uhc_rh < 0.0 || cut_box_s < 0.0 {
        return Err(QuantizedError::InvalidHeader(
            "non-physical QSR peak-rush oracle input",
        ));
    }

    // 1. Multi-vat deep-fryer frozen-load oil recovery [s]
    let load_frac = (orders / 120.0) * (frozen_pct / 75.0);
    let fryer_rec_s =
        (42.0 + 38.0 * load_frac + 14.0 * load_frac * load_frac + 0.18 * (75.0 - amb_f).max(0.0))
            .round_ties_even() as i64;

    // 2. Clamshell/flat-top griddle platen recovery [s]
    let griddle_load = (orders / 110.0) * (0.45 + 0.55 * (frozen_pct / 100.0));
    let griddle_rec_s =
        (34.0 + 30.0 * griddle_load + 11.0 * griddle_load * griddle_load).round_ties_even() as i64;

    // 3. Conveyor-oven deck droop + explicitly separated cut/box dwell [s]
    let order_ratio = orders / 100.0;
    let oven_residence_s = 270.0 + 18.0 * order_ratio + 12.0 * order_ratio * order_ratio;
    let oven_to_ready_s = (oven_residence_s + cut_box_s).round_ties_even() as i64;

    // 4. UHC drawer crispness sog_out_min via GAB/Gordon-Taylor Tg(w_w) moisture uptake
    let rh_frac = uhc_rh / 100.0;
    let aw_drive = (rh_frac - 0.12).max(0.08);
    let uhc_sog_min = (58.0 * det_exp(-2.15 * aw_drive))
        .max(6.0)
        .round_ties_even() as i64;

    // 5. UHC drop_135f_min (thermal decay to 135 F core floor)
    let uhc_dt_amb = (155.0 - amb_f).max(25.0);
    let uhc_drop_135_min = (78.0 * (80.0 / uhc_dt_amb) * (0.88 + 0.16 * rh_frac))
        .max(12.0)
        .round_ties_even() as i64;

    // 6. Overnight walk-in compressor drift above 36.0 F [DecidegF]
    let amb_excess = (amb_f - 70.0).max(0.0);
    let drift_df = (8.0 + 0.55 * amb_excess + 0.022 * amb_excess * amb_excess + 0.14 * orders)
        .round_ties_even() as i64;

    Ok(vec![
        fryer_rec_s,
        griddle_rec_s,
        oven_to_ready_s,
        uhc_sog_min,
        uhc_drop_135_min,
        drift_df,
    ])
}

/// Static `M1` nameplate / historical flat `fldt kitchen stages` null baseline
/// evaluated at nominal non-rush midpoint `[60 orders/hr, 40% frozen, 75 F, 45% RH, 45 s]`.
#[must_use]
pub fn qsr_static_null_baseline() -> [i64; 6] {
    match qsr_peak_rush_physics_oracle(&[60, 40, 750, 45, 45]) {
        Ok(v) if v.len() == 6 => [v[0], v[1], v[2], v[3], v[4], v[5]],
        _ => [58, 49, 330, 29, 74, 20],
    }
}

/// Compile the Law V-L16 clean QSR Peak-Rush & UHC `fldt-what-if` exact-integer
/// [`FldtSurrogatePackV1`] (`960` grid nodes + `n_calibration` independent Philox i.i.d.
/// draws strictly inside the convex-hull domain, total `<= 2,000` per RULE 1.1).
///
/// # Errors
/// [`QuantizedError`] on invalid configuration, Law V-L16 violation, or budget overflow.
pub fn compile_qsr_whatif_pack(
    archetype_id: &str,
    source_package_merkle_root: [u8; 32],
    calibration_window_utc: &str,
    calibration_expiry_utc: &str,
    n_calibration: usize,
    alpha_ppm: u32,
    seed: u64,
) -> Result<FldtSurrogatePackV1, QuantizedError> {
    validate_archetype_id(archetype_id)?;
    if n_calibration == 0 {
        return Err(QuantizedError::Empty("calibration sample count"));
    }
    let domain = qsr_validity_domain()?;
    let axes = qsr_rectilinear_axes();
    // Draw oversampled Philox i.i.d. candidates and retain strictly in-hull points
    // satisfying all convex half-space constraints.
    let oversample = n_calibration.saturating_add(64);
    let raw_cal = generate_calibration_iid(&domain, oversample, seed, 2)?;
    let mut cal_x = Vec::with_capacity(n_calibration);
    for pt in raw_cal {
        if domain.in_validity_domain(&pt)? {
            cal_x.push(pt);
            if cal_x.len() == n_calibration {
                break;
            }
        }
    }
    if cal_x.len() < n_calibration {
        return Err(QuantizedError::DoeGenerationFailed(
            "insufficient in-hull Philox calibration samples".to_string(),
        ));
    }
    FldtSurrogatePackV1::compile_rectilinear(
        archetype_id,
        source_package_merkle_root,
        calibration_window_utc,
        calibration_expiry_utc,
        false,
        qsr_input_specs(),
        qsr_output_specs(),
        domain,
        axes,
        &QSR_CONFORMAL_SCALES,
        alpha_ppm,
        &cal_x,
        qsr_peak_rush_physics_oracle,
    )
}

/// Typed QSR lunch-rush forward stress-test query (pure integers, zero `f64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsrRushQuery {
    /// Rush order throughput `[orders / hr]` (`20..=160`).
    pub rush_orders_per_hr: i64,
    /// Frozen fryer load fraction `[%]` (`10..=100`).
    pub frozen_fry_load_pct: i64,
    /// Kitchen ambient temperature `[DecidegF]` (`680..=1020`).
    pub ambient_temp_decidegf: i64,
    /// UHC holding drawer relative humidity `[%]` (`20..=85`).
    pub uhc_hold_rh_pct: i64,
    /// Explicitly separated cut & box dwell time `[s]` (`15..=120`).
    pub conveyor_cut_box_dwell_s: i64,
}

impl QsrRushQuery {
    /// Convert into canonical 5-element integer query array.
    #[must_use]
    pub const fn as_array(self) -> [i64; 5] {
        [
            self.rush_orders_per_hr,
            self.frozen_fry_load_pct,
            self.ambient_temp_decidegf,
            self.uhc_hold_rh_pct,
            self.conveyor_cut_box_dwell_s,
        ]
    }
}

/// Certified `fldt-what-if` projection produced strictly by pure-`i128` evaluation of a
/// compiled QSR [`FldtSurrogatePackV1`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsrWhatIfProjection {
    /// Law V-L16 clean archetype ID from pack header.
    pub archetype_id: String,
    /// Explicit non-commitment flag (`false` ALWAYS — `WhatIfProjection` never commits inventory/staffing).
    pub is_commitment: bool,
    /// Non-waivable regulatory boundary string.
    pub haccp_disclaimer: String,
    /// Input query vector.
    pub query: QsrRushQuery,
    /// Predicted fryer frozen-load oil recovery time `[s]`.
    pub fryer_recovery_s: i64,
    /// Predicted flat-top/clamshell griddle platen recovery time `[s]`.
    pub griddle_recovery_s: i64,
    /// Predicted total `oven_to_ready` duration `[s]` (`oven_residence_s + cut_box_dwell_s`).
    pub conveyor_oven_to_ready_s: i64,
    /// Explicitly separated oven-chamber residence duration `[s]` (`oven_to_ready - cut_box_dwell`).
    pub conveyor_oven_residence_s: i64,
    /// Explicitly separated cut & box dwell duration `[s]`.
    pub conveyor_cut_box_dwell_s: i64,
    /// Predicted UHC drawer crust crispness `sog_out_min` `[min]`.
    pub uhc_sog_out_min: i64,
    /// Predicted UHC drawer thermal hold `drop_135f_min` `[min]`.
    pub uhc_drop_135f_min: i64,
    /// Effective usable UHC hold window `min(sog_out_min, drop_135f_min)` `[min]`.
    pub uhc_effective_hold_min: i64,
    /// Predicted overnight walk-in compressor drift above 36.0 F `[DecidegF]`.
    pub overnight_walkin_drift_decidegf: i64,
    /// Joint conformal half-widths for all 6 targets.
    pub half_widths: [i64; 6],
}

impl QsrWhatIfProjection {
    /// Always `false`: `WhatIfProjection` is a non-binding what-if stress screen.
    #[must_use]
    pub const fn is_commitment(&self) -> bool {
        self.is_commitment
    }

    /// Render canonical JSON summary (zero `serde`).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"schema\":\"fldt.physics.qsr_whatif_projection.v1\",\"archetype_id\":");
        push_escaped_json_str(&mut out, &self.archetype_id);
        let _ = write!(
            out,
            ",\"is_commitment\":{},\"haccp_disclaimer\":",
            self.is_commitment
        );
        push_escaped_json_str(&mut out, &self.haccp_disclaimer);
        out.push_str(",\"demonstration\":");
        push_escaped_json_str(&mut out, QSR_WHATIF_DEMONSTRATION);
        let _ = write!(
            out,
            ",\"fryer_recovery_s\":{},\"griddle_recovery_s\":{},\"conveyor_oven_to_ready_s\":{},\"conveyor_oven_residence_s\":{},\"conveyor_cut_box_dwell_s\":{},\"uhc_sog_out_min\":{},\"uhc_drop_135f_min\":{},\"uhc_effective_hold_min\":{},\"overnight_walkin_drift_decidegf\":{},\"half_widths\":[{},{},{},{},{},{}]}}",
            self.fryer_recovery_s,
            self.griddle_recovery_s,
            self.conveyor_oven_to_ready_s,
            self.conveyor_oven_residence_s,
            self.conveyor_cut_box_dwell_s,
            self.uhc_sog_out_min,
            self.uhc_drop_135f_min,
            self.uhc_effective_hold_min,
            self.overnight_walkin_drift_decidegf,
            self.half_widths[0],
            self.half_widths[1],
            self.half_widths[2],
            self.half_widths[3],
            self.half_widths[4],
            self.half_widths[5],
        );
        out
    }
}

/// Evaluate a QSR lunch-rush what-if query strictly via the compiled pure-`i128` pack.
///
/// Returns `Ok(Ok(projection))` when inside convex hull & conformal tolerance, or
/// `Ok(Err(escalate_reason))` when fail-closed escalation triggers (out-of-hull, expired
/// calibration window, or conformal band wider than tolerance).
///
/// # Errors
/// [`QuantizedError`] on pack integrity/dimension mismatch.
pub fn evaluate_qsr_whatif(
    pack: &FldtSurrogatePackV1,
    query: QsrRushQuery,
    tolerances: &[i64; 6],
    now_utc: Option<&str>,
) -> Result<Result<QsrWhatIfProjection, String>, QuantizedError> {
    if pack.header.archetype_id != QSR_WHATIF_ARCHETYPE_ID {
        assert_oem_clean("archetype_id", &pack.header.archetype_id)?;
    }
    let arr = query.as_array();
    match pack.query_preverified_at_utc(&arr, tolerances, now_utc)? {
        QuantizedDecision::UseSurrogate {
            outputs,
            half_widths,
        } => {
            if outputs.len() != 6 || half_widths.len() != 6 {
                return Err(QuantizedError::DimMismatch {
                    what: "QSR what-if outputs",
                    expected: 6,
                    found: outputs.len(),
                });
            }
            let oven_res_s = (outputs[2] - query.conveyor_cut_box_dwell_s).max(0);
            let eff_hold = outputs[3].min(outputs[4]);
            Ok(Ok(QsrWhatIfProjection {
                archetype_id: pack.header.archetype_id.clone(),
                is_commitment: false,
                haccp_disclaimer: SURROGATE_PACK_HACCP_DISCLAIMER.to_string(),
                query,
                fryer_recovery_s: outputs[0],
                griddle_recovery_s: outputs[1],
                conveyor_oven_to_ready_s: outputs[2],
                conveyor_oven_residence_s: oven_res_s,
                conveyor_cut_box_dwell_s: query.conveyor_cut_box_dwell_s,
                uhc_sog_out_min: outputs[3],
                uhc_drop_135f_min: outputs[4],
                uhc_effective_hold_min: eff_hold,
                overnight_walkin_drift_decidegf: outputs[5],
                half_widths: [
                    half_widths[0],
                    half_widths[1],
                    half_widths[2],
                    half_widths[3],
                    half_widths[4],
                    half_widths[5],
                ],
            }))
        }
        QuantizedDecision::Escalate { reason } => Ok(Err(reason)),
    }
}

/// Held-out surge MAPE comparison of compiled QSR pack vs static `M1` null baseline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QsrMapeBenchmark {
    /// Number of held-out lunch-rush surge queries evaluated.
    pub n_queries: usize,
    /// Mean absolute percentage error of compiled quantized surrogate pack `[%]`.
    pub surrogate_mape_pct: f64,
    /// Mean absolute percentage error of static `M1` / legacy `fldt kitchen stages` null `[%]`.
    pub static_null_mape_pct: f64,
    /// Empirical joint conformal coverage across held-out queries `[0, 1]`.
    pub empirical_joint_coverage: f64,
}

/// Benchmark a compiled QSR `fldt-what-if` pack against the physics oracle and static null
/// across held-out lunch-rush surge profiles.
///
/// # Errors
/// [`QuantizedError`] if `queries` is empty or any query escalates/fails.
pub fn benchmark_qsr_pack_mape(
    pack: &FldtSurrogatePackV1,
    queries: &[QsrRushQuery],
    tolerances: &[i64; 6],
    now_utc: Option<&str>,
) -> Result<QsrMapeBenchmark, QuantizedError> {
    if queries.is_empty() {
        return Err(QuantizedError::Empty("QSR surge benchmark queries"));
    }
    let static_null = qsr_static_null_baseline();
    let mut surr_err_sum = 0.0_f64;
    let mut null_err_sum = 0.0_f64;
    let mut covered_count = 0_usize;

    for &q in queries {
        let arr = q.as_array();
        let truth = qsr_peak_rush_physics_oracle(&arr)?;
        let proj = match evaluate_qsr_whatif(pack, q, tolerances, now_utc)? {
            Ok(p) => p,
            Err(reason) => return Err(QuantizedError::DoeGenerationFailed(reason)),
        };
        let preds = [
            proj.fryer_recovery_s,
            proj.griddle_recovery_s,
            proj.conveyor_oven_to_ready_s,
            proj.uhc_sog_out_min,
            proj.uhc_drop_135f_min,
            proj.overnight_walkin_drift_decidegf,
        ];
        let mut all_covered = true;
        for k in 0..6 {
            let denom = (truth[k].abs().max(1)) as f64;
            surr_err_sum += ((preds[k] - truth[k]).abs() as f64) / denom;
            null_err_sum += ((static_null[k] - truth[k]).abs() as f64) / denom;
            if (preds[k] - truth[k]).abs() > proj.half_widths[k] {
                all_covered = false;
            }
        }
        if all_covered {
            covered_count += 1;
        }
    }

    let n_terms = (queries.len() * 6) as f64;
    Ok(QsrMapeBenchmark {
        n_queries: queries.len(),
        surrogate_mape_pct: 100.0 * surr_err_sum / n_terms,
        static_null_mape_pct: 100.0 * null_err_sum / n_terms,
        empirical_joint_coverage: (covered_count as f64) / (queries.len() as f64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_exp_and_ln_match_identities() {
        for &x in &[-10.0, -2.5, -0.3, 0.0, 0.4, 2.5, 8.0] {
            let e = det_exp(x);
            assert!(e.is_finite() && e > 0.0);
            let back = det_ln(e);
            assert!((back - x).abs() < 1e-11, "x={x}, back={back}");
        }
        assert!((det_pow10(2.0) - 100.0).abs() < 1e-10);
        assert!((det_pow10(-1.0) - 0.1).abs() < 1e-12);
    }

    #[test]
    fn steam_only_combi_trajectory_rejected_by_maillard_constraint() {
        let spec = CombiProteinSpec::chicken_breast_roast();
        let wet_only = CombiTrajectory {
            stage1_temp_c: 98.0,
            stage1_rh_pct: 96.0,
            stage1_fan_level: 2,
            stage1_duration_min: 24.0,
            stage2_temp_c: 130.0,
            stage2_rh_pct: 80.0,
            stage2_fan_level: 2,
            stage2_duration_min: 4.0,
            pull_core_temp_c: 70.0,
            rest_duration_min: 12.0,
        };
        let out = simulate_combi_trajectory(&spec, wet_only, COMBI_CVAR_ENSEMBLE[0])
            .expect("valid simulation");
        assert!(out.mass_conservation_rel < 1e-12);
        assert!(out.energy_conservation_rel < 1e-12);
        assert!(out.maillard_delta_e < spec.maillard_delta_e_min);
        assert!(!out.feasible);
    }

    #[test]
    fn ice_machine_derating_hits_25_to_40_pct_band_at_95f() {
        let machine = IceMachineSpec {
            rated_harvest_lb_per_day: 500.0,
            bath_allocation_fraction: 0.70,
            bath_thermal_efficiency: 0.80,
        };
        let b = ice_machine_derated_harvest_kg(&machine, 95.0, 68.0).expect("valid budget");
        assert!(b.harvest_drop_fraction >= 0.25 && b.harvest_drop_fraction <= 0.40);
    }
}
