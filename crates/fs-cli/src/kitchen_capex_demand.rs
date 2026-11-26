//! `frankensim kitchen-capex <demand-shave|layout-atlas|capex-audit> <request.json> <output_dir> [--json]` (`KM7.4`).
//!
//! Three commercial-kitchen capital, utility, and spatial optimization engines:
//! 1. **15-Minute Peak-kW Demand-Charge Shaver** (`optimize_peak_demand_shaver`):
//!    Schedules morning cavity preheat offsets, 36 kW 180 F NSF-3 dish-pit
//!    sanitizing booster-heater thermal-buffer precharging/wash staggering, and
//!    walk-in electric defrost windows against `KM6.1b` [`BreakerPanelComponent`]
//!    (NEC 210.20 with explicit `phases: 1 | 3`) and [`UtilityDemandMeterComponent`]
//!    (exact 900 s sliding 15-minute window).
//! 2. **Illuminated Immovable-Hood Layout Atlas** (`illuminate_immovable_hood_atlas`):
//!    Hard-filters every candidate movable-equipment layout through deterministic
//!    [`check_layout_code_feasibility`] (Type I hood capture overhang, `20.5"x26"`
//!    speed-rack aisle clearance, NEC 110.26 panel clearance, NFPA 101 egress,
//!    handwashing sink travel) and illuminates a 4-axis [`MapElites`] archive
//!    `[CapEx x Peak Throughput x Pivot-vs-Step Travel x T-1 Cold Footprint]` with
//!    monotone non-negative CVaR margin fitness.
//! 3. **Physics-Backed 4-Way CapEx & Consultant Spec Auditor** (`audit_four_way_capex`):
//!    Evaluates four Law V-L16 clean capital options (`$0` reconfig vs `$20K`
//!    reconditioned combi w/ UQ aging derating vs `$35K` blast chiller vs `$58K`
//!    full remodel) via common-random-numbers stochastic surge-menu & aging draws
//!    and [`fs_robust`] colored CVaR objectives, reporting exact CVaR payback
//!    months, worst-case 10:30 AM dock-out lateness, HVAC/utility opex delta, and
//!    `ranking_flip_probability`.
//!
//! # Operating Discipline
//! - `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `serde`.
//! - All transcendentals routed strictly through [`fs_math::det`] (zero `.powi`/`.powf`).
//! - All code-feasibility and economic outputs explicitly carry
//!   `PreOperationalDesignScreen/NoRegulatoryCertification` and `is_commitment = false`.
//! - Law V-L16 vendor-agnostic OEM gate via word-boundary FNV-1a token hashing
//!   (prevents false positives on interior substrings inside `"PreOperationalDesignScreen"`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_archive::MapElites;
use fs_blake3::hash_bytes;
use fs_evidence::Color;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_ports::component::Component;
use fs_robust::{ColoredObjective, empirical_cvar, robust_optimum};
use fs_system::elements::kitchen::{
    BreakerPanelComponent, BreakerPanelState, UtilityDemandMeterComponent, UtilityDemandMeterState,
};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

/// Non-waivable design-screen scope disclaimer embedded in every KM7.4 artifact.
pub const DESIGN_SCREEN_DISCLAIMER: &str = "PreOperationalDesignScreen/NoRegulatoryCertification";

/// Canonical schema identifier for KM7.4 JSON reports.
pub const KM7_4_SCHEMA_ID: &str = "fs.kitchen.capex_demand.v1";

/// Commercial 20.5" speed-rack exterior width [m] (`520.7 mm`, synced with `fs-mbd`).
pub const SPEED_RACK_WIDTH_M: f64 = 0.520_7;

/// Commercial 26.0" speed-rack exterior length [m] (`660.4 mm`, synced with `fs-mbd`).
pub const SPEED_RACK_LENGTH_M: f64 = 0.660_4;

/// NSF/ANSI 3 commercial high-temperature dishmachine sanitize temperature floor [C] (`180.0 F`).
pub const NSF3_SANITIZE_FLOOR_C: f64 = (180.0 - 32.0) * 5.0 / 9.0;

/// Specific heat capacity of liquid water [J/(kg K)].
const WATER_CP_J_KG_K: f64 = 4_184.0;

/// Kitchen-capex CLI usage string.
const KITCHEN_CAPEX_USAGE: &str = "frankensim [--json] kitchen-capex <demand-shave|layout-atlas|capex-audit> <request.json> <output_dir>";

/// FNV-1a 32-bit hashes of the Law V-L16 commercial kitchen OEM brand denylist
/// (matching `crates/fs-scenario/src/kitchen.rs` without embedding literal brand names).
const OEM_TOKEN_HASHES: [u32; 19] = [
    0x8330_cb3a,
    0x6ba7_68cc,
    0xbe32_4c44,
    0x27db_f953,
    0x9b3f_0f70,
    0x4db2_11e5,
    0xe18f_935f,
    0x987d_6aea,
    0x99df_17c5,
    0x721a_7684,
    0x5fe4_e214,
    0xd9f0_e423,
    0x02f3_057d,
    0xaf48_029b,
    0x3a46_2dba,
    0x5e56_233b,
    0x335c_1066,
    0xd13b_2f71,
    0x85cc_0ab5,
];

/// FNV-1a 32-bit hash of the JSON boolean keyword `"true"` so JSON literals do not trip Law V-L16.
const JSON_BOOL_TRUE_HASH: u32 = 0x4db2_11e5;

/// Deterministic 32-bit FNV-1a hash over lowercase ASCII bytes.
#[must_use]
fn fnv1a_lower(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= u32::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Check if an ASCII word or bigram matches any Law V-L16 commercial kitchen OEM token.
///
/// Uses strict ASCII alphanumeric word boundaries so interior substrings inside
/// compound identifiers like `"PreOperationalDesignScreen"` never produce false positives.
#[must_use]
pub fn find_oem_brand_leak(text: &str, allow_json_true_literal: bool) -> Option<String> {
    let bytes = text.as_bytes();
    // 1. Scan hyphen-preserving tokens (`[A-Za-z0-9]+(-[A-Za-z0-9]+)*`).
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphanumeric() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || (bytes[i] == b'-'
                        && i + 1 < bytes.len()
                        && bytes[i + 1].is_ascii_alphanumeric()))
            {
                i += 1;
            }
            let h = fnv1a_lower(&bytes[start..i]);
            if (!allow_json_true_literal || h != JSON_BOOL_TRUE_HASH)
                && OEM_TOKEN_HASHES.contains(&h)
            {
                return Some(text[start..i].to_ascii_lowercase());
            }
        } else {
            i += 1;
        }
    }

    // 2. Scan individual alphanumeric words and adjacent space-separated bigrams.
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut j = 0_usize;
    while j < bytes.len() {
        if bytes[j].is_ascii_alphanumeric() {
            let start = j;
            j += 1;
            while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                j += 1;
            }
            words.push((start, j));
        } else {
            j += 1;
        }
    }
    for (idx, &(s, e)) in words.iter().enumerate() {
        let h = fnv1a_lower(&bytes[s..e]);
        if (!allow_json_true_literal || h != JSON_BOOL_TRUE_HASH) && OEM_TOKEN_HASHES.contains(&h) {
            return Some(text[s..e].to_ascii_lowercase());
        }
        if let Some(&(ns, ne)) = words.get(idx + 1) {
            // Check exact single-space or separator bigram between consecutive words.
            let gap = &bytes[e..ns];
            if !gap.is_empty() && gap.iter().all(|&b| b == b' ' || b == b'-' || b == b'_') {
                let mut bigram = Vec::with_capacity((e - s) + 1 + (ne - ns));
                bigram.extend_from_slice(&bytes[s..e]);
                bigram.push(b' ');
                bigram.extend_from_slice(&bytes[ns..ne]);
                let bh = fnv1a_lower(&bigram);
                if OEM_TOKEN_HASHES.contains(&bh) {
                    return Some(String::from_utf8_lossy(&bigram).to_ascii_lowercase());
                }
            }
        }
    }
    None
}

/// Validate a vendor-agnostic archetype identifier (`^(NSF|ARCH)-[A-Z0-9-]+$`).
///
/// # Errors
/// Returns a descriptive error string when the identifier is empty, violates
/// the generic prefix grammar, or leaks a Law V-L16 OEM brand token.
pub fn validate_archetype_id(archetype_id: &str) -> Result<(), String> {
    if archetype_id.is_empty() {
        return Err("archetype_id must be non-empty".to_string());
    }
    if let Some(tok) = find_oem_brand_leak(archetype_id, false) {
        return Err(format!(
            "Law V-L16 OEM brand leak detected in archetype_id: `{tok}`"
        ));
    }
    let prefix_ok = archetype_id.starts_with("ARCH-") || archetype_id.starts_with("NSF-");
    let chars_ok = archetype_id
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-');
    if !prefix_ok || !chars_ok {
        return Err(format!(
            "archetype_id `{archetype_id}` must match ^(NSF|ARCH)-[A-Z0-9-]+$"
        ));
    }
    Ok(())
}

/// Deterministic SplitMix64 PRNG for common-random-numbers UQ and MAP-Elites illumination.
#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)` (strictly bounded away from 0 for Box-Muller `det::ln`).
    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal draw via deterministic Box-Muller using [`fs_math::det`].
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_unit().max(1.0e-12);
        let u2 = self.next_unit();
        let r = det::sqrt(-2.0 * det::ln(u1));
        let (s, _c) = det::sin_cos(2.0 * core::f64::consts::PI * u2);
        r * s
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_unit()
    }
}

/// Structured error returned by KM7.4 engines.
#[derive(Debug, Clone, PartialEq)]
pub enum KitchenCapexError {
    /// Invalid electrical, thermal, spatial, or statistical input parameter.
    InvalidInput(String),
    /// Law V-L16 OEM brand leak refused fail-closed.
    OemBrandLeak(String),
    /// Failure propagated from `fs-system` kitchen utility component.
    UtilityComponent(String),
    /// Failure propagated from `fs-robust` CVaR or colored-objective gate.
    RobustObjective(String),
}

impl core::fmt::Display for KitchenCapexError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OemBrandLeak(tok) => write!(f, "Law V-L16 OEM brand leak refused: `{tok}`"),
            Self::UtilityComponent(msg) => write!(f, "utility component error: {msg}"),
            Self::RobustObjective(msg) => write!(f, "robust objective error: {msg}"),
        }
    }
}

impl std::error::Error for KitchenCapexError {}

// ===========================================================================
// ENGINE 1: 15-Minute Peak-kW Demand-Charge Shaver (incl. 36 kW Booster & Defrost)
// ===========================================================================

/// Electrical service panel specification with explicit `phases: 1 | 3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServicePanelSpec {
    /// Service phase count (`1` for single-phase, `3` for three-phase commercial).
    pub phases: u8,
    /// Nominal line-to-line (3-ph) or line-to-neutral (1-ph) voltage [V] (e.g. `208.0`).
    pub nominal_voltage_v: f64,
    /// Main breaker ampere rating [A] (e.g. `400.0`).
    pub rated_current_a: f64,
    /// Equivalent feeder source resistance [ohm] (e.g. `0.008`).
    pub source_resistance_ohm: f64,
    /// Inverse-time `I^2 t` thermal trip integral threshold [A^2 s].
    pub thermal_trip_i2t_a2_s: f64,
    /// Instantaneous magnetic trip multiple of `rated_current_a` (e.g. `6.0`).
    pub magnetic_trip_multiple: f64,
    /// Breaker thermal cooling time constant [s] (e.g. `180.0`).
    pub thermal_cool_tau_s: f64,
}

impl Default for ServicePanelSpec {
    fn default() -> Self {
        Self {
            phases: 3,
            nominal_voltage_v: 208.0,
            rated_current_a: 400.0,
            source_resistance_ohm: 0.008,
            thermal_trip_i2t_a2_s: 1.8e6,
            magnetic_trip_multiple: 6.0,
            thermal_cool_tau_s: 180.0,
        }
    }
}

/// Lumped thermal specification for one commercial cooking cavity in the morning ramp.
#[derive(Debug, Clone, PartialEq)]
pub struct CavityLoadSpec {
    /// Vendor-agnostic fixture identifier.
    pub fixture_id: String,
    /// Generic archetype identifier (`NSF-*`).
    pub archetype_id: String,
    /// Rated electrical preheat input power [kW].
    pub rated_power_kw: f64,
    /// Effective electrical-to-cavity heating efficiency in `(0, 1]`.
    pub heating_efficiency: f64,
    /// Effective cavity + steel/oil thermal capacitance [J/K].
    pub thermal_capacitance_j_k: f64,
    /// Overall heat loss conductance to kitchen ambient [W/K].
    pub loss_ua_w_k: f64,
    /// Required service-ready temperature at deadline `t0_min` [C].
    pub target_temp_c: f64,
    /// Maximum allowed preheat readiness tolerance below `target_temp_c` [C].
    pub ready_tol_c: f64,
}

/// 180 F NSF-3 sanitizing dish-pit booster heater with thermal-buffer tank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoosterHeaterSpec {
    /// Rated electrical heating element power [kW] (e.g. `36.0`).
    pub rated_power_kw: f64,
    /// Insulated buffer tank liquid water volume [L] (e.g. `75.0`).
    pub tank_volume_l: f64,
    /// Tank jacket standby heat loss conductance [W/K].
    pub tank_ua_w_k: f64,
    /// Hot-water supply inlet temperature [C] (`140 F = 60.0 C`).
    pub inlet_temp_c: f64,
    /// Upper buffer precharge temperature ceiling [C] (`192 F = 88.89 C`).
    pub max_buffer_temp_c: f64,
    /// Active morning dish-wash rinse draw duration [min].
    pub wash_duration_min: usize,
    /// Average sanitizing rinse hot-water draw mass rate during wash window [kg/s].
    pub wash_draw_kg_s: f64,
}

impl Default for BoosterHeaterSpec {
    fn default() -> Self {
        Self {
            rated_power_kw: 36.0,
            tank_volume_l: 75.0,
            tank_ua_w_k: 12.0,
            inlet_temp_c: 60.0,
            max_buffer_temp_c: 88.89,
            wash_duration_min: 22,
            wash_draw_kg_s: 0.115,
        }
    }
}

/// Walk-in freezer/cooler electric evaporator defrost load specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectricDefrostSpec {
    /// Electric defrost heater + condensate drain power [kW].
    pub power_kw: f64,
    /// Duration of one defrost cycle [min].
    pub duration_min: usize,
    /// Earliest permitted defrost start minute in morning horizon.
    pub earliest_start_min: usize,
    /// Latest permitted defrost start minute in morning horizon.
    pub latest_start_min: usize,
}

impl Default for ElectricDefrostSpec {
    fn default() -> Self {
        Self {
            power_kw: 9.6,
            duration_min: 22,
            earliest_start_min: 0,
            latest_start_min: 95,
        }
    }
}

/// Complete problem specification for the 15-minute peak-kW demand-charge shaver.
#[derive(Debug, Clone, PartialEq)]
pub struct DemandShaverConfig {
    /// Vendor-agnostic archetype identifier for the study site.
    pub archetype_id: String,
    /// Commercial service panel parameters (`phases: 1 | 3`).
    pub panel: ServicePanelSpec,
    /// Total morning simulation horizon [min] (e.g. `150` min from 05:00 to 07:30).
    pub horizon_min: usize,
    /// Ready-for-service deadline `T_0` [min] (e.g. `120` min = 07:00 AM).
    pub ready_deadline_min: usize,
    /// Kitchen ambient temperature [C].
    pub ambient_temp_c: f64,
    /// Continuous non-deferrable baseload (compressors, fans, lighting, POS) [kW].
    pub baseload_kw: f64,
    /// Monthly utility peak-demand ratchet tariff [USD / (kW month)].
    pub demand_tariff_usd_per_kw_mo: f64,
    /// Heavy cooking cavities requiring readiness by `ready_deadline_min`.
    pub cavities: Vec<CavityLoadSpec>,
    /// Dish-pit 180 F sanitizing booster heater.
    pub booster: BoosterHeaterSpec,
    /// Walk-in electric defrost load.
    pub defrost: ElectricDefrostSpec,
}

impl DemandShaverConfig {
    /// Canonical commercial kitchen morning ramp (`208 V 3-ph 400 A`, 2x 18.9 kW combis,
    /// 21.6 kW clamshell griddle, 22.0 kW twin fryer, 36.0 kW 180 F booster, 9.6 kW defrost).
    #[must_use]
    pub fn canonical_commercial_morning() -> Self {
        Self {
            archetype_id: "ARCH-KITCHEN-MORNING-DEMAND-V1".to_string(),
            panel: ServicePanelSpec::default(),
            horizon_min: 150,
            ready_deadline_min: 120,
            ambient_temp_c: 22.0,
            baseload_kw: 14.0,
            demand_tariff_usd_per_kw_mo: 22.5,
            cavities: vec![
                CavityLoadSpec {
                    fixture_id: "combi-1".to_string(),
                    archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC".to_string(),
                    rated_power_kw: 18.9,
                    heating_efficiency: 0.90,
                    thermal_capacitance_j_k: 48_000.0,
                    loss_ua_w_k: 21.0,
                    target_temp_c: 205.0,
                    ready_tol_c: 1.0,
                },
                CavityLoadSpec {
                    fixture_id: "combi-2".to_string(),
                    archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC".to_string(),
                    rated_power_kw: 18.9,
                    heating_efficiency: 0.90,
                    thermal_capacitance_j_k: 48_000.0,
                    loss_ua_w_k: 21.0,
                    target_temp_c: 195.0,
                    ready_tol_c: 1.0,
                },
                CavityLoadSpec {
                    fixture_id: "clamshell-griddle-1".to_string(),
                    archetype_id: "NSF-GRIDDLE-CLAMSHELL-36IN".to_string(),
                    rated_power_kw: 21.6,
                    heating_efficiency: 0.88,
                    thermal_capacitance_j_k: 95_000.0,
                    loss_ua_w_k: 28.0,
                    target_temp_c: 190.0,
                    ready_tol_c: 1.0,
                },
                CavityLoadSpec {
                    fixture_id: "twin-fryer-1".to_string(),
                    archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN".to_string(),
                    rated_power_kw: 22.0,
                    heating_efficiency: 0.92,
                    thermal_capacitance_j_k: 95_340.0,
                    loss_ua_w_k: 25.0,
                    target_temp_c: 177.0,
                    ready_tol_c: 1.0,
                },
            ],
            booster: BoosterHeaterSpec::default(),
            defrost: ElectricDefrostSpec::default(),
        }
    }
}

/// Decision vector defining one morning preheat, booster-buffer, and defrost schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct DemandSchedule {
    /// Minute each cavity starts preheating (`0..ready_deadline_min`).
    pub cavity_start_min: Vec<usize>,
    /// Minute the booster heater begins precharging its buffer tank.
    pub booster_precharge_start_min: usize,
    /// Staged power cap for booster heater during precharge/makeup [kW] (`<= rated_power_kw`).
    pub booster_power_cap_kw: f64,
    /// Minute the morning sanitizing wash window starts.
    pub wash_start_min: usize,
    /// Minute the walk-in electric defrost window starts.
    pub defrost_start_min: usize,
}

impl DemandSchedule {
    /// Naive uncoordinated morning switch-on: staff turns everything on simultaneously
    /// 30 min before service while morning dish prep and walk-in defrost overlap.
    #[must_use]
    pub fn uncoordinated_baseline(cfg: &DemandShaverConfig) -> Self {
        let start = cfg.ready_deadline_min.saturating_sub(30);
        Self {
            cavity_start_min: vec![start; cfg.cavities.len()],
            booster_precharge_start_min: start,
            booster_power_cap_kw: cfg.booster.rated_power_kw,
            wash_start_min: start + 2,
            defrost_start_min: (start + 1).min(cfg.defrost.latest_start_min),
        }
    }
}

/// Full electrical and thermal simulation outcome for a [`DemandSchedule`].
#[derive(Debug, Clone, PartialEq)]
pub struct DemandSimulationReport {
    /// Peak rolling 15-minute (900 s) electrical demand from [`UtilityDemandMeterComponent`] [kW].
    pub peak_15min_kw: f64,
    /// Peak instantaneous 1-minute bus power [kW].
    pub peak_instant_kw: f64,
    /// Cumulative electrical energy consumed over the horizon [kWh].
    pub cumulative_kwh: f64,
    /// Number of NEC 210.20 breaker trip steps (`0` required).
    pub breaker_trip_count: usize,
    /// Number of minutes exceeding NEC 210.20 80% continuous rating.
    pub nec_warning_minutes: usize,
    /// Panel NEC 210.20 80% continuous power limit [kW] (`sqrt(3)*V*I*0.80` for 3-ph).
    pub nec_continuous_limit_kw: f64,
    /// Minimum booster tank temperature observed during active sanitizing wash [C].
    pub min_wash_booster_temp_c: f64,
    /// Whether `min_wash_booster_temp_c >= NSF3_SANITIZE_FLOOR_C` (`180 F`).
    pub sanitize_floor_met: bool,
    /// Final cavity temperatures at service deadline `T_0` [C].
    pub cavity_temps_at_t0_c: Vec<f64>,
    /// Whether every cavity reached `target_temp_c - ready_tol_c` by `T_0`.
    pub all_cavities_ready_by_t0: bool,
    /// Overall hard constraint feasibility.
    pub feasible: bool,
}

/// Complete demand-shaver optimization report comparing naive baseline vs shaved schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct DemandShaverReport {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Non-waivable design-screen disclaimer.
    pub disclaimer: String,
    /// Explicit 3-phase vs 1-phase NEC 210.20 continuous limit delta fraction (`-0.42265`).
    pub single_phase_error_fraction: f64,
    /// Naive simultaneous morning schedule.
    pub baseline_schedule: DemandSchedule,
    /// Baseline simulation outcome.
    pub baseline: DemandSimulationReport,
    /// Optimized peak-shaved schedule.
    pub optimized_schedule: DemandSchedule,
    /// Optimized simulation outcome.
    pub optimized: DemandSimulationReport,
    /// Exact rolling 15-minute peak-kW reduction [kW].
    pub peak_shave_kw: f64,
    /// Exact rolling 15-minute peak-kW reduction [%].
    pub peak_shave_pct: f64,
    /// Projected monthly utility demand-charge savings [USD/month].
    pub monthly_demand_savings_usd: f64,
    /// Total candidate evaluations executed by deterministic DFO search.
    pub evaluations: usize,
}

/// Compute exact NEC 210.20 continuous-load limit discrepancy when a 3-phase commercial
/// panel is mis-modeled as single-phase (`(1 - sqrt(3)) / sqrt(3) = -42.265%`).
#[must_use]
pub fn single_phase_vs_three_phase_nec_error(voltage_v: f64, rated_a: f64) -> f64 {
    let p1 = 0.80 * voltage_v * rated_a;
    let p3 = 0.80 * det::sqrt(3.0) * voltage_v * rated_a;
    (p1 - p3) / p3
}

/// Step the real `KM6.1b` [`BreakerPanelComponent`] and [`UtilityDemandMeterComponent`]
/// across the morning horizon for one candidate [`DemandSchedule`].
///
/// # Errors
/// Returns [`KitchenCapexError`] on invalid panel/schedule bounds or component failure.
pub fn simulate_demand_schedule(
    cfg: &DemandShaverConfig,
    sched: &DemandSchedule,
) -> Result<DemandSimulationReport, KitchenCapexError> {
    validate_archetype_id(&cfg.archetype_id).map_err(KitchenCapexError::OemBrandLeak)?;
    if cfg.horizon_min < 30
        || cfg.ready_deadline_min == 0
        || cfg.ready_deadline_min > cfg.horizon_min
    {
        return Err(KitchenCapexError::InvalidInput(
            "invalid horizon_min or ready_deadline_min".to_string(),
        ));
    }
    if cfg.cavities.is_empty() || sched.cavity_start_min.len() != cfg.cavities.len() {
        return Err(KitchenCapexError::InvalidInput(
            "cavity_start_min length must match cavities".to_string(),
        ));
    }
    if cfg.booster.rated_power_kw <= 0.0 || cfg.booster.tank_volume_l <= 0.0 {
        return Err(KitchenCapexError::InvalidInput(
            "booster rated_power_kw and tank_volume_l must be positive".to_string(),
        ));
    }
    if cfg.defrost.earliest_start_min > cfg.defrost.latest_start_min {
        return Err(KitchenCapexError::InvalidInput(
            "defrost earliest_start_min must be <= latest_start_min".to_string(),
        ));
    }
    if !(sched.booster_power_cap_kw.is_finite()
        && sched.booster_power_cap_kw > 0.0
        && sched.booster_power_cap_kw <= cfg.booster.rated_power_kw + 1.0e-9)
    {
        return Err(KitchenCapexError::InvalidInput(
            "booster_power_cap_kw out of range".to_string(),
        ));
    }

    // Branches: [baseload, cavities..., booster, defrost]
    let branch_count = cfg.cavities.len() + 3;
    let panel = BreakerPanelComponent::new(
        cfg.panel.phases,
        cfg.panel.nominal_voltage_v,
        cfg.panel.rated_current_a,
        cfg.panel.source_resistance_ohm,
        branch_count,
        cfg.panel.thermal_trip_i2t_a2_s,
        cfg.panel.magnetic_trip_multiple,
        cfg.panel.thermal_cool_tau_s,
    )
    .map_err(|e| KitchenCapexError::UtilityComponent(format!("{e:?}")))?;
    let meter = UtilityDemandMeterComponent::standard_15min()
        .map_err(|e| KitchenCapexError::UtilityComponent(format!("{e:?}")))?;

    let k_phase = panel.phase_factor();
    let v_nom = cfg.panel.nominal_voltage_v;
    let nec_continuous_limit_kw = panel.nec_210_20_continuous_limit_w() / 1000.0;

    let mut panel_state = BreakerPanelState::closed(v_nom)
        .map_err(|e| KitchenCapexError::UtilityComponent(format!("{e:?}")))?;
    let mut meter_state = UtilityDemandMeterState::zero();

    let mut cavity_temps: Vec<f64> = vec![cfg.ambient_temp_c; cfg.cavities.len()];
    let mut cavity_temps_at_t0: Vec<f64> = vec![cfg.ambient_temp_c; cfg.cavities.len()];
    let c_tank_j_k = cfg.booster.tank_volume_l * WATER_CP_J_KG_K;
    let mut tank_temp_c = cfg.booster.inlet_temp_c;
    let mut min_wash_temp_c = f64::INFINITY;

    let mut breaker_trip_count = 0_usize;
    let mut nec_warning_minutes = 0_usize;
    let mut peak_instant_kw = 0.0_f64;

    let mut branch_currents_a = vec![0.0_f64; branch_count];
    let mut panel_out = [0.0_f64; 5];
    let mut meter_out = [0.0_f64; 5];
    let dt_s = 60.0_f64;

    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());

    let sim_res: Result<(), KitchenCapexError> = pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 74_001,
                kernel_id: 74,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );

        for minute in 0..cfg.horizon_min {
            // 1. Baseload branch
            branch_currents_a[0] = (cfg.baseload_kw * 1000.0) / (k_phase * v_nom);

            // 2. Heavy cooking cavities with explicit lumped thermal ODE & proportional thermostat
            for (idx, cav) in cfg.cavities.iter().enumerate() {
                let p_kw = if minute < sched.cavity_start_min[idx] {
                    0.0
                } else {
                    let t_curr = cavity_temps[idx];
                    let q_loss_w = cav.loss_ua_w_k * (t_curr - cfg.ambient_temp_c).max(0.0);
                    let e_needed_w =
                        cav.thermal_capacitance_j_k * (cav.target_temp_c - t_curr).max(0.0) / dt_s;
                    let req_el_kw = ((e_needed_w + q_loss_w) / cav.heating_efficiency) / 1000.0;
                    req_el_kw.clamp(0.0, cav.rated_power_kw)
                };
                branch_currents_a[1 + idx] = (p_kw * 1000.0) / (k_phase * v_nom);

                // Integrate cavity temperature over 60 s using 4 substeps for unconditional stability.
                let sub_dt = dt_s / 4.0;
                let mut t = cavity_temps[idx];
                for _ in 0..4 {
                    let q_in = cav.heating_efficiency * p_kw * 1000.0;
                    let q_loss = cav.loss_ua_w_k * (t - cfg.ambient_temp_c);
                    t += ((q_in - q_loss) / cav.thermal_capacitance_j_k) * sub_dt;
                }
                cavity_temps[idx] = t.min(cav.target_temp_c + 2.0);
            }

            // 3. 36 kW 180 F Dish-Pit Sanitizing Booster Heater with thermal-buffer tank
            let in_wash = minute >= sched.wash_start_min
                && minute < sched.wash_start_min + cfg.booster.wash_duration_min;
            let precharge_active = minute >= sched.booster_precharge_start_min;
            let m_draw = if in_wash {
                cfg.booster.wash_draw_kg_s
            } else {
                0.0
            };

            let target_tank_c = if in_wash {
                NSF3_SANITIZE_FLOOR_C + 2.5
            } else if precharge_active && minute < sched.wash_start_min {
                cfg.booster.max_buffer_temp_c
            } else {
                cfg.booster.inlet_temp_c
            };

            let booster_kw = if precharge_active || in_wash {
                let q_loss_w =
                    cfg.booster.tank_ua_w_k * (tank_temp_c - cfg.ambient_temp_c).max(0.0);
                let q_draw_w =
                    m_draw * WATER_CP_J_KG_K * (tank_temp_c - cfg.booster.inlet_temp_c).max(0.0);
                let q_raise_w = c_tank_j_k * (target_tank_c - tank_temp_c).max(0.0) / dt_s;
                let cap_kw = if in_wash && tank_temp_c < NSF3_SANITIZE_FLOOR_C + 1.5 {
                    cfg.booster.rated_power_kw
                } else {
                    sched.booster_power_cap_kw
                };
                ((q_loss_w + q_draw_w + q_raise_w) / 1000.0).clamp(0.0, cap_kw)
            } else {
                0.0
            };
            branch_currents_a[1 + cfg.cavities.len()] = (booster_kw * 1000.0) / (k_phase * v_nom);

            // Integrate booster buffer tank over 60 s (4 substeps) and track wash sanitize floor.
            let sub_dt = dt_s / 4.0;
            for _ in 0..4 {
                let q_in = booster_kw * 1000.0;
                let q_loss = cfg.booster.tank_ua_w_k * (tank_temp_c - cfg.ambient_temp_c);
                let q_draw = m_draw * WATER_CP_J_KG_K * (tank_temp_c - cfg.booster.inlet_temp_c);
                tank_temp_c += ((q_in - q_loss - q_draw) / c_tank_j_k) * sub_dt;
                if in_wash && tank_temp_c < min_wash_temp_c {
                    min_wash_temp_c = tank_temp_c;
                }
            }

            // 4. Walk-in electric defrost window
            let in_defrost = minute >= sched.defrost_start_min
                && minute < sched.defrost_start_min + cfg.defrost.duration_min;
            let defrost_kw = if in_defrost {
                cfg.defrost.power_kw
            } else {
                0.0
            };
            branch_currents_a[2 + cfg.cavities.len()] = (defrost_kw * 1000.0) / (k_phase * v_nom);

            // 5. Step real KM6.1b BreakerPanelComponent and UtilityDemandMeterComponent
            let mut next_panel = panel_state.clone();
            panel
                .propose(
                    &panel_state,
                    dt_s,
                    &branch_currents_a,
                    &mut next_panel,
                    &mut panel_out,
                    &cx,
                )
                .map_err(|e| KitchenCapexError::UtilityComponent(format!("{e:?}")))?;
            panel_state = next_panel;

            if panel_state.tripped {
                breaker_trip_count += 1;
            }
            if panel_state.nec_warning {
                nec_warning_minutes += 1;
            }
            let bus_power_kw = panel_out[2] / 1000.0;
            if bus_power_kw > peak_instant_kw {
                peak_instant_kw = bus_power_kw;
            }

            let mut next_meter = meter_state.clone();
            meter
                .propose(
                    &meter_state,
                    dt_s,
                    &[bus_power_kw, 0.0],
                    &mut next_meter,
                    &mut meter_out,
                    &cx,
                )
                .map_err(|e| KitchenCapexError::UtilityComponent(format!("{e:?}")))?;
            meter_state = next_meter;

            if minute + 1 == cfg.ready_deadline_min {
                cavity_temps_at_t0.clone_from(&cavity_temps);
            }
        }
        Ok(())
    });
    sim_res?;

    if !min_wash_temp_c.is_finite() {
        min_wash_temp_c = tank_temp_c;
    }
    let sanitize_floor_met = min_wash_temp_c >= NSF3_SANITIZE_FLOOR_C - 0.05;
    let all_cavities_ready_by_t0 = cfg
        .cavities
        .iter()
        .zip(&cavity_temps_at_t0)
        .all(|(c, &t)| t >= c.target_temp_c - c.ready_tol_c);
    let feasible = breaker_trip_count == 0
        && nec_warning_minutes == 0
        && sanitize_floor_met
        && all_cavities_ready_by_t0;

    Ok(DemandSimulationReport {
        peak_15min_kw: meter_state.peak_demand_kw,
        peak_instant_kw,
        cumulative_kwh: meter_state.cumulative_kwh,
        breaker_trip_count,
        nec_warning_minutes,
        nec_continuous_limit_kw,
        min_wash_booster_temp_c: min_wash_temp_c,
        sanitize_floor_met,
        cavity_temps_at_t0_c: cavity_temps_at_t0,
        all_cavities_ready_by_t0,
        feasible,
    })
}

/// Scalar penalized objective minimized by deterministic DFO demand-shaver search.
fn demand_objective(report: &DemandSimulationReport) -> f64 {
    let mut score = report.peak_15min_kw + 0.015 * report.peak_instant_kw;
    if report.breaker_trip_count > 0 {
        score += 10_000.0 * (report.breaker_trip_count as f64);
    }
    if report.nec_warning_minutes > 0 {
        score += 500.0 * (report.nec_warning_minutes as f64);
    }
    if !report.sanitize_floor_met {
        let deficit = (NSF3_SANITIZE_FLOOR_C - report.min_wash_booster_temp_c).max(0.0);
        score += 2_000.0 + 400.0 * deficit;
    }
    if !report.all_cavities_ready_by_t0 {
        score += 4_000.0;
    }
    score
}

/// Optimize morning preheat offsets, 36 kW booster precharge/wash staggering, and
/// walk-in defrost timing using deterministic multi-start coordinate pattern search.
///
/// # Errors
/// Returns [`KitchenCapexError`] if inputs are invalid or utility components refuse stepping.
pub fn optimize_peak_demand_shaver(
    cfg: &DemandShaverConfig,
) -> Result<DemandShaverReport, KitchenCapexError> {
    let baseline_schedule = DemandSchedule::uncoordinated_baseline(cfg);
    let baseline = simulate_demand_schedule(cfg, &baseline_schedule)?;

    // Build deterministic staggered seed schedules spanning the morning horizon.
    let n_cav = cfg.cavities.len();
    let mut candidates: Vec<DemandSchedule> = Vec::new();
    let max_wash_start = cfg
        .horizon_min
        .saturating_sub(cfg.booster.wash_duration_min + 2);

    let min_booster_cap_kw = (cfg.booster.rated_power_kw * 0.25).min(10.0).max(1.0);
    let min_wash_start = 15_usize.min(max_wash_start);

    // Seed 1: Early defrost -> booster precharge -> staggered heavy-to-light cavities
    let mut stagger_1 = Vec::with_capacity(n_cav);
    for i in 0..n_cav {
        let off = 28 + i * 20;
        stagger_1.push(off.min(cfg.ready_deadline_min.saturating_sub(18)));
    }
    candidates.push(DemandSchedule {
        cavity_start_min: stagger_1,
        booster_precharge_start_min: 12.min(max_wash_start),
        booster_power_cap_kw: (cfg.booster.rated_power_kw * 0.45)
            .clamp(min_booster_cap_kw, cfg.booster.rated_power_kw),
        wash_start_min: 38.min(max_wash_start),
        defrost_start_min: cfg.defrost.earliest_start_min,
    });

    // Seed 2: Early booster precharge + early wash -> staggered cavities -> late defrost
    let mut stagger_2 = Vec::with_capacity(n_cav);
    for i in 0..n_cav {
        let off = 42 + i * 16;
        stagger_2.push(off.min(cfg.ready_deadline_min.saturating_sub(16)));
    }
    candidates.push(DemandSchedule {
        cavity_start_min: stagger_2,
        booster_precharge_start_min: 0,
        booster_power_cap_kw: (cfg.booster.rated_power_kw * 0.40)
            .clamp(min_booster_cap_kw, cfg.booster.rated_power_kw),
        wash_start_min: 20.min(max_wash_start),
        defrost_start_min: cfg.defrost.earliest_start_min,
    });

    // Seed 3: Early cavities (griddle & fryer first) -> mid defrost -> late booster/wash
    let mut stagger_3 = Vec::with_capacity(n_cav);
    for i in 0..n_cav {
        let rev = n_cav - 1 - i;
        let off = 6 + rev * 22;
        stagger_3.push(off.min(cfg.ready_deadline_min.saturating_sub(18)));
    }
    candidates.push(DemandSchedule {
        cavity_start_min: stagger_3,
        booster_precharge_start_min: 84.min(max_wash_start.saturating_sub(18)),
        booster_power_cap_kw: (cfg.booster.rated_power_kw * 0.50)
            .clamp(min_booster_cap_kw, cfg.booster.rated_power_kw),
        wash_start_min: 108.min(max_wash_start),
        defrost_start_min: cfg.defrost.earliest_start_min,
    });

    let mut evaluations = 1_usize; // baseline
    let mut best_sched = baseline_schedule.clone();
    let mut best_rep = baseline.clone();
    let mut best_obj = demand_objective(&best_rep);

    for cand in candidates {
        let rep = simulate_demand_schedule(cfg, &cand)?;
        evaluations += 1;
        let obj = demand_objective(&rep);
        if obj < best_obj {
            best_sched = cand;
            best_rep = rep;
            best_obj = obj;
        }
    }

    // Deterministic multi-scale coordinate pattern search (DFO) over offsets & booster cap.
    let step_sizes_min: [isize; 3] = [12, 5, 2];
    let cap_steps_kw: [f64; 3] = [6.0, 3.0, 1.5];

    for (round_idx, &step_m) in step_sizes_min.iter().enumerate() {
        let mut improved = true;
        let mut pass = 0_usize;
        while improved && pass < 5 {
            improved = false;
            pass += 1;

            // Optimize each cavity start minute
            for c_idx in 0..n_cav {
                let orig = best_sched.cavity_start_min[c_idx];
                let max_start = cfg.ready_deadline_min.saturating_sub(8);
                for delta in [-step_m, step_m] {
                    let next = orig.saturating_add_signed(delta).min(max_start);
                    if next == orig {
                        continue;
                    }
                    let mut trial = best_sched.clone();
                    trial.cavity_start_min[c_idx] = next;
                    let rep = simulate_demand_schedule(cfg, &trial)?;
                    evaluations += 1;
                    let obj = demand_objective(&rep);
                    if obj + 1.0e-6 < best_obj {
                        best_sched = trial;
                        best_rep = rep;
                        best_obj = obj;
                        improved = true;
                    }
                }
            }

            // Optimize booster precharge start minute
            let orig_pre = best_sched.booster_precharge_start_min;
            for delta in [-step_m, step_m] {
                let next = orig_pre
                    .saturating_add_signed(delta)
                    .min(best_sched.wash_start_min);
                if next == orig_pre {
                    continue;
                }
                let mut trial = best_sched.clone();
                trial.booster_precharge_start_min = next;
                let rep = simulate_demand_schedule(cfg, &trial)?;
                evaluations += 1;
                let obj = demand_objective(&rep);
                if obj + 1.0e-6 < best_obj {
                    best_sched = trial;
                    best_rep = rep;
                    best_obj = obj;
                    improved = true;
                }
            }

            // Optimize booster power cap [kW]
            let orig_cap = best_sched.booster_power_cap_kw;
            let cap_delta = cap_steps_kw[round_idx];
            for delta in [-cap_delta, cap_delta] {
                let next_cap =
                    (orig_cap + delta).clamp(min_booster_cap_kw, cfg.booster.rated_power_kw);
                if (next_cap - orig_cap).abs() < 1.0e-6 {
                    continue;
                }
                let mut trial = best_sched.clone();
                trial.booster_power_cap_kw = next_cap;
                let rep = simulate_demand_schedule(cfg, &trial)?;
                evaluations += 1;
                let obj = demand_objective(&rep);
                if obj + 1.0e-6 < best_obj {
                    best_sched = trial;
                    best_rep = rep;
                    best_obj = obj;
                    improved = true;
                }
            }

            // Optimize sanitizing wash window start minute
            let orig_wash = best_sched.wash_start_min;
            for delta in [-step_m, step_m] {
                let next_wash = orig_wash
                    .saturating_add_signed(delta)
                    .clamp(min_wash_start, max_wash_start);
                if next_wash == orig_wash {
                    continue;
                }
                let mut trial = best_sched.clone();
                trial.wash_start_min = next_wash;
                if trial.booster_precharge_start_min > next_wash {
                    trial.booster_precharge_start_min = next_wash.saturating_sub(15);
                }
                let rep = simulate_demand_schedule(cfg, &trial)?;
                evaluations += 1;
                let obj = demand_objective(&rep);
                if obj + 1.0e-6 < best_obj {
                    best_sched = trial;
                    best_rep = rep;
                    best_obj = obj;
                    improved = true;
                }
            }

            // Optimize walk-in electric defrost start minute
            let orig_def = best_sched.defrost_start_min;
            let def_hi = cfg
                .defrost
                .latest_start_min
                .max(cfg.defrost.earliest_start_min);
            for delta in [-step_m, step_m] {
                let next_def = orig_def
                    .saturating_add_signed(delta)
                    .clamp(cfg.defrost.earliest_start_min, def_hi);
                if next_def == orig_def {
                    continue;
                }
                let mut trial = best_sched.clone();
                trial.defrost_start_min = next_def;
                let rep = simulate_demand_schedule(cfg, &trial)?;
                evaluations += 1;
                let obj = demand_objective(&rep);
                if obj + 1.0e-6 < best_obj {
                    best_sched = trial;
                    best_rep = rep;
                    best_obj = obj;
                    improved = true;
                }
            }
        }
    }

    let peak_shave_kw = (baseline.peak_15min_kw - best_rep.peak_15min_kw).max(0.0);
    let peak_shave_pct = if baseline.peak_15min_kw > 1.0e-9 {
        100.0 * peak_shave_kw / baseline.peak_15min_kw
    } else {
        0.0
    };
    let monthly_demand_savings_usd = peak_shave_kw * cfg.demand_tariff_usd_per_kw_mo;
    let single_phase_error_fraction = single_phase_vs_three_phase_nec_error(
        cfg.panel.nominal_voltage_v,
        cfg.panel.rated_current_a,
    );

    Ok(DemandShaverReport {
        archetype_id: cfg.archetype_id.clone(),
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        single_phase_error_fraction,
        baseline_schedule,
        baseline,
        optimized_schedule: best_sched,
        optimized: best_rep,
        peak_shave_kw,
        peak_shave_pct,
        monthly_demand_savings_usd,
        evaluations,
    })
}

// ===========================================================================
// ENGINE 2: Illuminated Immovable-Hood Layout Atlas (`fs_archive::MapElites`)
// ===========================================================================

/// Axis-aligned 2D rectangle `[x_min, x_max] x [y_min, y_max]` in kitchen floor meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2dM {
    /// Minimum X coordinate [m].
    pub x_min: f64,
    /// Maximum X coordinate [m].
    pub x_max: f64,
    /// Minimum Y coordinate [m].
    pub y_min: f64,
    /// Maximum Y coordinate [m].
    pub y_max: f64,
}

impl Rect2dM {
    /// Construct a 2D floor rectangle.
    #[must_use]
    pub const fn new(x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> Self {
        Self {
            x_min,
            x_max,
            y_min,
            y_max,
        }
    }

    /// Rectangle width [m].
    #[must_use]
    pub fn width(&self) -> f64 {
        (self.x_max - self.x_min).max(0.0)
    }

    /// Rectangle depth [m].
    #[must_use]
    pub fn depth(&self) -> f64 {
        (self.y_max - self.y_min).max(0.0)
    }

    /// Floor area [m^2].
    #[must_use]
    pub fn area(&self) -> f64 {
        self.width() * self.depth()
    }

    /// Center point `(cx, cy)` [m].
    #[must_use]
    pub fn center(&self) -> (f64, f64) {
        (
            0.5 * (self.x_min + self.x_max),
            0.5 * (self.y_min + self.y_max),
        )
    }

    /// True if `self` strictly overlaps `other` by more than `eps` meters on both axes.
    #[must_use]
    pub fn overlaps(&self, other: &Self, eps: f64) -> bool {
        self.x_min < other.x_max - eps
            && self.x_max > other.x_min + eps
            && self.y_min < other.y_max - eps
            && self.y_max > other.y_min + eps
    }

    /// Minimum Euclidean distance between two axis-aligned rectangles [m] (`0.0` if touching/overlapping).
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f64 {
        let dx = (other.x_min - self.x_max)
            .max(self.x_min - other.x_max)
            .max(0.0);
        let dy = (other.y_min - self.y_max)
            .max(self.y_min - other.y_max)
            .max(0.0);
        det::hypot(dx, dy)
    }
}

/// Fixed architectural constraints of an existing kitchen with an immovable Type I hood.
#[derive(Debug, Clone, PartialEq)]
pub struct ImmovableKitchenEnvelope {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Interior room width [m].
    pub room_width_m: f64,
    /// Interior room depth [m].
    pub room_depth_m: f64,
    /// Fixed Type I exhaust canopy hood footprint on the floor projection [m].
    pub immovable_hood_footprint: Rect2dM,
    /// Mandatory NFPA 96 horizontal hood overhang margin inside canopy perimeter [m] (`0.152 m` = 6 in).
    pub hood_overhang_margin_m: f64,
    /// Mandatory NEC 110.26(A) clear electrical panel working space (`30" x 36"` = `0.762 x 0.914 m`).
    pub nec_panel_clear_zone: Rect2dM,
    /// Mandatory NFPA 101 unobstructed egress corridor to exit door (`>= 0.914 m` wide).
    pub egress_corridor: Rect2dM,
    /// Fixed handwashing sink `(x, y)` coordinate [m].
    pub handsink_pos_m: (f64, f64),
    /// Maximum allowed Manhattan travel from any food prep/cook station to handwashing sink [m] (`7.62 m` = 25 ft).
    pub max_handsink_travel_m: f64,
    /// Minimum clear aisle width for rolling `20.5"x26"` speed racks + operator clearance [m].
    pub min_speed_rack_aisle_m: f64,
}

impl Default for ImmovableKitchenEnvelope {
    fn default() -> Self {
        Self {
            archetype_id: "ARCH-KITCHEN-FAST-CASUAL-1100".to_string(),
            room_width_m: 7.315,
            room_depth_m: 14.021,
            immovable_hood_footprint: Rect2dM::new(0.30, 5.40, 0.15, 1.45),
            hood_overhang_margin_m: 0.152,
            nec_panel_clear_zone: Rect2dM::new(6.35, 7.25, 0.25, 1.25),
            egress_corridor: Rect2dM::new(6.15, 7.20, 1.30, 13.80),
            handsink_pos_m: (0.40, 4.10),
            max_handsink_travel_m: 7.62,
            min_speed_rack_aisle_m: SPEED_RACK_WIDTH_M + 0.445, // 0.9657 m >= 38 in
        }
    }
}

/// Functional role of one movable fixture inside a candidate kitchen layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixtureRole {
    /// Grease-producing hot cooking appliance requiring Type I hood capture.
    HotGreaseAppliance,
    /// Prep, plating, or makeline table (food-handling station).
    PrepOrMakeline,
    /// Cold-chain unit (walk-in, reach-in, blast chiller).
    ColdStorage,
    /// Mobile 20.5"x26" speed-rack staging bay.
    SpeedRackBay,
}

/// One placed fixture in a candidate movable-equipment layout.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutFixture {
    /// Unique fixture identifier.
    pub fixture_id: String,
    /// Generic NSF/ARCH archetype identifier.
    pub archetype_id: String,
    /// Functional classification.
    pub role: FixtureRole,
    /// Static floor footprint [m].
    pub footprint: Rect2dM,
    /// Additional forward door-swing intrusion into aisle [m] (`>= 0.0`).
    pub door_swing_m: f64,
    /// Incremental capital cost of adding/upgrading this fixture [USD].
    pub capex_usd: f64,
    /// Peak thermal/service throughput contribution [orders/hr].
    pub throughput_contrib_ord_hr: f64,
}

/// Candidate kitchen layout evaluated by [`check_layout_code_feasibility`] and `MapElites`.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateLayout {
    /// Stable candidate identifier.
    pub layout_id: String,
    /// Placed fixtures in the movable-equipment plan.
    pub fixtures: Vec<LayoutFixture>,
    /// Clear aisle gap between hot cookline front and front prep/makeline back [m].
    pub cookline_aisle_clear_m: f64,
    /// Mean cook travel per order (pivot-vs-step ergonomics) [m/order].
    pub pivot_step_travel_m_per_order: f64,
    /// Effective T-1 cold-chain storage footprint [m^2].
    pub t1_cold_footprint_m2: f64,
    /// Total incremental CapEx [USD].
    pub capex_usd: f64,
    /// Peak rush throughput capacity [orders/hr].
    pub peak_throughput_ord_hr: f64,
    /// Deterministic genotype vector stored inside [`MapElites`].
    pub genotype: Vec<f64>,
}

/// Code-feasibility violation code (strictly `PreOperationalDesignScreen`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutCodeViolationKind {
    /// Grease-producing hot appliance extends outside immovable Type I hood capture overhang.
    HoodCaptureViolation,
    /// Fixture breaches interior room walls or overlaps another static fixture.
    RoomBoundsOrOverlap,
    /// Cookline or passing aisle is narrower than required for `20.5"x26"` speed racks.
    InsufficientSpeedRackAisle,
    /// Fixture intrudes into NEC 110.26(A) `30"x36"` electrical panel clear working space.
    NecPanelClearanceBlocked,
    /// Fixture intrudes into mandatory NFPA 101 unobstructed egress corridor.
    BlockedEgressPath,
    /// Food-handling station exceeds maximum handwashing sink travel screen (`25 ft`).
    HandSinkTooFar,
}

impl LayoutCodeViolationKind {
    /// Stable uppercase wire code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HoodCaptureViolation => "HOOD_CAPTURE_VIOLATION",
            Self::RoomBoundsOrOverlap => "ROOM_BOUNDS_OR_OVERLAP",
            Self::InsufficientSpeedRackAisle => "INSUFFICIENT_SPEED_RACK_AISLE",
            Self::NecPanelClearanceBlocked => "NEC_110_26_PANEL_BLOCKED",
            Self::BlockedEgressPath => "NFPA_101_BLOCKED_EGRESS",
            Self::HandSinkTooFar => "HAND_SINK_PROXIMITY_EXCEEDED",
        }
    }
}

/// One detected pre-operational layout code violation.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutCodeViolation {
    /// Violation classification.
    pub kind: LayoutCodeViolationKind,
    /// Offending fixture or zone identifier.
    pub subject: String,
    /// Quantitative engineering detail.
    pub detail: String,
}

/// Deterministic output of [`check_layout_code_feasibility`].
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutFeasibilityReport {
    /// Non-waivable disclaimer (`PreOperationalDesignScreen/NoRegulatoryCertification`).
    pub disclaimer: String,
    /// True iff zero code violations were detected.
    pub feasible: bool,
    /// All detected pre-operational code violations.
    pub violations: Vec<LayoutCodeViolation>,
}

/// Hard-filter a candidate kitchen layout against immovable Type I hood capture,
/// `20.5"x26"` speed-rack aisle clearance, NEC 110.26 electrical panel clearance,
/// NFPA 101 egress, room bounds/overlap, and handwashing sink proximity.
#[must_use]
pub fn check_layout_code_feasibility(
    env: &ImmovableKitchenEnvelope,
    layout: &CandidateLayout,
) -> LayoutFeasibilityReport {
    let mut violations = Vec::new();
    let eps = 1.0e-4;
    let hood_inner = Rect2dM::new(
        env.immovable_hood_footprint.x_min + env.hood_overhang_margin_m,
        env.immovable_hood_footprint.x_max - env.hood_overhang_margin_m,
        env.immovable_hood_footprint.y_min,
        env.immovable_hood_footprint.y_max - env.hood_overhang_margin_m,
    );

    if layout.cookline_aisle_clear_m + eps < env.min_speed_rack_aisle_m {
        violations.push(LayoutCodeViolation {
            kind: LayoutCodeViolationKind::InsufficientSpeedRackAisle,
            subject: layout.layout_id.clone(),
            detail: format!(
                "cookline aisle {:.3} m < min speed-rack clearance {:.3} m (20.5x26 rack = {:.4} m)",
                layout.cookline_aisle_clear_m, env.min_speed_rack_aisle_m, SPEED_RACK_WIDTH_M
            ),
        });
    }

    for fx in &layout.fixtures {
        let r = fx.footprint;
        // 1. Interior room shell containment
        if r.x_min < -eps
            || r.y_min < -eps
            || r.x_max > env.room_width_m + eps
            || r.y_max > env.room_depth_m + eps
            || r.width() <= 0.0
            || r.depth() <= 0.0
        {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::RoomBoundsOrOverlap,
                subject: fx.fixture_id.clone(),
                detail: format!(
                    "fixture footprint [{:.2},{:.2}]x[{:.2},{:.2}] breaches room {:.2}x{:.2} m",
                    r.x_min, r.x_max, r.y_min, r.y_max, env.room_width_m, env.room_depth_m
                ),
            });
        }

        // 2. Immovable Type I hood capture envelope (NFPA 96 6-inch overhang)
        if fx.role == FixtureRole::HotGreaseAppliance
            && (r.x_min < hood_inner.x_min - eps
                || r.x_max > hood_inner.x_max + eps
                || r.y_min < hood_inner.y_min - eps
                || r.y_max > hood_inner.y_max + eps)
        {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::HoodCaptureViolation,
                subject: fx.fixture_id.clone(),
                detail: format!(
                    "hot grease fixture [{:.2},{:.2}]x[{:.2},{:.2}] breaches immovable hood capture inner box [{:.2},{:.2}]x[{:.2},{:.2}]",
                    r.x_min,
                    r.x_max,
                    r.y_min,
                    r.y_max,
                    hood_inner.x_min,
                    hood_inner.x_max,
                    hood_inner.y_min,
                    hood_inner.y_max
                ),
            });
        }

        // 3. NEC 110.26(A) electrical panel clear working zone
        if r.overlaps(&env.nec_panel_clear_zone, eps) {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::NecPanelClearanceBlocked,
                subject: fx.fixture_id.clone(),
                detail: "fixture intrudes into mandatory NEC 110.26(A) 30x36 in panel clear zone"
                    .to_string(),
            });
        }

        // 4. NFPA 101 unobstructed egress corridor
        if r.overlaps(&env.egress_corridor, eps) {
            violations.push(LayoutCodeViolation {
                kind: LayoutCodeViolationKind::BlockedEgressPath,
                subject: fx.fixture_id.clone(),
                detail: "fixture blocks mandatory NFPA 101 >= 36 in unobstructed egress corridor"
                    .to_string(),
            });
        }

        // 5. Handwashing sink accessibility screen for food-handling stations
        if matches!(
            fx.role,
            FixtureRole::HotGreaseAppliance | FixtureRole::PrepOrMakeline
        ) {
            let (cx, cy) = r.center();
            let manhattan = (cx - env.handsink_pos_m.0).abs() + (cy - env.handsink_pos_m.1).abs();
            if manhattan > env.max_handsink_travel_m + eps {
                violations.push(LayoutCodeViolation {
                    kind: LayoutCodeViolationKind::HandSinkTooFar,
                    subject: fx.fixture_id.clone(),
                    detail: format!(
                        "Manhattan hand-sink travel {:.2} m exceeds {:.2} m screen",
                        manhattan, env.max_handsink_travel_m
                    ),
                });
            }
        }
    }

    // 6. Pairwise static overlap and hot-vs-prep speed-rack aisle verification
    for i in 0..layout.fixtures.len() {
        for j in (i + 1)..layout.fixtures.len() {
            let a = &layout.fixtures[i];
            let b = &layout.fixtures[j];
            if a.footprint.overlaps(&b.footprint, eps) {
                violations.push(LayoutCodeViolation {
                    kind: LayoutCodeViolationKind::RoomBoundsOrOverlap,
                    subject: format!("{}<->{}", a.fixture_id, b.fixture_id),
                    detail: "static fixture footprint overlap detected".to_string(),
                });
            }
            let hot_and_prep = (a.role == FixtureRole::HotGreaseAppliance
                && b.role == FixtureRole::PrepOrMakeline)
                || (b.role == FixtureRole::HotGreaseAppliance
                    && a.role == FixtureRole::PrepOrMakeline);
            if hot_and_prep {
                let clear_m = a.footprint.distance_to(&b.footprint);
                if clear_m + eps < env.min_speed_rack_aisle_m {
                    violations.push(LayoutCodeViolation {
                        kind: LayoutCodeViolationKind::InsufficientSpeedRackAisle,
                        subject: format!("{}<->{}", a.fixture_id, b.fixture_id),
                        detail: format!(
                            "inter-fixture aisle {:.3} m < min speed-rack aisle {:.3} m",
                            clear_m, env.min_speed_rack_aisle_m
                        ),
                    });
                }
            }
        }
    }

    LayoutFeasibilityReport {
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        feasible: violations.is_empty(),
        violations,
    }
}

/// Summary of one illuminated cell in the 4-axis MAP-Elites immovable-hood layout atlas.
#[derive(Debug, Clone, PartialEq)]
pub struct IlluminatedLayoutCell {
    /// 4D behavior descriptor `[capex_usd, peak_throughput_ord_hr, pivot_step_travel_m, t1_cold_footprint_m2]`.
    pub descriptor: [f64; 4],
    /// Monotone non-negative CVaR margin fitness score (`>= 0.0`).
    pub cvar_margin_fitness: f64,
    /// Winning layout genotype stored in [`MapElites`].
    pub genotype: Vec<f64>,
}

/// Complete MAP-Elites immovable-hood layout illumination report.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutAtlasReport {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Non-waivable design-screen disclaimer.
    pub disclaimer: String,
    /// Total candidates evaluated (feasible + infeasible).
    pub total_candidates: usize,
    /// Count of code-feasible candidates passed to [`MapElites`].
    pub feasible_candidates: usize,
    /// Count of code-infeasible candidates hard-rejected before archive admission.
    pub rejected_infeasible: usize,
    /// Count of code-infeasible candidates admitted (must always be `0`).
    pub accepted_infeasible: usize,
    /// Rejection counts grouped by violation code.
    pub violation_counts: BTreeMap<String, usize>,
    /// Number of illuminated distinct 4D cells in [`MapElites`].
    pub illuminated_cells: usize,
    /// Total 4D archive grid capacity.
    pub archive_capacity: usize,
    /// Fraction of grid niches filled.
    pub coverage: f64,
    /// Quality-diversity score (sum of elite non-negative CVaR margin fitness).
    pub qd_score: f64,
    /// Highest-fitness elite cell.
    pub best_cell: Option<IlluminatedLayoutCell>,
    /// All illuminated cells in deterministic BTreeMap cell order.
    pub cells: Vec<IlluminatedLayoutCell>,
}

/// Synthesize one candidate movable-equipment layout from a 6-dimensional genotype
/// under an immovable Type I hood, plus optional deliberate code-violation perturbation.
fn build_candidate_from_genotype(
    env: &ImmovableKitchenEnvelope,
    idx: usize,
    capex_tier: usize,
    aisle_m: f64,
    prep_y_shift: f64,
    cold_footprint_m2: f64,
    hot_x_shift: f64,
    egress_intrusion: f64,
) -> CandidateLayout {
    // CapEx tiers: 0 = $0 reconfig, 1 = $14K prep/cold refresh, 2 = $28K combi add, 3 = $54K full upgrade
    let (capex_usd, base_throughput, travel_bonus) = match capex_tier {
        0 => (0.0, 82.0, 0.0),
        1 => (14_500.0, 108.0, 0.45),
        2 => (29_000.0, 138.0, 0.85),
        _ => (54_000.0, 166.0, 1.15),
    };

    let hot_x0 = 0.50 + hot_x_shift;
    let hot_y1 = 1.24;
    let prep_y0 = hot_y1 + aisle_m + prep_y_shift;
    let cold_w = (cold_footprint_m2 / 2.6).clamp(1.2, 3.2);
    let cold_d = cold_footprint_m2 / cold_w;
    let cold_x0 = (0.40 + egress_intrusion).min(env.room_width_m - 0.5);

    let fixtures = vec![
        LayoutFixture {
            fixture_id: "hot-range-1".to_string(),
            archetype_id: "NSF-RANGE-6BURNER-36IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0, hot_x0 + 0.914, 0.30, hot_y1),
            door_swing_m: 0.48,
            capex_usd: capex_usd * 0.25,
            throughput_contrib_ord_hr: base_throughput * 0.35,
        },
        LayoutFixture {
            fixture_id: "hot-fryer-1".to_string(),
            archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0 + 1.00, hot_x0 + 1.788, 0.30, 1.15),
            door_swing_m: 0.35,
            capex_usd: capex_usd * 0.25,
            throughput_contrib_ord_hr: base_throughput * 0.35,
        },
        LayoutFixture {
            fixture_id: "hot-combi-1".to_string(),
            archetype_id: "NSF-COMBI-OVEN-10PAN-ELEC".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(hot_x0 + 1.90, hot_x0 + 2.747, 0.30, 1.18),
            door_swing_m: 0.55,
            capex_usd: capex_usd * 0.30,
            throughput_contrib_ord_hr: base_throughput * 0.30,
        },
        LayoutFixture {
            fixture_id: "prep-makeline-1".to_string(),
            archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN".to_string(),
            role: FixtureRole::PrepOrMakeline,
            footprint: Rect2dM::new(0.45, 2.25, prep_y0, prep_y0 + 0.864),
            door_swing_m: 0.42,
            capex_usd: capex_usd * 0.10,
            throughput_contrib_ord_hr: 18.0,
        },
        LayoutFixture {
            fixture_id: "cold-walkin-1".to_string(),
            archetype_id: "NSF-WALKIN-COOLER-8X10".to_string(),
            role: FixtureRole::ColdStorage,
            footprint: Rect2dM::new(cold_x0, cold_x0 + cold_w, 5.20, 5.20 + cold_d),
            door_swing_m: 0.72,
            capex_usd: capex_usd * 0.10,
            throughput_contrib_ord_hr: 0.0,
        },
    ];

    // Pivot-vs-step travel grows with aisle widening + prep offset + cold distance
    let pivot_step_travel_m = (1.35
        + 1.45 * (aisle_m - 0.95).max(0.0)
        + 0.95 * prep_y_shift.abs()
        + 0.12 * (11.0 - cold_footprint_m2).max(0.0)
        - travel_bonus * 0.35)
        .clamp(1.25, 6.40);

    // Throughput scales with equipment tier, cold buffer capacity, and compact travel
    let throughput = (base_throughput + 1.9 * cold_footprint_m2
        - 3.8 * (pivot_step_travel_m - 1.5))
        .clamp(62.0, 178.0);

    CandidateLayout {
        layout_id: format!("layout-cand-{idx:04}"),
        fixtures,
        cookline_aisle_clear_m: aisle_m + prep_y_shift.max(0.0),
        pivot_step_travel_m_per_order: pivot_step_travel_m,
        t1_cold_footprint_m2: cold_footprint_m2,
        capex_usd,
        peak_throughput_ord_hr: throughput,
        genotype: vec![
            capex_tier as f64,
            aisle_m,
            prep_y_shift,
            cold_footprint_m2,
            hot_x_shift,
        ],
    }
}

/// Evaluate monotone non-negative CVaR operating-margin fitness for a feasible layout
/// using [`fs_robust::empirical_cvar`] over a 24-draw surge-demand ensemble.
fn evaluate_layout_cvar_fitness(
    layout: &CandidateLayout,
    seed: u64,
) -> Result<f64, KitchenCapexError> {
    let mut rng = SplitMix64::new(seed);
    let mut loss_samples = Vec::with_capacity(24);
    for _ in 0..24 {
        let demand_ord_hr = 95.0 + 38.0 * rng.next_unit();
        let served = demand_ord_hr.min(layout.peak_throughput_ord_hr);
        let unserved = (demand_ord_hr - served).max(0.0);
        let gross_margin_usd = served * 14.5 * 3.0 * 26.0; // 3 rush hrs/day * 26 days
        let travel_labor_usd = served * layout.pivot_step_travel_m_per_order * 0.18 * 26.0;
        let spoilage_usd = (8.5 - layout.t1_cold_footprint_m2).max(0.0) * 145.0;
        let amortized_capex_usd = layout.capex_usd / 36.0;
        let stockout_penalty_usd = unserved * 22.0 * 26.0;
        let net_loss = travel_labor_usd + spoilage_usd + amortized_capex_usd + stockout_penalty_usd
            - gross_margin_usd;
        loss_samples.push(net_loss);
    }
    let cvar_loss = empirical_cvar(&loss_samples, 0.90)
        .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?
        .cvar();
    // Convert loss CVaR into strictly non-negative monotone fitness (higher margin = higher fitness).
    let fitness = (120_000.0 - cvar_loss).max(1.0);
    Ok(fitness)
}

/// Illuminate a 4-axis [`MapElites`] archive of code-feasible movable-equipment layouts
/// under an immovable Type I hood footprint, hard-rejecting 100% of infeasible layouts.
///
/// # Errors
/// Returns [`KitchenCapexError`] on invalid envelope parameters or Law V-L16 leak.
pub fn illuminate_immovable_hood_atlas(
    env: &ImmovableKitchenEnvelope,
    n_candidates: usize,
    seed: u64,
) -> Result<LayoutAtlasReport, KitchenCapexError> {
    validate_archetype_id(&env.archetype_id).map_err(KitchenCapexError::OemBrandLeak)?;
    if !(40..=10_000).contains(&n_candidates) {
        return Err(KitchenCapexError::InvalidInput(
            "n_candidates must be in 40..=10000".to_string(),
        ));
    }

    // 4 behavior axes: [CapEx USD, Peak Throughput ord/hr, Pivot-vs-Step Travel m/ord, T-1 Cold m^2]
    let mut archive = MapElites::new(
        vec![0.0, 60.0, 1.2, 3.0],
        vec![65_000.0, 180.0, 6.5, 12.0],
        vec![4, 3, 3, 3],
    );
    let mut rng = SplitMix64::new(seed);
    let mut feasible_candidates = 0_usize;
    let mut rejected_infeasible = 0_usize;
    let accepted_infeasible = 0_usize;
    let mut violation_counts: BTreeMap<String, usize> = BTreeMap::new();

    for idx in 0..n_candidates {
        let capex_tier = idx % 4;
        // Inject deterministic ~22% infeasible mutations (hood breach, narrow aisle, egress block)
        // alongside broad feasible exploration spanning all 4 behavior dimensions.
        let (aisle_m, prep_shift, cold_m2, hot_x_shift, egress_intrusion) = match idx % 13 {
            0 => (0.72, 0.0, 6.0, 0.20, 0.0),  // Planted narrow aisle violation
            4 => (1.15, 0.2, 6.5, 2.75, 0.0),  // Planted hood capture violation
            9 => (1.18, 0.1, 7.0, 0.25, 4.40), // Planted NFPA 101 egress violation
            _ => {
                let aisle = rng.next_range(1.00, 2.55);
                let prep_s = rng.next_range(0.0, 1.85);
                let cold = rng.next_range(3.4, 11.4);
                let h_shift = rng.next_range(0.0, 1.65);
                (aisle, prep_s, cold, h_shift, 0.0)
            }
        };

        let cand = build_candidate_from_genotype(
            env,
            idx,
            capex_tier,
            aisle_m,
            prep_shift,
            cold_m2,
            hot_x_shift,
            egress_intrusion,
        );
        let check = check_layout_code_feasibility(env, &cand);
        if !check.feasible {
            rejected_infeasible += 1;
            for v in &check.violations {
                *violation_counts
                    .entry(v.kind.as_str().to_string())
                    .or_insert(0) += 1;
            }
            continue;
        }

        feasible_candidates += 1;
        let fitness =
            evaluate_layout_cvar_fitness(&cand, seed.wrapping_add((idx as u64) * 31 + 7))?;
        let descriptor = vec![
            cand.capex_usd,
            cand.peak_throughput_ord_hr,
            cand.pivot_step_travel_m_per_order,
            cand.t1_cold_footprint_m2,
        ];
        let _ = archive.add(cand.genotype, descriptor, fitness);
    }

    let mut cells: Vec<IlluminatedLayoutCell> = Vec::with_capacity(archive.num_elites());
    for elite in archive.elites() {
        cells.push(IlluminatedLayoutCell {
            descriptor: [
                elite.descriptor[0],
                elite.descriptor[1],
                elite.descriptor[2],
                elite.descriptor[3],
            ],
            cvar_margin_fitness: elite.fitness,
            genotype: elite.solution.clone(),
        });
    }
    let best_cell = archive.best().map(|e| IlluminatedLayoutCell {
        descriptor: [
            e.descriptor[0],
            e.descriptor[1],
            e.descriptor[2],
            e.descriptor[3],
        ],
        cvar_margin_fitness: e.fitness,
        genotype: e.solution.clone(),
    });

    Ok(LayoutAtlasReport {
        archetype_id: env.archetype_id.clone(),
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        total_candidates: n_candidates,
        feasible_candidates,
        rejected_infeasible,
        accepted_infeasible,
        violation_counts,
        illuminated_cells: archive.num_elites(),
        archive_capacity: archive.capacity(),
        coverage: archive.coverage(),
        qd_score: archive.qd_score(),
        best_cell,
        cells,
    })
}

// ===========================================================================
// ENGINE 3: Physics-Backed 4-Way CapEx & Consultant Spec Auditor (`fs_robust`)
// ===========================================================================

/// Specification of one side-by-side capital scenario in the 4-way CapEx auditor.
#[derive(Debug, Clone, PartialEq)]
pub struct CapexScenarioSpec {
    /// Vendor-agnostic scenario identifier (`ARCH-*` / `NSF-*` clean).
    pub scenario_id: String,
    /// Human-readable description (zero OEM brand names).
    pub label: String,
    /// Upfront capital outlay [USD].
    pub capex_usd: f64,
    /// Amortization / evaluation horizon [months] (e.g. `36.0`).
    pub amortization_months: f64,
    /// Peak rush throughput capacity [orders/hr].
    pub base_throughput_ord_hr: f64,
    /// Mean heat-transfer / aging capacity factor (`< 1.0` for used equipment UQ).
    pub aging_derate_mean: f64,
    /// Standard deviation of aging capacity factor (`> 0` for used equipment UQ).
    pub aging_derate_std: f64,
    /// Monthly unscheduled maintenance / downtime cost expectation [USD/mo].
    pub maintenance_usd_per_mo: f64,
    /// Net monthly HVAC + utility demand opex delta vs unoptimized baseline [USD/mo] (negative = savings).
    pub base_hvac_utility_delta_usd_per_mo: f64,
    /// Cold-chain T-1 spoilage risk reduction factor in `[0, 1]`.
    pub cold_chain_protection: f64,
    /// True if this scenario represents the high-CapEx consultant remodel benchmark.
    pub is_consultant_benchmark: bool,
}

/// Configuration for the 4-way CapEx & consultant spec auditor.
#[derive(Debug, Clone, PartialEq)]
pub struct CapexAuditConfig {
    /// Vendor-agnostic site archetype identifier.
    pub archetype_id: String,
    /// Deterministic PRNG seed for common-random-numbers surge ensemble.
    pub seed: u64,
    /// Number of paired CRN stochastic surge-menu & aging draws (e.g. `256`).
    pub n_draws: usize,
    /// CVaR confidence level `alpha` in `(0, 1)` (e.g. `0.90`).
    pub cvar_alpha: f64,
    /// Four side-by-side scenarios (`$0`, `$20K`, `$35K`, `$58K`).
    pub scenarios: Vec<CapexScenarioSpec>,
}

impl CapexAuditConfig {
    /// Canonical 4-way commercial kitchen capital audit:
    /// `$0` reconfig+shaver vs `$20K` used combi (UQ derated) vs `$35K` blast chiller vs `$58K` remodel.
    #[must_use]
    pub fn canonical_four_way(seed: u64) -> Self {
        Self {
            archetype_id: "ARCH-KITCHEN-CAPEX-AUDIT-V1".to_string(),
            seed,
            n_draws: 256,
            cvar_alpha: 0.90,
            scenarios: vec![
                CapexScenarioSpec {
                    scenario_id: "ARCH-CAPEX-S0-ZERO-RECONFIG".to_string(),
                    label: "$0 Movable-Table Reconfig & Peak-kW Demand Shaver".to_string(),
                    capex_usd: 0.0,
                    amortization_months: 36.0,
                    base_throughput_ord_hr: 112.0,
                    aging_derate_mean: 0.98,
                    aging_derate_std: 0.02,
                    maintenance_usd_per_mo: 60.0,
                    base_hvac_utility_delta_usd_per_mo: -1_180.0,
                    cold_chain_protection: 0.52,
                    is_consultant_benchmark: false,
                },
                CapexScenarioSpec {
                    scenario_id: "ARCH-CAPEX-S1-20K-USED-COMBI".to_string(),
                    label: "$20K Reconditioned 10-Pan Combi (Aging UQ Derated)".to_string(),
                    capex_usd: 20_000.0,
                    amortization_months: 36.0,
                    base_throughput_ord_hr: 138.0,
                    aging_derate_mean: 0.89,
                    aging_derate_std: 0.055,
                    maintenance_usd_per_mo: 195.0,
                    base_hvac_utility_delta_usd_per_mo: -920.0,
                    cold_chain_protection: 0.62,
                    is_consultant_benchmark: false,
                },
                CapexScenarioSpec {
                    scenario_id: "ARCH-CAPEX-S2-35K-BLAST-CHILLER".to_string(),
                    label: "$35K 10-Pan Blast Chiller & Cold-Chain Debottleneck".to_string(),
                    capex_usd: 35_000.0,
                    amortization_months: 36.0,
                    base_throughput_ord_hr: 126.0,
                    aging_derate_mean: 0.96,
                    aging_derate_std: 0.025,
                    maintenance_usd_per_mo: 125.0,
                    base_hvac_utility_delta_usd_per_mo: -740.0,
                    cold_chain_protection: 0.95,
                    is_consultant_benchmark: false,
                },
                CapexScenarioSpec {
                    scenario_id: "ARCH-CAPEX-S3-58K-FULL-REMODEL".to_string(),
                    label: "$58K Consultant Full Equipment & Line Remodel".to_string(),
                    capex_usd: 58_000.0,
                    amortization_months: 36.0,
                    base_throughput_ord_hr: 152.0,
                    aging_derate_mean: 0.97,
                    aging_derate_std: 0.02,
                    maintenance_usd_per_mo: 165.0,
                    base_hvac_utility_delta_usd_per_mo: -1_020.0,
                    cold_chain_protection: 0.88,
                    is_consultant_benchmark: true,
                },
            ],
        }
    }
}

/// Per-scenario statistical & CVaR audit output.
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioAuditOutcome {
    /// Vendor-agnostic scenario identifier.
    pub scenario_id: String,
    /// Scenario label.
    pub label: String,
    /// Upfront CapEx [USD].
    pub capex_usd: f64,
    /// Nominal mean total monthly economic cost [USD/mo].
    pub nominal_cost_usd_per_mo: f64,
    /// Exact CVaR at `alpha` of total monthly economic cost [USD/mo].
    pub cvar_cost_usd_per_mo: f64,
    /// Mean payback period [months] (`0.0` for `$0` CapEx).
    pub mean_payback_months: f64,
    /// Exact CVaR at `alpha` payback period [months].
    pub cvar_payback_months: f64,
    /// Exact CVaR at `alpha` 10:30 AM dock-out lateness [min].
    pub cvar_dock_out_lateness_min: f64,
    /// Worst-case (maximum across draws) 10:30 AM dock-out lateness [min].
    pub worst_case_dock_out_lateness_min: f64,
    /// Mean monthly HVAC & utility opex delta vs baseline [USD/mo] (negative = savings).
    pub mean_hvac_utility_delta_usd_per_mo: f64,
}

/// Complete 4-way CapEx & consultant spec audit report.
#[derive(Debug, Clone, PartialEq)]
pub struct CapexAuditReport {
    /// Vendor-agnostic archetype identifier.
    pub archetype_id: String,
    /// Non-waivable design-screen disclaimer.
    pub disclaimer: String,
    /// Epistemic headline color label from [`fs_robust::robust_optimum`].
    pub headline_color: String,
    /// CVaR confidence level `alpha`.
    pub cvar_alpha: f64,
    /// Number of paired CRN draws.
    pub n_draws: usize,
    /// Robust CVaR winner selected by [`fs_robust::robust_optimum`].
    pub robust_winner_id: String,
    /// Per-scenario outcomes in input order.
    pub scenarios: Vec<ScenarioAuditOutcome>,
    /// Empirical probability (`[0, 1]`) that the best `$0-$20K` low-CapEx scenario beats
    /// or lands within noise (`$150/mo`) of the consultant `$58K` remodel on paired draws.
    pub ranking_flip_probability: f64,
    /// True when the consultant `$58K` remodel is statistically indistinguishable from
    /// (or dominated by) the `$0-$20K` alternatives under surge & aging uncertainty.
    pub consultant_indistinguishable_from_low_capex: bool,
    /// `N x N` pairwise probability matrix `P(scenario[i] cost <= scenario[j] cost)`.
    pub pairwise_win_prob: Vec<Vec<f64>>,
}

/// Evaluate 4 side-by-side CapEx options under paired common-random-numbers surge menus
/// and equipment aging draws using [`fs_robust`] colored objectives and exact CVaR.
///
/// # Errors
/// Returns [`KitchenCapexError`] on Law V-L16 leak, invalid config, or `fs-robust` error.
pub fn audit_four_way_capex(cfg: &CapexAuditConfig) -> Result<CapexAuditReport, KitchenCapexError> {
    validate_archetype_id(&cfg.archetype_id).map_err(KitchenCapexError::OemBrandLeak)?;
    if cfg.scenarios.len() != 4 {
        return Err(KitchenCapexError::InvalidInput(
            "4-way CapEx audit requires exactly 4 scenarios".to_string(),
        ));
    }
    if !(32..=10_000).contains(&cfg.n_draws) || !(cfg.cvar_alpha > 0.0 && cfg.cvar_alpha < 1.0) {
        return Err(KitchenCapexError::InvalidInput(
            "n_draws must be in 32..=10000 and cvar_alpha in (0, 1)".to_string(),
        ));
    }
    for s in &cfg.scenarios {
        validate_archetype_id(&s.scenario_id).map_err(KitchenCapexError::OemBrandLeak)?;
        if let Some(tok) = find_oem_brand_leak(&s.label, false) {
            return Err(KitchenCapexError::OemBrandLeak(tok));
        }
        if !s.capex_usd.is_finite() || s.capex_usd < 0.0 || s.amortization_months <= 0.0 {
            return Err(KitchenCapexError::InvalidInput(format!(
                "invalid capex or amortization in scenario `{}`",
                s.scenario_id
            )));
        }
    }

    // Generate shared CRN exogenous draws: (surge_ord_hr, summer_temp_c, tariff_mult, aging_z)
    let mut rng = SplitMix64::new(cfg.seed);
    let mut draws: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(cfg.n_draws);
    for _ in 0..cfg.n_draws {
        // Right-skewed catering surge menu load around 115 ord/hr (peaks up to ~175 ord/hr)
        let z_surge = rng.next_normal();
        let surge_ord_hr = (112.0 * det::exp(0.18 * z_surge)).clamp(72.0, 185.0);
        let summer_temp_c = rng.next_range(22.0, 38.0);
        let tariff_mult = rng.next_range(0.85, 1.32);
        let aging_z = rng.next_normal().clamp(-2.5, 2.0);
        draws.push((surge_ord_hr, summer_temp_c, tariff_mult, aging_z));
    }

    let n = cfg.scenarios.len();
    let mut all_costs: Vec<Vec<f64>> = vec![Vec::with_capacity(cfg.n_draws); n];
    let mut outcomes: Vec<ScenarioAuditOutcome> = Vec::with_capacity(n);
    let mut colored_objectives: Vec<ColoredObjective> = Vec::with_capacity(n);

    // Reference unoptimized baseline monthly operating loss (before any CapEx/schedule fix)
    let mut baseline_ref_costs = Vec::with_capacity(cfg.n_draws);
    for &(surge_ord_hr, summer_temp_c, tariff_mult, _) in &draws {
        let base_cap = 96.0;
        let lateness_min = ((surge_ord_hr - base_cap).max(0.0) * 1.15).min(90.0);
        let spoil_usd = (summer_temp_c - 20.0).max(0.0) * 58.0;
        let util_usd = 3_950.0 * tariff_mult + (summer_temp_c - 22.0).max(0.0) * 42.0;
        let late_pen_usd = lateness_min * 46.0 * 12.0; // 12 catering/surge mornings per month
        baseline_ref_costs.push(util_usd + spoil_usd + late_pen_usd);
    }

    let input_colors = vec![
        Color::Estimated {
            estimator: "km7.4-capex-surrogate:v1".to_string(),
            dispersion: 0.14,
        },
        Color::Estimated {
            estimator: "km7.4-surge-menu-ensemble:v1".to_string(),
            dispersion: 0.18,
        },
    ];

    for (s_idx, spec) in cfg.scenarios.iter().enumerate() {
        let mut costs = Vec::with_capacity(cfg.n_draws);
        let mut paybacks = Vec::with_capacity(cfg.n_draws);
        let mut latenesses = Vec::with_capacity(cfg.n_draws);
        let mut hvac_deltas = Vec::with_capacity(cfg.n_draws);

        for (d_idx, &(surge_ord_hr, summer_temp_c, tariff_mult, aging_z)) in
            draws.iter().enumerate()
        {
            let derate =
                (spec.aging_derate_mean + spec.aging_derate_std * aging_z).clamp(0.68, 1.02);
            let eff_throughput = spec.base_throughput_ord_hr * derate;
            let excess_ord = (surge_ord_hr - eff_throughput).max(0.0);
            // Queueing lateness past 10:30 AM dock-out deadline [min]
            let lateness_min = (excess_ord * 1.10).min(90.0);
            let hvac_delta = spec.base_hvac_utility_delta_usd_per_mo * tariff_mult
                - (summer_temp_c - 22.0).max(0.0) * (10.0 * spec.cold_chain_protection);
            let util_usd =
                (3_950.0 * tariff_mult + (summer_temp_c - 22.0).max(0.0) * 42.0 + hvac_delta)
                    .max(900.0);
            let spoil_usd =
                (summer_temp_c - 20.0).max(0.0) * 58.0 * (1.0 - 0.78 * spec.cold_chain_protection);
            let late_pen_usd = lateness_min * 46.0 * 12.0;
            let opex_usd = util_usd + spoil_usd + late_pen_usd + spec.maintenance_usd_per_mo;
            let amortized_capex = spec.capex_usd / spec.amortization_months;
            let total_cost_usd_mo = opex_usd + amortized_capex;

            let monthly_cash_savings = baseline_ref_costs[d_idx] - opex_usd;
            let payback_mo = if spec.capex_usd <= 1.0e-6 {
                0.0
            } else if monthly_cash_savings <= 1.0 {
                120.0
            } else {
                (spec.capex_usd / monthly_cash_savings).clamp(0.0, 120.0)
            };

            costs.push(total_cost_usd_mo);
            paybacks.push(payback_mo);
            latenesses.push(lateness_min);
            hvac_deltas.push(hvac_delta);
        }

        let cost_cvar = empirical_cvar(&costs, cfg.cvar_alpha)
            .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?;
        let payback_cvar = empirical_cvar(&paybacks, cfg.cvar_alpha)
            .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?;
        let lateness_cvar = empirical_cvar(&latenesses, cfg.cvar_alpha)
            .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?;

        let inv_n = 1.0 / (cfg.n_draws as f64);
        let nominal_cost = costs.iter().sum::<f64>() * inv_n;
        let mean_payback = paybacks.iter().sum::<f64>() * inv_n;
        let mean_hvac_delta = hvac_deltas.iter().sum::<f64>() * inv_n;
        let worst_lateness = latenesses.iter().copied().fold(0.0_f64, f64::max);

        all_costs[s_idx] = costs.clone();
        colored_objectives.push(ColoredObjective::new(
            spec.scenario_id.clone(),
            costs,
            input_colors.clone(),
        ));
        outcomes.push(ScenarioAuditOutcome {
            scenario_id: spec.scenario_id.clone(),
            label: spec.label.clone(),
            capex_usd: spec.capex_usd,
            nominal_cost_usd_per_mo: nominal_cost,
            cvar_cost_usd_per_mo: cost_cvar.cvar(),
            mean_payback_months: mean_payback,
            cvar_payback_months: payback_cvar.cvar(),
            cvar_dock_out_lateness_min: lateness_cvar.cvar(),
            worst_case_dock_out_lateness_min: worst_lateness,
            mean_hvac_utility_delta_usd_per_mo: mean_hvac_delta,
        });
    }

    let robust_report = robust_optimum(&colored_objectives, cfg.cvar_alpha)
        .map_err(|e| KitchenCapexError::RobustObjective(format!("{e:?}")))?;

    // Compute exact N x N paired CRN win probabilities
    let mut pairwise_win_prob = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                pairwise_win_prob[i][j] = 0.5;
            } else {
                let wins = (0..cfg.n_draws)
                    .filter(|&d| all_costs[i][d] <= all_costs[j][d])
                    .count();
                pairwise_win_prob[i][j] = (wins as f64) / (cfg.n_draws as f64);
            }
        }
    }

    // Consultant ranking_flip_probability: fraction of paired draws where best low-CapEx
    // option (<= $20K) beats or lands within $150/mo indifference band of consultant benchmark.
    let consultant_idx = cfg
        .scenarios
        .iter()
        .position(|s| s.is_consultant_benchmark)
        .unwrap_or(n - 1);
    let low_capex_indices: Vec<usize> = cfg
        .scenarios
        .iter()
        .enumerate()
        .filter(|&(i, s)| i != consultant_idx && s.capex_usd <= 20_500.0)
        .map(|(i, _)| i)
        .collect();

    let flip_count = if low_capex_indices.is_empty() {
        0_usize
    } else {
        (0..cfg.n_draws)
            .filter(|&d| {
                let best_low = low_capex_indices
                    .iter()
                    .map(|&i| all_costs[i][d])
                    .fold(f64::INFINITY, f64::min);
                best_low <= all_costs[consultant_idx][d] + 150.0
            })
            .count()
    };
    let ranking_flip_probability = (flip_count as f64) / (cfg.n_draws as f64);
    let best_low_cvar = low_capex_indices
        .iter()
        .map(|&i| outcomes[i].cvar_cost_usd_per_mo)
        .fold(f64::INFINITY, f64::min);
    let consultant_indistinguishable_from_low_capex = ranking_flip_probability >= 0.25
        || best_low_cvar <= outcomes[consultant_idx].cvar_cost_usd_per_mo + 150.0;

    let headline_color = match &robust_report.headline_color {
        Color::Estimated { estimator, .. } => format!("Estimated({estimator})"),
        Color::Validated { dataset, .. } => format!("Validated({dataset})"),
        Color::Verified { .. } => "Verified".to_string(),
    };

    Ok(CapexAuditReport {
        archetype_id: cfg.archetype_id.clone(),
        disclaimer: DESIGN_SCREEN_DISCLAIMER.to_string(),
        headline_color,
        cvar_alpha: cfg.cvar_alpha,
        n_draws: cfg.n_draws,
        robust_winner_id: robust_report.design,
        scenarios: outcomes,
        ranking_flip_probability,
        consultant_indistinguishable_from_low_capex,
        pairwise_win_prob,
    })
}

// ===========================================================================
// Zero-`serde` Canonical JSON Renderers (Law V-L16 Audited)
// ===========================================================================

fn push_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        let clean = if v.to_bits() == (-0.0_f64).to_bits() {
            0.0
        } else {
            v
        };
        let _ = write!(out, "{clean:.6}");
    } else {
        out.push_str("null");
    }
}

/// Serialize a [`DemandShaverReport`] to canonical Law V-L16 clean JSON (zero `serde`).
///
/// # Errors
/// Refuses serialization if any OEM brand token is detected in the output JSON.
pub fn demand_shaver_to_canonical_json(
    report: &DemandShaverReport,
) -> Result<String, KitchenCapexError> {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"schema_id\":");
    push_json_string(&mut out, KM7_4_SCHEMA_ID);
    out.push_str(",\"engine\":\"demand_shaver\",\"is_commitment\":false,\"disclaimer\":");
    push_json_string(&mut out, &report.disclaimer);
    out.push_str(",\"archetype_id\":");
    push_json_string(&mut out, &report.archetype_id);
    out.push_str(",\"single_phase_error_fraction\":");
    push_f64(&mut out, report.single_phase_error_fraction);
    out.push_str(",\"baseline_peak_15min_kw\":");
    push_f64(&mut out, report.baseline.peak_15min_kw);
    out.push_str(",\"optimized_peak_15min_kw\":");
    push_f64(&mut out, report.optimized.peak_15min_kw);
    out.push_str(",\"peak_shave_kw\":");
    push_f64(&mut out, report.peak_shave_kw);
    out.push_str(",\"peak_shave_pct\":");
    push_f64(&mut out, report.peak_shave_pct);
    out.push_str(",\"monthly_demand_savings_usd\":");
    push_f64(&mut out, report.monthly_demand_savings_usd);
    out.push_str(",\"nec_continuous_limit_kw\":");
    push_f64(&mut out, report.optimized.nec_continuous_limit_kw);
    let _ = write!(
        out,
        ",\"optimized_breaker_trips\":{},\"optimized_nec_warnings\":{},\"sanitize_floor_met\":{},\"all_cavities_ready_by_t0\":{},\"feasible\":{},\"evaluations\":{}",
        report.optimized.breaker_trip_count,
        report.optimized.nec_warning_minutes,
        report.optimized.sanitize_floor_met,
        report.optimized.all_cavities_ready_by_t0,
        report.optimized.feasible,
        report.evaluations
    );
    out.push_str(",\"min_wash_booster_temp_c\":");
    push_f64(&mut out, report.optimized.min_wash_booster_temp_c);
    out.push_str(",\"optimized_schedule\":{\"cavity_start_min\":[");
    for (idx, m) in report
        .optimized_schedule
        .cavity_start_min
        .iter()
        .enumerate()
    {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{m}");
    }
    let _ = write!(
        out,
        "],\"booster_precharge_start_min\":{},\"booster_power_cap_kw\":",
        report.optimized_schedule.booster_precharge_start_min
    );
    push_f64(&mut out, report.optimized_schedule.booster_power_cap_kw);
    let _ = write!(
        out,
        ",\"wash_start_min\":{},\"defrost_start_min\":{}",
        report.optimized_schedule.wash_start_min, report.optimized_schedule.defrost_start_min
    );
    out.push_str("}}");

    if let Some(tok) = find_oem_brand_leak(&out, true) {
        return Err(KitchenCapexError::OemBrandLeak(tok));
    }
    Ok(out)
}

/// Serialize a [`LayoutAtlasReport`] to canonical Law V-L16 clean JSON (zero `serde`).
///
/// # Errors
/// Refuses serialization if any OEM brand token is detected in the output JSON.
pub fn layout_atlas_to_canonical_json(
    report: &LayoutAtlasReport,
) -> Result<String, KitchenCapexError> {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"schema_id\":");
    push_json_string(&mut out, KM7_4_SCHEMA_ID);
    out.push_str(",\"engine\":\"layout_atlas\",\"is_commitment\":false,\"disclaimer\":");
    push_json_string(&mut out, &report.disclaimer);
    out.push_str(",\"archetype_id\":");
    push_json_string(&mut out, &report.archetype_id);
    let _ = write!(
        out,
        ",\"total_candidates\":{},\"feasible_candidates\":{},\"rejected_infeasible\":{},\"accepted_infeasible\":{},\"illuminated_cells\":{},\"archive_capacity\":{},\"coverage\":",
        report.total_candidates,
        report.feasible_candidates,
        report.rejected_infeasible,
        report.accepted_infeasible,
        report.illuminated_cells,
        report.archive_capacity
    );
    push_f64(&mut out, report.coverage);
    out.push_str(",\"qd_score\":");
    push_f64(&mut out, report.qd_score);
    out.push_str(",\"violation_counts\":{");
    for (idx, (k, v)) in report.violation_counts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_string(&mut out, k);
        let _ = write!(out, ":{v}");
    }
    out.push_str("},\"cells\":[");
    for (idx, cell) in report.cells.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"capex_usd\":");
        push_f64(&mut out, cell.descriptor[0]);
        out.push_str(",\"peak_throughput_ord_hr\":");
        push_f64(&mut out, cell.descriptor[1]);
        out.push_str(",\"pivot_step_travel_m\":");
        push_f64(&mut out, cell.descriptor[2]);
        out.push_str(",\"t1_cold_footprint_m2\":");
        push_f64(&mut out, cell.descriptor[3]);
        out.push_str(",\"cvar_margin_fitness\":");
        push_f64(&mut out, cell.cvar_margin_fitness);
        out.push('}');
    }
    out.push_str("]}");

    if let Some(tok) = find_oem_brand_leak(&out, true) {
        return Err(KitchenCapexError::OemBrandLeak(tok));
    }
    Ok(out)
}

/// Serialize a [`CapexAuditReport`] to canonical Law V-L16 clean JSON (zero `serde`).
///
/// # Errors
/// Refuses serialization if any OEM brand token is detected in the output JSON.
pub fn capex_audit_to_canonical_json(
    report: &CapexAuditReport,
) -> Result<String, KitchenCapexError> {
    let mut out = String::with_capacity(2048);
    out.push_str("{\"schema_id\":");
    push_json_string(&mut out, KM7_4_SCHEMA_ID);
    out.push_str(",\"engine\":\"capex_audit\",\"is_commitment\":false,\"disclaimer\":");
    push_json_string(&mut out, &report.disclaimer);
    out.push_str(",\"archetype_id\":");
    push_json_string(&mut out, &report.archetype_id);
    out.push_str(",\"headline_color\":");
    push_json_string(&mut out, &report.headline_color);
    out.push_str(",\"cvar_alpha\":");
    push_f64(&mut out, report.cvar_alpha);
    let _ = write!(out, ",\"n_draws\":{},\"robust_winner_id\":", report.n_draws);
    push_json_string(&mut out, &report.robust_winner_id);
    out.push_str(",\"ranking_flip_probability\":");
    push_f64(&mut out, report.ranking_flip_probability);
    let _ = write!(
        out,
        ",\"consultant_indistinguishable_from_low_capex\":{},\"scenarios\":[",
        report.consultant_indistinguishable_from_low_capex
    );
    for (idx, s) in report.scenarios.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"scenario_id\":");
        push_json_string(&mut out, &s.scenario_id);
        out.push_str(",\"label\":");
        push_json_string(&mut out, &s.label);
        out.push_str(",\"capex_usd\":");
        push_f64(&mut out, s.capex_usd);
        out.push_str(",\"nominal_cost_usd_per_mo\":");
        push_f64(&mut out, s.nominal_cost_usd_per_mo);
        out.push_str(",\"cvar_cost_usd_per_mo\":");
        push_f64(&mut out, s.cvar_cost_usd_per_mo);
        out.push_str(",\"mean_payback_months\":");
        push_f64(&mut out, s.mean_payback_months);
        out.push_str(",\"cvar_payback_months\":");
        push_f64(&mut out, s.cvar_payback_months);
        out.push_str(",\"cvar_dock_out_lateness_min\":");
        push_f64(&mut out, s.cvar_dock_out_lateness_min);
        out.push_str(",\"worst_case_dock_out_lateness_min\":");
        push_f64(&mut out, s.worst_case_dock_out_lateness_min);
        out.push_str(",\"mean_hvac_utility_delta_usd_per_mo\":");
        push_f64(&mut out, s.mean_hvac_utility_delta_usd_per_mo);
        out.push('}');
    }
    out.push_str("],\"pairwise_win_prob\":[");
    for (i, row) in report.pairwise_win_prob.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        for (j, &p) in row.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            push_f64(&mut out, p);
        }
        out.push(']');
    }
    out.push_str("]}");

    if let Some(tok) = find_oem_brand_leak(&out, true) {
        return Err(KitchenCapexError::OemBrandLeak(tok));
    }
    Ok(out)
}

// ===========================================================================
// CLI Command Dispatcher (`frankensim kitchen-capex ...`)
// ===========================================================================

/// Dispatch `frankensim kitchen-capex <demand-shave|layout-atlas|capex-audit> <request.json> <output_dir>`.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> =
        args.iter().map(|arg| arg.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        let diag = Diagnostic::new(
            "kitchen-capex",
            "cli-argument-encoding",
            "kitchen-capex arguments must be valid UTF-8",
            KITCHEN_CAPEX_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {KITCHEN_CAPEX_USAGE}\n\nSubcommands:\n  demand-shave  15-min peak-kW demand-charge shaver (36 kW booster + defrost + NEC 210.20)\n  layout-atlas  MAP-Elites immovable-hood 4D layout atlas with code-feasibility gate\n  capex-audit   4-way $0/$20K/$35K/$58K CVaR payback & consultant ranking-flip auditor\n"
        );
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: help_text,
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, req_path, out_dir] if sub == "demand-shave" => run_subcommand(
            "demand-shave",
            Path::new(req_path),
            Path::new(out_dir),
            mode,
        ),
        [sub, req_path, out_dir] if sub == "layout-atlas" => run_subcommand(
            "layout-atlas",
            Path::new(req_path),
            Path::new(out_dir),
            mode,
        ),
        [sub, req_path, out_dir] if sub == "capex-audit" => {
            run_subcommand("capex-audit", Path::new(req_path), Path::new(out_dir), mode)
        }
        _ => {
            let diag = Diagnostic::new(
                "kitchen-capex",
                "cli-kitchen-capex-usage",
                "arguments do not match `kitchen-capex <demand-shave|layout-atlas|capex-audit> <request.json> <output_dir>`",
                KITCHEN_CAPEX_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "`{}` exceeds the {MAX_PROJECT_BYTES}-byte CLI input cap",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|e| format!("`{}` is not valid UTF-8: {e}", path.display()))
}

fn parse_u64_opt(root: &JsonValue, key: &str, default: u64) -> Result<u64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be an unsigned integer"))?;
            raw.parse::<u64>()
                .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
        }
    }
}

fn parse_f64_opt(root: &JsonValue, key: &str, default: f64) -> Result<f64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("field `{key}` must be a finite number")),
    }
}

fn run_subcommand(sub: &str, req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let raw = match read_bounded_utf8(req_path) {
        Ok(s) => s,
        Err(msg) => {
            let diag = Diagnostic::new(
                "kitchen-capex",
                "cli-kitchen-capex-read",
                msg,
                KITCHEN_CAPEX_USAGE,
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    if let Some(tok) = find_oem_brand_leak(&raw, true) {
        let diag = Diagnostic::new(
            "kitchen-capex",
            "cli-kitchen-capex-law-v-l16-oem-leak",
            format!("Law V-L16 forbids OEM brand token `{tok}` in request JSON"),
            "replace brand names with generic ARCH-/NSF- identifiers",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }
    let root = match JsonValue::parse(&raw) {
        Ok(v) => v,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-capex",
                "cli-kitchen-capex-json",
                format!("invalid request JSON: {e}"),
                "supply valid RFC 8259 JSON",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };

    let (artifact_name, payload_json) = match sub {
        "demand-shave" => {
            let mut cfg = DemandShaverConfig::canonical_commercial_morning();
            if let Some(arch) = root.str_field("archetype_id") {
                cfg.archetype_id = arch.to_string();
            }
            match parse_u64_opt(&root, "phases", u64::from(cfg.panel.phases)) {
                Ok(p) if p == 1 || p == 3 => cfg.panel.phases = p as u8,
                Ok(p) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-phases",
                        format!("phases must be 1 or 3, got {p}"),
                        "set phases to 1 or 3",
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            }
            match parse_f64_opt(
                &root,
                "demand_tariff_usd_per_kw_mo",
                cfg.demand_tariff_usd_per_kw_mo,
            ) {
                Ok(tariff) if tariff > 0.0 => cfg.demand_tariff_usd_per_kw_mo = tariff,
                Ok(tariff) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        format!("demand_tariff_usd_per_kw_mo must be positive, got {tariff}"),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            }
            let report = match optimize_peak_demand_shaver(&cfg) {
                Ok(r) => r,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-solve",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let body = match demand_shaver_to_canonical_json(&report) {
                Ok(j) => j,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-law-v-l16-oem-leak",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            ("demand_shaver_report.json", body)
        }
        "layout-atlas" => {
            let mut env = ImmovableKitchenEnvelope::default();
            if let Some(arch) = root.str_field("archetype_id") {
                env.archetype_id = arch.to_string();
            }
            let n_candidates = match parse_u64_opt(&root, "n_candidates", 220) {
                Ok(n) => usize::try_from(n).unwrap_or(usize::MAX),
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let seed = match parse_u64_opt(&root, "seed", 74_202_611) {
                Ok(s) => s,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let report = match illuminate_immovable_hood_atlas(&env, n_candidates, seed) {
                Ok(r) => r,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-solve",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let body = match layout_atlas_to_canonical_json(&report) {
                Ok(j) => j,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-law-v-l16-oem-leak",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            ("layout_atlas_report.json", body)
        }
        _ => {
            let seed = match parse_u64_opt(&root, "seed", 74_909_101) {
                Ok(s) => s,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let mut cfg = CapexAuditConfig::canonical_four_way(seed);
            if let Some(arch) = root.str_field("archetype_id") {
                cfg.archetype_id = arch.to_string();
            }
            cfg.n_draws = match parse_u64_opt(&root, "n_draws", cfg.n_draws as u64) {
                Ok(n) => usize::try_from(n).unwrap_or(usize::MAX),
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            match parse_f64_opt(&root, "cvar_alpha", cfg.cvar_alpha) {
                Ok(alpha) => cfg.cvar_alpha = alpha,
                Err(msg) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-param",
                        msg,
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            }
            let report = match audit_four_way_capex(&cfg) {
                Ok(r) => r,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-solve",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let body = match capex_audit_to_canonical_json(&report) {
                Ok(j) => j,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "kitchen-capex",
                        "cli-kitchen-capex-law-v-l16-oem-leak",
                        e.to_string(),
                        KITCHEN_CAPEX_USAGE,
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            ("capex_audit_report.json", body)
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-capex",
            "cli-kitchen-capex-io",
            format!("cannot create `{}`: {e}", out_dir.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let out_file = out_dir.join(artifact_name);
    if let Err(e) = fs::write(&out_file, payload_json.as_bytes()) {
        let diag = Diagnostic::new(
            "kitchen-capex",
            "cli-kitchen-capex-io",
            format!("cannot write `{}`: {e}", out_file.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload_json.as_bytes()).to_string();

    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload_json.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-capex\",\"subcommand\":");
            push_json_string(&mut s, sub);
            s.push_str(",\"status\":\"ok\",\"is_commitment\":false,\"disclaimer\":");
            push_json_string(&mut s, DESIGN_SCREEN_DISCLAIMER);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"report_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"report\":");
            s.push_str(&payload_json);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-capex {sub}\ndisclaimer={DESIGN_SCREEN_DISCLAIMER}\nartifact={}\nreport_blake3={digest}\n",
            escape_text(&out_file.to_string_lossy())
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
