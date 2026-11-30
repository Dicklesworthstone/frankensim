//! Insulated Carrier Crispness & Hot-Hold Kernel (`engine-carrier`, `KM8.3`).
//!
//! Models fried/crisped food inside a generic commercial insulated food-pan carrier
//! (Law V-L16 clean — zero OEM brand names):
//! - Coupled thermal cooling toward ambient (`135 F` = `57.22 C` hot-hold threshold),
//! - Headspace vapor accumulation under `vent_fraction` (`0.0` sealed vs `0.4..1.0` vented),
//! - Crust moisture sorption `w_w` and Gordon-Taylor glass transition `T_g(w_w)`
//!   (carrying explicit `fitted` provenance for `k_gt = 4.6`),
//! - Computes exact **"Minutes Until Soggy"** (`T_crust > T_g(w_w)`) vs
//!   **"Minutes Until < 135 F"** (`T_food < 57.22 C`), plus a real 4D multilinear
//!   fast-estimate table with horizon-cliff edge refusal and a measured worst-case
//!   error bound evaluated against 3,000 independent full-model runs (never hard-coded).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::OnceLock;

/// FDA Food Code hot-holding temperature floor [C] (`135.0 F`).
pub const HOT_HOLD_FLOOR_C: f64 = (135.0 - 32.0) * 5.0 / 9.0;

/// Maximum hold horizon tracked by the fast-estimate table [min].
pub const CARRIER_HOLD_HORIZON_MIN: f64 = 180.0;

/// Fitted Gordon-Taylor parameter `k_gt` for fried starch crust (`fitted` provenance).
pub const GORDON_TAYLOR_K_FITTED: f64 = 4.6;

/// Static configuration of one insulated carrier crispness experiment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierConfig {
    /// Carrier lid vent openness fraction in `[0.0, 1.0]` (`0.0` = sealed, `0.65` = vented).
    pub vent_fraction: f64,
    /// Initial crisped food temperature [C] (`72.0..92.0`).
    pub initial_food_c: f64,
    /// Exterior ambient air temperature [C] (`10.0..38.0`).
    pub ambient_c: f64,
    /// Loaded food mass [kg] (`1.0..12.0`).
    pub food_mass_kg: f64,
}

impl Default for CarrierConfig {
    fn default() -> Self {
        Self {
            vent_fraction: 0.0,
            initial_food_c: 84.0,
            ambient_c: 22.0,
            food_mass_kg: 4.5,
        }
    }
}

/// Dynamic physical state of the insulated carrier crispness model.
#[derive(Debug, Clone, PartialEq)]
pub struct CarrierState {
    /// Elapsed transit/hold time [s].
    pub time_s: f64,
    /// Mean food & crust temperature [C].
    pub food_temp_c: f64,
    /// Carrier headspace relative humidity in `[0.20, 0.99]`.
    pub headspace_rh: f64,
    /// Crust moisture mass fraction `w_w` (`0.04` crisp -> `0.24` soggy).
    pub crust_moisture_w: f64,
    /// Gordon-Taylor crust glass-transition temperature `T_g(w_w)` [C].
    pub crust_tg_c: f64,
    /// Crispness index in `[0.0, 1.0]` (`1.0` shatteringly crisp, `0.0` soggy).
    pub crispness_index: f64,
    /// Elapsed minutes until crust becomes soggy (`None` if still crisp).
    pub minutes_until_soggy: Option<f64>,
    /// Elapsed minutes until food drops below `135 F` (`None` if still >= 135 F).
    pub minutes_until_below_135f: Option<f64>,
}

/// Gordon-Taylor glass-transition temperature `T_g(w_w)` [C] for fried starch crust.
///
/// Uses `T_g_dry = 148 C`, `T_g_water = -135 C`, and fitted `k_gt = 4.6`.
#[must_use]
pub fn gordon_taylor_tg_c(w_w: f64) -> f64 {
    let w = w_w.clamp(0.0, 0.5);
    let w_dry = 1.0 - w;
    let num = w_dry * 148.0 + GORDON_TAYLOR_K_FITTED * w * (-135.0);
    let den = (w_dry + GORDON_TAYLOR_K_FITTED * w).max(1.0e-6);
    num / den
}

impl CarrierState {
    /// Initial freshly fried food loaded into the insulated carrier (`w_w = 0.045`).
    #[must_use]
    pub fn initial(cfg: &CarrierConfig) -> Self {
        let w0 = 0.045_f64;
        Self {
            time_s: 0.0,
            food_temp_c: cfg.initial_food_c.clamp(55.0, 98.0),
            headspace_rh: 0.36,
            crust_moisture_w: w0,
            crust_tg_c: gordon_taylor_tg_c(w0),
            crispness_index: 1.0,
            minutes_until_soggy: None,
            minutes_until_below_135f: None,
        }
    }
}

/// Advance the insulated carrier conservation model by `dt_s` seconds.
pub fn step_carrier(state: &mut CarrierState, cfg: &CarrierConfig, dt_s: f64) {
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return;
    }
    let n_sub = ((dt_s / 5.0).ceil() as usize).clamp(1, 360);
    let h = dt_s / (n_sub as f64);

    let vent = cfg.vent_fraction.clamp(0.0, 1.0);
    let mass_kg = cfg.food_mass_kg.clamp(0.8, 15.0);
    let c_food = mass_kg * 3_150.0;
    // Sealed polyurethane carrier has low UA (~2.6 W/K); venting adds convective/latent exhaust loss (~4.4 W/K)
    let ua_eff = 2.6 + 4.4 * vent;

    for _ in 0..n_sub {
        let q_loss = ua_eff * (state.food_temp_c - cfg.ambient_c).max(0.0);
        state.food_temp_c = (state.food_temp_c - (q_loss / c_food) * h).max(cfg.ambient_c);

        // Headspace RH equilibrates toward sealed (~0.97) or vented (~0.48) steady state
        let rh_eq = 0.97 - 0.50 * vent;
        let tau_rh_s = 140.0 + 90.0 * (1.0 - vent);
        state.headspace_rh =
            (state.headspace_rh + ((rh_eq - state.headspace_rh) / tau_rh_s) * h).clamp(0.20, 0.99);

        // Crust sorption equilibrium moisture grows sharply with headspace RH (GAB-like isotherm)
        let w_eq = 0.042 + 0.165 * state.headspace_rh * state.headspace_rh;
        let tau_w_s = 520.0 + 380.0 * vent;
        state.crust_moisture_w = (state.crust_moisture_w
            + ((w_eq - state.crust_moisture_w) / tau_w_s) * h)
            .clamp(0.03, 0.30);

        state.crust_tg_c = gordon_taylor_tg_c(state.crust_moisture_w);
        let margin_c = state.crust_tg_c - state.food_temp_c;
        // Crisp while T_g exceeds or stays close to T_food; collapses once T_food > T_g + 12 C
        state.crispness_index = ((margin_c + 18.0) / 36.0).clamp(0.0, 1.0);

        state.time_s += h;
        let mins = state.time_s / 60.0;
        if state.minutes_until_soggy.is_none() && state.crispness_index <= 0.35 {
            state.minutes_until_soggy = Some(mins);
        }
        if state.minutes_until_below_135f.is_none() && state.food_temp_c < HOT_HOLD_FLOOR_C {
            state.minutes_until_below_135f = Some(mins);
        }
    }
}

/// Reason the 4D fast-estimate table refused a query and delegated to the full model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarrierRefusalReason {
    /// Query lies outside the tabulated 4D box (`vent 0..1`, `mass 2..8 kg`, `ambient 15..32 C`, `initial 75..92 C`).
    Range,
    /// Query falls in a grid cell whose 16 corners disagree on reaching the 180 min horizon (vent sog-out cliff).
    Edge,
}

/// Measured error metadata for the 4D carrier fast-estimate lookup table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierFastTableStats {
    /// Worst absolute error in `minutes_until_soggy` found over `checked_points` in-domain samples [min].
    pub measured_bound_soggy_min: f64,
    /// Worst absolute error in `minutes_until_below_135f` found over `checked_points` in-domain samples [min].
    pub measured_bound_below_135f_min: f64,
    /// Number of pseudo-random check points answered by the table and compared to the full model.
    pub checked_points: usize,
    /// Number of check points refused by the horizon-cliff edge guard.
    pub refused_points: usize,
    /// Total full-model runs required to populate and measure the table.
    pub model_runs: usize,
}

/// Fast-estimate prediction for carrier hold metrics with measured error bounds and
/// explicit range + horizon-cliff edge refusal (falling back to the full model when refused).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrierSurrogatePrediction {
    /// Predicted minutes until crust crispness drops below `0.35` (soggy), capped at `180.0`.
    pub minutes_until_soggy: f64,
    /// Predicted minutes until food cools below `135 F`, capped at `180.0`.
    pub minutes_until_below_135f: f64,
    /// Worst error found at `checked_points` [min] when answered by the table (`0.0` when exact full-model fallback answered).
    pub max_bound_min: f64,
    /// Table's measured worst error on `minutes_until_soggy` across `checked_points` [min].
    pub measured_bound_soggy_min: f64,
    /// Table's measured worst error on `minutes_until_below_135f` across `checked_points` [min].
    pub measured_bound_below_135f_min: f64,
    /// Number of pseudo-random check points used to measure the error bound.
    pub checked_points: usize,
    /// True if the table refused the query (`Range` or `Edge` cliff) and fell back to the full model.
    pub out_of_domain: bool,
    /// Structured refusal reason when `out_of_domain` is true.
    pub refusal_reason: Option<CarrierRefusalReason>,
    /// True when the full carrier kernel answered because the fast table refused.
    pub used_full_model_fallback: bool,
}

const FAST_NODES: [usize; 4] = [11, 7, 8, 4];
const FAST_RANGE: [(f64, f64); 4] = [
    (0.0, 1.0),   // vent_fraction
    (2.0, 8.0),   // food_mass_kg
    (15.0, 32.0), // ambient_c
    (75.0, 92.0), // initial_food_c
];
const FAST_CHECK_POINTS: usize = 3_000;

struct CarrierFastTable {
    soggy: Vec<f64>,
    below_135: Vec<f64>,
    stats: CarrierFastTableStats,
}

#[inline]
fn table_index(i: usize, j: usize, k: usize, l: usize) -> usize {
    ((i * FAST_NODES[1] + j) * FAST_NODES[2] + k) * FAST_NODES[3] + l
}

#[inline]
fn node_value(axis: usize, idx: usize) -> f64 {
    let (lo, hi) = FAST_RANGE[axis];
    lo + ((hi - lo) * (idx as f64)) / ((FAST_NODES[axis] - 1) as f64)
}

/// Evaluate the full carrier conservation model in 30 s steps up to `CARRIER_HOLD_HORIZON_MIN` (180 min).
#[must_use]
pub fn full_model_hold_times(cfg: &CarrierConfig) -> (f64, f64) {
    let mut s = CarrierState::initial(cfg);
    let max_steps = ((CARRIER_HOLD_HORIZON_MIN * 60.0) / 30.0) as usize;
    for _ in 0..max_steps {
        step_carrier(&mut s, cfg, 30.0);
        if s.minutes_until_soggy.is_some() && s.minutes_until_below_135f.is_some() {
            break;
        }
    }
    (
        s.minutes_until_soggy.unwrap_or(CARRIER_HOLD_HORIZON_MIN),
        s.minutes_until_below_135f.unwrap_or(CARRIER_HOLD_HORIZON_MIN),
    )
}

impl CarrierFastTable {
    fn build() -> Self {
        let total = FAST_NODES[0] * FAST_NODES[1] * FAST_NODES[2] * FAST_NODES[3];
        let mut soggy = vec![0.0; total];
        let mut below_135 = vec![0.0; total];
        let mut model_runs = 0usize;

        for i in 0..FAST_NODES[0] {
            for j in 0..FAST_NODES[1] {
                for k in 0..FAST_NODES[2] {
                    for l in 0..FAST_NODES[3] {
                        let cfg = CarrierConfig {
                            vent_fraction: node_value(0, i),
                            food_mass_kg: node_value(1, j),
                            ambient_c: node_value(2, k),
                            initial_food_c: node_value(3, l),
                        };
                        let (s_min, b_min) = full_model_hold_times(&cfg);
                        let off = table_index(i, j, k, l);
                        soggy[off] = s_min;
                        below_135[off] = b_min;
                        model_runs += 1;
                    }
                }
            }
        }

        let mut table = Self {
            soggy,
            below_135,
            stats: CarrierFastTableStats {
                measured_bound_soggy_min: 0.0,
                measured_bound_below_135f_min: 0.0,
                checked_points: 0,
                refused_points: 0,
                model_runs,
            },
        };

        // Measure worst-case interpolation error against 3,000 fixed XorShift32 full-model runs.
        let mut seed: u32 = 0x2545_F491;
        let mut next_unit = || -> f64 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            f64::from(seed) / 4_294_967_296.0
        };

        let mut worst_soggy = 0.0_f64;
        let mut worst_below = 0.0_f64;
        let mut checked_points = 0usize;
        let mut refused_points = 0usize;

        for _ in 0..FAST_CHECK_POINTS {
            let x = [
                FAST_RANGE[0].0 + (FAST_RANGE[0].1 - FAST_RANGE[0].0) * next_unit(),
                FAST_RANGE[1].0 + (FAST_RANGE[1].1 - FAST_RANGE[1].0) * next_unit(),
                FAST_RANGE[2].0 + (FAST_RANGE[2].1 - FAST_RANGE[2].0) * next_unit(),
                FAST_RANGE[3].0 + (FAST_RANGE[3].1 - FAST_RANGE[3].0) * next_unit(),
            ];
            let Some((est_s, est_b)) = table.interpolate(x) else {
                refused_points += 1;
                continue;
            };
            let cfg = CarrierConfig {
                vent_fraction: x[0],
                food_mass_kg: x[1],
                ambient_c: x[2],
                initial_food_c: x[3],
            };
            let (true_s, true_b) = full_model_hold_times(&cfg);
            model_runs += 1;
            worst_soggy = worst_soggy.max((est_s - true_s).abs());
            worst_below = worst_below.max((est_b - true_b).abs());
            checked_points += 1;
        }

        table.stats = CarrierFastTableStats {
            measured_bound_soggy_min: worst_soggy,
            measured_bound_below_135f_min: worst_below,
            checked_points,
            refused_points,
            model_runs,
        };
        table
    }

    /// Multilinear 16-corner interpolation; returns `None` when the cell straddles the 180-min horizon cliff.
    fn interpolate(&self, x: [f64; 4]) -> Option<(f64, f64)> {
        let mut idx = [0usize; 4];
        let mut frac = [0.0_f64; 4];
        for a in 0..4 {
            let (lo, hi) = FAST_RANGE[a];
            let u = ((x[a] - lo) / (hi - lo)) * ((FAST_NODES[a] - 1) as f64);
            let c = (u.floor().max(0.0) as usize).min(FAST_NODES[a] - 2);
            idx[a] = c;
            frac[a] = (u - (c as f64)).clamp(0.0, 1.0);
        }

        let mut s_val = 0.0_f64;
        let mut b_val = 0.0_f64;
        let mut soggy_at_horizon = 0usize;
        let mut below_at_horizon = 0usize;

        for corner in 0..16usize {
            let mut w = 1.0_f64;
            let mut c = [0usize; 4];
            for a in 0..4 {
                let up = (corner >> a) & 1;
                c[a] = idx[a] + up;
                w *= if up == 1 { frac[a] } else { 1.0 - frac[a] };
            }
            let off = table_index(c[0], c[1], c[2], c[3]);
            if self.soggy[off] >= CARRIER_HOLD_HORIZON_MIN {
                soggy_at_horizon += 1;
            }
            if self.below_135[off] >= CARRIER_HOLD_HORIZON_MIN {
                below_at_horizon += 1;
            }
            s_val += w * self.soggy[off];
            b_val += w * self.below_135[off];
        }

        // Refuse any cell whose 16 corners disagree on reaching the horizon (sog-out vent cliff).
        if (soggy_at_horizon > 0 && soggy_at_horizon < 16)
            || (below_at_horizon > 0 && below_at_horizon < 16)
        {
            return None;
        }
        Some((s_val, b_val))
    }
}

static FAST_TABLE: OnceLock<CarrierFastTable> = OnceLock::new();

fn fast_table() -> &'static CarrierFastTable {
    FAST_TABLE.get_or_init(CarrierFastTable::build)
}

/// Return the measured error metadata for the cached 4D carrier fast-estimate table.
#[must_use]
pub fn carrier_fast_table_stats() -> CarrierFastTableStats {
    fast_table().stats
}

/// Evaluate the measured 4D multilinear carrier fast-estimate table with range + horizon-cliff
/// edge refusal. Refused queries transparently fall back to [`full_model_hold_times`].
#[must_use]
pub fn evaluate_carrier_fast_estimate(cfg: &CarrierConfig) -> CarrierSurrogatePrediction {
    let table = fast_table();
    let stats = table.stats;
    let x = [
        cfg.vent_fraction,
        cfg.food_mass_kg,
        cfg.ambient_c,
        cfg.initial_food_c,
    ];
    let in_range = (0..4).all(|a| {
        let (lo, hi) = FAST_RANGE[a];
        x[a].is_finite() && x[a] >= lo && x[a] <= hi
    });
    if !in_range {
        let (s_min, b_min) = full_model_hold_times(cfg);
        return CarrierSurrogatePrediction {
            minutes_until_soggy: s_min,
            minutes_until_below_135f: b_min,
            max_bound_min: 0.0,
            measured_bound_soggy_min: stats.measured_bound_soggy_min,
            measured_bound_below_135f_min: stats.measured_bound_below_135f_min,
            checked_points: stats.checked_points,
            out_of_domain: true,
            refusal_reason: Some(CarrierRefusalReason::Range),
            used_full_model_fallback: true,
        };
    }

    if let Some((s_min, b_min)) = table.interpolate(x) {
        CarrierSurrogatePrediction {
            minutes_until_soggy: s_min,
            minutes_until_below_135f: b_min,
            max_bound_min: stats
                .measured_bound_soggy_min
                .max(stats.measured_bound_below_135f_min),
            measured_bound_soggy_min: stats.measured_bound_soggy_min,
            measured_bound_below_135f_min: stats.measured_bound_below_135f_min,
            checked_points: stats.checked_points,
            out_of_domain: false,
            refusal_reason: None,
            used_full_model_fallback: false,
        }
    } else {
        let (s_min, b_min) = full_model_hold_times(cfg);
        CarrierSurrogatePrediction {
            minutes_until_soggy: s_min,
            minutes_until_below_135f: b_min,
            max_bound_min: 0.0,
            measured_bound_soggy_min: stats.measured_bound_soggy_min,
            measured_bound_below_135f_min: stats.measured_bound_below_135f_min,
            checked_points: stats.checked_points,
            out_of_domain: true,
            refusal_reason: Some(CarrierRefusalReason::Edge),
            used_full_model_fallback: true,
        }
    }
}

/// Backward-compatible alias for [`evaluate_carrier_fast_estimate`] (measured fast-estimate table,
/// NOT a hard-coded "certified" bound).
#[must_use]
pub fn evaluate_carrier_surrogate(cfg: &CarrierConfig) -> CarrierSurrogatePrediction {
    evaluate_carrier_fast_estimate(cfg)
}
