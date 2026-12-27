//! Walk-in cooling model, FLDT linear baseline and a pure-integer screen for
//! one isolated load at a time (`KM7.1`).
//!
//! # Physics & Commercial Problem Solved
//! FLDT's flat 6-hour average thermal stub divides total hot-pan sensible
//! enthalpy across 6 hours and reports a 25-pan 4"-deep hotel-pan hot load
//! entering a 12,000 Btu/hr walk-in cooler as "safe" (`~11,300 Btu/hr <
//! 12,000 Btu/hr`). In reality, the instantaneous Stage-1 heat transfer from
//! 25 hot pans hits `~17,700 Btu/hr` (the **Stage-1 BTU Wall**), driving box
//! air above `50 F` (`> 410 DecidegF`, compromising all pre-chilled inventory)
//! and causing 4"-deep pans to fail FDA Food Code Stage-1 (`135->70 F <= 2 h`).
//!
//! [`WalkInKitchen::compile_pack`] compiles a 5D rectilinear piecewise-multilinear
//! [`FldtSurrogatePackV1`] for one kitchen: the grid and the independent Philox i.i.d.
//! draws behind its error bars cover the questions that kitchen asks, and the room
//! carries the values measured in it ([`WalkInRoom`]).
//! [`compile_walkin_stage1_pack`] compiles one for a wide range of kitchens with the
//! reference room, whose error bars are an average over all of them.
//! [`optimize_walkin_cooling_spread`]
//! varies only portion size and pan depth. The calibration covers one random
//! model question. Selection, carry-over between loads and time spent before
//! entry have no such coverage.

#![forbid(unsafe_code)]

use fs_rand::StreamKey;
use fs_rand::ziggurat::normal;

use crate::quantized::{
    AxisSpec, FldtSurrogatePackHeader, FldtSurrogatePackV1, FldtUnit, IntegerBoxDomain,
    MAX_RULE_1_1_TRAJECTORIES, QuantizedDecision, QuantizedError, QuantizedEvaluator,
    RectilinearLookupEvaluator, calibrate_pairs, generate_calibration_iid,
};

/// FDA Food Code walk-in chilled-inventory box air ceiling (`41.0 F` in `DecidegF`).
pub const FDA_BOX_AIR_MAX_DECIDEGF: i64 = 410;
/// FDA Food Code 2022 Stage-1 cooling ceiling (`135 F -> 70 F <= 120 min`).
pub const FDA_STAGE1_MAX_MIN: i64 = 120;
/// FDA Food Code 2022 Stage-2 cooling ceiling (`70 F -> 41 F <= 240 min`).
pub const FDA_STAGE2_MAX_MIN: i64 = 240;

/// Canonical Law V-L16 generic archetype identifier for the Wave-1 walk-in pack.
pub const WALKIN_STAGE1_ARCHETYPE_ID: &str = "ARCH-WALKIN-COOLER-STAGE1-V1";

const BTU_HR_PER_W: f64 = 3.412_141_633;
const W_PER_BTU_HR: f64 = 1.0 / BTU_HR_PER_W;

#[inline]
fn f_to_c(temp_f: f64) -> f64 {
    (temp_f - 32.0) * (5.0 / 9.0)
}

#[inline]
fn c_to_f(temp_c: f64) -> f64 {
    temp_c * (9.0 / 5.0) + 32.0
}

const WALKIN_INPUTS: [(&str, FldtUnit); 5] = [
    ("hot_pans_count", FldtUnit::Count),
    ("pan_depth_tenths_in", FldtUnit::Dimensionless),
    ("prechill_temp_decidegf", FldtUnit::DecidegF),
    ("door_open_min_per_hr", FldtUnit::Count),
    ("evap_capacity_btu_hr", FldtUnit::BtuPerHr),
];

/// Canonical 5D input axis specifications (FLDT integer units):
/// 0. `hot_pans_count` (`Count`, `1..=30`)
/// 1. `pan_depth_tenths_in` (`Dimensionless`, `20..=40` => `2.0"`..`4.0"`)
/// 2. `prechill_temp_decidegf` (`DecidegF`, `900..=1650` => `90.0 F`..`165.0 F`)
/// 3. `door_open_min_per_hr` (`Count`, `2..=18` min/hr)
/// 4. `evap_capacity_btu_hr` (`BtuPerHr`, `9000..=18000` Btu/hr)
#[must_use]
pub fn walkin_input_specs() -> Vec<AxisSpec> {
    WALKIN_INPUTS
        .into_iter()
        .map(|(name, unit)| AxisSpec {
            name: name.into(),
            unit,
        })
        .collect()
}

/// A stage starts and ends at observed crossings. A short observed interval
/// may round to zero. A missed crossing never does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageTime {
    /// Rounded minutes between observed events in the model.
    Elapsed(i64),
    /// The first threshold was never reached.
    NotStarted,
    /// The start was observed, but the end was missing after eight hours.
    Unfinished,
    /// The start predates entry or the contributing grid points lack a common status.
    Unresolved,
}

impl StageTime {
    fn interval(start: Option<f64>, end: Option<f64>) -> Self {
        match (start, end) {
            (None, _) => Self::NotStarted,
            (Some(_), None) => Self::Unfinished,
            (Some(a), Some(b)) => Self::Elapsed(((b - a) / 60.0).round_ties_even() as i64),
        }
    }

    /// Integer encoding for a grid or telemetry. Nonnegative values are
    /// minutes. -1 means not started, -2 unfinished, -3 unresolved.
    #[must_use]
    pub fn encode(self) -> i64 {
        match self {
            Self::Elapsed(m) => m,
            Self::NotStarted => -1,
            Self::Unfinished => -2,
            Self::Unresolved => -3,
        }
    }

    fn decode(value: i64) -> Self {
        match value {
            0.. => Self::Elapsed(value),
            -1 => Self::NotStarted,
            -2 => Self::Unfinished,
            _ => Self::Unresolved,
        }
    }

    /// An interpolation between observed durations is an estimate in minutes.
    #[must_use]
    pub fn minutes(self) -> Option<i64> {
        if let Self::Elapsed(m) = self {
            Some(m)
        } else {
            None
        }
    }

    /// Stable status for a model interval or its contributing corners.
    #[must_use]
    pub fn status(self) -> &'static str {
        match self {
            Self::Elapsed(_) => "observed",
            Self::NotStarted => "not-started",
            Self::Unfinished => "unfinished-at-8h",
            Self::Unresolved => "unresolved",
        }
    }
}

/// The signed output names distinguish new grids from historical packs
/// that substituted eight hours for every missing event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Timing {
    Legacy,
    Observed,
}

impl Timing {
    pub(crate) fn layout(
        inputs: &[AxisSpec],
        outputs: &[AxisSpec],
    ) -> Result<Option<Self>, QuantizedError> {
        let [peak, first, second, load] = outputs else {
            return Ok(None);
        };
        if peak.name != "peak_box_air_decidegf" || load.name != "peak_stage1_load_btu_hr" {
            return Ok(None);
        }
        let timing = match (first.name.as_str(), second.name.as_str()) {
            ("stage1_observed_135_to_70_min", "stage2_observed_70_to_41_min") => Self::Observed,
            ("stage1_135_to_70_min", "stage2_70_to_41_min") => Self::Legacy,
            _ => return Ok(None),
        };
        // Legacy crossing detection reads entry temperature at index 2.
        // The typed wave also presents all five coordinates in fixed units.
        if !inputs
            .iter()
            .map(|a| (a.name.as_str(), a.unit))
            .eq(WALKIN_INPUTS)
            || peak.unit != FldtUnit::DecidegF
            || first.unit != FldtUnit::Count
            || second.unit != FldtUnit::Count
            || load.unit != FldtUnit::BtuPerHr
        {
            return Err(QuantizedError::InvalidHeader("walk-in axes or units"));
        }
        Ok(Some(timing))
    }

    // Keep the categorical result separate from the weighted minute sum.
    pub(crate) fn merge(self, prior: Option<[i64; 2]>, row: &[i64], entry: i64) -> [i64; 2] {
        let codes = self.corner(row, entry).map(|m| m.min(0));
        let Some(previous) = prior else { return codes };
        core::array::from_fn(|i| {
            if previous[i] == codes[i] {
                codes[i]
            } else {
                StageTime::Unresolved.encode()
            }
        })
    }

    fn corner(self, row: &[i64], entry: i64) -> [i64; 2] {
        if self == Self::Observed {
            return [row[1], row[2]];
        }
        // A zero second interval could mean both crossings were missed.
        // Without the 135 F time, an old positive final interval can also
        // be a horizon truncation. Allow for rounding of both intervals.
        let unknown = StageTime::Unresolved.encode();
        if row[1] <= 0 || row[2] <= 0 {
            return [unknown; 2];
        }
        let finished = (700..=1350).contains(&entry) && row[1].saturating_add(row[2]) < 479;
        [
            if entry < 1350 { unknown } else { row[1] },
            if finished { row[2] } else { unknown },
        ]
    }
}

pub(crate) fn timing_refusal(outputs: &[i64]) -> String {
    format!(
        "walk-in timing unavailable (135 to 70 F {}, 70 to 41 F {}). Use the typed wave assessment for peak and load.",
        StageTime::decode(outputs[1]).status(),
        StageTime::decode(outputs[2]).status()
    )
}

/// Canonical 4D output target specifications (FLDT integer units):
/// 0. `peak_box_air_decidegf` (`DecidegF`)
/// 1. `stage1_observed_135_to_70_min` (minutes or encoded event status)
/// 2. `stage2_observed_70_to_41_min` (minutes or encoded event status)
/// 3. `peak_stage1_load_btu_hr` (`BtuPerHr`)
#[must_use]
pub fn walkin_output_specs() -> Vec<AxisSpec> {
    vec![
        AxisSpec {
            name: "peak_box_air_decidegf".to_string(),
            unit: FldtUnit::DecidegF,
        },
        AxisSpec {
            name: "stage1_observed_135_to_70_min".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "stage2_observed_70_to_41_min".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "peak_stage1_load_btu_hr".to_string(),
            unit: FldtUnit::BtuPerHr,
        },
    ]
}

/// Canonical 5D rectilinear grid knot vectors (`6 x 4 x 4 x 3 x 4 = 1,152` nodes).
#[must_use]
pub fn walkin_rectilinear_axes() -> Vec<Vec<i64>> {
    vec![
        vec![1, 6, 12, 18, 24, 30],
        vec![20, 26, 33, 40],
        vec![900, 1_150, 1_400, 1_650],
        vec![2, 10, 18],
        vec![9_000, 12_000, 15_000, 18_000],
    ]
}

/// Canonical 5D integer box validity domain for the Wave-1 walk-in surrogate.
///
/// # Errors
/// [`QuantizedError`] if bounds are malformed (infallible for canonical bounds).
pub fn walkin_validity_domain() -> Result<IntegerBoxDomain, QuantizedError> {
    IntegerBoxDomain::new(
        vec![1, 20, 900, 2, 9_000],
        vec![30, 40, 1_650, 18, 18_000],
        vec![],
    )
}

/// Default per-target `L_inf` normalization scales for walk-in conformal calibration.
pub const WALKIN_CONFORMAL_SCALES: [i64; 4] = [10, 10, 15, 500];

/// The room the walk-in model describes, as far as it can be measured. The reference room is the
/// 8 x 10 x 8 ft box the model was written for, whose typed loads these values stand for: its
/// 2,400 Btu/h of standing load are taken as this envelope between the 78 F kitchen and the 36 F set
/// point, and 50 W of fans and lamps; its 220 Btu/h per door-minute as this doorway.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkInRoom {
    /// Heat that leaks in through panels and gaskets [W/K].
    pub envelope_ua_w_per_k: f64,
    /// Discharge coefficient of the open doorway: the air exchanged is proportional to it.
    pub door_discharge_coefficient: f64,
    /// Heat the refrigeration still removes over its rated capacity. A dirty condenser, an iced coil
    /// and a low charge are all in it. The pack's `evap_capacity_btu_hr` stays the rated one, so the
    /// loss is applied here and nowhere else.
    pub evaporator_capacity_fraction: f64,
}

impl WalkInRoom {
    /// The room the model was written for.
    pub const REFERENCE: Self = Self {
        envelope_ua_w_per_k: 28.0,
        door_discharge_coefficient: 0.663,
        evaporator_capacity_fraction: 1.0,
    };

    fn is_physical(&self) -> bool {
        (0.0..1.0e4).contains(&self.envelope_ua_w_per_k)
            && (0.0..=1.0).contains(&self.door_discharge_coefficient)
            && self.evaporator_capacity_fraction > 0.0
            && self.evaporator_capacity_fraction <= 2.0
    }

    /// This room, each value drawn from the normal law its measurement leaves (`std` the standard
    /// deviations), kept physical.
    fn drawn(&self, std: &Self, stream: &mut fs_rand::Stream) -> Self {
        Self {
            envelope_ua_w_per_k: (std.envelope_ua_w_per_k * normal(stream)
                + self.envelope_ua_w_per_k)
                .max(0.0),
            door_discharge_coefficient: (std.door_discharge_coefficient * normal(stream)
                + self.door_discharge_coefficient)
                .clamp(0.0, 1.0),
            evaporator_capacity_fraction: (std.evaporator_capacity_fraction * normal(stream)
                + self.evaporator_capacity_fraction)
                .clamp(0.01, 2.0),
        }
    }
}

/// Two-node conservation-based lumped commercial walk-in cooler ODE oracle
/// (ASHRAE Refrigeration + Gosney-Olama door infiltration + Biot internal
/// conduction slab resistance for 2" vs 4" GN 1/1 hotel pans), in the reference room.
///
/// Offline compile-time / truth-oracle path only; runtime FLDT evaluation uses
/// the compiled pure-`i128` [`FldtSurrogatePackV1`]. Stage columns use -1
/// for a stage that never starts, -2 for a missing end and -3 when the
/// start predates entry. Use [`assess_walkin_wave`] for typed durations.
///
/// # Errors
/// [`QuantizedError`] if `x.len() != 5` or an input coordinate is non-physical.
pub fn walkin_stage1_physics_oracle(x: &[i64]) -> Result<Vec<i64>, QuantizedError> {
    walkin_stage1_physics(x, &WalkInRoom::REFERENCE)
}

/// [`walkin_stage1_physics_oracle`] in a measured room.
///
/// # Errors
/// As [`walkin_stage1_physics_oracle`], or if a value of `room` is non-physical.
pub fn walkin_stage1_physics(x: &[i64], room: &WalkInRoom) -> Result<Vec<i64>, QuantizedError> {
    if x.len() != 5 {
        return Err(QuantizedError::DimMismatch {
            what: "walk-in oracle input",
            expected: 5,
            found: x.len(),
        });
    }
    let n_pans = x[0];
    let depth_tenths_in = x[1];
    let entry_decidegf = x[2];
    let door_min_hr = x[3];
    let evap_cap_btu_hr = x[4];
    if n_pans < 0
        || depth_tenths_in <= 0
        || door_min_hr < 0
        || evap_cap_btu_hr <= 0
        || !room.is_physical()
    {
        return Err(QuantizedError::InvalidHeader(
            "non-physical walk-in oracle input",
        ));
    }

    let depth_in = (depth_tenths_in as f64) / 10.0;
    let depth_m = depth_in * 0.0254;
    let mut t_food = f_to_c((entry_decidegf as f64) / 10.0);
    let t_set = f_to_c(36.0);
    let mut t_box = f_to_c(37.0);
    let t_kitchen = f_to_c(78.0);

    // Full GN 1/1 hotel pan (0.53 m x 0.325 m) top + bottom heat transfer area.
    let area_pan = 0.344;
    let m_pan = 4.5 * (depth_in / 2.0); // 4.5 kg for 2" pan, 9.0 kg for 4" pan
    let cp_food = 3_650.0; // J/(kg K)
    let c_pan = m_pan * cp_food;
    let h_conv = 12.0; // W/(m^2 K) forced evaporator circulation over speed rack
    let k_food = 0.50; // W/(m K) dense cooked stew/braise/sauce
    let l_half = 0.5 * depth_m;
    let r_tot = (1.0 / h_conv) + (l_half / (2.5 * k_food));
    let ua_pan = area_pan / r_tot;

    // 8 x 10 x 8 ft commercial walk-in box air + shelving + chilled surface buffer.
    let c_box = 420_000.0; // J/K
    let q_base_w = 2_400.0 * W_PER_BTU_HR;
    let q_door_w = 220.0
        * (door_min_hr as f64)
        * W_PER_BTU_HR
        * (room.door_discharge_coefficient / WalkInRoom::REFERENCE.door_discharge_coefficient);
    let q_evap_max_w = (evap_cap_btu_hr as f64) * W_PER_BTU_HR * room.evaporator_capacity_fraction;
    // What this envelope lets in beyond the reference room's.
    let ua_beyond = room.envelope_ua_w_per_k - WalkInRoom::REFERENCE.envelope_ua_w_per_k;

    let dt = 15.0; // s
    let max_steps = (8 * 3600) / 15;
    let mut peak_t_box = t_box;
    let mut peak_load_w = q_base_w + q_door_w + ua_beyond * (t_kitchen - t_box);

    let t_135_c = f_to_c(135.0);
    let t_70_c = f_to_c(70.0);
    let t_41_c = f_to_c(41.0);

    let mut t_enter_135 = (t_food <= t_135_c).then_some(0.0_f64);
    let mut t_reach_70 = (t_food <= t_70_c).then_some(0.0_f64);
    let mut t_reach_41 = (t_food <= t_41_c).then_some(0.0_f64);

    for step in 0..max_steps {
        let t_sec = (step as f64) * dt;
        let q_food_w = if n_pans > 0 {
            (n_pans as f64) * ua_pan * (t_food - t_box).max(0.0)
        } else {
            0.0
        };
        let q_load_w = q_food_w + q_base_w + q_door_w + ua_beyond * (t_kitchen - t_box);
        if q_load_w > peak_load_w {
            peak_load_w = q_load_w;
        }
        let q_evap_w = if t_box <= t_set {
            0.0
        } else {
            q_evap_max_w * ((t_box - t_set) / 1.5).min(1.0)
        };
        let d_box = dt * (q_load_w - q_evap_w) / c_box;
        t_box = (t_box + d_box).clamp(t_set - 0.5, t_kitchen);
        if t_box > peak_t_box {
            peak_t_box = t_box;
        }
        if n_pans > 0 {
            let d_food = -dt * (ua_pan * (t_food - t_box)) / c_pan;
            t_food = (t_food + d_food).max(t_box);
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

    let (first, second) = if n_pans == 0 {
        (StageTime::NotStarted, StageTime::NotStarted)
    } else {
        // Entry at a threshold starts its clock. Below that threshold the
        // unknown time spent cooling before entry is part of the interval.
        let interval = |threshold, start, end| {
            if entry_decidegf < threshold {
                StageTime::Unresolved
            } else {
                StageTime::interval(start, end)
            }
        };
        (
            interval(1350, t_enter_135, t_reach_70),
            interval(700, t_reach_70, t_reach_41),
        )
    };

    Ok(vec![
        (c_to_f(peak_t_box) * 10.0).round_ties_even() as i64,
        first.encode(),
        second.encode(),
        (peak_load_w * BTU_HR_PER_W).round_ties_even() as i64,
    ])
}

/// FLDT's legacy coarse 6-hour linear average thermal stub (`fldt-catering-core/src/thermal.rs`
/// baseline): averages total hot-pan enthalpy over 6 hours, missing the Stage-1 BTU Wall!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FldtLinearStubVerdict {
    /// 6-hour time-averaged cooling load [Btu/hr].
    pub avg_6hr_load_btu_hr: i64,
    /// Evaporator rated capacity [Btu/hr].
    pub evap_capacity_btu_hr: i64,
    /// `true` when the flat 6-hour average falls below rated evaporator capacity.
    pub reported_safe: bool,
}

/// Evaluate FLDT's flat 6-hour linear cooling stub in pure checked integer math
/// (no float dependency; reproduces the exact 6-hour averaging blind spot).
#[must_use]
pub fn fldt_linear_6hr_stub(
    hot_pans_count: i64,
    pan_depth_tenths_in: i64,
    entry_decidegf: i64,
    door_open_min_per_hr: i64,
    evap_capacity_btu_hr: i64,
) -> FldtLinearStubVerdict {
    // 1 pan of 2.0" depth = 4.5 kg -> 4.5 * 3650 J/K * (5/9 K/F) * 3.412141633 Btu/(h*W) / 21600 s
    // = 1.441566 Btu/hr per (pan * 2"-equiv * degF), or 0.00720783 Btu/hr per (pan * tenths_in * decidegF).
    // Exact integer scaling by 10_000_000: 72_078 / 10_000_000.
    let dt_decidegf = (entry_decidegf - FDA_BOX_AIR_MAX_DECIDEGF).max(0);
    let food_btu_hr = (i128::from(hot_pans_count.max(0))
        * i128::from(pan_depth_tenths_in.max(0))
        * i128::from(dt_decidegf)
        * 72_078
        + 5_000_000)
        / 10_000_000;
    let avg_total = food_btu_hr + 2_400 + 220 * i128::from(door_open_min_per_hr.max(0));
    let avg_6hr_load_btu_hr = avg_total as i64;
    FldtLinearStubVerdict {
        avg_6hr_load_btu_hr,
        evap_capacity_btu_hr,
        reported_safe: avg_6hr_load_btu_hr <= evap_capacity_btu_hr,
    }
}

/// Compile the Wave-1 certified 5D rectilinear Walk-In Stage-1 BTU Wall
/// [`FldtSurrogatePackV1`] (`1,152` grid nodes + `n_calibration` independent
/// Philox i.i.d. calibration trajectories, strictly `<= 2,000` per RULE 1.1).
///
/// # Errors
/// [`QuantizedError`] on invalid parameters or budget overflow.
pub fn compile_walkin_stage1_pack(
    source_package_merkle_root: [u8; 32],
    calibration_window_utc: &str,
    calibration_expiry_utc: &str,
    n_calibration: usize,
    alpha_ppm: u32,
    seed: u64,
) -> Result<FldtSurrogatePackV1, QuantizedError> {
    let domain = walkin_validity_domain()?;
    let axes = walkin_rectilinear_axes();
    let cal_x = generate_calibration_iid(&domain, n_calibration, seed, 1)?;
    FldtSurrogatePackV1::compile_rectilinear(
        WALKIN_STAGE1_ARCHETYPE_ID,
        source_package_merkle_root,
        calibration_window_utc,
        calibration_expiry_utc,
        false,
        walkin_input_specs(),
        walkin_output_specs(),
        domain,
        axes,
        &WALKIN_CONFORMAL_SCALES,
        alpha_ppm,
        &cal_x,
        walkin_stage1_physics_oracle,
    )
}

/// The kitchen a pack is compiled for: the hot load it asks about and the room as measured.
#[derive(Debug, Clone, PartialEq)]
pub struct WalkInKitchen {
    /// Hot pans to cool, counted as 4" deep ones.
    pub pans_4in: i64,
    /// Temperature of the food off the line (`DecidegF`).
    pub entry_decidegf: i64,
    /// Minutes the door stands open in an hour.
    pub door_open_min_per_hr: i64,
    /// Rated capacity of the evaporator [Btu/h].
    pub evap_capacity_btu_hr: i64,
    /// The room as measured.
    pub room: WalkInRoom,
    /// Standard deviation of each measured value; zero for one that was not measured.
    pub room_std: WalkInRoom,
}

/// `count` whole numbers, evenly spaced from `lo` to `hi`: fewer when the range holds fewer, and two
/// when it holds one, because a grid needs two.
fn knots(lo: i64, hi: i64, count: i64) -> Vec<i64> {
    let steps = (count - 1).clamp(1, (hi - lo).max(1));
    let hi = hi.max(lo + 1);
    (0..=steps).map(|i| lo + (hi - lo) * i / steps).collect()
}

impl WalkInKitchen {
    /// The questions this kitchen asks of its pack: any split of its load into waves, in 2" or 4"
    /// pans, chilled beforehand or not, at its own door traffic and evaporator.
    ///
    /// # Errors
    /// [`QuantizedError`] on a load, temperature, door time or capacity that is not physical.
    pub fn domain(&self) -> Result<IntegerBoxDomain, QuantizedError> {
        if !(1..=1_000).contains(&self.pans_4in)
            || !(410..=2_120).contains(&self.entry_decidegf)
            || !(0..=60).contains(&self.door_open_min_per_hr)
            || !(1..=10_000_000).contains(&self.evap_capacity_btu_hr)
        {
            return Err(QuantizedError::InvalidHeader(
                "a walk-in kitchen needs 1 to 1000 pans, food at 41 to 212 F, a door open 0 to 60 \
                 min/h and a positive evaporator capacity",
            ));
        }
        if !self.room.is_physical()
            || [
                self.room_std.envelope_ua_w_per_k,
                self.room_std.door_discharge_coefficient,
                self.room_std.evaporator_capacity_fraction,
            ]
            .iter()
            .any(|std| !(std.is_finite() && *std >= 0.0))
        {
            return Err(QuantizedError::InvalidHeader(
                "a measured walk-in needs a leak of 0 W/K or more, a doorway coefficient in [0, 1] \
                 and a capacity fraction in (0, 2], each with a standard deviation of 0 or more",
            ));
        }
        let door = self.door_open_min_per_hr;
        let door_of_a_wave = spread_door_minutes(door);
        IntegerBoxDomain::new(
            vec![
                1,
                20,
                self.entry_decidegf.min(900),
                door.min(door_of_a_wave),
                self.evap_capacity_btu_hr,
            ],
            vec![
                self.pans_4in
                    .max((2 * self.pans_4in).min(MAX_PANS_PER_WAVE)),
                40,
                self.entry_decidegf,
                door.max(door_of_a_wave),
                self.evap_capacity_btu_hr,
            ],
            vec![],
        )
    }

    /// The grid the pack interpolates on: at most `12 x 6 x 4 x 2 x 2 = 1,152` nodes.
    ///
    /// # Errors
    /// As [`Self::domain`].
    pub fn axes(&self) -> Result<Vec<Vec<i64>>, QuantizedError> {
        let domain = self.domain()?;
        Ok(domain
            .min()
            .iter()
            .zip(domain.max())
            .zip([12, 6, 4, 2, 2])
            .map(|((&lo, &hi), count)| knots(lo, hi, count))
            .collect())
    }

    /// Compile this kitchen's pack. Its error bars hold for this kitchen's questions
    /// ([`Self::domain`]): each calibration draw asks one of them of the model in a room drawn from
    /// what the measurements leave open, so a badly measured room widens them. They say how far the
    /// pack may be from the model, not how far the model may be from the walk-in.
    ///
    /// # Errors
    /// As [`Self::domain`], or [`QuantizedError`] on a bad date, `alpha_ppm` or trajectory count.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_pack(
        &self,
        archetype_id: &str,
        source_package_merkle_root: [u8; 32],
        calibration_window_utc: &str,
        calibration_expiry_utc: &str,
        deconstructable_for_transit: bool,
        n_calibration: usize,
        alpha_ppm: u32,
        seed: u64,
    ) -> Result<FldtSurrogatePackV1, QuantizedError> {
        let domain = self.domain()?;
        let axes = self.axes()?;
        let nodes: usize = axes.iter().map(Vec::len).product();
        if nodes.saturating_add(n_calibration) > MAX_RULE_1_1_TRAJECTORIES {
            return Err(QuantizedError::BudgetExceeded(
                "walk-in grid + calibration trajectories exceed RULE 1.1 cap (2000)",
            ));
        }
        let outputs = walkin_output_specs();
        let mut grid = RectilinearLookupEvaluator::from_oracle(axes, outputs.len(), |x| {
            walkin_stage1_physics(x, &self.room)
        })?;
        grid.timing = Some(Timing::Observed);
        let evaluator = QuantizedEvaluator::Rectilinear(grid);
        let mut rooms = StreamKey {
            seed,
            kernel: 0x524F_4F4D, // "ROOM"
            tile: 1,
        }
        .stream();
        let (mut predicted, mut modelled) = (Vec::new(), Vec::new());
        for x in generate_calibration_iid(&domain, n_calibration, seed, 1)? {
            predicted.push(evaluator.evaluate_i64(&domain, &x)?);
            let room = self.room.drawn(&self.room_std, &mut rooms);
            modelled.push(walkin_stage1_physics(&x, &room)?);
        }
        let band = calibrate_pairs(
            &predicted,
            &modelled,
            &WALKIN_CONFORMAL_SCALES,
            alpha_ppm,
            true,
        )?;
        let header = FldtSurrogatePackHeader::new(
            archetype_id,
            source_package_merkle_root,
            calibration_window_utc,
            calibration_expiry_utc,
            band.calibration_count,
            alpha_ppm,
            deconstructable_for_transit,
            walkin_input_specs(),
            outputs,
        )?;
        FldtSurrogatePackV1::seal(header, domain, evaluator, band)
    }
}

/// Model estimates for one load in a room starting in its initial state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInWaveAssessment {
    /// Query input vector `[pans, depth_tenths_in, entry_decidegf, door_min_hr, evap_btu_hr]`.
    pub query: [i64; 5],
    /// Estimated peak air temperature in tenths of a degree Fahrenheit.
    pub peak_air_decidegf: i64,
    /// Model intervals for 135 to 70 F and 70 to 41 F.
    pub stages: [StageTime; 2],
    /// Estimated peak heat load in Btu/h.
    pub peak_load_btu_hr: i64,
    /// Marginal calibration over model queries. A missing stage has no interval.
    pub half_widths: [i64; 4],
}

impl WalkInWaveAssessment {
    /// Peak plus the pack's one-query half-width in tenths of a degree F.
    #[must_use]
    pub fn peak_upper_decidegf(&self) -> i64 {
        self.peak_air_decidegf.saturating_add(self.half_widths[0])
    }

    /// Check the three model cutoffs for this load. Entry below 135 F
    /// requires an elapsed time before entry which this pack does not know.
    #[must_use]
    pub fn within_screen(&self) -> bool {
        self.query[2] >= 1350
            && self.peak_upper_decidegf() <= FDA_BOX_AIR_MAX_DECIDEGF
            && self.stages[0]
                .minutes()
                .is_some_and(|m| m.saturating_add(self.half_widths[1]) <= FDA_STAGE1_MAX_MIN)
            && self.stages[1]
                .minutes()
                .is_some_and(|m| m.saturating_add(self.half_widths[2]) <= FDA_STAGE2_MAX_MIN)
    }
}

/// A conditional portion size. Room recovery, available pans, prior
/// cooling time and interactions between successive loads are unmeasured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInPortion {
    /// Number of pans if the whole load is transferred to this depth.
    pub total_physical_pans: i64,
    /// Number of portions required by volume alone.
    pub portions: i64,
    /// Only this isolated load was screened. Its query is the complete scenario.
    pub wave: WalkInWaveAssessment,
}

/// Original load and a possible single-load alternative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInSpreadReport {
    /// Legacy FLDT 6-hour linear stub verdict on the naive single-wave hot load.
    pub naive_fldt_stub: FldtLinearStubVerdict,
    /// Compiled physics surrogate verdict on the naive single-wave hot load.
    pub naive_surrogate: WalkInWaveAssessment,
    /// A candidate for measurement, if any met the model cutoffs.
    pub candidate: Option<WalkInPortion>,
}

/// Query a compiled walk-in surrogate pack and wrap the result in [`WalkInWaveAssessment`].
///
/// # Errors
/// [`QuantizedError`] on a changed pack, dimension/overflow failure or escalation.
pub fn assess_walkin_wave(
    pack: &FldtSurrogatePackV1,
    query: [i64; 5],
    now_utc: Option<&str>,
) -> Result<WalkInWaveAssessment, QuantizedError> {
    if !pack.verify_integrity() {
        return Err(QuantizedError::DigestMismatch);
    }
    assess_verified_wave(pack, query, now_utc)
}

// The portion search holds the same immutable pack after its first assessment.
fn assess_verified_wave(
    pack: &FldtSurrogatePackV1,
    query: [i64; 5],
    now_utc: Option<&str>,
) -> Result<WalkInWaveAssessment, QuantizedError> {
    let tolerances = [50_i64, 50, 60, 4_000];
    if !pack.has_walkin_timing() {
        return Err(QuantizedError::InvalidHeader(
            "expected a walk-in cooling grid",
        ));
    }
    match pack.query_fields(&query, &tolerances, now_utc)? {
        QuantizedDecision::UseSurrogate {
            outputs,
            half_widths,
        } => {
            if outputs.len() != 4 || half_widths.len() != 4 {
                return Err(QuantizedError::DimMismatch {
                    what: "walk-in surrogate outputs",
                    expected: 4,
                    found: outputs.len(),
                });
            }
            Ok(WalkInWaveAssessment {
                query,
                peak_air_decidegf: outputs[0],
                stages: [StageTime::decode(outputs[1]), StageTime::decode(outputs[2])],
                peak_load_btu_hr: outputs[3],
                half_widths: [
                    half_widths[0],
                    half_widths[1],
                    half_widths[2],
                    half_widths[3],
                ],
            })
        }
        QuantizedDecision::Escalate { reason } => Err(QuantizedError::DoeGenerationFailed(reason)),
    }
}

/// Most pans the optimizer puts into the room at once.
const MAX_PANS_PER_WAVE: i64 = 30;

/// Lower edge of the calibration domain. A query always uses actual traffic.
fn spread_door_minutes(door_open_min_per_hr: i64) -> i64 {
    (door_open_min_per_hr - 2).max(door_open_min_per_hr.min(4))
}

/// Screen a single portion. Prefer fewer portions, then retain four-inch
/// pans. Never assume a cooler entry, less traffic or added capacity.
///
/// # Errors
/// [`QuantizedError`] if the naive query fails pack integrity or bounds.
pub fn optimize_walkin_cooling_spread(
    pack: &FldtSurrogatePackV1,
    total_4in_pan_equivalents: i64,
    raw_entry_decidegf: i64,
    door_open_min_per_hr: i64,
    evap_capacity_btu_hr: i64,
    now_utc: Option<&str>,
) -> Result<WalkInSpreadReport, QuantizedError> {
    let naive_query = [
        total_4in_pan_equivalents,
        40,
        raw_entry_decidegf,
        door_open_min_per_hr,
        evap_capacity_btu_hr,
    ];
    // Refuse out-of-domain input before the legacy comparison scales it.
    let naive_surrogate = assess_walkin_wave(pack, naive_query, now_utc)?;
    let naive_fldt_stub = fldt_linear_6hr_stub(
        total_4in_pan_equivalents,
        40,
        raw_entry_decidegf,
        door_open_min_per_hr,
        evap_capacity_btu_hr,
    );

    let mut candidate = None;
    'search: for portions in 1_i64..=8 {
        for depth in [40, 20] {
            let total_physical_pans = total_4in_pan_equivalents
                .checked_mul(40 / depth)
                .ok_or(QuantizedError::ArithmeticOverflow)?;
            if portions > total_physical_pans {
                continue;
            }
            let pans = (total_physical_pans - 1) / portions + 1;
            if pans > MAX_PANS_PER_WAVE {
                continue;
            }
            let mut query = naive_query;
            query[0] = pans;
            query[1] = depth;
            if !pack.domain.in_validity_domain(&query)? {
                continue;
            }
            let wave = assess_verified_wave(pack, query, now_utc)?;
            if wave.within_screen() {
                candidate = Some(WalkInPortion {
                    total_physical_pans,
                    portions,
                    wave,
                });
                break 'search;
            }
        }
    }

    Ok(WalkInSpreadReport {
        naive_fldt_stub,
        naive_surrogate,
        candidate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_horizon_and_short_intervals_are_not_censoring() {
        let start = Some(28_785.0);
        assert_eq!(
            StageTime::interval(start, Some(28_800.0)),
            StageTime::Elapsed(0)
        );
        assert_eq!(
            StageTime::interval(Some(0.0), Some(28_800.0)),
            StageTime::Elapsed(480)
        );
        assert_eq!(StageTime::interval(start, None), StageTime::Unfinished);
        assert_eq!(StageTime::interval(None, None), StageTime::NotStarted);
    }

    #[test]
    fn calibration_keeps_all_draws_and_penalizes_unobserved_truth() {
        let complete = vec![vec![380, 70, 180, 7000]; 19];
        let mut partial = complete.clone();
        for row in &mut partial[..2] {
            row[2] = StageTime::Unfinished.encode();
            row[0] += 12;
        }
        let band =
            calibrate_pairs(&partial, &complete, &WALKIN_CONFORMAL_SCALES, 50_000, true).unwrap();
        assert_eq!(band.calibration_count, 19);
        assert_eq!(band.half_widths[0], 13);
        let misses =
            calibrate_pairs(&complete, &partial, &WALKIN_CONFORMAL_SCALES, 50_000, true).unwrap();
        assert!(misses.is_unbounded());
    }
}
