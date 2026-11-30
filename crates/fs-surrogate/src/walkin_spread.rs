//! Wave-1 Walk-In Stage-1 BTU Wall physics oracle, FLDT linear stub baseline,
//! compiled 5D rectilinear certified surrogate pack, and pure-integer T-1/T-0
//! cooling-spread & pan-depth optimizer (`KM7.1`).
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
//! [`compile_walkin_stage1_pack`] compiles a 5D rectilinear piecewise-multilinear
//! [`FldtSurrogatePackV1`] calibrated with independent Philox i.i.d. draws
//! (`<= 1,352` trajectories, well inside RULE 1.1). [`optimize_walkin_cooling_spread`]
//! then queries **only the compiled pure-`i128` pack** to find a T-1/T-0 wave
//! split + shallow 2"-pan / optional pre-chill schedule whose **conformal upper
//! bounds** stay strictly below `41.0 F` (`410 DecidegF`) box air, `<= 120 min`
//! FDA Stage 1, and `<= 240 min` FDA Stage 2.

#![forbid(unsafe_code)]

use crate::quantized::{
    AxisSpec, FldtSurrogatePackV1, FldtUnit, IntegerBoxDomain, QuantizedDecision, QuantizedError,
    generate_calibration_iid,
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

/// Canonical 5D input axis specifications (FLDT integer units):
/// 0. `hot_pans_count` (`Count`, `1..=30`)
/// 1. `pan_depth_tenths_in` (`Dimensionless`, `20..=40` => `2.0"`..`4.0"`)
/// 2. `prechill_temp_decidegf` (`DecidegF`, `900..=1650` => `90.0 F`..`165.0 F`)
/// 3. `door_open_min_per_hr` (`Count`, `2..=18` min/hr)
/// 4. `evap_capacity_btu_hr` (`BtuPerHr`, `9000..=18000` Btu/hr)
#[must_use]
pub fn walkin_input_specs() -> Vec<AxisSpec> {
    vec![
        AxisSpec {
            name: "hot_pans_count".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "pan_depth_tenths_in".to_string(),
            unit: FldtUnit::Dimensionless,
        },
        AxisSpec {
            name: "prechill_temp_decidegf".to_string(),
            unit: FldtUnit::DecidegF,
        },
        AxisSpec {
            name: "door_open_min_per_hr".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "evap_capacity_btu_hr".to_string(),
            unit: FldtUnit::BtuPerHr,
        },
    ]
}

/// Canonical 4D output target specifications (FLDT integer units):
/// 0. `peak_box_air_decidegf` (`DecidegF`)
/// 1. `stage1_135_to_70_min` (`Count` minutes)
/// 2. `stage2_70_to_41_min` (`Count` minutes)
/// 3. `peak_stage1_load_btu_hr` (`BtuPerHr`)
#[must_use]
pub fn walkin_output_specs() -> Vec<AxisSpec> {
    vec![
        AxisSpec {
            name: "peak_box_air_decidegf".to_string(),
            unit: FldtUnit::DecidegF,
        },
        AxisSpec {
            name: "stage1_135_to_70_min".to_string(),
            unit: FldtUnit::Count,
        },
        AxisSpec {
            name: "stage2_70_to_41_min".to_string(),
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

/// Two-node conservation-based lumped commercial walk-in cooler ODE oracle
/// (ASHRAE Refrigeration + Gosney-Olama door infiltration + Biot internal
/// conduction slab resistance for 2" vs 4" GN 1/1 hotel pans).
///
/// Offline compile-time / truth-oracle path only; runtime FLDT evaluation uses
/// the compiled pure-`i128` [`FldtSurrogatePackV1`].
///
/// # Errors
/// [`QuantizedError`] if `x.len() != 5` or an input coordinate is non-physical.
pub fn walkin_stage1_physics_oracle(x: &[i64]) -> Result<Vec<i64>, QuantizedError> {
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
    if n_pans < 0 || depth_tenths_in <= 0 || door_min_hr < 0 || evap_cap_btu_hr <= 0 {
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
    let q_door_w = 220.0 * (door_min_hr as f64) * W_PER_BTU_HR;
    let q_evap_max_w = (evap_cap_btu_hr as f64) * W_PER_BTU_HR;

    let dt = 15.0; // s
    let max_steps = (8 * 3600) / 15;
    let mut peak_t_box = t_box;
    let mut peak_load_w = q_base_w + q_door_w;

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
        let q_load_w = q_food_w + q_base_w + q_door_w;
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

    let (s1_min, s2_min) = if n_pans == 0 {
        (0_i64, 0_i64)
    } else {
        let horizon = (max_steps as f64) * dt;
        let t0 = t_enter_135.unwrap_or(horizon);
        let t70 = t_reach_70.unwrap_or(horizon);
        let t41 = t_reach_41.unwrap_or(horizon);
        (
            ((t70 - t0).max(0.0) / 60.0).round_ties_even() as i64,
            ((t41 - t70).max(0.0) / 60.0).round_ties_even() as i64,
        )
    };

    Ok(vec![
        (c_to_f(peak_t_box) * 10.0).round_ties_even() as i64,
        s1_min,
        s2_min,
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

/// Conformal-certified surrogate assessment of one walk-in hot-load wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInWaveAssessment {
    /// Query input vector `[pans, depth_tenths_in, entry_decidegf, door_min_hr, evap_btu_hr]`.
    pub query: [i64; 5],
    /// Predicted point outputs `[peak_air_dF, stage1_min, stage2_min, peak_load_btu_hr]`.
    pub outputs: [i64; 4],
    /// Joint conformal half-widths for each output.
    pub half_widths: [i64; 4],
    /// Conservative upper bounds `outputs[k] + half_widths[k]`.
    pub upper_bounds: [i64; 4],
    /// `true` iff upper bounds satisfy box air `<= 410 DecidegF`, Stage 1 `<= 120 min`, Stage 2 `<= 240 min`.
    pub conformal_fda_compliant: bool,
}

/// Optimized T-1 / T-0 prep-spread & pan-depth cooling schedule produced strictly
/// from pure-integer queries against a compiled [`FldtSurrogatePackV1`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInSpreadSchedule {
    /// Selected hotel pan depth in tenths of an inch (`20` = 2" shallow, `40` = 4" deep).
    pub pan_depth_tenths_in: i64,
    /// Total physical pans needed at `pan_depth_tenths_in` to carry the full menu volume.
    pub total_physical_pans: i64,
    /// Number of cooling waves assigned to T-1 (day-before prep).
    pub t1_waves: i64,
    /// Number of cooling waves assigned to T-0 (service-day prep).
    pub t0_waves: i64,
    /// Maximum physical pans loaded into the walk-in per wave.
    pub max_pans_per_wave: i64,
    /// Food entry temperature into the walk-in (`DecidegF`, after optional ice-bath pre-chill).
    pub entry_temp_decidegf: i64,
    /// Pure-integer objective cost (lower is better: penalizes extra waves, pan switches, ice-bath effort).
    pub objective_score: i64,
    /// Conformal-certified worst-wave thermal assessment.
    pub worst_wave: WalkInWaveAssessment,
}

/// End-to-end Wave-1 Walk-In BTU Wall diagnosis and T-1/T-0 spread mitigation report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalkInSpreadReport {
    /// Legacy FLDT 6-hour linear stub verdict on the naive single-wave hot load.
    pub naive_fldt_stub: FldtLinearStubVerdict,
    /// Compiled physics surrogate verdict on the naive single-wave hot load.
    pub naive_surrogate: WalkInWaveAssessment,
    /// Optimal conformal-certified T-1/T-0 prep-spread schedule (or `None` if infeasible).
    pub optimized: Option<WalkInSpreadSchedule>,
}

/// Query a compiled walk-in surrogate pack and wrap the result in [`WalkInWaveAssessment`].
///
/// # Errors
/// [`QuantizedError`] on dimension/overflow failure or if the pack escalates.
pub fn assess_walkin_wave(
    pack: &FldtSurrogatePackV1,
    query: [i64; 5],
    now_utc: Option<&str>,
) -> Result<WalkInWaveAssessment, QuantizedError> {
    let tolerances = [50_i64, 50, 60, 4_000];
    match pack.query_preverified_at_utc(&query, &tolerances, now_utc)? {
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
            let out_arr = [outputs[0], outputs[1], outputs[2], outputs[3]];
            let hw_arr = [
                half_widths[0],
                half_widths[1],
                half_widths[2],
                half_widths[3],
            ];
            let upper = [
                out_arr[0].saturating_add(hw_arr[0]),
                out_arr[1].saturating_add(hw_arr[1]),
                out_arr[2].saturating_add(hw_arr[2]),
                out_arr[3].saturating_add(hw_arr[3]),
            ];
            let compliant = upper[0] <= FDA_BOX_AIR_MAX_DECIDEGF
                && upper[1] <= FDA_STAGE1_MAX_MIN
                && upper[2] <= FDA_STAGE2_MAX_MIN;
            Ok(WalkInWaveAssessment {
                query,
                outputs: out_arr,
                half_widths: hw_arr,
                upper_bounds: upper,
                conformal_fda_compliant: compliant,
            })
        }
        QuantizedDecision::Escalate { reason } => Err(QuantizedError::DoeGenerationFailed(reason)),
    }
}

/// Pure-integer Wave-1 Walk-In T-1/T-0 cooling-spread & pan-depth optimizer
/// (zero `f64`!). Evaluates both FLDT's linear stub and the compiled physics
/// surrogate on a naive single-wave load of `total_4in_pan_equivalents` hot pans,
/// then searches feasible `(pan_depth, t1_waves, t0_waves, entry_temp)` schedules
/// using ONLY pure-`i128` queries against `pack` to find the lowest-cost
/// conformal-certified schedule keeping peak box air `< 41.0 F` (`<= 410 DecidegF`)
/// and FDA 2-stage cooling (`<= 120 min` / `<= 240 min`) compliant.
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
    let naive_fldt_stub = fldt_linear_6hr_stub(
        total_4in_pan_equivalents,
        40,
        raw_entry_decidegf,
        door_open_min_per_hr,
        evap_capacity_btu_hr,
    );
    let naive_surrogate = assess_walkin_wave(pack, naive_query, now_utc)?;

    let mut best: Option<WalkInSpreadSchedule> = None;

    // Candidate pan depths: 2.0" shallow hotel pan (doubles pan count, cuts Biot resistance)
    // vs 4.0" deep hotel pan.
    for pan_depth in [20_i64, 40_i64] {
        let total_physical_pans = if pan_depth == 20 {
            total_4in_pan_equivalents.saturating_mul(2)
        } else {
            total_4in_pan_equivalents
        };
        // Candidate entry temperatures: direct hot load vs brief ice-bath pre-chill steps.
        let mut entry_candidates = [raw_entry_decidegf, 1_300, 1_200, 1_100, 1_000];
        for t in &mut entry_candidates {
            if *t > raw_entry_decidegf {
                *t = raw_entry_decidegf;
            }
        }
        // Split across total waves (T-1 prep waves + T-0 prep waves, 1..=8 total waves).
        for total_waves in 1_i64..=8_i64 {
            let max_pans_per_wave = (total_physical_pans + total_waves - 1) / total_waves;
            if max_pans_per_wave < 1 || max_pans_per_wave > 30 {
                continue;
            }
            // Prefer splitting across T-1 (up to 65% of waves) and T-0 (remaining waves)
            // so T-0 morning service rush avoids the Stage-1 BTU Wall.
            let t1_waves = (total_waves * 2) / 3;
            let t0_waves = total_waves - t1_waves;
            // Spreading waves reduces simultaneous door-open traffic slightly (bounded >= 4 min/hr).
            let wave_door_min = if total_waves >= 3 {
                (door_open_min_per_hr - 2).max(4)
            } else {
                door_open_min_per_hr
            };

            for entry_temp in entry_candidates {
                let cand_query = [
                    max_pans_per_wave,
                    pan_depth,
                    entry_temp,
                    wave_door_min,
                    evap_capacity_btu_hr,
                ];
                let Ok(assessment) = assess_walkin_wave(pack, cand_query, now_utc) else {
                    continue;
                };
                if !assessment.conformal_fda_compliant {
                    continue;
                }
                // Pure integer operational cost:
                //   - wave staging labor: 100 per wave
                //   - shallow 2" pan washing overhead: +60
                //   - ice-bath pre-chill labor: 1 per DecidegF below raw_entry_decidegf
                //   - thermal headroom bonus: peak_air_upper - 370 (prefers cooler box margin)
                let pan_wash_cost = if pan_depth == 20 { 60 } else { 0 };
                let ice_bath_cost = (raw_entry_decidegf - entry_temp).max(0);
                let margin_cost = (assessment.upper_bounds[0] - 370).max(0);
                let score = total_waves * 100 + pan_wash_cost + ice_bath_cost + margin_cost;

                let candidate = WalkInSpreadSchedule {
                    pan_depth_tenths_in: pan_depth,
                    total_physical_pans,
                    t1_waves,
                    t0_waves,
                    max_pans_per_wave,
                    entry_temp_decidegf: entry_temp,
                    objective_score: score,
                    worst_wave: assessment,
                };
                if best
                    .as_ref()
                    .is_none_or(|b| candidate.objective_score < b.objective_score)
                {
                    best = Some(candidate);
                }
            }
        }
    }

    Ok(WalkInSpreadReport {
        naive_fldt_stub,
        naive_surrogate,
        optimized: best,
    })
}
