//! Integration tests for KM7.3 (`frankensim-kdt-root-pgmp3.8.3`):
//! 1. Cook-Yield COGS Trajectory Optimizer (chicken & beef >= 30,000 ppm gain + USDA + Maillard + CVaR + G0 conservation)
//! 2. Walk-In v2 + Ice-Bath T-1/T-0 Spread Optimizer at 95 F ambient (+25% fouling, frost UA decay, defrost avoidance, ice-harvest budget, planted infeasible negative)
//! 3. QSR Peak-Rush & UHC `fldt-what-if` Quantized Surrogate Pack (< 50 ms / 1,000 queries, MAPE <= 15% vs static null, Law V-L16 clean, `is_commitment() == false`, JSON + `FSSURPK\0` round-trip, planted out-of-hull Escalate)

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_surrogate::kitchen_opt::{
    COMBI_YIELD_ARCHETYPE_ID, CombiProteinSpec, QSR_WHATIF_ARCHETYPE_ID, QsrRushQuery,
    WalkInV2Config, benchmark_qsr_pack_mape, compile_qsr_whatif_pack, evaluate_qsr_whatif,
    ice_machine_derated_harvest_kg, optimize_combi_cook_yield, optimize_walkin_v2_icebath,
};
use fs_surrogate::quantized::{
    FldtSurrogatePackV1, LAW_V_L16_OEM_DENYLIST, QuantizedError, SURROGATE_PACK_HACCP_DISCLAIMER,
    assert_oem_clean,
};
use fs_surrogate::walkin_spread::{
    FDA_BOX_AIR_MAX_DECIDEGF, FDA_STAGE1_MAX_MIN, FDA_STAGE2_MAX_MIN,
};

/// Verify a serialized JSON payload is 100% Law V-L16 clean (zero OEM brand tokens)
/// without false-positiving on the substring `"rational"` inside the mandatory literal
/// `"PreOperationalDesignScreen/NoRegulatoryCertification"`.
fn assert_json_oem_clean(label: &str, json: &str) {
    let scrubbed = json.replace(SURROGATE_PACK_HACCP_DISCLAIMER, "__HACCP_DISCLAIMER__");
    assert_oem_clean(label, &scrubbed).expect("Law V-L16 clean JSON payload");
    let lower = scrubbed.to_ascii_lowercase();
    for &oem in LAW_V_L16_OEM_DENYLIST {
        assert!(
            !lower.contains(oem),
            "Law V-L16 OEM token `{oem}` leaked into {label}"
        );
    }
}

#[test]
fn combi_chicken_and_beef_yield_optimizer_delivers_over_30000_ppm_with_cvar_usda_maillard_g0() {
    for spec in [
        CombiProteinSpec::chicken_breast_roast(),
        CombiProteinSpec::beef_roast_braise(),
    ] {
        let report = optimize_combi_cook_yield(&spec).expect("combi optimizer must find solution");
        assert!(!report.is_commitment());
        assert_eq!(report.haccp_disclaimer, SURROGATE_PACK_HACCP_DISCLAIMER);
        assert_oem_clean("archetype_id", &report.archetype_id).expect("Law V-L16 clean");

        // >= 30,000 ppm (>= 3.0 percentage points) edible cook_yield_ppm gain vs naive dry roast.
        assert!(
            report.yield_gain_ppm >= 30_000,
            "{}: expected >= 30_000 ppm gain, got {}",
            spec.archetype_id,
            report.yield_gain_ppm
        );
        assert!(
            report.cvar_yield_gain_ppm >= 25_000,
            "{}: expected strong CVaR tail yield lift, got {}",
            spec.archetype_id,
            report.cvar_yield_gain_ppm
        );
        assert!(report.edible_mass_gain_mg > 0);
        assert!(report.cogs_savings_bps > 0);
        assert!(report.gross_margin_lift_bps > 0);
        assert!(
            report.optimized_edible_cogs_cents_per_kg < report.baseline_edible_cogs_cents_per_kg
        );

        // Hard USDA FSIS Appendix A & Maillard Delta_E constraints across ALL 9 CVaR scenarios.
        assert!(report.optimized_cvar.robust_feasible);
        assert!(report.optimized_cvar.worst_case_lethality_eq_s >= spec.usda_target_dwell_s);
        assert!(report.optimized_cvar.worst_case_maillard_delta_e >= spec.maillard_delta_e_min);

        // Exact G0 conservation (< 1e-9 ceiling, physically ~1e-15).
        assert!(report.optimized_cvar.max_mass_conservation_rel < 1e-9);
        assert!(report.optimized_cvar.max_energy_conservation_rel < 1e-9);

        let json = report.to_canonical_json();
        assert!(json.contains("\"is_commitment\":false"));
        assert!(json.contains(SURROGATE_PACK_HACCP_DISCLAIMER));
        assert_json_oem_clean("combi_report_json", &json);
    }
    assert_oem_clean("combi_const", COMBI_YIELD_ARCHETYPE_ID).expect("Law V-L16 clean");
}

#[test]
fn walkin_v2_95f_ambient_icebath_avoids_defrost_collisions_and_keeps_box_under_41f() {
    let cfg = WalkInV2Config::summer_95f_commissary();
    let report = optimize_walkin_v2_icebath(&cfg).expect("valid Walk-In v2 config");
    assert!(!report.is_commitment());
    assert_eq!(report.haccp_disclaimer, SURROGATE_PACK_HACCP_DISCLAIMER);

    // 95 F air-cooled ice machine derates harvest by 25-40%.
    assert!(
        report.ice_budget.harvest_drop_fraction >= 0.25
            && report.ice_budget.harvest_drop_fraction <= 0.40,
        "expected 25-40% ice harvest drop at 95 F, got {:.3}",
        report.ice_budget.harvest_drop_fraction
    );

    // Naive 25-pan single-wave load at 95 F with +25% fouling breaches safety & defrost window.
    assert!(!report.naive_eval.cvar_compliant);
    assert!(report.naive_eval.cvar_peak_box_air_decidegf > FDA_BOX_AIR_MAX_DECIDEGF);
    assert!(report.naive_eval.defrost_collisions >= 1);

    // Optimized T-1/T-0 + ice-bath + defrost-cleared plan is CVaR-compliant!
    let (plan, eval) = report
        .optimized
        .as_ref()
        .expect("feasible Walk-In v2 T-1/T-0 + ice-bath schedule must exist");
    assert!(eval.cvar_compliant);
    assert_eq!(eval.defrost_collisions, 0);
    assert!(eval.peak_box_air_decidegf <= FDA_BOX_AIR_MAX_DECIDEGF);
    assert!(eval.cvar_peak_box_air_decidegf <= FDA_BOX_AIR_MAX_DECIDEGF);
    assert!(eval.worst_stage1_min <= FDA_STAGE1_MAX_MIN);
    assert!(eval.worst_stage2_min <= FDA_STAGE2_MAX_MIN);
    assert!(eval.min_frost_ua_factor < 1.0 && eval.min_frost_ua_factor > 0.5);

    // Ice-bath usage strictly respects derated 95 F harvest budget.
    let ice_used_kg = (plan.ice_used_mg as f64) / 1_000_000.0;
    assert!(ice_used_kg <= report.ice_budget.usable_bath_ice_kg + 1e-6);

    let json = report.to_canonical_json();
    assert!(json.contains("\"is_commitment\":false"));
    assert!(json.contains("\"opt_defrost_collisions\":0"));
    assert_json_oem_clean("walkin_v2_json", &json);
}

#[test]
fn walkin_v2_planted_negative_infeasible_ice_harvest_budget_refused_cleanly() {
    let mut cfg = WalkInV2Config::summer_95f_commissary();
    // Undersized 120 lb/day ice machine at 95 F cannot supply a forced 45 F pre-chill on 25 pans.
    cfg.ice_machine.rated_harvest_lb_per_day = 120.0;
    cfg.min_required_ice_drop_decidegf = 450;
    let budget = ice_machine_derated_harvest_kg(&cfg.ice_machine, 95.0, 68.0).expect("valid");
    assert!(budget.usable_bath_ice_kg < 30.0);

    let report = optimize_walkin_v2_icebath(&cfg).expect("structured infeasibility report");
    assert!(report.optimized.is_none());
    let reason = report
        .infeasibility_reason
        .as_deref()
        .expect("explicit infeasibility diagnostic");
    assert!(reason.contains("infeasible ice-bath budget"));
}

#[test]
fn qsr_whatif_quantized_pack_speed_mape_law_vl16_wire_roundtrip_and_out_of_hull_escalate() {
    let merkle_root = [0x5Au8; 32];
    let win = "2026-11-23T00:00:00Z";
    let exp = "2026-12-23T00:00:00Z";
    let pack = compile_qsr_whatif_pack(
        QSR_WHATIF_ARCHETYPE_ID,
        merkle_root,
        win,
        exp,
        160,
        100_000,
        73_001,
    )
    .expect("compile QSR what-if pack");
    assert!(pack.verify_integrity());
    assert!(!pack.band.unbounded);

    // 1. Canonical JSON + FSSURPK\0 binary round-trip + Law V-L16 zero-OEM-brand audit.
    let json = pack.to_canonical_json().expect("encode json");
    assert!(json.contains(SURROGATE_PACK_HACCP_DISCLAIMER));
    assert_json_oem_clean("qsr_pack_json", &json);
    assert_oem_clean("qsr_archetype", &pack.header.archetype_id).expect("Law V-L16 archetype");
    let from_json = FldtSurrogatePackV1::from_canonical_json(&json).expect("decode json");
    assert_eq!(from_json.digest, pack.digest);

    let bin = pack.to_binary().expect("encode binary");
    assert!(bin.starts_with(b"FSSURPK\0"));
    let from_bin = FldtSurrogatePackV1::from_binary(&bin).expect("decode binary");
    assert_eq!(from_bin.digest, pack.digest);

    // 2. Held-out lunch-rush surge MAPE <= 15% AND strictly beats static M1 null baseline.
    let surge_queries = [
        QsrRushQuery {
            rush_orders_per_hr: 135,
            frozen_fry_load_pct: 85,
            ambient_temp_decidegf: 940,
            uhc_hold_rh_pct: 72,
            conveyor_cut_box_dwell_s: 90,
        },
        QsrRushQuery {
            rush_orders_per_hr: 145,
            frozen_fry_load_pct: 90,
            ambient_temp_decidegf: 980,
            uhc_hold_rh_pct: 78,
            conveyor_cut_box_dwell_s: 105,
        },
        QsrRushQuery {
            rush_orders_per_hr: 115,
            frozen_fry_load_pct: 78,
            ambient_temp_decidegf: 890,
            uhc_hold_rh_pct: 60,
            conveyor_cut_box_dwell_s: 75,
        },
        QsrRushQuery {
            rush_orders_per_hr: 150,
            frozen_fry_load_pct: 80,
            ambient_temp_decidegf: 960,
            uhc_hold_rh_pct: 35,
            conveyor_cut_box_dwell_s: 110,
        },
        QsrRushQuery {
            rush_orders_per_hr: 95,
            frozen_fry_load_pct: 65,
            ambient_temp_decidegf: 840,
            uhc_hold_rh_pct: 50,
            conveyor_cut_box_dwell_s: 55,
        },
        QsrRushQuery {
            rush_orders_per_hr: 140,
            frozen_fry_load_pct: 95,
            ambient_temp_decidegf: 1_000,
            uhc_hold_rh_pct: 82,
            conveyor_cut_box_dwell_s: 95,
        },
        QsrRushQuery {
            rush_orders_per_hr: 35,
            frozen_fry_load_pct: 20,
            ambient_temp_decidegf: 710,
            uhc_hold_rh_pct: 28,
            conveyor_cut_box_dwell_s: 25,
        },
        QsrRushQuery {
            rush_orders_per_hr: 128,
            frozen_fry_load_pct: 70,
            ambient_temp_decidegf: 920,
            uhc_hold_rh_pct: 68,
            conveyor_cut_box_dwell_s: 85,
        },
    ];
    let tolerances = [25_i64, 25, 30, 12, 18, 18];
    let bench = benchmark_qsr_pack_mape(&from_bin, &surge_queries, &tolerances, Some(win))
        .expect("benchmark QSR surge MAPE");
    assert!(
        bench.surrogate_mape_pct <= 15.0,
        "QSR pack MAPE {:.2}% exceeded 15% limit",
        bench.surrogate_mape_pct
    );
    assert!(
        bench.surrogate_mape_pct * 3.0 < bench.static_null_mape_pct,
        "surrogate MAPE {:.2}% must decisively beat static M1 null {:.2}%",
        bench.surrogate_mape_pct,
        bench.static_null_mape_pct
    );

    // 3. Single projection check: explicit `is_commitment() == false`, disclaimer, separated cut/box dwell.
    let proj = evaluate_qsr_whatif(&from_bin, surge_queries[0], &tolerances, Some(win))
        .expect("query ok")
        .expect("inside hull & tolerance");
    assert!(!proj.is_commitment());
    assert_eq!(proj.haccp_disclaimer, SURROGATE_PACK_HACCP_DISCLAIMER);
    assert_eq!(
        proj.conveyor_oven_residence_s + proj.conveyor_cut_box_dwell_s,
        proj.conveyor_oven_to_ready_s
    );
    assert!(proj.uhc_sog_out_min < proj.uhc_drop_135f_min); // High 72% RH sogs crust before 135F drop!
    let proj_json = proj.to_canonical_json();
    assert!(proj_json.contains("\"is_commitment\":false"));
    assert!(proj_json.contains(SURROGATE_PACK_HACCP_DISCLAIMER));

    // 4. Performance gate: 1,000 pure-i128 queries complete strictly in < 50 ms!
    let t0 = Instant::now();
    let mut checksum: i64 = 0;
    for i in 0..1_000_usize {
        let q = surge_queries[i % surge_queries.len()];
        let p = evaluate_qsr_whatif(&from_bin, q, &tolerances, Some(win))
            .expect("ok")
            .expect("certified");
        checksum = checksum.wrapping_add(p.fryer_recovery_s + p.conveyor_oven_to_ready_s);
    }
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(checksum > 0);
    assert!(
        elapsed_ms < 50,
        "1,000 QSR quantized queries took {elapsed_ms} ms (must be < 50 ms)"
    );

    // 5. Planted negative: out-of-hull query (`155 + 98 = 253 > 245`) MUST fail closed to Escalate!
    let out_of_hull = QsrRushQuery {
        rush_orders_per_hr: 155,
        frozen_fry_load_pct: 98,
        ambient_temp_decidegf: 950,
        uhc_hold_rh_pct: 60,
        conveyor_cut_box_dwell_s: 60,
    };
    let esc = evaluate_qsr_whatif(&from_bin, out_of_hull, &tolerances, Some(win))
        .expect("query succeeds structurally");
    assert!(
        esc.is_err(),
        "out-of-hull query violating convex half-space MUST escalate"
    );

    // 6. Planted negative: OEM brand in archetype_id refused by Law V-L16.
    let oem_err = compile_qsr_whatif_pack(
        concat!("ARCH-FRY", "MAS", "TER-LINE"),
        merkle_root,
        win,
        exp,
        32,
        100_000,
        99,
    );
    assert!(matches!(oem_err, Err(QuantizedError::OemBrandLeak { .. })));
}
