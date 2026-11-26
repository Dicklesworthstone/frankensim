//! Integration tests for KM7.4 (`frankensim-kdt-root-pgmp3.8.4`):
//! 1. 15-Minute Peak-kW Demand-Charge Shaver (36 kW 180 F booster + defrost + NEC 210.20 3-phase),
//! 2. Illuminated Immovable-Hood Layout Atlas (`fs_archive::MapElites`) with hard code-feasibility gate,
//! 3. Physics-Backed 4-Way CapEx (`$0/$20K/$35K/$58K`) & Consultant Spec Auditor (`fs_robust`),
//! 4. Law V-L16 OEM gate & CLI `frankensim kitchen-capex` end-to-end tests.
//!
//! Runs after applying `/tmp/km6_1b_fs_system_lib_origin_main.patch` and
//! `/tmp/km7_4_fs_cli_wiring.patch` in central verification.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::kitchen_capex_demand::{
    CandidateLayout, CapexAuditConfig, DESIGN_SCREEN_DISCLAIMER, DemandShaverConfig, FixtureRole,
    ImmovableKitchenEnvelope, LayoutCodeViolationKind, LayoutFixture, NSF3_SANITIZE_FLOOR_C,
    Rect2dM, audit_four_way_capex, capex_audit_to_canonical_json, check_layout_code_feasibility,
    demand_shaver_to_canonical_json, find_oem_brand_leak, illuminate_immovable_hood_atlas,
    layout_atlas_to_canonical_json, optimize_peak_demand_shaver,
    single_phase_vs_three_phase_nec_error,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("fs_cli_km7_4_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn demand_shaver_reduces_15min_peak_kw_over_15pct_with_zero_trips_and_180f_booster() {
    // Verify exact FLDT single-phase vs 3-phase NEC 210.20 bug (-42.265%)
    let err_frac = single_phase_vs_three_phase_nec_error(208.0, 400.0);
    assert!(
        (err_frac - (-0.422_649_73)).abs() < 1.0e-5,
        "expected -42.265% single-phase NEC error, got {err_frac}"
    );

    let cfg = DemandShaverConfig::canonical_commercial_morning();
    let report = optimize_peak_demand_shaver(&cfg).expect("optimize morning peak demand");

    assert!(
        report.optimized.feasible,
        "optimized schedule must satisfy all thermal, sanitize, and NEC 210.20 constraints"
    );
    assert_eq!(report.optimized.breaker_trip_count, 0);
    assert_eq!(report.optimized.nec_warning_minutes, 0);
    assert!(
        report.optimized.sanitize_floor_met
            && report.optimized.min_wash_booster_temp_c >= NSF3_SANITIZE_FLOOR_C - 0.05,
        "180 F NSF-3 sanitize floor breached: {:.2} C",
        report.optimized.min_wash_booster_temp_c
    );
    assert!(report.optimized.all_cavities_ready_by_t0);
    assert!(
        report.peak_shave_pct >= 15.0,
        "expected >= 15% rolling 15-min peak-kW reduction, got {:.2}% (baseline={:.2} kW -> opt={:.2} kW)",
        report.peak_shave_pct,
        report.baseline.peak_15min_kw,
        report.optimized.peak_15min_kw
    );
    assert!(report.monthly_demand_savings_usd > 200.0);

    let json = demand_shaver_to_canonical_json(&report).expect("serialize demand report");
    assert!(json.contains(DESIGN_SCREEN_DISCLAIMER));
    assert!(json.contains("\"is_commitment\":false"));
    assert_eq!(find_oem_brand_leak(&json, true), None);
}

#[test]
fn layout_feasibility_gate_rejects_hood_egress_aisle_and_panel_violations() {
    let env = ImmovableKitchenEnvelope::default();

    // 1. Planted negative: Hot grease appliance breaches immovable Type I hood capture overhang
    let bad_hood = CandidateLayout {
        layout_id: "planted-bad-hood".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "fryer-outside-hood".to_string(),
            archetype_id: "NSF-FRYER-TWIN-BATTERY-32IN".to_string(),
            role: FixtureRole::HotGreaseAppliance,
            footprint: Rect2dM::new(5.10, 5.888, 0.30, 1.15), // x_max > 5.40 - 0.152
            door_swing_m: 0.35,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 40.0,
        }],
        cookline_aisle_clear_m: 1.20,
        pivot_step_travel_m_per_order: 2.2,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_hood = check_layout_code_feasibility(&env, &bad_hood);
    assert!(!rep_hood.feasible);
    assert_eq!(rep_hood.disclaimer, DESIGN_SCREEN_DISCLAIMER);
    assert!(
        rep_hood
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::HoodCaptureViolation)
    );

    // 2. Planted negative: Blocked NFPA 101 egress corridor
    let bad_egress = CandidateLayout {
        layout_id: "planted-bad-egress".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "walkin-blocking-exit".to_string(),
            archetype_id: "NSF-WALKIN-COOLER-8X10".to_string(),
            role: FixtureRole::ColdStorage,
            footprint: Rect2dM::new(5.20, 7.00, 4.00, 6.50), // overlaps egress x in [6.15, 7.20]
            door_swing_m: 0.72,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 0.0,
        }],
        cookline_aisle_clear_m: 1.20,
        pivot_step_travel_m_per_order: 2.4,
        t1_cold_footprint_m2: 4.5,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_egress = check_layout_code_feasibility(&env, &bad_egress);
    assert!(!rep_egress.feasible);
    assert!(
        rep_egress
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::BlockedEgressPath)
    );

    // 3. Planted negative: Narrow aisle below 20.5"x26" speed-rack clearance
    let bad_aisle = CandidateLayout {
        layout_id: "planted-narrow-aisle".to_string(),
        fixtures: vec![
            LayoutFixture {
                fixture_id: "range-1".to_string(),
                archetype_id: "NSF-RANGE-6BURNER-36IN".to_string(),
                role: FixtureRole::HotGreaseAppliance,
                footprint: Rect2dM::new(0.60, 1.514, 0.30, 1.164),
                door_swing_m: 0.45,
                capex_usd: 0.0,
                throughput_contrib_ord_hr: 40.0,
            },
            LayoutFixture {
                fixture_id: "makeline-too-close".to_string(),
                archetype_id: "NSF-SANDWICH-PREP-TABLE-60IN".to_string(),
                role: FixtureRole::PrepOrMakeline,
                footprint: Rect2dM::new(0.60, 2.124, 1.88, 2.744), // only 0.716 m clear
                door_swing_m: 0.40,
                capex_usd: 0.0,
                throughput_contrib_ord_hr: 20.0,
            },
        ],
        cookline_aisle_clear_m: 0.716,
        pivot_step_travel_m_per_order: 1.6,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_aisle = check_layout_code_feasibility(&env, &bad_aisle);
    assert!(!rep_aisle.feasible);
    assert!(
        rep_aisle
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::InsufficientSpeedRackAisle)
    );

    // 4. Planted negative: NEC 110.26 electrical panel working space obstruction
    let bad_panel = CandidateLayout {
        layout_id: "planted-panel-blocked".to_string(),
        fixtures: vec![LayoutFixture {
            fixture_id: "rack-blocking-panel".to_string(),
            archetype_id: "NSF-SPEED-RACK-20PAN".to_string(),
            role: FixtureRole::SpeedRackBay,
            footprint: Rect2dM::new(6.40, 6.92, 0.40, 1.06),
            door_swing_m: 0.0,
            capex_usd: 0.0,
            throughput_contrib_ord_hr: 0.0,
        }],
        cookline_aisle_clear_m: 1.25,
        pivot_step_travel_m_per_order: 2.0,
        t1_cold_footprint_m2: 6.0,
        capex_usd: 0.0,
        peak_throughput_ord_hr: 100.0,
        genotype: vec![0.0],
    };
    let rep_panel = check_layout_code_feasibility(&env, &bad_panel);
    assert!(!rep_panel.feasible);
    assert!(
        rep_panel
            .violations
            .iter()
            .any(|v| v.kind == LayoutCodeViolationKind::NecPanelClearanceBlocked)
    );
}

#[test]
fn map_elites_atlas_rejects_all_infeasible_and_illuminates_at_least_12_cells() {
    let env = ImmovableKitchenEnvelope::default();
    let atlas = illuminate_immovable_hood_atlas(&env, 240, 74_202_611)
        .expect("illuminate 4D immovable-hood layout atlas");

    assert_eq!(atlas.disclaimer, DESIGN_SCREEN_DISCLAIMER);
    assert_eq!(
        atlas.accepted_infeasible, 0,
        "100% of code-infeasible layouts must be rejected"
    );
    assert!(
        atlas.rejected_infeasible >= 40,
        "expected planted infeasible mutations to be caught and counted"
    );
    assert!(
        atlas.illuminated_cells >= 12,
        "expected >= 12 illuminated 4D cells, got {}",
        atlas.illuminated_cells
    );
    assert!(atlas.qd_score > 0.0);
    assert!(
        atlas
            .cells
            .iter()
            .all(|c| c.cvar_margin_fitness.is_finite() && c.cvar_margin_fitness >= 0.0)
    );

    let json = layout_atlas_to_canonical_json(&atlas).expect("serialize atlas JSON");
    assert!(json.contains(DESIGN_SCREEN_DISCLAIMER));
    assert_eq!(find_oem_brand_leak(&json, true), None);
}

#[test]
fn four_way_capex_auditor_is_deterministic_cvar_colored_and_law_v_l16_clean() {
    let cfg = CapexAuditConfig::canonical_four_way(74_909_101);
    let r1 = audit_four_way_capex(&cfg).expect("run 4-way CapEx audit #1");
    let r2 = audit_four_way_capex(&cfg).expect("run 4-way CapEx audit #2");

    assert_eq!(
        r1, r2,
        "4-way CapEx audit must be bit-for-bit deterministic"
    );
    assert_eq!(r1.scenarios.len(), 4);
    assert_eq!(r1.disclaimer, DESIGN_SCREEN_DISCLAIMER);
    assert!(r1.headline_color.starts_with("Estimated("));
    assert!((0.0..=1.0).contains(&r1.ranking_flip_probability));
    assert!(
        r1.ranking_flip_probability > 0.25,
        "expected consultant $58K spend to exhibit high ranking_flip_probability vs $0-$20K, got {:.3}",
        r1.ranking_flip_probability
    );
    assert!(r1.consultant_indistinguishable_from_low_capex);

    // $0 option must have 0.0 payback months; financed options must have CVaR payback >= mean payback
    assert_eq!(r1.scenarios[0].cvar_payback_months, 0.0);
    for s in &r1.scenarios[1..] {
        assert!(
            s.cvar_payback_months + 1.0e-9 >= s.mean_payback_months,
            "{}: CVaR payback {:.2} < mean {:.2}",
            s.scenario_id,
            s.cvar_payback_months,
            s.mean_payback_months
        );
        assert!(s.worst_case_dock_out_lateness_min + 1.0e-9 >= s.cvar_dock_out_lateness_min);
    }

    let json = capex_audit_to_canonical_json(&r1).expect("serialize CapEx JSON");
    assert!(json.contains(DESIGN_SCREEN_DISCLAIMER));
    assert!(json.contains("\"ranking_flip_probability\""));
    // Verify PreOperationalDesignScreen does NOT trigger false-positive OEM leak on substring
    assert_eq!(find_oem_brand_leak(DESIGN_SCREEN_DISCLAIMER, false), None);
    assert_eq!(find_oem_brand_leak(&json, true), None);

    // Planted negative: dynamically constructed OEM token must be refused fail-closed
    let oem_tok: String = [104_u8, 111, 98, 97, 114, 116]
        .into_iter()
        .map(char::from)
        .collect();
    assert!(find_oem_brand_leak(&format!("Commercial {oem_tok} mixer"), false).is_some());
}

#[test]
fn cli_kitchen_capex_subcommands_and_oem_refusal_end_to_end() {
    let dir = temp_test_dir("cli_e2e");

    // 1. demand-shave CLI
    let demand_req = dir.join("demand_req.json");
    let demand_out = dir.join("demand_out");
    fs::write(
        &demand_req,
        r#"{"archetype_id":"ARCH-KITCHEN-MORNING-DEMAND-V1","phases":3,"demand_tariff_usd_per_kw_mo":22.5}"#,
    )
    .expect("write demand req");
    let res_d = fs_cli::run([
        "--json".to_string(),
        "kitchen-capex".to_string(),
        "demand-shave".to_string(),
        demand_req.to_string_lossy().into_owned(),
        demand_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_d.exit_code, 0, "stderr={}", res_d.stderr);
    assert!(res_d.stdout.contains(DESIGN_SCREEN_DISCLAIMER));
    assert!(demand_out.join("demand_shaver_report.json").is_file());

    // 2. layout-atlas CLI
    let atlas_req = dir.join("atlas_req.json");
    let atlas_out = dir.join("atlas_out");
    fs::write(
        &atlas_req,
        r#"{"archetype_id":"ARCH-KITCHEN-FAST-CASUAL-1100","n_candidates":220,"seed":74202611}"#,
    )
    .expect("write atlas req");
    let res_a = fs_cli::run([
        "--json".to_string(),
        "kitchen-capex".to_string(),
        "layout-atlas".to_string(),
        atlas_req.to_string_lossy().into_owned(),
        atlas_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_a.exit_code, 0, "stderr={}", res_a.stderr);
    assert!(res_a.stdout.contains("\"accepted_infeasible\":0"));
    assert!(atlas_out.join("layout_atlas_report.json").is_file());

    // 3. capex-audit CLI
    let capex_req = dir.join("capex_req.json");
    let capex_out = dir.join("capex_out");
    fs::write(
        &capex_req,
        r#"{"archetype_id":"ARCH-KITCHEN-CAPEX-AUDIT-V1","n_draws":256,"cvar_alpha":0.9,"seed":74909101}"#,
    )
    .expect("write capex req");
    let res_c = fs_cli::run([
        "--json".to_string(),
        "kitchen-capex".to_string(),
        "capex-audit".to_string(),
        capex_req.to_string_lossy().into_owned(),
        capex_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_c.exit_code, 0, "stderr={}", res_c.stderr);
    assert!(res_c.stdout.contains("\"ranking_flip_probability\""));
    assert!(capex_out.join("capex_audit_report.json").is_file());

    // 4. Planted negative: OEM brand token refused at CLI boundary
    let oem_tok: String = [114_u8, 97, 116, 105, 111, 110, 97, 108]
        .into_iter()
        .map(char::from)
        .collect();
    let bad_req = dir.join("bad_oem.json");
    fs::write(
        &bad_req,
        format!(
            "{{\"archetype_id\":\"ARCH-{}-COMBI-10\"}}",
            oem_tok.to_ascii_uppercase()
        ),
    )
    .expect("write bad oem req");
    let res_bad = fs_cli::run([
        "--json".to_string(),
        "kitchen-capex".to_string(),
        "capex-audit".to_string(),
        bad_req.to_string_lossy().into_owned(),
        capex_out.to_string_lossy().into_owned(),
    ]);
    assert_ne!(res_bad.exit_code, 0);
    assert!(
        res_bad
            .stderr
            .contains("cli-kitchen-capex-law-v-l16-oem-leak")
    );
}
