//! Integration verification suite for Wave-4 KM9.3 (`frankensim-kdt-root-pgmp3.10.5`):
//! 1. `[F]` Refusal-band calibration archive (`KM1.2` porous + `KM3.2` 3D Maxwell cavity).
//! 2. Multi-site altitude & climate portability (Sea-Level 72 F vs Denver 5,280 ft vs Phoenix 115 F)
//!    loaded directly from canonical `data/kitchens/scenarios/portability/*.fsim.json` assemblies.
//! 3. No-Fail Chef Tolerance Band synthesizer (`fs_robust` 95%-CVaR, `>= 95%` blind QMC compliance).
//! 4. Cross-site redacted prior transfer (`>= 30%` Store #2 Day-1-7 cold-start MAE reduction,
//!    strict Law V-L2/V-L14/V-L16 hygiene & planted-negative OEM/PII refusals).
//! 5. Quarantined `HYPOTHESIS` Tail Pilots (`T1` 20-unit used-equipment arbitrage & `T2` 7-DOF
//!    articulated pre-robot task envelope on `fs_mbd::robot_models::kuka_lbr_iiwa7_r800`).
//!
//! Runs cleanly after applying `/tmp/km9_3_fs_cli_wiring.patch` in central RCH verification.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::kitchen_wave4_portability::{
    ArbitrageVerdict, ArchetypePriorRecord, ChefToleranceSpec, HYPOTHESIS_STATUS_TAG,
    RobotStageClassification, build_frontier_refusal_archive, build_redacted_prior_pack,
    default_combi_staging_robot_tasks, default_used_equipment_batch_20,
    evaluate_cross_site_prior_transfer, evaluate_pre_robot_task_envelope, run as run_wave4_cli,
    run_portability_sweep, score_used_equipment_arbitrage_batch, synthesize_chef_tolerance_band,
    water_boiling_point_k,
};
use fs_scenario::kitchen::{KitchenAssembly, assert_wire_oem_clean};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn temp_out_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("fs_cli_km9_3_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn load_portability_assembly(file_name: &str) -> KitchenAssembly {
    let path = repo_root()
        .join("data/kitchens/scenarios/portability")
        .join(file_name);
    let raw = fs::read_to_string(&path).expect("read portability .fsim.json");
    assert_wire_oem_clean(&raw).expect("scenario .fsim.json must be Law V-L16 clean");
    let asm = KitchenAssembly::from_canonical_json(&raw).expect("parse KitchenAssembly");
    asm.validate()
        .expect("KitchenAssembly must validate cleanly");
    asm
}

#[test]
fn frontier_3d_refusal_bands_archive_and_on_disk_receipts_validate() {
    let archive = build_frontier_refusal_archive().expect("build frontier refusal archive");
    assert!((archive.min_porous_aspect_ratio_l_over_h - 4.0).abs() < 1e-12);
    assert!((archive.min_cavity_edge_over_dp - 4.0).abs() < 1e-12);
    assert_eq!(archive.blake3_hex.len(), 64);

    // KM1.2 porous: cube (L/H = 1) escalates, thin slab (L/H = 10) stays 1D.
    assert!(archive.porous_samples[0].escalate_to_3d);
    assert!(!archive.porous_samples[5].escalate_to_3d);
    assert!(archive.porous_samples[0].delta_t_corner_k > 12.0);

    // KM3.2 cavity: L/D_p = 3.07 < 4 triggers >3x focusing spike; L/D_p >= 4 stays 1D.
    assert!(archive.cavity_samples[0].escalate_to_3d);
    assert!(archive.cavity_samples[0].peak_over_1d_ratio > 3.0);
    assert!(!archive.cavity_samples[1].escalate_to_3d);
    assert!(!archive.cavity_samples[2].escalate_to_3d);
    assert!(
        archive
            .cavity_samples
            .iter()
            .all(|s| s.poynting_defect < 1e-6)
    );

    // Verify tracked on-disk JSON & JSONL grade files are present and OEM-clean.
    let grade_json =
        fs::read_to_string(repo_root().join("data/kitchens/grades/frontier_3d_refusal_bands.json"))
            .expect("read frontier_3d_refusal_bands.json");
    let grade_jsonl = fs::read_to_string(
        repo_root().join("data/kitchens/grades/frontier_3d_refusal_bands.jsonl"),
    )
    .expect("read frontier_3d_refusal_bands.jsonl");
    assert_wire_oem_clean(&grade_json).expect("grade json OEM clean");
    for line in grade_jsonl.lines() {
        if !line.trim().is_empty() {
            assert_wire_oem_clean(line).expect("grade jsonl line OEM clean");
        }
    }
    assert_eq!(grade_jsonl.lines().count(), 2);
}

#[test]
fn multi_site_portability_reproduces_denver_altitude_and_phoenix_heat_emergently() {
    let sea_level = load_portability_assembly("sea_level_72f.fsim.json");
    let denver = load_portability_assembly("denver_5280ft.fsim.json");
    let phoenix = load_portability_assembly("phoenix_115f.fsim.json");

    // Verify assemblies share identical equipment and differ strictly in ambient parameters.
    assert_eq!(sea_level.fixtures, denver.fixtures);
    assert_eq!(sea_level.fixtures, phoenix.fixtures);
    assert_eq!(sea_level.hoods, denver.hoods);
    assert_eq!(sea_level.walk_ins, phoenix.walk_ins);

    let (reports, json) = run_portability_sweep(&[sea_level, denver, phoenix])
        .expect("multi-site portability sweep succeeds");
    assert_wire_oem_clean(&json).expect("portability report OEM clean");

    let sl = &reports[0];
    let den = &reports[1];
    let phx = &reports[2];

    // Sea-level baseline boiling point ~100 C, subcritical R-744.
    assert!((sl.boiling_point_c - 100.0).abs() < 0.08);
    assert!(!sl.r744_supercritical_gas_cooler);

    // Denver 5,280 ft: P ~ 83.4 kPa, T_boil ~ 94.6 C, thinner air, longer braise & bigger oven spring.
    assert!((83_000.0..=84_000.0).contains(&den.barometric_pressure_pa));
    assert!((94.3..=94.9).contains(&den.boiling_point_c));
    assert!(den.air_density_kg_m3 < sl.air_density_kg_m3 * 0.85);
    assert!(den.convective_htc_ratio < 0.88);
    assert!(den.braise_time_multiplier > 1.50);
    assert!(den.oven_spring_expansion_ratio > 1.20);

    // Phoenix 115 F: R-744 supercritical (> 30.98 C), COP collapse, ~35-50% ice harvest loss, higher WBGT.
    assert!(phx.r744_supercritical_gas_cooler);
    assert!(phx.r744_gas_cooler_pressure_bar > 100.0);
    assert!(phx.walkin_cop_hfc < sl.walkin_cop_hfc * 0.65);
    assert!(phx.walkin_cop_r744 < sl.walkin_cop_r744 * 0.45);
    assert!((30.0..=55.0).contains(&phx.ice_machine_harvest_loss_pct));
    assert!(phx.kitchen_wbgt_c > sl.kitchen_wbgt_c + 4.0);
    assert!(phx.walkin_door_infiltration_w > sl.walkin_door_infiltration_w * 1.4);

    // Planted-negative out-of-domain barometric pressure refused.
    assert!(water_boiling_point_k(5_000.0).is_err());
}

#[test]
fn chef_tolerance_band_guarantees_95pct_cvar_compliance_under_line_perturbations() {
    let spec = ChefToleranceSpec::default();
    let rep = synthesize_chef_tolerance_band(&spec).expect("chef tolerance band synthesis");

    assert!(rep.feasible_cell_count >= 4);
    assert!(rep.t_set_max_c > rep.t_set_min_c);
    assert!(rep.t_pull_max_min > rep.t_pull_min_min);
    assert!(
        rep.blind_compliance_at_optimum >= 0.95,
        "blind compliance {:.3} fell below 0.95",
        rep.blind_compliance_at_optimum
    );
    assert!(
        rep.blind_min_corner_compliance >= 0.95,
        "worst corner blind compliance {:.3} fell below 0.95",
        rep.blind_min_corner_compliance
    );
    assert!(rep.optimal_cvar_loss.is_finite() && rep.optimal_cvar_loss >= rep.optimal_nominal_loss);
}

#[test]
fn cross_site_redacted_prior_transfer_cuts_cold_start_mae_over_30pct_and_blocks_leaks() {
    let rep = evaluate_cross_site_prior_transfer("ARCH-COMBI-10PAN-ELEC")
        .expect("cross-site prior transfer succeeds");
    assert_eq!(rep.cold_start_daily_mae.len(), 7);
    assert_eq!(rep.warm_start_daily_mae.len(), 7);
    assert!(
        rep.mae_reduction_pct >= 30.0,
        "expected >= 30% cold-start MAE reduction, got {:.2}%",
        rep.mae_reduction_pct
    );
    assert!(rep.warm_start_mean_mae < rep.cold_start_mean_mae);
    assert_wire_oem_clean(&rep.prior_pack.canonical_json).expect("prior pack OEM clean");

    // Planted-negative: non-generic archetype ID refused.
    let bad_arch = build_redacted_prior_pack(vec![ArchetypePriorRecord {
        archetype_id: "CUSTOM-NONSTANDARD-01".to_string(),
        mean: [1.0, 1.0, 1.0, 1.0],
        covariance: [0.05; 16],
        inflation_kappa: 1.5,
        source_days_count: 14,
    }]);
    assert!(bad_arch.is_err());

    // Planted-negative: insufficient variance inflation refused.
    let bad_kappa = build_redacted_prior_pack(vec![ArchetypePriorRecord {
        archetype_id: "ARCH-COMBI-10PAN-ELEC".to_string(),
        mean: [1.0, 1.0, 1.0, 1.0],
        covariance: [0.05; 16],
        inflation_kappa: 0.9,
        source_days_count: 14,
    }]);
    assert!(bad_kappa.is_err());
}

#[test]
fn pilot_t1_used_equipment_arbitrage_scores_20_units_under_hypothesis_quarantine() {
    let twin = load_portability_assembly("sea_level_72f.fsim.json");
    let batch = default_used_equipment_batch_20();
    assert_eq!(batch.len(), 20);

    let rep = score_used_equipment_arbitrage_batch(&twin, &batch)
        .expect("T1 used-equipment batch scoring succeeds");
    assert_eq!(rep.status, HYPOTHESIS_STATUS_TAG);
    assert!(rep.quarantined);
    assert!(!rep.p0_impact);
    assert!((rep.promotion_gates.min_operator_action_rate - 2.0 / 3.0).abs() < 1e-9);
    assert!((rep.promotion_gates.min_field_tech_agreement - 0.70).abs() < 1e-9);
    assert!((rep.promotion_gates.max_kq3_mae - 0.10).abs() < 1e-9);
    assert_eq!(rep.scores.len(), 20);
    assert_wire_oem_clean(&rep.canonical_json).expect("T1 json OEM clean");

    // Verify all 3 economic/physical verdicts appear across the 20-unit secondary market.
    assert!(
        rep.scores
            .iter()
            .any(|s| s.verdict == ArbitrageVerdict::RecommendedBuy)
    );
    assert!(
        rep.scores
            .iter()
            .any(|s| s.verdict == ArbitrageVerdict::ConditionalUtilityUpgrade)
    );
    assert!(
        rep.scores
            .iter()
            .any(|s| s.verdict == ArbitrageVerdict::RejectInfeasible)
    );
    // Verify ranked ascending by CVaR payback.
    for pair in rep.scores.windows(2) {
        assert!(pair[0].cvar95_payback_months <= pair[1].cvar95_payback_months + 1e-12);
    }
}

#[test]
fn pilot_t2_pre_robot_task_envelope_classifies_7dof_stages_under_hypothesis_quarantine() {
    let (base, thermal, doors, stages) = default_combi_staging_robot_tasks();
    let rep = evaluate_pre_robot_task_envelope(base, &thermal, &doors, &stages)
        .expect("T2 7-DOF pre-robot task envelope succeeds");

    assert_eq!(rep.status, HYPOTHESIS_STATUS_TAG);
    assert!(rep.quarantined);
    assert!(!rep.p0_impact);
    assert_eq!(rep.articulated_dof_count, 7);
    assert_eq!(rep.stages.len(), 3);
    assert_wire_oem_clean(&rep.canonical_json).expect("T2 json OEM clean");

    // Stage 1: reachable, torque-safe, thermal/door clear -> KinematicsFeasibleNow.
    assert_eq!(
        rep.stages[0].classification,
        RobotStageClassification::KinematicsFeasibleNow
    );
    assert!(rep.stages[0].reachable);
    assert!(rep.stages[0].max_joint_torque_utilization < 0.80);

    // Stage 2: reachable & torque-safe but hits door-swing corridor -> MinorFixtureRedesign.
    assert_eq!(
        rep.stages[1].classification,
        RobotStageClassification::MinorFixtureRedesign
    );
    assert!(rep.stages[1].reachable);
    assert!(rep.stages[1].door_swing_collision);

    // Stage 3: beyond reach + heavy payload + thermal zone -> PhysicallyBlocked.
    assert_eq!(
        rep.stages[2].classification,
        RobotStageClassification::PhysicallyBlocked
    );
    assert!(!rep.stages[2].reachable);
}

#[test]
fn cli_kitchen_wave4_subcommands_emit_oem_clean_artifacts() {
    let out_dir = temp_out_dir("cli_e2e");
    let scen_dir = repo_root().join("data/kitchens/scenarios/portability");
    let sl_path = scen_dir.join("sea_level_72f.fsim.json");

    let calls: Vec<Vec<OsString>> = vec![
        vec!["refusal-bands".into(), out_dir.as_os_str().to_os_string()],
        vec![
            "portability".into(),
            scen_dir.as_os_str().to_os_string(),
            out_dir.as_os_str().to_os_string(),
        ],
        vec!["chef-band".into(), out_dir.as_os_str().to_os_string()],
        vec!["prior-transfer".into(), out_dir.as_os_str().to_os_string()],
        vec![
            "pilot-t1".into(),
            sl_path.as_os_str().to_os_string(),
            out_dir.as_os_str().to_os_string(),
        ],
        vec!["pilot-t2".into(), out_dir.as_os_str().to_os_string()],
    ];

    for argv in calls {
        let out = run_wave4_cli(&argv, true);
        assert_eq!(
            out.exit_code, 0,
            "subcommand {argv:?} failed: {}",
            out.stderr
        );
        assert_wire_oem_clean(&out.stdout).expect("CLI stdout must be OEM clean");
    }
}
