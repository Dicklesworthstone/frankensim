//! Integration verification suite for Wave-4 KM9.3 (`frankensim-kdt-root-pgmp3.10.5`):
//! 1. `[F]` Refusal bands: the porous edge comes from the 3-D sweep; the cavity edge is not calibrated.
//! 2. Multi-site altitude & climate portability (Sea-Level 72 F vs Denver 5,280 ft vs Phoenix 115 F)
//!    loaded directly from canonical `data/kitchens/scenarios/portability/*.fsim.json` assemblies.
//! 3. Chef tolerance band (`fs_robust` 95%-CVaR): the best setting lies inside the band.
//! 4. Cross-site redacted prior: arithmetic on supplied batches, Law V-L2/V-L14/V-L16 hygiene and
//!    planted-negative refusals. The command refuses: no two real sites exist.
//! 5. Quarantined `HYPOTHESIS` Tail Pilots (`T1` 20-unit used-equipment arbitrage & `T2` 7-DOF
//!    articulated pre-robot task envelope on `fs_mbd::robot_models::kuka_lbr_iiwa7_r800`).

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use fs_cli::kitchen_wave4_portability::{
    ArbitrageVerdict, ArchetypePriorRecord, CAVITY_NOT_CALIBRATED, ChefToleranceSpec,
    HYPOTHESIS_STATUS_TAG, PorousEdge, RobotStageClassification, TransferBatch,
    build_frontier_refusal_archive, build_redacted_prior_pack, default_combi_staging_robot_tasks,
    default_used_equipment_batch_20, evaluate_cross_site_prior_transfer,
    evaluate_pre_robot_task_envelope, porous_edge, run as run_wave4_cli, run_portability_sweep,
    score_used_equipment_arbitrage_batch, synthesize_chef_tolerance_band, water_boiling_point_k,
};
use fs_porous::AspectRatioDeltaSample;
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
fn porous_edge_is_read_from_the_sweep_and_the_cavity_edge_is_not_calibrated() {
    let archive = build_frontier_refusal_archive().expect("run the 3-D porous sweep");
    let sweep = &archive.porous_sweep;
    assert_eq!(sweep.samples.len(), 6);
    assert_eq!(sweep.cells_per_3d_run, 125);
    assert!(sweep.max_conservation_defect < 1.0e-10);
    for s in &sweep.samples {
        println!(
            "L/H={:.1} dT_core={:+.2} K dT_corner={:+.2} K dE={:+.2} dYield={:+.0} ppm escalate={}",
            s.aspect_ratio_l_over_h,
            s.delta_t_core_k,
            s.delta_t_corner_k,
            s.delta_e_browning,
            s.delta_yield_ppm,
            s.escalate_to_3d
        );
    }
    println!("edge: {}", archive.porous_edge.describe());

    // A cube is not a slab: its 3-D core runs hotter than the 1-D one, a wide slab's hardly does.
    assert!(sweep.samples[0].escalate_to_3d);
    assert!(sweep.samples[0].delta_t_core_k > sweep.samples[5].delta_t_core_k + 5.0);
    // The published edge is what the samples say, not a constant.
    assert_eq!(archive.porous_edge, porous_edge(&sweep.samples));

    assert!(archive.canonical_json.contains(CAVITY_NOT_CALIBRATED));
    assert_eq!(archive.receipts_jsonl.lines().count(), 2);
    for text in [&archive.canonical_json, &archive.receipts_jsonl] {
        assert_wire_oem_clean(text.lines().next().expect("one line")).expect("OEM clean");
        assert!(!text.contains("refusal-band-calibrated"), "{text}");
        assert!(!text.contains("verdict"), "{text}");
    }
}

#[test]
fn an_edge_needs_every_wider_ratio_inside() {
    let sample = |ratio: f64, escalate_to_3d: bool| AspectRatioDeltaSample {
        aspect_ratio_l_over_h: ratio,
        delta_t_core_k: 0.0,
        delta_t_corner_k: 0.0,
        delta_e_browning: 0.0,
        delta_yield_ppm: 0.0,
        max_curling_curvature_1_per_m: 0.0,
        max_tip_lift_mm: 0.0,
        max_conservation_defect: 0.0,
        escalate_to_3d,
    };
    // Ratio 2 happens to stay inside, but ratio 3 does not: the edge is at 5.
    let mixed = [
        sample(5.0, false),
        sample(1.0, true),
        sample(2.0, false),
        sample(3.0, true),
    ];
    assert_eq!(
        porous_edge(&mixed),
        PorousEdge::Bracketed {
            last_outside: Some(3.0),
            first_inside: 5.0
        }
    );
    assert_eq!(
        porous_edge(&[sample(1.0, false), sample(8.0, true)]),
        PorousEdge::NotCalibrated
    );
    assert_eq!(porous_edge(&[]), PorousEdge::NotCalibrated);
    assert!(
        PorousEdge::NotCalibrated
            .describe()
            .starts_with("not calibrated")
    );
}

#[test]
fn typed_refusal_band_grades_are_withdrawn_byte_for_byte() {
    let kitchens = repo_root().join("data/kitchens");
    for (name, bytes) in [
        ("frontier_3d_refusal_bands.json", 5_054),
        ("frontier_3d_refusal_bands.jsonl", 1_439),
    ] {
        assert!(!kitchens.join("grades").join(name).exists(), "{name}");
        let (stem, extension) = name.rsplit_once('.').expect("extension");
        let kept = kitchens
            .join("withdrawn/grades")
            .join(format!("{stem}.withdrawn.{extension}"));
        assert_eq!(fs::read(&kept).expect("withdrawn copy").len(), bytes);
    }
    let readme = fs::read_to_string(kitchens.join("withdrawn/README.md")).expect("README");
    assert!(readme.contains("`grades/frontier_3d_refusal_bands.json`"));
    assert!(readme.contains("`grades/frontier_3d_refusal_bands.jsonl`"));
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
fn best_setting_lies_inside_the_band_for_ten_specifications() {
    let base = ChefToleranceSpec::default();
    let specs = [
        ("default", base),
        (
            "steady oven",
            ChefToleranceSpec {
                oven_droop_f: 5.0,
                ..base
            },
        ),
        (
            "drooping oven",
            ChefToleranceSpec {
                oven_droop_f: 25.0,
                ..base
            },
        ),
        (
            "exact timing",
            ChefToleranceSpec {
                pull_jitter_min: 0.5,
                ..base
            },
        ),
        (
            "loose timing",
            ChefToleranceSpec {
                pull_jitter_min: 3.0,
                ..base
            },
        ),
        (
            "even load",
            ChefToleranceSpec {
                batch_weight_variance_frac: 0.02,
                ..base
            },
        ),
        (
            "uneven load",
            ChefToleranceSpec {
                batch_weight_variance_frac: 0.25,
                ..base
            },
        ),
        (
            "darker crust",
            ChefToleranceSpec {
                min_maillard_delta_e: 24.0,
                max_maillard_delta_e: 52.0,
                ..base
            },
        ),
        (
            "juicier",
            ChefToleranceSpec {
                min_cook_yield: 0.84,
                ..base
            },
        ),
        (
            "no such cook",
            ChefToleranceSpec {
                min_cook_yield: 0.995,
                ..base
            },
        ),
    ];
    let mut bands = 0;
    let mut refusals = 0;
    for (name, spec) in specs {
        match synthesize_chef_tolerance_band(&spec) {
            Ok(rep) => {
                bands += 1;
                println!(
                    "{name}: band {}-{} C {}-{} min, best {} C {} min, grid best {} C {} min, fresh draws {:.3}",
                    rep.t_set_min_c,
                    rep.t_set_max_c,
                    rep.t_pull_min_min,
                    rep.t_pull_max_min,
                    rep.optimal_t_set_c,
                    rep.optimal_t_pull_min,
                    rep.grid_optimal_t_set_c,
                    rep.grid_optimal_t_pull_min,
                    rep.fresh_draw_compliance_at_optimum
                );
                assert!(
                    (rep.t_set_min_c..=rep.t_set_max_c).contains(&rep.optimal_t_set_c),
                    "{name}: {rep:?}"
                );
                assert!(
                    (rep.t_pull_min_min..=rep.t_pull_max_min).contains(&rep.optimal_t_pull_min),
                    "{name}: {rep:?}"
                );
                assert!(rep.optimal_cvar_loss >= rep.optimal_nominal_loss, "{name}");
            }
            Err(reason) => {
                refusals += 1;
                println!("{name}: {reason}");
                assert!(reason.starts_with("no tolerance band"), "{name}: {reason}");
            }
        }
    }
    assert!(bands >= 5, "only {bands} specifications gave a band");
    assert!(refusals >= 1, "the impossible yield must be refused");
}

#[test]
fn default_chef_band_tolerates_draws_it_was_not_chosen_on() {
    let rep = synthesize_chef_tolerance_band(&ChefToleranceSpec::default()).expect("band");
    assert!(rep.feasible_cell_count >= 4);
    assert!(rep.t_set_max_c > rep.t_set_min_c);
    assert!(rep.t_pull_max_min > rep.t_pull_min_min);
    // Counted with a second program for the same cook: the setting of least loss lies outside the band and is safe too.
    assert_eq!(
        (rep.grid_optimal_t_set_c, rep.grid_optimal_t_pull_min),
        (205.0, 15.0)
    );
    assert_eq!(rep.grid_optimal_cooks_ok, [64, 64]);
    assert!(
        rep.fresh_draw_compliance_at_optimum >= 0.95,
        "compliance at the best setting {:.3} fell below 0.95",
        rep.fresh_draw_compliance_at_optimum
    );
    assert!(
        rep.fresh_draw_min_corner_compliance >= 0.95,
        "worst corner compliance {:.3} fell below 0.95",
        rep.fresh_draw_min_corner_compliance
    );
}

fn radical_inverse(mut index: usize, base: usize) -> f64 {
    let mut scale = 1.0;
    let mut value = 0.0;
    while index > 0 {
        scale /= base as f64;
        value += scale * (index % base) as f64;
        index /= base;
    }
    value
}

/// Batches of an invented linear site, used only to exercise the arithmetic.
fn invented_batches(theta: [f64; 4], first: usize, count: usize) -> Vec<TransferBatch> {
    (first..first + count)
        .map(|k| {
            let factors = [
                0.6 + 0.8 * radical_inverse(k, 2),
                0.5 + 0.9 * radical_inverse(k, 3),
                0.4 + 0.8 * radical_inverse(k, 5),
                0.5 + 0.7 * radical_inverse(k, 7),
            ];
            let observed = factors.iter().zip(theta).map(|(x, t)| x * t).sum();
            TransferBatch { factors, observed }
        })
        .collect()
}

#[test]
fn prior_transfer_arithmetic_helps_a_like_site_hurts_an_unlike_one_and_blocks_leaks() {
    let site_a = [0.84, 0.91, 1.24, 1.12];
    let unlike = [1.16, 1.09, 0.76, 0.88];
    let archetype = "ARCH-COMBI-10PAN-ELEC";
    let calibration = invented_batches(site_a, 3, 56);
    let compare = |theta: [f64; 4]| {
        evaluate_cross_site_prior_transfer(
            archetype,
            0.14,
            14,
            &calibration,
            &invented_batches(theta, 500, 7),
            &invented_batches(theta, 900, 30),
        )
        .expect("prior transfer arithmetic")
    };
    let same = compare(site_a);
    assert_eq!(same.cold_start_daily_mae.len(), 7);
    assert_eq!(same.warm_start_daily_mae.len(), 7);
    assert!(same.warm_start_mean_mae < same.cold_start_mean_mae);
    // The size and even the sign of the gain follow from the sites the caller supplies.
    assert!(compare(unlike).mae_reduction_pct < 0.0);
    assert_wire_oem_clean(&same.prior_pack.canonical_json).expect("prior pack OEM clean");

    let none: [TransferBatch; 0] = [];
    let missing =
        evaluate_cross_site_prior_transfer(archetype, 0.14, 14, &calibration, &none, &calibration)
            .expect_err("a site without batches must be refused");
    assert!(
        missing.contains("site B daily batches are missing"),
        "{missing}"
    );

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
        archetype_id: archetype.to_string(),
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
        println!("command={:?} said={}", argv[0], out.stdout.trim_end());
        assert_claims_no_measurement("stdout", &out.stdout);
    }
    for name in [
        "frontier_3d_refusal_bands.json",
        "frontier_3d_refusal_bands.jsonl",
        "chef_tolerance_band.json",
    ] {
        let text = fs::read_to_string(out_dir.join(name)).expect(name);
        assert_claims_no_measurement(name, &text);
    }
    let bands = fs::read_to_string(out_dir.join("frontier_3d_refusal_bands.json")).expect("bands");
    assert!(bands.contains("not calibrated"), "{bands}");

    // No two real sites exist, so the prior transfer refuses and writes nothing.
    let refused_dir = out_dir.join("transfer");
    let argv: [OsString; 2] = [
        "prior-transfer".into(),
        refused_dir.as_os_str().to_os_string(),
    ];
    let out = run_wave4_cli(&argv, true);
    let said = format!("{}{}", out.stdout, out.stderr);
    assert_eq!(out.exit_code, 4, "{said}");
    assert!(said.contains("two real sites"), "{said}");
    assert!(!refused_dir.exists());
}

/// The output may say "not calibrated", but no word that claims a measurement or a test.
fn assert_claims_no_measurement(what: &str, text: &str) {
    let lower = text.to_ascii_lowercase().replace("not calibrated", "");
    for word in [
        "blind",
        "holdout",
        "held-out",
        "verified",
        "passed",
        "calibrated",
    ] {
        assert!(!lower.contains(word), "{what} says `{word}`: {text}");
    }
}
