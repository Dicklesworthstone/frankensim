//! End-to-End Physics-Coupled Multi-Epoch Commercial Kitchen Exemplar Scenario
//! Verification Suite (`KM10.8` / `frankensim-kdt-root-pgmp3.11.8`).
//!
//! Verifies:
//! 1. All 20 on-disk bundle files under `scenarios/kitchen_exemplars/*/`
//!    (`scenario.json`, `studio_replay.v2.json`, `studio_replay.v2.fskr2`,
//!    `diagnostics.json`): `FSKR2\0\0\0` framing, Law V-L16 zero-OEM-brand,
//!    zero-PII/zero-video-bytes, 100% 1-to-1 fixture ID alignment against all 5
//!    built `assets/kitchens/exemplars/*/*.scene3d.v1.json` manifests, and 100%
//!    29-bone alignment against `assets/kitchens/staff/staff_rig_manifest.json`.
//! 2. Live execution of ALL FIVE multi-epoch cooking & rush-service scenarios
//!    through `fs_cli::kitchen_exemplar_runner` PLUS live Wave-2 physics owners
//!    (`fs-multiphase`, `fs-porous`, `fs-em::induction_component`,
//!    `fs-solid::cutting`), proving exact `G0` conservation `< 1e-11` and hard
//!    zero-collision `< 1.0 mm` / `joint_rom_violations == 0` /
//!    `max_stance_foot_skate_mm < 5.0`.
//! 3. All three mandatory cross-domain causal falsifiers (narrow mall aisle,
//!    fine-dining gas -> induction swap, commissary 25-pan Walk-In Stage-1 BTU
//!    Wall vs T-1/T-0 blast-chiller mitigation).
//!
//! Authority boundary: `PreOperationalDesignScreen / NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_cli::kitchen_exemplar_runner::{
    EXEMPLAR_AUTHORITY_BOUNDARY, ExemplarScenarioId, MAX_G0_CONSERVATION_DEFECT,
    MAX_PENETRATION_MM, MAX_STANCE_FOOT_SKATE_MM, run_causal_falsifier_commissary_walkin_btu_wall,
    run_causal_falsifier_fine_dining_gas_vs_induction, run_causal_falsifier_mall_narrow_aisle,
    run_exemplar_scenario, verify_on_disk_scenario_bundle,
};
use fs_em::induction_component::{
    CookwareBaseSpec, InductionCoilComponent, InductionCoilConfig, InductionCoilState,
    InductionDiagnosticStatus,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_multiphase::{
    MultiphaseVesselComponent, MultiphaseVesselConfig, PROBE_FOND_ADHERED_KG, PROBE_T_LIQ_K,
    PROBE_X_ETOH, VAPOR_STREAM_WIDTH, VesselInitialStateV1,
};
use fs_porous::solver1d::{STANDARD_ATMOSPHERE_PA, saturation_vapor_pressure_water_pa};
use fs_porous::{
    BoundaryCondition1d, FaceFluxMode, Geometry1d, GordonTaylorCard, PorousMaterialSpec,
    PorousSolver1d, StepConfig1d, crust_crispness_margin_k, gordon_taylor_tg_k,
};
use fs_ports::component::{Component, Proposal};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};
use fs_solid::cutting::{
    BladeCuttingComponent, BladeCuttingState, BladeGeometry, ComminutionBatchComponent,
    ComminutionBatchConfig, ComminutionBatchState, CutStepInput, FoodCuttingParams,
    GraterShredderComponent, GraterShredderConfig, GraterShredderState, GraterStepInput,
    RotarySlicerConfig,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed,
            kernel_id: 1088,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn json_obj_field<'a>(val: &'a JsonValue, key: &str) -> &'a JsonValue {
    match val {
        JsonValue::Object(map) => map
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON field {key:?}")),
        other => panic!("expected JSON object for field {key:?}, got {other:?}"),
    }
}

fn json_str<'a>(val: &'a JsonValue, label: &str) -> &'a str {
    match val {
        JsonValue::String(s) => s.as_str(),
        other => panic!("expected JSON string for {label}, got {other:?}"),
    }
}

fn json_array<'a>(val: &'a JsonValue, label: &str) -> &'a [JsonValue] {
    match val {
        JsonValue::Array(items) => items.as_slice(),
        other => panic!("expected JSON array for {label}, got {other:?}"),
    }
}

fn json_f64(val: &JsonValue, label: &str) -> f64 {
    match val {
        JsonValue::Number(x) => *x,
        other => panic!("expected JSON number for {label}, got {other:?}"),
    }
}

// ===========================================================================
// Test 0: Verify All 20 On-Disk Scenario Bundles, Fixture IDs & 29-Bone Rigs
// ===========================================================================

#[test]
fn bundle_artifacts_schema_blake3_fskr2_fixture_and_29bone_alignment() {
    let root = repo_root();
    let staff_raw = fs::read_to_string(
        root.join("assets")
            .join("kitchens")
            .join("staff")
            .join("staff_rig_manifest.json"),
    )
    .expect("read staff_rig_manifest.json");
    let staff_json = parse_canonical_json(&staff_raw).expect("parse staff manifest");
    let expected_bones: Vec<String> = json_array(
        json_obj_field(&staff_json, "required_bone_names"),
        "required_bone_names",
    )
    .iter()
    .map(|v| json_str(v, "bone_name").to_owned())
    .collect();
    assert_eq!(expected_bones.len(), 29, "staff rig must declare 29 bones");

    for id in ExemplarScenarioId::ALL {
        let digest = verify_on_disk_scenario_bundle(&root, id)
            .unwrap_or_else(|e| panic!("{:?} bundle verification failed: {e}", id));
        assert_eq!(digest.len(), 64, "BLAKE3 hex digest must be 64 chars");

        // Load real built `.scene3d.v1.json` exemplar manifest to assert 100% fixture-ID parity.
        let scene_path = root
            .join("assets")
            .join("kitchens")
            .join("exemplars")
            .join(id.exemplar_dir())
            .join(format!("{}.scene3d.v1.json", id.exemplar_dir()));
        let scene_raw = fs::read_to_string(&scene_path)
            .unwrap_or_else(|e| panic!("read {}: {e}", scene_path.display()));
        let scene_json = parse_canonical_json(&scene_raw).expect("parse scene3d manifest");
        let expected_fixtures: BTreeSet<String> =
            json_array(json_obj_field(&scene_json, "fixtures"), "scene.fixtures")
                .iter()
                .map(|f| json_str(json_obj_field(f, "fixture_id"), "fixture_id").to_owned())
                .collect();
        assert!(!expected_fixtures.is_empty());

        let replay_path = root
            .join("scenarios")
            .join("kitchen_exemplars")
            .join(id.scenario_dir())
            .join("studio_replay.v2.json");
        let replay_raw = fs::read_to_string(&replay_path).expect("read studio_replay.v2.json");
        let replay_json = parse_canonical_json(&replay_raw).expect("parse studio_replay.v2.json");

        assert_eq!(
            json_str(json_obj_field(&replay_json, "schema_id"), "schema_id"),
            "fldt.catering.sim_replay.v2"
        );
        assert_eq!(
            json_str(
                json_obj_field(&replay_json, "exemplar_slug"),
                "exemplar_slug"
            ),
            id.studio_slug()
        );
        assert_eq!(
            json_str(
                json_obj_field(&replay_json, "authority_boundary"),
                "authority_boundary"
            ),
            EXEMPLAR_AUTHORITY_BOUNDARY
        );

        let replay_bones: Vec<String> =
            json_array(json_obj_field(&replay_json, "bone_names"), "bone_names")
                .iter()
                .map(|v| json_str(v, "bone").to_owned())
                .collect();
        assert_eq!(
            replay_bones, expected_bones,
            "{:?}: 29-bone manifest mismatch",
            id
        );

        let ca = json_obj_field(&replay_json, "collision_audit");
        assert!(
            json_f64(
                json_obj_field(ca, "max_penetration_mm"),
                "max_penetration_mm"
            ) < MAX_PENETRATION_MM
        );
        assert!(
            json_f64(json_obj_field(ca, "max_foot_skate_mm"), "max_foot_skate_mm")
                < MAX_STANCE_FOOT_SKATE_MM
        );
        assert_eq!(
            json_f64(
                json_obj_field(ca, "rom_violation_count"),
                "rom_violation_count"
            ) as u64,
            0
        );

        let frames = json_array(json_obj_field(&replay_json, "frames"), "frames");
        assert!(
            frames.len() >= 30,
            "{:?} must contain >= 30 replay frames",
            id
        );
        let first = &frames[0];
        let cooks = json_array(json_obj_field(first, "cooks"), "cooks");
        assert_eq!(cooks.len(), id.staff_count());
        let eq_ids: BTreeSet<String> = json_array(json_obj_field(first, "equipment"), "equipment")
            .iter()
            .map(|e| json_str(json_obj_field(e, "fixture_id"), "eq.fixture_id").to_owned())
            .collect();
        assert_eq!(
            eq_ids, expected_fixtures,
            "{:?}: 1-to-1 fixture ID alignment with built 3D exemplar failed",
            id
        );

        let diag_path = root
            .join("scenarios")
            .join("kitchen_exemplars")
            .join(id.scenario_dir())
            .join("diagnostics.json");
        let diag_json =
            parse_canonical_json(&fs::read_to_string(&diag_path).expect("read diagnostics.json"))
                .expect("parse diagnostics.json");
        let g0 = json_obj_field(&diag_json, "g0_conservation");
        assert!(
            json_f64(json_obj_field(g0, "max_mass_defect_rel"), "mass_defect")
                < MAX_G0_CONSERVATION_DEFECT
        );
        assert!(
            json_f64(
                json_obj_field(g0, "max_enthalpy_defect_rel"),
                "enthalpy_defect"
            ) < MAX_G0_CONSERVATION_DEFECT
        );
    }
}

// ===========================================================================
// Tests 1–5: Live End-to-End Multi-Epoch Execution Across All 5 Exemplars
// ===========================================================================

#[test]
fn scenario_1_mall_qsr_lunch_burst_e2e_and_fryer_post_lift_oil_uptake() {
    let out = run_exemplar_scenario(ExemplarScenarioId::MallQsrLunchBurst, None)
        .expect("Scenario 1 mall QSR lunch burst succeeds");
    assert_eq!(out.human_outcome.replay_v2.frames[0].staff_poses.len(), 2);
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .max_penetration_mm
            < MAX_PENETRATION_MM
    );
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .min_fryer_forearm_clearance_mm
            >= 120.0
    );
    assert!(out.max_relative_mass_defect < MAX_G0_CONSERVATION_DEFECT);
    assert!(out.max_relative_energy_defect < MAX_G0_CONSERVATION_DEFECT);

    // Live Wave-2 `fs-porous` frozen fry frying -> post-lift cooling vacuum oil uptake (`KM1.1`).
    with_cx(1081, |cx| {
        let potato = PorousMaterialSpec::potato_fry().expect("potato fry preset");
        let solver = PorousSolver1d::new(
            Geometry1d::Slab {
                area_m2: 0.0024,
                thickness_m: 0.0045,
            },
            10,
            potato,
            StepConfig1d::default(),
        )
        .expect("fry porous solver");
        let mut state = solver
            .initial_uniform_state(265.15, 0.0)
            .expect("frozen fry initial state");

        let bc_submerged = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 480.0,
                t_ambient_k: 449.85, // 350 F fryer oil
                h_mass_m_s: 0.0,
                p_vapor_ambient_pa: 0.0,
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..90 {
            let (next, rec) = solver
                .advance_step(&state, 2.0, bc_submerged, None, cx)
                .expect("fry step");
            assert!(rec.mass_conservation_defect < MAX_G0_CONSERVATION_DEFECT);
            assert!(rec.enthalpy_conservation_defect < MAX_G0_CONSERVATION_DEFECT);
            state = next;
        }
        let oil_before_lift = state.total_oil_kg();

        // Lift basket to hook rest -> ambient 303 K cooling drives vapor condensation suction!
        let bc_hook_rest = BoundaryCondition1d {
            inner: FaceFluxMode::Insulated,
            outer: FaceFluxMode::Convective {
                h_conv_w_m2_k: 35.0,
                t_ambient_k: 303.15,
                h_mass_m_s: 0.002,
                p_vapor_ambient_pa: 0.50 * saturation_vapor_pressure_water_pa(303.15),
                p_ambient_pa: STANDARD_ATMOSPHERE_PA,
                surface_oil_film: true,
                oil_transfer_conductance_m_per_pa_s: 2.5e-11,
                luikov_mass_transfer: None,
                q_rad_w_m2: 0.0,
            },
        };
        for _ in 0..30 {
            let (next, rec) = solver
                .advance_step(&state, 2.0, bc_hook_rest, None, cx)
                .expect("post-lift cooling step");
            assert!(rec.mass_conservation_defect < MAX_G0_CONSERVATION_DEFECT);
            state = next;
        }
        let oil_after_lift = state.total_oil_kg();
        assert!(
            oil_after_lift > oil_before_lift,
            "Datta post-lift vacuum oil uptake must increase oil mass after lift ({oil_after_lift} vs {oil_before_lift})"
        );
    });
}

#[test]
fn scenario_2_freestanding_qsr_peak_surge_6_cooks_booster_and_frost() {
    let out = run_exemplar_scenario(ExemplarScenarioId::FreestandingQsrPeakSurge, None)
        .expect("Scenario 2 freestanding QSR succeeds");
    assert_eq!(out.human_outcome.replay_v2.frames[0].staff_poses.len(), 6);
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .max_penetration_mm
            < MAX_PENETRATION_MM
    );
    assert_eq!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .rom_violation_count,
        0
    );
    assert!(out.max_relative_mass_defect < MAX_G0_CONSERVATION_DEFECT);
    assert!(
        out.peak_door_infiltration.frost_fusion_power_w > 0.0,
        "sub-freezing walk-in freezer door opening must incur positive evaporator frost fusion load"
    );
    assert!(
        out.peak_15min_demand_kw > 80.0,
        "36 kW booster dish surge must elevate exact 15-min rolling demand above 80 kW (got {:.2} kW)",
        out.peak_15min_demand_kw
    );
}

#[test]
fn scenario_3_fast_casual_prep_to_lunch_cutting_split_and_salmonella() {
    let out = run_exemplar_scenario(ExemplarScenarioId::FastCasualPrepLunch, None)
        .expect("Scenario 3 fast-casual prep-to-lunch succeeds");
    assert_eq!(out.human_outcome.replay_v2.frames[0].staff_poses.len(), 4);
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .max_penetration_mm
            < MAX_PENETRATION_MM
    );
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .min_blade_claw_clearance_mm
            >= 25.0
    );
    assert!(
        out.salmonella_log10_reduction >= 7.0,
        "poultry charbroiler cook must achieve >= 7-log10 USDA Salmonella P_{{T_ref}}^z (got {:.2})",
        out.salmonella_log10_reduction
    );
    assert!(out.maillard_delta_e > 15.0);

    // Live Wave-2 `fs-solid::cutting`: Atkins chef knife + chilled vs warm cheese grater + S-blade salsa PSD!
    let carrot = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 240.0,
        shear_yield_k_pa: 420_000.0,
        youngs_modulus_e_pa: 8.5e6,
        flank_friction_mu: 0.28,
        archard_wear_coeff_inv_pa: 1.4e-13,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_040.0,
        specific_heat_j_kg_k: 3_890.0,
        thermal_conductivity_w_m_k: 0.56,
        water_mass_fraction: 0.883,
        fat_melt_temp_k: 330.0,
    };
    let knife = BladeCuttingComponent::new(
        BladeGeometry {
            half_wedge_angle_rad: 10.0 * PI / 180.0,
            initial_edge_radius_m: 5.0e-6,
            blade_chord_m: 0.005,
            bruising_release_fraction: 0.75,
        },
        carrot.clone(),
    )
    .expect("chef knife");
    let mut kstate = BladeCuttingState::fresh(5.0e-6).expect("knife state");
    let kout = knife
        .execute_cut(
            &mut kstate,
            &CutStepInput {
                cut_width_m: 0.04,
                cut_depth_m: 0.04,
                v_push_m_s: 0.06,
                v_slice_m_s: 0.15,
                food_temp_k: 281.15,
                piece_mass_kg: 0.15,
            },
        )
        .expect("Atkins cut");
    assert!(kout.energy.closure_residual_j() <= MAX_G0_CONSERVATION_DEFECT);

    let gcfg = GraterShredderConfig {
        hole_radius_m: 0.002,
        active_tooth_count: 24,
        tooth_half_wedge_angle_rad: 15.0 * PI / 180.0,
        initial_tooth_radius_m: 25.0e-6,
        tooth_flank_length_m: 0.002,
        shred_length_m: 0.04,
    };
    let mozz = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 18.0,
        shear_yield_k_pa: 18_000.0,
        youngs_modulus_e_pa: 280_000.0,
        flank_friction_mu: 0.55,
        archard_wear_coeff_inv_pa: 1.5e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_080.0,
        specific_heat_j_kg_k: 3_100.0,
        thermal_conductivity_w_m_k: 0.36,
        water_mass_fraction: 0.48,
        fat_melt_temp_k: 302.15,
    };
    let grater = GraterShredderComponent::new(gcfg, mozz).expect("grater");
    let mut gs_cold = GraterShredderState::fresh(gcfg.initial_tooth_radius_m).expect("gs");
    let cold_shred = grater
        .execute_shred(
            &mut gs_cold,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.0,
                food_temp_k: 276.15,
            },
        )
        .expect("cold cheese shred");
    let mut gs_warm = GraterShredderState::fresh(gcfg.initial_tooth_radius_m).expect("gs");
    let warm_shred = grater
        .execute_shred(
            &mut gs_warm,
            &GraterStepInput {
                mass_kg: 0.25,
                feed_velocity_m_s: 0.08,
                tangential_velocity_m_s: 5.0,
                food_temp_k: 298.15,
            },
        )
        .expect("warm cheese shred");
    assert!(!cold_shred.melting_clumping_predicted);
    assert!(warm_shred.melting_clumping_predicted);

    let salsa_proc = ComminutionBatchComponent::new(
        ComminutionBatchConfig {
            bin_diameters_m: vec![0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032],
            selection_rate_ref_inv_s: 0.35,
            selection_ref_diameter_m: 0.016,
            selection_exponent: 1.2,
            breakage_phi: 0.55,
            breakage_gamma: 0.85,
            breakage_beta: 2.6,
            shaft_rpm: 1_725.0,
            shaft_power_w: 1_500.0,
            mechanical_efficiency: 0.78,
            thermal_degradation_limit_k: 313.15,
        },
        carrot,
    )
    .expect("salsa processor");
    let mut pstate =
        ComminutionBatchState::new(vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.5, 0.8], 285.15).expect("ps");
    let pout = salsa_proc.step(&mut pstate, 4.0).expect("salsa pulse");
    assert!(pout.relative_mass_error <= MAX_G0_CONSERVATION_DEFECT);
}

#[test]
fn scenario_4_fine_dining_brigade_deglaze_induction_and_sourdough() {
    let out = run_exemplar_scenario(ExemplarScenarioId::FineDiningBrigadeDinner, None)
        .expect("Scenario 4 fine-dining brigade succeeds");
    assert_eq!(out.human_outcome.replay_v2.frames[0].staff_poses.len(), 5);
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .max_penetration_mm
            < MAX_PENETRATION_MM
    );
    assert!(out.max_relative_mass_defect < MAX_G0_CONSERVATION_DEFECT);

    with_cx(1084, |cx| {
        // 1. Live `fs-multiphase` 120 mL red wine deglaze + fond dissolution + NRTL ethanol volatility!
        let vessel =
            MultiphaseVesselComponent::new(MultiphaseVesselConfig::saucepan_default()).expect("v");
        let mut v_state = vessel
            .initial_state(VesselInitialStateV1::wine_deglaze(
                0.120, 0.125, 0.025, 360.0,
            ))
            .expect("wine deglaze init");
        let mut v_next = v_state.clone();
        let mut v_out = vec![0.0_f64; vessel.layout().output_len()];
        let initial_fond = v_state.m_fond_adhered_kg;
        let zero_pour =
            MultiphaseVesselComponent::liquid_stream_for_pure_species(0, 0.0, 300.0, None);
        let zero_vap = [0.0_f64; VAPOR_STREAM_WIDTH];
        let mut initial_etoh_probe = 0.0_f64;
        for step_idx in 0..24 {
            let inputs = vessel
                .build_inputs(1_600.0, &[-80.0], zero_pour, zero_vap, 55.0, 101_325.0)
                .expect("vessel inputs");
            let prop = vessel
                .propose(&v_state, 5.0, &inputs, &mut v_next, &mut v_out, cx)
                .expect("deglaze step");
            assert!(matches!(prop, Proposal::Step(_)));
            if step_idx == 0 {
                let p0 = &v_out[vessel.layout().output_range(vessel.probes_port())];
                initial_etoh_probe = p0[PROBE_X_ETOH];
            }
            v_state = v_next.clone();
        }
        let final_probes = &v_out[vessel.layout().output_range(vessel.probes_port())];
        assert!(
            final_probes[PROBE_X_ETOH] < initial_etoh_probe,
            "NRTL ethanol must preferentially boil off during wine deglaze simmer ({} vs {})",
            final_probes[PROBE_X_ETOH],
            initial_etoh_probe
        );
        assert!(
            final_probes[PROBE_FOND_ADHERED_KG] < initial_fond,
            "adhered skillet fond must dissolve into pan sauce during deglaze"
        );
        assert!(final_probes[PROBE_T_LIQ_K] > 350.0);

        // 2. Live `fs-em::induction_component`: tri-ply ferromagnetic coupling (84–90%) vs pure Al cutout!
        let triply = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
            CookwareBaseSpec::tri_ply_stainless(0.24),
            4,
        ))
        .expect("triply induction");
        let istate = InductionCoilState::new(298.15);
        let mut inext = istate.clone();
        let mut iout = vec![0.0_f64; 7];
        let iin = [
            240.0, 3_500.0, 26_000.0, 0.004, 385.0, 390.0, 392.0, 388.0, 298.15,
        ];
        let iprop = triply
            .propose(&istate, 0.25, &iin, &mut inext, &mut iout, cx)
            .expect("induction step");
        assert!(matches!(iprop, Proposal::Step(_)));
        assert_eq!(inext.status, InductionDiagnosticStatus::Nominal);
        assert!(
            (0.80..=0.95).contains(&inext.last_coupling_efficiency),
            "commercial tri-ply induction coupling efficiency = {:.3}",
            inext.last_coupling_efficiency
        );

        let pure_al = InductionCoilComponent::new(InductionCoilConfig::commercial_3500w(
            CookwareBaseSpec::pure_aluminum(0.24),
            4,
        ))
        .expect("pure Al induction");
        let al_state = InductionCoilState::new(298.15);
        let mut al_next = al_state.clone();
        let mut al_out = vec![0.0_f64; 7];
        pure_al
            .propose(&al_state, 0.25, &iin, &mut al_next, &mut al_out, cx)
            .expect("pure Al cutout step");
        assert_eq!(
            al_next.status,
            InductionDiagnosticStatus::CutoutLowImpedance
        );
        assert!(al_next.last_pan_power_w <= 1e-9);
    });
}

#[test]
fn scenario_5_commissary_6_cooks_3_speed_racks_slicer_and_carriers() {
    let out = run_exemplar_scenario(ExemplarScenarioId::CommissaryCateringDockout, None)
        .expect("Scenario 5 commissary catering dockout succeeds");
    assert_eq!(out.human_outcome.replay_v2.frames[0].staff_poses.len(), 6);
    assert_eq!(out.human_outcome.replay_v2.frames[0].racks.len(), 3);
    assert!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .max_penetration_mm
            < MAX_PENETRATION_MM
    );
    assert_eq!(
        out.human_outcome
            .replay_v2
            .collision_audit
            .rom_violation_count,
        0
    );
    assert!(out.max_relative_mass_defect < MAX_G0_CONSERVATION_DEFECT);
    assert!(out.peak_15min_demand_kw > 160.0);

    // Live Wave-2 `fs-solid::cutting` rotary slicer monodisperse 2 mm slab audit.
    let roast_beef = FoodCuttingParams {
        fracture_toughness_gc_j_m2: 620.0,
        shear_yield_k_pa: 54_000.0,
        youngs_modulus_e_pa: 480_000.0,
        flank_friction_mu: 0.26,
        archard_wear_coeff_inv_pa: 6.5e-14,
        edge_radius_ref_m: 5.0e-6,
        taylor_quinney_beta: 0.85,
        density_kg_m3: 1_050.0,
        specific_heat_j_kg_k: 3_400.0,
        thermal_conductivity_w_m_k: 0.45,
        water_mass_fraction: 0.65,
        fat_melt_temp_k: 305.15,
    };
    let slicer = BladeCuttingComponent::new(
        BladeGeometry {
            half_wedge_angle_rad: 12.0 * PI / 180.0,
            initial_edge_radius_m: 5.0e-6,
            blade_chord_m: 0.005,
            bruising_release_fraction: 0.6,
        },
        roast_beef,
    )
    .expect("rotary slicer");
    let mut s_state = BladeCuttingState::fresh(5.0e-6).expect("slicer state");
    let slice = slicer
        .execute_rotary_slice(
            &mut s_state,
            &RotarySlicerConfig {
                blade_radius_m: 0.15,
                blade_rpm: 280.0,
                carriage_velocity_m_s: 0.12,
                dial_thickness_m: 0.002,
                product_width_m: 0.12,
                product_height_m: 0.08,
                food_temp_k: 275.15,
            },
        )
        .expect("chilled monodisperse roast beef slice");
    assert!((slice.slab_thickness_m - 0.002).abs() <= 1e-12);
    assert!(!slice.fat_smearing_predicted);
    assert!(slice.cut.energy.closure_residual_j() <= MAX_G0_CONSERVATION_DEFECT);

    // Live `fs-porous` Gordon–Taylor T_g crispness check: vented carrier (low crust moisture) vs sealed carrier (trapped steam)!
    let gt = GordonTaylorCard::starch_crust_default();
    let tg_vented_k = gordon_taylor_tg_k(&gt, 0.08).expect("vented crust Tg");
    let tg_sealed_k = gordon_taylor_tg_k(&gt, 0.24).expect("sealed crust Tg");
    let margin_vented_k = crust_crispness_margin_k(&gt, 0.08, 338.15).expect("vented margin");
    let margin_sealed_k = crust_crispness_margin_k(&gt, 0.24, 338.15).expect("sealed margin");
    assert!(
        tg_vented_k > tg_sealed_k + 20.0 && margin_vented_k > margin_sealed_k + 20.0,
        "vented insulated carrier must maintain >20 K higher crust glass-transition crispness margin than sealed carrier"
    );
}

// ===========================================================================
// Tests 6–8: Three Mandatory Cross-Domain Causal Falsifiers
// ===========================================================================

#[test]
fn causal_falsifier_1_mall_narrow_aisle_yield_dwell_infiltration() {
    let res = run_causal_falsifier_mall_narrow_aisle().expect("falsifier 1 succeeds");
    assert!(res.baseline_max_penetration_mm < MAX_PENETRATION_MM);
    assert!(res.narrowed_max_penetration_mm < MAX_PENETRATION_MM);
    assert!(
        res.narrowed_min_clearance_mm < res.baseline_min_clearance_mm,
        "narrowing 38\" -> 30\" aisle must decrease spatial clearance ({} vs {})",
        res.narrowed_min_clearance_mm,
        res.baseline_min_clearance_mm
    );
    assert!(
        res.narrowed_yield_dwell_s > res.baseline_yield_dwell_s,
        "narrowed aisle must increase cook yield dwell"
    );
    assert!(
        res.narrowed_door_dwell_s > res.baseline_door_dwell_s,
        "narrowed aisle must increase combi/undercounter door-open dwell"
    );
    assert!(
        res.narrowed_infiltration_btu > res.baseline_infiltration_btu,
        "increased door dwell must strictly raise Gosney-Olama infiltration BTU load ({:.2} vs {:.2})",
        res.narrowed_infiltration_btu,
        res.baseline_infiltration_btu
    );
}

#[test]
fn causal_falsifier_2_fine_dining_gas_to_induction_hood_room_wbgt() {
    let res = run_causal_falsifier_fine_dining_gas_vs_induction().expect("falsifier 2 succeeds");
    // G3. Changing the heat source must not change the inlet or add water.
    assert_eq!(
        res.gas_hood.plume.ambient_density_kg_m3,
        res.induction_hood.plume.ambient_density_kg_m3
    );
    let vapor_pa = 0.5 * fs_airflow::wbgt::saturation_vapor_pressure_water_pa(294.15).unwrap();
    for sensor in [&res.gas_wbgt, &res.induction_wbgt] {
        assert!((sensor.ambient_vapor_pressure_pa - vapor_pa).abs() < 1e-9);
    }
    assert!(
        res.induction_hood.plume.mass_flow_kg_s < res.gas_hood.plume.mass_flow_kg_s,
        "induction swap must reduce Heskestad hood plume entrainment ({:.3} vs {:.3} kg/s)",
        res.induction_hood.plume.mass_flow_kg_s,
        res.gas_hood.plume.mass_flow_kg_s
    );
    assert!(
        res.induction_room_heat_load_w < res.gas_room_heat_load_w,
        "induction swap must reduce kitchen room sensible+radiant heat load ({:.1} vs {:.1} W)",
        res.induction_room_heat_load_w,
        res.gas_room_heat_load_w
    );
    assert!(
        res.wbgt_drop_k > 1.0,
        "induction swap must drop cookline indoor WBGT by > 1.0 K (got {:.3} K)",
        res.wbgt_drop_k
    );
}

#[test]
fn causal_falsifier_3_commissary_walkin_btu_wall_vs_blast_chiller_mitigation() {
    let res = run_causal_falsifier_commissary_walkin_btu_wall().expect("falsifier 3 succeeds");
    assert!(
        res.unmitigated_walkin_peak_f > 41.0,
        "unmitigated 25 hot 4\" pans must trigger Walk-In Stage-1 BTU Wall > 41 F (got {:.2} F)",
        res.unmitigated_walkin_peak_f
    );
    assert!(
        res.unmitigated_core_at_2h_f > 70.0,
        "unmitigated deep 4\" pans must breach FDA Stage-1 70 F @ 2h limit (got {:.2} F)",
        res.unmitigated_core_at_2h_f
    );
    assert!(
        res.mitigated_walkin_peak_f < 41.0,
        "T-1/T-0 blast-chiller mitigated run must keep walk-in air < 41 F (got {:.2} F)",
        res.mitigated_walkin_peak_f
    );
    assert!(
        res.mitigated_core_at_2h_f <= 70.0 && res.mitigated_core_at_6h_f <= 41.0,
        "mitigated run must pass FDA 2-stage cooling (2h={:.2} F <= 70, 6h={:.2} F <= 41)",
        res.mitigated_core_at_2h_f,
        res.mitigated_core_at_6h_f
    );
    assert!(res.mitigated_infiltration_kj < res.unmitigated_infiltration_kj);
}
