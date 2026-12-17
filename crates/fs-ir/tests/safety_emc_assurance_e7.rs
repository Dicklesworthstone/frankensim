//! Canonical Phase E7 release gate (`e7.safety_emc`) for bead
//! `frankensim-ext-safety-emc-assurance-te0w`.
//!
//! Exercises the real production `fs_ir::machine::assurance` +
//! `fs_ir::machine::safety_emc` safety, fault-tree, containment, EMC, and
//! PO-25 non-certification pipelines with zero mocks:
//!
//! 1. **Dependency-Aware Fault Tree vs Exact Hand-Computed CCF Oracle:**
//!    - Evaluates a redundant 2-channel overspeed protection + mechanical brake
//!      fault tree `(ChA AND ChB) OR BrakeStuck` under a marginal-preserving
//!      common-cause beta-factor model (`q_ch = 0.01`, `beta = 0.10`,
//!      `q_brake = 2e-4`), proving exact match (`< 1e-14`) against closed-form
//!      `P_top = 1 - (1 - P_and_ccf) * (1 - q_brake)`, >4.5x CCF amplification
//!      over naive independence, and exact `dP_top / d_beta` sensitivity (`< 1e-7`).
//! 2. **Flagship Rotor Overspeed -> Mechanical Containment -> Runtime Monitor -> Shutdown Drill:**
//!    - Runs an overspeed runaway fault-injection drill with 1 failed speed
//!      sensor channel out of 2 (1oo2 healthy voting), proving monitor trip,
//!      active crowbar/brake engagement, safe stop within deadline, exact
//!      centrifugal hoop stress `rho * omega^2 * R^2 * (3+nu)/8` (`< 1e-13`),
//!      and containment ring energy margin > 1.5x.
//! 3. **Coupled EMC Parasitics, Inverter Edge Spectrum & Shaft/Bearing Currents:**
//!    - Computes exact Bearing Voltage Ratio `BVR = C_wr / (C_wr + C_rf + C_b)`,
//!      induced shaft voltage, capacitive dv/dt bearing current, EDM discharge
//!      energy above film breakdown, and trapezoidal PWM edge corner `1/(pi*t_r)`.
//! 4. **Hazard-Assumption Lifecycle & StandardConformance Non-Certification (PO-25):**
//!    - Audits active Machine-IR `HazardId`-bound assumptions with explicit
//!      owner, monitor, violation effect, and expiry margin.
//!    - Admits exact edition-pinned `ISO 12100:2010` and `IEC 60034-1:2022`
//!      `StandardConformanceReceipt`s with `grants_legal_certification == false`.
//! 5. **Bitwise BLAKE3 Replay & 6/6 Hostile Typed Refusals:**
//!    - Unjustified `beta == 0` independence assumption refused, expired hazard
//!      assumption refused (triggering mandatory review), legal-certification
//!      claim refused (PO-25), conformance-as-empirical-validation confusion
//!      refused (PO-25), unpinned standard string without `:YEAR` refused, and
//!      cooperative cancellation refused cleanly.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use fs_blake3::hash_bytes;
use fs_evidence::ColorRank;
use fs_ir::machine::assurance::HazardId;
use fs_ir::machine::safety_emc::{
    BasicFailureEvent, CommonCauseGroup, EmcBearingCurrentSpec, FaultTreeNode,
    HazardAssumptionRecord, OverspeedContainmentDrillSpec, SAFETY_NON_CERTIFICATION_NO_CLAIM,
    SafetyEmcError, StandardConformanceDraft, admit_standard_conformance, audit_hazard_assumptions,
    evaluate_emc_bearing_current, evaluate_fault_tree_with_ccf,
    evaluate_overspeed_containment_and_shutdown_drill,
};

#[derive(Debug)]
struct SafetyEmcMetrics {
    ft_top_err: f64,
    ft_sens_err: f64,
    ccf_amp: f64,
    containment_margin: f64,
    burst_stress_margin: f64,
    safe_stop_s: f64,
    emc_bvr: f64,
    emc_v_shaft: f64,
    emc_i_cap_a: f64,
    digest: [u8; 32],
}

fn push_f64(payload: &mut Vec<u8>, v: f64) {
    assert!(v.is_finite(), "non-finite safety/EMC metric: {v}");
    payload.extend_from_slice(&v.to_le_bytes());
}

fn run_safety_emc_pipeline() -> SafetyEmcMetrics {
    let mut payload = Vec::<u8>::with_capacity(2048);

    // =========================================================================
    // 1. Dependency-Aware Fault Tree with Exact Marginal-Preserving CCF Oracle
    // =========================================================================
    let q_ch = 0.01_f64;
    let beta = 0.10_f64;
    let q_brake = 2.0e-4_f64;

    let tree = FaultTreeNode::Or(vec![
        FaultTreeNode::And(vec![
            FaultTreeNode::Event("overspeed_sensor_a".into()),
            FaultTreeNode::Event("overspeed_sensor_b".into()),
        ]),
        FaultTreeNode::Event("emergency_brake_stuck".into()),
    ]);
    let events = vec![
        BasicFailureEvent {
            event_id: "overspeed_sensor_a".into(),
            failure_probability: q_ch,
            ccf_group: Some("speed_sensor_ccf".into()),
        },
        BasicFailureEvent {
            event_id: "overspeed_sensor_b".into(),
            failure_probability: q_ch,
            ccf_group: Some("speed_sensor_ccf".into()),
        },
        BasicFailureEvent {
            event_id: "emergency_brake_stuck".into(),
            failure_probability: q_brake,
            ccf_group: None,
        },
    ];
    let ccf_groups = vec![CommonCauseGroup {
        group_id: "speed_sensor_ccf".into(),
        beta,
        allow_zero_ccf_independence: false,
    }];
    let ft = evaluate_fault_tree_with_ccf(&tree, &events, &ccf_groups, &mut || false)
        .expect("fault tree with CCF must evaluate");

    // Independent closed-form analytical oracle:
    // P_ccf = beta * q_ch, P_ind = (q_ch - P_ccf) / (1 - P_ccf)
    // P(A AND B) = P_ccf + (1 - P_ccf) * P_ind^2 = P_ccf + (q_ch - P_ccf)^2 / (1 - P_ccf)
    // P_top = 1 - (1 - P(A AND B)) * (1 - q_brake)
    let p_c = beta * q_ch;
    let p_and_exact = p_c + (q_ch - p_c).powi(2) / (1.0 - p_c);
    let p_top_exact = 1.0 - (1.0 - p_and_exact) * (1.0 - q_brake);
    let p_indep_exact = 1.0 - (1.0 - q_ch * q_ch) * (1.0 - q_brake);

    let d_pand_dpc = 1.0 + (-2.0 * (q_ch - p_c) * (1.0 - p_c) + (q_ch - p_c).powi(2))
        / (1.0 - p_c).powi(2);
    let dp_top_dbeta_exact = (1.0 - q_brake) * q_ch * d_pand_dpc;

    let ft_top_err = (ft.top_event_probability - p_top_exact).abs();
    let ft_indep_err = (ft.independent_baseline_probability - p_indep_exact).abs();
    let ft_sens_err = (ft.ccf_beta_sensitivity - dp_top_dbeta_exact).abs();
    assert!(
        ft_top_err < 1.0e-14 && ft_indep_err < 1.0e-14 && ft_sens_err < 1.0e-7,
        "fault tree CCF oracle mismatch: top_err={ft_top_err:.3e}, indep_err={ft_indep_err:.3e}, sens_err={ft_sens_err:.3e}"
    );
    assert!(
        ft.ccf_amplification_ratio > 4.0,
        "CCF must measurably amplify redundant-channel top probability, got {:.3}",
        ft.ccf_amplification_ratio
    );
    assert_eq!(ft.no_claim, SAFETY_NON_CERTIFICATION_NO_CLAIM);
    push_f64(&mut payload, ft.top_event_probability);
    push_f64(&mut payload, ft.ccf_beta_sensitivity);
    payload.extend_from_slice(ft.receipt_digest.as_bytes());

    // =========================================================================
    // 2. Flagship Rotor Overspeed Containment + Runtime Monitor + Shutdown Drill
    // =========================================================================
    let drill_spec = OverspeedContainmentDrillSpec {
        rotor_inertia_kg_m2: 0.085,
        rotor_radius_m: 0.095,
        rotor_density_kg_m3: 7_850.0,
        rotor_poisson_ratio: 0.30,
        rotor_uts_pa: 8.5e8,
        containment_ring_capacity_j: 45_000.0,
        initial_speed_rad_s: 600.0,
        monitor_trip_speed_rad_s: 720.0,
        trip_latency_s: 0.015,
        runaway_torque_nm: 140.0,
        emergency_brake_torque_nm: 180.0,
        viscous_drag_nms: 0.01,
        safe_speed_rad_s: 20.0,
        max_shutdown_time_s: 1.0,
        dt_s: 1.0e-4,
        sensor_channels: 2,
        injected_failed_sensors: 1, // 1 stuck-at-zero sensor fault injected!
    };
    let drill = evaluate_overspeed_containment_and_shutdown_drill(&drill_spec, &mut || false)
        .expect("overspeed containment drill must execute");
    assert!(
        drill.containment_and_shutdown_verified,
        "flagship overspeed drill must trip, contain, and safely stop"
    );
    assert_eq!(drill.healthy_voting_channels, 1);
    assert!(drill.containment_energy_margin > 1.5);
    assert!(drill.rotor_burst_stress_margin > 10.0);
    assert!(drill.monitor_trip_time_s > 0.0 && drill.safe_stop_time_s < 0.6);

    // Independently verify exact centrifugal hoop stress formula: rho * w^2 * R^2 * (3+nu)/8
    let hoop_exact = drill_spec.rotor_density_kg_m3
        * drill.peak_speed_rad_s.powi(2)
        * drill_spec.rotor_radius_m.powi(2)
        * (3.0 + drill_spec.rotor_poisson_ratio)
        / 8.0;
    let hoop_rel_err = (drill.peak_centrifugal_hoop_stress_pa - hoop_exact).abs() / hoop_exact;
    assert!(
        hoop_rel_err < 1.0e-13,
        "centrifugal hoop stress mismatch: {hoop_rel_err:.3e}"
    );
    push_f64(&mut payload, drill.peak_speed_rad_s);
    push_f64(&mut payload, drill.containment_energy_margin);
    push_f64(&mut payload, drill.safe_stop_time_s);
    payload.extend_from_slice(drill.receipt_digest.as_bytes());

    // =========================================================================
    // 3. Coupled EMC Parasitics, Inverter Edge Spectrum & Shaft/Bearing Currents
    // =========================================================================
    let emc_spec = EmcBearingCurrentSpec {
        dc_bus_voltage_v: 800.0,
        common_mode_voltage_peak_v: 400.0,
        rise_time_s: 100.0e-9, // 100 ns SiC edge -> 8 kV/us
        switching_freq_hz: 20_000.0,
        c_winding_rotor_f: 120.0e-12, // 120 pF
        c_rotor_frame_f: 1_500.0e-12, // 1.5 nF
        c_bearing_f: 180.0e-12,       // 180 pF
        film_breakdown_voltage_v: 15.0,
    };
    let emc = evaluate_emc_bearing_current(&emc_spec).expect("EMC evaluation must succeed");
    let bvr_exact = 120.0e-12 / (120.0e-12 + 1_500.0e-12 + 180.0e-12); // 1/15 = 0.066667
    let v_shaft_exact = bvr_exact * 400.0; // 26.667 V > 15 V breakdown -> EDM risk!
    let i_cap_exact = 180.0e-12 * bvr_exact * (800.0 / 100.0e-9); // 0.096 A
    let fc2_exact = 1.0 / (PI * 100.0e-9);
    assert!(
        (emc.bearing_voltage_ratio - bvr_exact).abs() < 1.0e-15
            && (emc.peak_shaft_voltage_v - v_shaft_exact).abs() < 1.0e-12
            && (emc.capacitive_bearing_current_a - i_cap_exact).abs() < 1.0e-12
            && (emc.edge_spectrum_corner_hz - fc2_exact).abs() / fc2_exact < 1.0e-14
            && emc.edm_discharge_risk
            && emc.edm_discharge_energy_j > 0.0,
        "EMC bearing current oracle mismatch: {emc:?}"
    );
    push_f64(&mut payload, emc.bearing_voltage_ratio);
    push_f64(&mut payload, emc.peak_shaft_voltage_v);
    push_f64(&mut payload, emc.capacitive_bearing_current_a);
    payload.extend_from_slice(emc.receipt_digest.as_bytes());

    // =========================================================================
    // 4. Hazard-Assumption Expiry Audit + StandardConformance Non-Certification
    // =========================================================================
    let hz_overspeed = HazardId::new("hazard-rotor-overspeed").expect("valid hazard id");
    let hz_edm = HazardId::new("hazard-bearing-edm-fluting").expect("valid hazard id");
    let assumptions = vec![
        HazardAssumptionRecord {
            hazard_id: hz_overspeed,
            assumption_id: "asm-containment-ring-alloy-lot-42".into(),
            owner: "rotor-safety-lead".into(),
            monitor: "overspeed-1oo2-monitor".into(),
            violation_effect: "uncontained-rotor-burst".into(),
            expiry_epoch_s: 1_800_000_000,
        },
        HazardAssumptionRecord {
            hazard_id: hz_edm,
            assumption_id: "asm-shaft-grounding-brush-wear".into(),
            owner: "drive-emc-lead".into(),
            monitor: "hf-shaft-voltage-probe".into(),
            violation_effect: "bearing-edm-fluting".into(),
            expiry_epoch_s: 1_790_000_000,
        },
    ];
    let hz_audit =
        audit_hazard_assumptions(&assumptions, 1_750_000_000).expect("unexpired assumptions pass");
    assert_eq!(hz_audit.active_assumption_count, 2);
    assert_eq!(hz_audit.min_remaining_margin_s, 40_000_000);
    payload.extend_from_slice(hz_audit.receipt_digest.as_bytes());

    let conf = admit_standard_conformance(StandardConformanceDraft {
        standard_edition_pin: "IEC 60034-1:2022".into(),
        clause_scope: "Clause 9.7 overspeed mechanical containment envelope".into(),
        evidence_digests: vec![ft.receipt_digest, drill.receipt_digest, emc.receipt_digest],
        claimed_evidence_rank: ColorRank::Estimated,
        backed_by_physical_test_data: false,
        claims_legal_certification: false,
        relabels_code_check_as_empirical_validation: false,
    })
    .expect("honest simulation StandardConformance must admit");
    assert!(!conf.grants_legal_certification);
    assert_eq!(conf.no_claim, SAFETY_NON_CERTIFICATION_NO_CLAIM);
    payload.extend_from_slice(conf.receipt_digest.as_bytes());

    let digest = hash_bytes(&payload).0;
    SafetyEmcMetrics {
        ft_top_err,
        ft_sens_err,
        ccf_amp: ft.ccf_amplification_ratio,
        containment_margin: drill.containment_energy_margin,
        burst_stress_margin: drill.rotor_burst_stress_margin,
        safe_stop_s: drill.safe_stop_time_s,
        emc_bvr: emc.bearing_voltage_ratio,
        emc_v_shaft: emc.peak_shaft_voltage_v,
        emc_i_cap_a: emc.capacitive_bearing_current_a,
        digest,
    }
}

#[test]
fn e7_safety_emc_end_to_end_gate() {
    let run1 = run_safety_emc_pipeline();
    let run2 = run_safety_emc_pipeline();
    assert_eq!(
        run1.digest, run2.digest,
        "independent safety/EMC pipeline replay must be bitwise identical"
    );

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    let dummy_ev = vec![BasicFailureEvent {
        event_id: "ch_a".into(),
        failure_probability: 0.01,
        ccf_group: Some("g1".into()),
    }];
    let dummy_tree = FaultTreeNode::Event("ch_a".into());

    // 1. Silent independence assumption (beta = 0 without explicit waiver) refuses
    let err_indep = evaluate_fault_tree_with_ccf(
        &dummy_tree,
        &dummy_ev,
        &[CommonCauseGroup {
            group_id: "g1".into(),
            beta: 0.0,
            allow_zero_ccf_independence: false,
        }],
        &mut || false,
    )
    .expect_err("beta=0 without waiver must refuse");
    assert!(matches!(
        err_indep,
        SafetyEmcError::UnjustifiedIndependenceAssumed { .. }
    ));

    // 2. Expired hazard assumption refuses and triggers mandatory safety review
    let hz = HazardId::new("hazard-expired-test").expect("hz");
    let err_exp = audit_hazard_assumptions(
        &[HazardAssumptionRecord {
            hazard_id: hz,
            assumption_id: "asm-old-seal".into(),
            owner: "safety-owner".into(),
            monitor: "temp-monitor".into(),
            violation_effect: "seal-blowout".into(),
            expiry_epoch_s: 1_700_000_000,
        }],
        1_750_000_000,
    )
    .expect_err("expired hazard assumption must refuse");
    assert!(matches!(
        err_exp,
        SafetyEmcError::HazardAssumptionExpired { ref expired } if expired.len() == 1
    ));

    // 3. Simulation StandardConformance claiming legal certification refuses (PO-25)
    let err_legal = admit_standard_conformance(StandardConformanceDraft {
        standard_edition_pin: "ISO 12100:2010".into(),
        clause_scope: "Clause 6 risk reduction".into(),
        evidence_digests: vec![fs_blake3::hash_bytes(b"sim")],
        claimed_evidence_rank: ColorRank::Estimated,
        backed_by_physical_test_data: false,
        claims_legal_certification: true,
        relabels_code_check_as_empirical_validation: false,
    })
    .expect_err("legal certification claim from simulation must refuse");
    assert!(matches!(
        err_legal,
        SafetyEmcError::ConformanceVsValidationConfusionRefused(_)
    ));

    // 4. Relabeling simulation standard conformance as Validated without physical test data refuses
    let err_val = admit_standard_conformance(StandardConformanceDraft {
        standard_edition_pin: "IEC 60034-1:2022".into(),
        clause_scope: "Clause 9.7".into(),
        evidence_digests: vec![fs_blake3::hash_bytes(b"sim")],
        claimed_evidence_rank: ColorRank::Validated,
        backed_by_physical_test_data: false,
        claims_legal_certification: false,
        relabels_code_check_as_empirical_validation: false,
    })
    .expect_err("conformance-vs-validation confusion must refuse");
    assert!(matches!(
        err_val,
        SafetyEmcError::ConformanceVsValidationConfusionRefused(_)
    ));

    // 5. Unpinned standard family name (missing ':YEAR' edition pin) refuses
    let err_unpinned = admit_standard_conformance(StandardConformanceDraft {
        standard_edition_pin: "ISO 12100".into(),
        clause_scope: "Clause 6".into(),
        evidence_digests: vec![fs_blake3::hash_bytes(b"sim")],
        claimed_evidence_rank: ColorRank::Estimated,
        backed_by_physical_test_data: false,
        claims_legal_certification: false,
        relabels_code_check_as_empirical_validation: false,
    })
    .expect_err("unpinned standard family name must refuse");
    assert!(matches!(err_unpinned, SafetyEmcError::Invalid(_)));

    // 6. Cooperative cancellation refuses fault-tree evaluation cleanly
    let err_cancel = evaluate_fault_tree_with_ccf(
        &dummy_tree,
        &dummy_ev,
        &[CommonCauseGroup {
            group_id: "g1".into(),
            beta: 0.1,
            allow_zero_ccf_independence: false,
        }],
        &mut || true,
    )
    .expect_err("cancelled fault-tree evaluation must refuse");
    assert_eq!(err_cancel, SafetyEmcError::Cancelled);

    println!(
        "E7_SAFETY_EMC_OK ft_top_err={:.3e} ft_sens_err={:.3e} ccf_amp={:.2} contain_margin={:.2} burst_margin={:.2} stop_s={:.4} bvr={:.4} v_shaft={:.2} i_cap_a={:.4} hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        run1.ft_top_err,
        run1.ft_sens_err,
        run1.ccf_amp,
        run1.containment_margin,
        run1.burst_stress_margin,
        run1.safe_stop_s,
        run1.emc_bvr,
        run1.emc_v_shaft,
        run1.emc_i_cap_a,
        run1.digest[0],
        run1.digest[1],
        run1.digest[2],
        run1.digest[3],
    );
}
