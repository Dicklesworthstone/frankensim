//! E3 machine-element continuum verification (`frankensim-ext-machine-elements-eh7r`,
//! `e3.machine_elements`): schema round-trips, analytic/AD/FD residual & stiffness
//! triple agreement, Stribeck rolling-bearing closed-form oracle & cyclic symmetry,
//! defect-order excitation with clock/phase conventions, failure-mode card linting,
//! unilateral ratchet/freewheel events, full element catalog oracles, bounds,
//! frame/unit mismatches, cancellation, and bit-exact replay.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_machine::elements::{
    BeltCapstanSpec, BoltedJointSpec, BushingSpec, ChainDriveSpec, ClutchBrakeSpec,
    CompliantFlexureSpec, CouplingSpec, DynamicSealSpec, ElasticShaftSpec, FreewheelMode,
    HelicalSpringSpec, JournalBearingSpec, MachineElementSchema, MagneticBearingSpec,
    PowerScrewSpec, RatchetFreewheelSpec, RollingBearingKind, RollingBearingSpec,
    ViscousDamperSpec, evaluate_belt_capstan, evaluate_bolted_joint, evaluate_bushing,
    evaluate_chain_drive, evaluate_clutch_brake, evaluate_compliant_flexure, evaluate_coupling,
    evaluate_dynamic_seal, evaluate_elastic_shaft, evaluate_helical_spring,
    evaluate_journal_bearing, evaluate_magnetic_bearing, evaluate_power_screw,
    evaluate_ratchet_freewheel, evaluate_rolling_bearing, evaluate_viscous_damper,
    validate_machine_assembly, verify_bearing_stiffness_triple,
};
use fs_machine::{
    FailureModeCard, FailureModeValidityEnvelope, FidelityRung, LengthUnit, MAX_ELEMENTS,
    MAX_ROLLING_ELEMENTS, MachineError, MachineFrameSpec, OrderPhaseConvention,
    lint_failure_mode_card,
};

fn bearing_card() -> FailureModeCard {
    FailureModeCard {
        card_id: "iso281-52100-bearing-steel-v1".to_string(),
        mode_name: "rolling_contact_fatigue".to_string(),
        citation: "ISO 281:2007 Table 3 (52100 bearing steel Estimate)".to_string(),
        validity: FailureModeValidityEnvelope {
            temp_k_range: (233.15, 423.15),
            speed_rpm_range: (0.0, 18_000.0),
            load_n_range: (1.0, 200_000.0),
        },
        primary_limit: 52_000.0,
        empirical_only: true,
    }
}

fn clutch_card() -> FailureModeCard {
    FailureModeCard {
        card_id: "sintered-bronze-dry-clutch-v1".to_string(),
        mode_name: "clutch_lining_thermal_fade".to_string(),
        citation: "SAE J2490 / Shigley 11e Ch.16 Estimate".to_string(),
        validity: FailureModeValidityEnvelope {
            temp_k_range: (253.15, 523.15),
            speed_rpm_range: (0.0, 8_000.0),
            load_n_range: (10.0, 50_000.0),
        },
        primary_limit: 523.15,
        empirical_only: true,
    }
}

fn sample_ball_bearing() -> RollingBearingSpec {
    RollingBearingSpec {
        id: "brg_6208".to_string(),
        frame: MachineFrameSpec::default(),
        kind: RollingBearingKind::BallPointContact,
        num_elements: 12,
        pitch_diameter_m: 0.060,
        element_diameter_m: 0.011906,
        contact_angle_rad: 0.0,
        diametral_clearance_m: 0.0,
        contact_stiffness_kn: 8.5e9,
        dynamic_load_rating_n: 32_500.0,
        failure_card: bearing_card(),
    }
}

#[test]
fn g0_schema_roundtrips_residual_ad_fd_triple_and_stribeck_bearing_oracle() {
    let frame = MachineFrameSpec::default();
    let schemas = vec![
        MachineElementSchema::HelicalSpring(HelicalSpringSpec {
            id: "spr_1".to_string(),
            frame: frame.clone(),
            wire_diameter_m: 0.004,
            mean_coil_diameter_m: 0.032,
            active_coils: 8.0,
            shear_modulus_pa: 79.3e9,
            free_length_m: 0.080,
            solid_length_m: 0.040,
            shear_yield_pa: 850.0e6,
        }),
        MachineElementSchema::ViscousDamper(ViscousDamperSpec {
            id: "dmp_1".to_string(),
            frame: frame.clone(),
            damping_coeff: 420.0,
            velocity_exponent: 1.5,
        }),
        MachineElementSchema::ElasticShaft(ElasticShaftSpec {
            id: "shf_1".to_string(),
            frame: frame.clone(),
            length_m: 0.35,
            outer_diameter_m: 0.040,
            inner_diameter_m: 0.016,
            youngs_modulus_pa: 207.0e9,
            shear_modulus_pa: 80.0e9,
            yield_strength_pa: 550.0e6,
        }),
        MachineElementSchema::BoltedJoint(BoltedJointSpec {
            id: "blt_1".to_string(),
            frame: frame.clone(),
            bolt_stiffness_n_per_m: 3.2e8,
            clamp_stiffness_n_per_m: 1.28e9,
            preload_n: 25_000.0,
            bolt_proof_load_n: 42_000.0,
        }),
        MachineElementSchema::PowerScrew(PowerScrewSpec {
            id: "scr_1".to_string(),
            frame: frame.clone(),
            mean_diameter_m: 0.028,
            lead_m: 0.005,
            thread_half_angle_rad: 14.5_f64.to_radians(),
            thread_friction: 0.14,
            collar_friction: 0.10,
            collar_diameter_m: 0.040,
        }),
    ];
    for s in &schemas {
        let wire = s.to_canonical_string();
        let parsed = MachineElementSchema::from_canonical_string(&wire)
            .expect("canonical round-trip must succeed");
        assert_eq!(&parsed, s, "round-trip mismatch for {}", s.id());
    }
    assert!(matches!(
        MachineElementSchema::from_canonical_string("v0|bad|wire"),
        Err(MachineError::ParseError(_))
    ));
    assert!(matches!(
        MachineElementSchema::from_canonical_string("v1|spring|s1|world|m|deadbeef"),
        Err(MachineError::ParseError(_))
    ));

    // Stribeck catalog closed-form oracle for zero-clearance ball (4.37) and roller (4.08) bearings:
    let ball = sample_ball_bearing();
    let ev_ball = evaluate_rolling_bearing(
        &ball,
        5_000.0,
        0.0,
        1_800.0,
        333.15,
        OrderPhaseConvention::standard_ccw("input_shaft"),
        &mut || false,
    )
    .expect("ball bearing equilibrium must converge");
    let stribeck_ball = ev_ball.max_element_load_n * (ball.num_elements as f64) / 5_000.0;
    assert!(
        (stribeck_ball - 4.37).abs() < 0.05,
        "ball Stribeck factor {stribeck_ball:.4} vs catalog 4.37"
    );
    assert!(ev_ball.equilibrium_residual_n < 1.0e-7);
    assert!(!ev_ball.physically_validated_by_standard);
    assert_eq!(ev_ball.receipt.rung, FidelityRung::ReducedCompliant);
    assert!(ev_ball.receipt.card_provenance_hex.is_some());

    // Exact kinematic defect-order checks (FTF, BPFO, BPFI, BSF):
    let r = ball.element_diameter_m / ball.pitch_diameter_m;
    let bpfo_exact = 0.5 * (ball.num_elements as f64) * (1.0 - r);
    let bpfi_exact = 0.5 * (ball.num_elements as f64) * (1.0 + r);
    let bpfo_obs = ev_ball
        .defect_excitation
        .components
        .iter()
        .find(|c| c.label == "BPFO")
        .unwrap()
        .shaft_order;
    let bpfi_obs = ev_ball
        .defect_excitation
        .components
        .iter()
        .find(|c| c.label == "BPFI")
        .unwrap()
        .shaft_order;
    assert!((bpfo_obs - bpfo_exact).abs() < 1.0e-12);
    assert!((bpfi_obs - bpfi_exact).abs() < 1.0e-12);
    assert_eq!(
        ev_ball.defect_excitation.phase_convention.reference_shaft_id,
        "input_shaft"
    );

    // Analytic vs Dual AD vs central FD tangent stiffness triple verification!
    let triple = verify_bearing_stiffness_triple(&ball, ev_ball.radial_deflection_m, 0.0)
        .expect("analytic/AD/FD bearing stiffness triple must agree");
    assert!(triple.analytic_vs_ad_rel < 1.0e-12);
    assert!(triple.analytic_vs_fd_rel < 1.0e-5);

    // Roller bearing Stribeck factor ~ 4.08 + pure axial angular-contact cyclic symmetry == 0:
    let mut roller = ball.clone();
    roller.id = "brg_nu208".to_string();
    roller.kind = RollingBearingKind::RollerLineContact;
    roller.num_elements = 16;
    roller.contact_stiffness_kn = 2.0e8;
    let ev_roller = evaluate_rolling_bearing(
        &roller,
        8_000.0,
        0.0,
        1_200.0,
        333.15,
        OrderPhaseConvention::standard_ccw("input_shaft"),
        &mut || false,
    )
    .unwrap();
    let stribeck_roller = ev_roller.max_element_load_n * (roller.num_elements as f64) / 8_000.0;
    assert!(
        (stribeck_roller - 4.08).abs() < 0.06,
        "roller Stribeck factor {stribeck_roller:.4} vs catalog 4.08"
    );

    let mut ang_ball = ball.clone();
    ang_ball.id = "brg_7208".to_string();
    ang_ball.contact_angle_rad = 25.0_f64.to_radians();
    let ev_axial = evaluate_rolling_bearing(
        &ang_ball,
        0.0,
        4_000.0,
        1_800.0,
        333.15,
        OrderPhaseConvention::standard_ccw("input_shaft"),
        &mut || false,
    )
    .unwrap();
    assert!(
        ev_axial.load_zone_cyclic_asymmetry < 1.0e-12,
        "pure axial load must be exactly Z-fold cyclic symmetric: got {:e}",
        ev_axial.load_zone_cyclic_asymmetry
    );
    assert!(ev_ball.load_zone_cyclic_asymmetry > 0.5);
}

#[test]
fn g1_full_element_catalog_oracles_ratchet_events_and_failure_cards() {
    let frame = MachineFrameSpec::default();

    // 1. Journal bearing Ocvirk/Sommerfeld equilibrium & film collapse refusal:
    let jbrg = JournalBearingSpec {
        id: "jbrg_main".to_string(),
        frame: frame.clone(),
        radius_m: 0.025,
        length_m: 0.025,
        radial_clearance_m: 40.0e-6,
        viscosity_pa_s: 0.028,
        min_film_limit_m: 4.0e-6,
    };
    let j_hook = evaluate_journal_bearing(&jbrg, 2_500.0, 3_000.0).unwrap();
    assert!(j_hook.eccentricity_ratio > 0.1 && j_hook.eccentricity_ratio < 0.9);
    assert!(j_hook.min_film_thickness_m > jbrg.min_film_limit_m);
    assert!(j_hook.viscous_heat_w > 0.0);
    assert!(matches!(
        evaluate_journal_bearing(&jbrg, 5.0e6, 300.0),
        Err(MachineError::LimitOrFailureExceeded { .. })
    ));

    // 2. Active magnetic bearing positive k_i, negative k_x, and saturation refusal:
    let amb = MagneticBearingSpec {
        id: "amb_1".to_string(),
        frame: frame.clone(),
        pole_area_m2: 4.0e-4,
        coil_turns: 120.0,
        nominal_gap_m: 0.5e-3,
        bias_current_a: 3.0,
        b_sat_t: 1.5,
    };
    let amb_ev = evaluate_magnetic_bearing(&amb, 0.0, 1.0).unwrap();
    assert!(amb_ev.force_n > 0.0 && amb_ev.current_stiffness_n_per_a > 0.0);
    assert!(amb_ev.negative_position_stiffness_n_per_m > 0.0);
    assert!(matches!(
        evaluate_magnetic_bearing(&amb, 0.0, 40.0),
        Err(MachineError::LimitOrFailureExceeded { constraint: "magnetic_flux_saturation", .. })
    ));

    // 3. Compliant flexure exact 12 E I / L^3 & yield refusal:
    let flex = CompliantFlexureSpec {
        id: "flex_1".to_string(),
        frame: frame.clone(),
        num_blades: 2,
        youngs_modulus_pa: 114.0e9,
        length_m: 0.040,
        width_m: 0.015,
        thickness_m: 0.001,
        yield_strength_pa: 880.0e6,
    };
    let (f_flex, k_flex, sig_flex) = evaluate_compliant_flexure(&flex, 0.001).unwrap();
    let k_expected = 2.0 * 12.0 * 114.0e9 * (0.015 * 1.0e-9 / 12.0) / (0.040 * 0.040 * 0.040);
    assert!((k_flex - k_expected).abs() / k_expected < 1.0e-12);
    assert!((f_flex - k_expected * 0.001).abs() < 1.0e-12);
    assert!(sig_flex < flex.yield_strength_pa);
    assert!(matches!(
        evaluate_compliant_flexure(&flex, 0.010),
        Err(MachineError::LimitOrFailureExceeded { constraint: "flexure_yield_stress", .. })
    ));

    // 4. Bushing PV limit & friction heat:
    let bush = BushingSpec {
        id: "bush_ptfe".to_string(),
        frame: frame.clone(),
        bore_diameter_m: 0.020,
        length_m: 0.020,
        friction_coeff: 0.08,
        pv_limit_pa_m_s: 1.8e6,
    };
    let (p_b, pv_b, q_b) = evaluate_bushing(&bush, 400.0, 600.0).unwrap();
    assert!(p_b > 0.0 && pv_b < bush.pv_limit_pa_m_s && q_b > 0.0);
    assert!(matches!(
        evaluate_bushing(&bush, 4_000.0, 3_000.0),
        Err(MachineError::LimitOrFailureExceeded { constraint: "bushing_pv_limit", .. })
    ));

    // 5. Helical spring rate, Wahl factor & coil bind refusal:
    let spr = HelicalSpringSpec {
        id: "spr_valve".to_string(),
        frame: frame.clone(),
        wire_diameter_m: 0.004,
        mean_coil_diameter_m: 0.032,
        active_coils: 8.0,
        shear_modulus_pa: 79.3e9,
        free_length_m: 0.080,
        solid_length_m: 0.040,
        shear_yield_pa: 850.0e6,
    };
    let (k_spr, f_spr, kw, tau) = evaluate_helical_spring(&spr, 0.015).unwrap();
    assert!(k_spr > 0.0 && f_spr > 0.0 && kw > 1.15 && tau < spr.shear_yield_pa);
    assert!(matches!(
        evaluate_helical_spring(&spr, 0.041),
        Err(MachineError::LimitOrFailureExceeded { constraint: "spring_coil_bind", .. })
    ));

    // 6. Damper passivity & FD tangent check:
    let dmp = ViscousDamperSpec {
        id: "dmp_hyd".to_string(),
        frame: frame.clone(),
        damping_coeff: 500.0,
        velocity_exponent: 1.6,
    };
    let (fd_pos, ct_pos, p_pos) = evaluate_viscous_damper(&dmp, 0.4).unwrap();
    let (fd_neg, _, p_neg) = evaluate_viscous_damper(&dmp, -0.4).unwrap();
    assert!((fd_pos + fd_neg).abs() < 1.0e-12);
    assert!(p_pos > 0.0 && p_neg > 0.0);
    let h = 1.0e-6;
    let (fp, _, _) = evaluate_viscous_damper(&dmp, 0.4 + h).unwrap();
    let (fm, _, _) = evaluate_viscous_damper(&dmp, 0.4 - h).unwrap();
    assert!(((fp - fm) / (2.0 * h) - ct_pos).abs() / ct_pos < 1.0e-6);

    // 7. Elastic shaft, coupling 1X/2X spectrum, and VDI 2230 bolted joint:
    let shf = ElasticShaftSpec {
        id: "shf_drive".to_string(),
        frame: frame.clone(),
        length_m: 0.4,
        outer_diameter_m: 0.040,
        inner_diameter_m: 0.020,
        youngs_modulus_pa: 207.0e9,
        shear_modulus_pa: 80.0e9,
        yield_strength_pa: 500.0e6,
    };
    let shf_ev = evaluate_elastic_shaft(&shf, 350.0, 200.0).unwrap();
    assert!(shf_ev.torsional_stiffness_nm_per_rad > 0.0 && shf_ev.yield_safety_factor > 2.0);

    let cpl = CouplingSpec {
        id: "cpl_disc".to_string(),
        frame: frame.clone(),
        torsional_stiffness_nm_per_rad: 25_000.0,
        radial_stiffness_n_per_m: 4.0e5,
        angular_stiffness_nm_per_rad: 180.0,
        max_parallel_offset_m: 0.001,
        max_angular_misalign_rad: 0.02,
    };
    let (_, _, _, cpl_spec) = evaluate_coupling(
        &cpl,
        0.01,
        0.0003,
        0.005,
        OrderPhaseConvention::standard_ccw("drive_shaft"),
    )
    .unwrap();
    assert_eq!(cpl_spec.components.len(), 2);

    let bolt = BoltedJointSpec {
        id: "bolt_m12".to_string(),
        frame: frame.clone(),
        bolt_stiffness_n_per_m: 3.0e8,
        clamp_stiffness_n_per_m: 1.2e9,
        preload_n: 30_000.0,
        bolt_proof_load_n: 50_000.0,
    };
    let (phi, fb, fc) = evaluate_bolted_joint(&bolt, 10_000.0).unwrap();
    assert!((phi - 0.2).abs() < 1.0e-12);
    assert!((fb - 32_000.0).abs() < 1.0e-9 && (fc - 22_000.0).abs() < 1.0e-9);
    assert!(matches!(
        evaluate_bolted_joint(&bolt, 40_000.0),
        Err(MachineError::LimitOrFailureExceeded { constraint: "bolted_joint_separation", .. })
    ));

    // 8. Clutch uniform-pressure > uniform-wear torque + thermal fade card refusal:
    let clutch = ClutchBrakeSpec {
        id: "clt_dry".to_string(),
        frame: frame.clone(),
        friction_faces: 2,
        inner_radius_m: 0.08,
        outer_radius_m: 0.12,
        friction_coeff: 0.35,
        thermal_mass_j_per_k: 450.0,
        friction_card: clutch_card(),
    };
    let clt_ev = evaluate_clutch_brake(&clutch, 4_000.0, 100.0, 0.25, 310.0).unwrap();
    assert!(clt_ev.torque_uniform_pressure_nm > clt_ev.torque_uniform_wear_nm);
    assert!((clt_ev.slip_energy_j - 1_250.0).abs() < 1.0e-10);
    assert!(matches!(
        evaluate_clutch_brake(&clutch, 4_000.0, 600.0, 1.5, 350.0),
        Err(MachineError::CardValidityViolation { .. })
    ));

    // 9. Belt/capstan exact Euler-Eytelwein exp(mu*theta) & roller chain chordal excitation:
    let belt = BeltCapstanSpec {
        id: "belt_v".to_string(),
        frame: frame.clone(),
        pulley_radius_m: 0.10,
        wrap_angle_rad: PI,
        effective_friction: 0.4,
        mass_per_length_kg_m: 0.15,
        slack_tension_n: 200.0,
    };
    let (t1_max, t_c, trq_max) = evaluate_belt_capstan(&belt, 10.0, 40.0).unwrap();
    let expected_t1 = 15.0 + (200.0 - 15.0) * (0.4 * PI).exp();
    assert!((t1_max - expected_t1).abs() < 1.0e-10 && (t_c - 15.0).abs() < 1.0e-12);
    assert!(matches!(
        evaluate_belt_capstan(&belt, 10.0, trq_max + 5.0),
        Err(MachineError::LimitOrFailureExceeded { constraint: "belt_capstan_gross_slip", .. })
    ));

    let chain = ChainDriveSpec {
        id: "chn_17t".to_string(),
        frame: frame.clone(),
        pitch_m: 0.0127,
        sprocket_teeth: 17,
    };
    let (_, chordal, chn_spec) = evaluate_chain_drive(
        &chain,
        60.0,
        OrderPhaseConvention::standard_ccw("sprocket_1"),
    )
    .unwrap();
    assert!((chordal - (1.0 - (PI / 17.0).cos())).abs() < 1.0e-14);
    assert!((chn_spec.components[0].shaft_order - 17.0).abs() < 1.0e-12);

    // 10. Lead screw self-locking vs ball screw non-self-locking:
    let lead_screw = PowerScrewSpec {
        id: "scr_acme".to_string(),
        frame: frame.clone(),
        mean_diameter_m: 0.030,
        lead_m: 0.005,
        thread_half_angle_rad: 14.5_f64.to_radians(),
        thread_friction: 0.15,
        collar_friction: 0.10,
        collar_diameter_m: 0.042,
    };
    let ev_lead = evaluate_power_screw(&lead_screw, 10_000.0).unwrap();
    assert!(ev_lead.self_locking && ev_lead.torque_lower_nm > 0.0 && ev_lead.efficiency < 0.5);

    let mut ball_screw = lead_screw.clone();
    ball_screw.id = "scr_ball".to_string();
    ball_screw.lead_m = 0.010;
    ball_screw.thread_half_angle_rad = 0.0;
    ball_screw.thread_friction = 0.005;
    ball_screw.collar_friction = 0.003;
    let ev_bscr = evaluate_power_screw(&ball_screw, 10_000.0).unwrap();
    assert!(!ev_bscr.self_locking && ev_bscr.torque_lower_nm < 0.0 && ev_bscr.efficiency > 0.90);

    // 11. Unilateral ratchet/freewheel event bracket + exact complementarity:
    let ratchet = RatchetFreewheelSpec {
        id: "ratch_1".to_string(),
        frame: frame.clone(),
        ratchet_teeth: 36,
        engaged_stiffness_nm_per_rad: 12_000.0,
        max_torque_nm: 300.0,
        freewheel_drag_nm: 0.25,
        drive_sign: 1,
    };
    // Transition from overrunning (omega_out=20 > omega_in=10 at t=0) to engaged (omega_out=10 < omega_in=30 at t=1):
    // g(t) = (20-10) + t * ((10-30) - (20-10)) = 10 - 30*t -> exact crossing at t = 1/3 s!
    let r_eng = evaluate_ratchet_freewheel(&ratchet, 0.0, 1.0, 10.0, 20.0, 30.0, 10.0, 0.01).unwrap();
    assert_eq!(r_eng.mode, FreewheelMode::EngagedLocked);
    assert!(r_eng.complementarity_residual < 1.0e-15);
    let (t_lo, t_hi) = r_eng.transition_event_bracket_s.expect("must bracket crossing");
    assert!((t_lo - 1.0 / 3.0).abs() < 1.0e-12 && (t_hi - t_lo) < 1.0e-12);
    let r_over = evaluate_ratchet_freewheel(&ratchet, 0.0, 1.0, 10.0, 25.0, 10.0, 25.0, 0.0).unwrap();
    assert_eq!(r_over.mode, FreewheelMode::OverrunningFreewheel);
    assert!(r_over.complementarity_residual == 0.0 && r_over.transition_event_bracket_s.is_none());

    // 12. Dynamic rotary seal Poiseuille leakage + friction heat + PV refusal:
    let seal = DynamicSealSpec {
        id: "seal_lip".to_string(),
        frame,
        shaft_diameter_m: 0.050,
        land_length_m: 0.012,
        radial_clearance_m: 20.0e-6,
        fluid_viscosity_pa_s: 0.025,
        lip_friction_coeff: 0.12,
        lip_line_load_n_per_m: 120.0,
        pv_limit_pa_m_s: 5.0e6,
    };
    let s_ev = evaluate_dynamic_seal(&seal, 2.0e5, 1_800.0).unwrap();
    assert!(s_ev.leakage_m3_per_s > 0.0 && s_ev.thermal_heat_export_w > 0.0);
    assert!(matches!(
        evaluate_dynamic_seal(&seal, 2.0e6, 3_600.0),
        Err(MachineError::LimitOrFailureExceeded { constraint: "seal_pv_limit", .. })
    ));
}

#[test]
fn e3_machine_elements_end_to_end_gate() {
    let frame = MachineFrameSpec::default();
    let e1 = MachineElementSchema::ViscousDamper(ViscousDamperSpec {
        id: "dmp_a".to_string(),
        frame: frame.clone(),
        damping_coeff: 250.0,
        velocity_exponent: 1.0,
    });
    let e2 = MachineElementSchema::BoltedJoint(BoltedJointSpec {
        id: "blt_b".to_string(),
        frame: frame.clone(),
        bolt_stiffness_n_per_m: 2.5e8,
        clamp_stiffness_n_per_m: 1.0e9,
        preload_n: 20_000.0,
        bolt_proof_load_n: 36_000.0,
    });
    let s1 = validate_machine_assembly(&frame, &[e1.clone(), e2.clone()], &mut || false).unwrap();
    let s2 = validate_machine_assembly(&frame, &[e2.clone(), e1.clone()], &mut || false).unwrap();
    let replay_exact = s1.assembly_identity_hex == s2.assembly_identity_hex;
    assert!(replay_exact, "assembly identity must be permutation-invariant");

    // 4/4 hostile refusals:
    // H1: Failure-mode card out-of-domain temperature refused!
    let h1 = matches!(
        lint_failure_mode_card(&bearing_card(), 500.0, 1_000.0, 5_000.0),
        Err(MachineError::CardValidityViolation { .. })
    );
    // H2: Declared maximum+1 rolling elements & assembly elements refused!
    let mut big_brg = sample_ball_bearing();
    big_brg.num_elements = MAX_ROLLING_ELEMENTS + 1;
    let h2a = matches!(
        evaluate_rolling_bearing(
            &big_brg,
            5_000.0,
            0.0,
            1_000.0,
            333.15,
            OrderPhaseConvention::standard_ccw("s"),
            &mut || false
        ),
        Err(MachineError::BoundExceeded { .. })
    );
    let over_els: Vec<_> = (0..=MAX_ELEMENTS)
        .map(|i| {
            MachineElementSchema::ViscousDamper(ViscousDamperSpec {
                id: format!("d_{i}"),
                frame: frame.clone(),
                damping_coeff: 10.0,
                velocity_exponent: 1.0,
            })
        })
        .collect();
    let h2b = matches!(
        validate_machine_assembly(&frame, &over_els, &mut || false),
        Err(MachineError::BoundExceeded { .. })
    );
    // H3: Unit/frame mismatch + duplicate ID refused!
    let mm_frame = MachineFrameSpec {
        frame_id: "machine_world".to_string(),
        length_unit: LengthUnit::Millimeters,
        right_handed: true,
    };
    let bad_el = MachineElementSchema::ViscousDamper(ViscousDamperSpec {
        id: "dmp_mm".to_string(),
        frame: mm_frame,
        damping_coeff: 10.0,
        velocity_exponent: 1.0,
    });
    let h3a = matches!(
        validate_machine_assembly(&frame, &[bad_el], &mut || false),
        Err(MachineError::FrameOrUnitMismatch { .. })
    );
    let h3b = matches!(
        validate_machine_assembly(&frame, &[e1.clone(), e1], &mut || false),
        Err(MachineError::DuplicateId(_))
    );
    // H4: Cooperative cancellation refused!
    let h4 = matches!(
        evaluate_rolling_bearing(
            &sample_ball_bearing(),
            5_000.0,
            0.0,
            1_000.0,
            333.15,
            OrderPhaseConvention::standard_ccw("s"),
            &mut || true
        ),
        Err(MachineError::Cancelled)
    );
    assert!(h1 && h2a && h2b && h3a && h3b && h4);

    let brg = evaluate_rolling_bearing(
        &sample_ball_bearing(),
        5_000.0,
        0.0,
        1_800.0,
        333.15,
        OrderPhaseConvention::standard_ccw("input_shaft"),
        &mut || false,
    )
    .unwrap();
    let brg_rep = evaluate_rolling_bearing(
        &sample_ball_bearing(),
        5_000.0,
        0.0,
        1_800.0,
        333.15,
        OrderPhaseConvention::standard_ccw("input_shaft"),
        &mut || false,
    )
    .unwrap();
    assert_eq!(brg.receipt.output_digest_hex, brg_rep.receipt.output_digest_hex);

    println!(
        "E3_MACHINE_ELEMENTS_OK case=e3.machine_elements seed=0 brg_krr={:.3e} brg_l10={:.2} replay_exact={replay_exact} hostile_refused=4/4",
        brg.k_rr_n_per_m, brg.iso281_l10_mrev
    );
}
