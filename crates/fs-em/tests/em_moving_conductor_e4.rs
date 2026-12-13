//! E4 moving-conductor MQS and 2.5-D multislice ladder verification
//! (`frankensim-ext-em-moving-conductor-jven`, `e4.em_moving_conductor`):
//! - A-002 MQS dimensionless regime monitors & escalation refusals (EQS / full-wave / Peclet)
//! - Exact 1-D moving-slab & TEAM-30a-style cylindrical induction rotor torque-slip oracles
//!   (locked rotor, motoring, synchronous, generator braking) with exact PO-13 three-way power closure
//! - Lab-frame (`v != 0`) vs co-moving/rotating-frame (`v = 0`, slip frequency) equivalence gate
//! - Real 2-D `PlanarEddy::step_with_eulerian_velocity_candidate` FE solve + Lorentz loads +
//!   PO-13 `ThreeWayPowerClosureReceipt` + distinct thermal/mechanical exports + PO-2 `LossOwnershipLedger`
//! - Dowell 1966 skin/proximity AC-to-DC winding resistance factor
//! - 2.5-D multislice + skew + calibrated end-correction aggregator with quantitative 3-D `A-phi` escalation.

#[path = "winding_ohmic/common.rs"]
mod material;

use fs_em::{
    loss::{LossMechanism, LossOwnershipLedger, LossOwnershipReceipt, LossResolution},
    moving_conductor::{
        InductionRotorEnvelopeSpec, MovingConductorAuthority, MovingConductorError,
        MovingSlabAnalyticSpec, MqsRegimeInput, MqsRegimeLimits, MqsRegimeStatus,
        MultisliceEndCorrection, MultisliceEscalationPolicy, MultisliceEscalationStatus,
        MultisliceSliceResult, ThreeWayPowerClosureReceipt, admit_mqs_regime,
        dowell_ac_resistance_ratio, evaluate_induction_rotor_envelope, evaluate_mqs_regime,
        evaluate_multislice_skew_machine, skew_harmonic_factor, solve_moving_slab_analytic,
        verify_frame_agreement,
    },
    planar::{
        PlanarMagnetostatics,
        eddy::{
            EddyConductor, EddyControls, PlanarEddy,
            moving::{MovingEddyControls, mechanical::PlanarLorentzLoadLimits},
        },
    },
};
use fs_material::conductor::{ElectricalPropertyBasis, ResolvedConductorState};
use fs_rep_mesh::{Metric2, TriComplex2};
use material::{bundle, card, limits, linear};

const MU0: f64 = 4.0e-7 * core::f64::consts::PI;

fn moving_controls() -> MovingEddyControls {
    MovingEddyControls {
        relative_tolerance: 1.0e-11,
        absolute_residual_a_m: 1.0e-12,
        restart: 8,
        max_cycles: 50,
        max_krylov_scalars: 10_000,
        max_cell_magnetic_peclet: 20.0,
        energy_tolerance_j: 1.0e-9,
        current_balance_tolerance_a: 1.0e-9,
    }
}

fn stationary_controls() -> EddyControls {
    EddyControls {
        linear: linear(),
        energy_tolerance_j: 1.0e-9,
        current_balance_tolerance_a: 1.0e-9,
    }
}

fn build_moving_mesh_problem(mu: f64, sigma: f64, depth: f64) -> PlanarMagnetostatics {
    let vertices: Vec<[f64; 2]> = (0..3)
        .flat_map(|j| (0..4).map(move |i| [f64::from(i) * 0.02, f64::from(j) * 0.01]))
        .collect();
    let mut faces = Vec::new();
    for j in 0..2 {
        for i in 0..3 {
            let a = 4 * j + i;
            faces.extend([[a, a + 1, a + 5], [a, a + 5, a + 4]]);
        }
    }
    let mesh = TriComplex2::from_indexed_triangles(
        "jven-moving-conductor-slab",
        vertices,
        faces,
        Metric2::planar(depth).unwrap(),
    )
    .unwrap();
    let basis = ElectricalPropertyBasis::Conductivity;
    let source = card(sigma.recip(), 0.0, mu, basis);
    PlanarMagnetostatics::new(
        mesh,
        vec![bundle(&source, 300.0, basis); 12],
        limits(),
        &mut || false,
    )
    .unwrap()
}

fn all_conductors(problem: &PlanarMagnetostatics) -> Vec<EddyConductor> {
    problem
        .materials()
        .iter()
        .enumerate()
        .map(|(triangle, source)| EddyConductor {
            triangle,
            region: 1,
            conductor: ResolvedConductorState::try_from_material_with_basis(
                source.clone(),
                ElectricalPropertyBasis::Conductivity,
            )
            .unwrap(),
        })
        .collect()
}

fn exterior_zero_bc(problem: &PlanarMagnetostatics) -> Vec<(usize, f64)> {
    problem
        .mesh()
        .vertices()
        .iter()
        .enumerate()
        .filter(|(v, _)| *v != 5 && *v != 6)
        .map(|(v, _)| (v, 0.0))
        .collect()
}

#[test]
fn g1_mqs_regime_a002_monitors_and_escalation_refusals() {
    let limits = MqsRegimeLimits::default();
    // 50 Hz aluminum induction rotor, L = 0.2 m, v = 15 m/s, fine mesh h = 2 mm:
    let motor_in = MqsRegimeInput {
        frequency_hz: 50.0,
        characteristic_length_m: 0.20,
        conductor_speed_m_s: 15.0,
        conductivity_s_m: 2.5e7,
        relative_permeability: 1.0,
        relative_permittivity: 1.0,
        max_cell_diameter_m: 2.0e-3,
    };
    let ok = admit_mqs_regime(motor_in, limits).unwrap();
    assert_eq!(ok.status, MqsRegimeStatus::AdmittedMqs);
    assert!(ok.displacement_to_conduction.unwrap() < 1.0e-12);
    // Insulating airgap reports None for displacement_to_conduction (governed by electrical_size):
    let air_in = MqsRegimeInput {
        conductivity_s_m: 0.0,
        ..motor_in
    };
    let air_ok = admit_mqs_regime(air_in, limits).unwrap();
    assert!(air_ok.displacement_to_conduction.is_none());
    assert!(ok.electrical_size < 1.0e-6);
    let delta = ok.skin_depth_m.unwrap();
    assert!(
        (delta - 0.014235).abs() < 2.0e-4,
        "50 Hz aluminum skin depth should be ~14.2 mm: got {delta}"
    );
    assert!(ok.cell_magnetic_peclet < 1.0);

    // 1. High-frequency / full-wave electrical size breach -> EscalateToFullWaveOrEqs!
    let rf_in = MqsRegimeInput {
        frequency_hz: 5.0e8, // 500 MHz on 0.20 m -> L/lambda ~ 0.33 > 0.05
        ..motor_in
    };
    let rf = evaluate_mqs_regime(rf_in, limits).unwrap();
    assert!(matches!(
        rf.status,
        MqsRegimeStatus::EscalateToFullWaveOrEqs { .. }
    ));
    assert!(matches!(
        admit_mqs_regime(rf_in, limits),
        Err(MovingConductorError::MqsRegimeViolated {
            reason: "wavelength_electrical_size_exceeds_mqs_a002",
            ..
        })
    ));

    // 2. Weakly conducting dielectric displacement-current breach -> EscalateToFullWaveOrEqs!
    let eqs_in = MqsRegimeInput {
        frequency_hz: 1.0e5,
        characteristic_length_m: 0.05,
        conductor_speed_m_s: 0.0,
        conductivity_s_m: 1.0e-5, // omega*eps/sigma >> 0.01
        relative_permeability: 1.0,
        relative_permittivity: 4.0,
        max_cell_diameter_m: 1.0e-3,
    };
    assert!(matches!(
        admit_mqs_regime(eqs_in, limits),
        Err(MovingConductorError::MqsRegimeViolated {
            reason: "displacement_current_exceeds_mqs_a002",
            ..
        })
    ));

    // 3. Coarse-mesh cell Peclet breach -> MeshRefinementRequired!
    let coarse_in = MqsRegimeInput {
        max_cell_diameter_m: 0.05, // Pe_m > 1
        ..motor_in
    };
    assert!(matches!(
        evaluate_mqs_regime(coarse_in, limits).unwrap().status,
        MqsRegimeStatus::MeshRefinementRequired { .. }
    ));
}

#[test]
fn g1_moving_slab_and_team30a_induction_rotor_three_way_power_and_frame_agreement() {
    let base_slab = MovingSlabAnalyticSpec {
        thickness_m: 0.008,
        conductivity_s_m: 2.5e7,
        permeability_h_m: MU0,
        wavenumber_per_m: 20.0, // pole pitch ~ 0.157 m
        electrical_omega_rad_s: 2.0 * core::f64::consts::PI * 50.0,
        conductor_velocity_m_s: 0.0,
        surface_h_peak_a_m: 4.0e4,
        active_area_m2: 0.25,
    };
    let v_sync = base_slab.electrical_omega_rad_s / base_slab.wavenumber_per_m;

    // Locked rotor (s = 1), motoring (s = 0.06), synchronous (s = 0), and generator braking (s = -0.08):
    let locked = solve_moving_slab_analytic(base_slab).unwrap();
    assert!((locked.slip - 1.0).abs() < 1.0e-14);
    assert!(locked.mechanical_power_w.abs() < 1.0e-12);
    assert!(locked.ohmic_power_w > 0.0 && locked.thrust_force_n > 0.0);
    assert!(locked.power_closure_residual_w <= 1.0e-10 * locked.airgap_power_w);

    let motor = solve_moving_slab_analytic(MovingSlabAnalyticSpec {
        conductor_velocity_m_s: 0.94 * v_sync,
        ..base_slab
    })
    .unwrap();
    assert!(motor.ohmic_power_w > 0.0 && motor.mechanical_power_w > 0.0 && motor.airgap_power_w > 0.0);
    assert!(
        (motor.ohmic_power_w / motor.airgap_power_w - motor.slip).abs() < 1.0e-12,
        "exact slip-loss law P_ohmic / P_airgap == s must hold"
    );
    assert!(motor.power_closure_residual_w <= 1.0e-10 * motor.airgap_power_w);

    let sync = solve_moving_slab_analytic(MovingSlabAnalyticSpec {
        conductor_velocity_m_s: v_sync,
        ..base_slab
    })
    .unwrap();
    assert!(
        sync.airgap_power_w.abs() < 1.0e-12
            && sync.ohmic_power_w.abs() < 1.0e-12
            && sync.thrust_force_n.abs() < 1.0e-12
    );

    let generator = solve_moving_slab_analytic(MovingSlabAnalyticSpec {
        conductor_velocity_m_s: 1.08 * v_sync,
        ..base_slab
    })
    .unwrap();
    assert!(
        generator.airgap_power_w < 0.0
            && generator.mechanical_power_w < 0.0
            && generator.ohmic_power_w > 0.0,
        "generator braking must export electrical power (P_ag < 0) while Ohmic heat stays strictly positive!"
    );
    assert!(generator.power_closure_residual_w <= 1.0e-10 * generator.airgap_power_w.abs());

    // Exact ALE/lab-frame vs co-moving/rotating-frame equivalence on TEAM-30a-style rotor:
    let omega_e = 2.0 * core::f64::consts::PI * 60.0; // 60 Hz, 2 pole pairs -> 1800 rpm = 188.496 rad/s
    let slip_test = 0.05;
    let omega_r = (1.0 - slip_test) * (omega_e / 2.0);
    let rotor_lab = evaluate_induction_rotor_envelope(InductionRotorEnvelopeSpec {
        rotor_radius_m: 0.060,
        conducting_shell_thickness_m: 0.006,
        stack_length_m: 0.140,
        pole_pairs: 2,
        conductivity_s_m: 2.2e7,
        permeability_h_m: MU0,
        stator_omega_rad_s: omega_e,
        rotor_omega_rad_s: omega_r,
        airgap_h_peak_a_m: 3.5e4,
    })
    .unwrap();
    // Same physics transformed to co-moving rotor frame: stator wave oscillates at omega_slip = s * omega_e, rotor v = 0!
    let rotor_comoving = evaluate_induction_rotor_envelope(InductionRotorEnvelopeSpec {
        rotor_radius_m: 0.060,
        conducting_shell_thickness_m: 0.006,
        stack_length_m: 0.140,
        pole_pairs: 2,
        conductivity_s_m: 2.2e7,
        permeability_h_m: MU0,
        stator_omega_rad_s: slip_test * omega_e,
        rotor_omega_rad_s: 0.0,
        airgap_h_peak_a_m: 3.5e4,
    })
    .unwrap();
    let agree = verify_frame_agreement(
        rotor_lab.rotor_ohmic_loss_w,
        rotor_comoving.rotor_ohmic_loss_w,
        rotor_lab.torque_nm,
        rotor_comoving.torque_nm,
        1.0e-11,
    )
    .unwrap();
    assert!(agree.ohmic_rel_diff < 1.0e-12 && agree.force_rel_diff < 1.0e-12);
    assert!(rotor_lab.torque_nm > 0.0 && rotor_lab.shaft_mechanical_power_w > 0.0);
    println!(
        "JVEN_ROTOR torque_nm={:.3} ohmic_w={:.2} shaft_w={:.2} frame_ohmic_diff={:.2e} frame_torque_diff={:.2e}",
        rotor_lab.torque_nm,
        rotor_lab.rotor_ohmic_loss_w,
        rotor_lab.shaft_mechanical_power_w,
        agree.ohmic_rel_diff,
        agree.force_rel_diff
    );
}

#[test]
fn g1_planar_moving_eddy_fe_po13_power_closure_and_po2_thermal_isolation() {
    let problem = build_moving_mesh_problem(MU0, 1.5e6, 0.25);
    let bc = exterior_zero_bc(&problem);
    let initial = problem
        .solve(&[2.5e5; 12], &bc, linear(), &mut || false)
        .unwrap();
    let state = PlanarEddy::new(
        &initial,
        all_conductors(&problem),
        &[],
        &bc,
        0.0,
        stationary_controls(),
        &mut || false,
    )
    .unwrap();
    // Prescribed velocity with shear so motional EMF & Lorentz work are nontrivial!
    let velocity: Vec<[f64; 2]> = problem
        .mesh()
        .vertices()
        .iter()
        .map(|p| [1.8 + 40.0 * p[1], 0.0])
        .collect();
    let dt = 0.002;
    let cand = state
        .step_with_eulerian_velocity_candidate(
            dt,
            &velocity,
            &[0.0; 12],
            moving_controls(),
            &mut || false,
        )
        .unwrap();

    // 1. Audit PO-13 three-way power closure directly from the real MovingEddyStep!
    let closure =
        ThreeWayPowerClosureReceipt::from_planar_moving_step(cand.step(), dt, 1.0e-9).unwrap();
    assert_eq!(closure.authority, MovingConductorAuthority::DiscreteMqsEstimate);
    assert!(closure.thermal_export.ohmic_heat_j > 0.0);
    assert!(closure.closure_residual.abs() <= 1.0e-10);

    // 2. Verify Lorentz loads match mechanical_export work independently!
    let all_cells: Vec<usize> = (0..12).collect();
    let loads = cand
        .lorentz_loads(
            &all_cells,
            PlanarLorentzLoadLimits {
                max_vertices: 12,
                max_cells: 12,
            },
            &mut || false,
        )
        .unwrap();
    let vel3: Vec<[f64; 3]> = velocity.iter().map(|v| [v[0], v[1], 0.0]).collect();
    let lorentz_work_from_loads = dt * loads.power_w(&vel3, &mut || false).unwrap();
    assert!(
        (lorentz_work_from_loads - closure.mechanical_export.lorentz_mechanical_work_j).abs()
            <= 1.0e-10 * closure.thermal_export.ohmic_heat_j.max(1.0)
    );

    // 3. Export ONLY thermal_export into PO-2 LossOwnershipLedger and verify Steinmetz double-count is refused!
    let mut ledger = LossOwnershipLedger::new(1.0e-9).unwrap();
    let eddy_rcpt = closure
        .thermal_export
        .into_loss_ownership_receipt("rotor_slab.resolved_eddy", "rotor_slab");
    ledger.record(eddy_rcpt).unwrap();
    let double_count = LossOwnershipReceipt {
        loss_id: "rotor_slab.duplicate_steinmetz".to_string(),
        region_id: "rotor_slab".to_string(),
        mechanism: LossMechanism::CoreSteinmetzTotal,
        resolved_or_modelled: LossResolution::ModelledPostProcessing,
        upstream_debit_w: 1.0,
        thermal_credit_w: 1.0,
        exclusions: vec![],
    };
    assert!(ledger.record(double_count).is_err());
    let audit = ledger.audit().unwrap();
    assert!((audit.total_thermal_credit_w - closure.thermal_export.mean_ohmic_power_w).abs() < 1.0e-12);

    // 4. Zero-velocity moving step vs stationary PlanarEddy overlap agreement!
    let zero_v = vec![[0.0, 0.0]; 12];
    let mov0 = state
        .step_with_eulerian_velocity_candidate(
            dt,
            &zero_v,
            &[0.0; 12],
            moving_controls(),
            &mut || false,
        )
        .unwrap();
    let stat0 = state
        .step_to_candidate(
            dt,
            state.conductors().to_vec(),
            &[0.0; 12],
            stationary_controls(),
            &mut || false,
        )
        .unwrap();
    let stat_closure =
        ThreeWayPowerClosureReceipt::from_stationary_eddy_step(stat0.step(), dt, 1.0e-9).unwrap();
    let mov0_closure =
        ThreeWayPowerClosureReceipt::from_planar_moving_step(mov0.step(), dt, 1.0e-9).unwrap();
    let agree0 = verify_frame_agreement(
        mov0_closure.thermal_export.ohmic_heat_j,
        stat_closure.thermal_export.ohmic_heat_j,
        1.0,
        1.0,
        1.0e-9,
    )
    .unwrap();
    assert!(agree0.ohmic_rel_diff < 1.0e-10);
}

#[test]
fn g1_dowell_skin_proximity_and_25d_multislice_skew_escalation() {
    // 1. Dowell 1966 skin & proximity factor: DC limit -> 1.0, proximity scales as m^2 at high freq!
    let fr_dc = dowell_ac_resistance_ratio(1.0e-3, 10.0, 4).unwrap();
    assert!((fr_dc - 1.0).abs() < 1.0e-12);
    let fr_1 = dowell_ac_resistance_ratio(2.0e-3, 1.0e-3, 1).unwrap();
    let fr_4 = dowell_ac_resistance_ratio(2.0e-3, 1.0e-3, 4).unwrap();
    assert!(
        fr_1 > 1.8 && fr_4 > 8.5 * fr_1,
        "4-layer proximity effect must dramatically exceed 1-layer skin effect: fr_1={fr_1}, fr_4={fr_4}"
    );

    // 2. 2.5-D multislice + skew aggregation (5 slices, 1 slot pitch of a 24-slot stator = 15 deg = pi/12 rad):
    let skew_total = core::f64::consts::PI / 12.0;
    let k_skew_1 = skew_harmonic_factor(1, skew_total).unwrap();
    let k_skew_24 = skew_harmonic_factor(24, skew_total).unwrap(); // 24th slot harmonic vanishes (0.5 * 24 * pi/12 = pi -> sin(pi)=0)!
    assert!(k_skew_1 > 0.98 && k_skew_1 < 1.0);
    assert!(
        k_skew_24.abs() < 1.0e-12,
        "1-slot-pitch skew on 24-slot stator must cancel 24th slot harmonic exactly: got {k_skew_24}"
    );

    let slices: Vec<MultisliceSliceResult> = (0..5)
        .map(|k| {
            let alpha = skew_total * ((k as f64 + 0.5) / 5.0 - 0.5);
            MultisliceSliceResult {
                slice_length_m: 0.030, // total L = 0.15 m
                skew_angle_rad: alpha,
                torque_nm: 4.0 * alpha.cos(),
                active_ohmic_loss_w: 36.0,
                magnetic_energy_j: 0.18,
            }
        })
        .collect();
    let policy = MultisliceEscalationPolicy::default();
    let admitted = evaluate_multislice_skew_machine(
        &slices,
        MultisliceEndCorrection {
            airgap_diameter_m: 0.125, // L/D = 1.20 >= 0.40
            end_ohmic_loss_w: 25.0,   // 25 / 205 = 12.2% <= 25%
            end_leakage_inductance_h: 0.8e-3,
            active_inductance_h: 8.2e-3, // 8.9% <= 25%
            total_skew_rad: skew_total,
        },
        policy,
    )
    .unwrap();
    assert_eq!(admitted.authority, MovingConductorAuthority::Multislice25DEstimate);
    assert!((admitted.active_magnetic_energy_j - 0.90).abs() < 1.0e-12);
    assert_eq!(
        admitted.escalation_status,
        MultisliceEscalationStatus::AdmittedMultislice25D
    );

    // 3. Pancake short-stack triggers mandatory 3-D A-phi escalation!
    let short_slices: Vec<MultisliceSliceResult> = slices
        .iter()
        .map(|s| MultisliceSliceResult {
            slice_length_m: 0.005, // L_total = 0.025 m, D = 0.125 m => L/D = 0.20 < 0.40
            ..*s
        })
        .collect();
    let escalated = evaluate_multislice_skew_machine(
        &short_slices,
        MultisliceEndCorrection {
            airgap_diameter_m: 0.125,
            end_ohmic_loss_w: 25.0,
            end_leakage_inductance_h: 0.8e-3,
            active_inductance_h: 8.2e-3,
            total_skew_rad: skew_total,
        },
        policy,
    )
    .unwrap();
    assert!(matches!(
        escalated.escalation_status,
        MultisliceEscalationStatus::EscalateTo3DAphi {
            reason: "short_stack_aspect_ratio_requires_3d_end_fields"
        }
    ));
}

#[test]
fn e4_em_moving_conductor_end_to_end_gate() {
    // 1. A-002 MQS regime receipt on 50 Hz motor rotor.
    let limits = MqsRegimeLimits::default();
    let mqs = admit_mqs_regime(
        MqsRegimeInput {
            frequency_hz: 50.0,
            characteristic_length_m: 0.20,
            conductor_speed_m_s: 15.0,
            conductivity_s_m: 2.5e7,
            relative_permeability: 1.0,
            relative_permittivity: 1.0,
            max_cell_diameter_m: 2.0e-3,
        },
        limits,
    )
    .unwrap();
    assert_eq!(mqs.status, MqsRegimeStatus::AdmittedMqs);

    // 2. Real 2-D moving-conductor FE solve + PO-13 closure + bit-exact replay!
    let problem = build_moving_mesh_problem(MU0, 1.5e6, 0.25);
    let bc = exterior_zero_bc(&problem);
    let initial = problem
        .solve(&[2.5e5; 12], &bc, linear(), &mut || false)
        .unwrap();
    let state = PlanarEddy::new(
        &initial,
        all_conductors(&problem),
        &[],
        &bc,
        0.0,
        stationary_controls(),
        &mut || false,
    )
    .unwrap();
    let velocity: Vec<[f64; 2]> = problem
        .mesh()
        .vertices()
        .iter()
        .map(|p| [1.8 + 40.0 * p[1], 0.0])
        .collect();
    let dt = 0.002;
    let c1 = state
        .step_with_eulerian_velocity_candidate(
            dt,
            &velocity,
            &[0.0; 12],
            moving_controls(),
            &mut || false,
        )
        .unwrap();
    let c2 = state
        .step_with_eulerian_velocity_candidate(
            dt,
            &velocity,
            &[0.0; 12],
            moving_controls(),
            &mut || false,
        )
        .unwrap();
    let replay_exact = c1.step().heat_j.to_bits() == c2.step().heat_j.to_bits()
        && c1.step().mechanical_work_j.to_bits() == c2.step().mechanical_work_j.to_bits()
        && c1
            .state()
            .potential_wb_m()
            .iter()
            .zip(c2.state().potential_wb_m())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let closure =
        ThreeWayPowerClosureReceipt::from_planar_moving_step(c1.step(), dt, 1.0e-9).unwrap();
    assert!(replay_exact && closure.closure_residual.abs() <= 1.0e-10);

    // 3. TEAM-30a-style lab vs co-moving rotor frame agreement.
    let omega_e = 2.0 * core::f64::consts::PI * 60.0;
    let slip = 0.05;
    let r_lab = evaluate_induction_rotor_envelope(InductionRotorEnvelopeSpec {
        rotor_radius_m: 0.060,
        conducting_shell_thickness_m: 0.006,
        stack_length_m: 0.140,
        pole_pairs: 2,
        conductivity_s_m: 2.2e7,
        permeability_h_m: MU0,
        stator_omega_rad_s: omega_e,
        rotor_omega_rad_s: (1.0 - slip) * (omega_e / 2.0),
        airgap_h_peak_a_m: 3.5e4,
    })
    .unwrap();
    let r_com = evaluate_induction_rotor_envelope(InductionRotorEnvelopeSpec {
        rotor_radius_m: 0.060,
        conducting_shell_thickness_m: 0.006,
        stack_length_m: 0.140,
        pole_pairs: 2,
        conductivity_s_m: 2.2e7,
        permeability_h_m: MU0,
        stator_omega_rad_s: slip * omega_e,
        rotor_omega_rad_s: 0.0,
        airgap_h_peak_a_m: 3.5e4,
    })
    .unwrap();
    let frame = verify_frame_agreement(
        r_lab.rotor_ohmic_loss_w,
        r_com.rotor_ohmic_loss_w,
        r_lab.torque_nm,
        r_com.torque_nm,
        1.0e-11,
    )
    .unwrap();

    // 4. Dowell AC/DC factor + 2.5-D multislice escalation check.
    let dowell_fr = dowell_ac_resistance_ratio(2.0e-3, 1.0e-3, 4).unwrap();
    let short_ms = evaluate_multislice_skew_machine(
        &[MultisliceSliceResult {
            slice_length_m: 0.02,
            skew_angle_rad: 0.0,
            torque_nm: 8.0,
            active_ohmic_loss_w: 50.0,
            magnetic_energy_j: 0.1,
        }],
        MultisliceEndCorrection {
            airgap_diameter_m: 0.15,
            end_ohmic_loss_w: 10.0,
            end_leakage_inductance_h: 0.5e-3,
            active_inductance_h: 5.0e-3,
            total_skew_rad: 0.0,
        },
        MultisliceEscalationPolicy::default(),
    )
    .unwrap();
    assert!(matches!(
        short_ms.escalation_status,
        MultisliceEscalationStatus::EscalateTo3DAphi { .. }
    ));

    // 5. 3/3 hostile twin refusals:
    let h1 = admit_mqs_regime(
        MqsRegimeInput {
            frequency_hz: 5.0e8,
            characteristic_length_m: 0.20,
            conductor_speed_m_s: 0.0,
            conductivity_s_m: 1.0e7,
            relative_permeability: 1.0,
            relative_permittivity: 1.0,
            max_cell_diameter_m: 1.0e-3,
        },
        limits,
    )
    .is_err();
    let mut bad_step = c1.step().clone();
    bad_step.supplied_work_j += 5.0; // inject artificial power non-closure!
    let h2 = matches!(
        ThreeWayPowerClosureReceipt::from_planar_moving_step(&bad_step, dt, 1.0e-9),
        Err(MovingConductorError::PowerClosureViolated { .. })
    );
    let h3 = matches!(
        verify_frame_agreement(100.0, 125.0, 10.0, 10.0, 1.0e-3),
        Err(MovingConductorError::FrameDisagreement { .. })
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_EM_MOVING_CONDUCTOR_OK case=e4.em_moving_conductor seed=0 fe_po13_res_j={:.3e} rotor_torque_nm={:.3} frame_diff={:.2e} dowell_fr={:.3} mqs_rm={:.2} replay_exact={replay_exact} hostile_refused=3/3",
        closure.closure_residual.abs(),
        r_lab.torque_nm,
        frame.ohmic_rel_diff.max(frame.force_rel_diff),
        dowell_fr,
        mqs.magnetic_reynolds
    );
}
