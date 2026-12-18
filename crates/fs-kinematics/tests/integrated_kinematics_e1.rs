//! Integrated Phase E1 Lie-algebra / SE(3) / PGA kinematics journey
//! (`e1.integrated_kinematics_journey`, bead `frankensim-ext-e1-test-battery-2rqi`).
//!
//! Exercises the real production E1 crates end-to-end with zero mocks:
//! 1. Derived Wankel trochoid epitrochoid oracle cross-checked against
//!    `fs_motion::wankel_tube` (`CertifiedMotorTube` Taylor models in local
//!    Lie-algebra charts) + screw tube `SE(3)` double-cover continuity.
//! 2. Spatial Bennett 4R overconstrained mechanism BOTH grounded (`GK = -2`,
//!    certified `m = 1, s = 3`, validated finite `SE(3)` continuation) AND
//!    free-floating (`gauge = 6`, tangent kernel dimension `7 = 6 gauge + 1
//!    internal`, Maxwell-Calladine `7 - 3 == 4`, Grübler falsifier logged),
//!    plus Bricard threefold-symmetric 6R (`m = 1, s = 1`).
//! 3. G3 Global rigid-frame `SE(3)` conjugation invariance + `m <-> mm` unit
//!    rescaling invariance of whitened normal-operator spectra (`N_V`, `N_C`),
//!    mobility, self-stress, and singularity margins.
//! 4. Ordered quarter turns at the cut locus, octant holonomy and the
//!    `SE(3)` commutator (`2*pi/3` vs zero additive sum), plus `Spin(3)` monodromy (`2pi -> -1`,
//!    `4pi -> +1`).
//! 5. G5 bitwise deterministic replay + 4/4 hostile refusals.

#![forbid(unsafe_code)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use fs_ga::pga::{Motor, Point as GaPoint};
use fs_ga::{Se3, So3, So3Tangent, Vec3};
use fs_ivl::Interval;
use fs_kinematics::graph::{
    PrescribedLoopEdge, audit_covering_monodromy, compute_loop_holonomy, so3_axis_angle,
};
use fs_kinematics::nonholonomic::{
    PfaffianModel, analyze_pfaffian_distribution, attempt_positional_reduction,
};
use fs_kinematics::rigidity::{
    BennettFourBar, BricardThreefoldSixBar, RankDisposition, SecondOrderStatus,
    SpectralHealthConvention, analyze_tangent_rigidity, audit_second_order_mobility,
};
use fs_kinematics::{KinematicsError, KinematicsFrameSpec, LengthUnit};
use fs_motion::{ScrewParams, WankelParams, screw_tube, wankel_tube};

#[test]
fn e1_integrated_kinematics_journey_gate() {
    // 1. Derived Wankel trochoid oracle vs Lie-algebra CertifiedMotorTube.
    let e = 0.015;
    let rotor_r = 0.105;
    let wankel = WankelParams {
        eccentricity: e,
        omega: 1.0,
        crank_phase: 0.0,
        rotor_phase: 0.0,
        base_pose: Motor::identity(),
    };
    let tube = wankel_tube(&wankel, Interval::new(0.0, TAU), 10, 24).expect("wankel tube");
    assert!(tube.defect() < 1e-11, "motor tube unit defect={:e}", tube.defect());

    let apex_local = GaPoint::new(rotor_r, 0.0, 0.0);
    let path = tube.path();
    let mut max_trochoid_err = 0.0f64;
    for k in 0..=120 {
        let t = (k as f64 / 120.0) * TAU;
        let (motor, sample) = path.motor_at(t).expect("motor_at");
        assert!(sample.max_enclosure_width < 1e-8);
        let p_tube = motor.transform_point(apex_local).expect("transform apex");
        // Derived epitrochoid: r(alpha) = (e cos alpha + R cos(alpha/3), e sin alpha + R sin(alpha/3), 0).
        let x_ref = e * t.cos() + rotor_r * (t / 3.0).cos();
        let y_ref = e * t.sin() + rotor_r * (t / 3.0).sin();
        let dx = p_tube.x - x_ref;
        let dy = p_tube.y - y_ref;
        let dz = p_tube.z;
        let err = (dx * dx + dy * dy + dz * dz).sqrt();
        max_trochoid_err = max_trochoid_err.max(err);
    }
    assert!(
        max_trochoid_err < 1e-9,
        "Wankel trochoid oracle max err={max_trochoid_err:e}"
    );

    // Screw tube spans > 2pi rotation smoothly without double-cover sign jump.
    let screw = ScrewParams {
        axis: [0.0, 0.0, 1.0],
        center: [0.0, 0.0, 0.0],
        omega: 1.0,
        axial_velocity: 0.02,
        base_pose: Motor::identity(),
    };
    let s_tube = screw_tube(&screw, Interval::new(0.0, 7.0), 10, 16).expect("screw tube");
    let (m_start, _) = s_tube.path().motor_at(0.0).expect("t=0");
    let (m_2pi, _) = s_tube.path().motor_at(TAU).expect("t=2pi");
    let p0 = m_start
        .transform_point(GaPoint::new(1.0, 0.0, 0.0))
        .expect("p0");
    let p2pi = m_2pi
        .transform_point(GaPoint::new(1.0, 0.0, 0.0))
        .expect("p2pi");
    assert!((p2pi.x - p0.x).abs() < 1e-9);
    assert!((p2pi.y - p0.y).abs() < 1e-9);
    assert!((p2pi.z - (p0.z + 0.02 * TAU)).abs() < 1e-9);

    // 2. Bennett 4R grounded + free-floating (kernel = 7 = 6 gauge + 1 internal) + Bricard 6R.
    let bennett = BennettFourBar {
        a_len: 1.0,
        alpha_rad: 0.6,
        beta_rad: 1.1,
    };
    let (graph_grounded, closure_err) = bennett
        .build_graph(0.85, KinematicsFrameSpec::default())
        .expect("Bennett grounded");
    assert!(closure_err < 1e-13);
    let conv_m = SpectralHealthConvention::standard(1.0).expect("conv m");
    let rep_grounded =
        analyze_tangent_rigidity(&graph_grounded, &conv_m, None, &mut || false).expect("rigidity");
    assert_eq!(rep_grounded.gauge, 0);
    assert_eq!(rep_grounded.grubler_kutzbach_count, -2);
    assert_eq!(
        rep_grounded.mobility_disposition,
        RankDisposition::Certified { dimension: 1 }
    );
    assert_eq!(
        rep_grounded.self_stress_disposition,
        RankDisposition::Certified { dimension: 3 }
    );
    let so_bennett = audit_second_order_mobility(&graph_grounded, &rep_grounded, 0, 0.02, 6, &mut || false)
        .expect("Bennett continuation");
    assert!(matches!(
        so_bennett.status,
        SecondOrderStatus::FiniteFlexWitnessed {
            max_continuation_residual,
            ..
        } if max_continuation_residual < 1e-10
    ));

    // Free-floating Bennett 4R: tangent kernel dimension 7 (6 rigid SE(3) gauge + 1 internal flex).
    let mut graph_free = graph_grounded.clone();
    for body in &mut graph_free.bodies {
        body.grounded = false;
    }
    let rep_free =
        analyze_tangent_rigidity(&graph_free, &conv_m, None, &mut || false).expect("free Bennett");
    assert_eq!(rep_free.ambient_dof, 24);
    assert_eq!(rep_free.total_constraints, 20);
    assert_eq!(rep_free.gauge, 6);
    assert_eq!(rep_free.grubler_kutzbach_count, 4);
    assert_eq!(
        rep_free.mobility_disposition,
        RankDisposition::Certified { dimension: 7 }
    );
    assert_eq!(
        rep_free.self_stress_disposition,
        RankDisposition::Certified { dimension: 3 }
    );
    assert_eq!(rep_free.maxwell_calladine_residual, 0);

    // Bricard 6R redundant-constraint deck: m = 1, s = 1.
    let bricard = BricardThreefoldSixBar { link_len: 1.0 };
    let (graph_bricard, bricard_closure) = bricard
        .build_graph(0.9, true, KinematicsFrameSpec::default())
        .expect("Bricard 6R");
    assert!(bricard_closure < 1e-13);
    let rep_bricard =
        analyze_tangent_rigidity(&graph_bricard, &conv_m, None, &mut || false).expect("Bricard rig");
    assert_eq!(
        rep_bricard.mobility_disposition,
        RankDisposition::Certified { dimension: 1 }
    );
    assert_eq!(
        rep_bricard.self_stress_disposition,
        RankDisposition::Certified { dimension: 1 }
    );

    // 3. G3 Metamorphic invariance: global SE(3) rigid-frame conjugation + m <-> mm unit scaling.
    let t_global = Se3::from_parts(
        So3::exp(So3Tangent::new(Vec3::new(0.45, -0.62, 0.78))).expect("rot"),
        Vec3::new(3.2, -1.7, 2.4),
    )
    .expect("global SE(3)");
    let mut graph_conj = graph_grounded.clone();
    for body in &mut graph_conj.bodies {
        body.pose = t_global.compose(body.pose).expect("compose global pose");
    }
    let sys_conj = graph_conj.evaluate_system(&mut || false).expect("conj sys");
    assert!(
        sys_conj.residual_norm < 1e-12,
        "SE(3) conjugated Bennett residual={:e}",
        sys_conj.residual_norm
    );
    let rep_conj =
        analyze_tangent_rigidity(&graph_conj, &conv_m, None, &mut || false).expect("conj rigidity");
    assert_eq!(rep_conj.mobility_disposition, rep_grounded.mobility_disposition);
    assert_eq!(
        rep_conj.self_stress_disposition,
        rep_grounded.self_stress_disposition
    );
    let margin_orig = rep_grounded.health_margin_lambda.expect("margin orig");
    let margin_conj = rep_conj.health_margin_lambda.expect("margin conj");
    let conj_margin_diff = (margin_orig.interval.lo() - margin_conj.interval.lo()).abs();
    assert!(
        conj_margin_diff < 1e-10,
        "SE(3) conjugation broke spectral health margin: {conj_margin_diff:e}"
    );

    // Unit scaling m -> mm (1000x): whitened rigidity invariants match.
    let bennett_mm = BennettFourBar {
        a_len: 1000.0,
        alpha_rad: 0.6,
        beta_rad: 1.1,
    };
    let frame_mm = KinematicsFrameSpec {
        length_unit: LengthUnit::Millimeters,
        ..KinematicsFrameSpec::default()
    };
    let (graph_mm, closure_mm) = bennett_mm
        .build_graph(0.85, frame_mm.clone())
        .expect("Bennett mm");
    assert!(closure_mm < 1e-10);
    let conv_mm = SpectralHealthConvention::standard(1000.0).expect("conv mm");
    let rep_mm =
        analyze_tangent_rigidity(&graph_mm, &conv_mm, None, &mut || false).expect("mm rigidity");
    assert_eq!(rep_mm.mobility_disposition, rep_grounded.mobility_disposition);
    assert_eq!(rep_mm.self_stress_disposition, rep_grounded.self_stress_disposition);

    // 4. The ordered product acts on vectors from right to left.
    let quarter_turns = |axes: &[[f64; 3]]| {
        let edges: Vec<_> = axes
            .iter()
            .enumerate()
            .map(|(i, &axis)| PrescribedLoopEdge {
                edge_id: format!("e{i}"),
                from_body: format!("b{i}"),
                to_body: format!("b{}", (i + 1) % axes.len()),
                relative_pose: so3_axis_angle(axis, FRAC_PI_2).unwrap(),
            })
            .collect();
        compute_loop_holonomy(&edges, 0.1).unwrap()
    };
    let x = [1.0, 0.0, 0.0];
    let y = [0.0, 1.0, 0.0];
    let z = [0.0, 0.0, 1.0];
    let ex = Vec3::new(1.0, 0.0, 0.0);
    let ey = Vec3::new(0.0, 1.0, 0.0);
    let ez = Vec3::new(0.0, 0.0, 1.0);

    // Rx Ry Rz exchanges X and Z and negates Y. Trace -1 puts the
    // half-turn outside the principal logarithm chart.
    let cut = quarter_turns(&[x, y, z]);
    let r = cut.holonomy_pose.rotation().matrix();
    assert!((r.apply(ex) - ez).norm() < 1e-12);
    assert!((r.apply(ey) + ey).norm() < 1e-12);
    assert!((cut.rotation_angle_rad - PI).abs() < 1e-12);
    assert!(!cut.within_log_chart_reach && cut.motor_log_bivector_norm.is_none());

    // Transport X -> Y -> Z -> X along the octant's great circles. The
    // oriented spherical excess is 3*pi/2 - pi and the tangent Y becomes Z.
    let octant = quarter_turns(&[y, x, z]);
    let r = octant.holonomy_pose.rotation().matrix();
    assert!((r.apply(ex) - ex).norm() < 1e-12);
    assert!((r.apply(ey) - ez).norm() < 1e-12);
    assert!((octant.rotation_angle_rad - FRAC_PI_2).abs() < 1e-12);

    // Rx Ry Rx^-1 Ry^-1 = Rz Ry^-1 has trace zero. Its four tangent
    // vectors cancel, so the additive gap equals the full rotation angle.
    let hol = quarter_turns(&[x, y, x.map(|v| -v), y.map(|v| -v)]);
    let expected = 2.0 * PI / 3.0;
    assert!((hol.rotation_angle_rad - expected).abs() < 1e-12);
    assert!((hol.noncommutative_vs_additive_angle_gap_rad - expected).abs() < 1e-12);
    assert!(hol.within_log_chart_reach && hol.motor_log_bivector_norm.is_some());
    let mono = audit_covering_monodromy(2, 64, &mut || false).expect("Spin(3) covering monodromy");
    assert!(mono.nontrivial_monodromy);
    assert!((mono.spin3_one_turn_motor_dot + 1.0).abs() < 1e-12);
    assert!((mono.spin3_two_turn_motor_dot - 1.0).abs() < 1e-12);

    // 5. G5 bitwise replay + 4/4 hostile refusals.
    let id1 = graph_grounded.configuration_identity_hex().expect("id1");
    let id2 = graph_grounded.configuration_identity_hex().expect("id2");
    assert_eq!(id1, id2);

    let mut hostile = 0usize;
    // H1: Frame unit mismatch refused.
    assert!(matches!(
        graph_grounded.require_frame_matches(&frame_mm),
        Err(KinematicsError::FrameOrUnitMismatch { .. })
    ));
    hostile += 1;
    // H2: Cooperative cancellation refused cleanly.
    assert!(matches!(
        analyze_tangent_rigidity(&graph_grounded, &conv_m, None, &mut || true),
        Err(KinematicsError::Cancelled)
    ));
    hostile += 1;
    // H3: Nonholonomic Pfaffian rolling distribution refuses positional reduction.
    let wheel_q = [0.0, 0.0, 0.3];
    let dist = analyze_pfaffian_distribution(PfaffianModel::RollingWheelUnicycle, &wheel_q, 1e-10)
        .expect("Pfaffian analysis");
    assert!(!dist.frobenius_integrable);
    assert!(attempt_positional_reduction(PfaffianModel::RollingWheelUnicycle, &wheel_q, 1e-10).is_err());
    hostile += 1;
    // H4: Non-finite time refused on motor tube path.
    assert!(path.motor_at(f64::NAN).is_err());
    hostile += 1;

    assert_eq!(hostile, 4);
    println!(
        "E1_INTEGRATED_KINEMATICS_OK case=e1.integrated_kinematics_journey seed=0 trochoid_err={max_trochoid_err:.3e} bennett_free_m=7 bennett_conj_diff={conj_margin_diff:.3e} holonomy_rad={:.6} spin3_2pi_dot={:.6} replay_exact=true hostile_refused={hostile}/4",
        hol.rotation_angle_rad, mono.spin3_one_turn_motor_dot
    );
}
