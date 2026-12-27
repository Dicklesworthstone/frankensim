//! Conformance, zero-allocation, analytic-oracle, and coupled [`System`]
//! ledger-closure verification for Layer-L3 [`fs_kinematics`] and
//! [`fs_machine`] Components (beads `frankensim-rc-1109-root-3gc12.28.7` and
//! `frankensim-rc-1109-root-3gc12.28.15`).

#![deny(unsafe_code)]

#[path = "../../fs-ports/tests/component_reference/allocations.rs"]
mod allocations;

use allocations::allocations_of;
use std::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_kinematics::graph::{BranchSign, PlanarFourBar};
use fs_kinematics::joints::CamProfileLaw;
use fs_machine::elements::{RollingBearingKind, RollingBearingSpec};
use fs_machine::gears::{InvoluteGearSpec, InvolutePairSpec};
use fs_machine::{FailureModeCard, FailureModeValidityEnvelope, MachineFrameSpec};
use fs_ports::PortKind;
use fs_ports::component::Component;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_system::elements::{Damper, HeatCapacity, Mass, Motion, Spring};
use fs_system::machine_slices::{
    CamFollowerTransmission, KinematicsComponentError, MachineMonitorError, MachineMonitorState,
    PlanarFourBarTransmission, RotatingMachineMonitor,
};
use fs_system::SystemBuilder;

fn with_cx<R>(seed: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 2807,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn sample_failure_card() -> FailureModeCard {
    FailureModeCard {
        card_id: "iso281-52100-bearing-steel-v1".to_owned(),
        mode_name: "rolling_contact_fatigue".to_owned(),
        citation: "ISO 281:2007 Table 3 (AISI 52100 through-hardened steel)".to_owned(),
        validity: FailureModeValidityEnvelope {
            temp_k_range: (253.15, 393.15),
            speed_rpm_range: (0.0, 6_000.0),
            load_n_range: (10.0, 25_000.0),
        },
        primary_limit: 19_500.0,
        empirical_only: true,
    }
}

fn sample_gear_pair_20t_40t() -> InvolutePairSpec {
    // Matches examples/assemblies/involute_gear_pair.fsim: 20T/40T, m=2mm, alpha=20deg, b=15mm.
    let alpha = 20.0_f64.to_radians();
    InvolutePairSpec {
        pinion: InvoluteGearSpec {
            id: "pinion_20t".to_owned(),
            frame: MachineFrameSpec::default(),
            teeth: 20,
            module_m: 0.002,
            pressure_angle_rad: alpha,
            profile_shift: 0.0,
            addendum_coeff: 1.0,
            dedendum_coeff: 1.25,
            face_width_m: 0.015,
            is_internal: false,
        },
        wheel: InvoluteGearSpec {
            id: "wheel_40t".to_owned(),
            frame: MachineFrameSpec::default(),
            teeth: 40,
            module_m: 0.002,
            pressure_angle_rad: alpha,
            profile_shift: 0.0,
            addendum_coeff: 1.0,
            dedendum_coeff: 1.25,
            face_width_m: 0.015,
            is_internal: false,
        },
        center_distance_override_m: None,
        center_distance_tol_m: 0.0,
        tooth_thinning_m: 0.0,
    }
}

fn sample_ball_bearing() -> RollingBearingSpec {
    RollingBearingSpec {
        id: "6205_deep_groove".to_owned(),
        frame: MachineFrameSpec::default(),
        kind: RollingBearingKind::BallPointContact,
        num_elements: 9,
        pitch_diameter_m: 0.0385,
        element_diameter_m: 0.007938,
        contact_angle_rad: 0.0,
        diametral_clearance_m: 1.0e-5,
        contact_stiffness_kn: 7.5e9,
        dynamic_load_rating_n: 14_000.0,
        failure_card: sample_failure_card(),
    }
}

/// Drive one second at successively refined midpoint samples. The value
/// check catches a wrong gain even if each refinement still quarters the error.
fn motion_order<C: Component>(
    exact: f64,
    tolerance: f64,
    advance: impl Fn(&Cx<'_>, i32, f64) -> f64,
) {
    use fs_ports::component::conformance::{LadderSide, OrderGate, RefinementLadder};
    let table = fs_system::ComponentOracleTable::tracked_defaults();
    let row = table.require_validated_type::<C>().unwrap();
    let mut dts = Vec::new();
    let mut errors = Vec::new();
    with_cx(31, |cx| {
        for n in [8, 16, 32, 64] {
            let dt = 1.0 / f64::from(n);
            let actual = advance(cx, n, dt);
            dts.push(dt);
            errors.push((actual - exact).abs());
            if n == 64 {
                assert!(
                    errors[3] < tolerance,
                    "{} {actual} vs {exact}",
                    row.component
                );
                assert!((1.01 * actual - exact).abs() > tolerance);
            }
        }
    });
    println!(
        "{} reference={exact} dt={dts:?} errors={errors:?}",
        row.component
    );
    let ladder = RefinementLadder::new(dts, errors).unwrap();
    let verdict = OrderGate { theoretical: 2.0 }
        .check(&row.component, LadderSide::Primal, &ladder)
        .unwrap();
    println!("{}", verdict.json_line(true));
    assert!((verdict.fit.observed - row.observed_order).abs() < 1e-5);
}

#[test]
fn four_bar_integrated_rocker_order() {
    let bar = PlanarFourBarTransmission::new(
        PlanarFourBar {
            l1_ground: 0.24,
            l2_crank: 0.08,
            l3_coupler: 0.20,
            l4_rocker: 0.18,
        },
        BranchSign::Plus,
        1e-3,
    )
    .unwrap();
    // Solve the triangle at the fixed rocker pivot. This does not use the
    // component's crank-side assembly or its differentiated velocity ratio.
    let rocker = |theta: f64| {
        let x = 0.08 * theta.cos() - 0.24;
        let y = 0.08 * theta.sin();
        let d = x.hypot(y);
        y.atan2(x) - ((d * d + 0.18 * 0.18 - 0.20 * 0.20) / (2.0 * d * 0.18)).acos()
    };
    motion_order::<PlanarFourBarTransmission>(rocker(1.6) - rocker(0.6), 7e-6, |cx, n, dt| {
        let mut old = bar.initial_state(0.6).unwrap();
        let mut angle = 0.0;
        for _ in 0..n {
            let mut next = old;
            let mut out = [0.0; 2];
            bar.propose(&old, dt, &[1.0, -3.5], &mut next, &mut out, cx)
                .unwrap();
            angle += dt * out[1];
            old = next;
        }
        assert!((old.theta4_rad - rocker(1.6)).abs() < 1e-11);
        angle
    });
}

#[test]
fn cam_integrated_lift_order() {
    let cam = CamFollowerTransmission::new(CamProfileLaw::Polynomial345 {
        lift_m: 0.012,
        rise_angle_rad: PI,
    })
    .unwrap();
    // Bernstein form of the quintic rise with zero end velocity and acceleration.
    let lift = |theta: f64| {
        let x = theta / PI;
        let y = 1.0 - x;
        0.012 * x.powi(3) * (10.0 * y * y + 5.0 * x * y + x * x)
    };
    motion_order::<CamFollowerTransmission>(lift(1.6) - lift(0.6), 8e-8, |cx, n, dt| {
        let mut old = cam.initial_state(0.6).unwrap();
        let mut displacement = 0.0;
        for _ in 0..n {
            let mut next = old;
            let mut out = [0.0; 2];
            cam.propose(&old, dt, &[1.0, 25.0], &mut next, &mut out, cx)
                .unwrap();
            displacement += dt * out[1];
            old = next;
        }
        assert!((old.lift_m - lift(1.6)).abs() < 1e-13);
        displacement
    });
}

#[test]
fn monitor_shaft_angle_order_and_defect_frequencies() {
    let monitor = RotatingMachineMonitor::new(
        "spindle",
        sample_failure_card(),
        1200.0,
        0.0,
        Some(sample_gear_pair_20t_40t()),
        Some(sample_ball_bearing()),
    )
    .unwrap();
    // Only the accumulated angle has an integration order. Feed midpoint
    // angular speed 120 + 20 sin(t) rad/s on [0, 1].
    let exact = 120.0 + 20.0 * (1.0 - 1.0_f64.cos());
    motion_order::<RotatingMachineMonitor>(exact, 1e-4, |cx, n, dt| {
        let mut old = MachineMonitorState::new(300.0);
        for i in 0..n {
            let omega = 120.0 + 20.0 * ((f64::from(i) + 0.5) * dt).sin();
            let mut new = old;
            monitor
                .propose(&old, dt, &[omega, 300.0], &mut new, &mut [0.0; 2], cx)
                .unwrap();
            old = new;
        }
        old.shaft_angle_rad
    });
    // Tooth and ball pass rates are algebraic, with zero contact angle.
    with_cx(32, |cx| {
        let old = MachineMonitorState::new(300.0);
        let mut state = old;
        monitor
            .propose(
                &old,
                0.1,
                &[60.0 * PI, 300.0],
                &mut state,
                &mut [0.0; 2],
                cx,
            )
            .unwrap();
        let d = monitor.emit_diagnostics(&state, cx).unwrap();
        let ratio = 0.007938 / 0.0385;
        for (label, expected_hz) in [
            ("GMF_1X", 600.0),
            ("BPFO", 135.0 * (1.0 - ratio)),
            ("BPFI", 135.0 * (1.0 + ratio)),
        ] {
            let line = d
                .combined_spectrum
                .components
                .iter()
                .find(|c| c.label == label)
                .unwrap();
            let hz = line.shaft_order * state.last_speed_rpm / 60.0;
            assert!(
                (hz - expected_hz).abs() < 1e-10,
                "{label} {hz} vs {expected_hz} Hz"
            );
        }
    });
}

#[test]
fn planar_four_bar_conformance_zero_alloc_power_invariance_and_coupled_system() {
    // Grashof crank-rocker: s + l = 0.08 + 0.24 = 0.32 < p + q = 0.20 + 0.18 = 0.38.
    let linkage = PlanarFourBar {
        l1_ground: 0.24,
        l2_crank: 0.08,
        l3_coupler: 0.20,
        l4_rocker: 0.18,
    };
    let comp = PlanarFourBarTransmission::new(linkage, BranchSign::Plus, 1.0e-3)
        .expect("valid Grashof crank-rocker");
    let s0 = comp.initial_state(0.6).expect("initial state at 0.6 rad");
    let stale = comp.initial_state(1.9).expect("stale state at 1.9 rad");
    let inputs = [12.0, -3.5];

    // 1. Full fs-ports Component v1 conformance, analytic PortTangent, zero-alloc propose, codec
    with_cx(10, |cx| {
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 0.005,
            inputs: &inputs,
        };
        check_component(&comp, &case, cx).expect("PlanarFourBarTransmission check_component");
        check_port_tangent(&comp, &case, 1e-6, 1e-5, cx)
            .expect("PlanarFourBarTransmission check_port_tangent");
        check_zero_alloc_propose(&comp, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("PlanarFourBarTransmission zero-alloc propose");
    });
    let mut words = Vec::new();
    assert!(comp.encode_state(&s0, &mut words));
    assert_eq!(comp.decode_state(&words), Some(s0));

    // 2. Planted negative control: non-Grashof infeasible crank pose refuses fail-closed
    let non_grashof = PlanarFourBar {
        l1_ground: 0.50,
        l2_crank: 0.10,
        l3_coupler: 0.10,
        l4_rocker: 0.10,
    };
    let bad = PlanarFourBarTransmission::new(non_grashof, BranchSign::Plus, 1.0e-3)
        .expect("positive lengths validate");
    assert!(
        matches!(
            bad.initial_state(PI),
            Err(KinematicsComponentError::Kinematics(_))
        ),
        "infeasible non-Grashof configuration must refuse fail-closed"
    );

    // 3. Coupled multi-body System: crank flywheel -> four-bar linkage -> rocker flywheel + damper
    let build_and_run = |seed: u64| {
        let crank_mass =
            Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.04).expect("crank inertia");
        let rocker_damper =
            Damper::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.08).expect("rocker drag");
        let ambient_sink = HeatCapacity::new(500.0).expect("ambient sink");

        let mut b = SystemBuilder::new();
        let n_crank = b
            .add_with_tangent(
                "crank",
                crank_mass,
                Motion {
                    position_m: 0.6,
                    velocity_m_s: 10.0,
                },
            )
            .expect("crank");
        let n_four_bar = b
            .add_with_tangent("four_bar", comp.clone(), s0)
            .expect("four_bar");
        let n_damper = b
            .add_with_tangent("rocker_damper", rocker_damper, ())
            .expect("damper");
        let n_sink = b
            .add_with_tangent("ambient", ambient_sink, 293.15)
            .expect("sink");

        let p_crank = b.port(n_crank, "p").expect("crank.p");
        let p_fb_in = b.port(n_four_bar, "crank").expect("four_bar.crank");
        let p_fb_out = b.port(n_four_bar, "rocker").expect("four_bar.rocker");
        let p_damp_a = b.port(n_damper, "a").expect("damper.a");
        let p_damp_b = b.port(n_damper, "b").expect("damper.b");
        let p_damp_h = b.port(n_damper, "heat").expect("damper.heat");
        let p_sink_h = b.port(n_sink, "heat").expect("sink.heat");

        b.bond(p_crank, p_fb_in).expect("bond crank -> four_bar");
        b.bond(p_fb_out, p_damp_a).expect("bond four_bar -> damper");
        b.boundary(p_damp_b, Box::new(|_, _, out| out[0] = 0.0))
            .expect("ground damper.b");
        b.bond(p_damp_h, p_sink_h).expect("bond damper.heat -> sink");

        let mut sys = b.seal().expect("four-bar System must seal cleanly");
        assert!(sys.guess(sys.port(n_damper, "heat").expect("dh"), &[293.15]));
        with_cx(seed, |cx| {
            for _ in 0..80 {
                let rep = sys.step(0.002, cx).expect("step must succeed");
                assert!(rep.dt_s > 0.0, "step must advance");
            }
        });
        let final_state = *sys
            .state::<fs_system::machine_slices::FourBarLinkageState>(n_four_bar)
            .expect("four_bar state");
        let final_crank = *sys.state::<Motion>(n_crank).expect("crank state");
        let energy_res = sys.ledger().energy_residual_j();
        let entropy_gen = sys.ledger().entropy_generated_j_per_k();
        (final_state, final_crank, energy_res, entropy_gen)
    };

    let (st1, crank1, e1, s1) = build_and_run(42);
    let (st2, crank2, e2, s2) = build_and_run(42);
    // Bit-exact deterministic replay
    assert_eq!(st1, st2);
    assert_eq!(crank1, crank2);
    assert_eq!(e1.to_bits(), e2.to_bits());
    assert_eq!(s1.to_bits(), s2.to_bits());

    // Analytic closed-form loop-closure verification at final state
    let oracle = linkage
        .assemble_analytic(st1.theta2_rad, BranchSign::Plus)
        .expect("oracle at final crank angle");
    assert!(
        oracle.loop_residual_m < 1.0e-12,
        "loop closure residual too large: {}",
        oracle.loop_residual_m
    );
    assert!((st1.theta3_rad - oracle.theta3_rad).abs() < 1.0e-12);
    assert!((st1.theta4_rad - oracle.theta4_rad).abs() < 1.0e-12);

    // Non-input emergent physics: rocker damping slows crank and First/Second Laws close tightly
    assert!(
        crank1.velocity_m_s < 10.0 && crank1.velocity_m_s > 0.0,
        "coupled four-bar rocker damping must decelerate crank smoothly, got {}",
        crank1.velocity_m_s
    );
    assert!(
        e1.abs() < 1.0e-9,
        "First Law energy defect too large: {e1}"
    );
    assert!(
        s1 >= -1.0e-14,
        "Second Law violated: {s1}"
    );
}

#[test]
fn cam_follower_conformance_zero_alloc_and_coupled_spring_system() {
    let profile = CamProfileLaw::Polynomial345 {
        lift_m: 0.012,
        rise_angle_rad: PI,
    };
    let comp = CamFollowerTransmission::new(profile).expect("valid 3-4-5 cam profile");
    let s0 = comp.initial_state(0.8).expect("initial cam state");
    let stale = comp.initial_state(2.1).expect("stale cam state");
    let inputs = [15.0, 25.0];

    with_cx(20, |cx| {
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 0.002,
            inputs: &inputs,
        };
        check_component(&comp, &case, cx).expect("CamFollowerTransmission check_component");
        check_port_tangent(&comp, &case, 1e-6, 1e-5, cx)
            .expect("CamFollowerTransmission check_port_tangent");
        check_zero_alloc_propose(&comp, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("CamFollowerTransmission zero-alloc propose");
    });

    // Coupled cam shaft inertia + cam follower + return spring -> exact energy exchange (zero loss!)
    let cam_mass =
        Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.02).expect("cam inertia");
    let return_spring =
        Spring::in_domain(PortKind::MechanicalForceVelocity, 1_500.0, 0.0).expect("return spring");
    let mut b = SystemBuilder::new();
    let n_cam = b
        .add_with_tangent(
            "cam_shaft",
            cam_mass,
            Motion {
                position_m: 0.2,
                velocity_m_s: 12.0,
            },
        )
        .expect("cam");
    let n_tr = b
        .add_with_tangent(
            "cam_follower",
            comp.clone(),
            comp.initial_state(0.2).expect("start state"),
        )
        .expect("cam_follower");
    let n_spring = b
        .add_with_tangent("return_spring", return_spring, 0.0)
        .expect("spring");
    let p_cam = b.port(n_cam, "p").expect("cam.p");
    let p_tr_in = b.port(n_tr, "cam").expect("tr.cam");
    let p_tr_out = b.port(n_tr, "follower").expect("tr.follower");
    let p_sp_a = b.port(n_spring, "a").expect("spring.a");
    let p_sp_b = b.port(n_spring, "b").expect("spring.b");
    b.bond(p_cam, p_tr_in).expect("bond cam -> tr");
    b.bond(p_tr_out, p_sp_a).expect("bond tr -> spring");
    b.boundary(p_sp_b, Box::new(|_, _, out| out[0] = 0.0))
        .expect("ground spring.b");

    let mut sys = b.seal().expect("cam-spring System must seal cleanly");
    with_cx(99, |cx| {
        for _ in 0..40 {
            let rep = sys.step(0.001, cx).expect("cam step must succeed");
            assert!(rep.dt_s > 0.0);
        }
    });
    assert!(
        sys.ledger().energy_residual_j().abs() < 1.0e-9,
        "lossless cam-spring First Law defect: {}",
        sys.ledger().energy_residual_j()
    );
}

#[test]
fn rotating_machine_monitor_conformance_diagnostics_and_fail_closed_envelope() {
    let monitor = RotatingMachineMonitor::new(
        "gearbox_spindle_1",
        sample_failure_card(),
        1_200.0,
        0.0,
        Some(sample_gear_pair_20t_40t()),
        Some(sample_ball_bearing()),
    )
    .expect("valid gearbox + bearing monitor");

    // Verify Law-of-Gearing geometry matches 20T/40T involute_gear_pair.fsim
    let geom = monitor.gear_geometry().expect("gear geometry cached");
    assert!((geom.ideal_ratio_mag - 2.0).abs() < 1.0e-12);
    assert!((geom.signed_velocity_ratio + 0.5).abs() < 1.0e-12);
    assert!(geom.transverse_contact_ratio > 1.5);
    assert!(geom.pinion_undercut_margin > 0.0);

    // 1. Full fs-ports Component conformance + zero-alloc propose + codec
    let s0 = MachineMonitorState::new(305.0);
    let stale = MachineMonitorState {
        shaft_angle_rad: 12.0,
        last_speed_rpm: 900.0,
        peak_speed_rpm: 1_200.0,
        last_temp_k: 320.0,
        peak_temp_k: 330.0,
    };
    let inputs = [150.0, 315.0]; // 150 rad/s (~1432 rpm), 315 K — inside card envelope
    with_cx(30, |cx| {
        let case = Case {
            state: &s0,
            stale: &stale,
            dt_s: 0.005,
            inputs: &inputs,
        };
        check_component(&monitor, &case, cx).expect("RotatingMachineMonitor check_component");
        check_port_tangent(&monitor, &case, 1e-6, 1e-5, cx)
            .expect("RotatingMachineMonitor check_port_tangent");
        check_zero_alloc_propose(&monitor, &case, 2, 10, |f| allocations_of(f), cx)
            .expect("RotatingMachineMonitor zero-alloc propose");
    });

    // 2. Coupled System: spinning rotor + viscous bearing + housing + live monitor
    let rotor =
        Mass::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.05).expect("rotor inertia");
    let bearing_drag =
        Damper::in_domain(PortKind::RotationalTorqueAngularVelocity, 0.02).expect("bearing drag");
    let housing = HeatCapacity::new(80.0).expect("aluminum housing");

    let mut b = SystemBuilder::new();
    let n_rotor = b
        .add_with_tangent(
            "rotor",
            rotor,
            Motion {
                position_m: 0.0,
                velocity_m_s: 180.0, // ~1719 rpm, well inside [0, 6000] rpm
            },
        )
        .expect("rotor");
    let n_drag = b
        .add_with_tangent("bearing_drag", bearing_drag, ())
        .expect("drag");
    let n_housing = b
        .add_with_tangent("housing", housing, 313.15)
        .expect("housing");
    let n_mon = b
        .add_with_tangent("monitor", monitor.clone(), MachineMonitorState::new(313.15))
        .expect("monitor");

    let p_rot = b.port(n_rotor, "p").expect("rotor.p");
    let p_drag_a = b.port(n_drag, "a").expect("drag.a");
    let p_drag_b = b.port(n_drag, "b").expect("drag.b");
    let p_drag_h = b.port(n_drag, "heat").expect("drag.heat");
    let p_hous_h = b.port(n_housing, "heat").expect("housing.heat");
    let p_mon_s = b.port(n_mon, "shaft").expect("mon.shaft");
    let p_mon_h = b.port(n_mon, "housing").expect("mon.housing");

    b.common_flow(p_rot, &[p_drag_a, p_mon_s])
        .expect("common_flow rotor/drag/monitor");
    b.boundary(p_drag_b, Box::new(|_, _, out| out[0] = 0.0))
        .expect("ground drag.b");
    b.common_effort(p_hous_h, &[p_drag_h, p_mon_h])
        .expect("common_effort housing/drag/monitor");

    let mut sys = b.seal().expect("monitored rotor System must seal cleanly");
    assert!(sys.guess(sys.port(n_drag, "heat").expect("dh"), &[313.15]));
    assert!(sys.guess(sys.port(n_mon, "housing").expect("mh"), &[313.15]));
    with_cx(77, |cx| {
        for _ in 0..50 {
            let rep = sys.step(0.01, cx).expect("monitored step must succeed");
            assert!(rep.dt_s > 0.0);
        }
        let st = *sys
            .state::<MachineMonitorState>(n_mon)
            .expect("monitor state");
        let diag = monitor
            .emit_diagnostics(&st, cx)
            .expect("diagnostics must succeed inside validity envelope");
        assert!(diag.bearing_evaluation.is_some());
        assert!(
            diag.combined_spectrum
                .components
                .iter()
                .any(|c| c.label == "GMF_1X" && (c.shaft_order - 20.0).abs() < 1e-12),
            "GMF_1X order must equal 20T pinion tooth count"
        );
        assert!(
            diag.combined_spectrum
                .components
                .iter()
                .any(|c| c.label == "BPFO"),
            "bearing defect order BPFO must be emitted"
        );
        assert_eq!(diag.receipt.output_digest_hex.len(), 64);
        assert_eq!(
            diag.receipt.card_provenance_hex.as_deref(),
            Some(diag.card_provenance_hex.as_str())
        );
    });

    // 3. Planted negative controls: overspeed (> 6000 rpm) & over-temp (> 393.15 K) refuse fail-closed!
    with_cx(88, |cx| {
        let mut next = s0;
        let mut out = [0.0; 2];
        let overspeed_err = monitor.propose(&s0, 0.01, &[700.0, 315.0], &mut next, &mut out, cx);
        assert!(
            matches!(
                overspeed_err,
                Err(MachineMonitorError::EnvelopeViolation {
                    axis: "speed_rpm",
                    ..
                })
            ),
            "overspeed (~6685 rpm > 6000 rpm) must refuse fail-closed, got {overspeed_err:?}"
        );

        let overtemp_err = monitor.propose(&s0, 0.01, &[100.0, 420.0], &mut next, &mut out, cx);
        assert!(
            matches!(
                overtemp_err,
                Err(MachineMonitorError::EnvelopeViolation { axis: "temp_k", .. })
            ),
            "over-temperature (420 K > 393.15 K) must refuse fail-closed, got {overtemp_err:?}"
        );
    });
}

#[cfg(feature = "slices")]
#[test]
fn product_registry_lowers_four_bar_and_cam_follower_by_default() {
    use fs_system::lowering::owners::machine_slices::{
        CAM_FOLLOWER_COMPONENT, CAM_FOLLOWER_FAMILY, PLANAR_FOUR_BAR_COMPONENT,
        PLANAR_FOUR_BAR_FAMILY, ROTATING_MACHINE_MONITOR_COMPONENT,
        ROTATING_MACHINE_MONITOR_FAMILY, register_machine_slice_components,
    };
    use fs_system::lowering::{InterfaceKindTag, InterfaceLoweringKey, LoweringRegistry};

    let mut registry = LoweringRegistry::with_kernel_defaults();
    register_machine_slice_components(&mut registry)
        .expect("machine_slices lowering registration must succeed cleanly");

    for (family, expected_comps) in [
        (
            PLANAR_FOUR_BAR_FAMILY,
            vec![
                PLANAR_FOUR_BAR_COMPONENT.to_owned(),
                "fs_system::elements::Spring".to_owned(),
            ],
        ),
        (
            CAM_FOLLOWER_FAMILY,
            vec![
                CAM_FOLLOWER_COMPONENT.to_owned(),
                "fs_system::elements::Spring".to_owned(),
            ],
        ),
        (
            ROTATING_MACHINE_MONITOR_FAMILY,
            vec![ROTATING_MACHINE_MONITOR_COMPONENT.to_owned()],
        ),
    ] {
        let key = InterfaceLoweringKey::new(InterfaceKindTag::MechanicalContact, family);
        assert!(
            registry.registered_interface_keys().contains(&&key),
            "registry must lower {family}"
        );
        let comps = registry
            .declared_components()
            .get(&format!("interface:{key}"))
            .expect("declared component entry for machine_slices interface");
        assert_eq!(comps, &expected_comps);
    }
    assert!(
        registry
            .oracle_table()
            .require_validated(ROTATING_MACHINE_MONITOR_COMPONENT)
            .is_ok(),
        "RotatingMachineMonitor oracle row must be validated"
    );
}

#[cfg(feature = "slices")]
#[test]
fn machine_slices_lowering_enforces_explicit_si_parameters_and_zero_silent_defaults() {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use fs_matdb::{
        ClaimSet, InterfaceSystemCard, MaterialStateId, NormalizedMaterialCardPack, SurfaceSpec,
        SystemContext,
    };
    use fs_qty::{Dims, QtyAny};
    use fs_scenario::assembly::draft::{
        DraftAssembly, DraftAssemblyInput, DraftEnvironment, DraftGeometrySource,
        DraftInitialState, DraftInterfaceDecl, DraftInterfaceKind, DraftPartDecl, DraftPartKind,
        FidelityErrorBudget, FidelityPolicy, FidelityRung, JointDecl, JointKind, PhysicsDomain,
        PrimitiveShape, StepPolicy, TimePlan, TimeScheme,
    };
    use fs_scenario::assembly::{MaterialRef, ParameterKey, ReferenceState};
    use fs_scenario::{EntityCatalog, EntityDeclaration, FrameId, InterfacePair, Scenario};
    use fs_system::lowering::owners::machine_slices::{
        PLANAR_FOUR_BAR_FAMILY, ROTATING_MACHINE_MONITOR_FAMILY,
        register_machine_slice_components,
    };
    use fs_system::lowering::{CardStore, LoweringError, LoweringRegistry, ParameterSource};

    const LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);
    const TIME: Dims = Dims([0, 0, 1, 0, 0, 0]);
    const RATE: Dims = Dims([0, 0, -1, 0, 0, 0]);
    const VEL: Dims = Dims([1, 0, -1, 0, 0, 0]);
    const TEMP: Dims = Dims([0, 0, 0, 1, 0, 0]);
    const FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);
    const ROT_STIFF: Dims = Dims([2, 1, -2, 0, 0, 0]);

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates")
        .parent()
        .expect("workspace root")
        .to_path_buf();
    let load_card = |file: &str| {
        let bytes = std::fs::read(repo_root.join("examples/assemblies/packs").join(file))
            .expect("read pack");
        NormalizedMaterialCardPack::from_bytes(&bytes)
            .expect("decode pack")
            .card()
            .clone()
    };
    let mk_iface_card = |medium: &str| {
        let surf = |chem: &str| SurfaceSpec {
            material: MaterialStateId {
                chemistry: chem.to_owned(),
                phase: "wrought".to_owned(),
                process: "ground".to_owned(),
                revision: 0,
            },
            texture_frame: "ground".to_owned(),
        };
        InterfaceSystemCard::assemble(
            surf("steel"),
            surf("steel"),
            SystemContext {
                medium: medium.to_owned(),
                third_body: None,
                environment: "air".to_owned(),
                history: "run-in".to_owned(),
            },
            ClaimSet::new(),
            Vec::new(),
        )
        .expect("interface card")
    };

    let mut cards = CardStore::new();
    let steel = cards.insert_material(load_card("steel-music-wire-heptonstall-ligo-p1400229.fsmcdpk"));
    let alum = cards.insert_material(load_card("aluminum-pure-thermal-nbs-c447.fsmcdpk"));
    let fb_card = cards
        .insert_interface(PLANAR_FOUR_BAR_FAMILY, mk_iface_card("four-bar-test"))
        .expect("insert four-bar card");
    let mon_card = cards
        .insert_interface(
            ROTATING_MACHINE_MONITOR_FAMILY,
            mk_iface_card("monitor-test"),
        )
        .expect("insert monitor card");

    let kv = |name: &str, value: f64, dims: Dims| (ParameterKey::new(name, dims), QtyAny::new(value, dims));

    let valid_fb_state = || {
        vec![
            kv("l1_ground", 0.24, LENGTH),
            kv("l2_crank", 0.08, LENGTH),
            kv("l3_coupler", 0.20, LENGTH),
            kv("l4_rocker", 0.18, LENGTH),
            kv("initial_crank_angle", 0.6, Dims::NONE),
            kv("branch_sign", 1.0, Dims::NONE),
            kv("coupler_stiffness", 2_000.0, ROT_STIFF),
        ]
    };
    let valid_mon_state = || {
        vec![
            kv("temp_k_min", 253.15, TEMP),
            kv("temp_k_max", 393.15, TEMP),
            kv("speed_min", 0.0, RATE),
            kv("speed_max", 628.318_530_717_958_7, RATE),
            kv("load_n_min", 10.0, FORCE),
            kv("load_n_max", 25_000.0, FORCE),
            kv("primary_limit_n", 19_500.0, FORCE),
            kv("nominal_radial_load_n", 1_200.0, FORCE),
            kv("nominal_axial_load_n", 0.0, FORCE),
            kv("ambient_temp_k", 293.15, TEMP),
            kv("pinion_teeth", 20.0, Dims::NONE),
            kv("gear_teeth", 40.0, Dims::NONE),
            kv("module_m", 0.002, LENGTH),
            kv("face_width_m", 0.015, LENGTH),
            kv("pressure_angle_rad", 20.0_f64.to_radians(), Dims::NONE),
            kv("bearing_elements", 9.0, Dims::NONE),
            kv("bearing_pitch_diameter_m", 0.0385, LENGTH),
            kv("bearing_element_diameter_m", 0.007938, LENGTH),
            kv("bearing_contact_angle_rad", 0.0, Dims::NONE),
            kv("bearing_diametral_clearance_m", 1.0e-5, LENGTH),
            kv("bearing_contact_stiffness_n_per_m3_2", 7.5e9, Dims::NONE),
            kv("bearing_dynamic_load_rating_n", 14_000.0, FORCE),
        ]
    };

    let build_and_lower = |fb_state: Vec<(ParameterKey, QtyAny)>,
                           mon_state: Vec<(ParameterKey, QtyAny)>| {
        let mut catalog = EntityCatalog::new();
        let root = catalog
            .declare(EntityDeclaration::assembly("four_bar_neg_ctrl"))
            .unwrap();
        let crank = catalog
            .declare(EntityDeclaration::part(root, "crank"))
            .unwrap();
        let rocker = catalog
            .declare(EntityDeclaration::part(root, "rocker"))
            .unwrap();
        let housing = catalog
            .declare(EntityDeclaration::part(root, "housing"))
            .unwrap();
        let crank_face = catalog
            .declare(EntityDeclaration::surface(crank, "crank_face"))
            .unwrap();
        let rocker_face = catalog
            .declare(EntityDeclaration::surface(rocker, "rocker_face"))
            .unwrap();
        let housing_face = catalog
            .declare(EntityDeclaration::surface(housing, "housing_face"))
            .unwrap();
        let fb_ent = catalog
            .declare(EntityDeclaration::interface(
                root,
                "four_bar",
                InterfacePair::ordered(crank_face, rocker_face),
            ))
            .unwrap();
        let mon_ent = catalog
            .declare(EntityDeclaration::interface(
                root,
                "spindle_monitor",
                InterfacePair::ordered(crank_face, housing_face),
            ))
            .unwrap();

        let mat = |card| {
            vec![MaterialRef {
                card,
                query_point: vec![kv("T", 293.15, TEMP)],
                frame: FrameId(0),
                layer: None,
                unknown: Vec::new(),
            }]
        };
        let fid = || FidelityPolicy {
            rungs: vec![FidelityRung::Lumped],
            error_budget: FidelityErrorBudget {
                relative_tol: 1.0e-6,
                absolute_tol: QtyAny::dimensionless(1.0e-12),
                max_work_units: Some(1_000_000),
            },
        };
        let box_prim = |x, y, z| {
            DraftGeometrySource::Primitive(PrimitiveShape::Box {
                lx: QtyAny::new(x, LENGTH),
                ly: QtyAny::new(y, LENGTH),
                lz: QtyAny::new(z, LENGTH),
            })
        };
        let rigid_init = |x, wz| DraftInitialState {
            position: [
                QtyAny::new(x, LENGTH),
                QtyAny::new(0.0, LENGTH),
                QtyAny::new(0.0, LENGTH),
            ],
            orientation: [1.0, 0.0, 0.0, 0.0],
            linear_velocity: [QtyAny::new(0.0, VEL); 3],
            angular_velocity: [
                QtyAny::new(0.0, RATE),
                QtyAny::new(0.0, RATE),
                QtyAny::new(wz, RATE),
            ],
            temperature: None,
            fission_power: None,
        };

        let mut env = DraftEnvironment::earth_lab_air();
        env.base.ambient_temperature = QtyAny::new(293.15, TEMP);
        let input = DraftAssemblyInput {
            name: "four_bar_neg_ctrl".into(),
            root,
            catalog,
            reference_state: Some(ReferenceState::Assembled),
            environment: env,
            time_plan: TimePlan {
                horizon: QtyAny::new(0.05, TIME),
                step_policy: StepPolicy::Fixed {
                    dt: QtyAny::new(0.002, TIME),
                },
                default_sample_rate: QtyAny::new(500.0, RATE),
                scheme: TimeScheme::BackwardEuler,
            },
            parts: vec![
                DraftPartDecl {
                    name: "crank".into(),
                    entity: crank,
                    kind: DraftPartKind::RigidBody,
                    geometry: box_prim(0.08, 0.08, 0.02),
                    materials: mat(steel),
                    physics: [PhysicsDomain::Mechanics].into(),
                    fidelity: fid(),
                    uncertainty: Vec::new(),
                    initial: Some(rigid_init(0.0, 12.0)),
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "rocker".into(),
                    entity: rocker,
                    kind: DraftPartKind::RigidBody,
                    geometry: box_prim(0.08, 0.08, 0.02),
                    materials: mat(steel),
                    physics: [PhysicsDomain::Mechanics].into(),
                    fidelity: fid(),
                    uncertainty: Vec::new(),
                    initial: Some(rigid_init(0.24, 0.0)),
                    nuclear_data: None,
                    gravcomp: None,
                },
                DraftPartDecl {
                    name: "housing".into(),
                    entity: housing,
                    kind: DraftPartKind::Solid,
                    geometry: box_prim(0.10, 0.08, 0.04),
                    materials: mat(alum),
                    physics: [PhysicsDomain::Thermal].into(),
                    fidelity: fid(),
                    uncertainty: Vec::new(),
                    initial: None,
                    nuclear_data: None,
                    gravcomp: None,
                },
            ],
            joints: vec![
                JointDecl {
                    name: "crank_pivot".into(),
                    parent: root,
                    child: crank,
                    frame: FrameId(0),
                    kind: JointKind::Revolute,
                    axis: [0.0, 0.0, 1.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: None,
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
                JointDecl {
                    name: "rocker_pivot".into(),
                    parent: root,
                    child: rocker,
                    frame: FrameId(0),
                    kind: JointKind::Revolute,
                    axis: [0.0, 0.0, 1.0],
                    pitch: None,
                    limits: None,
                    damping: None,
                    stiffness: None,
                    spring: None,
                    rest: None,
                    armature: None,
                    frictionloss: None,
                },
            ],
            gear_meshes: Vec::new(),
            interfaces: vec![
                DraftInterfaceDecl {
                    name: "four_bar".into(),
                    entity: fb_ent,
                    feature_a: crank_face,
                    feature_b: rocker_face,
                    kind: DraftInterfaceKind::MechanicalContact {
                        law_card: fb_card,
                        third_body: None,
                        state: fb_state,
                    },
                },
                DraftInterfaceDecl {
                    name: "spindle_monitor".into(),
                    entity: mon_ent,
                    feature_a: crank_face,
                    feature_b: housing_face,
                    kind: DraftInterfaceKind::MechanicalContact {
                        law_card: mon_card,
                        third_body: None,
                        state: mon_state,
                    },
                },
            ],
            sources: Vec::new(),
            controllers: Vec::new(),
            probes: Vec::new(),
        };

        let scenario = Scenario::new("four_bar_neg_ctrl", 42, input.environment.base.clone());
        let draft = DraftAssembly::admit(input, &scenario).expect("admit draft");
        let mut reg = LoweringRegistry::with_kernel_defaults();
        register_machine_slice_components(&mut reg).expect("register machine slices");
        reg.lower(&draft, &cards)
    };

    // 1. Positive control: full explicit SI assembly lowers cleanly and EVERY
    //    recorded DeclaredField matches an actually-declared `:query-at` key.
    let fb_keys: BTreeSet<String> = valid_fb_state().into_iter().map(|(k, _)| k.name).collect();
    let mon_keys: BTreeSet<String> = valid_mon_state().into_iter().map(|(k, _)| k.name).collect();
    let lowered = build_and_lower(valid_fb_state(), valid_mon_state())
        .expect("explicit SI four-bar + monitor assembly must lower cleanly");
    for (iface_name, declared_keys) in [
        ("four_bar", &fb_keys),
        ("spindle_monitor", &mon_keys),
    ] {
        let rec = lowered
            .receipt
            .interfaces
            .iter()
            .find(|c| c.interface_name == iface_name)
            .unwrap_or_else(|| panic!("missing lowering receipt for interface {iface_name}"));
        let recorded: BTreeSet<String> = rec
            .parameter_sources
            .iter()
            .filter_map(|p| match &p.source {
                ParameterSource::DeclaredAssemblyField { field, .. } => {
                    field.strip_prefix("state.").map(str::to_owned)
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            &recorded, declared_keys,
            "every DeclaredAssemblyField provenance record on {iface_name} must exactly match declared `:query-at` keys (no phantom defaults)"
        );
    }

    // 2. Planted negative controls: omitting ANY required physical parameter
    //    (including EffortIn `coupler_stiffness`, nominal loads, ambient temp,
    //    gear pressure angle, bearing clearance/contact angle) or passing
    //    dimensionless `speed_max` MUST refuse fail-closed!
    for omit_fb in ["coupler_stiffness", "initial_crank_angle", "branch_sign"] {
        let mut st = valid_fb_state();
        st.retain(|(k, _)| k.name != omit_fb);
        let err = build_and_lower(st, valid_mon_state())
            .err()
            .unwrap_or_else(|| panic!("omitting four-bar `{omit_fb}` must fail closed"));
        assert!(
            matches!(err, LoweringError::Invalid { .. }),
            "expected LoweringError::Invalid when omitting `{omit_fb}`, got {err:?}"
        );
    }

    for omit_mon in [
        "nominal_radial_load_n",
        "nominal_axial_load_n",
        "ambient_temp_k",
        "pressure_angle_rad",
        "bearing_contact_angle_rad",
        "bearing_diametral_clearance_m",
        "bearing_contact_stiffness_n_per_m3_2",
        "bearing_dynamic_load_rating_n",
    ] {
        let mut st = valid_mon_state();
        st.retain(|(k, _)| k.name != omit_mon);
        let err = build_and_lower(valid_fb_state(), st)
            .err()
            .unwrap_or_else(|| panic!("omitting monitor `{omit_mon}` must fail closed"));
        assert!(
            matches!(err, LoweringError::Invalid { .. }),
            "expected LoweringError::Invalid when omitting `{omit_mon}`, got {err:?}"
        );
    }

    // Dimensionless `speed_max` (old `Dims::NONE` RPM mistake) must fail closed!
    let mut bad_speed = valid_mon_state();
    for (k, q) in &mut bad_speed {
        if k.name == "speed_max" {
            *k = ParameterKey::new("speed_max", Dims::NONE);
            *q = QtyAny::dimensionless(6_000.0);
        }
    }
    let err = build_and_lower(valid_fb_state(), bad_speed)
        .err()
        .expect("dimensionless speed_max must fail closed");
    assert!(
        matches!(err, LoweringError::Invalid { .. }),
        "expected LoweringError::Invalid for dimensionless speed_max, got {err:?}"
    );
}
