//! Composed `fs_system::System` verification of `SampledMpcController`,
//! `SampledHinfController`, and `SynchronousTorqueDrive` (bead `.29.47`).
//!
//! Runs the exact electromechanical parameters of
//! `examples/system/synchronous_drive_gears.json` (battery + lead + averaged
//! inverter + 3-phase PMSM + inner 5 kHz FOC current loop + compliant stator
//! mount + compliant 2:1 gear mesh + output shaft inertia + viscous load +
//! four thermal sinks) inside `fs_system::System`, comparing PI, constrained
//! MPC, and two-Riccati $H_\infty$ outer speed controllers side by side with
//! zero pairing modules and closed First-Law energy ledgers.

#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_control::ControlError;
use fs_control::component::{
    SampledHinfController, SampledHinfState, SampledMpcController, SampledMpcState,
    SampledSpeedController, SampledSpeedState,
};
use fs_control::hinf::{
    HinfConfig, MixedSensitivityWeights, closed_loop_max_real_eigenvalue,
    compute_siso_loop_margins, synthesize_hinf,
};
use fs_control::linearize::{DenseMat, LinearModel, linearize_continuous};
use fs_control::mpc::{MpcConfig, MpcController, StateConstraint};
use fs_control::speed::{ShaftPowerLimits, SpeedControllerParameters};
use fs_control::synchronous::CurrentControllerParameters;
use fs_control::synchronous_drive::{
    BatteryParameters, ELECTROMAGNETIC_TORQUE_PORT, HEAT_PORTS, InverterParameters,
    OUTER_STATE_PORT, RELATIVE_SPEED_PORT, SolveBudget, SolveControls, SynchronousDriveParameters,
    SynchronousDriveStart, SynchronousMotorParameters, SynchronousTorqueDrive,
    SynchronousTorqueDriveState, TORQUE_COMMAND_PORT, WINDING_CURRENT_MAG_PORT,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::PortKind;
use fs_ports::component::conformance::{Case, check_component, check_port_tangent};
use fs_ports::component::{Component, Proposal};
use fs_system::elements::{ControlledSource, Damper, HeatCapacity, Mass, Motion, SourceAccount, Spring};
use fs_system::{NodeId, RouteTemperature, System, SystemBuilder};

const TS_INNER: f64 = 2e-4;
const TS_OUTER: f64 = 2e-3;
const GEAR_RATIO: f64 = 2.0; // 20t pinion : 40t gear from synchronous_drive_gears.json
const OUTPUT_INERTIA_KG_M2: f64 = 0.05;
const LOAD_DAMPING_NM_S_PER_RAD: f64 = 0.04;
const AMBIENT_K: f64 = 293.15;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 2947,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// Exact device, controller, and limit values from
/// `examples/system/synchronous_drive_gears.json`.
fn gears_scene_parameters() -> SynchronousDriveParameters {
    let motor = SynchronousMotorParameters {
        d_inductance_h: 0.01,
        q_inductance_h: 0.014,
        winding_resistance_ohm: 0.2,
        pm_flux_linkage_wb: 0.08,
        pole_pairs: 3,
        rotor_inertia_kg_m2: 0.025,
        stator_inertia_kg_m2: 0.07,
        bearing_drag_nm_s_per_rad: 0.002,
    };
    SynchronousDriveParameters {
        capacity_c: 7200.0,
        soc_voltage: vec![(0.0, 20.0), (0.5, 24.0), (1.0, 26.0)],
        battery: BatteryParameters {
            series_resistance_ohm: 0.05,
            polarization_resistance_ohm: 0.08,
            polarization_capacitance_f: 5.0,
            bus_capacitance_f: 0.1,
        },
        lead_resistance_ohm: 0.03,
        inverter: InverterParameters {
            dc_capacitance_f: 0.15,
            high_on_resistance_ohm: [0.01, 0.012, 0.014],
            low_on_resistance_ohm: [0.014, 0.01, 0.012],
        },
        motor,
        controls: SolveControls {
            solve: SolveBudget {
                relative: 2e-11,
                absolute: 2e-12,
                max_iterations: 40,
            },
            backtracking_halvings: 8,
            absolute_energy_tolerance_j: 2e-9,
            relative_energy_tolerance: 2e-10,
        },
        speed: SpeedControllerParameters {
            sample_period_s: TS_INNER,
            proportional_gain_nm_s_per_rad: 0.4,
            integral_gain_nm_per_rad: 4.0,
            anti_windup_time_s: 0.05,
        },
        current: CurrentControllerParameters {
            sample_period_s: TS_INNER,
            pole_pairs: motor.pole_pairs,
            proportional_gain_ohm: [2.0; 2],
            integral_gain_ohm_per_s: [200.0; 2],
            anti_windup_time_s: [0.002; 2],
            winding_resistance_ohm: motor.winding_resistance_ohm,
            current_limit_a: 8.0,
        },
        limits: ShaftPowerLimits {
            positive_torque_limit_nm: 3.0,
            negative_torque_limit_nm: 3.0,
            motoring_power_w: 60.0,
            regeneration_power_w: 15.0,
        },
        d_current_a: 0.0,
    }
}

const GEARS_START: SynchronousDriveStart = SynchronousDriveStart {
    soc: 0.75,
    polarization_v: 0.0,
    battery_bus_v: 25.0,
    inverter_bus_v: 25.0,
    current_dq_a: [0.0; 2],
    angle_rad: 0.0,
    shaft_rad_s: [0.0; 2],
};

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[test]
fn sampled_mpc_hinf_and_torque_drive_pass_component_and_tangent_conformance() {
    with_cx(|cx| {
        let p = gears_scene_parameters();
        let reflected_j = OUTPUT_INERTIA_KG_M2 / (GEAR_RATIO * GEAR_RATIO);
        let reflected_b = LOAD_DAMPING_NM_S_PER_RAD / (GEAR_RATIO * GEAR_RATIO);
        let lin_c = p
            .linearize_outer_speed_plant(reflected_j, reflected_b, true, 20.0, 0.003)
            .unwrap();
        let lin_d = lin_c.discretize_zoh(TS_OUTER).unwrap();

        // 1. SampledMpcController Component conformance (sample + hold + codec + shorten).
        let mpc = MpcController::new(
            lin_d.clone(),
            MpcConfig {
                horizon: 10,
                q: DenseMat::diag(&[0.05, 8.0]).unwrap(),
                r: DenseMat::diag(&[0.2]).unwrap(),
                terminal_p: None,
                input_bounds: vec![(-1.2, 1.2)],
                state_constraints: vec![StateConstraint {
                    name: "electromagnetic_torque_nm",
                    weights: vec![1.0, 0.0],
                    lower: -1.2,
                    upper: 1.2,
                }],
                max_qp_iterations: 200,
                qp_tolerance: 1e-6,
            },
        )
        .unwrap();
        let mpc_comp = SampledMpcController::new(mpc).unwrap();
        let mpc_init = mpc_comp.initial_state();
        let mut mpc_stale = mpc_init.clone();
        let mut mpc_out = [f64::NAN];
        assert!(matches!(
            mpc_comp
                .propose(
                    &mpc_init,
                    TS_OUTER / 2.0,
                    &[0.1, 5.0, 0.3, 25.0, 0.3],
                    &mut mpc_stale,
                    &mut mpc_out,
                    cx,
                )
                .unwrap(),
            Proposal::Step(_)
        ));
        assert_eq!(mpc_stale.samples(), 1);
        assert!(mpc_stale.phase_s() > 0.0);

        for (st, stale, dt, inputs) in [
            // Interior unconstrained LQR point at sample boundary
            (&mpc_init, &mpc_stale, TS_OUTER, [0.24, 20.0, 0.24, 20.05, 0.24]),
            // Active-constrained interior point at sample boundary (u_0 clamped at +1.2)
            (&mpc_init, &mpc_stale, TS_OUTER, [0.0, 0.0, 0.4, 40.0, 0.4]),
            // Hold interval inside a sample period
            (&mpc_stale, &mpc_init, TS_OUTER / 2.0, [0.2, 15.0, 0.1, 5.0, 0.1]),
        ] {
            let case = Case {
                state: st,
                stale,
                dt_s: dt,
                inputs: &inputs,
            };
            check_component(&mpc_comp, &case, cx).unwrap();
            check_port_tangent(&mpc_comp, &case, 1e-6, 1e-7, cx).unwrap();
        }
        // Shorten when step crosses sample boundary.
        let mut untouched = mpc_init.clone();
        let mut out_keep = [99.0];
        assert_eq!(
            mpc_comp
                .propose(
                    &mpc_stale,
                    TS_OUTER,
                    &[0.0; 5],
                    &mut untouched,
                    &mut out_keep,
                    cx
                )
                .unwrap(),
            Proposal::Shorten {
                dt_s: TS_OUTER / 2.0
            }
        );
        assert_eq!(untouched, mpc_init);
        assert_eq!(out_keep, [99.0]);
        // State codec round-trip and corrupted word refusal.
        let mut words = Vec::new();
        assert!(mpc_comp.encode_state(&mpc_stale, &mut words));
        assert_eq!(mpc_comp.decode_state(&words), Some(mpc_stale.clone()));
        let mut bad = words.clone();
        bad[0] = f64::NAN.to_bits();
        assert!(mpc_comp.decode_state(&bad).is_none());
        assert!(mpc_comp.decode_state(&words[1..]).is_none());

        // 2. SampledHinfController Component + PortTangent conformance.
        let gp = MixedSensitivityWeights {
            bandwidth_rad_s: 10.0,
            steady_state_error_floor: 0.015,
            control_weight: 0.3,
            low_freq_uncertainty: 0.20,
            high_freq_uncertainty: 1.5,
            uncertainty_crossover_rad_s: 80.0,
            sensor_noise_weight: 0.02,
        }
        .build_generalized_plant(&lin_c)
        .unwrap();
        let hinf_rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();
        let margins = compute_siso_loop_margins(&lin_c, &hinf_rep.controller, 400).unwrap();
        let hinf_comp = SampledHinfController::from_synthesis(
            &hinf_rep,
            Some(margins),
            TS_OUTER,
            vec![(-3.0, 3.0)],
        )
        .unwrap();
        assert!(hinf_comp.certificate().is_some());
        let hinf_init = hinf_comp.initial_state();
        let mut hinf_stale = hinf_init.clone();
        let mut hinf_out = [f64::NAN];
        assert!(matches!(
            hinf_comp
                .propose(
                    &hinf_init,
                    TS_OUTER / 2.0,
                    &[20.0, 18.0, 0.1],
                    &mut hinf_stale,
                    &mut hinf_out,
                    cx,
                )
                .unwrap(),
            Proposal::Step(_)
        ));
        for (st, stale, dt, inputs) in [
            // Interior unsaturated point at sample boundary
            (&hinf_init, &hinf_stale, TS_OUTER, [2.0, 1.5, 0.1]),
            // Saturated point at sample boundary
            (&hinf_init, &hinf_stale, TS_OUTER, [10_000.0, 0.0, 0.0]),
            // Hold interval inside a sample period
            (&hinf_stale, &hinf_init, TS_OUTER / 2.0, [-50.0, 20.0, 0.5]),
        ] {
            let case = Case {
                state: st,
                stale,
                dt_s: dt,
                inputs: &inputs,
            };
            check_component(&hinf_comp, &case, cx).unwrap();
            check_port_tangent(&hinf_comp, &case, 1e-6, 1e-8, cx).unwrap();
        }
        let mut hwords = Vec::new();
        assert!(hinf_comp.encode_state(&hinf_stale, &mut hwords));
        assert_eq!(hinf_comp.decode_state(&hwords), Some(hinf_stale.clone()));
        let mut hbad = hwords.clone();
        *hbad.last_mut().unwrap() = 999; // saturated_samples > samples
        assert!(hinf_comp.decode_state(&hbad).is_none());

        // 3. SynchronousTorqueDrive Component conformance (verifies output_input_mask == 0
        //    on all 4 published signal ports and temperature-independence on power/heat ports).
        let drive = SynchronousTorqueDrive::new(p).unwrap();
        let d_init = drive.start(GEARS_START).unwrap();
        let mut d_stale = d_init;
        let mut d_inputs = [AMBIENT_K; 2 + HEAT_PORTS.len() + 1];
        d_inputs[0] = -0.1;
        d_inputs[1] = 0.1;
        d_inputs[2 + HEAT_PORTS.len()] = 0.8;
        let mut d_out = [f64::NAN; 2 + HEAT_PORTS.len() + 5];
        assert!(matches!(
            drive
                .propose(&d_init, TS_INNER, &d_inputs, &mut d_stale, &mut d_out, cx)
                .unwrap(),
            Proposal::Step(_)
        ));
        for (st, stale, dt, tau_cmd) in [
            (&d_init, &d_stale, TS_INNER, 0.6),
            (&d_stale, &d_init, TS_INNER / 2.0, -0.4),
        ] {
            let mut inp = [AMBIENT_K; 2 + HEAT_PORTS.len() + 1];
            inp[0] = -0.05;
            inp[1] = 0.05;
            inp[2 + HEAT_PORTS.len()] = tau_cmd;
            let case = Case {
                state: st,
                stale,
                dt_s: dt,
                inputs: &inp,
            };
            check_component(&drive, &case, cx).unwrap();
        }
        let mut dwords = Vec::new();
        assert!(drive.encode_state(&d_stale, &mut dwords));
        assert_eq!(drive.decode_state(&dwords), Some(d_stale));
        let mut dbad = dwords.clone();
        dbad[18] = dwords[17] + 1; // current_limited > samples
        assert!(drive.decode_state(&dbad).is_none());
    });
}

#[test]
fn sampled_mpc_in_system_matches_lqr_checkpoints_cleanly_and_reports_infeasibility() {
    with_cx(|cx| {
        // 1. First-order inertia plant x_dot = u / J (J = 1.0), exact ZOH at Ts = 0.05 s.
        let ts = 0.05;
        let plant_c = linearize_continuous(
            |_x, u| Ok(vec![u[0]]),
            |x, _u| Ok(vec![x[0]]),
            &[0.0],
            &[0.0],
            1e-6,
        )
        .unwrap();
        let plant_d = plant_c.discretize_zoh(ts).unwrap();
        let mpc = MpcController::new(
            plant_d.clone(),
            MpcConfig {
                horizon: 8,
                q: DenseMat::diag(&[10.0]).unwrap(),
                r: DenseMat::diag(&[0.5]).unwrap(),
                terminal_p: None,
                input_bounds: vec![(-100.0, 100.0)],
                state_constraints: vec![],
                max_qp_iterations: 100,
                qp_tolerance: 1e-10,
            },
        )
        .unwrap();
        let lqr_k = mpc.dare().unwrap().k.get(0, 0);
        let mpc_comp = SampledMpcController::new(mpc).unwrap();
        let mpc_init = mpc_comp.initial_state();

        let kind = PortKind::RotationalTorqueAngularVelocity;
        let mut b = SystemBuilder::new();
        let rotor = b
            .add_with_tangent(
                "rotor",
                Mass::in_domain(kind, 1.0).unwrap().publishing(),
                Motion {
                    position_m: 0.0,
                    velocity_m_s: 0.0,
                },
            )
            .unwrap();
        let ctrl = b.add_with_tangent("mpc", mpc_comp, mpc_init).unwrap();
        let src = b
            .add_with_tangent(
                "actuator",
                ControlledSource::effort(kind),
                SourceAccount::default(),
            )
            .unwrap();
        b.common_flow(b.port(rotor, "p").unwrap(), &[b.port(src, "p").unwrap()])
            .unwrap();
        b.signal(
            b.port(rotor, "velocity").unwrap(),
            b.port(ctrl, "state").unwrap(),
        )
        .unwrap();
        b.signal(
            b.port(ctrl, "control").unwrap(),
            b.port(src, "command").unwrap(),
        )
        .unwrap();
        b.boundary(
            b.port(ctrl, "state_ref").unwrap(),
            Box::new(|_, _, v| v[0] = 5.0),
        )
        .unwrap();
        b.boundary(
            b.port(ctrl, "input_ref").unwrap(),
            Box::new(|_, _, v| v[0] = 0.0),
        )
        .unwrap();
        let mut sys = b.seal().unwrap();

        // Step with 4 substeps per MPC sample: command holds across substeps, equals exact LQR,
        // and velocity matches the exact closed-form discrete LQR recurrence at every sample.
        let mut decay = 1.0_f64;
        for sample in 1..=30u64 {
            let w0 = sys.state::<Motion>(rotor).unwrap().velocity_m_s;
            let expected_u = -lqr_k * (w0 - 5.0);
            for sub in 0..4 {
                sys.step(ts / 4.0, cx).unwrap();
                let st = sys.state::<SampledMpcState>(ctrl).unwrap();
                assert_eq!(st.samples(), sample);
                assert_eq!(st.last_qp_iterations(), 0);
                assert!(
                    (st.held_control()[0] - expected_u).abs() < 1e-10,
                    "unconstrained MPC {} != LQR {expected_u}",
                    st.held_control()[0]
                );
                if sub == 1 && sample == 5 {
                    let cp = sys.checkpoint().unwrap();
                    for _ in 0..10 {
                        sys.step(ts / 4.0, cx).unwrap();
                    }
                    let m_after = *sys.state::<Motion>(rotor).unwrap();
                    let c_after = sys.state::<SampledMpcState>(ctrl).unwrap().clone();
                    sys.restore(&cp).unwrap();
                    for _ in 0..10 {
                        sys.step(ts / 4.0, cx).unwrap();
                    }
                    assert_eq!(*sys.state::<Motion>(rotor).unwrap(), m_after);
                    assert_eq!(sys.state::<SampledMpcState>(ctrl).unwrap(), &c_after);
                    sys.restore(&cp).unwrap();
                }
            }
            decay *= 1.0 - ts * lqr_k;
            let w_after = sys.state::<Motion>(rotor).unwrap().velocity_m_s;
            let w_exact = 5.0 * (1.0 - decay);
            assert!(
                (w_after - w_exact).abs() < 1e-10,
                "sample {sample}: velocity {w_after} != closed-form LQR {w_exact}"
            );
        }
        let final_w = sys.state::<Motion>(rotor).unwrap().velocity_m_s;
        assert!((final_w - 5.0).abs() < 0.01, "final_w = {final_w}");
        assert!(sys.ledger().energy_residual_j().abs() < 1e-11);

        // 2. Impossible state constraint: reported explicitly in SampledMpcState AND
        //    hard-refused when `with_refuse_infeasible(true)` is configured.
        let make_infeas = |refuse: bool| {
            let mpc = MpcController::new(
                plant_d.clone(),
                MpcConfig {
                    horizon: 4,
                    q: DenseMat::diag(&[10.0]).unwrap(),
                    r: DenseMat::diag(&[0.5]).unwrap(),
                    terminal_p: None,
                    input_bounds: vec![(-1.0, 1.0)],
                    state_constraints: vec![StateConstraint {
                        name: "impossible_speed",
                        weights: vec![1.0],
                        lower: 10.0,
                        upper: 12.0,
                    }],
                    max_qp_iterations: 100,
                    qp_tolerance: 1e-6,
                },
            )
            .unwrap();
            SampledMpcController::new(mpc)
                .unwrap()
                .with_refuse_infeasible(refuse)
        };
        let reporting = make_infeas(false);
        let init = reporting.initial_state();
        let mut next = init.clone();
        let mut out = [f64::NAN];
        reporting
            .propose(&init, ts, &[0.0, 5.0, 0.0], &mut next, &mut out, cx)
            .unwrap();
        assert_eq!(next.infeasible_samples(), 1);
        assert!(
            next.max_primal_violation() > 5.0,
            "violation = {}",
            next.max_primal_violation()
        );
        assert!(next.max_optimizer_error_bound().is_infinite());

        let refusing = make_infeas(true);
        let mut next_refused = init.clone();
        let mut out_refused = [77.0];
        let err = refusing
            .propose(
                &init,
                ts,
                &[0.0, 5.0, 0.0],
                &mut next_refused,
                &mut out_refused,
                cx,
            )
            .unwrap_err();
        assert!(matches!(err, ControlError::InvalidSample { .. }));
        assert_eq!(next_refused, init);
        assert_eq!(out_refused, [77.0]);
    });
}

struct CoupledDriveNodes {
    drive: NodeId,
    controller: NodeId,
    output_shaft: NodeId,
    battery_pack: NodeId,
    power_stage: NodeId,
    motor_body: NodeId,
    brake: NodeId,
}

enum OuterControllerChoice {
    Pi(SampledSpeedController),
    Mpc {
        component: SampledMpcController,
        tau_ref: f64,
        speed_ref: f64,
    },
    Hinf {
        component: SampledHinfController,
        speed_ref: f64,
    },
}

/// Build the coupled `examples/system/synchronous_drive_gears.json` topology
/// inside `fs_system::System` with a compliant 2:1 gear mesh, stator mount,
/// output shaft + load damper, four thermal sinks, and the selected outer
/// speed controller Component.
fn build_coupled_drive_gearbox_system(
    p: &SynchronousDriveParameters,
    target_speed_rad_s: f64,
    choice: OuterControllerChoice,
) -> (System, CoupledDriveNodes) {
    let rot = PortKind::RotationalTorqueAngularVelocity;
    let mut b = SystemBuilder::new();

    let drive_comp = SynchronousTorqueDrive::new(p.clone()).unwrap();
    let drive_init = drive_comp.start(GEARS_START).unwrap();
    let drive = b.add("drive", drive_comp, drive_init).unwrap();

    // Stator mount from synchronous_drive_gears.json: 200 N*m/rad spring + 2 N*m*s damper.
    let mount = b
        .add_with_tangent("mount", Spring::in_domain(rot, 200.0, 0.0).unwrap(), 0.0)
        .unwrap();
    let mount_rubber = b
        .add_with_tangent("mount_rubber", Damper::in_domain(rot, 2.0).unwrap(), ())
        .unwrap();

    // Compliant 2:1 gear mesh (20t pinion -> 40t wheel) joining drive.rotor to output_shaft.
    let gear_mesh_spring = b
        .add_with_tangent(
            "gear_mesh_spring",
            Spring::in_domain(rot, 5000.0, 0.0).unwrap(),
            0.0,
        )
        .unwrap();
    let gear_mesh_damper = b
        .add_with_tangent(
            "gear_mesh_damper",
            Damper::in_domain(rot, 0.05).unwrap(),
            (),
        )
        .unwrap();

    let output_shaft = b
        .add_with_tangent(
            "output_shaft",
            Mass::in_domain(rot, OUTPUT_INERTIA_KG_M2).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let load = b
        .add_with_tangent(
            "load",
            Damper::in_domain(rot, LOAD_DAMPING_NM_S_PER_RAD).unwrap(),
            (),
        )
        .unwrap();

    // Four thermal sinks from synchronous_drive_gears.json.
    let battery_pack = b
        .add_with_tangent("battery_pack", HeatCapacity::new(400.0).unwrap(), AMBIENT_K)
        .unwrap();
    let power_stage = b
        .add_with_tangent("power_stage", HeatCapacity::new(40.0).unwrap(), AMBIENT_K)
        .unwrap();
    let motor_body = b
        .add_with_tangent("motor_body", HeatCapacity::new(300.0).unwrap(), AMBIENT_K)
        .unwrap();
    let brake = b
        .add_with_tangent("brake", HeatCapacity::new(200.0).unwrap(), AMBIENT_K)
        .unwrap();

    // Mechanical junctions.
    b.common_flow(
        b.port(drive, "rotor").unwrap(),
        &[
            b.port(gear_mesh_spring, "a").unwrap(),
            b.port(gear_mesh_damper, "a").unwrap(),
        ],
    )
    .unwrap();
    // 2:1 speed reduction: gear side sees 2 * omega_out and delivers 2 * tau_mesh to output_shaft.
    b.common_flow_ratios(
        b.port(output_shaft, "p").unwrap(),
        &[
            (b.port(gear_mesh_spring, "b").unwrap(), GEAR_RATIO),
            (b.port(gear_mesh_damper, "b").unwrap(), GEAR_RATIO),
            (b.port(load, "a").unwrap(), 1.0),
        ],
    )
    .unwrap();
    b.common_flow(
        b.port(drive, "stator").unwrap(),
        &[
            b.port(mount, "a").unwrap(),
            b.port(mount_rubber, "a").unwrap(),
        ],
    )
    .unwrap();
    for (node, port) in [(mount, "b"), (mount_rubber, "b"), (load, "b")] {
        b.boundary(b.port(node, port).unwrap(), Box::new(|_, _, v| v[0] = 0.0))
            .unwrap();
    }

    // Thermal routes matching synchronous_drive_gears.json.
    // All resistances are constant with respect to port temperature, so
    // `RouteTemperature::Fixed(AMBIENT_K)` keeps the thermal graph one-way
    // while routing 100% of every joule of loss into the four thermal sinks.
    for port in ["heat_battery_series", "heat_battery_polarization"] {
        b.heat_route(
            b.port(drive, port).unwrap(),
            &[(b.port(battery_pack, "heat").unwrap(), 1.0)],
            None,
            RouteTemperature::Fixed(AMBIENT_K),
        )
        .unwrap();
    }
    for port in [
        "heat_lead",
        "heat_a_high",
        "heat_a_low",
        "heat_b_high",
        "heat_b_low",
        "heat_c_high",
        "heat_c_low",
    ] {
        b.heat_route(
            b.port(drive, port).unwrap(),
            &[(b.port(power_stage, "heat").unwrap(), 1.0)],
            None,
            RouteTemperature::Fixed(AMBIENT_K),
        )
        .unwrap();
    }
    for port in ["heat_winding", "heat_bearing"] {
        b.heat_route(
            b.port(drive, port).unwrap(),
            &[(b.port(motor_body, "heat").unwrap(), 1.0)],
            None,
            RouteTemperature::Fixed(AMBIENT_K),
        )
        .unwrap();
    }
    b.heat_route(
        b.port(mount_rubber, "heat").unwrap(),
        &[(b.port(motor_body, "heat").unwrap(), 1.0)],
        None,
        RouteTemperature::Fixed(AMBIENT_K),
    )
    .unwrap();
    b.heat_route(
        b.port(gear_mesh_damper, "heat").unwrap(),
        &[(b.port(motor_body, "heat").unwrap(), 1.0)],
        None,
        RouteTemperature::Fixed(AMBIENT_K),
    )
    .unwrap();
    b.heat_route(
        b.port(load, "heat").unwrap(),
        &[(b.port(brake, "heat").unwrap(), 1.0)],
        None,
        RouteTemperature::Fixed(AMBIENT_K),
    )
    .unwrap();

    // Outer speed controller wiring (only this Component swaps between PI, MPC, and H-inf!).
    let controller = match choice {
        OuterControllerChoice::Pi(pi) => {
            let ctrl = b
                .add_with_tangent("controller", pi, SampledSpeedState::default())
                .unwrap();
            b.signal(
                b.port(drive, RELATIVE_SPEED_PORT).unwrap(),
                b.port(ctrl, "rotor_speed").unwrap(),
            )
            .unwrap();
            b.signal(
                b.port(ctrl, "torque").unwrap(),
                b.port(drive, TORQUE_COMMAND_PORT).unwrap(),
            )
            .unwrap();
            b.boundary(
                b.port(ctrl, "reference").unwrap(),
                Box::new(move |_, _, v| v[0] = target_speed_rad_s),
            )
            .unwrap();
            for name in ["feedforward", "stator_speed"] {
                b.boundary(b.port(ctrl, name).unwrap(), Box::new(|_, _, v| v[0] = 0.0))
                    .unwrap();
            }
            ctrl
        }
        OuterControllerChoice::Mpc {
            component,
            tau_ref,
            speed_ref,
        } => {
            let init = component.initial_state();
            let ctrl = b.add_with_tangent("controller", component, init).unwrap();
            b.signal(
                b.port(drive, OUTER_STATE_PORT).unwrap(),
                b.port(ctrl, "state").unwrap(),
            )
            .unwrap();
            b.signal(
                b.port(ctrl, "control").unwrap(),
                b.port(drive, TORQUE_COMMAND_PORT).unwrap(),
            )
            .unwrap();
            b.boundary(
                b.port(ctrl, "state_ref").unwrap(),
                Box::new(move |_, _, v| {
                    v[0] = tau_ref;
                    v[1] = speed_ref;
                }),
            )
            .unwrap();
            b.boundary(
                b.port(ctrl, "input_ref").unwrap(),
                Box::new(move |_, _, v| v[0] = tau_ref),
            )
            .unwrap();
            ctrl
        }
        OuterControllerChoice::Hinf {
            component,
            speed_ref,
        } => {
            let init = component.initial_state();
            let ctrl = b.add_with_tangent("controller", component, init).unwrap();
            b.signal(
                b.port(drive, RELATIVE_SPEED_PORT).unwrap(),
                b.port(ctrl, "measurement").unwrap(),
            )
            .unwrap();
            b.signal(
                b.port(ctrl, "control").unwrap(),
                b.port(drive, TORQUE_COMMAND_PORT).unwrap(),
            )
            .unwrap();
            b.boundary(
                b.port(ctrl, "reference").unwrap(),
                Box::new(move |_, _, v| v[0] = speed_ref),
            )
            .unwrap();
            b.boundary(
                b.port(ctrl, "feedforward").unwrap(),
                Box::new(|_, _, v| v[0] = 0.0),
            )
            .unwrap();
            ctrl
        }
    };

    let sys = b.seal().unwrap();
    // Verify published signals are present on the sealed drive node.
    assert!(sys.port(drive, ELECTROMAGNETIC_TORQUE_PORT).is_some());
    assert!(sys.port(drive, WINDING_CURRENT_MAG_PORT).is_some());
    (
        sys,
        CoupledDriveNodes {
            drive,
            controller,
            output_shaft,
            battery_pack,
            power_stage,
            motor_body,
            brake,
        },
    )
}

#[test]
fn coupled_synchronous_drive_gearbox_system_pi_vs_mpc_vs_hinf_side_by_side() {
    with_cx(|cx| {
        let p = gears_scene_parameters();
        let target_speed = 15.0; // rad/s rotor -> 7.5 rad/s output shaft through 2:1 gears
        let mpc_current_limit_a = 5.0; // stricter current cap enforced predictively by MPC
        let outer_samples = 360u64; // 0.72 s simulated physical duration (360 outer 500 Hz samples)
        let duration_s = (outer_samples as f64) * TS_OUTER;

        // Derive linear outer plant directly from the drive + reflected 2:1 gearbox load.
        let reflected_j = OUTPUT_INERTIA_KG_M2 / (GEAR_RATIO * GEAR_RATIO);
        let reflected_b = LOAD_DAMPING_NM_S_PER_RAD / (GEAR_RATIO * GEAR_RATIO);
        let b_eff = p.motor.bearing_drag_nm_s_per_rad + reflected_b;
        let tau_eq_target = b_eff * target_speed; // 0.012 * 15 = 0.18 N*m
        let inner_lag_s = 0.003;
        let outer_lin_c = p
            .linearize_outer_speed_plant(reflected_j, reflected_b, true, 10.0, inner_lag_s)
            .unwrap();
        let outer_lin_d = outer_lin_c.discretize_zoh(TS_OUTER).unwrap();

        // 1. Baseline PI (`SampledSpeedController`) from synchronous_drive_gears.json.
        let pi_comp = SampledSpeedController::new(p.speed, p.limits).unwrap();
        let (mut pi_sys, pi_nodes) = build_coupled_drive_gearbox_system(
            &p,
            target_speed,
            OuterControllerChoice::Pi(pi_comp),
        );

        // 2. Constrained MPC (`SampledMpcController`) enforcing winding current <= 5.0 A.
        //    Leave 0.8 A dynamic headroom for the 5 kHz inner current-loop transient.
        let k_t = p.torque_constant_nm_per_a();
        let mpc_tau_bound = k_t * (mpc_current_limit_a - 0.8);
        let mpc_solver = MpcController::new(
            outer_lin_d,
            MpcConfig {
                horizon: 15,
                q: DenseMat::diag(&[0.05, 8.0]).unwrap(),
                r: DenseMat::diag(&[0.15]).unwrap(),
                terminal_p: None,
                input_bounds: vec![(-mpc_tau_bound, mpc_tau_bound)],
                state_constraints: vec![StateConstraint {
                    name: "winding_q_current_torque_nm",
                    weights: vec![1.0, 0.0],
                    lower: -mpc_tau_bound,
                    upper: mpc_tau_bound,
                }],
                max_qp_iterations: 300,
                qp_tolerance: 1e-6,
            },
        )
        .unwrap();
        let mpc_comp = SampledMpcController::new(mpc_solver).unwrap();
        let (mut mpc_sys, mpc_nodes) = build_coupled_drive_gearbox_system(
            &p,
            target_speed,
            OuterControllerChoice::Mpc {
                component: mpc_comp,
                tau_ref: tau_eq_target,
                speed_ref: target_speed,
            },
        );

        // 3. Robust two-Riccati H-infinity (`SampledHinfController`) + 1,008-plant stability proof.
        let gp = MixedSensitivityWeights {
            bandwidth_rad_s: 10.0,
            steady_state_error_floor: 0.012,
            control_weight: 0.25,
            low_freq_uncertainty: 0.25,
            high_freq_uncertainty: 1.6,
            uncertainty_crossover_rad_s: 80.0,
            sensor_noise_weight: 0.02,
        }
        .build_generalized_plant(&outer_lin_c)
        .unwrap();
        let hinf_rep = synthesize_hinf(&gp, HinfConfig::default()).unwrap();
        let hinf_margins = compute_siso_loop_margins(&outer_lin_c, &hinf_rep.controller, 500)
            .unwrap();
        assert!(hinf_rep.achieved_hinf_norm < hinf_rep.gamma_bound);
        assert!(hinf_rep.model_error_summary.contains("Small Gain"));
        assert!(
            hinf_margins.gain_margin_db > 6.0 && hinf_margins.phase_margin_deg > 35.0,
            "H-inf margins = {hinf_margins:?}"
        );

        // Verify H-inf stabilizes ALL 2^3 = 8 corners AND 1,000 random perturbed drive/load plants
        // across +/-25% load/rotor inertia, +/-25% damping, and +/-25% inner-loop lag.
        let j_nom = p.motor.rotor_inertia_kg_m2 + reflected_j;
        let build_perturbed = |sj: f64, sb: f64, stau: f64| -> LinearModel {
            let j_v = j_nom * sj;
            let b_v = b_eff * sb;
            let tau_v = inner_lag_s * stau;
            LinearModel {
                a: DenseMat::from_row_major(
                    2,
                    2,
                    vec![-1.0 / tau_v, 0.0, 1.0 / j_v, -b_v / j_v],
                )
                .unwrap(),
                b: DenseMat::from_row_major(2, 1, vec![1.0 / tau_v, 0.0]).unwrap(),
                c: DenseMat::from_row_major(1, 2, vec![0.0, 1.0]).unwrap(),
                d: DenseMat::zeros(1, 1),
                x_eq: vec![0.0, 0.0],
                u_eq: vec![0.0],
                y_eq: vec![0.0],
                dt_s: None,
                equilibrium_residual: 0.0,
            }
        };
        let mut worst_corner_re = f64::NEG_INFINITY;
        for mask in 0u32..8 {
            let sj = if (mask & 1) == 0 { 0.75 } else { 1.25 };
            let sb = if (mask & 2) == 0 { 0.75 } else { 1.25 };
            let stau = if (mask & 4) == 0 { 0.75 } else { 1.25 };
            let re = closed_loop_max_real_eigenvalue(
                &build_perturbed(sj, sb, stau),
                &hinf_rep.controller,
            )
            .unwrap();
            assert!(re < -0.1, "unstable corner mask={mask}: max_re={re}");
            worst_corner_re = worst_corner_re.max(re);
        }
        let mut rng = SplitMix64::new(0x2026_1226_0029_0047);
        let mut worst_random_re = f64::NEG_INFINITY;
        for idx in 0..1000usize {
            let sj = 0.75 + 0.50 * rng.uniform_unit();
            let sb = 0.75 + 0.50 * rng.uniform_unit();
            let stau = 0.75 + 0.50 * rng.uniform_unit();
            let re = closed_loop_max_real_eigenvalue(
                &build_perturbed(sj, sb, stau),
                &hinf_rep.controller,
            )
            .unwrap();
            assert!(re < -0.1, "unstable random plant #{idx}: max_re={re}");
            worst_random_re = worst_random_re.max(re);
        }

        let hinf_comp = SampledHinfController::from_synthesis(
            &hinf_rep,
            Some(hinf_margins),
            TS_OUTER,
            vec![(-p.limits.negative_torque_limit_nm, p.limits.positive_torque_limit_nm)],
        )
        .unwrap();
        let (mut hinf_sys, hinf_nodes) = build_coupled_drive_gearbox_system(
            &p,
            target_speed,
            OuterControllerChoice::Hinf {
                component: hinf_comp,
                speed_ref: target_speed,
            },
        );

        let drive_reader = SynchronousTorqueDrive::new(p.clone()).unwrap();
        let run_case = |label: &str, sys: &mut System, nodes: &CoupledDriveNodes| {
            let t0 = std::time::Instant::now();
            let mut peak_i = 0.0_f64;
            let mut steps = 0usize;
            // Advance by physical time rather than raw step count so boundary-splitting
            // substeps (from double-double decimal period alignment) keep all three
            // controllers on the exact same simulated physical duration.
            while sys.time_s() + 1e-12 < duration_s {
                let dt_req = (duration_s - sys.time_s()).min(TS_INNER);
                sys.step(dt_req, cx).unwrap();
                steps += 1;
                let st = sys.state::<SynchronousTorqueDriveState>(nodes.drive).unwrap();
                let r = drive_reader.read(st).unwrap();
                let i_mag = r.current_dq_a[0].hypot(r.current_dq_a[1]);
                peak_i = peak_i.max(i_mag);
            }
            let st = sys.state::<SynchronousTorqueDriveState>(nodes.drive).unwrap();
            let r = drive_reader.read(st).unwrap();
            let out_w = sys.state::<Motion>(nodes.output_shaft).unwrap().velocity_m_s;
            let t_bat = *sys.state::<f64>(nodes.battery_pack).unwrap();
            let t_pwr = *sys.state::<f64>(nodes.power_stage).unwrap();
            let t_mot = *sys.state::<f64>(nodes.motor_body).unwrap();
            let t_brk = *sys.state::<f64>(nodes.brake).unwrap();
            eprintln!(
                "[{label}] t={:.4}s ({steps} steps) in {:.2}s: peak_i={peak_i:.3} A, w_rot={:.3}, w_out={out_w:.3}, res={:.3e} J",
                sys.time_s(),
                t0.elapsed().as_secs_f64(),
                r.shaft_rad_s[0] - r.shaft_rad_s[1],
                sys.ledger().energy_residual_j()
            );
            (peak_i, r, out_w, [t_bat, t_pwr, t_mot, t_brk])
        };

        let (pi_peak_i, pi_read, pi_out_w, pi_temps) = run_case("PI", &mut pi_sys, &pi_nodes);
        let (mpc_peak_i, mpc_read, mpc_out_w, mpc_temps) =
            run_case("MPC", &mut mpc_sys, &mpc_nodes);
        let (hinf_peak_i, hinf_read, hinf_out_w, hinf_temps) =
            run_case("Hinf", &mut hinf_sys, &hinf_nodes);

        let mpc_ctrl_state = mpc_sys
            .state::<SampledMpcState>(mpc_nodes.controller)
            .unwrap();
        let hinf_ctrl_state = hinf_sys
            .state::<SampledHinfState>(hinf_nodes.controller)
            .unwrap();

        // Check tracking, 2:1 gear speed ratio, thermal heating, and exact First-Law closure.
        for (name, sys, read, out_w, temps) in [
            ("PI", &pi_sys, &pi_read, pi_out_w, pi_temps),
            ("MPC", &mpc_sys, &mpc_read, mpc_out_w, mpc_temps),
            ("H-inf", &hinf_sys, &hinf_read, hinf_out_w, hinf_temps),
        ] {
            let rel_w = read.shaft_rad_s[0] - read.shaft_rad_s[1];
            assert!(
                (rel_w - target_speed).abs() < 1.2,
                "{name} final motor speed {rel_w:.3} too far from {target_speed}"
            );
            assert!(
                (out_w - target_speed / GEAR_RATIO).abs() < 0.7,
                "{name} output shaft speed {out_w:.3} vs expected {}",
                target_speed / GEAR_RATIO
            );
            assert!(
                (read.shaft_rad_s[0] - GEAR_RATIO * out_w).abs() < 0.25,
                "{name} gear ratio mismatch: rotor {} vs 2 * out {}",
                read.shaft_rad_s[0],
                GEAR_RATIO * out_w
            );
            assert!(
                temps.iter().all(|&t| t > AMBIENT_K),
                "{name} all thermal sinks should warm above ambient: {temps:?}"
            );
            let res_j = sys.ledger().energy_residual_j();
            assert!(
                res_j.abs() < 1e-6,
                "{name} First-Law ledger residual {res_j:.3e} J exceeds 1e-6 J"
            );
            assert!(sys.ledger().entropy_generated_j_per_k() > 0.0);
        }

        // Core .29.47 proof: PI exceeds 5.0 A without predictive constraint, while MPC holds
        // actual nonlinear 9-state winding current strictly <= 5.0 A with certified QP bounds.
        assert!(
            pi_peak_i > mpc_current_limit_a + 1.5,
            "baseline PI should exceed {mpc_current_limit_a} A (got {pi_peak_i:.3} A)"
        );
        assert!(
            mpc_peak_i <= mpc_current_limit_a,
            "MPC exceeded current limit in nonlinear coupled drive: {mpc_peak_i:.4} A > {mpc_current_limit_a} A"
        );
        assert_eq!(mpc_read.current_limited_samples, 0);
        assert_eq!(mpc_ctrl_state.samples(), outer_samples);
        assert!(mpc_ctrl_state.active_constraint_samples() > 50);
        assert_eq!(mpc_ctrl_state.infeasible_samples(), 0);
        assert!(mpc_ctrl_state.max_qp_iterations() <= 300);
        assert!(mpc_ctrl_state.max_primal_violation() < 1e-5);
        assert!(mpc_ctrl_state.max_optimizer_error_bound() < 1e-3);
        assert_eq!(hinf_ctrl_state.samples(), outer_samples);

        eprintln!(
            "\n=== Coupled fs_system::System Drive + 2:1 Gearbox + Thermal Sinks (synchronous_drive_gears.json) ===\n\
             Target: rotor={target_speed:.1} rad/s, output={:.1} rad/s, MPC current cap={mpc_current_limit_a:.1} A\n\
             | Controller | Peak |i| (A) | Rotor (rad/s) | Out (rad/s) | Energy Res (J) | Certificate / Diagnostics |\n\
             | PI (5 kHz) | {:12.3} | {:13.3} | {:11.3} | {:14.3e} | hw_i_lim={}, hw_v_lim={} |\n\
             | MPC (500Hz)| {:12.3} | {:13.3} | {:11.3} | {:14.3e} | active={}/{outer_samples}, max_iters={}, err_bnd={:.2e}, infeas={} |\n\
             | Hinf(500Hz)| {:12.3} | {:13.3} | {:11.3} | {:14.3e} | gamma={:.3}, ||T||={:.3}, GM={:.1}dB, PM={:.1}deg, 1008-plant Re<={:.2} |",
            target_speed / GEAR_RATIO,
            pi_peak_i,
            pi_read.shaft_rad_s[0] - pi_read.shaft_rad_s[1],
            pi_out_w,
            pi_sys.ledger().energy_residual_j(),
            pi_read.current_limited_samples,
            pi_read.voltage_limited_samples,
            mpc_peak_i,
            mpc_read.shaft_rad_s[0] - mpc_read.shaft_rad_s[1],
            mpc_out_w,
            mpc_sys.ledger().energy_residual_j(),
            mpc_ctrl_state.active_constraint_samples(),
            mpc_ctrl_state.max_qp_iterations(),
            mpc_ctrl_state.max_optimizer_error_bound(),
            mpc_ctrl_state.infeasible_samples(),
            hinf_peak_i,
            hinf_read.shaft_rad_s[0] - hinf_read.shaft_rad_s[1],
            hinf_out_w,
            hinf_sys.ledger().energy_residual_j(),
            hinf_rep.gamma_bound,
            hinf_rep.achieved_hinf_norm,
            hinf_margins.gain_margin_db,
            hinf_margins.phase_margin_deg,
            worst_corner_re.max(worst_random_re),
        );
    });
}
