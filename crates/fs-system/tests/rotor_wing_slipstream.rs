//! G2/G3 specimens for real twin-rotor slipstream reaching a lifting surface
//! through ordinary kernel signals (bead `3gc12.11.20.9`). The prescribed
//! mechanical boundaries make this a translating, restrained aerodynamic rig.
//! This is one-way wash: the signals carry no power and do not deplete the
//! rotor wake. Dynamic rotor `loads[2]` reports the endpoint induced velocity;
//! this route makes no second-order downstream time-sampling claim.

#![deny(unsafe_code)]

use fs_airscrew::component::{RotorComponent, RotorInflowState};
use fs_airscrew::slipstream::{AxialSlipstream, incident_matrix};
use fs_airscrew::{BladeStation, Rotor};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::component::{Component, Proposal};
use fs_system::elements::AffineSignal;
use fs_system::{NodeId, System, SystemBuilder};
use fs_wing::component::{
    LOAD_LIFT_N, LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceState,
    ThinAirfoilSection,
};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericPanel, GenericSurface};

const RHO: f64 = 1.225;
const RADIUS: f64 = 1.1;
const SPEED: f64 = 6.0;
const TEMPERATURE: f64 = 293.15;
const DT: f64 = 0.01;
const STRIPS: usize = 8;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 1903,
                kernel_id: 209,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn real_rotor() -> Rotor {
    // The real blade geometry also exercised by the kernel rotor spindown
    // test; no manufactured constant-thrust or constant-induction law.
    Rotor {
        radius_m: RADIUS,
        n_blades: 2,
        camber_ratio: 0.02,
        stations: [(0.30, 0.10, 0.60), (0.55, 0.15, 0.42), (0.80, 0.12, 0.32)]
            .map(|(r_over_r, chord_m, beta_rad)| BladeStation {
                r_over_r,
                chord_m,
                beta_rad,
            })
            .to_vec(),
    }
}

fn wing() -> (LiftingSurfaceComponent<ThinAirfoilSection>, Vec<[f64; 3]>) {
    let mut panels = Vec::new();
    let mut strips = Vec::new();
    let mut samples = Vec::new();
    for strip in 0..STRIPS {
        let y0 = -2.0 + 0.5 * strip as f64;
        let y1 = y0 + 0.5;
        let panel = GenericPanel {
            surface_index: 0,
            a: [-0.5, y0, 0.0],
            b: [-0.5, y1, 0.0],
            ctrl: [-0.65, 0.5 * (y0 + y1), 0.0],
            normal: [0.0, 0.0, -1.0],
            width_m: 0.5,
        };
        // The owner's strip-local velocity lives at its first bound midpoint,
        // not at the collocation point half a chord further downstream.
        samples.push(std::array::from_fn(|axis| {
            0.5 * (panel.a[axis] + panel.b[axis])
        }));
        panels.push(panel);
        strips.push(StripSpec {
            panel_indices: vec![strip],
            chord_m: 0.30,
            twist_rad: 0.04,
        });
    }
    let section = ThinAirfoilSection {
        camber_ratio: 0.02,
        cd0: 0.015,
        cd_alpha2: 0.30,
        alpha_cd_min_rad: 0.0,
        include_cm: false,
        stall_window_rad: Some((0.24, 0.44)),
        max_abs_alpha_rad: 1.3,
        re_domain: (1.0e3, 1.0e8),
    };
    let mut config = LiftingSurfaceConfig::new(RHO, 1.789e-5);
    config.enable_incident_port = true;
    config.newton_tol = 1.0e-13;
    (
        LiftingSurfaceComponent::new(
            vec![GenericSurface::new(0, "wing")],
            panels,
            &strips,
            section,
            config,
        )
        .unwrap(),
        samples,
    )
}

struct Rig {
    system: System,
    rotors: [NodeId; 2],
    wing: NodeId,
    wash: NodeId,
}

fn rig(wash_enabled: bool) -> Rig {
    let mut builder = SystemBuilder::new();
    let rotors = [("left_rotor", 45.0), ("right_rotor", 55.0)].map(|(name, omega)| {
        let rotor = builder
            .add(
                name,
                RotorComponent::dynamic_inflow(real_rotor(), RHO).unwrap(),
                RotorInflowState::new(0.2),
            )
            .unwrap();
        for (port, value) in [
            ("shaft", -omega),
            ("mount", -SPEED),
            ("wind", 0.0),
            ("heat", TEMPERATURE),
        ] {
            builder
                .boundary(
                    builder.port(rotor, port).unwrap(),
                    Box::new(move |_, _, out| out[0] = value),
                )
                .unwrap();
        }
        rotor
    });

    let (aero, samples) = wing();
    let initial = aero
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();
    let wing = builder.add_with_tangent("wing", aero, initial).unwrap();
    for (port, value) in [
        ("body_force", vec![-SPEED, 0.0, 0.0]),
        ("body_torque", vec![0.0; 3]),
        ("wind", vec![0.0; 3]),
        ("heat", vec![TEMPERATURE]),
    ] {
        builder
            .boundary(
                builder.port(wing, port).unwrap(),
                Box::new(move |_, _, out| out.copy_from_slice(&value)),
            )
            .unwrap();
    }

    let disks = [-0.6, 0.6]
        .map(|y| AxialSlipstream::new([0.0, y, 0.0], [1.0, 0.0, 0.0], RADIUS, 4.0).unwrap());
    let matrix = if wash_enabled {
        incident_matrix(&disks, &samples).unwrap()
    } else {
        vec![0.0; 3 * STRIPS * rotors.len()]
    };
    let wash = builder
        .add_with_tangent(
            "slipstream",
            AffineSignal::new(rotors.len(), 3 * STRIPS, matrix, vec![0.0; 3 * STRIPS]).unwrap(),
            (),
        )
        .unwrap();
    for (rotor, input) in rotors.iter().zip(["input0", "input1"]) {
        builder
            .signal_map(
                builder.port(*rotor, "loads").unwrap(),
                builder.port(wash, input).unwrap(),
                vec![0.0, 0.0, 1.0],
            )
            .unwrap();
    }
    builder
        .signal(
            builder.port(wash, "output").unwrap(),
            builder.port(wing, "incident").unwrap(),
        )
        .unwrap();
    Rig {
        system: builder.seal().unwrap(),
        rotors,
        wing,
        wash,
    }
}

fn output(rig: &Rig, node: NodeId, port: &str) -> Vec<f64> {
    rig.system
        .last_output(rig.system.port(node, port).unwrap())
        .to_vec()
}

fn wing_outputs(rig: &Rig) -> Vec<f64> {
    ["body_force", "body_torque", "wind", "heat", "loads"]
        .iter()
        .flat_map(|port| output(rig, rig.wing, port))
        .collect()
}

fn independent_wash(induction: [f64; 2]) -> Vec<f64> {
    // For these samples, downstream distance is 0.5 m and radial distance
    // is simply |y - hub_y|. This analytic specialization deliberately does
    // not call the production geometry map or inspect its matrix entries.
    let axial_factor = 1.0 + 0.5 / (0.25 + RADIUS * RADIUS).sqrt();
    let mut wash = vec![0.0; 3 * STRIPS];
    for strip in 0..STRIPS {
        let y = -1.75 + 0.5 * strip as f64;
        let left = if (y + 0.6).abs() < RADIUS {
            induction[0]
        } else {
            0.0
        };
        let right = if (y - 0.6).abs() < RADIUS {
            induction[1]
        } else {
            0.0
        };
        wash[3 * strip] = axial_factor * (left + right);
    }
    wash
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (lane, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= 2.0e-10 * b.abs().max(1.0),
            "lane {lane}: actual={a:.17e}, expected={b:.17e}"
        );
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn real_twin_rotors_drive_strip_wash_and_independently_reproduced_wing_loads() {
    let mut washed = rig(true);
    let mut unwashed = rig(false);
    let (oracle, _) = wing();
    let mut oracle_state = oracle
        .initial_state([0.0; 3], [1.0, 0.0, 0.0, 0.0], None)
        .unwrap();

    with_cx(|cx| {
        for _ in 0..8 {
            washed.system.step(DT, cx).unwrap();
            unwashed.system.step(DT, cx).unwrap();
            let induction = washed.rotors.map(|rotor| {
                let loads = output(&washed, rotor, "loads");
                assert!(loads[0] > 0.0 && loads[1] > 0.0);
                let state = washed.system.state::<RotorInflowState>(rotor).unwrap();
                assert_eq!(loads[2].to_bits(), state.induced_mps.to_bits());
                loads[2]
            });
            assert!(induction[1] > induction[0] && induction[0] > 0.2);
            let expected_wash = independent_wash(induction);
            close(&output(&washed, washed.wash, "output"), &expected_wash);
            close(
                washed
                    .system
                    .last_input(washed.system.port(washed.wing, "incident").unwrap()),
                &expected_wash,
            );
            // Outer strips miss both disks; the two middle strips sum both.
            assert_eq!(expected_wash[0], 0.0);
            assert_eq!(expected_wash[3 * (STRIPS - 1)], 0.0);
            assert!(expected_wash[3 * 3] > expected_wash[3 * 2]);
            assert!(expected_wash[3 * 4] > expected_wash[3 * 5]);

            let mut inputs = vec![-SPEED, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, TEMPERATURE];
            inputs.extend_from_slice(&expected_wash);
            let mut next = oracle_state.clone();
            let mut expected_outputs = [0.0; 14];
            let Proposal::Step(_) = oracle
                .propose(
                    &oracle_state,
                    DT,
                    &inputs,
                    &mut next,
                    &mut expected_outputs,
                    cx,
                )
                .unwrap()
            else {
                panic!("the direct wing oracle must accept the prescribed step");
            };
            close(&wing_outputs(&washed), &expected_outputs);
            close(
                &washed
                    .system
                    .state::<LiftingSurfaceState>(washed.wing)
                    .unwrap()
                    .gamma_anchor,
                &next.gamma_anchor,
            );
            oracle_state = next;

            let lift = output(&washed, washed.wing, "loads")[LOAD_LIFT_N];
            let bare_lift = output(&unwashed, unwashed.wing, "loads")[LOAD_LIFT_N];
            assert!(
                lift > bare_lift + 1.0e-6,
                "wash must increase lift: {lift} vs {bare_lift}"
            );
            let roll = output(&washed, washed.wing, "body_torque")[0];
            assert!(
                roll < -1.0e-6,
                "stronger right-side wash must roll left in FRD: {roll}"
            );
            close(
                &[output(&unwashed, unwashed.wing, "body_torque")[0]],
                &[0.0],
            );
            for (left, right) in washed.rotors.iter().zip(unwashed.rotors) {
                assert_eq!(
                    bits(&output(&washed, *left, "loads")),
                    bits(&output(&unwashed, right, "loads")),
                    "one-way wing wash must not feed back into rotor induction"
                );
            }
            // Each owner's boundary-work accounting closes. Since incident is
            // a zero-power signal, this is not a coupled wake-energy proof.
            assert!(washed.system.ledger().energy_residual_j().abs() < 1.0e-8);
            assert!(unwashed.system.ledger().energy_residual_j().abs() < 1.0e-8);
        }
    });
}

#[test]
fn twin_rotor_slipstream_checkpoint_replays_warm_states_and_outputs() {
    let mut rig = rig(true);
    with_cx(|cx| {
        for _ in 0..4 {
            rig.system.step(DT, cx).unwrap();
        }
        let checkpoint = rig.system.checkpoint().unwrap();
        let mut expected = Vec::new();
        for _ in 0..4 {
            rig.system.step(DT, cx).unwrap();
            expected.push((
                rig.rotors
                    .map(|node| *rig.system.state::<RotorInflowState>(node).unwrap()),
                rig.system
                    .state::<LiftingSurfaceState>(rig.wing)
                    .unwrap()
                    .clone(),
                bits(&wing_outputs(&rig)),
                bits(&output(&rig, rig.wash, "output")),
                rig.system.ledger().clone(),
                rig.system.time_s().to_bits(),
                rig.system.steps(),
            ));
        }
        rig.system.restore(&checkpoint).unwrap();
        for (rotors, wing, wing_output, wash_output, ledger, time, steps) in expected {
            rig.system.step(DT, cx).unwrap();
            for (node, expected) in rig.rotors.iter().zip(rotors) {
                assert_eq!(
                    rig.system
                        .state::<RotorInflowState>(*node)
                        .unwrap()
                        .induced_mps
                        .to_bits(),
                    expected.induced_mps.to_bits()
                );
            }
            let actual = rig.system.state::<LiftingSurfaceState>(rig.wing).unwrap();
            assert_eq!(bits(&actual.position_world), bits(&wing.position_world));
            assert_eq!(bits(&actual.orientation), bits(&wing.orientation));
            assert_eq!(bits(&actual.gamma_anchor), bits(&wing.gamma_anchor));
            assert_eq!(bits(&wing_outputs(&rig)), wing_output);
            assert_eq!(bits(&output(&rig, rig.wash, "output")), wash_output);
            assert_eq!(rig.system.ledger(), &ledger);
            assert_eq!(rig.system.time_s().to_bits(), time);
            assert_eq!(rig.system.steps(), steps);
        }
    });
}
