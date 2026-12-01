use super::super::{DgDuct, GasState, IsentropicBoundary, IsentropicDgError, State};
use super::{Gas, Outlet};
use crate::dg::{DgBoundary, DgMesh};
use crate::{Duct, Segment};
use core::f64::consts::{PI, TAU};
use fs_material::gas::GasSpec;

const RADIUS: f64 = 0.006;
const LENGTH: f64 = 0.03;
const FREQUENCY: f64 = 2000.0;
const BASE_PERIOD_STEPS: usize = 192;
const BASE_STEP_S: f64 = 1.0 / (FREQUENCY * BASE_PERIOD_STEPS as f64);
const RADIATING: [IsentropicBoundary; 2] = [
    IsentropicBoundary::Closed,
    IsentropicBoundary::BaffledPiston,
];

fn duct() -> (DgDuct<GasState>, GasState) {
    let gas = GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, 101_325.0).unwrap();
    let duct = DgDuct::new(
        &Duct {
            segments: vec![Segment::Cylinder {
                radius: RADIUS,
                length: LENGTH,
            }],
        },
        &gas,
        DgMesh {
            elements: 2,
            order: 2,
        },
        DgBoundary::Closed,
        DgBoundary::Closed,
    )
    .unwrap();
    (duct, gas)
}

#[test]
fn nl_dg_radiation_subnormal_face_work() {
    let radius = 0.1;
    let area = PI * radius * radius;
    let gas = Gas {
        gamma: 1.4,
        sound: 343.1,
        pressure_scale: 141_855.0,
    };
    let mut outlet = Outlet::new(gas, area, 2.219_460_227_272_727e-6).unwrap();
    let inner = gas
        .primitive(State {
            density: -1.449_906_201_548_671_7e-158,
            momentum: -1.454_941_758_698_211_6e-158,
        })
        .unwrap();
    let (_, face) = outlet.face(gas, inner, area).unwrap();
    assert!(face.entropy.is_subnormal());
    assert!(face.dissipation.is_finite() && face.dissipation >= 0.0);
}

#[test]
fn nl_dg_radiation_impedance_clock_ladder() {
    let (duct, gas) = duct();
    let area = PI * RADIUS * RADIUS;
    let omega = TAU * FREQUENCY;
    let (resistance, reactance) =
        fs_phs::baffled_piston_impedance(gas.density, gas.sound_speed, RADIUS, omega).unwrap();
    let z0 = gas.density * gas.sound_speed / area;
    let mut previous = None;
    for period_steps in [
        BASE_PERIOD_STEPS,
        2 * BASE_PERIOD_STEPS,
        4 * BASE_PERIOD_STEPS,
    ] {
        let dt = 1.0 / (FREQUENCY * period_steps as f64);
        let mut dg = duct.nonlinear_isentropic(None).unwrap();
        dg.bind_baffled_piston_outlet(dt).unwrap();
        let mut p = [0.0; 2];
        let mut u = [0.0; 2];
        // Discard startup before measuring a complete period of accepted
        // stage port effort and flow. Positive sine gives exp(-i omega t).
        for n in 0..(16 * period_steps) {
            let phase = TAU * (n % period_steps) as f64 / period_steps as f64;
            let (sine, cosine) = phase.sin_cos();
            dg.step(
                dt,
                [
                    IsentropicBoundary::IncomingPressurePa(cosine),
                    IsentropicBoundary::BaffledPiston,
                ],
            )
            .unwrap();
            if n >= 15 * period_steps {
                let face = dg.faces.last().unwrap();
                let mass = face.flux.density;
                assert_ne!(mass, 0.0);
                let effort = dg.gas.pressure_scale * face.entropy / mass;
                let flow = dg.gas.sound * mass;
                p[0] += cosine * effort;
                p[1] += sine * effort;
                u[0] += cosine * flow;
                u[1] += sine * flow;
            }
        }
        let flow_squared = u[0] * u[0] + u[1] * u[1];
        assert!(flow_squared.is_finite() && flow_squared > 0.0);
        let real = (p[0] * u[0] + p[1] * u[1]) / flow_squared;
        let imag = (p[1] * u[0] - p[0] * u[1]) / flow_squared;
        let error = (real - resistance).hypot(imag - reactance) / z0;
        let bound = (omega * dt).powi(2) / 6.0 + 1e-9;
        assert!(
            real > 0.0 && imag < 0.0 && error < bound,
            "{error:e} vs {bound:e}"
        );
        if let Some(coarser) = previous {
            assert!(
                error * 3.7 < coarser,
                "refinement: {error:e} vs {coarser:e}"
            );
        }
        previous = Some(error);
        println!("piston 2000 Hz dt={dt:e} normalized error={error:e} bound={bound:e}");
    }
}

#[test]
fn nl_dg_radiation_wall_ledger_and_rollback() {
    let (duct, _) = duct();
    let duct = duct.with_viscothermal(19, [20.0, 20_000.0], 1e-4).unwrap();
    let mut dg = duct.nonlinear_isentropic(None).unwrap();
    let mut control = duct.nonlinear_isentropic(None).unwrap();
    assert!(dg.wall_memory_dofs() > 0);
    assert!(dg.step(BASE_STEP_S, RADIATING).is_err());
    assert!(dg.bind_baffled_piston_outlet(0.0).is_err());
    for state in [&mut dg, &mut control] {
        state.bind_baffled_piston_outlet(BASE_STEP_S).unwrap();
        for (value, &x) in state.state.iter_mut().zip(&state.position) {
            let shape = (x / LENGTH).powi(2);
            *value = State {
                density: 0.006 * shape,
                momentum: 0.01 * shape,
            };
        }
    }
    let mut worst_total: f64 = 0.0;
    let mut worst_radiation: f64 = 0.0;
    let mut wall_loss = 0.0;
    let mut radiation_loss = 0.0;
    for n in 0..128 {
        let before = dg.stored_energy_j();
        let before_radiation = dg.radiation_stored_energy_j();
        if n == 8 {
            assert!(before_radiation > 0.0);
            assert!(dg.bind_baffled_piston_outlet(BASE_STEP_S).is_err());
            assert!(dg.step(BASE_STEP_S / 2.0, RADIATING).is_err());
            assert!(
                dg.step(BASE_STEP_S, [IsentropicBoundary::Matched; 2])
                    .is_err()
            );
            assert!(
                dg.step(BASE_STEP_S, [IsentropicBoundary::BaffledPiston; 2])
                    .is_err()
            );
            let overdrive = [
                IsentropicBoundary::IncomingPressurePa(100_000.0),
                IsentropicBoundary::BaffledPiston,
            ];
            assert!(matches!(
                dg.step(BASE_STEP_S, overdrive),
                Err(IsentropicDgError::Clock { .. })
            ));
            assert_eq!(dg.stored_energy_j(), before);
            assert_eq!(dg.state, control.state);
            let (a, b) = (
                dg.radiation.as_ref().unwrap(),
                control.radiation.as_ref().unwrap(),
            );
            assert_eq!(a.memory.history, b.memory.history);
            assert_eq!(a.memory.next, b.memory.next);
        }
        let step = dg.step(BASE_STEP_S, RADIATING).unwrap();
        assert_eq!(step, control.step(BASE_STEP_S, RADIATING).unwrap());
        assert_eq!(dg.state, control.state);
        assert_eq!(step.boundary_energy_j, 0.0);
        assert!(step.interface_dissipation_j >= 0.0);
        assert!(step.wall_dissipation_j >= 0.0 && step.radiation_dissipation_j >= 0.0);
        wall_loss += step.wall_dissipation_j;
        radiation_loss += step.radiation_dissipation_j;
        let loss = step.interface_dissipation_j
            + step.subcell_dissipation_j
            + step.wall_dissipation_j
            + step.radiation_dissipation_j;
        let after = dg.stored_energy_j();
        let after_radiation = dg.radiation_stored_energy_j();
        let total_error = (after - before + loss).abs() / (after + before + loss);
        let radiation_scale = after_radiation
            + before_radiation
            + step.radiation_dissipation_j
            + step.outlet_radiation_work_j.abs();
        let radiation_error = (after_radiation - before_radiation + step.radiation_dissipation_j
            - step.outlet_radiation_work_j)
            .abs()
            / radiation_scale;
        assert!(
            total_error <= 1e-12 && radiation_error <= 1e-12,
            "step {n}: total {total_error:e}, radiation {radiation_error:e}"
        );
        worst_total = worst_total.max(total_error);
        worst_radiation = worst_radiation.max(radiation_error);
    }
    assert!(wall_loss > 0.0 && radiation_loss > 0.0);
    println!(
        "piston wall ledger max total={worst_total:e} radiation={worst_radiation:e} wall loss={wall_loss:e} J radiation loss={radiation_loss:e} J"
    );
}
