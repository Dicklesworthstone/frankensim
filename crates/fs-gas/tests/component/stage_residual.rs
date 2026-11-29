//! Closed native gas solves participate in the generic residual/analysis tier.

use super::*;
use fs_ports::component::StageResidual;
use fs_ports::component::conformance::check_stage_residual;
use fs_system::elements::{Conductance, HeatCapacity};
use fs_system::{
    AnalysisError, AnalysisKind, BlockSolveMode, BlockSolverPolicy, MonolithicConfig, StateMap,
    StationaryConfig,
};

#[test]
fn condensed_stage_preserves_native_states_outputs_and_receipts() {
    with_cx(&CancelGate::new_clock_free(), |cx| {
        for slope in [0.0, 0.002] {
            let old = parcel(slope, 1.0e6);
            let stale = parcel(0.0, 0.0);
            for insulated in [false, true] {
                for published in [false, true] {
                    let mut cavity = GasCavity::new(old.clone(), controls()).unwrap();
                    if insulated {
                        cavity = cavity.insulated().unwrap();
                    }
                    if published {
                        cavity = cavity.publishing();
                    }
                    let held = [0.015, 7.0];
                    let inputs = if insulated { &held[..1] } else { &held[..] };
                    let dt = 0.001;
                    let case = Case {
                        state: &old,
                        stale: &stale,
                        dt_s: dt,
                        inputs,
                    };
                    check_stage_residual(&cavity, &case, &[], 0.0, 0.0, cx).unwrap();
                    check_port_tangent(&cavity, &case, 2.0e-5, 1.0e-5, cx).unwrap();

                    let width = cavity.ports().len();
                    let (mut proposal_state, mut accepted_state) = (stale.clone(), stale.clone());
                    let mut outputs = vec![0.0; width];
                    let Proposal::Step(receipt) = cavity
                        .propose(&old, dt, inputs, &mut proposal_state, &mut outputs, cx)
                        .unwrap()
                    else {
                        panic!("closed native step does not shorten");
                    };
                    let accepted = cavity
                        .accept(&old, dt, inputs, &[], &mut accepted_state, cx)
                        .unwrap();
                    assert_eq!(accepted_state, proposal_state);
                    assert_eq!(accepted, receipt);
                }
            }
        }
    });
}

#[test]
fn condensed_stage_refuses_streams_bad_shapes_and_cancellation_atomically() {
    let old = parcel(0.0, 0.0);
    let cavity = GasCavity::new(old.clone(), controls()).unwrap();
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let open = cavity.clone().streaming(1.0e-12).unwrap();
        let mut candidate = old.clone();
        let mut output = [123.0; 6];
        assert!(open.initial_guess(&old, 0.001, &[0.0; 6], &mut []).is_err());
        let error = open
            .residual(&old, 0.001, &[0.0; 6], &[], &mut [], &mut output, cx)
            .unwrap_err();
        assert!(matches!(error, GasEnergyError::Invalid(message) if message.contains("streaming")));
        assert_eq!(output, [123.0; 6]);
        assert!(
            open.accept(&old, 0.001, &[0.0; 6], &[], &mut candidate, cx)
                .is_err()
        );
        assert_eq!(candidate, old);

        let mut output = [123.0; 2];
        for (dt, inputs, z) in [
            (0.0, &[0.0, 0.0][..], &[][..]),
            (0.001, &[0.0][..], &[][..]),
            (0.001, &[0.0, f64::NAN][..], &[][..]),
            (0.001, &[0.0, 0.0][..], &[0.0][..]),
            // Volume would become negative; original owner refusal survives.
            (0.001, &[2.0, 0.0][..], &[][..]),
        ] {
            assert!(
                cavity
                    .residual(&old, dt, inputs, z, &mut [], &mut output, cx)
                    .is_err()
            );
            assert_eq!(output, [123.0; 2]);
            assert!(
                cavity
                    .accept(&old, dt, inputs, z, &mut candidate, cx)
                    .is_err()
            );
            assert_eq!(candidate, old);
        }
        assert!(
            cavity
                .jvp_z(
                    &old,
                    0.001,
                    &[0.0; 2],
                    &[],
                    &[1.0],
                    &mut [],
                    &mut output,
                    cx
                )
                .is_err()
        );
        assert_eq!(output, [123.0; 2]);
        assert!(
            cavity
                .vjp_z(
                    &old,
                    0.001,
                    &[0.0; 2],
                    &[],
                    &[],
                    &[f64::NAN; 2],
                    &mut [],
                    cx
                )
                .is_err()
        );
    });
    let cancelled = CancelGate::new_clock_free();
    cancelled.request();
    with_cx(&cancelled, |cx| {
        let (mut candidate, mut output) = (old.clone(), [123.0; 2]);
        assert!(matches!(
            cavity.residual(&old, 0.001, &[0.0; 2], &[], &mut [], &mut output, cx),
            Err(GasEnergyError::Cancelled)
        ));
        assert!(matches!(
            cavity.accept(&old, 0.001, &[0.0; 2], &[], &mut candidate, cx),
            Err(GasEnergyError::Cancelled)
        ));
        assert_eq!(candidate, old);
        assert_eq!(output, [123.0; 2]);
    });
}

/// Constant-Cv gas uses the logarithmic temperature mean; a sensible solid
/// uses its midpoint. Solve their conservative heat exchange independently.
fn thermal_pair_step(t: [f64; 2], c: [f64; 2], g: f64, dt: f64) -> [f64; 2] {
    let mut low = 0.0;
    let mut high = g * (t[0] - t[1]);
    for _ in 0..80 {
        let q = 0.5 * (low + high);
        let next = [t[0] - dt * q / c[0], t[1] + dt * q / c[1]];
        let gas_mean = (next[0] - t[0]) / (next[0] / t[0]).ln();
        let solid_mean = 0.5 * (t[1] + next[1]);
        if q > g * (gas_mean - solid_mean) {
            high = q;
        } else {
            low = q;
        }
    }
    let heat = dt * 0.5 * (low + high);
    [t[0] - heat / c[0], t[1] + heat / c[1]]
}

#[test]
fn monolithic_gas_solid_heat_exchange_matches_independent_energy_oracle() {
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let gas = parcel(0.0, 0.0);
        let capacities = [gas.mass_kg() * 2.5 * R / MOLAR_MASS, 2.0];
        let conductance = 0.5;
        let dt = 0.01;
        for policy in [
            BlockSolverPolicy::InterfaceNewton,
            BlockSolverPolicy::MonolithicNewtonKrylov(MonolithicConfig::default()),
        ] {
            let mut b = SystemBuilder::new();
            let a = b
                .add_with_tangent_and_stage_residual(
                    "gas",
                    GasCavity::new(gas.clone(), controls()).unwrap(),
                    gas.clone(),
                )
                .unwrap();
            let s = b
                .add_with_tangent_and_stage_residual(
                    "solid",
                    HeatCapacity::new(capacities[1]).unwrap(),
                    300.0,
                )
                .unwrap();
            let g = b
                .add_with_tangent_and_stage_residual(
                    "contact",
                    Conductance::new(conductance).unwrap(),
                    (),
                )
                .unwrap();
            let (ga, gb) = (b.port(g, "a").unwrap(), b.port(g, "b").unwrap());
            b.bond(b.port(a, "heat").unwrap(), ga).unwrap();
            b.bond(b.port(s, "heat").unwrap(), gb).unwrap();
            b.boundary(b.port(a, "p").unwrap(), Box::new(|_, _, out| out[0] = 0.0))
                .unwrap();
            let mut system = b.seal().unwrap();
            system.set_solver_policy(policy);
            assert!(system.guess(ga, &[T0]) && system.guess(gb, &[300.0]));
            if matches!(policy, BlockSolverPolicy::MonolithicNewtonKrylov(_)) {
                assert!(
                    system.execution_plan_for_dt(dt).blocks.iter().any(|block| {
                        block.solve_mode == BlockSolveMode::MonolithicNewtonKrylov
                    })
                );
            }
            let mut temperatures = [T0, 300.0];
            for _ in 0..24 {
                temperatures = thermal_pair_step(temperatures, capacities, conductance, dt);
                system.step(dt, cx).unwrap();
                let gas_t = system
                    .state::<ClosedGasParcel>(a)
                    .unwrap()
                    .state()
                    .state()
                    .temperature;
                let solid_t = *system.state::<f64>(s).unwrap();
                close(gas_t, temperatures[0], 2.0e-8);
                close(solid_t, temperatures[1], 2.0e-8);
                close(
                    capacities[0] * (gas_t - T0) + capacities[1] * (solid_t - 300.0),
                    0.0,
                    2.0e-8,
                );
            }
            assert!(system.ledger().energy_residual_j().abs() < 2.0e-8);
            assert!(system.ledger().entropy_generated_j_per_k() > 0.0);
        }
    });
}

#[test]
fn monolithic_piston_preserves_adiabatic_law_and_matches_interface_solve() {
    let build = |policy| {
        let gas = parcel(0.0, 0.0);
        let mut b = SystemBuilder::new();
        let piston = b
            .add_with_tangent_and_stage_residual(
                "piston",
                Mass::new(PISTON_KG).unwrap(),
                Motion {
                    position_m: V0 / PISTON_M2,
                    velocity_m_s: 0.03,
                },
            )
            .unwrap();
        let cavity = b
            .add_with_tangent_and_stage_residual(
                "gas",
                GasCavity::new(gas.clone(), controls())
                    .unwrap()
                    .insulated()
                    .unwrap(),
                gas,
            )
            .unwrap();
        let outside = b
            .add_with_tangent_and_stage_residual(
                "outside",
                Force::new(Waveform::constant(-P0 * PISTON_M2).unwrap()),
                SourceAccount::default(),
            )
            .unwrap();
        b.common_flow_ratios(
            b.port(piston, "p").unwrap(),
            &[
                (b.port(cavity, "p").unwrap(), PISTON_M2),
                (b.port(outside, "p").unwrap(), 1.0),
            ],
        )
        .unwrap();
        let mut system = b.seal().unwrap();
        system.set_solver_policy(policy);
        (system, piston, cavity)
    };
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let (mut monolithic, mass, gas) = build(BlockSolverPolicy::Auto);
        let (mut interface, other_mass, other_gas) = build(BlockSolverPolicy::InterfaceNewton);
        let dt = 1.0e-4;
        assert!(
            monolithic
                .execution_plan_for_dt(dt)
                .blocks
                .iter()
                .any(|block| { block.solve_mode == BlockSolveMode::MonolithicNewtonKrylov })
        );
        for _ in 0..32 {
            monolithic.step(dt, cx).unwrap();
            interface.step(dt, cx).unwrap();
            let parcel = monolithic.state::<ClosedGasParcel>(gas).unwrap();
            let other = interface.state::<ClosedGasParcel>(other_gas).unwrap();
            close(parcel.volume_m3(), other.volume_m3(), 1.0e-12);
            close(
                parcel.state().state().temperature,
                other.state().state().temperature,
                1.0e-7,
            );
            close(
                monolithic.state::<Motion>(mass).unwrap().velocity_m_s,
                interface.state::<Motion>(other_mass).unwrap().velocity_m_s,
                1.0e-7,
            );
            close(
                parcel.state().state().pressure * (parcel.volume_m3() / V0).powf(1.4),
                P0,
                1.0e-5,
            );
        }
        assert!(monolithic.ledger().energy_residual_j().abs() < 1.0e-8);
    });
}

struct GasTemperature(NodeId);

impl StateMap for GasTemperature {
    fn dim(&self) -> usize {
        1
    }

    fn read(&self, system: &System, out: &mut [f64]) -> Result<(), AnalysisError> {
        let gas = system
            .state::<ClosedGasParcel>(self.0)
            .ok_or(AnalysisError::Invalid { what: "gas parcel" })?;
        out[0] = gas.state().state().temperature;
        Ok(())
    }

    fn write(&self, system: &mut System, state: &[f64]) -> Result<(), AnalysisError> {
        let gas = system
            .state::<ClosedGasParcel>(self.0)
            .ok_or(AnalysisError::Invalid { what: "gas parcel" })?;
        let state = gas
            .at_volume_temperature(gas.volume_m3(), state[0])
            .map_err(|_| AnalysisError::Invalid {
                what: "gas temperature",
            })?;
        system.set_accepted_state(self.0, state)?;
        Ok(())
    }
}

#[test]
fn stationary_gas_bath_equilibrium_uses_same_graph_and_restores_transient_state() {
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let gas = parcel(0.002, 1.0e6);
        let mut b = SystemBuilder::new();
        let a = b
            .add_with_tangent_and_stage_residual(
                "gas",
                GasCavity::new(gas.clone(), controls()).unwrap(),
                gas.clone(),
            )
            .unwrap();
        let g = b
            .add_with_tangent_and_stage_residual("contact", Conductance::new(0.5).unwrap(), ())
            .unwrap();
        let contact = b.port(g, "a").unwrap();
        b.bond(b.port(a, "heat").unwrap(), contact).unwrap();
        b.boundary(
            b.port(g, "b").unwrap(),
            Box::new(|_, _, out| out[0] = 320.0),
        )
        .unwrap();
        b.boundary(b.port(a, "p").unwrap(), Box::new(|_, _, out| out[0] = 0.0))
            .unwrap();
        let mut system = b.seal().unwrap();
        system
            .check_analysis_capabilities(AnalysisKind::Stationary)
            .unwrap();
        assert!(system.guess(contact, &[T0]));
        let config = StationaryConfig {
            probe_dt_s: 0.1,
            absolute_tolerance: 1.0e-7,
            ..StationaryConfig::default()
        };
        let solution = system
            .solve_stationary(&GasTemperature(a), config, cx)
            .unwrap();
        close(solution.state[0], 320.0, 1.0e-5);
        assert_eq!(system.state::<ClosedGasParcel>(a).unwrap(), &gas);
        assert_eq!(system.time_s(), 0.0);
    });
}
