//! The battery-fed synchronous drive as a Component: the hand-written control
//! loop of `battery_synchronous_speed.rs` reproduced bit for bit, one duty held
//! across plant substeps, and a saved state that continues as if never stopped.
//! Numerical fixture only: no stability, overcurrent or measured-motor claim.

#![allow(clippy::float_cmp)]

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_control::speed::{
    ShaftPowerLimits, SpeedCommand, SpeedController, SpeedControllerParameters,
    SpeedControllerState,
};
use fs_control::synchronous::{
    CurrentControllerParameters, CurrentControllerState, SynchronousCurrentController,
    SynchronousMeasurement,
};
use fs_control::synchronous_drive::{
    BatteryInverterControls, BatteryParameters, HEAT_PORTS, InverterParameters, SolveBudget,
    SolveControls, SynchronousBatteryDrive, SynchronousDriveError, SynchronousDriveParameters,
    SynchronousDriveStart, SynchronousDriveState, SynchronousMotorParameters,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_phs::circuit::battery::{BatteryOcvCurve, BatterySource};
use fs_phs::circuit::synchronous::SynchronousMotor;
use fs_phs::circuit::synchronous::inverter::AveragedSynchronousInverter;
use fs_phs::circuit::synchronous::inverter::battery::PreparedBatterySynchronousInverter;
use fs_ports::component::conformance::{Case, check_component};
use fs_ports::component::{Component, Proposal, Receipt};

const TS: f64 = 2e-4;
const CURRENT_LIMIT: f64 = 8.0;
/// Rotor, stator, eleven temperatures, target speed.
const INPUTS: usize = 2 + HEAT_PORTS.len() + 1;
const OUTPUTS: usize = INPUTS - 1;

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 44,
                kernel_id: 1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

/// The devices, gains and limits of `battery_synchronous_speed.rs`.
fn parameters() -> SynchronousDriveParameters {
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
        capacity_c: 20.0,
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
            sample_period_s: TS,
            proportional_gain_nm_s_per_rad: 0.4,
            integral_gain_nm_per_rad: 4.0,
            anti_windup_time_s: 0.05,
        },
        current: CurrentControllerParameters {
            sample_period_s: TS,
            pole_pairs: motor.pole_pairs,
            proportional_gain_ohm: [2.0; 2],
            integral_gain_ohm_per_s: [200.0; 2],
            anti_windup_time_s: [0.002; 2],
            winding_resistance_ohm: motor.winding_resistance_ohm,
            current_limit_a: CURRENT_LIMIT,
        },
        limits: ShaftPowerLimits {
            positive_torque_limit_nm: 3.0,
            negative_torque_limit_nm: 3.0,
            motoring_power_w: 40.0,
            regeneration_power_w: 15.0,
        },
        d_current_a: 0.0,
    }
}

const START: SynchronousDriveStart = SynchronousDriveStart {
    soc: 0.75,
    polarization_v: 0.0,
    battery_bus_v: 25.0,
    inverter_bus_v: 25.0,
    current_dq_a: [0.0; 2],
    angle_rad: 0.1,
    shaft_rad_s: [0.0; 2],
};

fn inputs(torques: [f64; 2], target: f64) -> [f64; INPUTS] {
    let mut inputs = [300.0; INPUTS];
    inputs[..2].copy_from_slice(&torques);
    inputs[INPUTS - 1] = target;
    inputs
}

/// One accepted step of `dt_s`; the drive must take it whole.
fn step(
    drive: &SynchronousBatteryDrive,
    state: &mut SynchronousDriveState,
    dt_s: f64,
    inputs: &[f64; INPUTS],
    cx: &Cx<'_>,
) -> (Receipt, [f64; OUTPUTS]) {
    let mut next = *state;
    let mut outputs = [f64::NAN; OUTPUTS];
    match drive.propose(state, dt_s, inputs, &mut next, &mut outputs, cx) {
        Ok(Proposal::Step(receipt)) => {
            *state = next;
            (receipt, outputs)
        }
        other => panic!("the drive did not take a step of {dt_s} s: {other:?}"),
    }
}

/// The owners joined by hand, as `battery_synchronous_speed.rs` joins them.
struct ByHand {
    plant: PreparedBatterySynchronousInverter,
    speed: SpeedController,
    current: SynchronousCurrentController,
    outer: SpeedControllerState,
    inner: CurrentControllerState,
    state: [f64; 9],
}

impl ByHand {
    fn new(p: &SynchronousDriveParameters) -> Self {
        let motor = SynchronousMotor::new(p.motor).unwrap();
        let shafts = motor.state([0.0; 2], 0.1, [0.0; 2]).unwrap();
        let curve = BatteryOcvCurve::new(p.capacity_c, &p.soc_voltage).unwrap();
        let drive = AveragedSynchronousInverter::new(motor, p.inverter)
            .unwrap()
            .with_battery_source(
                BatterySource::new(curve, p.battery).unwrap(),
                p.lead_resistance_ohm,
            )
            .unwrap();
        let state = drive.state(0.75, 0.0, 25.0, 25.0, &shafts).unwrap();
        let controls = BatteryInverterControls {
            solve: p.controls.solve,
            backtracking_halvings: p.controls.backtracking_halvings,
            absolute_energy_tolerance_j: p.controls.absolute_energy_tolerance_j,
            relative_energy_tolerance: p.controls.relative_energy_tolerance,
        };
        Self {
            plant: drive.prepare_controlled(controls, || false).unwrap(),
            speed: SpeedController::new(p.speed).unwrap(),
            current: SynchronousCurrentController::new(p.current).unwrap(),
            outer: SpeedControllerState::default(),
            inner: CurrentControllerState::default(),
            state,
        }
    }

    fn step(&mut self, limits: ShaftPowerLimits, torques: [f64; 2], target: f64) {
        let point = self.plant.machine_operating_point(&self.state).unwrap();
        let measured = SynchronousMeasurement {
            current_alpha_beta_a: point.current_alpha_beta_a,
            flux_alpha_beta_wb: [self.state[4], self.state[5]],
            relative_mechanical_angle_rad: self.state[6],
            shaft_speed_rad_s: point.shaft_speed_rad_s,
            dc_bus_voltage_v: self.state[3] / 0.15,
        };
        let command = SpeedCommand {
            relative_speed_rad_s: target,
            feedforward_torque_nm: 0.0,
        };
        let demand = self
            .speed
            .demand_controlled(
                &self.outer,
                measured.shaft_speed_rad_s,
                command,
                limits,
                || false,
            )
            .unwrap();
        let allocation = self
            .plant
            .current_reference_for_torque_controlled(
                demand.requested_torque_nm,
                0.0,
                CURRENT_LIMIT,
                || false,
            )
            .unwrap();
        let outer = demand
            .finish_controlled(allocation.achievable_torque_nm, || false)
            .unwrap();
        let inner = self
            .current
            .propose_controlled(&self.inner, &measured, allocation.current_dq_a, || false)
            .unwrap();
        let mut next = [0.0; 9];
        self.plant
            .step_controlled(
                &self.state,
                inner.duty_high_fraction,
                torques,
                TS,
                &mut next,
                || false,
            )
            .unwrap();
        self.outer = outer.next_state;
        self.inner = inner.next_state;
        self.state = next;
    }
}

#[test]
fn the_component_is_the_hand_written_loop_bit_for_bit() {
    with_cx(|cx| {
        let p = parameters();
        let drive = SynchronousBatteryDrive::new(p.clone()).unwrap();
        let mut state = drive.start(START).unwrap();
        let mut by_hand = ByHand::new(&p);
        let energy_at_start = drive.stored_energy_j(&state).unwrap();
        let (mut shaft_work_j, mut heat_j, mut loss_j) = (0.0, 0.0, 0.0);
        // Speed up, take a load between the shafts, then brake into the battery.
        for (target, torques, samples) in [
            (15.0, [0.0, 0.0], 4000_u32),
            (15.0, [-0.2, 0.2], 2000),
            (5.0, [0.0, 0.0], 3000),
        ] {
            let charge = state.plant()[0];
            for _ in 0..samples {
                let (receipt, outputs) = step(&drive, &mut state, TS, &inputs(torques, target), cx);
                by_hand.step(p.limits, torques, target);
                assert_eq!(
                    state.plant().map(f64::to_bits),
                    by_hand.state.map(f64::to_bits)
                );
                shaft_work_j += (torques[0] * outputs[0] + torques[1] * outputs[1]) * TS;
                heat_j -= outputs[2..].iter().sum::<f64>() * TS;
                loss_j += receipt.numerical_loss_j;
            }
            let reading = drive.read(&state).unwrap();
            let relative = reading.shaft_rad_s[0] - reading.shaft_rad_s[1];
            assert!((relative - target).abs() < 0.5, "{relative} for {target}");
            let returned_c = state.plant()[0] - charge;
            assert_eq!(
                returned_c > 0.0,
                target < 10.0,
                "charge moved {returned_c} C"
            );
        }
        let reading = drive.read(&state).unwrap();
        assert_eq!(reading.samples, 9000);
        assert!(reading.current_limited_samples > 0 && reading.power_limited_samples > 0);
        // Every joule: the shafts' work and the heat ports explain the storage.
        let stored_j = drive.stored_energy_j(&state).unwrap() - energy_at_start;
        let defect_j = shaft_work_j - heat_j - stored_j;
        // The totals the drive keeps are the ones its ports passed on.
        assert!((reading.heat_j.iter().sum::<f64>() - heat_j).abs() < 1e-9 * heat_j);
        assert!((reading.shaft_work_j.iter().sum::<f64>() - shaft_work_j).abs() < 1e-9);
        assert!(heat_j > 0.1, "{heat_j}");
        assert!(
            defect_j.abs() < 1e-6,
            "{defect_j} J against {heat_j} J of heat"
        );
        assert!(loss_j.abs() < 1e-6, "{loss_j}");
    });
}

#[test]
fn one_duty_is_held_across_plant_substeps_and_no_step_crosses_a_sample() {
    with_cx(|cx| {
        let drive = SynchronousBatteryDrive::new(parameters()).unwrap();
        let mut state = drive.start(START).unwrap();
        let wanted = inputs([0.0; 2], 15.0);
        for period in 1..=40_u64 {
            let mut duty = None;
            for _ in 0..4 {
                step(&drive, &mut state, TS / 4.0, &wanted, cx);
                let reading = drive.read(&state).unwrap();
                assert_eq!(reading.samples, period);
                assert_eq!(*duty.get_or_insert(reading.duty), reading.duty);
            }
            assert_eq!(drive.next_event_s(&state), Some(TS));
        }
        // The finer plant steps change the integration error, not the drive.
        let mut whole = drive.start(START).unwrap();
        for _ in 0..40 {
            step(&drive, &mut whole, TS, &wanted, cx);
        }
        let [fine, coarse] = [&state, &whole].map(|s| drive.read(s).unwrap().shaft_rad_s[0]);
        assert!(
            fine > 0.1 && (fine - coarse).abs() < 1e-3 * fine,
            "{fine} {coarse}"
        );
        // Halfway through a period, half a period is the most it will take.
        step(&drive, &mut whole, TS / 2.0, &wanted, cx);
        let mut next = whole;
        let mut outputs = [f64::NAN; OUTPUTS];
        let refused = drive.propose(&whole, TS, &wanted, &mut next, &mut outputs, cx);
        assert!(
            matches!(refused, Ok(Proposal::Shorten { dt_s }) if dt_s == TS / 2.0),
            "{refused:?}"
        );
        assert_eq!(next, whole);
        assert_eq!(drive.limit_dt_s(&whole, 1.0).unwrap(), TS / 2.0);
    });
}

#[test]
fn a_saved_drive_continues_as_if_it_had_not_stopped() {
    with_cx(|cx| {
        let drive = SynchronousBatteryDrive::new(parameters()).unwrap();
        let mut state = drive.start(START).unwrap();
        let wanted = inputs([-0.1, 0.1], 12.0);
        // Stop inside a control period, with a duty held.
        for _ in 0..601 {
            step(&drive, &mut state, TS / 2.0, &wanted, cx);
        }
        let mut words = Vec::new();
        assert!(drive.encode_state(&state, &mut words));
        // A second drive with fresh scratch reads the state back.
        let other = SynchronousBatteryDrive::new(parameters()).unwrap();
        let mut resumed = other.decode_state(&words).unwrap();
        assert_eq!(resumed, state);
        for _ in 0..200 {
            step(&drive, &mut state, TS / 2.0, &wanted, cx);
            step(&other, &mut resumed, TS / 2.0, &wanted, cx);
        }
        assert_eq!(resumed, state);
        // A count that cannot be, a broken clock, a duty above one, a loss that
        // gave heat back and a cut state are refused.
        for (index, word) in [
            (19, words[18] + 1),
            (16, TS.to_bits()),
            (12, 1.5_f64.to_bits()),
            (25, (-1.0_f64).to_bits()),
        ] {
            let mut bad = words.clone();
            bad[index] = word;
            assert!(drive.decode_state(&bad).is_none(), "word {index}");
        }
        assert!(drive.decode_state(&words[1..]).is_none());
    });
}

#[test]
fn the_drive_passes_the_component_conformance_checks() {
    with_cx(|cx| {
        let drive = SynchronousBatteryDrive::new(parameters()).unwrap();
        let state = drive.start(START).unwrap();
        let mut stale = state;
        step(&drive, &mut stale, TS, &inputs([0.3, -0.3], -9.0), cx);
        for (torques, target) in [([0.0; 2], 15.0), ([-0.4, 0.1], 15.0), ([0.2, 0.2], -3.0)] {
            let case = Case {
                state: &state,
                stale: &stale,
                dt_s: TS,
                inputs: &inputs(torques, target),
            };
            check_component(&drive, &case, cx).unwrap();
        }
    });
}

#[test]
fn parts_that_do_not_fit_together_are_refused() {
    let refusal = |change: fn(&mut SynchronousDriveParameters)| {
        let mut p = parameters();
        change(&mut p);
        SynchronousBatteryDrive::new(p).unwrap_err()
    };
    assert!(matches!(
        refusal(|p| p.current.sample_period_s = 1e-4),
        SynchronousDriveError::Invalid { what } if what.contains("one sample period")
    ));
    assert!(matches!(
        refusal(|p| p.current.pole_pairs = 4),
        SynchronousDriveError::Invalid { what } if what.contains("pole pairs")
    ));
    assert!(matches!(
        refusal(|p| p.d_current_a = -9.0),
        SynchronousDriveError::Invalid { what } if what.contains("current limit")
    ));
    assert!(matches!(
        refusal(|p| p.lead_resistance_ohm = 0.0),
        SynchronousDriveError::Plant(_)
    ));
    let drive = SynchronousBatteryDrive::new(parameters()).unwrap();
    let overfull = SynchronousDriveStart { soc: 1.2, ..START };
    assert!(drive.start(overfull).is_err());
    // A flat battery stops the run instead of going below empty.
    let empty = SynchronousDriveStart { soc: 0.0, ..START };
    let mut state = drive.start(empty).unwrap();
    with_cx(|cx| {
        let wanted = inputs([-1.0, 1.0], 15.0);
        let refused = (0..20_000).find_map(|_| {
            let mut next = state;
            let mut outputs = [f64::NAN; OUTPUTS];
            let answer = drive.propose(&state, TS, &wanted, &mut next, &mut outputs, cx);
            state = next;
            answer.err()
        });
        let refused = refused.expect("an empty battery cannot drive the load");
        assert!(
            matches!(
                refused,
                SynchronousDriveError::Step(_) | SynchronousDriveError::Plant(_)
            ),
            "{refused}"
        );
    });
}
