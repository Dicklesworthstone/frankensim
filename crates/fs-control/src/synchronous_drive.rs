//! A battery-fed synchronous motor drive under speed control, as one Component.
//!
//! [`SynchronousBatteryDrive`] joins owners that already exist and adds no
//! integration of its own. fs-phs advances the battery, its lead, the averaged
//! three-phase inverter, the magnetic field and both shafts in one native solve
//! ([`PreparedBatterySynchronousInverter`]). This crate's [`SpeedController`]
//! asks for a torque, the machine's own magnetic law turns it into a current,
//! and [`SynchronousCurrentController`] turns the current into three duties.
//!
//! The controllers sample the accepted state at the start of each control
//! period. The duties are held until the next sample, so the system may step at
//! the control period or below it: a stiff gear mesh on the shaft can be
//! resolved without changing the controller. No step crosses a sample.
//!
//! # Ports
//!
//! `rotor` and `stator` take the external shaft torques \[N m\] and return the
//! absolute shaft speeds \[rad/s\]. The eleven [`HEAT_PORTS`] each take a
//! temperature \[K\] and return that loss's heat. `target_speed` \[rad/s\] is the
//! wanted speed of the rotor relative to the stator.
//!
//! # What it does not model
//!
//! Resistances keep their authored values at every temperature. The inverter is
//! the averaged one: no switching ripple, switching heat, dead time or device
//! limit. The magnetic law is linear in each axis. The controllers read the true
//! state: no sensor, observer, delay or noise. Nothing here certifies that the
//! authored gains are stable.

use core::cell::RefCell;
use core::fmt;
use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::dd::Dd;
use fs_math::det;
use fs_phs::circuit::battery::{BatteryOcvCurve, BatterySource};
use fs_phs::circuit::synchronous::SynchronousMotor;
use fs_phs::circuit::synchronous::inverter::AveragedSynchronousInverter;
use fs_phs::circuit::synchronous::inverter::battery::{
    BatteryInverterStep, PreparedBatterySynchronousInverter,
};
use fs_phs::{PhsError, PreparedStepError, arithmetic_rounding_floor};
use fs_ports::component::{
    Class, Component, ContractViolation, PortLayout, PortRole, PortSpec, Proposal, Receipt,
};
use fs_ports::{CoupleError, PortKind, StableId};

pub use fs_phs::SolveBudget;
pub use fs_phs::circuit::battery::BatteryParameters;
pub use fs_phs::circuit::synchronous::SynchronousMotorParameters;
pub use fs_phs::circuit::synchronous::inverter::InverterParameters;
pub use fs_phs::circuit::synchronous::inverter::battery::BatteryInverterControls;

use crate::ControlError;
use crate::component::{is_sample_phase, phase_after, step_within_sample, until_sample};
use crate::linearize::{LinearModel, linearize_continuous};
use crate::speed::{
    ShaftPowerLimits, SpeedCommand, SpeedController, SpeedControllerParameters,
    SpeedControllerState,
};
use crate::synchronous::{
    CurrentControllerParameters, CurrentControllerState, SynchronousCurrentController,
    SynchronousMeasurement,
};

/// The heat ports, in the order fs-phs lists the losses: the battery's series
/// and polarization resistance, the lead, the motor's winding and bearing, then
/// each phase's high and low switch channel.
pub const HEAT_PORTS: [&str; 11] = [
    "heat_battery_series",
    "heat_battery_polarization",
    "heat_lead",
    "heat_winding",
    "heat_bearing",
    "heat_a_high",
    "heat_a_low",
    "heat_b_high",
    "heat_b_low",
    "heat_c_high",
    "heat_c_low",
];

/// The signal input holding the wanted relative shaft speed \[rad/s\].
pub const TARGET_PORT: &str = "target_speed";

const SHAFTS: usize = 2;
const POWER_AND_HEAT: usize = SHAFTS + HEAT_PORTS.len();
const STATE_WORDS: usize = 35;

/// The drive as authored: every device, the native solve and both controllers.
#[derive(Clone, Debug, PartialEq)]
pub struct SynchronousDriveParameters {
    /// Usable battery capacity \[C\].
    pub capacity_c: f64,
    /// The open-circuit voltage's knots: state of charge, volts.
    pub soc_voltage: Vec<(f64, f64)>,
    /// The battery's resistances and capacitances.
    pub battery: BatteryParameters,
    /// The lead between battery and inverter \[ohm\].
    pub lead_resistance_ohm: f64,
    /// The inverter's bus capacitor and channel resistances.
    pub inverter: InverterParameters,
    /// The motor.
    pub motor: SynchronousMotorParameters,
    /// The native solve and its energy allowances.
    pub controls: SolveControls,
    /// The outer speed loop. Its sample period is the drive's control period.
    pub speed: SpeedControllerParameters,
    /// The inner current loop. It has the speed loop's sample period and the
    /// motor's pole pairs.
    pub current: CurrentControllerParameters,
    /// The torque and power the speed loop may ask for.
    pub limits: ShaftPowerLimits,
    /// The held d-axis current \[A\]: zero, or negative to weaken the field.
    pub d_current_a: f64,
}

/// [`BatteryInverterControls`] as plain comparable values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveControls {
    /// Newton residual limits and update count.
    pub solve: SolveBudget,
    /// Halvings a Newton update may take.
    pub backtracking_halvings: u8,
    /// Largest energy defect of a step \[J\], before the relative part.
    pub absolute_energy_tolerance_j: f64,
    /// Largest energy defect of a step relative to its own energy exchange.
    pub relative_energy_tolerance: f64,
}

/// Where a drive starts, in physical quantities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynchronousDriveStart {
    /// Battery state of charge, 0 to 1.
    pub soc: f64,
    /// Voltage across the battery's polarization capacitor \[V\].
    pub polarization_v: f64,
    /// Voltage of the battery's own bus capacitor \[V\].
    pub battery_bus_v: f64,
    /// Voltage of the inverter's bus capacitor \[V\].
    pub inverter_bus_v: f64,
    /// Winding currents along the rotor's d and q axes \[A\].
    pub current_dq_a: [f64; 2],
    /// Rotor angle relative to the stator \[rad\].
    pub angle_rad: f64,
    /// Absolute rotor and stator speeds \[rad/s\].
    pub shaft_rad_s: [f64; 2],
}

/// Accepted state: fs-phs's nine coordinates, both controllers' integrals, the
/// held command, the sample clock and the totals since the start. Only the nine
/// coordinates store energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynchronousDriveState {
    plant: [f64; 9],
    speed: SpeedControllerState,
    current: CurrentControllerState,
    duty: [f64; 3],
    torque_command_nm: f64,
    phase_s: Dd,
    samples: u64,
    current_limited: u64,
    power_limited: u64,
    voltage_limited: u64,
    heat_j: [f64; HEAT_PORTS.len()],
    shaft_work_j: [f64; SHAFTS],
}

impl SynchronousDriveState {
    /// fs-phs's coordinates: battery chemical, polarization and bus charge \[C\],
    /// inverter bus charge \[C\], stator alpha and beta flux \[Wb\], relative shaft
    /// angle \[rad\], rotor and stator angular momentum \[N m s\].
    #[must_use]
    pub const fn plant(&self) -> &[f64; 9] {
        &self.plant
    }

    /// Controller samples accepted so far.
    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.samples
    }
}

/// What a drive's state means, computed by the owners of its laws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveReading {
    /// Battery state of charge, 0 to 1.
    pub soc: f64,
    /// Voltage across the battery's polarization capacitor \[V\].
    pub polarization_v: f64,
    /// Voltage of the battery's bus capacitor \[V\].
    pub battery_bus_v: f64,
    /// Voltage of the inverter's bus capacitor \[V\].
    pub inverter_bus_v: f64,
    /// Current in the lead, from the battery to the inverter \[A\].
    pub lead_current_a: f64,
    /// Winding currents along the rotor's d and q axes \[A\], power invariant.
    pub current_dq_a: [f64; 2],
    /// The three winding currents \[A\].
    pub phase_current_a: [f64; 3],
    /// Absolute rotor and stator speeds \[rad/s\].
    pub shaft_rad_s: [f64; 2],
    /// Rotor angle relative to the stator \[rad\].
    pub angle_rad: f64,
    /// Electromagnetic torque on the rotor \[N m\]; the stator takes its negative.
    pub electromagnetic_torque_nm: f64,
    /// Torque both controllers last agreed to \[N m\].
    pub torque_command_nm: f64,
    /// The three high-side duties held since the last sample.
    pub duty: [f64; 3],
    /// Controller samples taken.
    pub samples: u64,
    /// Samples at which the current limit cut the wanted torque.
    pub current_limited_samples: u64,
    /// Samples at which a shaft power limit cut the wanted torque.
    pub power_limited_samples: u64,
    /// Samples at which the bus voltage could not give the wanted voltage.
    pub voltage_limited_samples: u64,
    /// Heat of each loss since the start \[J\], in [`HEAT_PORTS`] order.
    pub heat_j: [f64; HEAT_PORTS.len()],
    /// Work the external torques did on the rotor and the stator since the
    /// start \[J\], negative where the drive did work on its load.
    pub shaft_work_j: [f64; SHAFTS],
}

/// Refusal of one of the drive's owners or of its Component boundary.
#[derive(Debug)]
pub enum SynchronousDriveError {
    /// A controller refused its parameters or a sample.
    Control(ControlError),
    /// fs-phs refused the devices or a state.
    Plant(PhsError),
    /// fs-phs refused the step, unchanged.
    Step(PreparedStepError),
    /// Invalid or repeated port metadata.
    Port(ContractViolation),
    /// An invalid port identifier.
    Identifier(CoupleError),
    /// A shape, value or combination that is refused.
    Invalid {
        /// What was refused.
        what: &'static str,
    },
    /// Cancellation was requested.
    Cancelled,
}

impl fmt::Display for SynchronousDriveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Control(error) => write!(f, "drive controller refused: {error}"),
            Self::Plant(error) => write!(f, "drive refused: {error}"),
            Self::Step(error) => write!(f, "drive step refused: {error}"),
            Self::Port(error) => write!(f, "drive port refused: {error:?}"),
            Self::Identifier(error) => write!(f, "drive port identifier refused: {error:?}"),
            Self::Invalid { what } => write!(f, "drive refused: {what}"),
            Self::Cancelled => f.write_str("drive step cancelled"),
        }
    }
}

impl std::error::Error for SynchronousDriveError {}

impl From<ControlError> for SynchronousDriveError {
    fn from(error: ControlError) -> Self {
        match error {
            ControlError::Cancelled => Self::Cancelled,
            other => Self::Control(other),
        }
    }
}

impl From<PhsError> for SynchronousDriveError {
    fn from(error: PhsError) -> Self {
        Self::Plant(error)
    }
}

impl From<PreparedStepError> for SynchronousDriveError {
    fn from(error: PreparedStepError) -> Self {
        match error {
            PreparedStepError::Cancelled => Self::Cancelled,
            other @ PreparedStepError::Solver(_) => Self::Step(other),
        }
    }
}

const fn invalid(what: &'static str) -> SynchronousDriveError {
    SynchronousDriveError::Invalid { what }
}

/// The battery-fed synchronous motor drive with its speed and current control.
///
/// See the module documentation for the ports, the sampling and the limits of
/// the model. fs-phs's numerical workspace is private scratch: every step reads
/// the supplied state, duties, torques and duration again, so a refused or
/// repeated trial needs no rollback.
pub struct SynchronousBatteryDrive {
    parameters: SynchronousDriveParameters,
    motor: SynchronousMotor,
    speed: SpeedController,
    current: SynchronousCurrentController,
    plant: RefCell<PreparedBatterySynchronousInverter>,
    ports: Vec<PortSpec>,
}

impl fmt::Debug for SynchronousBatteryDrive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynchronousBatteryDrive")
            .field("parameters", &self.parameters)
            .finish_non_exhaustive()
    }
}

impl SynchronousBatteryDrive {
    /// Join the devices and controllers of `parameters`.
    ///
    /// # Errors
    /// An owner's refusal of its own part; controllers with different sample
    /// periods, or a current controller whose pole pairs are not the motor's.
    pub fn new(parameters: SynchronousDriveParameters) -> Result<Self, SynchronousDriveError> {
        let p = &parameters;
        if p.speed.sample_period_s.to_bits() != p.current.sample_period_s.to_bits() {
            return Err(invalid(
                "the speed and current controllers share one sample period",
            ));
        }
        if p.current.pole_pairs != p.motor.pole_pairs {
            return Err(invalid(
                "the current controller and the motor have the same pole pairs",
            ));
        }
        if !p.d_current_a.is_finite() || p.d_current_a.abs() > p.current.current_limit_a {
            return Err(invalid("the held d current is within the current limit"));
        }
        let speed = SpeedController::new(p.speed)?;
        let current = SynchronousCurrentController::new(p.current)?;
        // The speed controller's own admission of the four capabilities.
        speed.demand_controlled(
            &SpeedControllerState::default(),
            [0.0; 2],
            SpeedCommand {
                relative_speed_rad_s: 0.0,
                feedforward_torque_nm: 0.0,
            },
            p.limits,
            || false,
        )?;
        let curve = BatteryOcvCurve::new(p.capacity_c, &p.soc_voltage)?;
        let battery = BatterySource::new(curve, p.battery)?;
        let plant = AveragedSynchronousInverter::new(SynchronousMotor::new(p.motor)?, p.inverter)?
            .with_battery_source(battery, p.lead_resistance_ohm)?
            .prepare_controlled(
                BatteryInverterControls {
                    solve: p.controls.solve,
                    backtracking_halvings: p.controls.backtracking_halvings,
                    absolute_energy_tolerance_j: p.controls.absolute_energy_tolerance_j,
                    relative_energy_tolerance: p.controls.relative_energy_tolerance,
                },
                || false,
            )?;
        Ok(Self {
            motor: SynchronousMotor::new(p.motor)?,
            speed,
            current,
            plant: RefCell::new(plant),
            ports: port_specs()?,
            parameters,
        })
    }

    /// The parameters the drive was built with.
    #[must_use]
    pub const fn parameters(&self) -> &SynchronousDriveParameters {
        &self.parameters
    }

    /// The control period \[s\]. No step is longer.
    #[must_use]
    pub const fn sample_period_s(&self) -> f64 {
        self.parameters.speed.sample_period_s
    }

    /// The state at `start`, at a sample boundary with both integrals at zero.
    ///
    /// # Errors
    /// fs-phs's refusal of a charge, voltage, current or speed.
    pub fn start(
        &self,
        start: SynchronousDriveStart,
    ) -> Result<SynchronousDriveState, SynchronousDriveError> {
        let p = &self.parameters;
        let motor = self
            .motor
            .state(start.current_dq_a, start.angle_rad, start.shaft_rad_s)?;
        if !(0.0..=1.0).contains(&start.soc) {
            return Err(invalid("the battery starts between empty and full"));
        }
        let mut plant = [
            start.soc * p.capacity_c,
            start.polarization_v * p.battery.polarization_capacitance_f,
            start.battery_bus_v * p.battery.bus_capacitance_f,
            start.inverter_bus_v * p.inverter.dc_capacitance_f,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        plant[4..].copy_from_slice(&motor);
        let state = SynchronousDriveState {
            plant,
            speed: SpeedControllerState::default(),
            current: CurrentControllerState::default(),
            duty: [0.5; 3],
            torque_command_nm: 0.0,
            phase_s: Dd::ZERO,
            samples: 0,
            current_limited: 0,
            power_limited: 0,
            voltage_limited: 0,
            heat_j: [0.0; HEAT_PORTS.len()],
            shaft_work_j: [0.0; SHAFTS],
        };
        self.check(&state)?;
        Ok(state)
    }

    /// What `state` means in volts, amperes, speeds and torque.
    ///
    /// # Errors
    /// A state outside its owners' laws.
    pub fn read(
        &self,
        state: &SynchronousDriveState,
    ) -> Result<DriveReading, SynchronousDriveError> {
        self.check(state)?;
        let p = &self.parameters;
        let point = self.prepared()?.machine_operating_point(&state.plant)?;
        let battery_bus_v = state.plant[2] / p.battery.bus_capacitance_f;
        let inverter_bus_v = state.plant[3] / p.inverter.dc_capacitance_f;
        Ok(DriveReading {
            soc: state.plant[0] / p.capacity_c,
            polarization_v: state.plant[1] / p.battery.polarization_capacitance_f,
            battery_bus_v,
            inverter_bus_v,
            lead_current_a: (battery_bus_v - inverter_bus_v) / p.lead_resistance_ohm,
            current_dq_a: point.current_dq_a,
            phase_current_a: point.phase_current_a,
            shaft_rad_s: point.shaft_speed_rad_s,
            angle_rad: state.plant[6],
            electromagnetic_torque_nm: point.electromagnetic_torque_nm,
            torque_command_nm: state.torque_command_nm,
            duty: state.duty,
            samples: state.samples,
            current_limited_samples: state.current_limited,
            power_limited_samples: state.power_limited,
            voltage_limited_samples: state.voltage_limited,
            heat_j: state.heat_j,
            shaft_work_j: state.shaft_work_j,
        })
    }

    fn prepared(
        &self,
    ) -> Result<core::cell::Ref<'_, PreparedBatterySynchronousInverter>, SynchronousDriveError>
    {
        self.plant
            .try_borrow()
            .map_err(|_| invalid("reentrant use of the numerical workspace"))
    }

    fn energy(&self, state: &SynchronousDriveState) -> Result<f64, SynchronousDriveError> {
        let energy = self.prepared()?.system().hamiltonian(&state.plant);
        if energy.is_finite() {
            Ok(energy)
        } else {
            Err(invalid("the drive's stored energy is not finite"))
        }
    }

    fn check(&self, state: &SynchronousDriveState) -> Result<(), SynchronousDriveError> {
        // The owner's admission of charges, bus voltage and stored energy.
        self.prepared()?.machine_operating_point(&state.plant)?;
        let counts = [
            state.current_limited,
            state.power_limited,
            state.voltage_limited,
        ];
        let totals = state.heat_j.iter().chain(&state.shaft_work_j);
        let at_start = state.phase_s == Dd::ZERO
            && state.torque_command_nm == 0.0
            && totals.clone().all(|total| *total == 0.0);
        if !state.speed.integral_torque_nm.is_finite()
            || !state
                .current
                .integral_voltage_dq_v
                .iter()
                .all(|v| v.is_finite())
            || !state.duty.iter().all(|duty| (0.0..=1.0).contains(duty))
            || !state.torque_command_nm.is_finite()
            || !is_sample_phase(state.phase_s, self.sample_period_s())
            || counts.iter().any(|&count| count > state.samples)
            || !totals.clone().all(|total| total.is_finite())
            || state.heat_j.iter().any(|&heat| heat < 0.0)
            || (state.samples == 0 && !at_start)
        {
            return Err(invalid("invalid controller state or sample clock"));
        }
        Ok(())
    }

    /// Take one controller sample of `state`'s accepted plant and hold its
    /// command in `state`.
    fn sample(
        &self,
        plant: &PreparedBatterySynchronousInverter,
        state: &mut SynchronousDriveState,
        target_rad_s: f64,
        cx: &Cx<'_>,
    ) -> Result<(), SynchronousDriveError> {
        let cancelled = || cx.is_cancel_requested();
        let p = &self.parameters;
        let point = plant.machine_operating_point(&state.plant)?;
        let demand = self.speed.demand_controlled(
            &state.speed,
            point.shaft_speed_rad_s,
            SpeedCommand {
                relative_speed_rad_s: target_rad_s,
                feedforward_torque_nm: 0.0,
            },
            p.limits,
            cancelled,
        )?;
        let allocation = plant.current_reference_for_torque_controlled(
            demand.requested_torque_nm,
            p.d_current_a,
            p.current.current_limit_a,
            cancelled,
        )?;
        let outer = demand.finish_controlled(allocation.achievable_torque_nm, cancelled)?;
        let inner = self.current.propose_controlled(
            &state.current,
            &SynchronousMeasurement {
                current_alpha_beta_a: point.current_alpha_beta_a,
                flux_alpha_beta_wb: [state.plant[4], state.plant[5]],
                relative_mechanical_angle_rad: state.plant[6],
                shaft_speed_rad_s: point.shaft_speed_rad_s,
                dc_bus_voltage_v: state.plant[3] / p.inverter.dc_capacitance_f,
            },
            allocation.current_dq_a,
            cancelled,
        )?;
        state.samples = state
            .samples
            .checked_add(1)
            .ok_or_else(|| invalid("the sample count is full"))?;
        state.current_limited += u64::from(allocation.torque_limited);
        state.power_limited += u64::from(demand.power_limited);
        state.voltage_limited += u64::from(inner.voltage_limited);
        state.speed = outer.next_state;
        state.current = inner.next_state;
        state.duty = inner.duty_high_fraction;
        state.torque_command_nm = outer.achievable_torque_nm;
        Ok(())
    }

    /// The receipt of one native step and its port outputs.
    fn account(
        &self,
        step: &BatteryInverterStep,
        energies_j: [f64; 2],
        inputs: &[f64],
        dt_s: f64,
        outputs: &mut [f64],
    ) -> Result<Receipt, SynchronousDriveError> {
        let heats = step.heat_joules();
        let speeds = step.inverter.shaft_angle_increment_rad.map(|a| a / dt_s);
        let heat_j = heats.iter().sum::<f64>();
        let stored_change_j = step.battery.storage_change_j() + step.inverter_storage_change_j;
        let entropy = heats
            .iter()
            .zip(&inputs[SHAFTS..POWER_AND_HEAT])
            .map(|(heat, kelvin)| heat / kelvin)
            .sum::<f64>();
        let magnitude = energies_j[0].abs()
            + energies_j[1].abs()
            + heat_j
            + step.native.delta_h.abs()
            + step.native.supplied.abs()
            + step.native.dissipated.abs()
            + step
                .inverter
                .shaft_work_j
                .iter()
                .map(|w| w.abs())
                .sum::<f64>();
        let receipt = Receipt {
            stored_change_j,
            dissipated_j: heat_j,
            // fs-phs has already refused a step whose accounts do not close
            // within the authored allowance; what is left is stated here.
            numerical_loss_j: -step.balance_residual_j(),
            entropy_generated_j_per_k: entropy,
            energy_tolerance_j: arithmetic_rounding_floor(64, magnitude),
            residual: step.native.solver_residual,
            tolerance: step
                .native
                .solver_certificate
                .as_ref()
                .map_or(step.native.solver_residual, |c| c.effective_budget),
        };
        outputs[..SHAFTS].copy_from_slice(&speeds);
        for (output, heat) in outputs[SHAFTS..].iter_mut().zip(heats) {
            *output = -heat / dt_s;
        }
        if heats.iter().any(|heat| *heat < 0.0)
            || !outputs.iter().all(|value| value.is_finite())
            || ![
                receipt.stored_change_j,
                receipt.numerical_loss_j,
                receipt.entropy_generated_j_per_k,
                receipt.energy_tolerance_j,
            ]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(invalid("the drive's energy account is not finite"));
        }
        Ok(receipt)
    }
}

fn port_specs() -> Result<Vec<PortSpec>, SynchronousDriveError> {
    let id = |name| StableId::new(name).map_err(SynchronousDriveError::Identifier);
    let mut ports = Vec::with_capacity(POWER_AND_HEAT + 1);
    for name in ["rotor", "stator"] {
        ports.push(
            PortSpec::power(
                id(name)?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(SynchronousDriveError::Port)?,
        );
    }
    for name in HEAT_PORTS {
        ports.push(
            PortSpec::heat(id(name)?, PortRole::EffortIn).map_err(SynchronousDriveError::Port)?,
        );
    }
    ports.push(PortSpec::signal_in(id(TARGET_PORT)?, NonZeroUsize::MIN));
    PortLayout::new(&ports).map_err(SynchronousDriveError::Port)?;
    Ok(ports)
}

impl Component for SynchronousBatteryDrive {
    type State = SynchronousDriveState;
    type Error = SynchronousDriveError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::synchronous_drive::SynchronousBatteryDrive",
        state_family: "battery-synchronous-drive",
        schema_grammar: "battery chemical, polarization, bus charge C; inverter bus charge C; alpha, beta flux Wb; relative angle rad; rotor, stator momentum Nms; speed integral Nm; d, q integral V; a, b, c duty; held torque Nm; normalized double-double phase seconds in [0,Ts); samples; current-, power-, voltage-limited samples u64; eleven loss heats J; rotor, stator shaft work J",
        codec_grammar: "thirty-five u64 words: eighteen f64 bit patterns, four counts, thirteen f64 bit patterns, in schema order",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        // The duties are set by the accepted state and the target, so the map
        // from shaft torque to shaft speed within a step is smooth.
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &SynchronousDriveState) -> Result<f64, SynchronousDriveError> {
        self.energy(state)
    }

    fn limit_dt_s(
        &self,
        state: &SynchronousDriveState,
        proposed_s: f64,
    ) -> Result<f64, SynchronousDriveError> {
        self.check(state)?;
        if !(proposed_s.is_finite() && proposed_s > 0.0) {
            return Err(invalid("a positive finite proposed step is required"));
        }
        Ok(step_within_sample(
            state.phase_s,
            self.sample_period_s(),
            proposed_s,
        ))
    }

    fn next_event_s(&self, state: &SynchronousDriveState) -> Option<f64> {
        Some(until_sample(state.phase_s, self.sample_period_s()))
    }

    fn propose(
        &self,
        old: &SynchronousDriveState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SynchronousDriveState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, SynchronousDriveError> {
        cx.checkpoint()
            .map_err(|_| SynchronousDriveError::Cancelled)?;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != self.ports.len()
            || outputs.len() != POWER_AND_HEAT
            || inputs.iter().any(|value| !value.is_finite())
            || inputs[SHAFTS..POWER_AND_HEAT].iter().any(|&k| k <= 0.0)
        {
            return Err(invalid(
                "positive duration, complete finite ports and positive temperatures required",
            ));
        }
        self.check(old)?;
        let period_s = self.sample_period_s();
        let allowed_s = step_within_sample(old.phase_s, period_s, dt_s);
        if dt_s > allowed_s {
            return Ok(Proposal::Shorten { dt_s: allowed_s });
        }
        let energy_old = self.energy(old)?;
        let mut next = *old;
        let step = {
            let mut plant = self
                .plant
                .try_borrow_mut()
                .map_err(|_| invalid("reentrant use of the numerical workspace"))?;
            if old.phase_s == Dd::ZERO {
                self.sample(&plant, &mut next, inputs[POWER_AND_HEAT], cx)?;
            }
            plant.step_controlled(
                &old.plant,
                next.duty,
                [inputs[0], inputs[1]],
                dt_s,
                &mut next.plant,
                || cx.is_cancel_requested(),
            )?
        };
        next.phase_s = phase_after(old.phase_s, period_s, dt_s);
        for (total, heat) in next.heat_j.iter_mut().zip(step.heat_joules()) {
            *total += heat;
        }
        for (total, work) in next.shaft_work_j.iter_mut().zip(step.inverter.shaft_work_j) {
            *total += work;
        }
        self.check(&next)?;
        let energies_j = [energy_old, self.energy(&next)?];
        let receipt = self.account(&step, energies_j, inputs, dt_s, outputs)?;
        cx.checkpoint()
            .map_err(|_| SynchronousDriveError::Cancelled)?;
        *new = next;
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &SynchronousDriveState, words: &mut Vec<u64>) -> bool {
        if self.check(state).is_err() {
            return false;
        }
        words.extend(state.plant.map(f64::to_bits));
        words.push(state.speed.integral_torque_nm.to_bits());
        words.extend(state.current.integral_voltage_dq_v.map(f64::to_bits));
        words.extend(state.duty.map(f64::to_bits));
        words.push(state.torque_command_nm.to_bits());
        words.extend([state.phase_s.hi.to_bits(), state.phase_s.lo.to_bits()]);
        words.extend([
            state.samples,
            state.current_limited,
            state.power_limited,
            state.voltage_limited,
        ]);
        words.extend(state.heat_j.map(f64::to_bits));
        words.extend(state.shaft_work_j.map(f64::to_bits));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SynchronousDriveState> {
        let words: &[u64; STATE_WORDS] = words.try_into().ok()?;
        let at = |index: usize| f64::from_bits(words[index]);
        let state = SynchronousDriveState {
            plant: core::array::from_fn(at),
            speed: SpeedControllerState {
                integral_torque_nm: at(9),
            },
            current: CurrentControllerState {
                integral_voltage_dq_v: [at(10), at(11)],
            },
            duty: [at(12), at(13), at(14)],
            torque_command_nm: at(15),
            phase_s: Dd {
                hi: at(16),
                lo: at(17),
            },
            samples: words[18],
            current_limited: words[19],
            power_limited: words[20],
            voltage_limited: words[21],
            heat_j: core::array::from_fn(|index| at(22 + index)),
            shaft_work_j: [at(33), at(34)],
        };
        self.check(&state).is_ok().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let p = &self.parameters;
        words.push(p.soc_voltage.len() as u64);
        for &(soc, volts) in &p.soc_voltage {
            words.extend([soc.to_bits(), volts.to_bits()]);
        }
        words.extend([
            u64::from(p.motor.pole_pairs),
            p.controls.solve.max_iterations as u64,
            u64::from(p.controls.backtracking_halvings),
        ]);
        let (b, i, m) = (p.battery, p.inverter, p.motor);
        let (s, c, l) = (p.speed, p.current, p.limits);
        let devices = [
            p.capacity_c,
            b.series_resistance_ohm,
            b.polarization_resistance_ohm,
            b.polarization_capacitance_f,
            b.bus_capacitance_f,
            p.lead_resistance_ohm,
            i.dc_capacitance_f,
            i.high_on_resistance_ohm[0],
            i.high_on_resistance_ohm[1],
            i.high_on_resistance_ohm[2],
            i.low_on_resistance_ohm[0],
            i.low_on_resistance_ohm[1],
            i.low_on_resistance_ohm[2],
            m.d_inductance_h,
            m.q_inductance_h,
            m.winding_resistance_ohm,
            m.pm_flux_linkage_wb,
            m.rotor_inertia_kg_m2,
            m.stator_inertia_kg_m2,
            m.bearing_drag_nm_s_per_rad,
        ];
        let control = [
            p.controls.solve.relative,
            p.controls.solve.absolute,
            p.controls.absolute_energy_tolerance_j,
            p.controls.relative_energy_tolerance,
            s.sample_period_s,
            s.proportional_gain_nm_s_per_rad,
            s.integral_gain_nm_per_rad,
            s.anti_windup_time_s,
            c.proportional_gain_ohm[0],
            c.proportional_gain_ohm[1],
            c.integral_gain_ohm_per_s[0],
            c.integral_gain_ohm_per_s[1],
            c.anti_windup_time_s[0],
            c.anti_windup_time_s[1],
            c.winding_resistance_ohm,
            c.current_limit_a,
            l.positive_torque_limit_nm,
            l.negative_torque_limit_nm,
            l.motoring_power_w,
            l.regeneration_power_w,
            p.d_current_a,
        ];
        words.extend(devices.map(f64::to_bits));
        words.extend(control.map(f64::to_bits));
    }
}

/// Signal input holding the outer electromagnetic torque command \[N m\] on a
/// [`SynchronousTorqueDrive`].
pub const TORQUE_COMMAND_PORT: &str = "torque_command";
/// Published start-of-step relative shaft speed `omega_rotor - omega_stator` \[rad/s\].
pub const RELATIVE_SPEED_PORT: &str = "relative_speed";
/// Published start-of-step electromagnetic torque \[N m\].
pub const ELECTROMAGNETIC_TORQUE_PORT: &str = "electromagnetic_torque";
/// Published start-of-step power-invariant winding current magnitude `sqrt(id^2 + iq^2)` \[A\].
pub const WINDING_CURRENT_MAG_PORT: &str = "winding_current_mag";
/// Published 2-wide start-of-step outer state `[electromagnetic_torque_nm, relative_speed_rad_s]`.
pub const OUTER_STATE_PORT: &str = "outer_state";

const TORQUE_DRIVE_STATE_WORDS: usize = 33;
const TORQUE_DRIVE_OUTPUTS: usize = POWER_AND_HEAT + 5;

impl SynchronousDriveParameters {
    /// Power-invariant q-axis electromagnetic torque constant \[N m / A\] at the
    /// authored `d_current_a` operating axis (`p * (lambda_pm + (L_d - L_q) * i_d)`).
    #[must_use]
    pub fn torque_constant_nm_per_a(&self) -> f64 {
        let m = self.motor;
        f64::from(m.pole_pairs)
            * ((m.d_inductance_h - m.q_inductance_h) * self.d_current_a + m.pm_flux_linkage_wb)
    }

    /// Continuous-time outer speed-loop linear model `x = [tau_em, omega_rel]`,
    /// `u = [tau_cmd]`, `y = [omega_rel]` derived directly from the authored
    /// motor inertia/drag plus optional reflected load inertia and damping.
    ///
    /// When `stator_mounted` is true (stator anchored to ground via mount),
    /// effective inertia is `J_rotor + reflected_load_inertia_kg_m2`; when
    /// false (free-floating stator), reduced relative inertia
    /// `(J_r_total * J_s) / (J_r_total + J_s)` is used.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if any inertia/damping/lag/speed argument
    /// is outside its physical domain, or propagates [`linearize_continuous`] errors.
    pub fn linearize_outer_speed_plant(
        &self,
        reflected_load_inertia_kg_m2: f64,
        reflected_load_damping_nm_s_per_rad: f64,
        stator_mounted: bool,
        operating_speed_rad_s: f64,
        inner_loop_lag_s: f64,
    ) -> Result<LinearModel, ControlError> {
        if !(reflected_load_inertia_kg_m2.is_finite()
            && reflected_load_inertia_kg_m2 >= 0.0
            && reflected_load_damping_nm_s_per_rad.is_finite()
            && reflected_load_damping_nm_s_per_rad >= 0.0
            && operating_speed_rad_s.is_finite()
            && inner_loop_lag_s.is_finite()
            && inner_loop_lag_s > 0.0)
        {
            return Err(ControlError::InvalidParameter {
                what: "invalid load inertia, damping, operating speed, or inner-loop lag",
            });
        }
        let m = self.motor;
        let j_r_total = m.rotor_inertia_kg_m2 + reflected_load_inertia_kg_m2;
        let j_eff = if stator_mounted {
            j_r_total
        } else {
            (j_r_total * m.stator_inertia_kg_m2) / (j_r_total + m.stator_inertia_kg_m2)
        };
        if !(j_eff.is_finite() && j_eff > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "effective drive inertia must be positive and finite",
            });
        }
        let b_eff = m.bearing_drag_nm_s_per_rad + reflected_load_damping_nm_s_per_rad;
        let tau_eq = b_eff * operating_speed_rad_s;
        linearize_continuous(
            |x, u| {
                let tau_em = x[0];
                let omega = x[1];
                let tau_cmd = u[0];
                Ok(vec![
                    (tau_cmd - tau_em) / inner_loop_lag_s,
                    (tau_em - b_eff * omega) / j_eff,
                ])
            },
            |x, _u| Ok(vec![x[1]]),
            &[tau_eq, operating_speed_rad_s],
            &[tau_eq],
            1e-6,
        )
    }
}

/// Accepted state of a [`SynchronousTorqueDrive`]: fs-phs's nine coordinates,
/// the inner d/q current-loop integrator, held duties, torque command, sample
/// clock, limit counters, and loss/work totals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynchronousTorqueDriveState {
    plant: [f64; 9],
    current: CurrentControllerState,
    duty: [f64; 3],
    torque_command_nm: f64,
    phase_s: Dd,
    samples: u64,
    current_limited: u64,
    voltage_limited: u64,
    heat_j: [f64; HEAT_PORTS.len()],
    shaft_work_j: [f64; SHAFTS],
}

impl SynchronousTorqueDriveState {
    /// fs-phs's nine coordinates.
    #[must_use]
    pub const fn plant(&self) -> &[f64; 9] {
        &self.plant
    }

    /// Inner current-loop samples accepted so far.
    #[must_use]
    pub const fn samples(&self) -> u64 {
        self.samples
    }
}

/// Battery, averaged inverter, synchronous motor, and inner d/q current loop
/// exposed as a torque-commanded [`Component`] so any outer speed controller
/// (`SampledSpeedController`, `SampledMpcController`, `SampledHinfController`)
/// can be composed onto the same nonlinear electromechanical plant in
/// `fs_system::System` with zero pairing modules.
///
/// Published signal outputs (`relative_speed`, `electromagnetic_torque`,
/// `winding_current_mag`, `outer_state`) come purely from the accepted
/// start-of-step plant state (`output_input_mask == 0`), eliminating spurious
/// algebraic loops with sampled outer controllers.
pub struct SynchronousTorqueDrive {
    parameters: SynchronousDriveParameters,
    motor: SynchronousMotor,
    current: SynchronousCurrentController,
    plant: RefCell<PreparedBatterySynchronousInverter>,
    ports: Vec<PortSpec>,
}

impl fmt::Debug for SynchronousTorqueDrive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynchronousTorqueDrive")
            .field("parameters", &self.parameters)
            .finish_non_exhaustive()
    }
}

fn torque_drive_port_specs() -> Result<Vec<PortSpec>, SynchronousDriveError> {
    let id = |name| StableId::new(name).map_err(SynchronousDriveError::Identifier);
    let two = NonZeroUsize::new(2).expect("2 is non-zero");
    let mut ports = Vec::with_capacity(POWER_AND_HEAT + 5);
    for name in ["rotor", "stator"] {
        ports.push(
            PortSpec::power(
                id(name)?,
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                NonZeroUsize::MIN,
            )
            .map_err(SynchronousDriveError::Port)?,
        );
    }
    for name in HEAT_PORTS {
        ports.push(
            PortSpec::heat(id(name)?, PortRole::EffortIn).map_err(SynchronousDriveError::Port)?,
        );
    }
    ports.push(PortSpec::signal_in(id(TORQUE_COMMAND_PORT)?, NonZeroUsize::MIN));
    ports.push(PortSpec::signal_out(id(RELATIVE_SPEED_PORT)?, NonZeroUsize::MIN));
    ports.push(PortSpec::signal_out(
        id(ELECTROMAGNETIC_TORQUE_PORT)?,
        NonZeroUsize::MIN,
    ));
    ports.push(PortSpec::signal_out(
        id(WINDING_CURRENT_MAG_PORT)?,
        NonZeroUsize::MIN,
    ));
    ports.push(PortSpec::signal_out(id(OUTER_STATE_PORT)?, two));
    PortLayout::new(&ports).map_err(SynchronousDriveError::Port)?;
    Ok(ports)
}

impl SynchronousTorqueDrive {
    /// Build a torque-commanded synchronous drive from `parameters`.
    ///
    /// # Errors
    /// Same owner admission refusals as [`SynchronousBatteryDrive::new`].
    pub fn new(parameters: SynchronousDriveParameters) -> Result<Self, SynchronousDriveError> {
        let p = &parameters;
        if p.current.pole_pairs != p.motor.pole_pairs {
            return Err(invalid(
                "the current controller and the motor have the same pole pairs",
            ));
        }
        if !p.d_current_a.is_finite() || p.d_current_a.abs() > p.current.current_limit_a {
            return Err(invalid("the held d current is within the current limit"));
        }
        let current = SynchronousCurrentController::new(p.current)?;
        let curve = BatteryOcvCurve::new(p.capacity_c, &p.soc_voltage)?;
        let battery = BatterySource::new(curve, p.battery)?;
        let plant = AveragedSynchronousInverter::new(SynchronousMotor::new(p.motor)?, p.inverter)?
            .with_battery_source(battery, p.lead_resistance_ohm)?
            .prepare_controlled(
                BatteryInverterControls {
                    solve: p.controls.solve,
                    backtracking_halvings: p.controls.backtracking_halvings,
                    absolute_energy_tolerance_j: p.controls.absolute_energy_tolerance_j,
                    relative_energy_tolerance: p.controls.relative_energy_tolerance,
                },
                || false,
            )?;
        Ok(Self {
            motor: SynchronousMotor::new(p.motor)?,
            current,
            plant: RefCell::new(plant),
            ports: torque_drive_port_specs()?,
            parameters,
        })
    }

    /// Authored drive parameters.
    #[must_use]
    pub const fn parameters(&self) -> &SynchronousDriveParameters {
        &self.parameters
    }

    /// Inner current-loop sample period \[s\].
    #[must_use]
    pub const fn sample_period_s(&self) -> f64 {
        self.parameters.current.sample_period_s
    }

    /// Build the initial physical state at `start`, at a sample boundary.
    ///
    /// # Errors
    /// fs-phs's refusal of a charge, voltage, current or speed.
    pub fn start(
        &self,
        start: SynchronousDriveStart,
    ) -> Result<SynchronousTorqueDriveState, SynchronousDriveError> {
        let p = &self.parameters;
        let motor = self
            .motor
            .state(start.current_dq_a, start.angle_rad, start.shaft_rad_s)?;
        if !(0.0..=1.0).contains(&start.soc) {
            return Err(invalid("the battery starts between empty and full"));
        }
        let mut plant = [
            start.soc * p.capacity_c,
            start.polarization_v * p.battery.polarization_capacitance_f,
            start.battery_bus_v * p.battery.bus_capacitance_f,
            start.inverter_bus_v * p.inverter.dc_capacitance_f,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        plant[4..].copy_from_slice(&motor);
        let state = SynchronousTorqueDriveState {
            plant,
            current: CurrentControllerState::default(),
            duty: [0.5; 3],
            torque_command_nm: 0.0,
            phase_s: Dd::ZERO,
            samples: 0,
            current_limited: 0,
            voltage_limited: 0,
            heat_j: [0.0; HEAT_PORTS.len()],
            shaft_work_j: [0.0; SHAFTS],
        };
        self.check(&state)?;
        Ok(state)
    }

    /// Physical reading of `state` in volts, amperes, speeds and torque.
    ///
    /// # Errors
    /// A state outside its owners' laws.
    pub fn read(
        &self,
        state: &SynchronousTorqueDriveState,
    ) -> Result<DriveReading, SynchronousDriveError> {
        self.check(state)?;
        let p = &self.parameters;
        let point = self.prepared()?.machine_operating_point(&state.plant)?;
        let battery_bus_v = state.plant[2] / p.battery.bus_capacitance_f;
        let inverter_bus_v = state.plant[3] / p.inverter.dc_capacitance_f;
        Ok(DriveReading {
            soc: state.plant[0] / p.capacity_c,
            polarization_v: state.plant[1] / p.battery.polarization_capacitance_f,
            battery_bus_v,
            inverter_bus_v,
            lead_current_a: (battery_bus_v - inverter_bus_v) / p.lead_resistance_ohm,
            current_dq_a: point.current_dq_a,
            phase_current_a: point.phase_current_a,
            shaft_rad_s: point.shaft_speed_rad_s,
            angle_rad: state.plant[6],
            electromagnetic_torque_nm: point.electromagnetic_torque_nm,
            torque_command_nm: state.torque_command_nm,
            duty: state.duty,
            samples: state.samples,
            current_limited_samples: state.current_limited,
            power_limited_samples: 0,
            voltage_limited_samples: state.voltage_limited,
            heat_j: state.heat_j,
            shaft_work_j: state.shaft_work_j,
        })
    }

    fn prepared(
        &self,
    ) -> Result<core::cell::Ref<'_, PreparedBatterySynchronousInverter>, SynchronousDriveError>
    {
        self.plant
            .try_borrow()
            .map_err(|_| invalid("reentrant use of the numerical workspace"))
    }

    fn energy(&self, state: &SynchronousTorqueDriveState) -> Result<f64, SynchronousDriveError> {
        let energy = self.prepared()?.system().hamiltonian(&state.plant);
        if energy.is_finite() {
            Ok(energy)
        } else {
            Err(invalid("the drive's stored energy is not finite"))
        }
    }

    fn check(&self, state: &SynchronousTorqueDriveState) -> Result<(), SynchronousDriveError> {
        self.prepared()?.machine_operating_point(&state.plant)?;
        let counts = [state.current_limited, state.voltage_limited];
        let totals = state.heat_j.iter().chain(&state.shaft_work_j);
        let at_start = state.phase_s == Dd::ZERO
            && state.torque_command_nm == 0.0
            && totals.clone().all(|total| *total == 0.0);
        if !state
            .current
            .integral_voltage_dq_v
            .iter()
            .all(|v| v.is_finite())
            || !state.duty.iter().all(|duty| (0.0..=1.0).contains(duty))
            || !state.torque_command_nm.is_finite()
            || !is_sample_phase(state.phase_s, self.sample_period_s())
            || counts.iter().any(|&count| count > state.samples)
            || !totals.clone().all(|total| total.is_finite())
            || state.heat_j.iter().any(|&heat| heat < 0.0)
            || (state.samples == 0 && !at_start)
        {
            return Err(invalid("invalid torque-drive controller state or sample clock"));
        }
        Ok(())
    }

    fn sample(
        &self,
        plant: &PreparedBatterySynchronousInverter,
        state: &mut SynchronousTorqueDriveState,
        requested_torque_nm: f64,
        cx: &Cx<'_>,
    ) -> Result<(), SynchronousDriveError> {
        let cancelled = || cx.is_cancel_requested();
        let p = &self.parameters;
        let point = plant.machine_operating_point(&state.plant)?;
        let allocation = plant.current_reference_for_torque_controlled(
            requested_torque_nm,
            p.d_current_a,
            p.current.current_limit_a,
            cancelled,
        )?;
        let inner = self.current.propose_controlled(
            &state.current,
            &SynchronousMeasurement {
                current_alpha_beta_a: point.current_alpha_beta_a,
                flux_alpha_beta_wb: [state.plant[4], state.plant[5]],
                relative_mechanical_angle_rad: state.plant[6],
                shaft_speed_rad_s: point.shaft_speed_rad_s,
                dc_bus_voltage_v: state.plant[3] / p.inverter.dc_capacitance_f,
            },
            allocation.current_dq_a,
            cancelled,
        )?;
        state.samples = state
            .samples
            .checked_add(1)
            .ok_or_else(|| invalid("the sample count is full"))?;
        state.current_limited += u64::from(allocation.torque_limited);
        state.voltage_limited += u64::from(inner.voltage_limited);
        state.current = inner.next_state;
        state.duty = inner.duty_high_fraction;
        state.torque_command_nm = allocation.achievable_torque_nm;
        Ok(())
    }

    fn account(
        &self,
        step: &BatteryInverterStep,
        energies_j: [f64; 2],
        inputs: &[f64],
        dt_s: f64,
        outputs: &mut [f64],
    ) -> Result<Receipt, SynchronousDriveError> {
        let heats = step.heat_joules();
        let speeds = step.inverter.shaft_angle_increment_rad.map(|a| a / dt_s);
        let heat_j = heats.iter().sum::<f64>();
        let stored_change_j = step.battery.storage_change_j() + step.inverter_storage_change_j;
        let entropy = heats
            .iter()
            .zip(&inputs[SHAFTS..POWER_AND_HEAT])
            .map(|(heat, kelvin)| heat / kelvin)
            .sum::<f64>();
        let magnitude = energies_j[0].abs()
            + energies_j[1].abs()
            + heat_j
            + step.native.delta_h.abs()
            + step.native.supplied.abs()
            + step.native.dissipated.abs()
            + step
                .inverter
                .shaft_work_j
                .iter()
                .map(|w| w.abs())
                .sum::<f64>();
        let receipt = Receipt {
            stored_change_j,
            dissipated_j: heat_j,
            numerical_loss_j: -step.balance_residual_j(),
            entropy_generated_j_per_k: entropy,
            energy_tolerance_j: arithmetic_rounding_floor(64, magnitude),
            residual: step.native.solver_residual,
            tolerance: step
                .native
                .solver_certificate
                .as_ref()
                .map_or(step.native.solver_residual, |c| c.effective_budget),
        };
        outputs[..SHAFTS].copy_from_slice(&speeds);
        for (output, heat) in outputs[SHAFTS..POWER_AND_HEAT].iter_mut().zip(heats) {
            *output = -heat / dt_s;
        }
        if heats.iter().any(|heat| *heat < 0.0)
            || !outputs[..POWER_AND_HEAT].iter().all(|value| value.is_finite())
            || ![
                receipt.stored_change_j,
                receipt.numerical_loss_j,
                receipt.entropy_generated_j_per_k,
                receipt.energy_tolerance_j,
            ]
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(invalid("the drive's energy account is not finite"));
        }
        Ok(receipt)
    }
}

impl Component for SynchronousTorqueDrive {
    type State = SynchronousTorqueDriveState;
    type Error = SynchronousDriveError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-control::synchronous_drive::SynchronousTorqueDrive",
        state_family: "battery-synchronous-torque-drive",
        schema_grammar: "battery chemical, polarization, bus charge C; inverter bus charge C; alpha, beta flux Wb; relative angle rad; rotor, stator momentum Nms; d, q integral V; a, b, c duty; held torque Nm; normalized double-double phase seconds in [0,Ts); samples; current-, voltage-limited samples u64; eleven loss heats J; rotor, stator shaft work J",
        codec_grammar: "thirty-three u64 words: seventeen f64 bit patterns, three counts, thirteen f64 bit patterns, in schema order",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn output_input_mask(&self, output_port: usize) -> u64 {
        if output_port >= POWER_AND_HEAT {
            // Published measurements (`relative_speed`, `electromagnetic_torque`,
            // `winding_current_mag`, `outer_state`) depend only on the accepted
            // start-of-step state `old`, never on current-step inputs.
            0
        } else {
            // Shaft speeds and loss heats depend on shaft torques (ports 0, 1)
            // and `torque_command` (port `POWER_AND_HEAT`); port temperatures
            // only enter entropy accounting in the receipt.
            (1_u64 << 0) | (1_u64 << 1) | (1_u64 << POWER_AND_HEAT)
        }
    }

    fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
        self.output_input_mask(output_port)
    }

    fn stored_energy_j(
        &self,
        state: &SynchronousTorqueDriveState,
    ) -> Result<f64, SynchronousDriveError> {
        self.energy(state)
    }

    fn limit_dt_s(
        &self,
        state: &SynchronousTorqueDriveState,
        proposed_s: f64,
    ) -> Result<f64, SynchronousDriveError> {
        self.check(state)?;
        if !(proposed_s.is_finite() && proposed_s > 0.0) {
            return Err(invalid("a positive finite proposed step is required"));
        }
        Ok(step_within_sample(
            state.phase_s,
            self.sample_period_s(),
            proposed_s,
        ))
    }

    fn next_event_s(&self, state: &SynchronousTorqueDriveState) -> Option<f64> {
        Some(until_sample(state.phase_s, self.sample_period_s()))
    }

    fn propose(
        &self,
        old: &SynchronousTorqueDriveState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut SynchronousTorqueDriveState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, SynchronousDriveError> {
        cx.checkpoint()
            .map_err(|_| SynchronousDriveError::Cancelled)?;
        if !(dt_s.is_finite() && dt_s > 0.0)
            || inputs.len() != POWER_AND_HEAT + 1
            || outputs.len() != TORQUE_DRIVE_OUTPUTS
            || inputs.iter().any(|value| !value.is_finite())
            || inputs[SHAFTS..POWER_AND_HEAT].iter().any(|&k| k <= 0.0)
        {
            return Err(invalid(
                "positive duration, complete finite ports and positive temperatures required",
            ));
        }
        self.check(old)?;
        let period_s = self.sample_period_s();
        let allowed_s = step_within_sample(old.phase_s, period_s, dt_s);
        if dt_s > allowed_s {
            return Ok(Proposal::Shorten { dt_s: allowed_s });
        }
        let energy_old = self.energy(old)?;
        let mut next = *old;
        let (step, published) = {
            let mut plant = self
                .plant
                .try_borrow_mut()
                .map_err(|_| invalid("reentrant use of the numerical workspace"))?;
            let old_pt = plant.machine_operating_point(&old.plant)?;
            let rel_speed = old_pt.shaft_speed_rad_s[0] - old_pt.shaft_speed_rad_s[1];
            let tau_em = old_pt.electromagnetic_torque_nm;
            let i_mag = det::hypot(old_pt.current_dq_a[0], old_pt.current_dq_a[1]);
            if old.phase_s == Dd::ZERO {
                self.sample(&plant, &mut next, inputs[POWER_AND_HEAT], cx)?;
            }
            let step = plant.step_controlled(
                &old.plant,
                next.duty,
                [inputs[0], inputs[1]],
                dt_s,
                &mut next.plant,
                || cx.is_cancel_requested(),
            )?;
            (step, [rel_speed, tau_em, i_mag, tau_em, rel_speed])
        };
        next.phase_s = phase_after(old.phase_s, period_s, dt_s);
        for (total, heat) in next.heat_j.iter_mut().zip(step.heat_joules()) {
            *total += heat;
        }
        for (total, work) in next.shaft_work_j.iter_mut().zip(step.inverter.shaft_work_j) {
            *total += work;
        }
        self.check(&next)?;
        let energies_j = [energy_old, self.energy(&next)?];
        let mut out_buf = [0.0; TORQUE_DRIVE_OUTPUTS];
        let receipt = self.account(&step, energies_j, inputs, dt_s, &mut out_buf)?;
        out_buf[POWER_AND_HEAT..].copy_from_slice(&published);
        if !out_buf.iter().all(|v| v.is_finite()) {
            return Err(invalid("the torque drive published a non-finite signal"));
        }
        cx.checkpoint()
            .map_err(|_| SynchronousDriveError::Cancelled)?;
        outputs.copy_from_slice(&out_buf);
        *new = next;
        Ok(Proposal::Step(receipt))
    }

    fn encode_state(&self, state: &SynchronousTorqueDriveState, words: &mut Vec<u64>) -> bool {
        if self.check(state).is_err() {
            return false;
        }
        words.extend(state.plant.map(f64::to_bits));
        words.extend(state.current.integral_voltage_dq_v.map(f64::to_bits));
        words.extend(state.duty.map(f64::to_bits));
        words.push(state.torque_command_nm.to_bits());
        words.extend([state.phase_s.hi.to_bits(), state.phase_s.lo.to_bits()]);
        words.extend([state.samples, state.current_limited, state.voltage_limited]);
        words.extend(state.heat_j.map(f64::to_bits));
        words.extend(state.shaft_work_j.map(f64::to_bits));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<SynchronousTorqueDriveState> {
        let words: &[u64; TORQUE_DRIVE_STATE_WORDS] = words.try_into().ok()?;
        let at = |index: usize| f64::from_bits(words[index]);
        let state = SynchronousTorqueDriveState {
            plant: core::array::from_fn(at),
            current: CurrentControllerState {
                integral_voltage_dq_v: [at(9), at(10)],
            },
            duty: [at(11), at(12), at(13)],
            torque_command_nm: at(14),
            phase_s: Dd {
                hi: at(15),
                lo: at(16),
            },
            samples: words[17],
            current_limited: words[18],
            voltage_limited: words[19],
            heat_j: core::array::from_fn(|index| at(20 + index)),
            shaft_work_j: [at(31), at(32)],
        };
        self.check(&state).is_ok().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        let p = &self.parameters;
        words.push(p.soc_voltage.len() as u64);
        for &(soc, volts) in &p.soc_voltage {
            words.extend([soc.to_bits(), volts.to_bits()]);
        }
        words.extend([
            u64::from(p.motor.pole_pairs),
            p.controls.solve.max_iterations as u64,
            u64::from(p.controls.backtracking_halvings),
        ]);
        let (b, i, m, c) = (p.battery, p.inverter, p.motor, p.current);
        let values = [
            p.capacity_c,
            b.series_resistance_ohm,
            b.polarization_resistance_ohm,
            b.polarization_capacitance_f,
            b.bus_capacitance_f,
            p.lead_resistance_ohm,
            i.dc_capacitance_f,
            i.high_on_resistance_ohm[0],
            i.high_on_resistance_ohm[1],
            i.high_on_resistance_ohm[2],
            i.low_on_resistance_ohm[0],
            i.low_on_resistance_ohm[1],
            i.low_on_resistance_ohm[2],
            m.d_inductance_h,
            m.q_inductance_h,
            m.winding_resistance_ohm,
            m.pm_flux_linkage_wb,
            m.rotor_inertia_kg_m2,
            m.stator_inertia_kg_m2,
            m.bearing_drag_nm_s_per_rad,
            p.controls.solve.relative,
            p.controls.solve.absolute,
            p.controls.absolute_energy_tolerance_j,
            p.controls.relative_energy_tolerance,
            c.sample_period_s,
            c.proportional_gain_ohm[0],
            c.proportional_gain_ohm[1],
            c.integral_gain_ohm_per_s[0],
            c.integral_gain_ohm_per_s[1],
            c.anti_windup_time_s[0],
            c.anti_windup_time_s[1],
            c.winding_resistance_ohm,
            c.current_limit_a,
            p.d_current_a,
        ];
        words.extend(values.map(f64::to_bits));
    }
}
