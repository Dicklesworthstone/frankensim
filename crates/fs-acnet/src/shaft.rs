//! The slip at which a three-phase motor carries a stated load (FE fe-ld65).
//!
//! [`crate::InductionMotor`] is solved at a stated slip, where the power it
//! converts falls with the square of its voltage. A running motor instead
//! keeps the power its shaft asks for and slips more. [`carry_shaft_loads`]
//! finds that slip together with the network.
//!
//! # The iteration
//! Every motor starts almost at synchronous speed. Each round solves the
//! network at the present slips and takes each motor's two sequence voltages
//! from it. The next slip is the smallest one that converts the stated power
//! at those voltages. More slip draws more current and lowers the voltages,
//! and a lower voltage needs more slip, so on a network where that holds the
//! slips only rise, towards the smallest set that carries every load. That is
//! the running state: a motor also converts the same power at a larger slip,
//! beyond its largest power, where it does not run steadily.
//!
//! The rounds stop when every motor's converted power, read from the solved
//! network, is within the stated tolerance of its load. A round in which some
//! motor cannot convert its load at any slip ends the search
//! ([`ShaftLoadCause::BeyondLargestPower`]).
//!
//! No-claim boundary: the load is a constant power at the rotor, whatever
//! the speed, and the caller adds friction and windage to it. Nothing here
//! says that the motor started, that it recovers after a dip, or that the
//! state is dynamically stable.

use std::collections::BTreeSet;

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::motor::InductionMotor;
use crate::regulator::RegulatedState;
use crate::{
    AcNetError, ElementKind, NetworkReport, NetworkSpec, NonlinearControls, solve, solve_nonlinear,
};

/// The most rounds [`ShaftLoadControls::max_solves`] may ask for.
pub const MAX_SHAFT_LOAD_SOLVES: usize = 200;
/// The slip every motor starts from: next to synchronous speed, where the
/// rotor branch is as good as open.
const START_SLIP: f64 = 1e-6;
/// What the result does not say.
pub const SHAFT_LOAD_NO_CLAIM: &str = "the smallest slips at which the motors carry their stated constant powers; not that they start, recover after a dip or run stably";

/// The power one motor converts to mechanical form.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaftLoad {
    /// The [`InductionMotor`] element. The slip it states is not used.
    pub element: String,
    /// Shaft load plus friction and windage, in watts, three phases.
    pub converted_w: f64,
}

/// What [`carry_shaft_loads`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaftLoadControls {
    /// The loaded motors. Any other motor keeps its stated slip.
    pub motors: Vec<ShaftLoad>,
    /// The largest difference between a load and the solved power, in watts.
    pub power_tol_w: f64,
    /// The most network solves, `1..=`[`MAX_SHAFT_LOAD_SOLVES`].
    pub max_solves: usize,
    /// The nonlinear steady state's controls; `None` solves a linear network
    /// directly.
    pub solve: Option<NonlinearControls>,
}

/// One motor carrying its load.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaftLoadState {
    /// The element.
    pub element: String,
    /// The load it was asked to carry, in watts.
    pub load_w: f64,
    /// The solved slip.
    pub slip: f64,
    /// The power it converts there, in watts.
    pub converted_w: f64,
}

/// What [`carry_shaft_loads`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct ShaftLoadReport {
    /// The loaded motors, by element id.
    pub motors: Vec<ShaftLoadState>,
    /// Network solves used.
    pub solves: usize,
    /// The network with each loaded motor at its solved slip.
    pub network: NetworkSpec,
    /// Its steady state.
    pub steady_state: RegulatedState,
    /// [`SHAFT_LOAD_NO_CLAIM`].
    pub no_claim: &'static str,
}

/// Why no slip is reported.
#[derive(Debug, Clone, PartialEq)]
pub enum ShaftLoadCause {
    /// At the voltages of the last round this motor cannot convert its load
    /// at any slip.
    BeyondLargestPower {
        /// The element.
        element: String,
        /// Its load, in watts.
        load_w: f64,
        /// The most it converts at those voltages, in watts.
        largest_w: f64,
    },
    /// The powers were not within the tolerance after this many solves.
    SolveLimit(usize),
}

/// The motor's rotor circuit, seen from its terminals, and the largest slip
/// this module considers.
struct Circuit {
    /// `|Z_m / (Z_stator + Z_m)|^2`.
    transfer: f64,
    /// Stator and magnetizing branches in parallel, plus the rotor's
    /// reactance.
    series: C64,
    /// Rotor resistance.
    r2: f64,
}

impl Circuit {
    fn new(m: &InductionMotor) -> Self {
        let sum = m.stator_ohm + m.magnetizing_ohm;
        Self {
            transfer: (m.magnetizing_ohm / sum).norm_sq(),
            series: m.stator_ohm * m.magnetizing_ohm / sum + C64::new(0.0, m.rotor_ohm.im),
            r2: m.rotor_ohm.re,
        }
    }

    /// `3 |I_2|^2 R_2 / slip` per squared volt: the air-gap power of one
    /// sequence.
    fn air_gap(&self, slip: f64) -> f64 {
        let branch = self.r2 / slip;
        3.0 * self.transfer * branch / (self.series + C64::new(branch, 0.0)).norm_sq()
    }

    /// Converted power at squared sequence voltages `[positive, negative]`.
    fn converted(&self, slip: f64, v_sq: [f64; 2]) -> f64 {
        (1.0 - slip) * (v_sq[0] * self.air_gap(slip) - v_sq[1] * self.air_gap(2.0 - slip))
    }

    /// The slip of the largest converted power on a balanced supply: the
    /// positive root of `(z^2 + 2 r R_2) s^2 + 2 R_2^2 s - R_2^2`, with `z`
    /// and `r` the size and resistance of `series`. The negative sequence
    /// moves the largest power to a slightly larger slip, so a load within
    /// that sliver is reported as beyond the largest power.
    fn largest_power_slip(&self) -> f64 {
        let (r2, r) = (self.r2, self.series.re);
        let a = self.series.norm_sq() + 2.0 * r * r2;
        r2 / (r2 + (r2 * r2 + a).sqrt())
    }

    /// The smallest slip that converts `load_w`, or the most that can be.
    /// The converted power rises from zero or less to its largest over the
    /// interval searched.
    fn running_slip(&self, load_w: f64, v_sq: [f64; 2]) -> Result<f64, f64> {
        let (mut low, mut high) = (0.0, self.largest_power_slip());
        let largest_w = self.converted(high, v_sq);
        if largest_w.is_nan() || largest_w < load_w {
            return Err(largest_w);
        }
        loop {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                return Ok(high);
            }
            if self.converted(middle, v_sq) < load_w {
                low = middle;
            } else {
                high = middle;
            }
        }
    }
}

struct Unit<'a> {
    load: &'a ShaftLoad,
    index: usize,
    circuit: Circuit,
}

fn units<'a>(
    spec: &NetworkSpec,
    controls: &'a ShaftLoadControls,
) -> Result<Vec<Unit<'a>>, AcNetError> {
    let mut named = BTreeSet::new();
    let mut units = Vec::with_capacity(controls.motors.len());
    for load in &controls.motors {
        let bad = |reason| {
            Err(AcNetError::BadShaftLoad {
                element: load.element.clone(),
                reason,
            })
        };
        let found = spec.elements.iter().position(|e| e.id == load.element);
        let Some((index, motor)) = found.and_then(|i| match &spec.elements[i].kind {
            ElementKind::InductionMotor(m) => Some((i, m)),
            _ => None,
        }) else {
            return bad("names no induction motor");
        };
        if !named.insert(&load.element) {
            return bad("is loaded twice");
        }
        if !(load.converted_w.is_finite() && load.converted_w > 0.0) {
            return bad("converted_w must be finite and positive");
        }
        motor.check(&load.element)?;
        units.push(Unit {
            load,
            index,
            circuit: Circuit::new(motor),
        });
    }
    units.sort_by(|a, b| a.load.element.cmp(&b.load.element));
    Ok(units)
}

/// The motor of `unit` in `spec`.
fn motor<'a>(spec: &'a NetworkSpec, unit: &Unit<'_>) -> &'a InductionMotor {
    match &spec.elements[unit.index].kind {
        ElementKind::InductionMotor(m) => m,
        _ => unreachable!("units() admits induction motors only"),
    }
}

fn set_slip(spec: &mut NetworkSpec, unit: &Unit<'_>, slip: f64) {
    if let ElementKind::InductionMotor(m) = &mut spec.elements[unit.index].kind {
        m.slip = slip;
    }
}

/// Find the slips at which `spec`'s loaded motors carry their loads, together
/// with the network (module docs).
///
/// # Errors
/// - [`AcNetError::BadShaftLoad`] for a load that names no induction motor,
///   or one twice, or is not a positive power;
/// - [`AcNetError::BadShaftLoadControls`] for `power_tol_w` or `max_solves`;
/// - [`AcNetError::ShaftLoadNotCarried`] when a motor cannot carry its load,
///   or the solves run out;
/// - any error of [`crate::solve`] or [`crate::solve_nonlinear`] at any set of
///   slips on the way;
/// - [`AcNetError::Cancelled`], polled in every solve.
pub fn carry_shaft_loads(
    spec: &NetworkSpec,
    controls: &ShaftLoadControls,
    cx: &Cx<'_>,
) -> Result<ShaftLoadReport, AcNetError> {
    carry_with(spec, controls, |network| {
        Ok(match &controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(network, c, cx)?),
            None => RegulatedState::Linear(solve(network, cx)?),
        })
    })
}

/// [`carry_shaft_loads`] with `solver` for every network solve;
/// `controls.solve` is not used.
pub(crate) fn carry_with(
    spec: &NetworkSpec,
    controls: &ShaftLoadControls,
    solver: impl Fn(&NetworkSpec) -> Result<RegulatedState, AcNetError>,
) -> Result<ShaftLoadReport, AcNetError> {
    check(controls)?;
    let units = units(spec, controls)?;
    let mut network = spec.clone();
    for unit in &units {
        set_slip(&mut network, unit, START_SLIP);
    }
    carry(network, &units, controls, solver)
}

/// The slip at which `motor` converts its largest power on a balanced supply.
pub(crate) fn largest_power_slip(motor: &InductionMotor) -> f64 {
    Circuit::new(motor).largest_power_slip()
}

/// [`carry_shaft_loads`] from the slips `spec` states, with `solver` for
/// every network solve; `controls.solve` is not used.
pub(crate) fn carry_from_stated_slips(
    spec: &NetworkSpec,
    controls: &ShaftLoadControls,
    solver: impl Fn(&NetworkSpec) -> Result<RegulatedState, AcNetError>,
) -> Result<ShaftLoadReport, AcNetError> {
    check(controls)?;
    carry(spec.clone(), &units(spec, controls)?, controls, solver)
}

fn check(controls: &ShaftLoadControls) -> Result<(), AcNetError> {
    if !(controls.power_tol_w.is_finite() && controls.power_tol_w > 0.0) {
        return Err(AcNetError::BadShaftLoadControls {
            reason: "power_tol_w must be finite and positive",
        });
    }
    if !(1..=MAX_SHAFT_LOAD_SOLVES).contains(&controls.max_solves) {
        return Err(AcNetError::BadShaftLoadControls {
            reason: "max_solves must be from 1 to 200",
        });
    }
    Ok(())
}

/// Solve `network` and move each unit's slip to the one that carries its
/// load at the voltages found, until all are carried.
fn carry(
    mut network: NetworkSpec,
    units: &[Unit<'_>],
    controls: &ShaftLoadControls,
    solver: impl Fn(&NetworkSpec) -> Result<RegulatedState, AcNetError>,
) -> Result<ShaftLoadReport, AcNetError> {
    for solves in 1..=controls.max_solves {
        let steady_state = solver(&network)?;
        let read = units
            .iter()
            .map(|u| read(&network, u, steady_state.network()))
            .collect::<Result<Vec<_>, _>>()?;
        let carried = units.iter().zip(&read).all(|(u, (state, _))| {
            (state.converted_w - u.load.converted_w).abs() <= controls.power_tol_w
        });
        if carried {
            return Ok(ShaftLoadReport {
                motors: read.into_iter().map(|(state, _)| state).collect(),
                solves,
                network,
                steady_state,
                no_claim: SHAFT_LOAD_NO_CLAIM,
            });
        }
        for (unit, (_, v_sq)) in units.iter().zip(&read) {
            let load_w = unit.load.converted_w;
            let slip = unit
                .circuit
                .running_slip(load_w, *v_sq)
                .map_err(|largest_w| AcNetError::ShaftLoadNotCarried {
                    cause: ShaftLoadCause::BeyondLargestPower {
                        element: unit.load.element.clone(),
                        load_w,
                        largest_w,
                    },
                })?;
            set_slip(&mut network, unit, slip);
        }
    }
    Err(AcNetError::ShaftLoadNotCarried {
        cause: ShaftLoadCause::SolveLimit(controls.max_solves),
    })
}

/// A motor's state in a solved network, and its squared sequence voltages.
fn read(
    network: &NetworkSpec,
    unit: &Unit<'_>,
    report: &NetworkReport,
) -> Result<(ShaftLoadState, [f64; 2]), AcNetError> {
    let element = &unit.load.element;
    let motor = motor(network, unit);
    let o = motor.operation(element, report)?;
    let state = ShaftLoadState {
        element: element.clone(),
        load_w: unit.load.converted_w,
        slip: motor.slip,
        converted_w: o.converted_w,
    };
    let v_sq = [
        (o.currents.positive * o.z_positive_ohm).norm_sq(),
        (o.currents.negative * o.z_negative_ohm).norm_sq(),
    ];
    Ok((state, v_sq))
}
