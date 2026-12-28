//! Fault-model preparation, the compensation domain and the nonlinear
//! fault solve (FE B-W1-ACNET-13 slices 2 and 3; plan §6.3.1 [R04]).
//!
//! Before a fault solve, each element is given its **fault
//! representation** for the declared [`FaultRegime`], from a recorded
//! prefault state, and the choice is recorded with its justification
//! ([`PreparedFault::elements`]). FE declares what only the caller knows
//! ([`FaultPreparation`]): the regime, the prefault choice, each ZIP load's
//! representation, each motor's subtransient impedance and each control's
//! state. fs-acnet derives the rest and defaults nothing:
//! - a linear element is stamped as declared; a source is its voltage
//!   behind impedance (§5.5), in every regime;
//! - a ZIP load becomes the constant impedance it presents at the prefault
//!   voltage, is omitted, or is kept as its law, as declared. An undeclared
//!   one is [`AcNetError::MissingInput`] (`fault_representation`);
//! - a motor (the ZIP load that is its running load) becomes, for the first
//!   cycle, its internal EMF behind its subtransient impedance,
//!   `E'' = V_pre + z'' I_pre` with `I_pre` the current it delivers at the
//!   prefault point. Every later regime needs the machine's decrement data,
//!   which is [`AcNetError::MissingInput`] (`decrement_data`), never a
//!   multiplier;
//! - an [`crate::InductionMotor`] becomes the same in each phase, with its
//!   star point joined to nothing else: it has no neutral lead, so it
//!   feeds no zero-sequence current. Declared omitted, it is left out,
//!   which is what a regime after its contribution has died away needs;
//! - a current-limited source's limit is a control solved with the fault
//!   (GO (c)): the source is kept as its law, and the nonlinear fault solve
//!   decides whether the limit is active. Declared frozen, it is refused:
//!   the limit acts inside every regime.
//!
//! One-shot compensation ([`crate::FactoredNetwork::fault`]) is exact only
//! on a fixed linear network. [`PreparedFault::factor`] refuses a prepared
//! network with an element whose law depends on the fault state (a kept
//! load, a current-limited source:
//! [`AcNetError::OutsideCompensationDomain`]). [`PreparedFault::solve_fault`]
//! computes any prepared network's fault by inserting the fault branches
//! and solving the steady state with [`solve_nonlinear`] (the fixed point
//! with Anderson acceleration, then Newton), and names that method; it is
//! never reported as the one-shot compensation value.

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::zip::ZipLaw;
use crate::{
    AcNetError, Element, ElementCurrents, ElementKind, ElementResult, FactoredNetwork, FaultBranch,
    MAX_CONDUCTORS, NetworkReport, NetworkSpec, NonlinearControls, NonlinearReport, factor, solve,
    solve_nonlinear,
};

/// The time regime a fault study is prepared for (plan §6.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultRegime {
    /// The first cycle: motors contribute through their subtransient
    /// impedance.
    FirstCycle,
    /// The interrupting time of a breaker.
    Interrupting,
    /// A time-delayed protective operation.
    TimeDelayed,
    /// The sustained (steady) fault.
    Steady,
}

impl FaultRegime {
    /// The regime's name in a record.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FirstCycle => "first_cycle",
            Self::Interrupting => "interrupting",
            Self::TimeDelayed => "time_delayed",
            Self::Steady => "steady",
        }
    }
}

/// The prefault state a fault study starts from (plan §6.3.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prefault {
    /// The steady state of the declared network with its loads, by
    /// [`solve_nonlinear`] under these controls when it holds a ZIP load or
    /// a current-limited source (by [`solve`] otherwise, the controls
    /// unused).
    Solved(NonlinearControls),
    /// The network with every ZIP load, induction motor and current-limited
    /// source removed, at the voltages its other sources' declared EMFs
    /// state: no load, motor or limited-source current flows before the
    /// fault, so each motor's `E''` is its prefault voltage.
    NoLoad,
}

impl Prefault {
    /// The choice's name in a record.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Solved(_) => "solved",
            Self::NoLoad => "no_load",
        }
    }
}

/// How a ZIP load appears in the fault network (plan §6.3.1 [R04]). Each
/// choice changes the return-path splits and the minimum-fault corner, so
/// each is declared and labelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadRepresentation {
    /// The constant impedance the load presents at its prefault voltage.
    ConstantImpedanceAtPrefault,
    /// Left out of the fault network.
    Omitted,
    /// Kept as its ZIP law: the network leaves the compensation domain.
    Kept,
}

/// One load's declared fault representation: a ZIP load's, or
/// [`LoadRepresentation::Omitted`] for an induction motor.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadFaultModel {
    /// The load's or motor's element id.
    pub element: String,
    /// Its representation.
    pub representation: LoadRepresentation,
}

/// A motor: the ZIP load that is its running load or an induction motor,
/// with its subtransient impedance per phase. For the induction motor,
/// [`crate::InductionMotor::fault_impedance_ohm`] gives the one its own
/// circuit implies.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorFaultModel {
    /// The element's id (its terminals are the motor's).
    pub element: String,
    /// `z''` in ohms, `R + j X''d`: finite, nonzero, `R >= 0`.
    pub z_subtransient_ohm: C64,
}

/// A control's state under the fault (plan §6.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlState {
    /// Held at its prefault value (a regulator tap whose delay exceeds the
    /// regime, for example).
    Frozen,
    /// Solved with the fault (an inverter current limit).
    Solved,
}

/// One control's declared state, with FE's justification.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlFaultModel {
    /// The element whose control it is (a current-limited source).
    pub element: String,
    /// Its state under the fault.
    pub state: ControlState,
    /// Why, as FE states it; echoed in the record.
    pub justification: String,
}

/// What FE declares for a fault study (FE B-W1-ACNET-13 GO (a), (b)).
#[derive(Debug, Clone, PartialEq)]
pub struct FaultPreparation {
    /// The time regime.
    pub regime: FaultRegime,
    /// The prefault state.
    pub prefault: Prefault,
    /// Each ZIP load that is not a motor, and each omitted induction motor.
    pub loads: Vec<LoadFaultModel>,
    /// Each motor.
    pub motors: Vec<MotorFaultModel>,
    /// Each control: every current-limited source's limit.
    pub controls: Vec<ControlFaultModel>,
}

/// What an element became in the fault network.
#[derive(Debug, Clone, PartialEq)]
pub enum FaultRepresentation {
    /// A linear element, stamped as declared.
    AsDeclared,
    /// A ZIP load as the impedance it presents at `v_pre` (`V_a - V_b`);
    /// `None` when it draws no current there (left open).
    ConstantImpedanceAtPrefault {
        /// Its prefault voltage, in volts.
        v_pre: C64,
        /// The impedance, in ohms.
        z_ohm: Option<C64>,
    },
    /// Left out.
    Omitted,
    /// Kept as its ZIP law.
    Kept,
    /// A motor's internal EMF behind its subtransient impedance, a
    /// Thevenin source from its `a` terminal to its `b` terminal.
    Subtransient {
        /// Its prefault voltage `V_a - V_b`, in volts.
        v_pre: C64,
        /// The current it delivers out of `a` before the fault (minus the
        /// load current it draws), in amperes.
        i_pre: C64,
        /// `E'' = v_pre + z_ohm i_pre`.
        emf: C64,
        /// `z''`, in ohms.
        z_ohm: C64,
    },
    /// An induction motor's internal EMFs: three Thevenin sources behind the
    /// same impedance, each from a line to the motor's own star node.
    SubtransientMotor {
        /// Each line's prefault voltage to the mean of the three, in volts.
        v_pre: [C64; 3],
        /// The current it delivers out of each line before the fault, in
        /// amperes.
        i_pre: [C64; 3],
        /// `E'' = v_pre + z_ohm i_pre`, line by line.
        emf: [C64; 3],
        /// `z''`, in ohms per phase.
        z_ohm: C64,
        /// The star node added to the fault network.
        star: String,
        /// The three sources' element ids, in the order of its lines.
        sources: [String; 3],
    },
    /// A current-limited source kept as its law, its limit solved with the
    /// fault.
    CurrentLimited {
        /// Its prefault voltage `V_pos - V_neg`, in volts.
        v_pre: C64,
        /// The current it delivers out of `pos` before the fault, in
        /// amperes (zero under [`Prefault::NoLoad`], which removed it).
        i_pre: C64,
        /// Whether its limit is active at the prefault point.
        limit_active_at_prefault: bool,
        /// The declared state (always [`ControlState::Solved`]).
        state: ControlState,
        /// FE's justification, as declared.
        declared_justification: String,
    },
}

/// One element's fault representation and why it was chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedElement {
    /// Element id.
    pub element: String,
    /// What it became.
    pub representation: FaultRepresentation,
    /// The reason, as recorded.
    pub justification: &'static str,
}

/// A fault network prepared from a declared one.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedFault {
    /// The regime it was prepared for.
    pub regime: FaultRegime,
    /// The prefault choice.
    pub prefault: Prefault,
    /// The prefault state.
    pub prefault_state: NetworkReport,
    /// Each declared element's representation, in declaration order.
    pub elements: Vec<PreparedElement>,
    /// The fault network: element ids are kept, an omitted or open load is
    /// absent, and an induction motor is its three sources and star node.
    pub network: NetworkSpec,
}

/// The method [`PreparedFault::solve_fault`] names.
pub const NONLINEAR_FAULT_METHOD: &str =
    "nonlinear_fault(direct_insertion; fixed_point_anderson, newton_armijo)";

/// What a nonlinear fault result does not claim.
pub const NONLINEAR_FAULT_NO_CLAIM: &str = "a steady state of the prepared network with the fault branches inserted, meeting the stated tolerances; a kept load is its ZIP law; current-limited source: constant-PQ, proportional limiting; not an inverter response envelope, and never the current available to operate a protective device; no decrement beyond the preparation's regime, arcing, protective-device action or equipment duty, and dynamic stability not assessed";

/// One current-limited source's state under a fault.
#[derive(Debug, Clone, PartialEq)]
pub struct LimitState {
    /// Element id.
    pub element: String,
    /// Its voltage `V_pos - V_neg`, in volts.
    pub voltage: C64,
    /// The current it delivers out of `pos`, in amperes.
    pub current: C64,
    /// `|s_va| / |V|`, the current it would deliver unlimited, in amperes.
    pub unlimited_a: f64,
    /// Its limit, in amperes.
    pub limit_a: f64,
    /// Whether the limit is active: `unlimited_a > limit_a`.
    pub active: bool,
}

/// A fault on a prepared network by the nonlinear fault solve.
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearFaultReport {
    /// [`NONLINEAR_FAULT_METHOD`].
    pub method: &'static str,
    /// The regime the network was prepared for.
    pub regime: FaultRegime,
    /// [`NONLINEAR_FAULT_NO_CLAIM`].
    pub no_claim: &'static str,
    /// Each fault branch as an element: its currents into `from` and `to`
    /// and its absorbed power, in the order given.
    pub branches: Vec<ElementResult>,
    /// Each current-limited source's state, in declaration order.
    pub limits: Vec<LimitState>,
    /// The faulted steady state: every voltage and element current, the
    /// stage and iteration counts that reached it, and the controls.
    pub steady_state: NonlinearReport,
}

const LINEAR: &str = "a linear element is stamped as declared; a source is its voltage behind impedance (§5.5) in every regime";
const CONSTANT_IMPEDANCE: &str = "declared constant_impedance_at_prefault: the load's law evaluated at its prefault voltage, held fixed under the fault";
const OMITTED: &str = "declared omitted";
const KEPT: &str = "declared kept: its current depends on the fault state, so only the nonlinear fault solve computes it";
const SUBTRANSIENT: &str =
    "first cycle: E'' = V_pre + z'' I_pre behind z'', from the recorded prefault state";
const SUBTRANSIENT_MOTOR: &str = "first cycle: in each phase E'' = V_pre + z'' I_pre behind z'', from the recorded prefault state; both sequences meet z'', and with no neutral lead there is no zero-sequence contribution";
const LIMITED: &str = "current limit declared solved: the source is kept as its law (constant-PQ, proportional limiting), and the nonlinear fault solve decides whether the limit is active";

impl PreparedFault {
    /// The elements whose law depends on the fault state (kept loads,
    /// current-limited sources): a fault on this network is outside the
    /// compensation domain when any is.
    #[must_use]
    pub fn nonlinear_elements(&self) -> Vec<&str> {
        self.elements
            .iter()
            .filter(|e| {
                matches!(
                    e.representation,
                    FaultRepresentation::Kept | FaultRepresentation::CurrentLimited { .. }
                )
            })
            .map(|e| e.element.as_str())
            .collect()
    }

    /// The fault network's factor, from which
    /// [`FactoredNetwork::fault`] computes one-shot compensation.
    ///
    /// # Errors
    /// [`AcNetError::OutsideCompensationDomain`] when an element's law
    /// depends on the fault state; otherwise those of [`factor`].
    pub fn factor(&self, cx: &Cx<'_>) -> Result<FactoredNetwork, AcNetError> {
        let nonlinear = self.nonlinear_elements();
        if !nonlinear.is_empty() {
            return Err(AcNetError::OutsideCompensationDomain {
                elements: nonlinear.into_iter().map(str::to_string).collect(),
            });
        }
        factor(&self.network, cx)
    }

    /// The prepared network with each of `branches` as an element: an
    /// impedance, or an ideal connection when bolted.
    pub(crate) fn with_branches(
        &self,
        branches: &[FaultBranch],
    ) -> Result<NetworkSpec, AcNetError> {
        if branches.len() > MAX_CONDUCTORS {
            return Err(AcNetError::TooLarge {
                what: "fault branches",
                count: branches.len(),
                limit: MAX_CONDUCTORS,
            });
        }
        let mut faulted = self.network.clone();
        faulted.elements.extend(branches.iter().map(|b| Element {
            id: b.id.clone(),
            kind: if b.z_ohm == C64::ZERO {
                ElementKind::IdealConnection {
                    a: b.from.clone(),
                    b: b.to.clone(),
                }
            } else {
                ElementKind::Impedance {
                    a: b.from.clone(),
                    b: b.to.clone(),
                    z: b.z_ohm,
                }
            },
        }));
        Ok(faulted)
    }

    /// The fault `branches` (at most [`MAX_CONDUCTORS`]; bolted when
    /// `z_ohm` is exactly zero) on the prepared network, by the nonlinear
    /// fault solve: each branch is inserted as an element (an impedance, or
    /// an ideal connection when bolted) and the steady state is solved by
    /// [`solve_nonlinear`] under `controls`. Exact for every element of the
    /// prepared network, linear or not, to the stated tolerances.
    ///
    /// # Errors
    /// - [`AcNetError::TooLarge`] for more than [`MAX_CONDUCTORS`]
    ///   branches;
    /// - those of [`solve_nonlinear`] on the faulted network: a branch id
    ///   already used ([`AcNetError::DuplicateElement`]), an unknown node,
    ///   a self-loop or a non-finite impedance; non-convergence; a kept load
    ///   below its minimum; a current-limited source at 0 V
    ///   ([`AcNetError::CurrentLimitedSourceAngleUndefined`], a bolted
    ///   fault at its terminals); [`AcNetError::Cancelled`].
    pub fn solve_fault(
        &self,
        branches: &[FaultBranch],
        controls: &NonlinearControls,
        cx: &Cx<'_>,
    ) -> Result<NonlinearFaultReport, AcNetError> {
        let faulted = self.with_branches(branches)?;
        let steady_state = solve_nonlinear(&faulted, controls, cx)?;
        let result = |id: &str| {
            steady_state
                .network
                .elements
                .iter()
                .find(|r| r.id == id)
                .cloned()
        };
        let branches = branches.iter().filter_map(|b| result(&b.id)).collect();
        let limits = self
            .network
            .elements
            .iter()
            .filter_map(|e| match &e.kind {
                ElementKind::CurrentLimitedSource {
                    pos,
                    neg,
                    s_va,
                    i_limit_a,
                } => {
                    let voltage = voltage_of(&steady_state.network, pos)
                        - voltage_of(&steady_state.network, neg);
                    let current = match result(&e.id).map(|r| r.currents) {
                        Some(ElementCurrents::Computed(c)) => -c.first().copied()?,
                        _ => return None,
                    };
                    let unlimited_a = s_va.abs() / voltage.abs();
                    Some(LimitState {
                        element: e.id.clone(),
                        voltage,
                        current,
                        unlimited_a,
                        limit_a: *i_limit_a,
                        active: unlimited_a > *i_limit_a,
                    })
                }
                _ => None,
            })
            .collect();
        Ok(NonlinearFaultReport {
            method: NONLINEAR_FAULT_METHOD,
            regime: self.regime,
            no_claim: NONLINEAR_FAULT_NO_CLAIM,
            branches,
            limits,
            steady_state,
        })
    }
}

/// A node's voltage in `report`; zero for the reference.
fn voltage_of(report: &NetworkReport, node: &str) -> C64 {
    report
        .node_voltages
        .iter()
        .find(|n| n.node == node)
        .map_or(C64::ZERO, |n| n.voltage)
}

/// The declared role of one ZIP load or current-limited source.
#[derive(Clone, Copy)]
enum Role<'a> {
    Load(LoadRepresentation),
    Motor(&'a MotorFaultModel),
    Control(&'a ControlFaultModel),
}

/// Prepare `spec` for a fault study as `preparation` declares.
///
/// # Errors
/// - [`AcNetError::BadFaultPreparation`] for a declaration that names no
///   element, a load or motor declaration naming an element that is neither
///   a ZIP load nor an induction motor, a control declaration naming one
///   that is not a current-limited source, or an element declared twice; a
///   motor whose `z''` is not finite, is zero or has negative resistance;
///   an induction motor declared a constant impedance or kept, or whose
///   star node or sources would take a name in use; or a current limit
///   declared frozen;
/// - [`AcNetError::MissingInput`] for a ZIP load, induction motor or
///   current-limited source with no declaration (`fault_representation`),
///   and for a motor in any regime but the first cycle
///   (`decrement_data`), both before the prefault solve;
/// - [`AcNetError::BadZipLoad`] or [`AcNetError::BadCurrentLimitedSource`]
///   for an invalid law, even one omitted;
/// - [`AcNetError::ConstantPowerBelowMinimumVoltage`] for a load with a
///   constant-current or constant-power share whose prefault voltage is
///   below its `v_min_v`, where its law does not hold (only the no-load
///   prefault can put it there; the solved one refuses such a point
///   itself);
/// - those of the prefault solve ([`solve`] or [`solve_nonlinear`]),
///   including [`AcNetError::Cancelled`].
pub fn prepare_fault(
    spec: &NetworkSpec,
    preparation: &FaultPreparation,
    cx: &Cx<'_>,
) -> Result<PreparedFault, AcNetError> {
    let roles = roles(spec, preparation)?;
    let nonlinear = |e: &Element| e.kind.is_nonlinear();
    let prefault_state = match preparation.prefault {
        Prefault::Solved(controls) if spec.elements.iter().any(nonlinear) => {
            solve_nonlinear(spec, &controls, cx)?.network
        }
        Prefault::Solved(_) => solve(spec, cx)?,
        Prefault::NoLoad => {
            let mut bare = spec.clone();
            bare.elements.retain(|e| !nonlinear(e) && !is_motor(e));
            solve(&bare, cx)?
        }
    };
    let mut elements = Vec::with_capacity(spec.elements.len());
    let mut network = spec.clone();
    network.elements.clear();
    // `roles` gives every ZIP load, induction motor and current-limited
    // source a role and every other element none.
    for (e, role) in spec.elements.iter().zip(roles) {
        let Some(role) = role else {
            elements.push(prepared(e, FaultRepresentation::AsDeclared, LINEAR));
            network.elements.push(e.clone());
            continue;
        };
        if let ElementKind::InductionMotor(motor) = &e.kind {
            let Role::Motor(model) = role else {
                elements.push(prepared(e, FaultRepresentation::Omitted, OMITTED));
                continue;
            };
            let z_ohm = model.z_subtransient_ohm;
            let i_pre = match preparation.prefault {
                Prefault::NoLoad => [C64::ZERO; 3],
                Prefault::Solved(_) => delivered_by(&prefault_state, &e.id)?,
            };
            let lines_v = [0, 1, 2].map(|k| voltage_of(&prefault_state, &motor.lines[k]));
            let internal = motor.internal_emfs(&e.id, z_ohm, lines_v, i_pre);
            let taken = spec.nodes.contains(&internal.star)
                || (internal.sources.iter()).any(|s| spec.elements.iter().any(|e| e.id == s.id));
            if taken {
                return Err(AcNetError::BadFaultPreparation {
                    element: e.id.clone(),
                    reason: "the name of its star node or of one of its three sources is already in use",
                });
            }
            let representation = FaultRepresentation::SubtransientMotor {
                v_pre: internal.v_pre,
                i_pre,
                emf: internal.emf,
                z_ohm,
                star: internal.star.clone(),
                sources: internal.sources.each_ref().map(|s| s.id.clone()),
            };
            elements.push(prepared(e, representation, SUBTRANSIENT_MOTOR));
            network.nodes.push(internal.star);
            network.elements.extend(internal.sources);
            continue;
        }
        let terminals = e.kind.terminals();
        let v_pre =
            voltage_of(&prefault_state, terminals[0]) - voltage_of(&prefault_state, terminals[1]);
        let (representation, justification, stamped) =
            prepare_element(e, role, v_pre, preparation.prefault)?;
        elements.push(prepared(e, representation, justification));
        network.elements.extend(stamped);
    }
    Ok(PreparedFault {
        regime: preparation.regime,
        prefault: preparation.prefault,
        prefault_state,
        elements,
        network,
    })
}

fn is_motor(e: &Element) -> bool {
    matches!(e.kind, ElementKind::InductionMotor(_))
}

/// The current induction motor `id` delivers out of each line in `report`.
fn delivered_by(report: &NetworkReport, id: &str) -> Result<[C64; 3], AcNetError> {
    let lines = report
        .elements
        .iter()
        .find(|e| e.id == id)
        .and_then(|e| match &e.currents {
            ElementCurrents::Computed(i) => <[C64; 3]>::try_from(i.as_slice()).ok(),
            ElementCurrents::Indeterminate(_) => None,
        });
    lines
        .map(|i| i.map(|i| -i))
        .ok_or_else(|| AcNetError::BadInductionMotor {
            element: id.to_string(),
            reason: "the prefault state has no currents of its three lines",
        })
}

/// One ZIP load's or current-limited source's representation, its
/// justification and what is stamped for it, at its prefault voltage.
fn prepare_element(
    e: &Element,
    role: Role<'_>,
    v_pre: C64,
    prefault: Prefault,
) -> Result<(FaultRepresentation, &'static str, Option<Element>), AcNetError> {
    let law = match &e.kind {
        ElementKind::ZipLoad {
            v_ref_v,
            s_ref_va,
            zip_p,
            zip_q,
            v_min_v,
            ..
        } => ZipLaw::new(&e.id, *v_ref_v, *s_ref_va, *zip_p, *zip_q, *v_min_v)?,
        ElementKind::CurrentLimitedSource {
            s_va, i_limit_a, ..
        } => ZipLaw::limited_source(&e.id, *s_va, *i_limit_a)?,
        _ => {
            return Err(AcNetError::Unsupported {
                element: Some(e.id.clone()),
                what: "a fault representation for a linear element",
            });
        }
    };
    // The current into the first terminal at the prefault point: zero
    // under the no-load prefault, which removed the element.
    let drawn = || -> Result<C64, AcNetError> {
        if let Some(magnitude) = law.below_minimum(v_pre) {
            return Err(match law.limit_a() {
                Some(_) => AcNetError::CurrentLimitedSourceAngleUndefined {
                    element: e.id.clone(),
                    voltage_v: magnitude,
                },
                None => AcNetError::ConstantPowerBelowMinimumVoltage {
                    element: e.id.clone(),
                    voltage_v: magnitude,
                    v_min_v: law.v_min(),
                },
            });
        }
        Ok(law.exact_current(v_pre).unwrap_or(C64::ZERO))
    };
    let delivered = || match prefault {
        Prefault::NoLoad => Ok(C64::ZERO),
        Prefault::Solved(_) => drawn().map(|i| -i),
    };
    let terminals = e.kind.terminals();
    let (a, b) = (terminals[0], terminals[1]);
    Ok(match role {
        Role::Load(LoadRepresentation::Omitted) => (FaultRepresentation::Omitted, OMITTED, None),
        Role::Load(LoadRepresentation::Kept) => (FaultRepresentation::Kept, KEPT, Some(e.clone())),
        Role::Load(LoadRepresentation::ConstantImpedanceAtPrefault) => {
            let i = drawn()?;
            let z_ohm = (i != C64::ZERO).then(|| v_pre / i);
            let stamped = z_ohm.map(|z| Element {
                id: e.id.clone(),
                kind: ElementKind::Impedance {
                    a: a.to_string(),
                    b: b.to_string(),
                    z,
                },
            });
            let r = FaultRepresentation::ConstantImpedanceAtPrefault { v_pre, z_ohm };
            (r, CONSTANT_IMPEDANCE, stamped)
        }
        Role::Motor(motor) => {
            let (r, stamped) = subtransient(e, (a, b), motor, v_pre, delivered()?);
            (r, SUBTRANSIENT, Some(stamped))
        }
        Role::Control(control) => {
            let i_pre = delivered()?;
            // The rule of `LimitState::active`, at the prefault point.
            let limit_active_at_prefault = match (&e.kind, prefault) {
                (
                    ElementKind::CurrentLimitedSource {
                        s_va, i_limit_a, ..
                    },
                    Prefault::Solved(_),
                ) => s_va.abs() / v_pre.abs() > *i_limit_a,
                _ => false,
            };
            let r = FaultRepresentation::CurrentLimited {
                v_pre,
                i_pre,
                limit_active_at_prefault,
                state: control.state,
                declared_justification: control.justification.clone(),
            };
            (r, LIMITED, Some(e.clone()))
        }
    })
}

/// A motor as its internal EMF behind its subtransient impedance (first
/// cycle), from its prefault voltage and the current it delivers then:
/// `E'' = v_pre + z'' i_pre`, a Thevenin source from `a` to `b`.
fn subtransient(
    e: &Element,
    (a, b): (&str, &str),
    motor: &MotorFaultModel,
    v_pre: C64,
    i_pre: C64,
) -> (FaultRepresentation, Element) {
    let z_ohm = motor.z_subtransient_ohm;
    let emf = v_pre + z_ohm * i_pre;
    let stamped = Element {
        id: e.id.clone(),
        kind: ElementKind::TheveninSource {
            pos: a.to_string(),
            neg: b.to_string(),
            emf,
            z: z_ohm,
        },
    };
    let r = FaultRepresentation::Subtransient {
        v_pre,
        i_pre,
        emf,
        z_ohm,
    };
    (r, stamped)
}

fn prepared(
    e: &Element,
    representation: FaultRepresentation,
    justification: &'static str,
) -> PreparedElement {
    PreparedElement {
        element: e.id.clone(),
        representation,
        justification,
    }
}

/// Each element's declared role (`None` for a linear element), checking
/// that every ZIP load, induction motor and current-limited source has exactly one
/// declaration, every declaration names an element of its kind, and every
/// motor's `z''` and regime and every control's state are admitted.
fn roles<'a>(
    spec: &NetworkSpec,
    preparation: &'a FaultPreparation,
) -> Result<Vec<Option<Role<'a>>>, AcNetError> {
    let bad = |element: &str, reason| AcNetError::BadFaultPreparation {
        element: element.to_string(),
        reason,
    };
    let mut roles: Vec<Option<Role<'a>>> = spec.elements.iter().map(|_| None).collect();
    let declared = preparation
        .loads
        .iter()
        .map(|l| (l.element.as_str(), Role::Load(l.representation)))
        .chain(
            preparation
                .motors
                .iter()
                .map(|m| (m.element.as_str(), Role::Motor(m))),
        )
        .chain(
            preparation
                .controls
                .iter()
                .map(|c| (c.element.as_str(), Role::Control(c))),
        );
    for (id, role) in declared {
        let Some(at) = spec.elements.iter().position(|e| e.id == id) else {
            return Err(bad(id, "no element has this id"));
        };
        let kind = &spec.elements[at].kind;
        match &role {
            Role::Control(_) if !matches!(kind, ElementKind::CurrentLimitedSource { .. }) => {
                return Err(bad(
                    id,
                    "only a current-limited source takes a control state",
                ));
            }
            Role::Load(
                LoadRepresentation::ConstantImpedanceAtPrefault | LoadRepresentation::Kept,
            ) if matches!(kind, ElementKind::InductionMotor(_)) => {
                return Err(bad(
                    id,
                    "an induction motor feeds a fault: declare it as a motor, or omitted",
                ));
            }
            Role::Load(_) | Role::Motor(_)
                if !matches!(
                    kind,
                    ElementKind::ZipLoad { .. } | ElementKind::InductionMotor(_)
                ) =>
            {
                return Err(bad(
                    id,
                    "only a ZIP load or an induction motor takes a load or motor representation",
                ));
            }
            _ => {}
        }
        if roles[at].is_some() {
            return Err(bad(id, "declared more than once"));
        }
        match &role {
            Role::Motor(m) => {
                let z = m.z_subtransient_ohm;
                if !(z.re.is_finite() && z.im.is_finite() && z != C64::ZERO && z.re >= 0.0) {
                    return Err(bad(
                        id,
                        "z_subtransient_ohm must be finite and nonzero, with resistance >= 0",
                    ));
                }
                // Refused before the prefault solve: no multiplier stands
                // in for the machine's decrement.
                if preparation.regime != FaultRegime::FirstCycle {
                    return Err(AcNetError::MissingInput {
                        element: id.to_string(),
                        input: "decrement_data",
                    });
                }
            }
            Role::Control(c) if c.state == ControlState::Frozen => {
                return Err(bad(
                    id,
                    "a current limit acts inside every regime: it is solved with the fault, never frozen",
                ));
            }
            _ => {}
        }
        roles[at] = Some(role);
    }
    spec.elements
        .iter()
        .zip(roles)
        .map(|(e, role)| match role {
            None if e.kind.is_nonlinear() || is_motor(e) => Err(AcNetError::MissingInput {
                element: e.id.clone(),
                input: "fault_representation",
            }),
            role => Ok(role),
        })
        .collect()
}
