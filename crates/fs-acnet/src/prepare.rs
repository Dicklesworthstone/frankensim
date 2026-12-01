//! Fault-model preparation and the compensation domain (FE B-W1-ACNET-13
//! slice 2; plan §6.3.1 [R04]).
//!
//! Before a fault solve, each element is given its **fault
//! representation** for the declared [`FaultRegime`], from a recorded
//! prefault state, and the choice is recorded with its justification
//! ([`PreparedFault::elements`]). FE declares what only the caller knows
//! ([`FaultPreparation`]): the regime, the prefault choice, each ZIP load's
//! representation and each motor's subtransient impedance. fs-acnet derives
//! the rest and defaults nothing:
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
//!   multiplier.
//!
//! One-shot compensation ([`crate::FactoredNetwork::fault`]) is exact only
//! on a fixed linear network. [`PreparedFault::factor`] refuses a prepared
//! network that keeps a load as its law
//! ([`AcNetError::OutsideCompensationDomain`]); that case needs the
//! nonlinear fault solve (slice 3).

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::zip::ZipLaw;
use crate::{
    AcNetError, Element, ElementKind, FactoredNetwork, NetworkReport, NetworkSpec,
    NonlinearControls, factor, solve, solve_nonlinear,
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
    /// [`solve_nonlinear`] under these controls when it holds a ZIP load
    /// (by [`solve`] otherwise, the controls unused).
    Solved(NonlinearControls),
    /// The network with every ZIP load removed, at the voltages its
    /// sources' declared EMFs state: no load current flows before the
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

/// One ZIP load's declared fault representation.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadFaultModel {
    /// The ZIP load's element id.
    pub element: String,
    /// Its representation.
    pub representation: LoadRepresentation,
}

/// A motor: the ZIP load that is its running load, with its subtransient
/// impedance.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorFaultModel {
    /// The ZIP load's element id (its terminals are the motor's).
    pub element: String,
    /// `z''` in ohms, `R + j X''d`: finite, nonzero, `R >= 0`.
    pub z_subtransient_ohm: C64,
}

/// What FE declares for a fault study (FE B-W1-ACNET-13 GO (a), (b)).
#[derive(Debug, Clone, PartialEq)]
pub struct FaultPreparation {
    /// The time regime.
    pub regime: FaultRegime,
    /// The prefault state.
    pub prefault: Prefault,
    /// Each ZIP load that is not a motor: its representation.
    pub loads: Vec<LoadFaultModel>,
    /// Each motor.
    pub motors: Vec<MotorFaultModel>,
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
    /// The fault network: element ids are kept, and an omitted or open
    /// load is absent.
    pub network: NetworkSpec,
}

const LINEAR: &str = "a linear element is stamped as declared; a source is its voltage behind impedance (§5.5) in every regime";
const CONSTANT_IMPEDANCE: &str = "declared constant_impedance_at_prefault: the load's law evaluated at its prefault voltage, held fixed under the fault";
const OMITTED: &str = "declared omitted";
const KEPT: &str = "declared kept: its current depends on the fault state, so only the nonlinear fault solve computes it";
const SUBTRANSIENT: &str =
    "first cycle: E'' = V_pre + z'' I_pre behind z'', from the recorded prefault state";

impl PreparedFault {
    /// The loads kept as their law: a fault on this network is outside
    /// the compensation domain when any is.
    #[must_use]
    pub fn kept_loads(&self) -> Vec<&str> {
        self.elements
            .iter()
            .filter(|e| e.representation == FaultRepresentation::Kept)
            .map(|e| e.element.as_str())
            .collect()
    }

    /// The fault network's factor, from which
    /// [`FactoredNetwork::fault`] computes one-shot compensation.
    ///
    /// # Errors
    /// [`AcNetError::OutsideCompensationDomain`] when a load is kept as its
    /// law; otherwise those of [`factor`].
    pub fn factor(&self, cx: &Cx<'_>) -> Result<FactoredNetwork, AcNetError> {
        let kept = self.kept_loads();
        if !kept.is_empty() {
            return Err(AcNetError::OutsideCompensationDomain {
                elements: kept.into_iter().map(str::to_string).collect(),
            });
        }
        factor(&self.network, cx)
    }
}

/// The declared role of one ZIP load.
enum Role<'a> {
    Load(LoadRepresentation),
    Motor(&'a MotorFaultModel),
}

/// Prepare `spec` for a fault study as `preparation` declares.
///
/// # Errors
/// - [`AcNetError::BadFaultPreparation`] for a declaration that names no
///   element, an element that is not a ZIP load, or one declared twice; or
///   a motor whose `z''` is not finite, is zero or has negative resistance;
/// - [`AcNetError::MissingInput`] for a ZIP load with no declaration
///   (`fault_representation`), and for a motor in any regime but the first
///   cycle (`decrement_data`);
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
    let is_load = |e: &Element| matches!(e.kind, ElementKind::ZipLoad { .. });
    let prefault_state = match preparation.prefault {
        Prefault::Solved(controls) if spec.elements.iter().any(is_load) => {
            solve_nonlinear(spec, &controls, cx)?.network
        }
        Prefault::Solved(_) => solve(spec, cx)?,
        Prefault::NoLoad => {
            let mut bare = spec.clone();
            bare.elements.retain(|e| !is_load(e));
            solve(&bare, cx)?
        }
    };
    let voltage = |node: &str| {
        prefault_state
            .node_voltages
            .iter()
            .find(|n| n.node == node)
            .map_or(C64::ZERO, |n| n.voltage)
    };
    let mut elements = Vec::with_capacity(spec.elements.len());
    let mut network = spec.clone();
    network.elements.clear();
    // `roles` gives every ZIP load a role and every other element none.
    for (e, role) in spec.elements.iter().zip(roles) {
        let (
            Some(role),
            ElementKind::ZipLoad {
                a,
                b,
                v_ref_v,
                s_ref_va,
                zip_p,
                zip_q,
                v_min_v,
            },
        ) = (role, &e.kind)
        else {
            elements.push(prepared(e, FaultRepresentation::AsDeclared, LINEAR));
            network.elements.push(e.clone());
            continue;
        };
        let v_pre = voltage(a) - voltage(b);
        // The load's current into `a` at the prefault point: zero under the
        // no-load prefault, which removed it.
        let drawn = || -> Result<C64, AcNetError> {
            let law = ZipLaw::new(&e.id, *v_ref_v, *s_ref_va, *zip_p, *zip_q, *v_min_v)?;
            if let Some(magnitude) = law.below_minimum(v_pre) {
                return Err(AcNetError::ConstantPowerBelowMinimumVoltage {
                    element: e.id.clone(),
                    voltage_v: magnitude,
                    v_min_v: law.v_min(),
                });
            }
            Ok(law.exact_current(v_pre).unwrap_or(C64::ZERO))
        };
        let (representation, justification, stamped) = match role {
            Role::Load(LoadRepresentation::Omitted) => {
                (FaultRepresentation::Omitted, OMITTED, None)
            }
            Role::Load(LoadRepresentation::Kept) => {
                (FaultRepresentation::Kept, KEPT, Some(e.clone()))
            }
            Role::Load(LoadRepresentation::ConstantImpedanceAtPrefault) => {
                let i = drawn()?;
                let z_ohm = (i != C64::ZERO).then(|| v_pre / i);
                let stamped = z_ohm.map(|z| Element {
                    id: e.id.clone(),
                    kind: ElementKind::Impedance {
                        a: a.clone(),
                        b: b.clone(),
                        z,
                    },
                });
                let r = FaultRepresentation::ConstantImpedanceAtPrefault { v_pre, z_ohm };
                (r, CONSTANT_IMPEDANCE, stamped)
            }
            Role::Motor(motor) => {
                let i_pre = match preparation.prefault {
                    Prefault::NoLoad => C64::ZERO,
                    Prefault::Solved(_) => -drawn()?,
                };
                let (r, stamped) = subtransient(e, (a, b), motor, v_pre, i_pre);
                (r, SUBTRANSIENT, Some(stamped))
            }
        };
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
/// that every ZIP load has exactly one declaration, every declaration
/// names a ZIP load, and every motor's `z''` and regime are admitted.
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
        );
    for (id, role) in declared {
        let Some(at) = spec.elements.iter().position(|e| e.id == id) else {
            return Err(bad(id, "no element has this id"));
        };
        if !matches!(spec.elements[at].kind, ElementKind::ZipLoad { .. }) {
            return Err(bad(id, "only a ZIP load takes a fault representation"));
        }
        if roles[at].is_some() {
            return Err(bad(id, "declared more than once (as a load or a motor)"));
        }
        if let Role::Motor(m) = &role {
            let z = m.z_subtransient_ohm;
            if !(z.re.is_finite() && z.im.is_finite() && z != C64::ZERO && z.re >= 0.0) {
                return Err(bad(
                    id,
                    "z_subtransient_ohm must be finite and nonzero, with resistance >= 0",
                ));
            }
            // Refused before the prefault solve: no multiplier stands in
            // for the machine's decrement.
            if preparation.regime != FaultRegime::FirstCycle {
                return Err(AcNetError::MissingInput {
                    element: id.to_string(),
                    input: "decrement_data",
                });
            }
        }
        roles[at] = Some(role);
    }
    spec.elements
        .iter()
        .zip(roles)
        .map(|(e, role)| match (&e.kind, role) {
            (ElementKind::ZipLoad { .. }, None) => Err(AcNetError::MissingInput {
                element: e.id.clone(),
                input: "fault_representation",
            }),
            (_, role) => Ok(role),
        })
        .collect()
}
