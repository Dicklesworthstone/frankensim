//! Fault-model preparation in `frankensim acnet` (FE bead B-W1-ACNET-13
//! slice 5).
//!
//! The request's `fault_preparation` block declares fs-acnet's
//! `FaultPreparation`, every field required and nothing defaulted:
//! - `regime`: `first_cycle`, `interrupting`, `time_delayed` or `steady`;
//! - `prefault`: `solved` (the declared network's steady state) or
//!   `no_load` (the network with every ZIP load, induction motor and
//!   current-limited source removed);
//! - `loads`: each ZIP load that is not a motor, `{element,
//!   representation}` with `constant_impedance_at_prefault`, `omitted` or
//!   `kept`, and each `induction_motor` that is `omitted`;
//! - `motors`: each motor, `{element, z_subtransient_ohm}`, the element
//!   being the ZIP load that is its running load or an `induction_motor`.
//!   The second may state `impedance: "constant_rotor_flux"` in place of
//!   the number: fs-acnet's value for the circuit it declares;
//! - `controls`: each current-limited source's limit, `{element, state,
//!   justification}` with `solved` or `frozen`.
//!
//! fs-acnet refuses an undeclared load or limit (`acnet.missing_input`) and
//! a frozen limit (`acnet.bad_fault_preparation`).
//!
//! Every `faults[]` entry is computed on the prepared network. When that
//! network is linear, one factor of it gives each fault by one-shot
//! compensation. When it keeps a ZIP load or a current-limited source,
//! fs-acnet refuses that factor (`OutsideCompensationDomain`), and each
//! fault is solved with its branches inserted (`PreparedFault::solve_fault`)
//! under the request's `nonlinear` controls. The receipt's
//! `fault_preparation.route` names the route and, for the second, the
//! elements that put the network outside compensation's domain.
//!
//! The top-level steady state stays the declared network's, as without the
//! block, and so do its `unbalance` entries. The block needs `faults`, and
//! is refused (`acnet.unsupported`) with `thevenin`, a
//! `subtransient_source` or `continuation`. `xr` entries are of the
//! prepared network, like the faults. The verb factors each
//! request itself, so no factor outlives a request. A request without the
//! block keeps its receipt byte for byte.

use super::study::{self, FaultStudy, Studies};
use super::{
    Built, Failure, bad, complex, complex_field, derived, element_fields, elements_json, estimator,
    field, in_cx, line, multimode, nonlinear, num, object, predicates_json, quote, refused, render,
    residuals_json, solve_failure, string, voltages_json,
};
use crate::json_read::JsonValue as J;
use fs_acnet::{
    AcNetError, ControlFaultModel, ControlState, Element, ElementKind, FaultPreparation,
    FaultRegime, FaultRepresentation, LoadFaultModel, LoadRepresentation, MotorFaultModel,
    NetworkSpec, NonlinearControls, NonlinearFaultReport, Prefault, PreparedElement, PreparedFault,
};
use fs_exec::Cx;
use fs_math::c64::C64;

/// The block's fields, every one required.
const BLOCK: [&str; 5] = ["regime", "prefault", "loads", "motors", "controls"];

const REGIMES: [FaultRegime; 4] = [
    FaultRegime::FirstCycle,
    FaultRegime::Interrupting,
    FaultRegime::TimeDelayed,
    FaultRegime::Steady,
];

/// The prefault controls of a request without the `nonlinear` block. They
/// are never read: such a network holds no ZIP load or current-limited
/// source (either needs the block), and `prepare_fault` solves its
/// prefault state with `solve`.
const UNREAD_CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 0.0,
    power_tol_va: 0.0,
    fixed_point_max_iterations: 0,
    anderson_depth: 0,
    newton_max_iterations: 0,
};

/// What the receipt's `fault_preparation` object does not claim.
const NO_CLAIM: &str = "Each element's fault representation is the declared one or the one fs-acnet derived from the recorded prefault state, with its justification. The regime is recorded; nothing beyond each representation models decrement, asymmetry, arcing or protective-device action, and no representation is a finding about any installed equipment.";

/// A refusal, and the typed fields its JSON diagnostic adds (empty but for
/// a nonlinear solve's).
pub(super) struct Refusal {
    pub(super) failure: Failure,
    pub(super) fields: String,
}

impl From<Failure> for Refusal {
    fn from(failure: Failure) -> Self {
        Self {
            failure,
            fields: String::new(),
        }
    }
}

/// fs-acnet's refusal `e`, from the step `context` names.
fn acnet(e: &AcNetError, context: Option<&str>) -> Refusal {
    Refusal {
        failure: solve_failure(e, context),
        fields: nonlinear::refusal_fields(e),
    }
}

/// `value`'s string field `key`: the value of the matching name.
pub(super) fn one_of<T: Copy>(
    value: &J,
    key: &str,
    path: &str,
    names: &[(&str, T)],
) -> Result<T, Failure> {
    let got = string(value, key, path)?;
    names
        .iter()
        .find(|(name, _)| *name == got)
        .map(|(_, t)| *t)
        .ok_or_else(|| {
            let all = names.iter().map(|(name, _)| *name).collect::<Vec<_>>();
            bad(format!(
                "{path}.{key} {got:?} is not one of {}",
                all.join(", ")
            ))
        })
}

/// The block's required array `key`, each entry read by `each` at its path.
fn entries<T>(
    block: &J,
    key: &str,
    each: impl Fn(&J, &str) -> Result<T, Failure>,
) -> Result<Vec<T>, Failure> {
    let path = format!("fault_preparation.{key}");
    field(block, key, "fault_preparation")?
        .as_array()
        .ok_or_else(|| bad(format!("{path} must be an array")))?
        .iter()
        .enumerate()
        .map(|(i, v)| each(v, &format!("{path}[{i}]")))
        .collect()
}

/// The request's `fault_preparation` block, `None` without it. `requested`
/// names the request's studies, and `traced` says whether it has the
/// `continuation` block. `controls` is the `nonlinear` block, whose controls
/// solve a `solved` prefault. `declared` are the network's elements, whose
/// induction motors may give their own impedance.
#[allow(clippy::too_many_lines)] // one arm per form a prepared motor can take
pub(super) fn parse(
    root: &J,
    requested: &[&str],
    traced: bool,
    controls: Option<NonlinearControls>,
    declared: &[Element],
) -> Result<Option<FaultPreparation>, Failure> {
    let Some(block) = root.get("fault_preparation") else {
        return Ok(None);
    };
    let path = "fault_preparation";
    object(block, &BLOCK, path)?;
    if !requested.contains(&"faults") {
        return Err(bad(
            "fault_preparation needs faults: it prepares the network for them",
        ));
    }
    let mut with: Vec<&str> = requested
        .iter()
        .copied()
        .filter(|s| *s != "faults")
        .collect();
    with.extend(traced.then_some("continuation"));
    if !with.is_empty() {
        return Err(refused(
            "acnet.unsupported",
            format!(
                "{} with fault_preparation: this verb computes only the faults of a prepared network; the top-level steady state and unbalance stay the declared network's",
                with.join(", ")
            ),
        ));
    }
    let regime = one_of(block, "regime", path, &REGIMES.map(|r| (r.name(), r)))?;
    let prefault = if one_of(
        block,
        "prefault",
        path,
        &[("solved", true), ("no_load", false)],
    )? {
        Prefault::Solved(controls.unwrap_or(UNREAD_CONTROLS))
    } else {
        Prefault::NoLoad
    };
    let loads = entries(block, "loads", |v, p| {
        object(v, &["element", "representation"], p)?;
        Ok(LoadFaultModel {
            element: string(v, "element", p)?,
            representation: one_of(
                v,
                "representation",
                p,
                &[
                    (
                        "constant_impedance_at_prefault",
                        LoadRepresentation::ConstantImpedanceAtPrefault,
                    ),
                    ("omitted", LoadRepresentation::Omitted),
                    ("kept", LoadRepresentation::Kept),
                ],
            )?,
        })
    })?;
    let motors = entries(block, "motors", |v, p| {
        object(v, &["element", "z_subtransient_ohm", "impedance"], p)?;
        let element = string(v, "element", p)?;
        let z_subtransient_ohm = match v.get("impedance") {
            None => complex_field(v, "z_subtransient_ohm", p)?,
            Some(_) if v.get("z_subtransient_ohm").is_some() => {
                return Err(bad(format!(
                    "{p} must state one of z_subtransient_ohm and impedance"
                )));
            }
            Some(_) => {
                one_of(v, "impedance", p, &[("constant_rotor_flux", ())])?;
                circuit_impedance(declared, &element).ok_or_else(|| {
                    bad(format!(
                        "{p}.impedance: {element:?} is not an induction_motor, and only one has a circuit to take it from; state z_subtransient_ohm"
                    ))
                })?
            }
        };
        Ok(MotorFaultModel {
            element,
            z_subtransient_ohm,
        })
    })?;
    let controls = entries(block, "controls", |v, p| {
        object(v, &["element", "state", "justification"], p)?;
        Ok(ControlFaultModel {
            element: string(v, "element", p)?,
            state: one_of(
                v,
                "state",
                p,
                &[
                    ("solved", ControlState::Solved),
                    ("frozen", ControlState::Frozen),
                ],
            )?,
            justification: string(v, "justification", p)?,
        })
    })?;
    Ok(Some(FaultPreparation {
        regime,
        prefault,
        loads,
        motors,
        controls,
    }))
}

/// The impedance induction motor `id` of `declared` presents when a fault
/// starts; `None` when no such motor is declared.
fn circuit_impedance(declared: &[Element], id: &str) -> Option<C64> {
    declared.iter().find_map(|e| match &e.kind {
        ElementKind::InductionMotor(motor) if e.id == id => Some(motor.fault_impedance_ohm()),
        _ => None,
    })
}

/// One prepared element's record.
fn element_json(e: &PreparedElement, path: &str) -> Result<String, Failure> {
    let c = |z: C64, key: &str| complex(z, &format!("{path}.{key}"));
    let three = |z: &[C64; 3], key: &str| -> Result<String, Failure> {
        let lines = z.iter().map(|z| c(*z, key));
        Ok(format!(
            "[{}]",
            lines.collect::<Result<Vec<_>, _>>()?.join(",")
        ))
    };
    let fields = match &e.representation {
        FaultRepresentation::AsDeclared => "\"representation\":\"as_declared\"".to_string(),
        FaultRepresentation::ConstantImpedanceAtPrefault { v_pre, z_ohm } => format!(
            "\"representation\":\"constant_impedance_at_prefault\",\"v_pre\":{},\"z_ohm\":{}",
            c(*v_pre, "v_pre")?,
            z_ohm.map_or_else(|| Ok("null".to_string()), |z| c(z, "z_ohm"))?,
        ),
        FaultRepresentation::Omitted => "\"representation\":\"omitted\"".to_string(),
        FaultRepresentation::Kept => "\"representation\":\"kept\"".to_string(),
        FaultRepresentation::Subtransient {
            v_pre,
            i_pre,
            emf,
            z_ohm,
        } => format!(
            "\"representation\":\"subtransient\",\"v_pre\":{},\"i_pre\":{},\"emf\":{},\"z_ohm\":{}",
            c(*v_pre, "v_pre")?,
            c(*i_pre, "i_pre")?,
            c(*emf, "emf")?,
            c(*z_ohm, "z_ohm")?,
        ),
        FaultRepresentation::SubtransientMotor {
            v_pre,
            i_pre,
            emf,
            z_ohm,
            star,
            sources,
        } => format!(
            "\"representation\":\"subtransient_motor\",\"star\":{},\"sources\":[{}],\"v_pre\":{},\"i_pre\":{},\"emf\":{},\"z_ohm\":{}",
            quote(star),
            sources.each_ref().map(|s| quote(s)).join(","),
            three(v_pre, "v_pre")?,
            three(i_pre, "i_pre")?,
            three(emf, "emf")?,
            c(*z_ohm, "z_ohm")?,
        ),
        FaultRepresentation::CurrentLimited {
            v_pre,
            i_pre,
            limit_active_at_prefault,
            state,
            declared_justification,
        } => format!(
            "\"representation\":\"current_limited\",\"v_pre\":{},\"i_pre\":{},\"limit_active_at_prefault\":{limit_active_at_prefault},\"state\":{},\"declared_justification\":{}",
            c(*v_pre, "v_pre")?,
            c(*i_pre, "i_pre")?,
            quote(match state {
                ControlState::Solved => "solved",
                ControlState::Frozen => "frozen",
            }),
            quote(declared_justification),
        ),
    };
    Ok(format!(
        "{{\"element\":{},{fields},\"justification\":{}}}",
        quote(&e.element),
        quote(e.justification)
    ))
}

/// The receipt's `fault_preparation` object; `route` is its rendered
/// `route`.
fn preparation_json(p: &PreparedFault, route: &str) -> Result<String, Failure> {
    let elements = p
        .elements
        .iter()
        .enumerate()
        .map(|(i, e)| element_json(e, &format!("fault_preparation.elements[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let prefault = match p.prefault {
        Prefault::Solved(_) => "solved",
        Prefault::NoLoad => "no_load",
    };
    Ok(format!(
        "{{\"regime\":{},\"prefault\":{},\"prefault_node_voltages\":{},\"elements\":[{}],\"route\":{route},\"no_claim\":{}}}",
        quote(p.regime.name()),
        quote(prefault),
        voltages_json(
            &p.prefault_state,
            "fault_preparation.prefault_node_voltages"
        )?,
        elements.join(","),
        quote(NO_CLAIM),
    ))
}

/// One fault's receipt entry, solved with its branches inserted.
fn nonlinear_fault_json(
    study: &FaultStudy,
    r: &NonlinearFaultReport,
    path: &str,
) -> Result<String, Failure> {
    let mut branches = Vec::with_capacity(study.branches.len());
    for (j, (b, e)) in study.branches.iter().zip(&r.branches).enumerate() {
        let path = format!("{path}.branches[{j}]");
        branches.push(format!(
            "{{\"id\":{},\"from\":{},\"to\":{},\"z_ohm\":{},{}}}",
            quote(&b.id),
            quote(&b.from),
            quote(&b.to),
            complex(b.z_ohm, &format!("{path}.z_ohm"))?,
            element_fields(e, &path)?,
        ));
    }
    let mut limits = Vec::with_capacity(r.limits.len());
    for (j, l) in r.limits.iter().enumerate() {
        let path = format!("{path}.limits[{j}]");
        limits.push(format!(
            "{{\"element\":{},\"voltage\":{},\"current\":{},\"unlimited_a\":{},\"limit_a\":{},\"active\":{}}}",
            quote(&l.element),
            complex(l.voltage, &format!("{path}.voltage"))?,
            complex(l.current, &format!("{path}.current"))?,
            num(l.unlimited_a, &format!("{path}.unlimited_a"))?,
            num(l.limit_a, &format!("{path}.limit_a"))?,
            l.active,
        ));
    }
    let net = &r.steady_state.network;
    Ok(format!(
        "{{\"id\":{},\"method\":{},\"regime\":{},\"branches\":[{}],\"limits\":[{}],{}\"node_voltages\":{},\"elements\":{},\"residuals\":{},\"evidence\":{{\"color\":\"estimated\",\"estimator\":{},\"uncertainty_state\":\"unknown\"}},\"domain\":{{\"model\":{},\"predicates\":{}}},\"no_claim\":{}}}",
        quote(&study.id),
        quote(r.method),
        quote(r.regime.name()),
        branches.join(","),
        limits.join(","),
        nonlinear::object_json(&r.steady_state, &format!("{path}.nonlinear"))?,
        voltages_json(net, &format!("{path}.node_voltages"))?,
        elements_json(&net.elements, &format!("{path}.elements"))?,
        residuals_json(net, &format!("{path}.residuals"))?,
        quote(estimator(net)),
        quote(net.domain.model),
        predicates_json(net),
        quote(r.no_claim),
    ))
}

/// The rendered route and each fault's entry: one factor of the prepared
/// network and one-shot compensation when fs-acnet gives that factor;
/// otherwise, when it refuses it as outside compensation's domain, each
/// fault solved with its branches inserted under `controls`.
fn faults_json(
    prepared: &PreparedFault,
    studies: &Studies,
    controls: Option<&NonlinearControls>,
    cx: &Cx<'_>,
) -> Result<(String, Vec<String>), Refusal> {
    let context = |i: usize, f: &FaultStudy| format!("faults[{i}] {:?}", f.id);
    let mut out = Vec::with_capacity(studies.faults().len());
    match (prepared.factor(cx), controls) {
        (Ok(network), _) => {
            for (i, f) in studies.faults().iter().enumerate() {
                let r = network
                    .fault(&f.branches, cx)
                    .map_err(|e| acnet(&e, Some(&context(i, f))))?;
                out.push(study::fault_json(f, &r, &format!("faults[{i}]"))?);
            }
            Ok(("{\"kind\":\"one_shot_compensation\"}".to_string(), out))
        }
        (Err(AcNetError::OutsideCompensationDomain { elements }), Some(c)) => {
            for (i, f) in studies.faults().iter().enumerate() {
                let r = prepared
                    .solve_fault(&f.branches, c, cx)
                    .map_err(|e| acnet(&e, Some(&context(i, f))))?;
                out.push(nonlinear_fault_json(f, &r, &format!("faults[{i}]"))?);
            }
            let names = elements.iter().map(|e| quote(e)).collect::<Vec<_>>();
            let route = format!(
                "{{\"kind\":\"nonlinear_fault_solve\",\"compensation_refused\":{{\"code\":\"acnet.outside_compensation_domain\",\"elements\":[{}]}}}}",
                names.join(",")
            );
            Ok((route, out))
        }
        (Err(e), _) => Err(acnet(&e, Some("fault_preparation"))),
    }
}

/// The receipt of a request with the block: the declared network's steady
/// state, each fault of the prepared network, and the preparation record.
pub(super) fn receipt(
    spec: &NetworkSpec,
    preparation: &FaultPreparation,
    controls: Option<&NonlinearControls>,
    studies: &Studies,
    built: &Built,
    cards: &line::Cards,
    derived: &derived::Derived,
) -> Result<String, Refusal> {
    in_cx(|cx| -> Result<String, Refusal> {
        let (report, nonlinear_fields, no_claim) = match controls {
            Some(c) => {
                let r = fs_acnet::solve_nonlinear(spec, c, cx).map_err(|e| acnet(&e, None))?;
                let fields = nonlinear::object_json(&r, "nonlinear")?;
                (r.network, fields, nonlinear::no_claim(spec))
            }
            None => (
                fs_acnet::solve(spec, cx).map_err(|e| acnet(&e, None))?,
                String::new(),
                super::NO_CLAIM,
            ),
        };
        let prepared = fs_acnet::prepare_fault(spec, preparation, cx)
            .map_err(|e| acnet(&e, Some("fault_preparation")))?;
        let (route, faults) = match &built.generator_fault {
            Some(g) => g.faults_json(&prepared, studies, cx)?,
            None => faults_json(&prepared, studies, controls, cx)?,
        };
        let fields = format!(
            "\"subtransient_sources\":[],\"thevenin\":[],\"faults\":[{}],{nonlinear_fields}\"fault_preparation\":{},{}{}{}",
            faults.join(","),
            preparation_json(&prepared, &route)?,
            derived::xr_fields(derived, &prepared.network, cx)?,
            derived::unbalance_fields(derived, Some(&report))?,
            multimode::fields(derived.multimode(), &prepared.network, studies.faults(), cx)?,
        );
        Ok(render(spec, &report, built, cards, &fields, no_claim)?)
    })
}
