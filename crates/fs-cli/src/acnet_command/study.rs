//! Thevenin and fault studies of `frankensim acnet`, and the
//! `subtransient_source` element (FE bead B-W1-ACNET-02 slice 4).
//!
//! The network is factored once. The steady state, every `thevenin[]`
//! entry and every `faults[]` entry come from that one factor
//! (`fs_acnet::FactoredNetwork`). The `xr[]` entries (`derived.rs`) are
//! not studies of that factor: each factors the network again.
//!
//! A `subtransient_source` is a machine's X''d on its own basis. The verb
//! converts it to ohms, `z = j x_d_pp_pu base_v^2 / (1000 base_kva)`, and
//! fs-acnet stamps a plain Thevenin source. Its E'' is the voltage across it
//! in the network without any subtransient source: the no-load prefault
//! voltage, so it carries no prefault current. The receipt labels it
//! `as_declared(v_pre)`. A running motor whose E'' comes from a loaded
//! prefault is a `zip_load` declared in `fault_preparation.motors` (see
//! [`super::prepare`]), which computes its faults from the prepared network
//! instead of from this module's factor.
//!
//! A fault branch with `z_ohm` omitted is bolted, and an explicit zero of
//! either sign is the same bolted branch, bit for bit. A refusal from a
//! study names it (`faults[i] "id": ...`) and refuses the whole run.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::line::positive;
use super::{
    Failure, bad, complex, complex_array, element_fields, elements_json, estimator, field, num,
    object, parse_complex, predicates_json, quote, residuals_json, solve_failure, string, strings,
    voltages_json,
};
use crate::json_read::JsonValue as J;
use fs_acnet::{
    AcNetError, Element, ElementKind, FaultBranch, FaultReport, NetworkReport, NetworkSpec,
    RedundantKind, TerminalCurrent, TheveninAtBus,
};
use fs_exec::Cx;
use fs_math::c64::C64;

/// The E'' label of a `subtransient_source` (no-load prefault).
const E_PP_LABEL: &str = "as_declared(v_pre)";

const SUBTRANSIENT_NO_CLAIM: &str = "X''d on the stated basis, stamped as j x_d_pp_pu base_v^2 / (1000 base_kva) ohms with no resistance behind E''. E'' is the no-load prefault voltage across the source, so it carries no prefault current. The machine's prefault loading, X/R, decrement and asymmetry are not modelled (ACNET-13).";

/// One `subtransient_source`: its basis and the network element it became.
pub(super) struct Subtransient {
    /// Also the id of its Thevenin source in `NetworkSpec::elements`.
    id: String,
    pos: String,
    neg: String,
    x_d_pp_pu: f64,
    base_kva: f64,
    base_v: f64,
    z_ohm: C64,
}

struct TheveninStudy {
    id: String,
    terminals: Vec<String>,
}

/// One `faults[]` entry.
pub(super) struct FaultStudy {
    pub(super) id: String,
    pub(super) branches: Vec<FaultBranch>,
}

/// Everything a request asks beyond the steady state.
#[derive(Default)]
pub(super) struct Studies {
    pub(super) subtransient: Vec<Subtransient>,
    thevenin: Vec<TheveninStudy>,
    faults: Vec<FaultStudy>,
}

impl Studies {
    /// What the request asks beyond the steady state, by request name.
    pub(super) fn requested(&self) -> Vec<&'static str> {
        [
            (!self.subtransient.is_empty(), "subtransient_source"),
            (!self.thevenin.is_empty(), "thevenin"),
            (!self.faults.is_empty(), "faults"),
        ]
        .into_iter()
        .filter_map(|(asked, name)| asked.then_some(name))
        .collect()
    }

    /// The `faults[]` entries, in request order.
    pub(super) fn faults(&self) -> &[FaultStudy] {
        &self.faults
    }
}

/// The steady state and every study, from one factor.
pub(super) struct Solved {
    /// The solved spec, each subtransient source carrying its E''.
    pub(super) spec: NetworkSpec,
    pub(super) report: NetworkReport,
    e_pp: Vec<C64>,
    thevenin: Vec<TheveninAtBus>,
    faults: Vec<FaultReport>,
}

/// `elements[index]` of kind `subtransient_source`: its Thevenin source
/// (E'' still zero) and its basis.
pub(super) fn parse_subtransient(
    value: &J,
    index: usize,
) -> Result<(Element, Subtransient), Failure> {
    let path = format!("elements[{index}]");
    object(
        value,
        &[
            "id",
            "kind",
            "pos",
            "neg",
            "x_d_pp_pu",
            "base_kva",
            "base_v",
        ],
        &path,
    )?;
    let x_d_pp_pu = positive(value, "x_d_pp_pu", &path)?;
    let base_kva = positive(value, "base_kva", &path)?;
    let base_v = positive(value, "base_v", &path)?;
    let source = Subtransient {
        id: string(value, "id", &path)?,
        pos: string(value, "pos", &path)?,
        neg: string(value, "neg", &path)?,
        x_d_pp_pu,
        base_kva,
        base_v,
        z_ohm: C64::new(0.0, x_d_pp_pu * base_v * base_v / (1000.0 * base_kva)),
    };
    let element = Element {
        id: source.id.clone(),
        kind: ElementKind::TheveninSource {
            pos: source.pos.clone(),
            neg: source.neg.clone(),
            emf: C64::ZERO,
            z: source.z_ohm,
        },
    };
    Ok((element, source))
}

fn parse_thevenin(value: &J, index: usize) -> Result<TheveninStudy, Failure> {
    let path = format!("thevenin[{index}]");
    object(value, &["id", "terminals"], &path)?;
    let study = TheveninStudy {
        id: string(value, "id", &path)?,
        terminals: strings(value, "terminals", &path)?,
    };
    if study.terminals.is_empty() {
        return Err(bad(format!("{path}.terminals must name at least one node")));
    }
    Ok(study)
}

/// The one bolted branch: an explicit zero of either sign is `C64::ZERO`,
/// as an omitted `z_ohm` is.
fn bolted_as_zero(z: C64) -> C64 {
    if z.re == 0.0 && z.im == 0.0 {
        C64::ZERO
    } else {
        z
    }
}

fn parse_fault(value: &J, index: usize) -> Result<FaultStudy, Failure> {
    let path = format!("faults[{index}]");
    object(value, &["id", "branches"], &path)?;
    let id = string(value, "id", &path)?;
    let items = field(value, "branches", &path)?
        .as_array()
        .ok_or_else(|| bad(format!("{path}.branches must be an array")))?;
    if items.is_empty() {
        return Err(bad(format!(
            "{path}.branches must hold at least one branch"
        )));
    }
    let mut branches = Vec::with_capacity(items.len());
    for (j, b) in items.iter().enumerate() {
        let path = format!("{path}.branches[{j}]");
        object(b, &["id", "from", "to", "z_ohm"], &path)?;
        let z_ohm = match b.get("z_ohm") {
            None => C64::ZERO,
            Some(v) => parse_complex(v, &format!("{path}.z_ohm"))?,
        };
        branches.push(FaultBranch {
            id: string(b, "id", &path)?,
            from: string(b, "from", &path)?,
            to: string(b, "to", &path)?,
            z_ohm: bolted_as_zero(z_ohm),
        });
    }
    Ok(FaultStudy { id, branches })
}

pub(super) fn unique<'a>(ids: impl Iterator<Item = &'a String>, what: &str) -> Result<(), Failure> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(bad(format!("request.{what}: duplicate id {id:?}")));
        }
    }
    Ok(())
}

/// The request's optional `thevenin` and `faults` arrays.
pub(super) fn parse_studies(root: &J, studies: &mut Studies) -> Result<(), Failure> {
    if let Some(v) = root.get("thevenin") {
        let items = v
            .as_array()
            .ok_or_else(|| bad("request.thevenin must be an array"))?;
        for (i, t) in items.iter().enumerate() {
            studies.thevenin.push(parse_thevenin(t, i)?);
        }
        unique(studies.thevenin.iter().map(|t| &t.id), "thevenin")?;
    }
    if let Some(v) = root.get("faults") {
        let items = v
            .as_array()
            .ok_or_else(|| bad("request.faults must be an array"))?;
        for (i, f) in items.iter().enumerate() {
            studies.faults.push(parse_fault(f, i)?);
        }
        unique(studies.faults.iter().map(|f| &f.id), "faults")?;
    }
    Ok(())
}

/// Each subtransient source's E'': the voltage across it in `spec`
/// without any of them. It is written into its Thevenin source, so none
/// carries prefault current and the prefault state is unchanged.
fn prefault_emfs(
    spec: &mut NetworkSpec,
    sources: &[Subtransient],
    cx: &Cx<'_>,
) -> Result<Vec<C64>, Failure> {
    if sources.is_empty() {
        return Ok(Vec::new());
    }
    let context = "subtransient_source prefault solve (E'' = V_pre)";
    let mut prefault = spec.clone();
    prefault
        .elements
        .retain(|e| !sources.iter().any(|s| s.id == e.id));
    let report = fs_acnet::solve(&prefault, cx).map_err(|e| solve_failure(&e, Some(context)))?;
    let mut e_pp = Vec::with_capacity(sources.len());
    for s in sources {
        let voltage = |node: &str| {
            report
                .node_voltages
                .iter()
                .find(|n| n.node == node)
                .map(|n| n.voltage)
                .ok_or_else(|| {
                    let e = AcNetError::UnknownNode {
                        element: s.id.clone(),
                        node: node.to_string(),
                    };
                    solve_failure(&e, Some(context))
                })
        };
        let e = voltage(&s.pos)? - voltage(&s.neg)?;
        // A bank is one element of the request and three of the network, so a
        // source is found by its id, not by its place in the request.
        let element = spec.elements.iter_mut().find(|e| e.id == s.id);
        let Some(ElementKind::TheveninSource { emf, .. }) = element.map(|e| &mut e.kind) else {
            let e = AcNetError::DuplicateElement { id: s.id.clone() };
            return Err(solve_failure(&e, Some(context)));
        };
        *emf = e;
        e_pp.push(e);
    }
    Ok(e_pp)
}

/// Factor once; then the steady state, each Thevenin study and each fault.
pub(super) fn solve(
    mut spec: NetworkSpec,
    studies: &Studies,
    cx: &Cx<'_>,
) -> Result<Solved, Failure> {
    let e_pp = prefault_emfs(&mut spec, &studies.subtransient, cx)?;
    let network = fs_acnet::factor(&spec, cx).map_err(|e| solve_failure(&e, None))?;
    let report = network.solve(cx).map_err(|e| solve_failure(&e, None))?;
    let mut thevenin = Vec::with_capacity(studies.thevenin.len());
    for (i, t) in studies.thevenin.iter().enumerate() {
        let at = network
            .thevenin(&t.terminals, cx)
            .map_err(|e| solve_failure(&e, Some(&format!("thevenin[{i}] {:?}", t.id))))?;
        thevenin.push(at);
    }
    let mut faults = Vec::with_capacity(studies.faults.len());
    for (i, f) in studies.faults.iter().enumerate() {
        let solved = network
            .fault(&f.branches, cx)
            .map_err(|e| solve_failure(&e, Some(&format!("faults[{i}] {:?}", f.id))))?;
        faults.push(solved);
    }
    Ok(Solved {
        spec,
        report,
        e_pp,
        thevenin,
        faults,
    })
}

fn subtransient_json(s: &Subtransient, e_pp: C64, path: &str) -> Result<String, Failure> {
    Ok(format!(
        "{{\"id\":{},\"pos\":{},\"neg\":{},\"basis\":{{\"x_d_pp_pu\":{},\"base_kva\":{},\"base_v\":{}}},\"z_ohm\":{},\"e_pp\":{{\"v\":{},\"label\":{}}},\"no_claim\":{}}}",
        quote(&s.id),
        quote(&s.pos),
        quote(&s.neg),
        num(s.x_d_pp_pu, &format!("{path}.basis.x_d_pp_pu"))?,
        num(s.base_kva, &format!("{path}.basis.base_kva"))?,
        num(s.base_v, &format!("{path}.basis.base_v"))?,
        complex(s.z_ohm, &format!("{path}.z_ohm"))?,
        complex(e_pp, &format!("{path}.e_pp.v"))?,
        quote(E_PP_LABEL),
        quote(SUBTRANSIENT_NO_CLAIM),
    ))
}

/// `{id, terminals, v_open, z_ohm}`, `z_ohm` as `k` rows of `k`.
fn thevenin_json(study: &TheveninStudy, at: &TheveninAtBus, path: &str) -> Result<String, Failure> {
    let k = at.terminals.len();
    let rows = (0..k)
        .map(|i| complex_array(&at.z_ohm[i * k..(i + 1) * k], &format!("{path}.z_ohm[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let terminals = at.terminals.iter().map(|t| quote(t)).collect::<Vec<_>>();
    Ok(format!(
        "{{\"id\":{},\"terminals\":[{}],\"v_open\":{},\"z_ohm\":[{}]}}",
        quote(&study.id),
        terminals.join(","),
        complex_array(&at.v_open, &format!("{path}.v_open"))?,
        rows.join(","),
    ))
}

/// `[{node, current_into_fault, magnitude_a, indeterminate}, ...]`.
fn terminals_json(f: &FaultReport, path: &str) -> Result<String, Failure> {
    let mut out = String::from("[");
    for (t, terminal) in f.terminals.iter().enumerate() {
        let path = format!("{path}[{t}]");
        let (current, magnitude, indeterminate) = match terminal.current_into_fault {
            TerminalCurrent::Computed(i) => (
                complex(i, &format!("{path}.current_into_fault"))?,
                num(i.abs(), &format!("{path}.magnitude_a"))?,
                "null".to_string(),
            ),
            TerminalCurrent::Indeterminate(reason) => (
                "null".to_string(),
                "null".to_string(),
                quote(super::indeterminate_code(reason)),
            ),
        };
        let _ = write!(
            out,
            "{}{{\"node\":{},\"current_into_fault\":{current},\"magnitude_a\":{magnitude},\"indeterminate\":{indeterminate}}}",
            if t == 0 { "" } else { "," },
            quote(&terminal.node),
        );
    }
    out.push(']');
    Ok(out)
}

/// `[{id, from, to, z_ohm, currents_into_terminals, ...}, ...]` and
/// `[{code, kind, branch, terminals}, ...]`.
fn branches_json(
    study: &FaultStudy,
    f: &FaultReport,
    path: &str,
) -> Result<(String, String), Failure> {
    let mut branches = String::from("[");
    for (j, (b, r)) in study.branches.iter().zip(&f.branches).enumerate() {
        let path = format!("{path}.branches[{j}]");
        let _ = write!(
            branches,
            "{}{{\"id\":{},\"from\":{},\"to\":{},\"z_ohm\":{},{}}}",
            if j == 0 { "" } else { "," },
            quote(&b.id),
            quote(&b.from),
            quote(&b.to),
            complex(b.z_ohm, &format!("{path}.z_ohm"))?,
            element_fields(r, &path)?,
        );
    }
    branches.push(']');
    let diagnoses = f
        .diagnoses
        .iter()
        .map(|d| {
            let kind = match d.kind {
                RedundantKind::Loop => "loop",
                RedundantKind::FaultAcrossIdealConnection => "fault_across_ideal_connection",
            };
            format!(
                "{{\"code\":\"redundant_constraint\",\"kind\":\"{kind}\",\"branch\":{},\"terminals\":[{},{}]}}",
                quote(&d.branch),
                quote(&d.terminals[0]),
                quote(&d.terminals[1]),
            )
        })
        .collect::<Vec<_>>();
    Ok((branches, format!("[{}]", diagnoses.join(","))))
}

/// One fault's receipt entry, computed by compensation.
pub(super) fn fault_json(
    study: &FaultStudy,
    f: &FaultReport,
    path: &str,
) -> Result<String, Failure> {
    let (branches, diagnoses) = branches_json(study, f, path)?;
    let net = &f.network;
    Ok(format!(
        "{{\"id\":{},\"method\":{},\"fault_model\":{},\"columns\":{},\"branch_law_max_abs_v\":{},\"terminals\":{},\"branches\":{branches},\"diagnoses\":{diagnoses},\"node_voltages\":{},\"elements\":{},\"residuals\":{},\"evidence\":{{\"color\":\"estimated\",\"estimator\":{},\"uncertainty_state\":\"unknown\"}},\"domain\":{{\"model\":{},\"predicates\":{}}},\"no_claim\":{}}}",
        quote(&study.id),
        quote(f.method),
        quote(f.fault_model),
        f.columns,
        num(
            f.branch_law_max_abs,
            &format!("{path}.branch_law_max_abs_v")
        )?,
        terminals_json(f, &format!("{path}.terminals"))?,
        voltages_json(net, &format!("{path}.node_voltages"))?,
        elements_json(&net.elements, &format!("{path}.elements"))?,
        residuals_json(net, &format!("{path}.residuals"))?,
        quote(estimator(net)),
        quote(net.domain.model),
        predicates_json(net),
        quote(f.no_claim),
    ))
}

/// The receipt's `subtransient_sources`, `thevenin` and `faults` arrays,
/// each followed by a comma; empty arrays when the request has none.
pub(super) fn render(studies: &Studies, solved: &Solved) -> Result<String, Failure> {
    let sources = studies
        .subtransient
        .iter()
        .zip(&solved.e_pp)
        .enumerate()
        .map(|(i, (s, &e))| subtransient_json(s, e, &format!("subtransient_sources[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let thevenin = studies
        .thevenin
        .iter()
        .zip(&solved.thevenin)
        .enumerate()
        .map(|(i, (t, at))| thevenin_json(t, at, &format!("thevenin[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    let faults = studies
        .faults
        .iter()
        .zip(&solved.faults)
        .enumerate()
        .map(|(i, (s, f))| fault_json(s, f, &format!("faults[{i}]")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(format!(
        "\"subtransient_sources\":[{}],\"thevenin\":[{}],\"faults\":[{}],",
        sources.join(","),
        thevenin.join(","),
        faults.join(","),
    ))
}
