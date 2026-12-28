//! The steady states a declared set of starts reaches (FE bead fe-o2mj).
//!
//! A network with constant-power loads can have several steady states. Three
//! of them on one floating point, as an open shared neutral leaves them,
//! have two: with lines at `E_i` and the point at `s`, the currents balance
//! where `sum conj(S_i / (E_i - s)) = 0`, a quadratic in `s`.
//! [`crate::solve_nonlinear`] and [`crate::trace_load_family`] each return
//! one state, whichever their path reaches.
//!
//! [`search_steady_states`] runs Newton on the load's own law from the
//! linear solve, and from the linear solves with each named load in turn
//! stamped [`START_SCALE`] times heavier and lighter: `2 n + 1` starts for
//! `n` loads. A heavy load draws the floating point to its own line, a light
//! one leaves it to the others, so the starts lie on different sides of the
//! network's states. Two results are one state when no node's voltage
//! differs by more than the caller's `distinct_voltage_v`.
//!
//! A motor that states the power it converts has another slip in each
//! state. With shaft-load controls the search first finds the states at
//! the slips `spec` has, then settles each one's slips at its own voltages
//! from its own start.
//!
//! No-claim boundary: the states these starts reach. It does not show that
//! there are no others, say which one a network takes, or say that any is
//! dynamically stable.

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::nonlinear::{NonlinearControls, NonlinearReport, check_controls, loads, newton};
use crate::regulator::RegulatedState;
use crate::shaft::carry_from_stated_slips;
use crate::solve::factor_nonlinear;
use crate::{
    AcNetError, ElementKind, NetworkReport, NetworkSpec, ShaftLoadControls, ShaftLoadReport,
};

/// Most loads one search may name.
pub const MAX_STATE_SEARCH_LOADS: usize = 32;
/// How many times heavier, and lighter, a start stamps the load it names.
pub const START_SCALE: f64 = 100.0;
/// What a search's list does not say.
pub const STATE_SEARCH_NO_CLAIM: &str = "the steady states its starts reached: not every one the \
network has, which one occurs, or whether any is dynamically stable";

/// What to search. Every field is required.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSearch {
    /// The [`ElementKind::ZipLoad`]s that lead the starts, `1..=`
    /// [`MAX_STATE_SEARCH_LOADS`] of them, each with a nonzero power.
    pub loads: Vec<String>,
    /// Two results are one state when no node's voltage differs by more
    /// than this, in volts; at least the controls' `voltage_tol_v`.
    pub distinct_voltage_v: f64,
}

/// Where one Newton run started.
#[derive(Debug, Clone, PartialEq)]
pub enum StateStart {
    /// The linear solve, every load at its reference admittance.
    Linear,
    /// The linear solve with this load's reference admittance scaled.
    ScaledLoad {
        /// The load's element id.
        element: String,
        /// The factor: [`START_SCALE`] or its inverse.
        scale: f64,
    },
}

/// One steady state, and the first start that reached it.
#[derive(Debug, Clone, PartialEq)]
pub struct FoundState {
    /// The first start that reached it.
    pub start: StateStart,
    /// The state.
    pub steady_state: NonlinearReport,
    /// With shaft loads, the network at this state's own slips and what
    /// each motor carries there.
    pub shaft_loads: Option<ShaftLoadReport>,
}

/// A start that reached no reportable state.
#[derive(Debug, Clone, PartialEq)]
pub struct UnsolvedStart {
    /// The start.
    pub start: StateStart,
    /// Why. [`AcNetError::ConstantPowerBelowMinimumVoltage`] means Newton
    /// did reach a state, outside the named load's model.
    pub refusal: AcNetError,
}

/// What the starts reached.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSearchReport {
    /// The distinct states, in the order of the starts that reached them.
    pub states: Vec<FoundState>,
    /// The starts that reached none, in order.
    pub unsolved: Vec<UnsolvedStart>,
    /// How many starts were run.
    pub starts: usize,
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadStateSearch {
        element: element.to_string(),
        reason,
    }
}

/// The named loads, sorted.
fn named<'a>(
    spec: &NetworkSpec,
    search: &'a StateSearch,
    controls: &NonlinearControls,
) -> Result<Vec<&'a str>, AcNetError> {
    let d = search.distinct_voltage_v;
    if !(d.is_finite() && d >= controls.voltage_tol_v) {
        return Err(bad(
            "",
            "distinct_voltage_v must be finite and at least voltage_tol_v",
        ));
    }
    if search.loads.is_empty() {
        return Err(bad("", "a search needs at least one load"));
    }
    if search.loads.len() > MAX_STATE_SEARCH_LOADS {
        return Err(AcNetError::TooLarge {
            what: "loads that lead a state search",
            count: search.loads.len(),
            limit: MAX_STATE_SEARCH_LOADS,
        });
    }
    let mut names: Vec<&str> = search.loads.iter().map(String::as_str).collect();
    names.sort_unstable();
    if let Some(pair) = names.windows(2).find(|p| p[0] == p[1]) {
        return Err(bad(pair[0], "is named twice"));
    }
    for name in &names {
        match spec
            .elements
            .iter()
            .find(|e| e.id == *name)
            .map(|e| &e.kind)
        {
            Some(ElementKind::ZipLoad { s_ref_va, .. }) if *s_ref_va != C64::ZERO => {}
            Some(ElementKind::ZipLoad { .. }) => return Err(bad(name, "draws no power")),
            Some(_) => return Err(bad(name, "is not a ZIP load")),
            None => return Err(bad(name, "names no element of the network")),
        }
    }
    Ok(names)
}

/// The linear solve of `spec` with `start`'s load scaled.
fn start_point(
    spec: &NetworkSpec,
    start: &StateStart,
    cx: &Cx<'_>,
) -> Result<Vec<C64>, AcNetError> {
    let mut spec = spec.clone();
    if let StateStart::ScaledLoad { element, scale } = start {
        for e in spec.elements.iter_mut().filter(|e| e.id == *element) {
            if let ElementKind::ZipLoad { s_ref_va, .. } = &mut e.kind {
                *s_ref_va = s_ref_va.scale(*scale);
            }
        }
    }
    let net = factor_nonlinear(&spec, cx)?;
    let mut x = net.assembled().rhs().to_vec();
    net.solve_in_place(&mut x, cx)?;
    Ok(x)
}

/// Whether no node's voltage differs between `a` and `b`, two solutions of
/// one network, by more than `distinct_voltage_v`.
#[must_use]
pub fn same_state(a: &NetworkReport, b: &NetworkReport, distinct_voltage_v: f64) -> bool {
    a.node_voltages.len() == b.node_voltages.len()
        && a.node_voltages
            .iter()
            .zip(&b.node_voltages)
            .all(|(p, q)| p.node == q.node && (p.voltage - q.voltage).abs() <= distinct_voltage_v)
}

/// The steady states of `spec` that Newton reaches from the linear solve
/// and from each named load's heavy and light solves (module docs). The
/// controls' fixed-point fields are not used. With `shaft`, `spec` is the
/// network [`crate::carry_shaft_loads`] settled for the same controls.
///
/// # Errors
/// - [`AcNetError::BadStateSearch`] and [`AcNetError::TooLarge`] for a
///   search that cannot be run as declared, or a network above the dense
///   limit of Newton's Jacobian;
/// - [`AcNetError::BadNonlinearControls`], and any error of the assembly of
///   `spec` itself;
/// - [`AcNetError::BadShaftLoad`] and [`AcNetError::BadShaftLoadControls`];
/// - [`AcNetError::Cancelled`].
///
/// A start that reaches no reportable state is in the report, not an error,
/// and so is a search in which none does.
pub fn search_steady_states(
    spec: &NetworkSpec,
    search: &StateSearch,
    controls: &NonlinearControls,
    shaft: Option<&ShaftLoadControls>,
    cx: &Cx<'_>,
) -> Result<StateSearchReport, AcNetError> {
    check_controls(controls)?;
    let names = named(spec, search, controls)?;
    let net = factor_nonlinear(spec, cx)?;
    let site = loads(spec, &net)?;
    let mut starts = vec![StateStart::Linear];
    for name in names {
        starts.extend(
            [START_SCALE, 1.0 / START_SCALE].map(|scale| StateStart::ScaledLoad {
                element: name.to_string(),
                scale,
            }),
        );
    }
    let mut report = StateSearchReport {
        states: Vec::new(),
        unsolved: Vec::new(),
        starts: starts.len(),
    };
    // The states at the slips `spec` has, before each settles its own.
    let mut seen: Vec<NetworkReport> = Vec::new();
    for start in starts {
        let reached =
            start_point(spec, &start, cx).and_then(|x| newton(&net, &site, x, 0, controls, cx));
        let found = match reached {
            Ok(state) => {
                if is_among(&seen, &state.network, search.distinct_voltage_v) {
                    continue;
                }
                seen.push(state.network.clone());
                at_own_slips(spec, start.clone(), state, controls, shaft, cx)
            }
            Err(e) => Err(e),
        };
        match found {
            Ok(found) => {
                let listed = report.states.iter().map(|s| &s.steady_state.network);
                if !is_among(
                    listed,
                    &found.steady_state.network,
                    search.distinct_voltage_v,
                ) {
                    report.states.push(found);
                }
            }
            Err(
                e @ (AcNetError::Cancelled
                | AcNetError::TooLarge { .. }
                | AcNetError::BadShaftLoad { .. }
                | AcNetError::BadShaftLoadControls { .. }),
            ) => return Err(e),
            Err(refusal) => report.unsolved.push(UnsolvedStart { start, refusal }),
        }
    }
    Ok(report)
}

fn is_among<'a>(
    known: impl IntoIterator<Item = &'a NetworkReport>,
    state: &NetworkReport,
    distinct_voltage_v: f64,
) -> bool {
    known
        .into_iter()
        .any(|k| same_state(k, state, distinct_voltage_v))
}

/// `state`, reached from `start` at the slips `spec` has, with each loaded
/// motor moved to the slip that carries its load there.
fn at_own_slips(
    spec: &NetworkSpec,
    start: StateStart,
    state: NonlinearReport,
    controls: &NonlinearControls,
    shaft: Option<&ShaftLoadControls>,
    cx: &Cx<'_>,
) -> Result<FoundState, AcNetError> {
    let Some(shaft) = shaft else {
        return Ok(FoundState {
            start,
            steady_state: state,
            shaft_loads: None,
        });
    };
    let carried = carry_from_stated_slips(spec, shaft, |network| {
        let net = factor_nonlinear(network, cx)?;
        let site = loads(network, &net)?;
        let x = start_point(network, &start, cx)?;
        newton(&net, &site, x, 0, controls, cx).map(RegulatedState::Nonlinear)
    })?;
    let steady_state = match &carried.steady_state {
        RegulatedState::Nonlinear(settled) => settled.clone(),
        RegulatedState::Linear(_) => state,
    };
    Ok(FoundState {
        start,
        steady_state,
        shaft_loads: Some(carried),
    })
}
