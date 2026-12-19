//! Commercial kitchen electrical service network backed by `fs-acnet`
//! (bead `frankensim-jm0o9.4.4`).
//!
//! Solves a three-phase four-wire kitchen service (utility/transformer Thevenin
//! source, feeder conductors, neutral impedance, per-appliance branch circuits,
//! and nonlinear ZIP loads) via [`fs_acnet::solve_nonlinear`], returning:
//! - each appliance's actual terminal RMS voltage under load, which feeds
//!   directly into [`FryerSpec::supply_v`] (where `(V / V_rated)^2` governs
//!   delivered resistive heating power and preheat/recovery time);
//! - three-phase line-to-line [`VoltageUnbalance`] at the kitchen panel
//!   ([`fs_acnet::voltage_unbalance`]: both maximum-deviation and
//!   negative-sequence ratios);
//! - available bolted three-phase, line-to-line, and line-to-neutral
//!   symmetrical RMS fault currents at the kitchen subpanel via
//!   [`fs_acnet::prepare_fault`] and [`fs_acnet::FactoredNetwork::fault`].
//!
//! All outputs carry `basis: "ungraded"`. This module solves the single-frequency
//! sinusoidal phasor steady state only: it does **not** model harmonics,
//! waveform distortion, flicker, power quality, or protective-device
//! time-current coordination.
//!
//! Native only: this file is outside `apps/kitchen-lab/engine-run`'s included
//! browser modules, so it adds zero bytes to the browser WASM bundle.

#![forbid(unsafe_code)]

use fs_acnet::{
    Element, ElementCurrents, ElementKind, FaultBranch, FaultPreparation, FaultRegime,
    LoadFaultModel, LoadRepresentation, NetworkSpec, NonlinearControls, NonlinearStage,
    PhasorConvention, Prefault, Rotation, TerminalCurrent, VoltageUnbalance, prepare_fault,
    solve_nonlinear, voltage_unbalance,
};
use fs_exec::Cx;
use fs_math::c64::C64;
use fs_math::det;

use crate::kitchen_appliance::FryerSpec;

/// Basis label for every electrical service output (bead `frankensim-jm0o9.4.4`).
pub const ELECTRICAL_SERVICE_BASIS: &str = "ungraded";

/// Explicit scope boundary for the phasor service solve.
pub const ELECTRICAL_SERVICE_NO_CLAIM: &str = "single-frequency RMS phasor steady state via \
    fs-acnet; does not model harmonics, waveform distortion, flicker, power quality, or \
    protective-device time-current coordination";

/// `sqrt(3)` in IEEE-754 binary64.
const SQRT_3: f64 = 1.732_050_807_568_877_2;
/// `sqrt(3) / 2` in IEEE-754 binary64.
const HALF_SQRT_3: f64 = 0.866_025_403_784_438_6;

/// One phase conductor of a three-phase kitchen service.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Phase A.
    A,
    /// Phase B.
    B,
    /// Phase C.
    C,
}

impl Phase {
    /// Panel bus node name for this phase.
    #[must_use]
    const fn panel_node(self) -> &'static str {
        match self {
            Self::A => "panel_a",
            Self::B => "panel_b",
            Self::C => "panel_c",
        }
    }

    /// Lowercase single-letter phase tag.
    #[must_use]
    const fn tag(self) -> &'static str {
        match self {
            Self::A => "a",
            Self::B => "b",
            Self::C => "c",
        }
    }
}

/// How a kitchen appliance connects to the three-phase four-wire kitchen panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KitchenPhaseConnection {
    /// Single-phase line-to-line load across two distinct phase conductors
    /// (e.g., 208 V L-L on a 208Y/120 V panel).
    LineToLine {
        /// First phase conductor.
        line_a: Phase,
        /// Second phase conductor (must differ from `line_a`).
        line_b: Phase,
    },
    /// Single-phase line-to-neutral load (e.g., 120 V on a 208Y/120 V panel).
    LineToNeutral {
        /// Phase conductor.
        phase: Phase,
    },
    /// Balanced three-phase delta load split equally across AB, BC, and CA at
    /// the line-to-line reference voltage.
    ThreePhaseDelta,
    /// Balanced three-phase wye load split equally across AN, BN, and CN at the
    /// line-to-neutral reference voltage.
    ThreePhaseWye,
}

/// One appliance or branch load on the kitchen electrical service.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenElectricalLoad {
    /// Unique appliance / circuit identifier.
    pub id: String,
    /// Panel phase connection.
    pub connection: KitchenPhaseConnection,
    /// Reference voltage magnitude [V] of the ZIP law (L-L for `LineToLine` and
    /// `ThreePhaseDelta`, L-N for `LineToNeutral` and `ThreePhaseWye`).
    pub v_ref_v: f64,
    /// Total rated real power [W] at `v_ref_v` (split equally across legs for
    /// three-phase connections).
    pub p_rated_w: f64,
    /// Total rated reactive power [var] at `v_ref_v` (`> 0` inductive).
    pub q_rated_var: f64,
    /// Constant-impedance, constant-current, and constant-power shares of real
    /// power (must sum to 1).
    pub zip_p: [f64; 3],
    /// Constant-impedance, constant-current, and constant-power shares of
    /// reactive power (must sum to 1).
    pub zip_q: [f64; 3],
    /// Minimum terminal voltage [V] for constant-current and constant-power
    /// shares (`0 < v_min_v < v_ref_v`).
    pub v_min_v: f64,
    /// Per-conductor branch-circuit impedance [ohm] from the kitchen panel bus
    /// to the appliance terminals (`C64::ZERO` connects directly at the panel).
    pub branch_z_ohm: C64,
}

impl KitchenElectricalLoad {
    /// Build a purely resistive (`zip_p = [1, 0, 0]`, `Q = 0`) electrical load
    /// from a [`FryerSpec`], matching [`FryerSpec::full_input_w`]'s exact
    /// `(V / V_rated)^2` element law.
    #[must_use]
    pub fn from_fryer(
        id: impl Into<String>,
        spec: &FryerSpec,
        connection: KitchenPhaseConnection,
        branch_z_ohm: C64,
    ) -> Self {
        Self {
            id: id.into(),
            connection,
            v_ref_v: spec.element_rated_v,
            p_rated_w: spec.rated_w,
            q_rated_var: 0.0,
            zip_p: [1.0, 0.0, 0.0],
            zip_q: [1.0, 0.0, 0.0],
            v_min_v: 0.5 * spec.element_rated_v,
            branch_z_ohm,
        }
    }

    /// Build a constant-power or mixed-ZIP load (e.g., refrigeration compressor,
    /// VFD hood fan, induction power stage, or countertop motor load).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn zip(
        id: impl Into<String>,
        connection: KitchenPhaseConnection,
        v_ref_v: f64,
        p_rated_w: f64,
        q_rated_var: f64,
        zip_p: [f64; 3],
        zip_q: [f64; 3],
        branch_z_ohm: C64,
    ) -> Self {
        Self {
            id: id.into(),
            connection,
            v_ref_v,
            p_rated_w,
            q_rated_var,
            zip_p,
            zip_q,
            v_min_v: 0.5 * v_ref_v,
            branch_z_ohm,
        }
    }
}

/// Three-phase four-wire commercial kitchen electrical service specification.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenServiceSpec {
    /// Line frequency [Hz] (typically 60.0 or 50.0).
    pub frequency_hz: f64,
    /// Declared phase rotation (`Abc` or `Acb`).
    pub rotation: Rotation,
    /// Open-circuit line-to-line RMS source voltage [V] (e.g. 208.0 for 208Y/120 V).
    pub source_v_ll_v: f64,
    /// Per-phase upstream utility + transformer impedance [ohm]; must be nonzero
    /// with non-negative resistance.
    pub source_z_ohm: C64,
    /// Per-phase service feeder impedance [ohm] from service entrance to the
    /// kitchen subpanel (`C64::ZERO` ties directly).
    pub feeder_z_ohm: C64,
    /// Neutral conductor impedance [ohm] from grounded service neutral to the
    /// kitchen subpanel neutral bar (`C64::ZERO` ties solidly to reference).
    pub neutral_z_ohm: C64,
    /// Connected kitchen appliance loads.
    pub loads: Vec<KitchenElectricalLoad>,
    /// Nonlinear ZIP-load solver controls passed straight to `fs-acnet`.
    pub controls: NonlinearControls,
}

impl KitchenServiceSpec {
    /// Typical commercial 208Y/120 V, 60 Hz three-phase four-wire service with
    /// tight nonlinear solver tolerances.
    #[must_use]
    pub fn service_208y_120(
        source_z_ohm: C64,
        feeder_z_ohm: C64,
        neutral_z_ohm: C64,
        loads: Vec<KitchenElectricalLoad>,
    ) -> Self {
        Self {
            frequency_hz: 60.0,
            rotation: Rotation::Abc,
            source_v_ll_v: 208.0,
            source_z_ohm,
            feeder_z_ohm,
            neutral_z_ohm,
            loads,
            controls: default_nonlinear_controls(),
        }
    }
}

/// Default tight nonlinear solver controls for commercial kitchen services.
#[must_use]
pub const fn default_nonlinear_controls() -> NonlinearControls {
    NonlinearControls {
        voltage_tol_v: 1.0e-9,
        power_tol_va: 1.0e-7,
        fixed_point_max_iterations: 200,
        anderson_depth: 4,
        newton_max_iterations: 40,
    }
}

/// Solved electrical state at one kitchen appliance's terminals.
#[derive(Debug, Clone, PartialEq)]
pub struct ApplianceTerminalReport {
    /// Appliance / circuit identifier.
    pub id: String,
    /// Panel connection topology.
    pub connection: KitchenPhaseConnection,
    /// Effective terminal RMS voltage [V] seen by the appliance (exact
    /// `|V_pos - V_neg|` for single-phase loads; arithmetic average of the three
    /// leg voltages for balanced three-phase loads).
    pub terminal_v_rms: f64,
    /// Individual leg terminal voltage magnitudes [V] (1 entry for single-phase,
    /// 3 entries `[AB, BC, CA]` or `[AN, BN, CN]` for three-phase).
    pub leg_voltages_v: Vec<f64>,
    /// Total real power absorbed by the appliance [W] at its solved terminal
    /// voltage.
    pub real_power_w: f64,
    /// Total reactive power absorbed by the appliance [var] (`> 0` inductive).
    pub reactive_power_var: f64,
    /// Maximum leg current magnitude [A].
    pub max_leg_current_a: f64,
}

/// Complete electrical service solution for a commercial kitchen subpanel.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenServiceReport {
    /// Always `"ungraded"` (`ELECTRICAL_SERVICE_BASIS`).
    pub basis: &'static str,
    /// Explicit disclaimer of unmodelled power-quality phenomena.
    pub no_claim: &'static str,
    /// Solved subpanel line-to-reference voltage phasors `[V_a, V_b, V_c]` [V].
    pub panel_line_voltages_v: [C64; 3],
    /// Solved subpanel neutral-to-reference voltage phasor [V].
    pub panel_neutral_v: C64,
    /// Three-phase line-to-line voltage unbalance at the subpanel from
    /// [`fs_acnet::voltage_unbalance`].
    pub panel_unbalance: VoltageUnbalance,
    /// Per-appliance terminal voltages, powers, and currents in input order.
    pub appliances: Vec<ApplianceTerminalReport>,
    /// Available bolted three-phase symmetrical RMS fault current at the
    /// kitchen subpanel [A] (max phase magnitude; prefault loads omitted).
    pub bolted_three_phase_fault_a: f64,
    /// Available bolted line-to-line (A-B) symmetrical RMS fault current at the
    /// kitchen subpanel [A].
    pub bolted_line_to_line_fault_ab_a: f64,
    /// Available bolted line-to-neutral (A-N) symmetrical RMS fault current at
    /// the kitchen subpanel [A].
    pub bolted_line_to_neutral_fault_an_a: f64,
    /// Nonlinear solver stage that accepted the steady state.
    pub stage: NonlinearStage,
    /// Fixed-point iteration count.
    pub fixed_point_iterations: usize,
    /// Newton iteration count.
    pub newton_iterations: usize,
    /// Largest KCL residual [A] in the solved nonlinear network.
    pub kcl_max_abs_a: f64,
    /// Largest power mismatch `max |V| |F|` [VA] at the reported steady state.
    pub achieved_power_mismatch_va: f64,
}

impl KitchenServiceReport {
    /// Look up one appliance's solved terminal report by id.
    #[must_use]
    pub fn appliance(&self, id: &str) -> Option<&ApplianceTerminalReport> {
        self.appliances.iter().find(|a| a.id == id)
    }

    /// Return a clone of `base` with [`FryerSpec::supply_v`] set to the
    /// `fs-acnet`-solved terminal RMS voltage of `load_id`, validated for
    /// immediate simulation in [`crate::kitchen_appliance::FryerVat`].
    ///
    /// # Errors
    /// Returns an error if `load_id` is absent from the solved service or if
    /// the resulting [`FryerSpec`] fails validation.
    pub fn fryer_spec_at_terminal(
        &self,
        load_id: &str,
        base: &FryerSpec,
    ) -> Result<FryerSpec, String> {
        let term = self
            .appliance(load_id)
            .ok_or_else(|| format!("kitchen service has no load {load_id:?}"))?;
        let mut updated = base.clone();
        updated.supply_v = term.terminal_v_rms;
        updated.validate()?;
        Ok(updated)
    }
}

fn check_impedance(name: &str, z: C64, allow_zero: bool) -> Result<(), String> {
    if !(z.re.is_finite() && z.im.is_finite()) {
        return Err(format!("{name} must be finite, got {z:?}"));
    }
    if z.re < 0.0 {
        return Err(format!(
            "{name} resistance must be non-negative, got {}",
            z.re
        ));
    }
    if !allow_zero && z == C64::ZERO {
        return Err(format!("{name} must be nonzero"));
    }
    Ok(())
}

fn node_voltage(report: &fs_acnet::NetworkReport, node: &str) -> Result<C64, String> {
    report
        .node_voltages
        .iter()
        .find(|n| n.node == node)
        .map(|n| n.voltage)
        .ok_or_else(|| format!("fs-acnet report missing node {node:?}"))
}

fn element_result<'a>(
    report: &'a fs_acnet::NetworkReport,
    id: &str,
) -> Result<&'a fs_acnet::ElementResult, String> {
    report
        .elements
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| format!("fs-acnet report missing element {id:?}"))
}

fn first_terminal_current_mag(elem: &fs_acnet::ElementResult) -> Result<f64, String> {
    match &elem.currents {
        ElementCurrents::Computed(cs) => cs
            .first()
            .map(|c| c.abs())
            .ok_or_else(|| format!("element {:?} reported empty terminal currents", elem.id)),
        ElementCurrents::Indeterminate(reason) => Err(format!(
            "element {:?} current is indeterminate: {reason:?}",
            elem.id
        )),
    }
}

fn fault_terminal_mag(report: &fs_acnet::FaultReport, node: &str) -> Result<f64, String> {
    let term = report
        .terminals
        .iter()
        .find(|t| t.node == node)
        .ok_or_else(|| format!("fault report missing terminal {node:?}"))?;
    match term.current_into_fault {
        TerminalCurrent::Computed(c) => Ok(c.abs()),
        TerminalCurrent::Indeterminate(reason) => Err(format!(
            "fault current at {node:?} is indeterminate: {reason:?}"
        )),
    }
}

fn push_branch_or_tie(elements: &mut Vec<Element>, id: String, a: String, b: String, z: C64) {
    let kind = if z == C64::ZERO {
        ElementKind::IdealConnection { a, b }
    } else {
        ElementKind::Impedance { a, b, z }
    };
    elements.push(Element { id, kind });
}

/// Bookkeeping for one appliance's stamped ZIP leg element ids and terminal
/// node pairs.
struct StampedAppliance {
    id: String,
    connection: KitchenPhaseConnection,
    legs: Vec<(String, String, String)>,
}

/// Solve the commercial kitchen electrical service network via
/// [`fs_acnet::solve_nonlinear`], compute subpanel [`VoltageUnbalance`], and
/// compute available bolted 3-phase, L-L, and L-N fault currents at the panel.
///
/// # Errors
/// Returns an error on invalid electrical parameters, duplicate load ids,
/// non-convergent nonlinear solves, or `fs-acnet` fault refusals.
pub fn solve_kitchen_service(
    spec: &KitchenServiceSpec,
    cx: &Cx<'_>,
) -> Result<KitchenServiceReport, String> {
    if !(spec.frequency_hz.is_finite() && spec.frequency_hz > 0.0) {
        return Err(format!(
            "service frequency_hz must be finite and positive, got {}",
            spec.frequency_hz
        ));
    }
    if !(spec.source_v_ll_v.is_finite() && spec.source_v_ll_v > 0.0) {
        return Err(format!(
            "service source_v_ll_v must be finite and positive, got {}",
            spec.source_v_ll_v
        ));
    }
    check_impedance("source_z_ohm", spec.source_z_ohm, false)?;
    check_impedance("feeder_z_ohm", spec.feeder_z_ohm, true)?;
    check_impedance("neutral_z_ohm", spec.neutral_z_ohm, true)?;

    let mut nodes: Vec<String> = vec![
        "ref".to_owned(),
        "src_a".to_owned(),
        "src_b".to_owned(),
        "src_c".to_owned(),
        "panel_a".to_owned(),
        "panel_b".to_owned(),
        "panel_c".to_owned(),
        "panel_n".to_owned(),
    ];
    let mut elements: Vec<Element> = Vec::new();

    // Balanced three-phase wye source behind per-phase upstream impedance.
    let v_ln = spec.source_v_ll_v / SQRT_3;
    let (e_a, e_b, e_c) = match spec.rotation {
        Rotation::Abc => (
            C64::new(v_ln, 0.0),
            C64::new(-0.5 * v_ln, -HALF_SQRT_3 * v_ln),
            C64::new(-0.5 * v_ln, HALF_SQRT_3 * v_ln),
        ),
        Rotation::Acb => (
            C64::new(v_ln, 0.0),
            C64::new(-0.5 * v_ln, HALF_SQRT_3 * v_ln),
            C64::new(-0.5 * v_ln, -HALF_SQRT_3 * v_ln),
        ),
    };
    for (id, pos, emf) in [
        ("utility_src_a", "src_a", e_a),
        ("utility_src_b", "src_b", e_b),
        ("utility_src_c", "src_c", e_c),
    ] {
        elements.push(Element {
            id: id.to_owned(),
            kind: ElementKind::TheveninSource {
                pos: pos.to_owned(),
                neg: "ref".to_owned(),
                emf,
                z: spec.source_z_ohm,
            },
        });
    }

    // Service feeder + neutral return to the kitchen subpanel.
    for (id, from, to) in [
        ("feeder_a", "src_a", "panel_a"),
        ("feeder_b", "src_b", "panel_b"),
        ("feeder_c", "src_c", "panel_c"),
    ] {
        push_branch_or_tie(
            &mut elements,
            id.to_owned(),
            from.to_owned(),
            to.to_owned(),
            spec.feeder_z_ohm,
        );
    }
    push_branch_or_tie(
        &mut elements,
        "feeder_n".to_owned(),
        "ref".to_owned(),
        "panel_n".to_owned(),
        spec.neutral_z_ohm,
    );

    // Validate and stamp each kitchen appliance ZIP load + branch conductors.
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut stamped: Vec<StampedAppliance> = Vec::with_capacity(spec.loads.len());
    let mut zip_element_ids: Vec<String> = Vec::new();

    for load in &spec.loads {
        if load.id.trim().is_empty() {
            return Err("kitchen electrical load id must be non-empty".to_owned());
        }
        if !seen_ids.insert(load.id.clone()) {
            return Err(format!(
                "duplicate kitchen electrical load id {:?}",
                load.id
            ));
        }
        if !(load.v_ref_v.is_finite() && load.v_ref_v > 0.0) {
            return Err(format!(
                "load {:?} v_ref_v must be positive, got {}",
                load.id, load.v_ref_v
            ));
        }
        if !(load.p_rated_w.is_finite() && load.p_rated_w >= 0.0 && load.q_rated_var.is_finite()) {
            return Err(format!(
                "load {:?} power must be finite with p_rated_w >= 0",
                load.id
            ));
        }
        if !(load.v_min_v.is_finite() && load.v_min_v > 0.0 && load.v_min_v < load.v_ref_v) {
            return Err(format!(
                "load {:?} v_min_v must satisfy 0 < v_min_v < v_ref_v, got {}",
                load.id, load.v_min_v
            ));
        }
        check_impedance(
            &format!("load {:?} branch_z_ohm", load.id),
            load.branch_z_ohm,
            true,
        )?;

        let mut legs: Vec<(String, String, String)> = Vec::new();
        match load.connection {
            KitchenPhaseConnection::LineToLine { line_a, line_b } => {
                if line_a == line_b {
                    return Err(format!(
                        "load {:?} LineToLine requires two distinct phases",
                        load.id
                    ));
                }
                let (node_a, node_b) = if load.branch_z_ohm == C64::ZERO {
                    (
                        line_a.panel_node().to_owned(),
                        line_b.panel_node().to_owned(),
                    )
                } else {
                    let na = format!("load_{}_{}", load.id, line_a.tag());
                    let nb = format!("load_{}_{}", load.id, line_b.tag());
                    nodes.push(na.clone());
                    nodes.push(nb.clone());
                    push_branch_or_tie(
                        &mut elements,
                        format!("branch_{}_{}", load.id, line_a.tag()),
                        line_a.panel_node().to_owned(),
                        na.clone(),
                        load.branch_z_ohm,
                    );
                    push_branch_or_tie(
                        &mut elements,
                        format!("branch_{}_{}", load.id, line_b.tag()),
                        line_b.panel_node().to_owned(),
                        nb.clone(),
                        load.branch_z_ohm,
                    );
                    (na, nb)
                };
                let elem_id = format!("zip_{}", load.id);
                elements.push(Element {
                    id: elem_id.clone(),
                    kind: ElementKind::ZipLoad {
                        a: node_a.clone(),
                        b: node_b.clone(),
                        v_ref_v: load.v_ref_v,
                        s_ref_va: C64::new(load.p_rated_w, load.q_rated_var),
                        zip_p: load.zip_p,
                        zip_q: load.zip_q,
                        v_min_v: load.v_min_v,
                    },
                });
                zip_element_ids.push(elem_id.clone());
                legs.push((elem_id, node_a, node_b));
            }
            KitchenPhaseConnection::LineToNeutral { phase } => {
                let (node_h, node_n) = if load.branch_z_ohm == C64::ZERO {
                    (phase.panel_node().to_owned(), "panel_n".to_owned())
                } else {
                    let nh = format!("load_{}_{}", load.id, phase.tag());
                    let nn = format!("load_{}_n", load.id);
                    nodes.push(nh.clone());
                    nodes.push(nn.clone());
                    push_branch_or_tie(
                        &mut elements,
                        format!("branch_{}_{}", load.id, phase.tag()),
                        phase.panel_node().to_owned(),
                        nh.clone(),
                        load.branch_z_ohm,
                    );
                    push_branch_or_tie(
                        &mut elements,
                        format!("branch_{}_n", load.id),
                        "panel_n".to_owned(),
                        nn.clone(),
                        load.branch_z_ohm,
                    );
                    (nh, nn)
                };
                let elem_id = format!("zip_{}", load.id);
                elements.push(Element {
                    id: elem_id.clone(),
                    kind: ElementKind::ZipLoad {
                        a: node_h.clone(),
                        b: node_n.clone(),
                        v_ref_v: load.v_ref_v,
                        s_ref_va: C64::new(load.p_rated_w, load.q_rated_var),
                        zip_p: load.zip_p,
                        zip_q: load.zip_q,
                        v_min_v: load.v_min_v,
                    },
                });
                zip_element_ids.push(elem_id.clone());
                legs.push((elem_id, node_h, node_n));
            }
            KitchenPhaseConnection::ThreePhaseDelta => {
                let [na, nb, nc] = if load.branch_z_ohm == C64::ZERO {
                    [
                        "panel_a".to_owned(),
                        "panel_b".to_owned(),
                        "panel_c".to_owned(),
                    ]
                } else {
                    let na = format!("load_{}_a", load.id);
                    let nb = format!("load_{}_b", load.id);
                    let nc = format!("load_{}_c", load.id);
                    nodes.push(na.clone());
                    nodes.push(nb.clone());
                    nodes.push(nc.clone());
                    for (tag, pnode, lnode) in [
                        ("a", "panel_a", &na),
                        ("b", "panel_b", &nb),
                        ("c", "panel_c", &nc),
                    ] {
                        push_branch_or_tie(
                            &mut elements,
                            format!("branch_{}_{tag}", load.id),
                            pnode.to_owned(),
                            lnode.clone(),
                            load.branch_z_ohm,
                        );
                    }
                    [na, nb, nc]
                };
                let s_leg = C64::new(load.p_rated_w / 3.0, load.q_rated_var / 3.0);
                for (tag, a, b) in [("ab", &na, &nb), ("bc", &nb, &nc), ("ca", &nc, &na)] {
                    let elem_id = format!("zip_{}_{tag}", load.id);
                    elements.push(Element {
                        id: elem_id.clone(),
                        kind: ElementKind::ZipLoad {
                            a: a.clone(),
                            b: b.clone(),
                            v_ref_v: load.v_ref_v,
                            s_ref_va: s_leg,
                            zip_p: load.zip_p,
                            zip_q: load.zip_q,
                            v_min_v: load.v_min_v,
                        },
                    });
                    zip_element_ids.push(elem_id.clone());
                    legs.push((elem_id, a.clone(), b.clone()));
                }
            }
            KitchenPhaseConnection::ThreePhaseWye => {
                let [na, nb, nc, nn] = if load.branch_z_ohm == C64::ZERO {
                    [
                        "panel_a".to_owned(),
                        "panel_b".to_owned(),
                        "panel_c".to_owned(),
                        "panel_n".to_owned(),
                    ]
                } else {
                    let na = format!("load_{}_a", load.id);
                    let nb = format!("load_{}_b", load.id);
                    let nc = format!("load_{}_c", load.id);
                    let nn = format!("load_{}_n", load.id);
                    nodes.push(na.clone());
                    nodes.push(nb.clone());
                    nodes.push(nc.clone());
                    nodes.push(nn.clone());
                    for (tag, pnode, lnode) in [
                        ("a", "panel_a", &na),
                        ("b", "panel_b", &nb),
                        ("c", "panel_c", &nc),
                        ("n", "panel_n", &nn),
                    ] {
                        push_branch_or_tie(
                            &mut elements,
                            format!("branch_{}_{tag}", load.id),
                            pnode.to_owned(),
                            lnode.clone(),
                            load.branch_z_ohm,
                        );
                    }
                    [na, nb, nc, nn]
                };
                let s_leg = C64::new(load.p_rated_w / 3.0, load.q_rated_var / 3.0);
                for (tag, a) in [("an", &na), ("bn", &nb), ("cn", &nc)] {
                    let elem_id = format!("zip_{}_{tag}", load.id);
                    elements.push(Element {
                        id: elem_id.clone(),
                        kind: ElementKind::ZipLoad {
                            a: a.clone(),
                            b: nn.clone(),
                            v_ref_v: load.v_ref_v,
                            s_ref_va: s_leg,
                            zip_p: load.zip_p,
                            zip_q: load.zip_q,
                            v_min_v: load.v_min_v,
                        },
                    });
                    zip_element_ids.push(elem_id.clone());
                    legs.push((elem_id, a.clone(), nn.clone()));
                }
            }
        }
        stamped.push(StampedAppliance {
            id: load.id.clone(),
            connection: load.connection,
            legs,
        });
    }

    let network = NetworkSpec {
        frequency_hz: spec.frequency_hz,
        convention: PhasorConvention::ACNET,
        reference: "ref".to_owned(),
        nodes,
        elements,
    };

    // 1. Nonlinear steady-state solve with ZIP loads.
    let nl = solve_nonlinear(&network, &spec.controls, cx)
        .map_err(|e| format!("fs-acnet nonlinear solve: {e}"))?;

    let panel_line_voltages_v = [
        node_voltage(&nl.network, "panel_a")?,
        node_voltage(&nl.network, "panel_b")?,
        node_voltage(&nl.network, "panel_c")?,
    ];
    let panel_neutral_v = node_voltage(&nl.network, "panel_n")?;

    // 2. Three-phase line-to-line voltage unbalance at the kitchen subpanel.
    let panel_unbalance = voltage_unbalance(panel_line_voltages_v, spec.rotation)
        .map_err(|e| format!("fs-acnet voltage_unbalance: {e}"))?;

    // 3. Per-appliance terminal voltages, powers, and currents.
    let mut appliances = Vec::with_capacity(stamped.len());
    for app in &stamped {
        let mut leg_voltages_v = Vec::with_capacity(app.legs.len());
        let mut real_power_w = 0.0;
        let mut reactive_power_var = 0.0;
        let mut max_leg_current_a = 0.0_f64;
        for (elem_id, na, nb) in &app.legs {
            let va = node_voltage(&nl.network, na)?;
            let vb = node_voltage(&nl.network, nb)?;
            let v_mag = (va - vb).abs();
            leg_voltages_v.push(v_mag);
            let res = element_result(&nl.network, elem_id)?;
            let power = res
                .power_absorbed
                .ok_or_else(|| format!("load element {elem_id:?} reported no absorbed power"))?;
            real_power_w += power.re;
            reactive_power_var += power.im;
            let i_mag = first_terminal_current_mag(res)?;
            if i_mag > max_leg_current_a {
                max_leg_current_a = i_mag;
            }
        }
        let terminal_v_rms = leg_voltages_v.iter().sum::<f64>() / (leg_voltages_v.len() as f64);
        appliances.push(ApplianceTerminalReport {
            id: app.id.clone(),
            connection: app.connection,
            terminal_v_rms,
            leg_voltages_v,
            real_power_w,
            reactive_power_var,
            max_leg_current_a,
        });
    }

    // 4. Available bolted fault currents at the kitchen subpanel using one
    //    factorization of the prepared fault network (loads omitted, no-load
    //    prefault -> clean available short-circuit current).
    let fault_prep = FaultPreparation {
        regime: FaultRegime::FirstCycle,
        prefault: Prefault::NoLoad,
        loads: zip_element_ids
            .iter()
            .map(|id| LoadFaultModel {
                element: id.clone(),
                representation: LoadRepresentation::Omitted,
            })
            .collect(),
        motors: Vec::new(),
        controls: Vec::new(),
    };
    let prepared = prepare_fault(&network, &fault_prep, cx)
        .map_err(|e| format!("fs-acnet prepare_fault: {e}"))?;
    let factored = prepared
        .factor(cx)
        .map_err(|e| format!("fs-acnet fault factor: {e}"))?;

    let f3 = factored
        .fault(
            &[
                FaultBranch {
                    id: "f3_ab".to_owned(),
                    from: "panel_a".to_owned(),
                    to: "panel_b".to_owned(),
                    z_ohm: C64::ZERO,
                },
                FaultBranch {
                    id: "f3_bc".to_owned(),
                    from: "panel_b".to_owned(),
                    to: "panel_c".to_owned(),
                    z_ohm: C64::ZERO,
                },
            ],
            cx,
        )
        .map_err(|e| format!("fs-acnet 3-phase fault: {e}"))?;
    let bolted_three_phase_fault_a = [
        fault_terminal_mag(&f3, "panel_a")?,
        fault_terminal_mag(&f3, "panel_b")?,
        fault_terminal_mag(&f3, "panel_c")?,
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    let f_ll = factored
        .fault(
            &[FaultBranch {
                id: "f_ab".to_owned(),
                from: "panel_a".to_owned(),
                to: "panel_b".to_owned(),
                z_ohm: C64::ZERO,
            }],
            cx,
        )
        .map_err(|e| format!("fs-acnet L-L fault: {e}"))?;
    let bolted_line_to_line_fault_ab_a = fault_terminal_mag(&f_ll, "panel_a")?;

    let f_ln = factored
        .fault(
            &[FaultBranch {
                id: "f_an".to_owned(),
                from: "panel_a".to_owned(),
                to: "panel_n".to_owned(),
                z_ohm: C64::ZERO,
            }],
            cx,
        )
        .map_err(|e| format!("fs-acnet L-N fault: {e}"))?;
    let bolted_line_to_neutral_fault_an_a = fault_terminal_mag(&f_ln, "panel_a")?;

    Ok(KitchenServiceReport {
        basis: ELECTRICAL_SERVICE_BASIS,
        no_claim: ELECTRICAL_SERVICE_NO_CLAIM,
        panel_line_voltages_v,
        panel_neutral_v,
        panel_unbalance,
        appliances,
        bolted_three_phase_fault_a,
        bolted_line_to_line_fault_ab_a,
        bolted_line_to_neutral_fault_an_a,
        stage: nl.stage,
        fixed_point_iterations: nl.fixed_point_iterations,
        newton_iterations: nl.newton_iterations,
        kcl_max_abs_a: nl.network.residuals.kcl_max_abs,
        achieved_power_mismatch_va: nl.achieved_power_mismatch_va,
    })
}

/// Deterministic helper for verifying the analytical 3-phase bolted fault
/// magnitude `|V_LN| / |Z_source + Z_feeder|`.
#[must_use]
pub fn analytical_three_phase_fault_a(
    source_v_ll_v: f64,
    source_z_ohm: C64,
    feeder_z_ohm: C64,
) -> f64 {
    let z_tot = source_z_ohm + feeder_z_ohm;
    (source_v_ll_v / SQRT_3) / det::hypot(z_tot.re, z_tot.im)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kitchen_appliance::{FryerSpec, FryerVat, VatFoodStreams, f_to_k, with_cx};
    use fs_multiphase::OilCardV1;

    fn test_fryer_208v_17kw() -> FryerSpec {
        FryerSpec {
            rated_w: 17_400.0,
            element_rated_v: 208.0,
            supply_v: 208.0,
            active_oil_kg: 17.9,
            coldzone_oil_kg: 4.8,
            vat_width_m: 0.356,
            vat_depth_m: 0.356,
            vat_height_m: 0.35,
            setpoint_k: f_to_k(350.0),
            frypot_sheet_m: 0.001_52,
            thermostat_differential_k: 2.0,
            sensor_tau_s: 15.0,
            oil: OilCardV1::canola_refined(),
        }
    }

    fn preheat_seconds(spec: &FryerSpec) -> f64 {
        let mut vat = FryerVat::new(spec, f_to_k(75.0)).expect("valid fryer");
        let dt_s = 1.0;
        let room_k = f_to_k(75.0);
        let heater_w = spec.full_input_w();
        with_cx(9_449, |cx| {
            for step in 1..=3_600 {
                let out = vat
                    .step(
                        dt_s,
                        heater_w,
                        &[],
                        VatFoodStreams::default(),
                        room_k,
                        101_325.0,
                        cx,
                    )
                    .expect("fryer step");
                if out.t_liq_after_k >= spec.setpoint_k {
                    return step as f64 * dt_s;
                }
            }
            panic!("fryer did not reach setpoint within 3600 s");
        })
    }

    /// Bead `frankensim-jm0o9.4.4`:
    /// 1. `fs_acnet::solve_nonlinear` ZIP loads feed terminal voltage directly
    ///    into `FryerSpec::supply_v`, matching `(V/V_rated)^2` power to `< 1e-9`
    ///    and slowing fryer preheat under feeder sag.
    /// 2. Balanced 3-phase loading yields zero unbalance, while single-phase L-L
    ///    loading yields positive max-deviation and negative-sequence unbalance.
    /// 3. Available bolted 3-phase, L-L, and L-N fault currents at the kitchen
    ///    subpanel match exact phasor circuit formulas (`I_LL = (sqrt(3)/2) I_3ph`,
    ///    stiffer source gives higher fault current).
    /// 4. Outputs are labelled `basis: "ungraded"` and disclaim harmonics/PQ.
    #[test]
    fn electrical_service_zip_network_feeds_fryer_supply_v_unbalance_and_fault_currents() {
        let base_fryer = test_fryer_208v_17kw();

        // Balanced 208Y/120 V service with realistic transformer + feeder impedance
        // and a 3-phase delta fryer + 3-phase constant-power hood/refrigeration load.
        let z_src = C64::new(0.005, 0.015);
        let z_feed = C64::new(0.030, 0.012);
        let z_neut = C64::new(0.040, 0.012);

        let balanced_spec = KitchenServiceSpec::service_208y_120(
            z_src,
            z_feed,
            z_neut,
            vec![
                KitchenElectricalLoad::from_fryer(
                    "fryer-1",
                    &base_fryer,
                    KitchenPhaseConnection::ThreePhaseDelta,
                    C64::new(0.015, 0.004),
                ),
                KitchenElectricalLoad::zip(
                    "combi-and-cold",
                    KitchenPhaseConnection::ThreePhaseDelta,
                    208.0,
                    36_000.0,
                    12_000.0,
                    [0.2, 0.2, 0.6],
                    [0.2, 0.2, 0.6],
                    C64::ZERO,
                ),
            ],
        );

        let balanced = with_cx(9_441, |cx| solve_kitchen_service(&balanced_spec, cx))
            .expect("balanced service solve");
        assert_eq!(balanced.basis, "ungraded");
        assert!(balanced.no_claim.contains("harmonics"));
        assert!(balanced.no_claim.contains("power quality"));
        assert!(balanced.kcl_max_abs_a < 1.0e-7);
        assert!(balanced.achieved_power_mismatch_va < 1.0e-7);

        // Balanced 3-phase loads produce zero unbalance and zero neutral shift.
        assert!(balanced.panel_unbalance.max_deviation_ratio < 1.0e-12);
        assert!(balanced.panel_unbalance.negative_sequence_ratio < 1.0e-12);
        assert!(balanced.panel_neutral_v.abs() < 1.0e-10);

        // Terminal voltage sags below 208 V under load, and FryerSpec::full_input_w()
        // at that terminal voltage matches fs-acnet's absorbed ZIP real power to < 1e-9.
        let fryer_term = balanced.appliance("fryer-1").expect("fryer-1 terminal");
        assert!(
            fryer_term.terminal_v_rms < 205.0 && fryer_term.terminal_v_rms > 180.0,
            "expected loaded sag below 205 V, got {}",
            fryer_term.terminal_v_rms
        );
        let sagged_fryer = balanced
            .fryer_spec_at_terminal("fryer-1", &base_fryer)
            .expect("fryer spec at terminal");
        assert_eq!(sagged_fryer.supply_v, fryer_term.terminal_v_rms);
        let power_rel_err =
            (sagged_fryer.full_input_w() - fryer_term.real_power_w).abs() / fryer_term.real_power_w;
        assert!(
            power_rel_err < 1.0e-9,
            "FryerSpec (V/Vr)^2 power {} vs acnet ZIP power {} (rel {power_rel_err})",
            sagged_fryer.full_input_w(),
            fryer_term.real_power_w
        );
        assert!(sagged_fryer.full_input_w() < base_fryer.full_input_w());

        // Voltage sag measurably slows real FryerVat preheat.
        let t_nominal = preheat_seconds(&base_fryer);
        let t_sagged = preheat_seconds(&sagged_fryer);
        assert!(
            t_sagged > t_nominal + 15.0,
            "expected sagged preheat {t_sagged}s > nominal {t_nominal}s + 15s"
        );

        // Analytic bolted fault checks at the kitchen subpanel.
        let i3_expected = analytical_three_phase_fault_a(208.0, z_src, z_feed);
        assert!(
            ((balanced.bolted_three_phase_fault_a - i3_expected) / i3_expected).abs() < 1.0e-9,
            "3-phase fault {} vs analytic {}",
            balanced.bolted_three_phase_fault_a,
            i3_expected
        );
        let ill_expected = HALF_SQRT_3 * i3_expected;
        assert!(
            ((balanced.bolted_line_to_line_fault_ab_a - ill_expected) / ill_expected).abs()
                < 1.0e-9,
            "L-L fault {} vs analytic {}",
            balanced.bolted_line_to_line_fault_ab_a,
            ill_expected
        );
        let z_ln_loop = z_src + z_feed + z_neut;
        let iln_expected = (208.0 / SQRT_3) / det::hypot(z_ln_loop.re, z_ln_loop.im);
        assert!(
            ((balanced.bolted_line_to_neutral_fault_an_a - iln_expected) / iln_expected).abs()
                < 1.0e-9,
            "L-N fault {} vs analytic {}",
            balanced.bolted_line_to_neutral_fault_an_a,
            iln_expected
        );

        // Stiffer upstream transformer (half source impedance) raises available fault current.
        let mut stiff_spec = balanced_spec.clone();
        stiff_spec.source_z_ohm = C64::new(0.5 * z_src.re, 0.5 * z_src.im);
        let stiff = with_cx(9_442, |cx| solve_kitchen_service(&stiff_spec, cx))
            .expect("stiff service solve");
        assert!(stiff.bolted_three_phase_fault_a > balanced.bolted_three_phase_fault_a);

        // Unbalanced single-phase L-L fryer (A-B) + L-N prep load (A-N) creates
        // nonzero panel voltage unbalance and neutral voltage rise.
        let unbalanced_spec = KitchenServiceSpec::service_208y_120(
            z_src,
            z_feed,
            z_neut,
            vec![
                KitchenElectricalLoad::from_fryer(
                    "fryer-ll",
                    &base_fryer,
                    KitchenPhaseConnection::LineToLine {
                        line_a: Phase::A,
                        line_b: Phase::B,
                    },
                    C64::new(0.015, 0.004),
                ),
                KitchenElectricalLoad::zip(
                    "counter-ln",
                    KitchenPhaseConnection::LineToNeutral { phase: Phase::A },
                    120.0,
                    3_600.0,
                    600.0,
                    [0.5, 0.0, 0.5],
                    [0.5, 0.0, 0.5],
                    C64::ZERO,
                ),
            ],
        );
        let unbalanced = with_cx(9_443, |cx| solve_kitchen_service(&unbalanced_spec, cx))
            .expect("unbalanced service solve");
        assert!(
            unbalanced.panel_unbalance.max_deviation_ratio > 0.005,
            "expected measurable max-deviation unbalance, got {}",
            unbalanced.panel_unbalance.max_deviation_ratio
        );
        assert!(
            unbalanced.panel_unbalance.negative_sequence_ratio > 0.005,
            "expected measurable negative-sequence unbalance, got {}",
            unbalanced.panel_unbalance.negative_sequence_ratio
        );
        assert!(
            unbalanced.panel_neutral_v.abs() > 0.5,
            "expected neutral voltage rise under L-N load, got {} V",
            unbalanced.panel_neutral_v.abs()
        );
        // Single-phase fryer still matches (V/Vr)^2 exactly at its solved L-L terminal voltage.
        let ll_term = unbalanced.appliance("fryer-ll").expect("fryer-ll");
        let ll_fryer = unbalanced
            .fryer_spec_at_terminal("fryer-ll", &base_fryer)
            .expect("fryer-ll spec");
        assert!(
            ((ll_fryer.full_input_w() - ll_term.real_power_w) / ll_term.real_power_w).abs()
                < 1.0e-9
        );
    }
}
