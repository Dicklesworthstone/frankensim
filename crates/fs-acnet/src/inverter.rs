//! Inverters in the steady state (FE bead B-W2-PV.2).
//!
//! # Grid-forming
//! An inverter that carries an island holds the voltage of each of its lines
//! to the neutral, in magnitude and angle, whatever the lines carry. That is
//! an ideal source per line ([`GridFormingInverter::elements`]).
//!
//! It holds them only up to a current. The datasheet states one the inverter
//! carries for ever and usually larger ones for a time, as its surge or
//! motor-starting figure. [`solve_island`] solves the network at the held
//! voltage and compares the largest line current with the figure that lasts at
//! least as long as the demand ([`GridFormingInverter::limit`]). Beyond it the
//! answer is [`AcNetError::SourceCurrentLimitExceeded`] with the demand and the
//! limit, and no voltages: what the voltage falls to depends on the
//! inverter's controls, which no current limit tells. The current is never cut
//! to fit.
//!
//! # Grid-following
//! An inverter beside a source that sets the voltage delivers a stated power
//! until its current limit ([`ElementKind::CurrentLimitedSource`]).
//! [`GridFollowingInverter`] builds that element, with no more active power
//! than its DC side has, and [`GridFollowingInverter::state`] reads from a
//! solved network which of the two limits it.
//!
//! # The DC side
//! [`DcSupply`] is what the array or battery gives and the efficiency in
//! between, both the caller's.
//!
//! # Not covered
//! - Two grid-forming sources in one network: they share a load by their
//!   droop.
//! - The current into a fault, and how long either kind lasts there.
//! - Ride-through and anti-islanding, which are settings and not physics.
//! - A limit on the neutral current or on unbalance beside the line current.

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::regulator::RegulatedState;
use crate::shaft::{ShaftLoadControls, ShaftLoadReport, carry_with};
use crate::{
    AcNetError, Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec,
    NonlinearControls, solve, solve_nonlinear,
};

/// The most surge figures of one inverter.
pub const MAX_SURGE_FIGURES: usize = 16;
/// What [`solve_island`] does not say.
pub const ISLAND_NO_CLAIM: &str = "the steady state of the island with the inverter's line voltages at their set values; not a fault, not the voltage beyond the current limit, not a limit on unbalance or neutral current, and not how long a battery lasts";

/// How the lines of a grid-forming inverter lie to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InverterSystem {
    /// One line and the neutral.
    SinglePhase,
    /// Two lines in opposition about the neutral.
    SplitPhase,
    /// Three lines a third of a turn apart, b behind a.
    Wye,
}

impl InverterSystem {
    fn turns(self) -> &'static [C64] {
        static SPLIT: [C64; 2] = [C64::ONE, C64::new(-1.0, 0.0)];
        static WYE: [C64; 3] = [
            C64::ONE,
            C64::new(-0.5, -0.866_025_403_784_438_6),
            C64::new(-0.5, 0.866_025_403_784_438_6),
        ];
        match self {
            Self::SinglePhase => &SPLIT[..1],
            Self::SplitPhase => &SPLIT,
            Self::Wye => &WYE,
        }
    }
}

/// What the DC side has for the AC side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DcSupply {
    /// Power of the array or battery at its declared conditions, W.
    pub available_w: f64,
    /// Share of it that reaches the AC terminals, above 0 and at most 1.
    pub efficiency: f64,
}

impl DcSupply {
    fn ac_w(self) -> Option<f64> {
        let ac = self.available_w * self.efficiency;
        (self.efficiency <= 1.0 && self.efficiency > 0.0 && ac.is_finite() && ac > 0.0)
            .then_some(ac)
    }
}

/// A line current an inverter supports for a stated time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurgeFigure {
    /// A RMS in each line.
    pub current_a: f64,
    /// s.
    pub duration_s: f64,
}

/// An inverter that sets the voltage of an island.
#[derive(Debug, Clone, PartialEq)]
pub struct GridFormingInverter {
    /// Its id. Its elements are `{id}.1`, `{id}.2` and `{id}.3`.
    pub id: String,
    /// How its lines lie to each other.
    pub system: InverterSystem,
    /// Its line nodes, as many as `system` has.
    pub lines: Vec<String>,
    /// The neutral node.
    pub neutral: String,
    /// The voltage it holds from each line to the neutral, V RMS.
    pub line_to_neutral_v: f64,
    /// The line current it carries continuously, A RMS.
    pub continuous_a: f64,
    /// Its datasheet's larger currents for a time; empty when it has none.
    pub surge: Vec<SurgeFigure>,
    /// Its DC side; `None` puts no limit on the active power.
    pub dc: Option<DcSupply>,
}

/// The current limit that applies to a demand of some duration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurrentLimit {
    /// A RMS in each line.
    pub current_a: f64,
    /// How long the inverter supports it, s; `None` for ever.
    pub duration_s: Option<f64>,
}

/// What [`solve_island`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct IslandControls {
    /// How long the network's demand lasts, s; `None` for ever.
    pub duration_s: Option<f64>,
    /// The nonlinear steady state's controls; `None` solves a linear network
    /// directly.
    pub solve: Option<NonlinearControls>,
    /// Motors that state a power instead of a slip. Their `solve` is not
    /// used.
    pub shaft_loads: Option<ShaftLoadControls>,
}

/// What one line of an inverter gives.
#[derive(Debug, Clone, PartialEq)]
pub struct InverterLine {
    /// The line node.
    pub node: String,
    /// Current out of the inverter, A.
    pub current_a: C64,
    /// Power out of the inverter, VA.
    pub power_va: C64,
}

/// What [`solve_island`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct IslandSolution {
    /// Each line of the inverter.
    pub lines: Vec<InverterLine>,
    /// The largest line current, A.
    pub demand_a: f64,
    /// The limit it was compared with.
    pub limit: CurrentLimit,
    /// Active power out of the terminals, W.
    pub power_w: f64,
    /// What the DC side has at the terminals, W.
    pub available_w: Option<f64>,
    /// The motors that state a power, at their slips.
    pub shaft_loads: Option<ShaftLoadReport>,
    /// The steady state.
    pub steady_state: RegulatedState,
    /// [`ISLAND_NO_CLAIM`].
    pub no_claim: &'static str,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn bad(element: &str, reason: &'static str) -> AcNetError {
    AcNetError::BadInverter {
        element: element.to_string(),
        reason,
    }
}

fn dc_limit(id: &str, dc: Option<DcSupply>) -> Result<Option<f64>, AcNetError> {
    dc.map(|dc| {
        dc.ac_w().ok_or_else(|| {
            bad(
                id,
                "its DC side must have a finite, positive power and an efficiency above 0 and at most 1",
            )
        })
    })
    .transpose()
}

/// The voltage from `neg` to `pos` in a solved network, and the current out of
/// `pos` of the source `id` between them.
fn output(
    report: &NetworkReport,
    id: &str,
    pos: &str,
    neg: &str,
) -> Result<(C64, C64), AcNetError> {
    let node = |name: &str| {
        let found = report.node_voltages.iter().find(|n| n.node == name);
        found.map(|n| n.voltage)
    };
    let element = report.elements.iter().find(|e| e.id == id);
    match (node(pos), node(neg), element.map(|e| &e.currents)) {
        (Some(high), Some(low), Some(ElementCurrents::Computed(into))) => {
            Ok((high - low, -into[0]))
        }
        _ => Err(bad(
            id,
            "the network does not hold the element it was built into, or does not determine its current",
        )),
    }
}

impl GridFormingInverter {
    fn line_id(&self, index: usize) -> String {
        format!("{}.{}", self.id, index + 1)
    }

    fn emf(&self, turn: C64) -> C64 {
        C64::new(self.line_to_neutral_v, 0.0) * turn
    }

    /// The inverter as network elements, one ideal source per line.
    ///
    /// # Errors
    /// [`AcNetError::BadInverter`] for a value out of range.
    pub fn elements(&self) -> Result<Vec<Element>, AcNetError> {
        let turns = self.system.turns();
        if self.lines.len() != turns.len() {
            return Err(bad(
                &self.id,
                "it needs one line node for each of its lines",
            ));
        }
        if !positive(self.line_to_neutral_v) {
            return Err(bad(&self.id, "its voltage must be finite and positive"));
        }
        if !positive(self.continuous_a) {
            return Err(bad(
                &self.id,
                "its continuous current must be finite and positive",
            ));
        }
        if self.surge.len() > MAX_SURGE_FIGURES
            || !self.surge.iter().all(|s| {
                positive(s.duration_s) && s.current_a.is_finite() && s.current_a > self.continuous_a
            })
        {
            return Err(bad(
                &self.id,
                "it takes at most 16 surge figures, each a finite current above the continuous one for a finite, positive time",
            ));
        }
        dc_limit(&self.id, self.dc)?;
        Ok(turns
            .iter()
            .zip(&self.lines)
            .enumerate()
            .map(|(index, (turn, line))| Element {
                id: self.line_id(index),
                kind: ElementKind::IdealSource {
                    pos: line.clone(),
                    neg: self.neutral.clone(),
                    emf: self.emf(*turn),
                },
            })
            .collect())
    }

    /// The largest line current its datasheet supports for `duration_s`, or
    /// for ever.
    #[must_use]
    pub fn limit(&self, duration_s: Option<f64>) -> CurrentLimit {
        let mut limit = CurrentLimit {
            current_a: self.continuous_a,
            duration_s: None,
        };
        for figure in &self.surge {
            if duration_s.is_some_and(|d| d <= figure.duration_s)
                && figure.current_a > limit.current_a
            {
                limit = CurrentLimit {
                    current_a: figure.current_a,
                    duration_s: Some(figure.duration_s),
                };
            }
        }
        limit
    }

    /// Refuse a network without the inverter's own elements, or with another
    /// source that sets a voltage or a current.
    fn check_network(&self, spec: &NetworkSpec) -> Result<(), AcNetError> {
        let own = self.elements()?;
        if !own.iter().all(|e| spec.elements.contains(e)) {
            return Err(bad(
                &self.id,
                "the network does not hold the elements it was built into",
            ));
        }
        let other = spec.elements.iter().any(|e| {
            matches!(
                e.kind,
                ElementKind::IdealSource { .. }
                    | ElementKind::TheveninSource { .. }
                    | ElementKind::CurrentSource { .. }
            ) && !own.contains(e)
        });
        if other {
            return Err(bad(
                &self.id,
                "the network has another source of voltage or current; how two share a load is not modelled",
            ));
        }
        Ok(())
    }
}

/// Solve the island that `inverter` carries. `spec` holds its elements
/// ([`GridFormingInverter::elements`]) and may hold grid-following inverters,
/// but no other source.
///
/// # Errors
/// - [`AcNetError::SourceCurrentLimitExceeded`] when a line takes more than
///   the inverter supports for the demand's duration, and
///   [`AcNetError::SourcePowerExceeded`] when the lines together take more
///   active power than the DC side has: findings about the design, with no
///   voltages;
/// - [`AcNetError::BadInverter`] for a value out of range, or a network that
///   does not hold the inverter's elements or has another source;
/// - any error of [`crate::solve`], [`crate::solve_nonlinear`] or
///   [`crate::carry_shaft_loads`].
pub fn solve_island(
    spec: &NetworkSpec,
    inverter: &GridFormingInverter,
    controls: &IslandControls,
    cx: &Cx<'_>,
) -> Result<IslandSolution, AcNetError> {
    inverter.check_network(spec)?;
    if !controls.duration_s.is_none_or(positive) {
        return Err(bad(
            &inverter.id,
            "the demand's duration must be finite and positive",
        ));
    }
    let settle = |network: &NetworkSpec| -> Result<RegulatedState, AcNetError> {
        Ok(match &controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(network, c, cx)?),
            None => RegulatedState::Linear(solve(network, cx)?),
        })
    };
    let (steady_state, shaft_loads) = match &controls.shaft_loads {
        Some(loads) => {
            let report = carry_with(spec, loads, settle)?;
            (report.steady_state.clone(), Some(report))
        }
        None => (settle(spec)?, None),
    };
    let mut lines = Vec::with_capacity(inverter.lines.len());
    for (index, line) in inverter.lines.iter().enumerate() {
        let id = inverter.line_id(index);
        let (voltage, current) = output(steady_state.network(), &id, line, &inverter.neutral)?;
        lines.push(InverterLine {
            node: line.clone(),
            current_a: current,
            power_va: voltage * current.conj(),
        });
    }
    let demand_a = lines.iter().map(|l| l.current_a.abs()).fold(0.0, f64::max);
    let power_w: f64 = lines.iter().map(|l| l.power_va.re).sum();
    let limit = inverter.limit(controls.duration_s);
    if demand_a > limit.current_a {
        return Err(AcNetError::SourceCurrentLimitExceeded {
            element: inverter.id.clone(),
            demand_a,
            limit,
            duration_s: controls.duration_s,
        });
    }
    let available_w = dc_limit(&inverter.id, inverter.dc)?;
    if let Some(available_w) = available_w
        && power_w > available_w
    {
        return Err(AcNetError::SourcePowerExceeded {
            element: inverter.id.clone(),
            demand_w: power_w,
            available_w,
        });
    }
    Ok(IslandSolution {
        lines,
        demand_a,
        limit,
        power_w,
        available_w,
        shaft_loads,
        steady_state,
        no_claim: ISLAND_NO_CLAIM,
    })
}

/// An inverter that delivers a stated power beside a source that sets the
/// voltage.
#[derive(Debug, Clone, PartialEq)]
pub struct GridFollowingInverter {
    /// Its element's id.
    pub id: String,
    /// The terminal its current leaves from.
    pub pos: String,
    /// The return terminal.
    pub neg: String,
    /// The power it is set to deliver, `P + j Q`, VA. A negative `P` charges.
    pub setpoint_va: C64,
    /// Its current limit, A RMS.
    pub current_limit_a: f64,
    /// Its DC side; `None` puts no limit on the active power.
    pub dc: Option<DcSupply>,
}

/// What a grid-following inverter does in a solved network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollowingState {
    /// Voltage across its terminals, V.
    pub voltage_v: C64,
    /// Current out of `pos`, A.
    pub current_a: C64,
    /// Power it delivers, VA.
    pub power_va: C64,
    /// Whether the DC side holds its active power below the setpoint.
    pub dc_power_limited: bool,
    /// Whether its current is at the limit.
    pub current_limited: bool,
}

impl GridFollowingInverter {
    /// The power it would deliver without a current limit, VA, and whether the
    /// DC side cuts it.
    fn target(&self) -> Result<(C64, bool), AcNetError> {
        let set = self.setpoint_va;
        Ok(match dc_limit(&self.id, self.dc)? {
            Some(most) if set.re > most => (C64::new(most, set.im), true),
            _ => (set, false),
        })
    }

    /// The inverter as a network element.
    ///
    /// # Errors
    /// [`AcNetError::BadInverter`] for its DC side. The network's solve checks
    /// the other values ([`AcNetError::BadCurrentLimitedSource`]).
    pub fn element(&self) -> Result<Element, AcNetError> {
        Ok(Element {
            id: self.id.clone(),
            kind: ElementKind::CurrentLimitedSource {
                pos: self.pos.clone(),
                neg: self.neg.clone(),
                s_va: self.target()?.0,
                i_limit_a: self.current_limit_a,
            },
        })
    }

    /// What it does in `report`, a solution of a network that holds its
    /// element.
    ///
    /// # Errors
    /// [`AcNetError::BadInverter`] when `report` does not hold it.
    pub fn state(&self, report: &NetworkReport) -> Result<FollowingState, AcNetError> {
        let (target, dc_power_limited) = self.target()?;
        let (voltage_v, current_a) = output(report, &self.id, &self.pos, &self.neg)?;
        Ok(FollowingState {
            voltage_v,
            current_a,
            power_va: voltage_v * current_a.conj(),
            dc_power_limited,
            // The element's own rule, so that the two cannot disagree.
            current_limited: voltage_v.abs() * self.current_limit_a <= target.abs(),
        })
    }
}
