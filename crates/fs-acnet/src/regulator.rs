//! Step voltage regulators: the regulated two-port (FE §6.3.1;
//! B-W1-ACNET-10).
//!
//! A step regulator is an autotransformer whose ratio `a` changes in equal
//! steps. Between its source, load and common terminals it is
//!
//! ```text
//! V_load - V_common = a (V_source - V_common) - z I_out,   I_in = a I_out
//! ```
//!
//! with `a = 1 + tap ratio_per_step` and one series impedance `z` on the
//! load side. At a stated tap that is a linear, symmetric element
//! ([`StepRegulator`]), used as it stands by every solve and fault study.
//! `common` is the neutral of a wye connection, or the other phase of an open
//! or closed delta one.
//!
//! [`settle_regulators`] finds the taps. Its control holds the magnitude of
//! the relay's voltage `V_load - V_common - Z_c I_out` in a band about the
//! setpoint, where `Z_c` is the line-drop compensation. It solves the network,
//! moves the regulator farthest outside its band (in bandwidths; the first by
//! id on a tie) one tap toward the band, and solves again, until every
//! regulator is in its band or at the tap limit that stops it. One in its band
//! stays where it is, which is the hysteresis: when several taps lie in the
//! band, the one reached depends on the tap the search starts from, which is
//! the element's own.
//!
//! The rule depends on the taps alone, so a set of taps met twice repeats for
//! ever: a band narrower than the voltage of one tap does that. It is refused
//! as [`RegulatorCause::Hunting`], never reported as either tap.
//!
//! No-claim boundary: time delays, and so the order in which real regulators
//! in series act, are not modelled; nor are reverse-power modes, the variation
//! of `z` with the tap, or saturation.

use std::collections::BTreeSet;

use fs_exec::Cx;
use fs_math::c64::C64;

use crate::{
    AcNetError, ElementCurrents, ElementKind, NetworkReport, NetworkSpec, NonlinearControls,
    NonlinearReport, solve, solve_nonlinear,
};

/// The most tap changes a request may allow.
pub const MAX_TAP_CHANGES: usize = 10_000;

/// What [`settle_regulators`] does not claim.
pub const REGULATION_NO_CLAIM: &str = "the taps the control reaches from the declared ones, moving the regulator farthest outside its band first; other taps inside the band also hold; no time delay, sequence of operation, reverse-power mode or dynamic stability is assessed";

/// A step voltage regulator at a stated tap.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRegulator {
    /// Source terminal.
    pub source: String,
    /// Load terminal, the regulated side.
    pub load: String,
    /// Common terminal.
    pub common: String,
    /// The change of the ratio from one tap to the next (0.00625 for the
    /// usual 5/8 %), positive.
    pub ratio_per_step: f64,
    /// The tap: 0 is neutral, positive raises the load voltage.
    pub tap: i32,
    /// Series impedance on the load side, in ohms; not zero, and with no
    /// negative part.
    pub z_ohm: C64,
}

impl StepRegulator {
    /// The ratio of the load to the source voltage at no load.
    #[must_use]
    pub fn ratio(&self) -> f64 {
        1.0 + f64::from(self.tap) * self.ratio_per_step
    }

    /// Terminals in the order `[source, load, common]`.
    #[must_use]
    pub fn terminals(&self) -> [&str; 3] {
        [&self.source, &self.load, &self.common]
    }

    fn check(&self, id: &str) -> Result<(), AcNetError> {
        let bad = |reason| {
            Err(AcNetError::BadStepRegulator {
                element: id.to_string(),
                reason,
            })
        };
        let [s, l, c] = self.terminals();
        if s == l || l == c || s == c {
            return bad("needs three different nodes");
        }
        if !(self.ratio_per_step.is_finite() && self.ratio_per_step > 0.0) {
            return bad("ratio_per_step must be finite and positive");
        }
        if !(self.ratio().is_finite() && self.ratio() > 0.0) {
            return bad("the ratio 1 + tap ratio_per_step must be positive");
        }
        let z = self.z_ohm;
        if !(z.re.is_finite() && z.im.is_finite() && z.re >= 0.0 && z.im >= 0.0 && z.abs() > 0.0) {
            return bad("z_ohm must be finite and not zero, with no negative part");
        }
        Ok(())
    }

    /// The `3 x 3` row-major admittance over [`StepRegulator::terminals`]:
    /// `y u u^T` with `u = [-a, 1, a - 1]`, exactly symmetric.
    pub(crate) fn terminal_admittance(&self, id: &str) -> Result<Vec<C64>, AcNetError> {
        self.check(id)?;
        let (a, y) = (self.ratio(), self.z_ohm.recip());
        let u = [-a, 1.0, a - 1.0];
        Ok((0..9).map(|k| y.scale(u[k / 3] * u[k % 3])).collect())
    }
}

/// The control of one [`StepRegulator`]. Every field is the caller's.
#[derive(Debug, Clone, PartialEq)]
pub struct RegulatorControl {
    /// The [`ElementKind::StepRegulator`] it moves.
    pub element: String,
    /// The lowest tap.
    pub tap_min: i32,
    /// The highest tap.
    pub tap_max: i32,
    /// The centre of the relay's band, in volts between load and common.
    pub setpoint_v: f64,
    /// The width of the whole band, in volts.
    pub bandwidth_v: f64,
    /// Line-drop compensation `R + jX`, in ohms of the regulated circuit;
    /// zero for none.
    pub line_drop_ohm: C64,
}

/// The controls of [`settle_regulators`].
#[derive(Debug, Clone, PartialEq)]
pub struct RegulationControls {
    /// The regulators that move. Any other keeps its stated tap.
    pub regulators: Vec<RegulatorControl>,
    /// The most tap changes, `1..=MAX_TAP_CHANGES`.
    pub max_tap_changes: usize,
    /// The nonlinear steady state's controls; `None` solves a linear network
    /// directly.
    pub solve: Option<NonlinearControls>,
}

/// Where a settled tap lies in its range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapPosition {
    /// Between its limits.
    Within,
    /// At its lowest tap.
    AtMinimum,
    /// At its highest tap.
    AtMaximum,
}

/// A settled regulator.
#[derive(Debug, Clone, PartialEq)]
pub struct RegulatorState {
    /// The element.
    pub element: String,
    /// The tap it started from.
    pub tap_start: i32,
    /// Its tap.
    pub tap: i32,
    /// Its ratio there.
    pub ratio: f64,
    /// Whether that tap is a limit.
    pub position: TapPosition,
    /// The magnitude of the relay's compensated voltage, in volts.
    pub relay_v: f64,
    /// The magnitude of the voltage between load and common, in volts.
    pub regulated_v: f64,
    /// Whether the relay's voltage is in its band. When it is not, the limit
    /// in `position` is what stops it.
    pub in_band: bool,
}

/// The steady state at the settled taps.
#[derive(Debug, Clone, PartialEq)]
pub enum RegulatedState {
    /// Of a linear network.
    Linear(NetworkReport),
    /// By the nonlinear steady state.
    Nonlinear(NonlinearReport),
}

impl RegulatedState {
    /// The network's voltages and currents.
    #[must_use]
    pub fn network(&self) -> &NetworkReport {
        match self {
            Self::Linear(r) => r,
            Self::Nonlinear(r) => &r.network,
        }
    }
}

/// What [`settle_regulators`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct RegulationReport {
    /// Each controlled regulator, in sorted id order.
    pub regulators: Vec<RegulatorState>,
    /// Tap changes made.
    pub tap_changes: usize,
    /// The declared network at the settled taps, which any later study takes
    /// as frozen.
    pub network: NetworkSpec,
    /// Its steady state.
    pub steady_state: RegulatedState,
    /// [`REGULATION_NO_CLAIM`].
    pub no_claim: &'static str,
}

/// The taps one regulator moves between.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TapRange {
    /// The element.
    pub element: String,
    /// The lowest tap of the repeating sequence.
    pub low: i32,
    /// The highest.
    pub high: i32,
}

/// Why the taps did not settle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegulatorCause {
    /// The taps return to a set they left: each regulator that moves in the
    /// repeating sequence.
    Hunting(Vec<TapRange>),
    /// The stated number of tap changes ran out.
    TapChangeLimit(usize),
}

/// One controlled regulator during the search.
pub(crate) struct Unit<'a> {
    pub(crate) control: &'a RegulatorControl,
    /// Its place in the network's elements.
    pub(crate) index: usize,
    pub(crate) tap_start: i32,
}

/// What its relay reads.
pub(crate) struct Reading {
    pub(crate) relay_v: f64,
    regulated_v: f64,
}

impl Unit<'_> {
    /// How far outside its band `relay_v` is, in bandwidths: negative below
    /// it, positive above, zero inside.
    fn deviation(&self, relay_v: f64) -> f64 {
        let half = 0.5 * self.control.bandwidth_v;
        let off = relay_v - self.control.setpoint_v;
        if off < -half {
            (off + half) / self.control.bandwidth_v
        } else if off > half {
            (off - half) / self.control.bandwidth_v
        } else {
            0.0
        }
    }

    pub(crate) fn read(
        &self,
        spec: &NetworkSpec,
        report: &NetworkReport,
    ) -> Result<Reading, AcNetError> {
        let e = &spec.elements[self.index];
        let ElementKind::StepRegulator(r) = &e.kind else {
            return Err(AcNetError::NonFiniteSolution);
        };
        let voltage = |node: &str| {
            report
                .node_voltages
                .iter()
                .find(|v| v.node == node)
                .map(|v| v.voltage)
        };
        let into_load =
            report
                .elements
                .iter()
                .find(|o| o.id == e.id)
                .and_then(|o| match &o.currents {
                    ElementCurrents::Computed(i) => i.get(1).copied(),
                    ElementCurrents::Indeterminate(_) => None,
                });
        let (Some(load), Some(common), Some(into_load)) =
            (voltage(&r.load), voltage(&r.common), into_load)
        else {
            return Err(AcNetError::NonFiniteSolution);
        };
        let across = load - common;
        // The current out of the load terminal is minus the one into it.
        let relay = across + self.control.line_drop_ohm * into_load;
        Ok(Reading {
            relay_v: relay.abs(),
            regulated_v: across.abs(),
        })
    }
}

fn units<'a>(
    spec: &NetworkSpec,
    controls: &'a RegulationControls,
) -> Result<Vec<Unit<'a>>, AcNetError> {
    let mut units = Vec::with_capacity(controls.regulators.len());
    let mut seen = BTreeSet::new();
    for c in &controls.regulators {
        let bad = |reason| {
            Err(AcNetError::BadRegulatorControl {
                element: c.element.clone(),
                reason,
            })
        };
        if !seen.insert(c.element.as_str()) {
            return bad("has two controls");
        }
        let found = spec
            .elements
            .iter()
            .enumerate()
            .find_map(|(i, e)| match &e.kind {
                ElementKind::StepRegulator(r) if e.id == c.element => Some((i, r.tap)),
                _ => None,
            });
        let Some((index, tap)) = found else {
            return bad("names no step_regulator of the network");
        };
        if c.tap_min > c.tap_max {
            return bad("tap_min is above tap_max");
        }
        if !(c.tap_min..=c.tap_max).contains(&tap) {
            return bad("the element's tap is outside tap_min and tap_max");
        }
        if !(c.setpoint_v.is_finite() && c.setpoint_v > 0.0) {
            return bad("setpoint_v must be finite and positive");
        }
        if !(c.bandwidth_v.is_finite() && c.bandwidth_v > 0.0) {
            return bad("bandwidth_v must be finite and positive");
        }
        if !(c.line_drop_ohm.re.is_finite() && c.line_drop_ohm.im.is_finite()) {
            return bad("line_drop_ohm must be finite");
        }
        units.push(Unit {
            control: c,
            index,
            tap_start: tap,
        });
    }
    units.sort_by(|a, b| a.control.element.cmp(&b.control.element));
    Ok(units)
}

/// The regulators that move from the first visit of the last set of taps on.
fn hunting(units: &[Unit<'_>], path: &[Vec<i32>], back_to: usize) -> RegulatorCause {
    let cycle = &path[back_to..];
    let moves = units.iter().enumerate().filter_map(|(k, u)| {
        let low = cycle.iter().map(|t| t[k]).min()?;
        let high = cycle.iter().map(|t| t[k]).max()?;
        (low != high).then(|| TapRange {
            element: u.control.element.clone(),
            low,
            high,
        })
    });
    RegulatorCause::Hunting(moves.collect())
}

/// Settle the taps of `spec`'s controlled regulators, from the taps it states
/// (module docs).
///
/// # Errors
/// - [`AcNetError::BadRegulatorControl`] for a control that names no step
///   regulator, or one twice, or whose values are out of range; and
///   [`AcNetError::BadTapChangeLimit`] for `max_tap_changes`;
/// - [`AcNetError::RegulatorNonConvergence`] when the taps repeat or the tap
///   changes run out;
/// - any error of [`crate::solve`] or [`crate::solve_nonlinear`] at any set of
///   taps on the way;
/// - [`AcNetError::Cancelled`], polled in every solve.
pub fn settle_regulators(
    spec: &NetworkSpec,
    controls: &RegulationControls,
    cx: &Cx<'_>,
) -> Result<RegulationReport, AcNetError> {
    if !(1..=MAX_TAP_CHANGES).contains(&controls.max_tap_changes) {
        return Err(AcNetError::BadTapChangeLimit {
            max_tap_changes: controls.max_tap_changes,
        });
    }
    let units = units(spec, controls)?;
    let mut network = spec.clone();
    let mut path: Vec<Vec<i32>> = vec![units.iter().map(|u| u.tap_start).collect()];
    loop {
        let steady_state = match &controls.solve {
            Some(c) => RegulatedState::Nonlinear(solve_nonlinear(&network, c, cx)?),
            None => RegulatedState::Linear(solve(&network, cx)?),
        };
        let readings = units
            .iter()
            .map(|u| u.read(&network, steady_state.network()))
            .collect::<Result<Vec<_>, _>>()?;
        let at = &path[path.len() - 1];
        let mut chosen: Option<(usize, f64)> = None;
        for (k, (u, r)) in units.iter().zip(&readings).enumerate() {
            let off = u.deviation(r.relay_v);
            let free = if off < 0.0 {
                at[k] < u.control.tap_max
            } else {
                off > 0.0 && at[k] > u.control.tap_min
            };
            if free && chosen.is_none_or(|(_, most)| off.abs() > most.abs()) {
                chosen = Some((k, off));
            }
        }
        let Some((k, off)) = chosen else {
            return Ok(finish(&units, &readings, &path, network, steady_state));
        };
        if path.len() > controls.max_tap_changes {
            return Err(AcNetError::RegulatorNonConvergence {
                cause: RegulatorCause::TapChangeLimit(controls.max_tap_changes),
            });
        }
        let mut next = at.clone();
        next[k] += if off < 0.0 { 1 } else { -1 };
        if let ElementKind::StepRegulator(r) = &mut network.elements[units[k].index].kind {
            r.tap = next[k];
        }
        let visited = path.iter().position(|t| *t == next);
        path.push(next);
        if let Some(back_to) = visited {
            return Err(AcNetError::RegulatorNonConvergence {
                cause: hunting(&units, &path, back_to),
            });
        }
    }
}

fn finish(
    units: &[Unit<'_>],
    readings: &[Reading],
    path: &[Vec<i32>],
    network: NetworkSpec,
    steady_state: RegulatedState,
) -> RegulationReport {
    let at = &path[path.len() - 1];
    let regulators = units
        .iter()
        .zip(readings)
        .zip(at)
        .map(|((u, r), &tap)| RegulatorState {
            element: u.control.element.clone(),
            tap_start: u.tap_start,
            tap,
            ratio: match &network.elements[u.index].kind {
                ElementKind::StepRegulator(r) => r.ratio(),
                _ => 1.0,
            },
            position: if tap == u.control.tap_max {
                TapPosition::AtMaximum
            } else if tap == u.control.tap_min {
                TapPosition::AtMinimum
            } else {
                TapPosition::Within
            },
            relay_v: r.relay_v,
            regulated_v: r.regulated_v,
            in_band: u.deviation(r.relay_v) == 0.0,
        })
        .collect();
    RegulationReport {
        regulators,
        tap_changes: path.len() - 1,
        network,
        steady_state,
        no_claim: REGULATION_NO_CLAIM,
    }
}
