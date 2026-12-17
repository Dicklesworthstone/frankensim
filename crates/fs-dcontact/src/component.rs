//! A normal contact between two bodies as a Component of the composition
//! kernel (`fs-ports`): [`ContactInterface`].
//!
//! The interface holds one admitted one-point [`Obstacle`] on the unit
//! opening map `[-1]` (as fs-couple's modal impact owner admits it), and its
//! state is the closure `x` [m], the displacement of end `a` towards end
//! `b`: `x' = v_a - v_b`. The penetration is `x - gap`. The contact pushes
//! the ends apart with the reaction `R >= 0`: its effort is `R` at `a` and
//! `-R` at `b`, so the power it receives is `R (v_a - v_b)`.
//!
//! # A step
//!
//! The closure moves by `dt` times the mean closure rate the ends give, and
//! the reaction is the law's discrete gradient over that move: the
//! [`OpeningContactStep`] secant of the power-law potential
//! `w K / (alpha + 1) [x - gap]_+^(alpha + 1)` between the start and end
//! closures (its derivative where they coincide). Its work over the move is
//! the potential's change, so a lossless contact stores what the ends give
//! it.
//!
//! A law with Hunt–Crossley loss also exposes `heat`: it receives the
//! contact temperature [K] and returns the negative heat rate it generates
//! [W]. The existing [`crate::AffineContactStep`] evaluates the same
//! potential secant and the non-attractive dissipative reaction at the
//! represented closure rate `(x1 - x0) / dt`. Its separate loss increment
//! retains weak heat even when it rounds away in the total reaction.
//! Mechanical work becomes stored contact energy and exported heat; only
//! the reaction solve's remaining work defect is numerical loss.
//!
//! On the load line ([`LoadLine`]) the neighbours' mean flows fall
//! linearly with the efforts, so the end closure is
//! `x(R) = x0 + dt (released_a - released_b) - S R` with
//! `S = dt (c_aa - c_ab - c_ba + c_bb)`, and the reaction solves
//! `R = law(x0, x(R))`. The secant of a convex potential and the
//! nonnegative Hunt–Crossley factor are monotone in the end closure. With
//! nonnegative relative compliance, `R - law(x(R))` is increasing and has one root in
//! `[0, law(x(0))]`. That bracket is bisected exactly as fs-couple's modal
//! impact owner bisects it (`bracket_reaction`). A lossy contact may use
//! one spare iteration to refine an accepted midpoint by interpolation.
//! The returned reaction must have a residual within
//! `force_absolute_tolerance_n + force_relative_tolerance max(|R|, |law|)`.
//! The search refuses ([`DContactError::Reaction`]) when the iterations run
//! out, when the bisection runs out of representable midpoints first, or
//! when the bracket passes `maximum_force_n`. The penetration the step ends
//! with is refused above `maximum_penetration_m`.
//!
//! Beside a neighbour that tells the end of its flow
//! ([`fs_ports::component::EndOfStep::Told`], such as a modal structure that
//! publishes its ends), an end reads that flow on a signal input
//! ([`ContactInterface::reading_ends`]). The contact's law needs only the
//! mean closure rate, so the end flows are checked to be finite and are not
//! otherwise used. For the same reason an interface that reads no end input
//! reads mean flows only ([`LoadLine::reads_mean_flows_only`]): its ends are
//! joined to neighbours whatever their flows do at the step's end, ones that
//! keep the midpoint relation, tell their ends or do neither. One that reads
//! an end input answers `false`, and is joined as before.
//!
//! # Not covered
//!
//! - The loss coefficient is the fixed value owned by the obstacle. The
//!   heat-port temperature determines entropy generation, not the force
//!   law. Thermal expansion and temperature-dependent contact laws are not
//!   inferred. A lossy contact must connect its heat port to a thermal
//!   owner or an explicitly declared reservoir.
//! - One contact point on one closure. Distributed obstacles
//!   ([`crate::AffineContactStep`]) are not reached by this interface.
//! - No events: a step that enters or leaves contact is not shortened to the
//!   instant of touch. The secant spans the whole move, as the modal impact
//!   owner's does.
//!
//! # Snapshots
//!
//! The interface has the state codec of `fs_ports`' `Component`. Its state
//! is two words, the closure and the reaction, read back only if both are
//! finite and the potential at the closure is. Its identity is the
//! obstacle's own ([`Obstacle::identity_words`]: every field, the
//! provenance among them), every budget of the solve, and which ends read
//! an end input.

use core::num::NonZeroUsize;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::component::{Class, Component, LoadLine, PortRole, PortSpec, Proposal, Receipt};
use fs_ports::{PortKind, StableId};

use crate::{
    AffineContactResponse, AffineContactStep, DContactError, Obstacle, OpeningContactStep,
};

/// The budgets of one step's reaction search: the same fields and admission
/// as fs-couple's `ModalContactConfig`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactSolve {
    /// Bisection refinements, in `1..=128`. At most two bracket endpoint
    /// trials precede them.
    pub max_iterations: usize,
    /// Ceiling of the normal reaction [N]; it also bounds the bracket.
    pub maximum_force_n: f64,
    /// Ceiling of the penetration a step ends with [m].
    pub maximum_penetration_m: f64,
    /// Absolute tolerance of the reaction's residual [N].
    pub force_absolute_tolerance_n: f64,
    /// Relative tolerance of the reaction's residual, in `(0, 1)`, scaled by
    /// the larger of the trial reaction and the law's.
    pub force_relative_tolerance: f64,
}

impl ContactSolve {
    fn validate(&self) -> Result<(), DContactError> {
        if !(1..=128).contains(&self.max_iterations)
            || [
                self.maximum_force_n,
                self.maximum_penetration_m,
                self.force_absolute_tolerance_n,
                self.force_relative_tolerance,
            ]
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
            || self.force_relative_tolerance >= 1.0
        {
            return Err(DContactError::Parameter {
                what: "contact solve needs 1 to 128 iterations and positive finite force, penetration and residual budgets, the relative one below 1",
            });
        }
        Ok(())
    }

    /// Unfused, as fs-couple's `force_tolerance` rounds it.
    fn tolerance(&self, reaction: f64, expected: f64) -> f64 {
        self.force_absolute_tolerance_n
            + self.force_relative_tolerance * reaction.abs().max(expected.abs())
    }
}

/// The accepted state of a [`ContactInterface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactState {
    /// Closure [m]: the displacement of end `a` towards end `b`; the
    /// penetration is the closure less the obstacle's gap.
    pub closure_m: f64,
    /// The reaction of the step that led here [N]; zero at the start.
    pub reaction_n: f64,
}

impl ContactState {
    /// A contact at `closure_m` that has not yet taken a step.
    #[must_use]
    pub const fn at(closure_m: f64) -> Self {
        Self {
            closure_m,
            reaction_n: 0.0,
        }
    }
}

/// A normal power-law contact between two mechanical ends. See the module
/// documentation.
#[derive(Debug, Clone)]
pub struct ContactInterface {
    law: Obstacle,
    solve: ContactSolve,
    ports: Vec<PortSpec>,
    /// Per end (`a`, `b`): the port of its end input, if it reads one.
    ends: [Option<usize>; 2],
    /// Port index of the optional `reaction_n` signal output, if published.
    reaction_port: Option<usize>,
}

fn port_error(_: impl core::fmt::Debug) -> DContactError {
    DContactError::Parameter {
        what: "contact interface port specification",
    }
}

fn finite(value: f64, what: &'static str) -> Result<f64, DContactError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DContactError::Parameter { what })
    }
}

/// One trial of the reaction: the end closure, the law's reaction there,
/// the residual and its tolerance.
#[derive(Clone, Copy)]
struct Trial {
    reaction: f64,
    closure: f64,
    elastic: f64,
    dissipated_power: f64,
    residual: f64,
    tolerance: f64,
}

impl ContactInterface {
    /// A contact with the one-point `law` (opening map `[-1]`, a finite gap,
    /// a nonnegative weight, stiffness and internal loss, `alpha >= 1`,
    /// and a provenance) and the search budgets `solve`. A positive
    /// internal loss adds the scalar `heat` port after the two mechanical
    /// ports; zero loss retains the original two-port interface.
    ///
    /// # Errors
    /// [`DContactError::Shape`] for an obstacle that is not one point on the
    /// unit opening map; [`DContactError::Parameter`] for nonfinite or
    /// nonphysical coefficients, an empty provenance, or budgets
    /// [`ContactSolve`] does not admit.
    pub fn new(law: Obstacle, solve: ContactSolve) -> Result<Self, DContactError> {
        solve.validate()?;
        if law.n_points() != 1
            || law.collocation() != [-1.0]
            || law.gaps().len() != 1
            || law.weights().len() != 1
        {
            return Err(DContactError::Shape {
                what: "a contact interface holds one point on the unit opening map [-1]",
            });
        }
        // The secant's own admission: finite gap, weight, stiffness, alpha.
        OpeningContactStep::new(&law, 0.0)?;
        if law.provenance().trim().is_empty() {
            return Err(DContactError::Parameter {
                what: "a contact interface's law needs a provenance",
            });
        }
        let name = |id: &str| StableId::new(id).map_err(port_error);
        let mechanical = |id: &str| {
            PortSpec::power(
                name(id)?,
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                NonZeroUsize::MIN,
            )
            .map_err(port_error)
        };
        let mut ports = vec![mechanical("a")?, mechanical("b")?];
        if law.internal_loss() > 0.0 {
            ports.push(PortSpec::heat(name("heat")?, PortRole::EffortIn).map_err(port_error)?);
        }
        Ok(Self {
            law,
            solve,
            ports,
            ends: [None; 2],
            reaction_port: None,
        })
    }

    /// Publish the settled step reaction [N] on a scalar signal output
    /// `reaction_n`.
    ///
    /// The published value is `trial.reaction >= 0`, the exact force that the
    /// contact's own discrete momentum update applies to ends `a` (`+R`) and
    /// `b` (`-R`) over `dt_s`. Contacts built without this option keep their
    /// original ports and identity words bit for bit.
    ///
    /// # Errors
    /// [`DContactError::Parameter`] if `reaction_n` is already published.
    pub fn publishing_reaction(mut self) -> Result<Self, DContactError> {
        if self.reaction_port.is_some() {
            return Err(DContactError::Parameter {
                what: "contact interface reaction output: publish once",
            });
        }
        let id = StableId::new("reaction_n").map_err(port_error)?;
        self.reaction_port = Some(self.ports.len());
        self.ports.push(PortSpec::signal_out(id, NonZeroUsize::MIN));
        Ok(self)
    }

    /// The interface reading, at each end marked in `ends` (`a`, `b`), the
    /// flow its neighbours tell for the END of the step: a signal input
    /// `a.end` or `b.end` of width one, which [`LoadLine::line_ends`] names,
    /// so that the end joins a neighbour that answers
    /// [`fs_ports::component::EndOfStep::Told`]. The law does not use the
    /// end flows.
    ///
    /// # Errors
    /// No end marked, or end inputs already read.
    pub fn reading_ends(mut self, ends: [bool; 2]) -> Result<Self, DContactError> {
        if ends == [false; 2] || self.ends != [None; 2] {
            return Err(DContactError::Parameter {
                what: "contact interface end inputs: mark at least one end, once",
            });
        }
        for (end, id) in [(0, "a.end"), (1, "b.end")] {
            if ends[end] {
                let id = StableId::new(id).map_err(port_error)?;
                self.ends[end] = Some(self.ports.len());
                self.ports.push(PortSpec::signal_in(id, NonZeroUsize::MIN));
            }
        }
        Ok(self)
    }

    /// The admitted law.
    #[must_use]
    pub const fn law(&self) -> &Obstacle {
        &self.law
    }

    /// The search budgets.
    #[must_use]
    pub const fn solve(&self) -> ContactSolve {
        self.solve
    }

    /// How many ends read an end input.
    fn told(&self) -> usize {
        self.ends.iter().flatten().count()
    }

    /// The penetration at `closure_m` [m]: the closure less the gap, or zero
    /// when the ends are apart.
    #[must_use]
    pub fn penetration_m(&self, closure_m: f64) -> f64 {
        (closure_m - self.law.gaps()[0]).max(0.0)
    }

    /// The potential stored at `closure_m` [J],
    /// `w K / (alpha + 1) [x - gap]_+^(alpha + 1)`.
    fn potential_j(&self, closure_m: f64) -> f64 {
        let penetration = self.penetration_m(closure_m);
        if penetration <= 0.0 {
            return 0.0;
        }
        let beta = self.law.alpha() + 1.0;
        self.law.weights()[0] * self.law.stiffness() * det::pow(penetration, beta) / beta
    }

    /// Whether this is a state the interface holds: a finite reaction, and
    /// a closure that is finite with a finite potential, which is what its
    /// stored energy requires.
    fn holds(&self, state: &ContactState) -> bool {
        state.reaction_n.is_finite() && self.stored_energy_j(state).is_ok()
    }

    /// The bracket search of fs-couple's `bracket_reaction`, on
    /// `x(R) = free - slope R`.
    fn settle(
        &self,
        free: f64,
        slope: f64,
        law: impl Fn(f64) -> Result<AffineContactResponse, DContactError>,
        cx: &Cx<'_>,
    ) -> Result<Trial, DContactError> {
        let evaluate = |reaction: f64| -> Result<Trial, DContactError> {
            cx.checkpoint().map_err(|_| DContactError::Reaction {
                what: "cancelled",
                value: reaction,
                limit: 0.0,
            })?;
            // Unfused, as fs-couple's `solve_contact` rounds it.
            let closure = finite(free - slope * reaction, "contact trial closure")?;
            let response = law(closure)?;
            let expected = response.force;
            Ok(Trial {
                reaction,
                closure,
                elastic: response.elastic_force,
                dissipated_power: response.dissipated_power,
                residual: finite(reaction - expected, "contact trial residual")?,
                tolerance: finite(
                    self.solve.tolerance(reaction, expected),
                    "contact trial tolerance",
                )?,
            })
        };
        let at_zero = evaluate(0.0)?;
        if at_zero.residual == 0.0 {
            return Ok(at_zero);
        }
        // The secant and the nonnegative loss factor are monotone in the
        // closure, so the reaction at no reaction bounds the root.
        let at_hi = evaluate((-at_zero.residual).min(self.solve.maximum_force_n))?;
        if at_hi.residual.abs() <= at_hi.tolerance {
            return Ok(at_hi);
        }
        if at_hi.residual < 0.0 {
            return Err(DContactError::Reaction {
                what: "the reaction passes maximum_force_n",
                value: at_hi.reaction - at_hi.residual,
                limit: self.solve.maximum_force_n,
            });
        }
        let (mut lo, mut hi) = (at_zero, at_hi);
        let mut last = at_hi;
        for iteration in 1..=self.solve.max_iterations {
            let mid = f64::midpoint(lo.reaction, hi.reaction);
            let trial = evaluate(mid)?;
            if trial.residual.abs() <= trial.tolerance {
                // A bisection jump inside this tolerance can still stall a
                // coupled solve. For lossy laws try the zero of the chord
                // through the two bracketing residuals, then check the law
                // again. Keep the conservative modal path bit-identical.
                if self.law.internal_loss() > 0.0
                    && trial.residual != 0.0
                    && iteration < self.solve.max_iterations
                {
                    let other = if trial.residual < 0.0 { hi } else { lo };
                    let t = trial.residual / (trial.residual - other.residual);
                    let r = mid + t * (other.reaction - mid);
                    if r > mid.min(other.reaction) && r < mid.max(other.reaction) {
                        let refined = evaluate(r)?;
                        if refined.residual.abs() < trial.residual.abs()
                            && refined.residual.abs() <= refined.tolerance
                        {
                            return Ok(refined);
                        }
                    }
                }
                return Ok(trial);
            }
            // Exact on purpose, as in `bracket_reaction`: the midpoint has
            // rounded onto an end of the bracket.
            #[allow(clippy::float_cmp)]
            let exhausted = mid == lo.reaction || mid == hi.reaction;
            if exhausted {
                return Err(DContactError::Reaction {
                    what: "the bisection ran out of representable midpoints",
                    value: trial.residual,
                    limit: trial.tolerance,
                });
            }
            if trial.residual < 0.0 {
                lo = trial;
            } else {
                hi = trial;
            }
            last = trial;
        }
        Err(DContactError::Reaction {
            what: "the reaction did not settle within max_iterations",
            value: last.residual,
            limit: last.tolerance,
        })
    }
}

impl Component for ContactInterface {
    type State = ContactState;
    type Error = DContactError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Monotone1d
    }

    fn stored_energy_j(&self, state: &ContactState) -> Result<f64, DContactError> {
        finite(state.closure_m, "contact closure")?;
        finite(self.potential_j(state.closure_m), "contact potential")
    }

    fn propose(
        &self,
        old: &ContactState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut ContactState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, DContactError> {
        // The line's square matrix and one row per end input, all zero.
        let zero = [0.0; 8];
        let compliance = &zero[..2 * (2 + self.told())];
        self.propose_on_line(old, dt_s, inputs, compliance, new, outputs, cx)
    }

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-dcontact::component::ContactInterface",
        state_family: "contact-closure",
        schema_grammar: "closure_m f64 [m]; reaction_n f64 [N]",
        codec_grammar: "two u64 words: closure_m bits, reaction_n bits",
        codec_version: 1,
    });

    /// Refuses, writing nothing, for a state this interface does not hold:
    /// a closure or a reaction that is not finite, or a closure whose
    /// potential is not.
    fn encode_state(&self, state: &ContactState, words: &mut Vec<u64>) -> bool {
        if !self.holds(state) {
            return false;
        }
        words.extend([state.closure_m.to_bits(), state.reaction_n.to_bits()]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<ContactState> {
        let &[closure_m, reaction_n] = words else {
            return None;
        };
        let state = ContactState {
            closure_m: f64::from_bits(closure_m),
            reaction_n: f64::from_bits(reaction_n),
        };
        self.holds(&state).then_some(state)
    }

    /// The obstacle's own identity ([`Obstacle::identity_words`]), then
    /// every budget of the solve, then, per end, zero or one more than the
    /// port of its end input, followed by one more than the `reaction_n` port
    /// index only when [`Self::publishing_reaction`] is enabled. The ports are
    /// in a system's own description.
    fn identity_words(&self, words: &mut Vec<u64>) {
        let Self {
            law,
            solve,
            ports: _,
            ends,
            reaction_port,
        } = self;
        let ContactSolve {
            max_iterations,
            maximum_force_n,
            maximum_penetration_m,
            force_absolute_tolerance_n,
            force_relative_tolerance,
        } = *solve;
        law.identity_words(words);
        words.push(max_iterations as u64);
        words.extend(
            [
                maximum_force_n,
                maximum_penetration_m,
                force_absolute_tolerance_n,
                force_relative_tolerance,
            ]
            .map(f64::to_bits),
        );
        words.extend(ends.map(|at| at.map_or(0, |port| port as u64 + 1)));
        if let Some(port) = reaction_port {
            words.push(*port as u64 + 1);
        }
    }
}

impl LoadLine for ContactInterface {
    fn line_ports(&self) -> &[usize] {
        &[0, 1]
    }

    fn line_ends(&self) -> &[Option<usize>] {
        &self.ends
    }

    fn reads_mean_flows_only(&self) -> bool {
        self.told() == 0
    }

    fn propose_on_line(
        &self,
        old: &ContactState,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut ContactState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, DContactError> {
        let (&[flow_a, flow_b, ref auxiliary @ ..], &[c_aa, c_ab, c_ba, c_bb, ref end_rows @ ..]) =
            (inputs, compliance)
        else {
            return Err(DContactError::Shape {
                what: "contact interface inputs or line",
            });
        };
        let lossy = self.law.internal_loss() > 0.0;
        let publishes = self.reaction_port.is_some();
        if auxiliary.len() != self.told() + usize::from(lossy) || end_rows.len() != 2 * self.told()
        {
            return Err(DContactError::Shape {
                what: "contact interface end inputs or their rows",
            });
        }
        if outputs.len() != 2 + usize::from(lossy) + usize::from(publishes) {
            return Err(DContactError::Shape {
                what: "contact interface outputs",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(DContactError::Parameter {
                what: "contact step must be positive and finite",
            });
        }
        for &value in [flow_a, flow_b, c_aa, c_ab, c_ba, c_bb]
            .iter()
            .chain(auxiliary)
            .chain(end_rows)
        {
            finite(value, "contact interface inputs or line")?;
        }
        let kelvin = if lossy {
            let value = auxiliary[0];
            if value <= 0.0 {
                return Err(DContactError::Parameter {
                    what: "contact heat-port temperature must be positive and finite",
                });
            }
            value
        } else {
            1.0
        };
        let x0 = finite(old.closure_m, "contact closure")?;
        let step = OpeningContactStep::new(&self.law, -x0)?;
        let dissipative_step = if lossy {
            Some(AffineContactStep::new(&self.law, -x0, 1)?)
        } else {
            None
        };
        // The end closure at no reaction, and what a unit of reaction takes
        // from it: the efforts are R at a and -R at b.
        let free = finite(x0 + dt_s * (flow_a - flow_b), "contact free closure")?;
        let slope = finite(dt_s * ((c_aa - c_ab) - (c_ba - c_bb)), "contact line slope")?;
        if slope < 0.0 {
            return Err(DContactError::Parameter {
                what: "contact relative compliance must be nonnegative",
            });
        }
        let trial = self.settle(
            free,
            slope,
            |closure| {
                if let Some(dissipative) = &dissipative_step {
                    let rate = finite((closure - x0) / dt_s, "contact closure rate")?;
                    dissipative.response(-closure, -rate)
                } else {
                    // Keep the original conservative path's arithmetic.
                    let (elastic, _) = step.coefficients(-closure)?;
                    let force = elastic.max(0.0);
                    Ok(AffineContactResponse {
                        elastic_force: force,
                        force,
                        dissipated_power: 0.0,
                    })
                }
            },
            cx,
        )?;
        let penetration = self.penetration_m(trial.closure);
        if penetration > self.solve.maximum_penetration_m {
            return Err(DContactError::Reaction {
                what: "the penetration passes maximum_penetration_m",
                value: penetration,
                limit: self.solve.maximum_penetration_m,
            });
        }
        let moved = trial.closure - x0;
        // The secant's work over the move is the potential's change, with
        // no subtraction of nearly equal energies.
        let stored_change_j = finite(trial.elastic * moved, "contact stored change")?;
        let work_j = finite(trial.reaction * moved, "contact work")?;
        let dissipated_j = finite(dt_s * trial.dissipated_power, "contact dissipated heat")?;
        let entropy_generated_j_per_k =
            finite(dissipated_j / kelvin, "contact entropy generation")?;
        let numerical_loss_j = finite(
            work_j - stored_change_j - dissipated_j,
            "contact numerical loss",
        )?;
        let before_j = finite(self.potential_j(x0), "contact initial potential")?;
        let after_j = finite(self.potential_j(trial.closure), "contact final potential")?;
        // The ends' powers are each as large as their own velocities make
        // them; the kernel's sum of them is rounded at that size.
        let at_ends = flow_a.abs()
            + flow_b.abs()
            + trial.reaction.abs() * (c_aa.abs() + c_ab.abs() + c_ba.abs() + c_bb.abs());
        let scale = finite(
            dt_s * trial.reaction.abs() * at_ends + before_j + after_j + dissipated_j,
            "contact energy roundoff scale",
        )?;
        cx.checkpoint().map_err(|_| DContactError::Reaction {
            what: "cancelled",
            value: trial.reaction,
            limit: 0.0,
        })?;
        *new = ContactState {
            closure_m: trial.closure,
            reaction_n: trial.reaction,
        };
        outputs[0] = trial.reaction;
        outputs[1] = -trial.reaction;
        if lossy {
            outputs[2] = -trial.dissipated_power;
        }
        if publishes {
            outputs[2 + usize::from(lossy)] = trial.reaction;
        }
        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            // What the settled reaction does beyond the native law,
            // including the rounding of elastic work and exported heat.
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j: 64.0 * f64::EPSILON * scale + f64::MIN_POSITIVE,
            residual: trial.residual.abs(),
            tolerance: trial.tolerance,
        }))
    }
}
