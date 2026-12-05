//! Type erasure: components of different types in one system.
//!
//! The system stores each component behind [`Node`] and each state as
//! `Box<dyn Any>`. The typed wrapper downcasts on every call; the slots are
//! created from the component's own state type, so a failed downcast means the
//! kernel itself is wrong and is reported as [`OwnerError::state_type`], never
//! as a panic.

use core::any::Any;
use core::fmt;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ports::component::{
    Class, Component, EndOfStep, GuardDirection, HeatImpulseReceipt, LoadLine, PortSpec,
    PortTangent, Proposal, Receipt, ResetReceipt, StageResidual,
};
use fs_qty::Dims;

/// A value that is both printable and recoverable by its concrete type.
trait DebugAny: Any + fmt::Debug {
    fn as_any(&self) -> &dyn Any;
}

impl<T: Any + fmt::Debug> DebugAny for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Thread-safe counterpart of [`DebugAny`] for parallel wave execution.
trait SyncDebugAny: Any + fmt::Debug + Send + Sync {
    fn into_debug_any(self: Box<Self>) -> Box<dyn DebugAny>;
}

impl<T: Any + fmt::Debug + Send + Sync> SyncDebugAny for T {
    fn into_debug_any(self: Box<Self>) -> Box<dyn DebugAny> {
        self
    }
}

/// Thread-safe erased component error returned across worker threads; converts
/// losslessly into [`OwnerError`] so [`OwnerError::downcast_ref`] keeps working.
pub(crate) struct SyncOwnerError(Box<dyn SyncDebugAny>);

impl SyncOwnerError {
    pub(crate) fn new<E: fmt::Debug + Send + Sync + 'static>(error: E) -> Self {
        Self(Box::new(error))
    }

    pub(crate) fn state_type() -> Self {
        Self(Box::new(StateTypeMismatch))
    }

    pub(crate) fn tangent_not_offered() -> Self {
        Self(Box::new(TangentNotOffered))
    }

    pub(crate) fn into_owner_error(self) -> OwnerError {
        OwnerError(self.0.into_debug_any())
    }
}

impl From<SyncOwnerError> for OwnerError {
    fn from(value: SyncOwnerError) -> Self {
        value.into_owner_error()
    }
}

/// A component's own refusal, carried unchanged.
///
/// [`OwnerError::downcast_ref`] recovers the owner's error type.
pub struct OwnerError(Box<dyn DebugAny>);

/// Marker error for a state slot that does not hold the component's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateTypeMismatch;

/// Marker error for a tangent asked of a component that offers none. The
/// driver checks before it asks, so this means the kernel itself is wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TangentNotOffered;

/// Marker error for a load line asked of a component that was not added on
/// one. The driver checks before it asks, so this means the kernel itself
/// is wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineNotOffered;

/// Marker error for a stage residual asked of a component that does not offer
/// [`StageResidual`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageResidualNotOffered;

impl OwnerError {
    fn new<E: fmt::Debug + 'static>(error: E) -> Self {
        Self(Box::new(error))
    }

    fn state_type() -> Self {
        Self(Box::new(StateTypeMismatch))
    }

    fn tangent_not_offered() -> Self {
        Self(Box::new(TangentNotOffered))
    }

    fn line_not_offered() -> Self {
        Self(Box::new(LineNotOffered))
    }

    fn stage_residual_not_offered() -> Self {
        Self(Box::new(StageResidualNotOffered))
    }

    /// The owner's error, if it is of type `E`.
    #[must_use]
    pub fn downcast_ref<E: 'static>(&self) -> Option<&E> {
        // Deref first: calling `as_any` on the box would select the blanket
        // impl for the box itself and the downcast would never match.
        (*self.0).as_any().downcast_ref::<E>()
    }
}

impl fmt::Debug for OwnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}

/// Allocation-free outcome of a finite-difference proposal probe where the
/// caller only inspects whether the component took the step, asked to shorten,
/// or refused (discarding the concrete error value).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProbeStep {
    Step,
    Shorten,
    Refused,
}

/// Object-safe view of a component.
pub(crate) trait Node {
    fn ports(&self) -> &[PortSpec];
    fn state_dimensions(&self) -> Option<Dims>;
    fn class(&self) -> Class;
    fn end_of_step(&self, port: usize) -> EndOfStep;
    fn output_input_mask(&self, output_port: usize) -> u64;
    fn output_nonlinear_mask(&self, output_port: usize) -> u64;
    fn has_tangent(&self) -> bool;
    fn clone_state(&self, state: &dyn Any) -> Result<Box<dyn Any>, OwnerError>;
    /// The charter of the component's state codec, if it declares one.
    fn state_charter(&self) -> Option<StateIdentityCharterV2>;
    /// `Ok(false)` if the component has no codec; it then wrote nothing.
    fn encode_state(&self, state: &dyn Any, words: &mut Vec<u64>) -> Result<bool, OwnerError>;
    fn decode_state(&self, words: &[u64]) -> Option<Box<dyn Any>>;
    fn identity_words(&self, words: &mut Vec<u64>);
    fn stored_energy_j(&self, state: &dyn Any) -> Result<f64, OwnerError>;
    fn stored_mass_kg(&self, state: &dyn Any) -> Result<Option<f64>, OwnerError>;
    fn stored_entropy_j_per_k(&self, state: &dyn Any) -> Result<Option<f64>, OwnerError>;
    /// Measure candidate stored energy and `(old, new)` stored entropy in one
    /// erased dispatch (sharing the concrete `C::State` downcasts).
    fn audit_measures(
        &self,
        old: &dyn Any,
        new: &dyn Any,
    ) -> Result<(f64, Option<f64>, Option<f64>), OwnerError>;
    fn stored_carried_quantity(
        &self,
        state: &dyn Any,
        carried: usize,
    ) -> Result<Option<f64>, OwnerError>;
    fn limit_dt_s(&self, state: &dyn Any, proposed_s: f64) -> Result<f64, OwnerError>;
    fn next_event_s(&self, state: &dyn Any) -> Option<f64>;
    /// Evaluate `limit_dt_s` and `next_event_s` in one erased dispatch.
    fn negotiate_step(
        &self,
        state: &dyn Any,
        proposed_s: f64,
    ) -> Result<(f64, Option<f64>), OwnerError>;
    fn guard_count(&self) -> usize;
    fn guard_direction(&self, index: usize) -> GuardDirection;
    fn eval_guards(&self, state: &dyn Any, out: &mut [f64]) -> Result<(), OwnerError>;
    fn apply_reset(
        &self,
        old: &dyn Any,
        inputs: &[f64],
        triggered: &[usize],
        new: &mut dyn Any,
        cx: &Cx<'_>,
    ) -> Result<ResetReceipt, OwnerError>;
    fn receive_heat_impulse(
        &self,
        old: &dyn Any,
        port: usize,
        heat_j: f64,
        new: &mut dyn Any,
        cx: &Cx<'_>,
    ) -> Result<Option<HeatImpulseReceipt>, OwnerError>;
    fn propose(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        new: &mut dyn Any,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, OwnerError>;
    /// Same as [`Node::propose`] for probe-only callers that discard refusal
    /// payloads, avoiding heap-boxing [`OwnerError`].
    fn propose_probe(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        new: &mut dyn Any,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> ProbeStep;
    fn admit(&self, old: &dyn Any, new: &dyn Any, receipt: &Receipt) -> Result<(), OwnerError>;
    /// Only called when [`Node::has_tangent`] is true.
    fn jvp(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerError>;
    /// Adjoint (vector-Jacobian product) of the port map; only called when
    /// [`Node::has_tangent`] is true.
    fn vjp(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _bar_outputs: &[f64],
        _bar_inputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::tangent_not_offered())
    }
    /// The ports of its load line, for a component added on one.
    fn line_ports(&self) -> Option<&[usize]> {
        None
    }
    /// The end inputs of its load line's ports, for a component added on
    /// one that names any.
    fn line_ends(&self) -> &[Option<usize>] {
        &[]
    }
    /// Whether its load line reads its ports' flows only through their
    /// means, for a component added on one.
    fn reads_mean_flows_only(&self) -> bool {
        false
    }
    /// Only called when [`Node::line_ports`] is `Some`.
    #[allow(clippy::too_many_arguments)]
    fn propose_on_line(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _compliance: &[f64],
        _new: &mut dyn Any,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<Proposal, OwnerError> {
        Err(OwnerError::line_not_offered())
    }
    /// Same as [`Node::propose_on_line`] for probe-only callers that discard
    /// refusal payloads, avoiding heap-boxing [`OwnerError`].
    #[allow(clippy::too_many_arguments)]
    fn propose_on_line_probe(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _compliance: &[f64],
        _new: &mut dyn Any,
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> ProbeStep {
        ProbeStep::Refused
    }
    /// Whether this component offers the [`StageResidual`] monolithic tier.
    fn has_stage_residual(&self) -> bool {
        false
    }
    /// Number of internal stage unknowns `z` (`0` unless [`Self::has_stage_residual`]).
    fn stage_unknowns(&self) -> usize {
        0
    }
    /// Initial guess `z` for monolithic stage solve.
    fn stage_initial_guess(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &mut [f64],
    ) -> Result<(), OwnerError> {
        Err(OwnerError::stage_residual_not_offered())
    }
    /// Evaluate stage residual `r(z)` and port outputs implied by `z`.
    #[allow(clippy::too_many_arguments)]
    fn stage_residual(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _r: &mut [f64],
        _outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::stage_residual_not_offered())
    }
    /// Directional derivative of stage residual and outputs along `dz` at `z`.
    #[allow(clippy::too_many_arguments)]
    fn stage_jvp_z(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _dz: &[f64],
        _dr: &mut [f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::stage_residual_not_offered())
    }
    /// Build candidate state and receipt from converged monolithic unknowns `z`.
    fn stage_accept(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _z: &[f64],
        _new: &mut dyn Any,
        _cx: &Cx<'_>,
    ) -> Result<Receipt, OwnerError> {
        Err(OwnerError::stage_residual_not_offered())
    }
}

fn state_of<S: 'static>(state: &dyn Any) -> Result<&S, OwnerError> {
    state.downcast_ref::<S>().ok_or_else(OwnerError::state_type)
}

/// A component offering only the mandatory tier.
pub(crate) struct Plain<C>(pub(crate) C);

/// A component that also offers [`PortTangent`].
pub(crate) struct Tangent<C>(pub(crate) C);

/// A component stepped on its [`LoadLine`].
pub(crate) struct OnLine<C>(pub(crate) C);

/// A component that offers [`StageResidual`].
pub(crate) struct Stage<C>(pub(crate) C);

/// A component that offers both [`PortTangent`] and [`StageResidual`].
pub(crate) struct TangentStage<C>(pub(crate) C);

macro_rules! mandatory_tier {
    () => {
        fn ports(&self) -> &[PortSpec] {
            self.0.ports()
        }

        fn state_dimensions(&self) -> Option<Dims> {
            self.0.state_dimensions()
        }

        fn class(&self) -> Class {
            self.0.class()
        }

        fn end_of_step(&self, port: usize) -> EndOfStep {
            self.0.end_of_step(port)
        }

        fn output_input_mask(&self, output_port: usize) -> u64 {
            self.0.output_input_mask(output_port)
        }

        fn output_nonlinear_mask(&self, output_port: usize) -> u64 {
            self.0.output_nonlinear_mask(output_port)
        }

        fn clone_state(&self, state: &dyn Any) -> Result<Box<dyn Any>, OwnerError> {
            Ok(Box::new(state_of::<C::State>(state)?.clone()))
        }

        fn state_charter(&self) -> Option<StateIdentityCharterV2> {
            C::STATE_CHARTER
        }

        fn encode_state(&self, state: &dyn Any, words: &mut Vec<u64>) -> Result<bool, OwnerError> {
            Ok(self.0.encode_state(state_of::<C::State>(state)?, words))
        }

        fn decode_state(&self, words: &[u64]) -> Option<Box<dyn Any>> {
            self.0
                .decode_state(words)
                .map(|state| Box::new(state) as Box<dyn Any>)
        }

        fn identity_words(&self, words: &mut Vec<u64>) {
            self.0.identity_words(words);
        }

        fn stored_energy_j(&self, state: &dyn Any) -> Result<f64, OwnerError> {
            self.0
                .stored_energy_j(state_of::<C::State>(state)?)
                .map_err(OwnerError::new)
        }

        fn stored_mass_kg(&self, state: &dyn Any) -> Result<Option<f64>, OwnerError> {
            self.0
                .stored_mass_kg(state_of::<C::State>(state)?)
                .map_err(OwnerError::new)
        }

        fn stored_entropy_j_per_k(&self, state: &dyn Any) -> Result<Option<f64>, OwnerError> {
            self.0
                .stored_entropy_j_per_k(state_of::<C::State>(state)?)
                .map_err(OwnerError::new)
        }

        fn audit_measures(
            &self,
            old: &dyn Any,
            new: &dyn Any,
        ) -> Result<(f64, Option<f64>, Option<f64>), OwnerError> {
            let old_s = state_of::<C::State>(old)?;
            let new_s = state_of::<C::State>(new)?;
            let stored_new = self.0.stored_energy_j(new_s).map_err(OwnerError::new)?;
            let ent_old = self
                .0
                .stored_entropy_j_per_k(old_s)
                .map_err(OwnerError::new)?;
            let ent_new = self
                .0
                .stored_entropy_j_per_k(new_s)
                .map_err(OwnerError::new)?;
            Ok((stored_new, ent_old, ent_new))
        }

        fn stored_carried_quantity(
            &self,
            state: &dyn Any,
            carried: usize,
        ) -> Result<Option<f64>, OwnerError> {
            self.0
                .stored_carried_quantity(state_of::<C::State>(state)?, carried)
                .map_err(OwnerError::new)
        }

        fn limit_dt_s(&self, state: &dyn Any, proposed_s: f64) -> Result<f64, OwnerError> {
            self.0
                .limit_dt_s(state_of::<C::State>(state)?, proposed_s)
                .map_err(OwnerError::new)
        }

        fn next_event_s(&self, state: &dyn Any) -> Option<f64> {
            state
                .downcast_ref::<C::State>()
                .and_then(|state| self.0.next_event_s(state))
        }

        fn negotiate_step(
            &self,
            state: &dyn Any,
            proposed_s: f64,
        ) -> Result<(f64, Option<f64>), OwnerError> {
            let s = state_of::<C::State>(state)?;
            let limited = self.0.limit_dt_s(s, proposed_s).map_err(OwnerError::new)?;
            let event = self.0.next_event_s(s);
            Ok((limited, event))
        }

        fn guard_count(&self) -> usize {
            self.0.guard_count()
        }

        fn guard_direction(&self, index: usize) -> GuardDirection {
            self.0.guard_direction(index)
        }

        fn eval_guards(&self, state: &dyn Any, out: &mut [f64]) -> Result<(), OwnerError> {
            self.0
                .eval_guards(state_of::<C::State>(state)?, out)
                .map_err(OwnerError::new)
        }

        fn apply_reset(
            &self,
            old: &dyn Any,
            inputs: &[f64],
            triggered: &[usize],
            new: &mut dyn Any,
            cx: &Cx<'_>,
        ) -> Result<ResetReceipt, OwnerError> {
            let old = state_of::<C::State>(old)?;
            let new = new
                .downcast_mut::<C::State>()
                .ok_or_else(OwnerError::state_type)?;
            self.0
                .apply_reset(old, inputs, triggered, new, cx)
                .map_err(OwnerError::new)
        }

        fn receive_heat_impulse(
            &self,
            old: &dyn Any,
            port: usize,
            heat_j: f64,
            new: &mut dyn Any,
            cx: &Cx<'_>,
        ) -> Result<Option<HeatImpulseReceipt>, OwnerError> {
            let old = state_of::<C::State>(old)?;
            let new = new
                .downcast_mut::<C::State>()
                .ok_or_else(OwnerError::state_type)?;
            self.0
                .receive_heat_impulse(old, port, heat_j, new, cx)
                .map_err(OwnerError::new)
        }

        fn propose(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            new: &mut dyn Any,
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<Proposal, OwnerError> {
            let old = state_of::<C::State>(old)?;
            let new = new
                .downcast_mut::<C::State>()
                .ok_or_else(OwnerError::state_type)?;
            self.0
                .propose(old, dt_s, inputs, new, outputs, cx)
                .map_err(OwnerError::new)
        }

        fn propose_probe(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            new: &mut dyn Any,
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> ProbeStep {
            let Some(old) = old.downcast_ref::<C::State>() else {
                return ProbeStep::Refused;
            };
            let Some(new) = new.downcast_mut::<C::State>() else {
                return ProbeStep::Refused;
            };
            match self.0.propose(old, dt_s, inputs, new, outputs, cx) {
                Ok(Proposal::Step(_)) => ProbeStep::Step,
                Ok(Proposal::Shorten { .. }) => ProbeStep::Shorten,
                Err(_) => ProbeStep::Refused,
            }
        }

        fn admit(&self, old: &dyn Any, new: &dyn Any, receipt: &Receipt) -> Result<(), OwnerError> {
            self.0
                .admit(
                    state_of::<C::State>(old)?,
                    state_of::<C::State>(new)?,
                    receipt,
                )
                .map_err(OwnerError::new)
        }
    };
}

impl<C> Node for Plain<C>
where
    C: Component + 'static,
    C::State: 'static,
{
    mandatory_tier!();

    fn has_tangent(&self) -> bool {
        false
    }

    fn jvp(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::tangent_not_offered())
    }
}

impl<C> Node for OnLine<C>
where
    C: LoadLine + 'static,
    C::State: 'static,
{
    mandatory_tier!();

    fn has_tangent(&self) -> bool {
        false
    }

    fn jvp(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::tangent_not_offered())
    }

    fn line_ports(&self) -> Option<&[usize]> {
        Some(self.0.line_ports())
    }

    fn line_ends(&self) -> &[Option<usize>] {
        self.0.line_ends()
    }

    fn reads_mean_flows_only(&self) -> bool {
        self.0.reads_mean_flows_only()
    }

    fn propose_on_line(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut dyn Any,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, OwnerError> {
        let old = state_of::<C::State>(old)?;
        let new = new
            .downcast_mut::<C::State>()
            .ok_or_else(OwnerError::state_type)?;
        self.0
            .propose_on_line(old, dt_s, inputs, compliance, new, outputs, cx)
            .map_err(OwnerError::new)
    }

    fn propose_on_line_probe(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        compliance: &[f64],
        new: &mut dyn Any,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> ProbeStep {
        let Some(old) = old.downcast_ref::<C::State>() else {
            return ProbeStep::Refused;
        };
        let Some(new) = new.downcast_mut::<C::State>() else {
            return ProbeStep::Refused;
        };
        match self
            .0
            .propose_on_line(old, dt_s, inputs, compliance, new, outputs, cx)
        {
            Ok(Proposal::Step(_)) => ProbeStep::Step,
            Ok(Proposal::Shorten { .. }) => ProbeStep::Shorten,
            Err(_) => ProbeStep::Refused,
        }
    }
}

impl<C> Node for Tangent<C>
where
    C: PortTangent + 'static,
    C::State: 'static,
{
    mandatory_tier!();

    fn has_tangent(&self) -> bool {
        true
    }

    fn jvp(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        self.0
            .jvp(
                state_of::<C::State>(old)?,
                dt_s,
                inputs,
                d_inputs,
                d_outputs,
                cx,
            )
            .map_err(OwnerError::new)
    }

    fn vjp(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        self.0
            .vjp(
                state_of::<C::State>(old)?,
                dt_s,
                inputs,
                bar_outputs,
                bar_inputs,
                cx,
            )
            .map_err(OwnerError::new)
    }
}

macro_rules! stage_residual_tier {
    () => {
        fn has_stage_residual(&self) -> bool {
            true
        }

        fn stage_unknowns(&self) -> usize {
            self.0.unknowns()
        }

        fn stage_initial_guess(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            z: &mut [f64],
        ) -> Result<(), OwnerError> {
            self.0
                .initial_guess(state_of::<C::State>(old)?, dt_s, inputs, z)
                .map_err(OwnerError::new)
        }

        fn stage_residual(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            z: &[f64],
            r: &mut [f64],
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), OwnerError> {
            self.0
                .residual(state_of::<C::State>(old)?, dt_s, inputs, z, r, outputs, cx)
                .map_err(OwnerError::new)
        }

        fn stage_jvp_z(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            z: &[f64],
            dz: &[f64],
            dr: &mut [f64],
            d_outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<(), OwnerError> {
            self.0
                .jvp_z(
                    state_of::<C::State>(old)?,
                    dt_s,
                    inputs,
                    z,
                    dz,
                    dr,
                    d_outputs,
                    cx,
                )
                .map_err(OwnerError::new)
        }

        fn stage_accept(
            &self,
            old: &dyn Any,
            dt_s: f64,
            inputs: &[f64],
            z: &[f64],
            new: &mut dyn Any,
            cx: &Cx<'_>,
        ) -> Result<Receipt, OwnerError> {
            let old = state_of::<C::State>(old)?;
            let new = new
                .downcast_mut::<C::State>()
                .ok_or_else(OwnerError::state_type)?;
            self.0
                .accept(old, dt_s, inputs, z, new, cx)
                .map_err(OwnerError::new)
        }
    };
}

impl<C> Node for Stage<C>
where
    C: StageResidual + 'static,
    C::State: 'static,
{
    mandatory_tier!();

    fn has_tangent(&self) -> bool {
        false
    }

    fn jvp(
        &self,
        _old: &dyn Any,
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        Err(OwnerError::tangent_not_offered())
    }

    stage_residual_tier!();
}

impl<C> Node for TangentStage<C>
where
    C: PortTangent + StageResidual + 'static,
    C::State: 'static,
{
    mandatory_tier!();

    fn has_tangent(&self) -> bool {
        true
    }

    fn jvp(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        self.0
            .jvp(
                state_of::<C::State>(old)?,
                dt_s,
                inputs,
                d_inputs,
                d_outputs,
                cx,
            )
            .map_err(OwnerError::new)
    }

    fn vjp(
        &self,
        old: &dyn Any,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), OwnerError> {
        self.0
            .vjp(
                state_of::<C::State>(old)?,
                dt_s,
                inputs,
                bar_outputs,
                bar_inputs,
                cx,
            )
            .map_err(OwnerError::new)
    }
    stage_residual_tier!();
}

/// Thread-safe object-safe view of a `Send + Sync` component for parallel
/// execution of independent DAG waves on `fs-exec` worker pools.
pub(crate) trait SyncNode: Node + Send + Sync {
    fn clone_state_sync(
        &self,
        state: &(dyn Any + Send + Sync),
    ) -> Result<Box<dyn Any + Send + Sync>, SyncOwnerError>;
    fn decode_state_sync(&self, words: &[u64]) -> Option<Box<dyn Any + Send + Sync>>;
    fn stored_energy_j_sync(&self, state: &(dyn Any + Send + Sync)) -> Result<f64, SyncOwnerError>;
    fn stored_mass_kg_sync(
        &self,
        state: &(dyn Any + Send + Sync),
    ) -> Result<Option<f64>, SyncOwnerError>;
    fn stored_entropy_j_per_k_sync(
        &self,
        state: &(dyn Any + Send + Sync),
    ) -> Result<Option<f64>, SyncOwnerError>;
    fn stored_carried_quantity_sync(
        &self,
        state: &(dyn Any + Send + Sync),
        carried: usize,
    ) -> Result<Option<f64>, SyncOwnerError>;
    fn propose_sync(
        &self,
        old: &(dyn Any + Send + Sync),
        dt_s: f64,
        inputs: &[f64],
        new: &mut (dyn Any + Send + Sync),
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, SyncOwnerError>;
    fn jvp_sync(
        &self,
        old: &(dyn Any + Send + Sync),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError>;
}

fn state_of_sync<S: Send + Sync + 'static>(
    state: &(dyn Any + Send + Sync),
) -> Result<&S, SyncOwnerError> {
    (state as &dyn Any)
        .downcast_ref::<S>()
        .ok_or_else(SyncOwnerError::state_type)
}

macro_rules! sync_mandatory_tier {
    () => {
        fn clone_state_sync(
            &self,
            state: &(dyn Any + Send + Sync),
        ) -> Result<Box<dyn Any + Send + Sync>, SyncOwnerError> {
            Ok(Box::new(state_of_sync::<C::State>(state)?.clone()))
        }

        fn decode_state_sync(&self, words: &[u64]) -> Option<Box<dyn Any + Send + Sync>> {
            self.0
                .decode_state(words)
                .map(|state| Box::new(state) as Box<dyn Any + Send + Sync>)
        }

        fn stored_energy_j_sync(
            &self,
            state: &(dyn Any + Send + Sync),
        ) -> Result<f64, SyncOwnerError> {
            self.0
                .stored_energy_j(state_of_sync::<C::State>(state)?)
                .map_err(SyncOwnerError::new)
        }

        fn stored_mass_kg_sync(
            &self,
            state: &(dyn Any + Send + Sync),
        ) -> Result<Option<f64>, SyncOwnerError> {
            self.0
                .stored_mass_kg(state_of_sync::<C::State>(state)?)
                .map_err(SyncOwnerError::new)
        }

        fn stored_entropy_j_per_k_sync(
            &self,
            state: &(dyn Any + Send + Sync),
        ) -> Result<Option<f64>, SyncOwnerError> {
            self.0
                .stored_entropy_j_per_k(state_of_sync::<C::State>(state)?)
                .map_err(SyncOwnerError::new)
        }

        fn stored_carried_quantity_sync(
            &self,
            state: &(dyn Any + Send + Sync),
            carried: usize,
        ) -> Result<Option<f64>, SyncOwnerError> {
            self.0
                .stored_carried_quantity(state_of_sync::<C::State>(state)?, carried)
                .map_err(SyncOwnerError::new)
        }

        fn propose_sync(
            &self,
            old: &(dyn Any + Send + Sync),
            dt_s: f64,
            inputs: &[f64],
            new: &mut (dyn Any + Send + Sync),
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<Proposal, SyncOwnerError> {
            let old = state_of_sync::<C::State>(old)?;
            let new = (new as &mut dyn Any)
                .downcast_mut::<C::State>()
                .ok_or_else(SyncOwnerError::state_type)?;
            self.0
                .propose(old, dt_s, inputs, new, outputs, cx)
                .map_err(SyncOwnerError::new)
        }
    };
}

impl<C> SyncNode for Plain<C>
where
    C: Component + Send + Sync + 'static,
    C::State: Send + Sync + 'static,
    C::Error: Send + Sync + 'static,
{
    sync_mandatory_tier!();

    fn jvp_sync(
        &self,
        _old: &(dyn Any + Send + Sync),
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError> {
        Err(SyncOwnerError::tangent_not_offered())
    }
}

impl<C> SyncNode for OnLine<C>
where
    C: LoadLine + Send + Sync + 'static,
    C::State: Send + Sync + 'static,
    C::Error: Send + Sync + 'static,
{
    sync_mandatory_tier!();

    fn jvp_sync(
        &self,
        _old: &(dyn Any + Send + Sync),
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError> {
        Err(SyncOwnerError::tangent_not_offered())
    }
}

impl<C> SyncNode for Tangent<C>
where
    C: PortTangent + Send + Sync + 'static,
    C::State: Send + Sync + 'static,
    C::Error: Send + Sync + 'static,
{
    sync_mandatory_tier!();

    fn jvp_sync(
        &self,
        old: &(dyn Any + Send + Sync),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError> {
        self.0
            .jvp(
                state_of_sync::<C::State>(old)?,
                dt_s,
                inputs,
                d_inputs,
                d_outputs,
                cx,
            )
            .map_err(SyncOwnerError::new)
    }
}

impl<C> SyncNode for Stage<C>
where
    C: StageResidual + Send + Sync + 'static,
    C::State: Send + Sync + 'static,
    C::Error: Send + Sync + 'static,
{
    sync_mandatory_tier!();

    fn jvp_sync(
        &self,
        _old: &(dyn Any + Send + Sync),
        _dt_s: f64,
        _inputs: &[f64],
        _d_inputs: &[f64],
        _d_outputs: &mut [f64],
        _cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError> {
        Err(SyncOwnerError::tangent_not_offered())
    }
}

impl<C> SyncNode for TangentStage<C>
where
    C: PortTangent + StageResidual + Send + Sync + 'static,
    C::State: Send + Sync + 'static,
    C::Error: Send + Sync + 'static,
{
    sync_mandatory_tier!();

    fn jvp_sync(
        &self,
        old: &(dyn Any + Send + Sync),
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), SyncOwnerError> {
        self.0
            .jvp(
                state_of_sync::<C::State>(old)?,
                dt_s,
                inputs,
                d_inputs,
                d_outputs,
                cx,
            )
            .map_err(SyncOwnerError::new)
    }
}

/// Erased component slot preserving single-threaded compatibility for `!Send`
/// test doubles while unlocking zero-`unsafe` parallel execution for `Send + Sync`
/// components.
pub(crate) enum NodeSlot {
    Local(Box<dyn Node>),
    Shared(Box<dyn SyncNode>),
}

impl NodeSlot {
    pub(crate) fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    pub(crate) fn as_sync(&self) -> Option<&dyn SyncNode> {
        match self {
            Self::Shared(node) => Some(node.as_ref()),
            Self::Local(_) => None,
        }
    }

    pub(crate) fn clone_state_slot(&self, slot: &StateSlot) -> Result<StateSlot, OwnerError> {
        match (self, slot) {
            (Self::Shared(node), StateSlot::Shared(state)) => node
                .clone_state_sync(state.as_ref())
                .map(StateSlot::Shared)
                .map_err(OwnerError::from),
            _ => self.clone_state(slot.as_ref()).map(StateSlot::Local),
        }
    }

    pub(crate) fn decode_state_slot(&self, words: &[u64]) -> Option<StateSlot> {
        match self {
            Self::Shared(node) => node.decode_state_sync(words).map(StateSlot::Shared),
            Self::Local(node) => node.decode_state(words).map(StateSlot::Local),
        }
    }
}

impl core::ops::Deref for NodeSlot {
    type Target = dyn Node;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Local(node) => node.as_ref(),
            Self::Shared(node) => node.as_ref(),
        }
    }
}

/// Erased state slot paired with [`NodeSlot`].
pub(crate) enum StateSlot {
    Local(Box<dyn Any>),
    Shared(Box<dyn Any + Send + Sync>),
}

impl StateSlot {
    pub(crate) fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }

    pub(crate) fn as_sync(&self) -> Option<&(dyn Any + Send + Sync)> {
        match self {
            Self::Shared(state) => Some(state.as_ref()),
            Self::Local(_) => None,
        }
    }

    pub(crate) fn take_shared(&mut self) -> Option<Box<dyn Any + Send + Sync>> {
        if !matches!(self, Self::Shared(_)) {
            return None;
        }
        let dummy = Self::Shared(Box::new(()));
        match core::mem::replace(self, dummy) {
            Self::Shared(state) => Some(state),
            Self::Local(_) => unreachable!(),
        }
    }

    pub(crate) fn restore_shared(&mut self, state: Box<dyn Any + Send + Sync>) {
        *self = Self::Shared(state);
    }
}

impl AsRef<dyn Any> for StateSlot {
    fn as_ref(&self) -> &dyn Any {
        match self {
            Self::Local(state) => state.as_ref(),
            Self::Shared(state) => state.as_ref(),
        }
    }
}

impl AsMut<dyn Any> for StateSlot {
    fn as_mut(&mut self) -> &mut dyn Any {
        match self {
            Self::Local(state) => state.as_mut(),
            Self::Shared(state) => state.as_mut(),
        }
    }
}
