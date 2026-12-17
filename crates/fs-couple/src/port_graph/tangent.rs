//! Matrix-free equations on the graph's scalar junctions. A node sees
//! u = B x in its own port order. Its response contributes −Bᵀ f(u) to the
//! conservation residual and −Bᵀ Df(u) B v to the Jacobian action. Each row
//! of B contains just one signed entry, including for multi-port nodes.

use super::{NodeId, PortGraph, scoped_name};
use fs_exec::Cx;
use fs_ports::component::{Carrier, PortRole, PortTangent, Proposal};
use fs_ports::{JunctionLaw, PortValueShape};
use fs_solver::FallibleNonlinearProblem;
use std::cell::RefCell;
use std::fmt::Debug;

/// Refusal before any owner state or caller output has been published.
#[derive(Debug)]
pub enum JunctionRefusal {
    /// Invalid time step, vector or graph binding.
    Invalid(&'static str),
    /// A component does not match the declared endpoint or junction role.
    IncompatiblePort(NodeId, usize),
    /// The named owner declined a trial or tangent.
    Owner(NodeId, Box<dyn Debug>),
    /// An owner requests a shorter common step, in seconds.
    Shorten(NodeId, f64),
    /// Cancellation observed at a node or port boundary.
    Cancelled,
}

type Action<'a> =
    Box<dyn FnMut(&[f64], Option<&[f64]>, &mut [f64], &Cx<'_>) -> Result<(), JunctionRefusal> + 'a>;

struct Work<'a> {
    actions: Vec<Option<Action<'a>>>,
    sums: Vec<f64>,
}

/// Trial equations for a single time step on a closed graph. Bind every node
/// once. The unknowns follow junction declaration order, one common effort
/// or flow each. Pass this problem to `fs_solver::solve_fallible_newton_krylov`
/// with explicit budgets. A solve does not advance any component or admit
/// the resulting state, even when the interface residual converges.
pub struct JunctionProblem<'a> {
    graph: &'a PortGraph,
    dt_s: f64,
    work: RefCell<Work<'a>>,
}

impl<'a> JunctionProblem<'a> {
    /// Allocate the interface work vectors. Dirac laws need a different
    /// unknown layout and cannot be treated as common-variable junctions.
    pub fn new(graph: &'a PortGraph, dt_s: f64) -> Result<Self, JunctionRefusal> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(JunctionRefusal::Invalid("dt_s"));
        }
        if graph
            .junctions
            .iter()
            .any(|j| matches!(j.law(), JunctionLaw::Dirac { .. }))
        {
            return Err(JunctionRefusal::Invalid("dirac_junction"));
        }
        Ok(Self {
            graph,
            dt_s,
            work: RefCell::new(Work {
                actions: graph.slots.iter().map(|_| None).collect(),
                sums: vec![0.0; graph.junctions.len()],
            }),
        })
    }

    /// Bind a scalar power-port owner's analytic map at its accepted state.
    /// A refused binding leaves the slot free. Local state and work vectors
    /// are allocated here and reused across Newton and Krylov evaluations.
    pub fn bind<C: PortTangent>(
        &mut self,
        id: NodeId,
        owner: &'a C,
        old: &'a C::State,
    ) -> Result<(), JunctionRefusal> {
        let slot = self
            .work
            .get_mut()
            .actions
            .get_mut(id.0)
            .ok_or(JunctionRefusal::Invalid("unknown_node"))?;
        if slot.is_some() {
            return Err(JunctionRefusal::Invalid("duplicate_node"));
        }
        let links = &self.graph.slots[id.0];
        if owner.ports().len() != links.len() {
            return Err(JunctionRefusal::Invalid("port_count"));
        }
        let mut rows = Vec::with_capacity(links.len());
        for (i, (&(row, endpoint), port)) in links.iter().zip(owner.ports()).enumerate() {
            let junction = &self.graph.junctions[row];
            let schema = &junction.ports()[endpoint];
            let (role, sign) = match junction.law() {
                JunctionLaw::CommonEffort { flow_signs } => {
                    (PortRole::EffortIn, flow_signs[endpoint])
                }
                JunctionLaw::CommonFlow { effort_signs } => {
                    (PortRole::FlowIn, effort_signs[endpoint])
                }
                JunctionLaw::Dirac { .. } => {
                    return Err(JunctionRefusal::Invalid("dirac_junction"));
                }
            };
            if port.role() != role
                || port.carrier() != Carrier::Power(schema.kind())
                || port.width() != 1
                || port.field_metric().is_some()
                || schema.shape() != PortValueShape::Scalar
                || schema.id().as_str() != scoped_name(id, port.id())
                || port.effort_dims() != Some(schema.effort_dimensions())
                || port.flow_dims() != Some(schema.flow_dimensions())
            {
                return Err(JunctionRefusal::IncompatiblePort(id, i));
            }
            // The graph uses outward flow, Component uses power into the
            // owner. Negate flow exactly once, on input for CommonFlow
            // and on output for CommonEffort. Effort keeps its sign.
            let pullback = if role == PortRole::FlowIn {
                -sign
            } else {
                sign
            };
            rows.push((row, f64::from(pullback)));
        }
        let dt = self.dt_s;
        let mut trial = old.clone();
        let mut inputs = vec![0.0; rows.len()];
        let mut delta = vec![0.0; rows.len()];
        let mut outputs = vec![0.0; rows.len()];
        *slot = Some(Box::new(move |x, direction, sums, cx| {
            for (i, &(row, sign)) in rows.iter().enumerate() {
                if i % 256 == 0 && cx.checkpoint().is_err() {
                    return Err(JunctionRefusal::Cancelled);
                }
                inputs[i] = sign * x[row];
                if let Some(v) = direction {
                    delta[i] = sign * v[row];
                }
                outputs[i] = f64::NAN;
            }
            let refused = |cause| JunctionRefusal::Owner(id, Box::new(cause));
            if direction.is_some() {
                owner
                    .jvp(old, dt, &inputs, &delta, &mut outputs, cx)
                    .map_err(refused)?;
            } else if let Proposal::Shorten { dt_s } = owner
                .propose(old, dt, &inputs, &mut trial, &mut outputs, cx)
                .map_err(refused)?
            {
                return Err(JunctionRefusal::Shorten(id, dt_s));
            }
            for (i, &(row, sign)) in rows.iter().enumerate() {
                if i % 256 == 0 && cx.checkpoint().is_err() {
                    return Err(JunctionRefusal::Cancelled);
                }
                sums[row] -= sign * outputs[i];
                if !sums[row].is_finite() {
                    return Err(JunctionRefusal::Invalid("non_finite_contribution"));
                }
            }
            Ok(())
        }));
        Ok(())
    }

    fn evaluate(
        &self,
        x: &[f64],
        direction: Option<&[f64]>,
        result: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), JunctionRefusal> {
        let n = self.dimension();
        if x.len() != n || result.len() != n || direction.is_some_and(|v| v.len() != n) {
            return Err(JunctionRefusal::Invalid("junction_vector_length"));
        }
        let mut work = self
            .work
            .try_borrow_mut()
            .map_err(|_| JunctionRefusal::Invalid("reentry"))?;
        let Work { actions, sums } = &mut *work;
        for i in 0..n {
            if i % 256 == 0 && cx.checkpoint().is_err() {
                return Err(JunctionRefusal::Cancelled);
            }
            if !x[i].is_finite() || direction.is_some_and(|v| !v[i].is_finite()) {
                return Err(JunctionRefusal::Invalid("non_finite_trial"));
            }
            sums[i] = 0.0;
        }
        for action in actions {
            let apply = action
                .as_mut()
                .ok_or(JunctionRefusal::Invalid("unbound_node"))?;
            apply(x, direction, sums, cx)?;
        }
        cx.checkpoint().map_err(|_| JunctionRefusal::Cancelled)?;
        result.copy_from_slice(sums);
        Ok(())
    }
}

impl FallibleNonlinearProblem for JunctionProblem<'_> {
    type Error = JunctionRefusal;

    fn dimension(&self) -> usize {
        self.graph.junctions.len()
    }

    fn residual(&self, x: &[f64], result: &mut [f64], cx: &Cx<'_>) -> Result<(), Self::Error> {
        self.evaluate(x, None, result, cx)
    }

    fn jacobian_apply(
        &self,
        x: &[f64],
        direction: &[f64],
        result: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        self.evaluate(x, Some(direction), result, cx)
    }
}
