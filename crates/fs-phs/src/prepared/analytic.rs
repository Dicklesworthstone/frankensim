//! Analytic derivative of the SAME source-owned or Gonzalez discrete gradient,
//! not midpoint linearization. All scratch belongs to StepWorkspace; physical
//! storage and candidate outputs are untouched. The Jacobian is nonsymmetric.
use super::{StepWorkspace, PreparedStepError, dimensions, norm};
use crate::PortHamiltonian;
use super::dissipation::Dissipation;
use std::ops::Range;

mod constitutive;

impl StepWorkspace {
    #[cfg(test)]
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn analytic_jacobian_into<F>(
        &mut self, sys: &PortHamiltonian, x0: &[f64], dt: f64,
        hessian: &dyn Fn(&[f64], &[f64], &mut [f64]) -> bool,
        dissipation: Option<Dissipation<'_>>, exact_remainder: Option<f64>, poll: &mut F,
    ) -> Result<(), PreparedStepError>
    where F: FnMut() -> Result<(), PreparedStepError> {
        self.analytic_jacobian_with_fixed_diagonal(sys, x0, dt, hessian, dissipation,
            exact_remainder, None, poll).map(|_| ())
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(super) fn analytic_jacobian_with_fixed_diagonal<F>(
        &mut self, sys: &PortHamiltonian, x0: &[f64], dt: f64,
        hessian: &dyn Fn(&[f64], &[f64], &mut [f64]) -> bool,
        dissipation: Option<Dissipation<'_>>, exact_remainder: Option<f64>,
        fixed_diagonal: Option<(usize, &[f64])>, poll: &mut F,
    ) -> Result<Option<Range<usize>>, PreparedStepError>
    where F: FnMut() -> Result<(), PreparedStepError> {
        // Treat scratch as dirty until the matching condensed solve has returned.
        // A topology change, a cancelled assembly or a dense fallback can
        // then use this workspace again without retaining any previous entry.
        let clean_columns = self.clean_jacobian_columns.take();
        if let Some(rule) = sys.storage.discrete_gradient_rule() {
            self.constitutive_jacobian_into(sys, x0, dt, rule, dissipation, poll)?;
            return Ok(None);
        }
        let n = self.n;
        let condensed=self.condensation.is_some();
        for i in 0..n {
            self.midpoint[i] = f64::midpoint(x0[i], self.x[i]);
            self.delta[i] = self.x[i] - x0[i];
        }
        self.effort.fill(0.0);
        sys.storage.gradient(&self.midpoint, &mut self.effort);
        norm(&self.effort)?;
        let length2 = self.delta.iter().map(|d| d*d).sum::<f64>();
        let scale = x0.iter().chain(&self.x)
            .fold(f64::MIN_POSITIVE, |s, &x| s.max(x.abs()));
        let floor = 1.0e-14 * scale;
        // Exactly the same admission as the canonical DG kernel: an analytic
        // numerator has no raw endpoint subtraction and needs no bias guard.
        let represented_increment = length2 > 0.0 && length2.is_finite();
        let remainder = if represented_increment {
            exact_remainder.or_else(|| {
                sys.storage.midpoint_energy_remainder(x0, &self.x, &self.midpoint)
            })
        } else { None };
        let corrected = represented_increment && (remainder.is_some() || length2 > floor*floor);
        let alpha = if corrected {
            self.minus.fill(0.0);
            sys.storage.gradient(&self.x, &mut self.minus);
            norm(&self.minus)?;
            let mid_dot = self.effort.iter().zip(&self.delta).map(|(g,d)| g*d).sum::<f64>();
            // Same cancellation-stable numerator as the canonical residual.
            remainder.unwrap_or_else(|| sys.hamiltonian(&self.x) - sys.hamiltonian(x0) - mid_dot) / length2
        } else { 0.0 };
        norm(&[length2, alpha])?;
        if dissipation.is_some() {
            // A nonlinear port is conjugate to the COMPLETE Gonzalez effort,
            // not just grad H at the midpoint. Keep the latter for d(alpha).
            for i in 0..n { self.nonlinear_effort[i] = self.effort[i] + alpha*self.delta[i]; }
            norm(&self.nonlinear_effort)?;
        }
        let fixed_diagonal = fixed_diagonal.filter(|_| condensed && dissipation.is_none());
        let fixed_columns = fixed_diagonal.map(|(start, columns)| start..start+columns.len());
        let zero_dot = if fixed_diagonal.is_some() && corrected {
            self.delta.iter().map(|&delta| 0.0 * delta).sum::<f64>()
        } else {
            0.0
        };
        if let Some(columns) = &fixed_columns {
            if clean_columns.as_ref() != Some(columns) {
                for row in self.jacobian.chunks_exact_mut(n) {
                    row[columns.clone()].fill(0.0);
                }
            }
            for col in columns.clone() {
                self.jacobian[col*n+col] = 1.0;
            }
        }
        self.trial.fill(0.0);
        for col in 0..n {
            poll()?;
            if let Some((start, columns)) = fixed_diagonal
                && let Some(&diagonal) = col.checked_sub(start).and_then(|i| columns.get(i))
            {
                let derivative = if corrected {
                    let term = diagonal * self.delta[col];
                    // Keep the original sum's signed-zero convention.
                    let h_dot = if term == 0.0 { zero_dot } else { term };
                    (self.minus[col] - self.effort[col] - 0.5*h_dot
                        - 2.0*alpha*self.delta[col]) / length2
                } else { 0.0 };
                self.condensation.as_mut().expect("condensed diagonal").right[col] = derivative;
                let effort = 0.5*diagonal + alpha;
                norm(&[effort])?;
                if effort != 0.0 {
                    let rows = self.flow.column(col)?;
                    for &row in rows {
                        let index = row*n+col;
                        let flow = 0.0 + (sys.j[index] - sys.r[index]) * effort;
                        norm(&[flow])?;
                        self.jacobian[index] = (if row == col { 1.0 } else { 0.0 }) - dt*flow;
                    }
                    self.jacobian_flow_products = self.jacobian_flow_products.saturating_add(rows.len());
                }
                continue;
            }
            // One analytic Hessian action instead of two whole residual probes.
            self.trial[col] = 1.0;
            self.plus.fill(0.0);
            if !hessian(&self.midpoint, &self.trial, &mut self.plus) {
                return Err(dimensions("storage lacks an analytic Hessian-vector action").into());
            }
            self.trial[col] = 0.0;
            norm(&self.plus)?;
            let derivative = if corrected {
                let h_dot = self.plus.iter().zip(&self.delta).map(|(h,d)| h*d).sum::<f64>();
                (self.minus[col] - self.effort[col] - 0.5*h_dot
                    - 2.0*alpha*self.delta[col]) / length2
            } else { 0.0 };
            for row in 0..n {
                self.plus[row] = if condensed {
                    // Assemble the pair-sparse base DIRECTLY, not by subtracting
                    // a rounded rank-one product from an already dense matrix.
                    0.5*self.plus[row] + if row == col { alpha } else { 0.0 }
                } else {
                    0.5*self.plus[row] + self.delta[row]*derivative
                        + if row == col { alpha } else { 0.0 }
                };
            }
            norm(&self.plus)?;
            if let Some(plan)=&mut self.condensation { plan.right[col]=derivative; }
            if let Some(port) = dissipation {
                self.trial[col] = 0.5; // d(midpoint)/d(x1_col)
                let result = port.directional(&self.midpoint, &self.nonlinear_effort,
                    &self.trial, &self.plus, &mut self.nonlinear_loss);
                self.trial[col] = 0.0;
                result?;
            }
            if let Some(plan)=&mut self.condensation {
                // The uncorrected acoustic Hessian columns have very small
                // support. Scatter them through current operator columns, rather
                // than multiplying every edge by zeros for every acoustic state.
                let products=self.flow.apply_direction(sys,&self.plus,&mut plan.flow,poll)?;
                self.jacobian_flow_products=self.jacobian_flow_products.saturating_add(products);
                for row in 0..n {
                    let flow=plan.flow[row]-if dissipation.is_some() {self.nonlinear_loss[row]} else {0.0};
                    self.jacobian[row*n+col]=(if row==col {1.0} else {0.0})-dt*flow;
                }
            } else {
                for row in 0..n {
                    let mut flow = 0.0;
                    for &k in self.flow.row(row) {
                        flow += (sys.j[row*n+k] - sys.r[row*n+k]) * self.plus[k];
                    }
                    self.jacobian_flow_products=self.jacobian_flow_products.saturating_add(self.flow.row(row).len());
                    if dissipation.is_some() { flow -= self.nonlinear_loss[row]; }
                    self.jacobian[row*n+col] = (if row == col { 1.0 } else { 0.0 }) - dt*flow;
                }
            }
        }
        if let Some(plan)=&mut self.condensation {
            // A = B + u v^T. Nonlinear dissipation contributes its EFFORT
            // derivative to u; its independent midpoint-state derivative stays
            // in B. The tangent callback is linear in these two directions.
            if let Some(port)=dissipation {
                self.trial.fill(0.0);
                port.directional(&self.midpoint,&self.nonlinear_effort,&self.trial,
                    &self.delta,&mut self.nonlinear_loss)?;
            }
            let products=self.flow.apply_direction(sys,&self.delta,&mut plan.flow,poll)?;
            self.jacobian_flow_products=self.jacobian_flow_products.saturating_add(products);
            for row in 0..n {
                poll()?;
                let flow=plan.flow[row]-if dissipation.is_some() {self.nonlinear_loss[row]} else {0.0};
                plan.left[row]=-dt*flow;
            }
            norm(&plan.left)?; norm(&plan.right)?;
        }
        // In the structured case, solve admission validates every possible
        // entry. The fallback still receives the full original matrix.
        if fixed_columns.is_none() {
            norm(&self.jacobian)?;
        }
        Ok(fixed_columns)
    }

    pub(super) fn clear_fixed_jacobian_columns(&mut self, columns: Range<usize>) {
        for (row, values) in self.jacobian.chunks_exact_mut(self.n).enumerate() {
            if columns.contains(&row) {
                values[row] = 0.0;
            }
            for &col in self.flow.row(row) {
                if columns.contains(&col) {
                    values[col] = 0.0;
                }
            }
        }
        self.clean_jacobian_columns = Some(columns);
    }
}

#[cfg(test)]
mod tests;
