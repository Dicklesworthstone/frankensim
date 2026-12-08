//! Matrix-free Schur action for the fixed-diagonal oscillator suffix.
//!
//! Forward substitution recovers the eliminated coordinates from the retained
//! direction and the auxiliary Gonzalez scalar. The remaining equations form
//! the Schur action. Each acoustic edge and pair is visited a constant number
//! of times per action, independent of the number of retained columns.

use super::{Condensation, Leaf, PreparedStepError, dimensions};
use crate::PhsError;
use std::ops::Range;

const MAX_CORRECTIONS: usize = 12;
const ROUNDING_TARGET: f64 = 16.0 * f64::EPSILON;
const MAX_INITIAL_RELATIVE_CORRECTION: f64 = 0.025;

/// Retain momentum in the port solve. Eliminating it with a kinematic pivot
/// of order dt would amplify roundoff when recovering the momentum. The
/// paired oscillator ordering and the kinematic equation rows stay the same.
#[derive(Debug)]
pub(super) struct PortLayout {
    leaves: Vec<Leaf>,
    owner: Vec<usize>,
    retained: Vec<usize>,
    ordered_leaf_columns: bool,
}

impl PortLayout {
    pub(super) fn new(plan: &Condensation, first_pair: usize) -> Result<Self, PhsError> {
        let mut leaves = Vec::new();
        let mut owner = Vec::new();
        let mut retained = Vec::new();
        let capacity = |_| dimensions("port Schur layout capacity");
        leaves.try_reserve_exact(plan.leaves.len()).map_err(capacity)?;
        owner.try_reserve_exact(plan.n).map_err(capacity)?;
        retained.try_reserve_exact(plan.retained.len()).map_err(capacity)?;
        leaves.extend_from_slice(&plan.leaves);
        owner.resize(plan.n, usize::MAX);
        for leaf in &mut leaves[..first_pair] {
            leaf.indices = leaf.rows;
        }
        for (index, leaf) in leaves.iter().enumerate() {
            for &column in leaf.coordinates() {
                // The layout verifier has already established that these
                // kinematic rows and the oscillator addresses are disjoint.
                owner[column] = index;
            }
        }
        retained.extend((0..plan.n).filter(|&column| owner[column] == usize::MAX));
        let ordered_leaf_columns = leaves.iter().flat_map(Leaf::coordinates).is_sorted();
        Ok(Self { leaves, owner, retained, ordered_leaf_columns })
    }

    pub(super) fn exchange(&mut self, plan: &mut Condensation) {
        std::mem::swap(&mut self.leaves, &mut plan.leaves);
        std::mem::swap(&mut self.owner, &mut plan.owner);
        std::mem::swap(&mut self.retained, &mut plan.retained);
        std::mem::swap(&mut self.ordered_leaf_columns, &mut plan.ordered_leaf_columns);
    }
}

impl Condensation {
    pub(super) fn port_pole_start(&self, fixed: &Range<usize>) -> Option<usize> {
        if !self.triangular {
            return None;
        }
        let first_pair = self.leaves.iter().take_while(|leaf| leaf.width == 1).count();
        let pairs = &self.leaves[first_pair..];
        (pairs.len().checked_mul(2) == Some(fixed.len())
            && !pairs.is_empty()
            && pairs.iter().flat_map(|leaf| leaf.indices).eq(fixed.clone())
            && pairs.iter().all(|leaf| leaf.width == 2 && leaf.rows == leaf.indices))
            .then_some(first_pair)
    }

    pub(super) fn try_port_schur<F>(
        &mut self, first_pair: usize, base: &[f64], rhs: &[f64], poll: &mut F,
    ) -> Result<bool, PreparedStepError>
    where
        F: FnMut() -> Result<(), PreparedStepError>,
    {
        if !self.valid_leaf_order(base, poll)? {
            return Ok(false);
        }
        self.balance();
        if !self.factor_border(base, first_pair, poll)? {
            return Ok(false);
        }
        self.solution.fill(0.0);
        for correction in 0..=MAX_CORRECTIONS {
            poll()?;
            if !self.recover_port_state(base, rhs, poll)? {
                return Ok(false);
            }
            let rounded = self.port_schur_residual(base, rhs, poll)?;
            let direction = &mut self.correction[..self.rhs.len()];
            for (value, &scale) in self.rhs.iter_mut().zip(&self.row_scale) {
                *value /= scale;
            }
            if self.border_lu.solve_factored_into(&self.rhs, direction).is_err() {
                return Ok(false);
            }
            for (change, &scale) in direction.iter_mut().zip(&self.col_scale) {
                *change /= scale;
            }
            if direction.iter().any(|change| !change.is_finite()) {
                return Ok(false);
            }
            // The original backward bound alone can admit a large forward
            // error on an ill-conditioned border. Also require that the
            // preconditioned correction has settled in physical coordinates.
            let dimension = self.retained.len();
            let scale = self.solution[..dimension].iter().fold(0.0_f64, |size, value| size.max(value.abs()));
            let change = direction[..dimension].iter().fold(0.0_f64, |size, value| size.max(value.abs()));
            if rounded && change <= ROUNDING_TARGET * scale {
                let rows = self.sparse.as_ref().expect("indexed port Schur");
                if rows.accepts(base, rhs, &self.candidate, &self.left, &self.right, poll)? {
                    return Ok(true);
                }
            }
            if correction == MAX_CORRECTIONS {
                return Ok(false);
            }
            // A large first correction makes repeated applications a poor
            // choice. The prepared direct solve handles these stronger loads.
            if correction == 1 && scale > 0.0 && change > MAX_INITIAL_RELATIVE_CORRECTION * scale {
                return Ok(false);
            }
            for (value, &change) in self.solution.iter_mut().zip(direction.iter()) {
                *value += change;
            }
        }
        Ok(false)
    }

    fn recover_port_state<F>(
        &mut self, base: &[f64], rhs: &[f64], poll: &mut F,
    ) -> Result<bool, PreparedStepError>
    where
        F: FnMut() -> Result<(), PreparedStepError>,
    {
        let rows = self.sparse.as_ref().expect("indexed port Schur");
        let (&scalar, retained) = self.solution.split_last().expect("scalar border");
        for (&column, &value) in self.retained.iter().zip(retained) {
            self.candidate[column] = value;
        }
        for (p, leaf) in self.leaves.iter().enumerate() {
            poll()?;
            let mut input = [0.0; 2];
            for (entry, &row) in input.iter_mut().zip(leaf.equations()) {
                let coefficients = &base[row * self.n..][..self.n];
                let mut value = rhs[row] - self.scaled_left[row] * scalar;
                for &column in rows.row(row) {
                    // The diagonal is factored and the remaining columns are
                    // retained or earlier by the original exact layout check.
                    if self.owner[column] != p {
                        value -= coefficients[column] * self.candidate[column];
                    }
                }
                *entry = value;
            }
            let mut state = [0.0; 2];
            if self.leaf_lu[p].solve_factored_into(&input[..leaf.width], &mut state[..leaf.width]).is_err() {
                return Ok(false);
            }
            for (&column, value) in leaf.coordinates().iter().zip(state) {
                self.candidate[column] = value;
            }
        }
        Ok(true)
    }

    fn port_schur_residual<F>(
        &mut self, base: &[f64], rhs: &[f64], poll: &mut F,
    ) -> Result<bool, PreparedStepError>
    where
        F: FnMut() -> Result<(), PreparedStepError>,
    {
        let rows = self.sparse.as_ref().expect("indexed port Schur");
        let scalar = self.solution[self.solution.len() - 1];
        let (last, retained) = self.rhs.split_last_mut().expect("scalar residual");
        let mut rounded = true;
        for (defect, &row) in retained.iter_mut().zip(&self.retained_rows) {
            poll()?;
            let coefficients = &base[row * self.n..][..self.n];
            let border = self.scaled_left[row] * scalar;
            let mut dot = border;
            let mut magnitude = rhs[row].abs() + border.abs();
            for &column in rows.row(row) {
                let value = coefficients[column] * self.candidate[column];
                dot += value;
                magnitude += value.abs();
            }
            *defect = rhs[row] - dot;
            rounded &= defect.abs() <= ROUNDING_TARGET * magnitude;
        }
        // Every eliminated state contributes to the scalar equation as well
        // as to the retained mechanical equations.
        let mut dot = 0.0;
        let mut magnitude = scalar.abs();
        for (&right, &state) in self.scaled_right.iter().zip(&self.candidate) {
            let value = right * state;
            dot += value;
            magnitude += value.abs();
        }
        *last = dot - scalar;
        Ok(rounded && last.abs() <= ROUNDING_TARGET * magnitude)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_la::LuWorkspace;

    const N: usize = 128;

    fn problem() -> (Condensation, Vec<f64>, Vec<f64>) {
        let mut plan = Condensation::with_pivots(N, &[[0, 1], [2, 3]], &[[4, 5], [6, 7]]).unwrap();
        let mut base = vec![0.0; N * N];
        for j in 0..N {
            base[j * N + j] = 1.0;
        }
        for (q, p) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
            base[q * N + p] = -0.07;
            base[p * N + q] = 0.09;
        }
        for (pole, port, coupling) in [(5, 1, 0.08), (5, 3, -0.056), (7, 1, 0.01), (7, 3, 0.024)] {
            base[pole * N + port] = -coupling;
            base[port * N + pole] = coupling;
        }
        plan.left[..8].copy_from_slice(&[0.02, -0.03, 0.0, 0.01, 0.08, 0.0, -0.06, 0.04]);
        plan.right[..8].copy_from_slice(&[0.20, -0.08, 0.10, 0.0, 0.12, -0.04, 0.07, 0.16]);
        let rhs = (0..N).map(|j| (j as f64 + 1.0) / N as f64).collect();
        (plan, base, rhs)
    }

    #[test]
    fn port_action_recovers_the_full_corrected_state_after_pole_changes() {
        let (mut plan, mut base, rhs) = problem();
        assert_eq!(plan.port_pole_start(&(4..8)), Some(2));
        assert_eq!(plan.port_pole_start(&(5..9)), None);
        for diagonal in [1.01, 1.19] {
            base[5 * N + 5] = diagonal;
            assert!(plan.sparse.as_mut().unwrap().prepare(&base, N).unwrap());
            assert!(plan.try_port_schur(2, &base, &rhs, &mut || Ok(())).unwrap());

            let mut full = base.clone();
            for (row, &left) in full.chunks_exact_mut(N).zip(&plan.left) {
                for (value, &right) in row.iter_mut().zip(&plan.right) {
                    *value += left * right;
                }
            }
            let mut expected = vec![0.0; N];
            LuWorkspace::new(N).unwrap().solve_into(&full, &rhs, &mut expected).unwrap();
            for (&actual, expected) in plan.candidate.iter().zip(expected) {
                assert!((actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs().max(1.0));
            }
        }
    }

    #[test]
    fn port_action_polls_inside_the_sparse_iteration_and_refuses_divergence() {
        let (mut plan, mut base, rhs) = problem();
        assert!(plan.sparse.as_mut().unwrap().prepare(&base, N).unwrap());
        let mut polls = 0;
        let result = plan.try_port_schur(2, &base, &rhs, &mut || {
            polls += 1;
            if polls == 200 { Err(PreparedStepError::Cancelled) } else { Ok(()) }
        });
        assert_eq!(result, Err(PreparedStepError::Cancelled));
        assert!(plan.try_port_schur(2, &base, &rhs, &mut || Ok(())).unwrap());

        base[5 * N + 1] = -20.0;
        base[N + 5] = 20.0;
        assert!(plan.sparse.as_mut().unwrap().prepare(&base, N).unwrap());
        assert!(!plan.try_port_schur(2, &base, &rhs, &mut || Ok(())).unwrap());
        let mut direct = vec![0.0; N];
        assert!(plan.solve(&base, &rhs, &mut direct, &mut || Ok(())).unwrap());
        assert!(direct.iter().all(|x| x.is_finite()));
    }
}
