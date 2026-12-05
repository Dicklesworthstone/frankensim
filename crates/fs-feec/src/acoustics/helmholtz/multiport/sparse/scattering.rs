//! Sparse power-wave scattering with a scaled Robin border.
//!
//! For d = omega*rho and B the normalized physical trace columns, pressure
//! obeys A p = i d B Q. With auxiliary coordinates x = -i sqrt(d R) Q,
//! C = B sqrt(d/R), and positive diagonal R, the symmetric complex system is
//! [A C; C^T iI][p;x] = [0;2 sqrt(d) a]. The sparse real embedding retains
//! every original pressure coordinate and only adds one complex unknown per
//! port. The pressure and flow satisfy P + R Q = 2 sqrt(R) a.

use super::{
    PreparedSparseInterior, SparseInteriorError, SparseInteriorMultiport, SparseInteriorResponse,
    finite, invalid, poll,
};
use fs_math::{c64::C64, det};
use fs_sparse::{Coo, direct::FactorStats};

/// Reusable factor of one frequency's original pressure system with Robin
/// reference loads. A port-coupled unloaded cavity pole is admitted when the
/// loaded system is regular.
pub struct PreparedSparseScattering<'m, 'f, 'c> {
    operator: PreparedSparseInterior<'m, 'f, 'c>,
    roots: Vec<f64>,
    root_omega_rho: f64,
}

impl<'f, 'c> SparseInteriorMultiport<'f, 'c> {
    /// Factor spatial pressure and its positive real Robin references before
    /// recovering the incident power waves. Flows point into the cavity.
    pub fn prepare_scattering(
        &self,
        frequency_hz: f64,
        reference_resistance: &[f64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<PreparedSparseScattering<'_, 'f, 'c>, SparseInteriorError> {
        poll(cancelled)?;
        if reference_resistance.len() != self.loads.len()
            || reference_resistance
                .iter()
                .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err(invalid("interior power-wave reference resistance").into());
        }
        let roots: Vec<_> = reference_resistance
            .iter()
            .copied()
            .map(det::sqrt)
            .collect();
        let operator = self.prepare_system(frequency_hz, Some(&roots), cancelled)?;
        let root_omega_rho = det::sqrt(operator.omega_rho);
        Ok(PreparedSparseScattering {
            operator,
            roots,
            root_omega_rho,
        })
    }

    pub(super) fn add_robin_border(
        &self,
        builder: &mut Coo,
        omega_rho: f64,
        roots: &[f64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), SparseInteriorError> {
        let root_omega_rho = det::sqrt(omega_rho);
        for (port, (load, &root)) in self.loads.iter().zip(roots).enumerate() {
            poll(cancelled)?;
            let coupling_scale = root_omega_rho / root;
            let flow_scale = root_omega_rho.recip() / root;
            if !coupling_scale.is_finite()
                || coupling_scale <= 0.0
                || !flow_scale.is_finite()
                || flow_scale <= 0.0
            {
                return Err(invalid("sparse Robin reference scaling is unrepresentable").into());
            }
            let border = 2 * (self.fe.ndof() + port);
            builder.push(border, border + 1, -1.0);
            builder.push(border + 1, border, -1.0);
            for &(dof, weight) in load {
                let coefficient = weight * coupling_scale;
                if !coefficient.is_finite() || coefficient == 0.0 {
                    return Err(invalid("sparse Robin coupling is unrepresentable").into());
                }
                let pressure = 2 * dof;
                builder.push(pressure, border, coefficient);
                builder.push(border, pressure, coefficient);
                builder.push(pressure + 1, border + 1, -coefficient);
                builder.push(border + 1, pressure + 1, -coefficient);
            }
        }
        Ok(())
    }
}

impl PreparedSparseScattering<'_, '_, '_> {
    /// Native factor statistics including the real embedding and Robin border.
    pub fn factor_stats(&self) -> &FactorStats {
        self.operator.factor_stats()
    }

    /// Resolve simultaneous incident waves `a=(P+RQ)/(2 sqrt(R))` with the
    /// retained factor. The residual uses a common scale for the real and
    /// imaginary parts of each complex equation, including the Robin rows.
    /// Wall work is evaluated on the recovered original pressure field.
    pub fn response(
        &self,
        incident: &[C64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SparseInteriorResponse, SparseInteriorError> {
        poll(cancelled)?;
        if incident.len() != self.roots.len() || incident.iter().any(|&a| !finite(a)) {
            return Err(invalid("interior incident wave shape or nonfinite value").into());
        }
        let n = self.operator.model.fe.ndof();
        let mut rhs = vec![0.0; self.operator.matrix.nrows()];
        let wave_scale = 2.0 * self.root_omega_rho;
        for (row, &wave) in rhs[2 * n..].chunks_exact_mut(2).zip(incident) {
            row[0] = wave_scale * wave.re;
            row[1] = -wave_scale * wave.im;
        }
        if rhs[2 * n..].iter().any(|value| !value.is_finite()) {
            return Err(invalid("sparse Robin incident wave overflow").into());
        }
        poll(cancelled)?;
        let mut solved = rhs.clone();
        self.operator.factor.solve_in_place(&mut solved);
        let backward_error = self.refine_loaded_solution(&rhs, &mut solved, cancelled)?;
        let inward_flow_m3_s: Vec<_> = solved[2 * n..]
            .chunks_exact(2)
            .zip(&self.roots)
            .map(|(aux, &root)| C64::new(-aux[1], aux[0]).scale(self.root_omega_rho.recip() / root))
            .collect();
        if inward_flow_m3_s.iter().any(|&flow| !finite(flow)) {
            return Err(invalid("sparse Robin flow recovery overflow").into());
        }
        self.operator
            .form_response(&inward_flow_m3_s, &solved, backward_error, cancelled)
    }

    fn refine_loaded_solution(
        &self,
        rhs: &[f64],
        solution: &mut [f64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<f64, SparseInteriorError> {
        for _ in 0..2 {
            match self.complex_backward_error(rhs, solution, cancelled) {
                Err(SparseInteriorError::Residual { .. }) => {}
                result => return result,
            }
            let mut correction = Vec::with_capacity(rhs.len());
            for (row, &load) in rhs.iter().enumerate() {
                poll(cancelled)?;
                correction.push(self.operator.row_residual(row, load, solution)?.0);
            }
            poll(cancelled)?;
            self.operator.factor.solve_in_place(&mut correction);
            for (value, change) in solution.iter_mut().zip(correction) {
                *value += change;
            }
        }
        self.complex_backward_error(rhs, solution, cancelled)
    }

    fn complex_backward_error(
        &self,
        rhs: &[f64],
        solution: &[f64],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<f64, SparseInteriorError> {
        let mut worst = 0.0_f64;
        for (index, load) in rhs.chunks_exact(2).enumerate() {
            poll(cancelled)?;
            let row = 2 * index;
            let (real, real_scale) = self.operator.row_residual(row, load[0], solution)?;
            let (imaginary, imaginary_scale) =
                self.operator.row_residual(row + 1, load[1], solution)?;
            let scale = real_scale.max(imaginary_scale).max(f64::MIN_POSITIVE);
            worst = worst.max(real.abs().max(imaginary.abs()) / scale);
        }
        self.operator.check_backward_error(worst)
    }

    /// Extract the full ordered power scattering matrix from the same factor.
    pub fn scattering(
        &self,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<C64>, SparseInteriorError> {
        let count = self.roots.len();
        let mut waves = vec![C64::ZERO; count];
        let mut matrix = vec![C64::ZERO; count * count];
        for column in 0..count {
            waves[column] = C64::ONE;
            let response = self.response(&waves, cancelled)?;
            for (row, &pressure) in response.field.pressure_pa.iter().enumerate() {
                let reflected = pressure.scale(self.roots[row].recip()) - waves[row];
                if !finite(reflected) {
                    return Err(invalid("sparse Robin reflected wave overflow").into());
                }
                matrix[row * count + column] = reflected;
            }
            waves[column] = C64::ZERO;
        }
        poll(cancelled)?;
        Ok(matrix)
    }
}
