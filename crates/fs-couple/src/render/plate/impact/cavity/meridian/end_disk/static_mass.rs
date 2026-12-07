use super::super::cancelled;
use super::{DiskQuadrature, ImpactError, MeridianCavity, invalid};
use core::f64::consts::{PI, TAU};
use fs_exec::CancelGate;
use fs_la::factor::{FactorRunError, cholesky_cancellable};

impl MeridianCavity {
    pub(super) fn residual_disk_mass(
        &self,
        disk: &DiskQuadrature,
        maximum_terms: usize,
        gate: &CancelGate,
    ) -> Result<Vec<f64>, ImpactError> {
        let shapes = &disk.structure.shapes;
        let ports = shapes.len();
        let families = 2 * self.maximum_azimuthal_order + 1;
        if disk
            .positions
            .len()
            .checked_mul(ports)
            .and_then(|terms| terms.checked_mul(families))
            .is_none_or(|terms| terms > maximum_terms)
        {
            return Err(invalid(
                "end disk static mass exceeds its quadrature budget",
            ));
        }
        let points = disk
            .positions
            .iter()
            .map(|&point| {
                cancelled(gate)?;
                self.point_weights(point)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut added_mass = vec![0.0; ports * ports];
        for order in 0..=self.maximum_azimuthal_order {
            cancelled(gate)?;
            let (stiffness, mass, indices) = self.pencil(order, gate)?;
            let n = indices.len();
            let mut local_index = vec![None; self.nodes.len()];
            for (i, &node) in indices.iter().enumerate() {
                local_index[node] = Some(i);
            }

            // A compatible axisymmetric load has one arbitrary constant.
            // Drop one pressure coordinate to select its gauge.
            let pinned = usize::from(order == 0);
            let principal: Vec<f64>;
            let matrix = if pinned == 1 {
                principal = stiffness
                    .chunks_exact(n)
                    .skip(1)
                    .flat_map(|row| row[1..].iter().copied())
                    .collect();
                &principal
            } else {
                &stiffness
            };
            let factor = cholesky_cancellable(matrix, n - pinned, || gate.is_requested()).map_err(
                |error| match error {
                    FactorRunError::Cancelled => ImpactError::Cancelled,
                    FactorRunError::Factor(_) => {
                        invalid("end disk static pressure factor is not positive definite")
                    }
                },
            )?;
            let scale = self.medium.rho0 / (self.scale * if order == 0 { TAU } else { PI });
            if !scale.is_finite() || scale <= 0.0 {
                return Err(invalid(
                    "end disk static pressure mass scale is unrepresentable",
                ));
            }
            for sine in [false, true]
                .into_iter()
                .take(if order == 0 { 1 } else { 2 })
            {
                let mut loads = vec![vec![0.0; n]; ports];
                for (point, weights) in points.iter().enumerate() {
                    cancelled(gate)?;
                    let (cosine_weight, sine_weight) = weights.angular_weights(order);
                    let area = disk.areas[point] * if sine { sine_weight } else { cosine_weight };
                    for (shape, load) in shapes.iter().zip(&mut loads) {
                        let weight = area * shape[point];
                        for (&node, &barycentric) in
                            weights.triangle.iter().zip(&weights.barycentric)
                        {
                            if let Some(index) = local_index[node] {
                                load[index] += weight * barycentric;
                            }
                        }
                    }
                }

                // Deflate retained modes in the pressure mass metric before
                // forming the quadratic form. In order zero the uniform
                // pressure is processed last, making the load compatible.
                for mode in self
                    .modes
                    .iter()
                    .rev()
                    .filter(|mode| mode.azimuthal_order == order && mode.sine == sine)
                {
                    cancelled(gate)?;
                    let pressure: Vec<_> = indices.iter().map(|&i| mode.coefficients[i]).collect();
                    let weighted: Vec<_> = mass
                        .chunks_exact(n)
                        .map(|row| dot(row, &pressure))
                        .collect();
                    let norm = dot(&pressure, &weighted);
                    if !norm.is_finite() || norm <= 0.0 {
                        return Err(invalid("end disk static pressure norm overflow"));
                    }
                    for load in &mut loads {
                        let amplitude = dot(load, &pressure) / norm;
                        for (entry, &weight) in load.iter_mut().zip(&weighted) {
                            *entry -= amplitude * weight;
                        }
                    }
                }

                let mut response = vec![0.0; n - pinned];
                for (j, load) in loads.iter().enumerate() {
                    cancelled(gate)?;
                    response.copy_from_slice(&load[pinned..]);
                    factor.solve(&mut response);
                    for (i, test) in loads[..=j].iter().enumerate() {
                        added_mass[i * ports + j] += scale * dot(&test[pinned..], &response);
                        added_mass[j * ports + i] = added_mass[i * ports + j];
                    }
                }
            }
        }
        if added_mass.iter().any(|value| !value.is_finite()) {
            return Err(invalid("end disk static added mass overflow"));
        }
        cancelled(gate)?;
        Ok(added_mass)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
