//! Reciprocal inertial and viscous reactions between two sets of ports.
//! Each owner already accounts for its own diagonal loads. This connection
//! supplies only the two transpose-related cross terms at one instant.

use super::{MAX_MECHANICAL_STATES, PhsError, cholesky};

/// Effort = inertance × acceleration + resistance × velocity.
/// For translation these coefficients are kg and kg/s. For mass-normalized
/// coordinates they are dimensionless and 1/s, respectively.
#[derive(Clone, Copy, Debug)]
pub struct LinearLoad {
    /// Coefficient of acceleration.
    pub inertance: f64,
    /// Coefficient of velocity.
    pub resistance: f64,
}

/// Generalized flow and its derivative at a common instant. The product
/// of velocity and its conjugate effort must be power in W.
#[derive(Clone, Copy, Debug, Default)]
pub struct PortMotion {
    /// Generalized velocity.
    pub velocity: f64,
    /// Time derivative of the same velocity.
    pub acceleration: f64,
}

/// A rectangular cross load, with its transpose implied by reciprocity.
/// The continuous mass and resistance forms must both be strictly positive.
/// This does not certify a time integrator or a lagged exchange of forces.
pub struct MutualLoad {
    rows: Vec<LinearLoad>,
    left: Vec<f64>,
    right: Vec<f64>,
}

impl MutualLoad {
    /// Prepare two diagonal self loads and a pair of rectangular matrices.
    /// Rows correspond to right ports, columns to left ports. Negative cross
    /// entries are meaningful, for example for a damper between two carriages.
    ///
    /// # Errors
    /// Refuses empty, ragged, nonfinite or unresolved forms. The rectangular
    /// storage budget is one dense `MAX_MECHANICAL_STATES` square per form.
    pub fn prepare(
        left: &[LinearLoad],
        right: &[LinearLoad],
        inertance: &[Vec<f64>],
        resistance: &[Vec<f64>],
    ) -> Result<Self, PhsError> {
        let (n, m) = (left.len(), right.len());
        if n == 0
            || m == 0
            || n.saturating_mul(m) > MAX_MECHANICAL_STATES.pow(2)
            || [inertance, resistance]
                .iter()
                .any(|a| a.len() != m || a.iter().any(|row| row.len() != n))
        {
            return Err(PhsError::Dimension {
                what: "mutual load dimensions or storage budget",
            });
        }
        // Scale both diagonal blocks to I. With B the scaled cross block,
        // the whole form is positive iff I - BBᵀ is positive. Factor only
        // the smaller Schur complement, even for a long bank of modes.
        let check = |cross: &[Vec<f64>], entry: fn(&LinearLoad) -> f64, what| {
            let refused = PhsError::Unadmitted { what };
            if !left
                .iter()
                .chain(right)
                .map(entry)
                .all(|x| x.is_finite() && x > 0.)
            {
                return Err(refused);
            }
            let (small, large) = (n.min(m), n.max(m));
            let mut b = vec![0.; n * m];
            for (j, row) in cross.iter().enumerate() {
                for (i, &x) in row.iter().enumerate() {
                    let y = x / entry(&left[i]).sqrt() / entry(&right[j]).sqrt();
                    if !(y.abs() < 1.) || (x != 0. && y == 0.) {
                        return Err(refused);
                    }
                    b[if m <= n { j * n + i } else { i * m + j }] = y;
                }
            }
            let mut schur = vec![0.; small * small];
            // Leave a roundoff margin for scaling, contraction and factorization.
            let margin = 16. * (n + m) as f64 * f64::EPSILON;
            for j in 0..small {
                for i in 0..=j {
                    let mut a = if i == j { 1. - margin } else { 0. };
                    for k in 0..large {
                        a -= b[j * large + k] * b[i * large + k];
                    }
                    schur[j * small + i] = a;
                }
            }
            cholesky(&schur, small).map(|_| ()).map_err(|_| refused)
        };
        check(
            inertance,
            |d| d.inertance,
            "unresolved or nonpositive mutual inertance",
        )?;
        check(
            resistance,
            |d| d.resistance,
            "unresolved or nonpositive mutual resistance",
        )?;
        let rows = inertance
            .iter()
            .flatten()
            .zip(resistance.iter().flatten())
            .map(|(&inertance, &resistance)| LinearLoad {
                inertance,
                resistance,
            })
            .collect();
        Ok(Self {
            rows,
            left: vec![0.; n],
            right: vec![0.; m],
        })
    }

    /// Signed cross coefficients, in the original right-by-left order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[LinearLoad]> {
        self.rows.chunks_exact(self.left.len())
    }

    /// Add reactions to both effort vectors without allocating. For cross
    /// matrices X and R the right reaction is −X a_left − R v_left and
    /// the left reaction uses the transposes and right motion.
    ///
    /// # Errors
    /// Shape or arithmetic failures leave both supplied vectors unchanged.
    pub fn add_reactions(
        &mut self,
        left: &[PortMotion],
        right: &[PortMotion],
        on_left: &mut [f64],
        on_right: &mut [f64],
    ) -> Result<(), PhsError> {
        if left.len() != self.left.len()
            || right.len() != self.right.len()
            || on_left.len() != left.len()
            || on_right.len() != right.len()
        {
            return Err(PhsError::Dimension {
                what: "mutual motion or effort count",
            });
        }
        self.left.copy_from_slice(on_left);
        self.right.copy_from_slice(on_right);
        for (j, row) in self.rows.chunks_exact(left.len()).enumerate() {
            for (i, z) in row.iter().enumerate() {
                self.right[j] -=
                    z.resistance * left[i].velocity + z.inertance * left[i].acceleration;
                self.left[i] -=
                    z.resistance * right[j].velocity + z.inertance * right[j].acceleration;
            }
        }
        if !self.left.iter().chain(&self.right).all(|x| x.is_finite()) {
            return Err(PhsError::Unadmitted {
                what: "nonfinite mutual reaction",
            });
        }
        on_left.copy_from_slice(&self.left);
        on_right.copy_from_slice(&self.right);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_carriages_exchange_equal_opposite_forces_and_store_relative_motion() {
        // Two carts (2 and 5 kg), each grounded through 1 N s/m. A 3 kg
        // inerter and 4 N s/m dashpot act on their relative displacement.
        let a = LinearLoad {
            inertance: 5.,
            resistance: 5.,
        };
        let b = LinearLoad {
            inertance: 8.,
            resistance: 5.,
        };
        let mut link = MutualLoad::prepare(&[a], &[b], &[vec![-3.]], &[vec![-4.]]).unwrap();
        let x = PortMotion {
            velocity: -2.,
            acceleration: 1.,
        };
        let y = PortMotion {
            velocity: 3.,
            acceleration: -4.,
        };
        // Include the diagonal contribution of the link on each cart.
        let mut f = [-3. * x.acceleration - 4. * x.velocity];
        let mut g = [-3. * y.acceleration - 4. * y.velocity];
        link.add_reactions(&[x], &[y], &mut f, &mut g).unwrap();
        assert_eq!((f[0], g[0]), (5., -5.));
        let dv = x.velocity - y.velocity;
        let stored_rate = 3. * dv * (x.acceleration - y.acceleration);
        assert_eq!(
            -(x.velocity * f[0] + y.velocity * g[0]),
            stored_rate + 4. * dv * dv
        );
    }

    #[test]
    fn g3_collective_instability_and_invalid_steps_refuse_in_both_orientations() {
        let d = LinearLoad {
            inertance: 1.,
            resistance: 1.,
        };
        for (n, m) in [(1, 2), (2, 1)] {
            let build = |x, r| {
                MutualLoad::prepare(
                    &vec![d; n],
                    &vec![d; m],
                    &vec![vec![x; n]; m],
                    &vec![vec![r; n]; m],
                )
            };
            // Every pair would pass on its own, yet 2 × 0.75² > 1.
            assert!(build(0.75, 0.).is_err());
            assert!(build(0., -0.75).is_err());
            let mut link = build(0.5, -0.25).unwrap();
            let mut x = vec![
                PortMotion {
                    velocity: 2.,
                    acceleration: 3.
                };
                n
            ];
            let y = vec![
                PortMotion {
                    velocity: 4.,
                    acceleration: -2.
                };
                m
            ];
            let (mut f, mut g) = (vec![1.; n], vec![2.; m]);
            x[n - 1].acceleration = f64::NAN;
            assert!(link.add_reactions(&x, &y, &mut f, &mut g).is_err());
            assert_eq!((&f, &g), (&vec![1.; n], &vec![2.; m]));
            x[n - 1].acceleration = 3.;
            link.add_reactions(&x, &y, &mut f, &mut g).unwrap();
            assert_eq!(f, vec![1. + 2. * m as f64; n]);
            assert_eq!(g, vec![2. - n as f64; m]);
        }
    }
}
