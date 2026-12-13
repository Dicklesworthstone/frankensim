//! Nonlinear state-dependent bulk Hodge/mass operators per Newton iterate.
//!
//! Covers isotropic vector-magnitude nonlinearities of the form
//! `W(v) = w(|v|^2) I` (for example saturable magnetic reluctivity `nu(|B|^2)`
//! in 2-D `A_z` or 3-D magnetostatics, or gradient-dependent conductivity
//! `k(|grad T|^2)` in nonlinear diffusion), assembling BOTH:
//!
//! 1. the secant Galerkin pairing `M_sec(x)` and nonlinear residual
//!    `r(x) = M_sec(x) x`; and
//! 2. the exact Fréchet derivative / Newton tangent matrix
//!    `J(x) = dr/dx`, integrating the differential tensor
//!    `W_tan(v) = w(|v|^2) I + 2 w'(|v|^2) (v ⊗ v)` with the SAME strictly
//!    positive quadrature rule as `r(x)`.
//!
//! Strong monotonicity requires `w(s) > 0` and `w(s) + 2 s w'(s) > 0` at every
//! sampled quadrature point; every differential tensor is also passed through
//! the outward-rounded interval Schur SPD gate [`crate::weighted::validate_tensor`].
//! Interface laws and history-dependent internal state variables stay outside
//! bulk Hodge operators (Doctrine Boundary D2).

use crate::highorder::simplex::duffy_quadrature;
use crate::orientation::OrientationContract;
use crate::weighted::{
    WeightedAssemblyLimits, WeightedError, WeightedMass, assemble_triplets, poll, validate_tensor,
};
use crate::whitney::ElementGeometry;
use fs_qty::Dims;
use fs_rep_mesh::{Metric2, TetComplex, TriComplex2};

/// Pointwise evaluation of a state-dependent isotropic scalar bulk law `w(|v|^2)`.
///
/// The physical constitutive flux is `q(v) = w(|v|^2) v`. Its exact Jacobian is
/// `Dq/Dv = w(|v|^2) I + 2 w'(|v|^2) (v ⊗ v)`, whose radial eigenvalue is the
/// differential slope `w(s) + 2 s w'(s)` (`s = |v|^2`) and whose transverse
/// eigenvalue is `w(s)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearScalarEval {
    /// Secant material coefficient `w(|v|^2)` (must be finite and strictly positive).
    pub secant: f64,
    /// Derivative `dw/d(|v|^2)` with respect to the squared Euclidean field magnitude.
    pub d_secant_d_norm_sq: f64,
}

impl NonlinearScalarEval {
    /// Radial differential slope `d(|v| w(|v|^2)) / d|v| = w(s) + 2 s w'(s)`.
    #[must_use]
    pub fn differential_slope(self, norm_sq: f64) -> f64 {
        (2.0 * norm_sq).mul_add(self.d_secant_d_norm_sq, self.secant)
    }

    /// Validate positivity and strong monotonicity at squared field norm `norm_sq >= 0`.
    pub fn validate(self, cell: usize, norm_sq: f64) -> Result<f64, WeightedError> {
        if !norm_sq.is_finite() || norm_sq < 0.0 {
            return Err(WeightedError::InvalidGeometry {
                cell,
                reason: "field norm squared must be finite and nonnegative",
            });
        }
        if !self.secant.is_finite() || self.secant <= 0.0 {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "nonlinear secant coefficient must be finite and strictly positive",
            });
        }
        if !self.d_secant_d_norm_sq.is_finite() {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "nonlinear coefficient derivative must be finite",
            });
        }
        let slope = self.differential_slope(norm_sq);
        if !slope.is_finite() || slope <= 0.0 {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "nonlinear constitutive law fails strong monotonicity (w + 2 s w' <= 0)",
            });
        }
        Ok(slope)
    }
}

/// Complete Newton-iterate assembly for a nonlinear bulk Hodge operator.
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearMassAssembly {
    /// Exact nonlinear residual vector `r(x) = M_sec(x) x` in dual test-functional coordinates.
    pub residual: Vec<f64>,
    /// Secant weighted mass/Hodge matrix `M_sec(x)` (bitwise symmetric SPD).
    pub secant: WeightedMass,
    /// Exact Fréchet tangent matrix `J(x) = dr/dx` (bitwise symmetric SPD).
    pub tangent: WeightedMass,
    /// Orientation contract of the primal trial cochain.
    pub orientation: OrientationContract,
    /// Maximum sampled squared vector magnitude `|v|^2` across all quadrature points.
    pub max_norm_sq: f64,
    /// Minimum sampled secant weight `w(|v|^2) > 0`.
    pub min_secant: f64,
    /// Minimum sampled differential slope `w(|v|^2) + 2 |v|^2 w'(|v|^2) > 0`
    /// (strong monotonicity witness for this iterate).
    pub min_differential_slope: f64,
    /// Strictly positive quadrature points evaluated per cell.
    pub quadrature_points_per_cell: usize,
}

/// Strictly positive 7-point degree-5 Radon/Dunavant quadrature rule on the reference
/// triangle. All weights are strictly positive and sum to `1.0`, so `∫_T f dA = A ∑ w_q f(λ_q)`
/// is exact through polynomial degree 5 (including axisymmetric `r * w_i · W · w_j`).
#[must_use]
pub(crate) fn triangle_positive_quad_deg5() -> [([f64; 3], f64); 7] {
    let s15 = fs_math::det::sqrt(15.0);
    let a1 = (6.0 - s15) / 21.0;
    let b1 = (9.0 + 2.0 * s15) / 21.0;
    let w1 = (155.0 - s15) / 1200.0;
    let a2 = (6.0 + s15) / 21.0;
    let b2 = (9.0 - 2.0 * s15) / 21.0;
    let w2 = (155.0 + s15) / 1200.0;
    let w0 = 9.0 / 40.0;
    let third = 1.0 / 3.0;
    [
        ([third, third, third], w0),
        ([b1, a1, a1], w1),
        ([a1, b1, a1], w1),
        ([a1, a1, b1], w1),
        ([b2, a2, a2], w2),
        ([a2, b2, a2], w2),
        ([a2, a2, b2], w2),
    ]
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0].mul_add(b[0], a[1] * b[1])
}

fn pair2(tensor: [[f64; 2]; 2], left: [f64; 2], right: [f64; 2]) -> f64 {
    left[0].mul_add(
        tensor[0][0].mul_add(right[0], tensor[0][1] * right[1]),
        left[1] * tensor[1][0].mul_add(right[0], tensor[1][1] * right[1]),
    )
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]))
}

const fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn pair3(tensor: [[f64; 3]; 3], left: [f64; 3], right: [f64; 3]) -> f64 {
    dot3(left, tensor.map(|row| dot3(row, right)))
}

/// Assemble nonlinear secant and exact Newton tangent Hodge operators for degree-1
/// Whitney forms on `TriComplex2` (planar or axisymmetric `Metric2`).
///
/// The primal cochain `state` has length `complex.edges().len()`. At each strictly
/// positive degree-5 quadrature point on each triangle, the physical Whitney 1-form
/// vector `v(λ)` is reconstructed, `law(cell, |v|^2)` is queried, strong monotonicity
/// and interval-SPD tangent positivity are verified, and both `secant` and `tangent`
/// matrices are assembled with exact bitwise symmetry and exact residual `r(x) = M_sec(x) x`.
#[allow(clippy::too_many_lines)]
pub fn assemble_nonlinear_mass_2d_degree1(
    complex: &TriComplex2,
    state: &[f64],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    law: &mut impl FnMut(usize, f64) -> Result<NonlinearScalarEval, WeightedError>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<NonlinearMassAssembly, WeightedError> {
    poll(cancelled)?;
    let cells = complex.faces().len();
    let dofs = complex.edges().len();
    let triplets = cells.checked_mul(9).ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if state.len() != dofs {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "2-D nonlinear 1-cochain length must match edge count",
        });
    }
    if state.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }
    let entry_dims = coefficient_dims
        .checked_plus(Dims([1, 0, 0, 0, 0, 0]))
        .ok_or(WeightedError::DimensionOverflow)?;
    let orientation = OrientationContract::primal_straight(2, 1)?;

    let quad = triangle_positive_quad_deg5();
    let mut secant_entries = Vec::new();
    let mut tangent_entries = Vec::new();
    secant_entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;
    tangent_entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;

    let mut max_norm_sq = 0.0_f64;
    let mut min_secant = f64::INFINITY;
    let mut min_differential_slope = f64::INFINITY;

    for (cell, &face) in complex.faces().iter().enumerate() {
        poll(cancelled)?;
        let points = face.map(|v| complex.vertices()[v as usize]);
        let [a, b, c] = points;
        let det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        let area = 0.5 * det.abs();
        if !area.is_finite() || area <= 0.0 {
            return Err(WeightedError::InvalidGeometry {
                cell,
                reason: "triangle area is not representable",
            });
        }
        let grads = [
            [(b[1] - c[1]) / det, (c[0] - b[0]) / det],
            [(c[1] - a[1]) / det, (a[0] - c[0]) / det],
            [(a[1] - b[1]) / det, (b[0] - a[0]) / det],
        ];
        if grads.iter().flatten().any(|v| !v.is_finite()) {
            return Err(WeightedError::InvalidGeometry {
                cell,
                reason: "triangle gradients are not representable",
            });
        }

        let mut edges = [(0usize, 0usize, 0usize); 3];
        for (idx, (p, q)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
            let (p, q) = if face[p] < face[q] { (p, q) } else { (q, p) };
            let edge = complex
                .edge_index(face[p], face[q])
                .ok_or(WeightedError::InvalidGeometry {
                    cell,
                    reason: "triangle edge is absent from the complex",
                })?;
            edges[idx] = (edge, p, q);
        }

        let mut local_sec = [[0.0_f64; 3]; 3];
        let mut local_tan = [[0.0_f64; 3]; 3];

        for &(lambda, wq) in &quad {
            poll(cancelled)?;
            let measure_factor = match complex.metric() {
                Metric2::Planar { thickness } => area * thickness * wq,
                Metric2::Axisymmetric { angular_span } => {
                    let r = lambda[0] * points[0][0]
                        + lambda[1] * points[1][0]
                        + lambda[2] * points[2][0];
                    if !r.is_finite() || r < 0.0 {
                        return Err(WeightedError::InvalidGeometry {
                            cell,
                            reason: "axisymmetric quadrature radius is invalid",
                        });
                    }
                    area * angular_span * r * wq
                }
            };
            if !measure_factor.is_finite() || measure_factor <= 0.0 {
                return Err(WeightedError::InvalidGeometry {
                    cell,
                    reason: "quadrature measure factor is not strictly positive",
                });
            }

            // Evaluate the 3 Whitney 1-form basis vectors w_i(lambda) = lambda_p g_q - lambda_q g_p.
            let mut basis = [[0.0_f64; 2]; 3];
            let mut v = [0.0_f64; 2];
            for (i, &(ei, p, q)) in edges.iter().enumerate() {
                let wi = [
                    lambda[p].mul_add(grads[q][0], -(lambda[q] * grads[p][0])),
                    lambda[p].mul_add(grads[q][1], -(lambda[q] * grads[p][1])),
                ];
                basis[i] = wi;
                let xi = state[ei];
                v[0] = xi.mul_add(wi[0], v[0]);
                v[1] = xi.mul_add(wi[1], v[1]);
            }
            let norm_sq = dot2(v, v);
            if !norm_sq.is_finite() || norm_sq < 0.0 {
                return Err(WeightedError::NonFiniteEntry);
            }
            let eval = law(cell, norm_sq)?;
            let slope = eval.validate(cell, norm_sq)?;
            max_norm_sq = max_norm_sq.max(norm_sq);
            min_secant = min_secant.min(eval.secant);
            min_differential_slope = min_differential_slope.min(slope);

            // Exact Fréchet differential tensor: W_tan = w I + 2 w' (v ⊗ v),
            // explicitly symmetrized on its off-diagonal entry (`2 * w' * v0 * v1`).
            let two_wp = 2.0 * eval.d_secant_d_norm_sq;
            let off = two_wp * v[0] * v[1];
            let w_tan = [
                [two_wp.mul_add(v[0] * v[0], eval.secant), off],
                [off, two_wp.mul_add(v[1] * v[1], eval.secant)],
            ];
            validate_tensor(&w_tan, cell)?;
            let tan_scale = w_tan
                .iter()
                .flatten()
                .fold(0.0_f64, |acc, val| acc.max(val.abs()));
            let w_tan_norm = w_tan.map(|row| row.map(|val| val / tan_scale));

            for i in 0..3 {
                for j in i..3 {
                    let s_val = (measure_factor * dot2(basis[i], basis[j])) * eval.secant;
                    let t_val = if eval.d_secant_d_norm_sq == 0.0 {
                        s_val
                    } else {
                        (measure_factor * pair2(w_tan_norm, basis[i], basis[j])) * tan_scale
                    };
                    if !s_val.is_finite() || !t_val.is_finite() {
                        return Err(WeightedError::NonFiniteEntry);
                    }
                    local_sec[i][j] += s_val;
                    local_tan[i][j] += t_val;
                }
            }
        }

        for i in 0..3 {
            let ei = edges[i].0;
            for j in i..3 {
                let ej = edges[j].0;
                let sv = local_sec[i][j];
                let tv = local_tan[i][j];
                if !sv.is_finite() || !tv.is_finite() {
                    return Err(WeightedError::NonFiniteEntry);
                }
                if i == j && (sv <= 0.0 || tv <= 0.0) {
                    return Err(WeightedError::InvalidCoefficient {
                        cell,
                        reason: "nonlinear diagonal entry is not representably positive",
                    });
                }
                secant_entries.push((ei, ej, sv));
                tangent_entries.push((ei, ej, tv));
                if ei != ej {
                    secant_entries.push((ej, ei, sv));
                    tangent_entries.push((ej, ei, tv));
                }
            }
        }
    }

    let secant_csr = assemble_triplets(dofs, secant_entries, cancelled)?;
    let tangent_csr = assemble_triplets(dofs, tangent_entries, cancelled)?;
    let mut residual = vec![0.0_f64; dofs];
    secant_csr.spmv(state, &mut residual);
    if residual.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }

    Ok(NonlinearMassAssembly {
        residual,
        secant: WeightedMass::from_matrix(secant_csr, 1, coefficient_dims, entry_dims),
        tangent: WeightedMass::from_matrix(tangent_csr, 1, coefficient_dims, entry_dims),
        orientation,
        max_norm_sq,
        min_secant: if cells == 0 { 0.0 } else { min_secant },
        min_differential_slope: if cells == 0 {
            0.0
        } else {
            min_differential_slope
        },
        quadrature_points_per_cell: quad.len(),
    })
}

/// Assemble nonlinear secant and exact Newton tangent Hodge operators for 3-D Whitney
/// vector forms (`degree` in `{1, 2}`) on `TetComplex`.
///
/// Uses the strictly positive order-3 Duffy tetrahedral rule (27 points, exact through
/// polynomial degree 5) so that constant coefficients match closed-form
/// [`crate::weighted::weighted_mass_matrix`] and nonlinear coefficients produce an
/// exact Fréchet derivative `J(x) = dr/dx` with interval-SPD differential tensors.
#[allow(clippy::too_many_lines)]
pub fn assemble_nonlinear_mass_3d(
    complex: &TetComplex,
    geo: &ElementGeometry,
    degree: u8,
    state: &[f64],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    law: &mut impl FnMut(usize, f64) -> Result<NonlinearScalarEval, WeightedError>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<NonlinearMassAssembly, WeightedError> {
    poll(cancelled)?;
    let local_count = match degree {
        1 => 6usize,
        2 => 4usize,
        _ => return Err(WeightedError::InvalidDegree(degree)),
    };
    let cells = complex.tets.len();
    let dofs = crate::cochain::cell_count(complex, degree);
    let triplets = cells
        .checked_mul(local_count * local_count)
        .ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if state.len() != dofs {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "3-D nonlinear cochain length must match k-cell count",
        });
    }
    if state.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }
    if geo.vol_signed.len() != cells || geo.grads.len() != cells || geo.gram.len() != cells {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "geometry arrays must match tetrahedra",
        });
    }
    let entry_dims = coefficient_dims
        .checked_plus(Dims([3 - 2 * degree as i8, 0, 0, 0, 0, 0]))
        .ok_or(WeightedError::DimensionOverflow)?;
    let orientation = OrientationContract::primal_straight(3, degree)?;

    let quad = duffy_quadrature(3);
    let mut secant_entries = Vec::new();
    let mut tangent_entries = Vec::new();
    secant_entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;
    tangent_entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;

    let mut max_norm_sq = 0.0_f64;
    let mut min_secant = f64::INFINITY;
    let mut min_differential_slope = f64::INFINITY;

    for (cell, &tet) in complex.tets.iter().enumerate() {
        poll(cancelled)?;
        let vol = geo.vol_signed[cell].abs();
        if !vol.is_finite()
            || vol == 0.0
            || geo.grads[cell].iter().flatten().any(|v| !v.is_finite())
        {
            return Err(WeightedError::InvalidGeometry {
                cell,
                reason: "nonfinite or degenerate element metrics",
            });
        }
        for i in 0..4 {
            if tet[i] as usize >= complex.vertex_count || tet[..i].contains(&tet[i]) {
                return Err(WeightedError::InvalidGeometry {
                    cell,
                    reason: "tetrahedron vertex is missing or repeated",
                });
            }
        }
        let g = &geo.grads[cell];

        // Resolve local-to-global indices and per-basis data.
        let mut global_ids = [0usize; 6];
        let mut edge_pairs = [(0usize, 0usize); 6];
        let mut face_locals = [[0usize; 3]; 4];
        let mut face_cross = [[[0.0_f64; 3]; 3]; 4];

        if degree == 1 {
            let mut idx = 0;
            for p in 0..4 {
                for q in (p + 1)..4 {
                    let (gu, gv) = if tet[p] < tet[q] { (p, q) } else { (q, p) };
                    let key = [tet[gu], tet[gv]];
                    let edge = complex.edges.binary_search(&key).map_err(|_| {
                        WeightedError::InvalidGeometry {
                            cell,
                            reason: "tetrahedron edge is missing from canonical table",
                        }
                    })?;
                    global_ids[idx] = edge;
                    edge_pairs[idx] = (gu, gv);
                    idx += 1;
                }
            }
        } else {
            for omit in 0..4 {
                let mut tri = [0u32; 3];
                let mut k = 0;
                for (i, &vert) in tet.iter().enumerate() {
                    if i != omit {
                        tri[k] = vert;
                        k += 1;
                    }
                }
                tri.sort_unstable();
                let face = complex.faces.binary_search(&tri).map_err(|_| {
                    WeightedError::InvalidGeometry {
                        cell,
                        reason: "tetrahedron face is missing from canonical table",
                    }
                })?;
                let la = tet.iter().position(|&x| x == tri[0]).ok_or(
                    WeightedError::InvalidGeometry {
                        cell,
                        reason: "face vertex absent from tetrahedron",
                    },
                )?;
                let lb = tet.iter().position(|&x| x == tri[1]).ok_or(
                    WeightedError::InvalidGeometry {
                        cell,
                        reason: "face vertex absent from tetrahedron",
                    },
                )?;
                let lc = tet.iter().position(|&x| x == tri[2]).ok_or(
                    WeightedError::InvalidGeometry {
                        cell,
                        reason: "face vertex absent from tetrahedron",
                    },
                )?;
                global_ids[omit] = face;
                face_locals[omit] = [la, lb, lc];
                face_cross[omit] = [
                    cross3(g[lb], g[lc]),
                    cross3(g[lc], g[la]),
                    cross3(g[la], g[lb]),
                ];
            }
        }

        let mut local_sec = [[0.0_f64; 6]; 6];
        let mut local_tan = [[0.0_f64; 6]; 6];

        for &(lambda, wq) in &quad {
            poll(cancelled)?;
            // `duffy_quadrature` weights sum to 1/6 (reference tet volume), so `6 * vol * wq`
            // is the physical quadrature weight summing to `vol`.
            let dv = 6.0 * vol * wq;
            let mut basis = [[0.0_f64; 3]; 6];
            let mut v = [0.0_f64; 3];

            if degree == 1 {
                for i in 0..6 {
                    let (a, b) = edge_pairs[i];
                    let wi = [
                        lambda[a].mul_add(g[b][0], -(lambda[b] * g[a][0])),
                        lambda[a].mul_add(g[b][1], -(lambda[b] * g[a][1])),
                        lambda[a].mul_add(g[b][2], -(lambda[b] * g[a][2])),
                    ];
                    basis[i] = wi;
                    let xi = state[global_ids[i]];
                    for c in 0..3 {
                        v[c] = xi.mul_add(wi[c], v[c]);
                    }
                }
            } else {
                for i in 0..4 {
                    let [la, lb, lc] = face_locals[i];
                    let u = &face_cross[i];
                    let wi = [
                        2.0 * (lambda[la] * u[0][0] + lambda[lb] * u[1][0] + lambda[lc] * u[2][0]),
                        2.0 * (lambda[la] * u[0][1] + lambda[lb] * u[1][1] + lambda[lc] * u[2][1]),
                        2.0 * (lambda[la] * u[0][2] + lambda[lb] * u[1][2] + lambda[lc] * u[2][2]),
                    ];
                    basis[i] = wi;
                    let xi = state[global_ids[i]];
                    for c in 0..3 {
                        v[c] = xi.mul_add(wi[c], v[c]);
                    }
                }
            }

            let norm_sq = dot3(v, v);
            if !norm_sq.is_finite() || norm_sq < 0.0 {
                return Err(WeightedError::NonFiniteEntry);
            }
            let eval = law(cell, norm_sq)?;
            let slope = eval.validate(cell, norm_sq)?;
            max_norm_sq = max_norm_sq.max(norm_sq);
            min_secant = min_secant.min(eval.secant);
            min_differential_slope = min_differential_slope.min(slope);

            let two_wp = 2.0 * eval.d_secant_d_norm_sq;
            let o01 = two_wp * v[0] * v[1];
            let o02 = two_wp * v[0] * v[2];
            let o12 = two_wp * v[1] * v[2];
            let w_tan = [
                [two_wp.mul_add(v[0] * v[0], eval.secant), o01, o02],
                [o01, two_wp.mul_add(v[1] * v[1], eval.secant), o12],
                [o02, o12, two_wp.mul_add(v[2] * v[2], eval.secant)],
            ];
            validate_tensor(&w_tan, cell)?;
            let tan_scale = w_tan
                .iter()
                .flatten()
                .fold(0.0_f64, |acc, val| acc.max(val.abs()));
            let w_tan_norm = w_tan.map(|row| row.map(|val| val / tan_scale));

            for i in 0..local_count {
                for j in i..local_count {
                    let s_val = (dv * dot3(basis[i], basis[j])) * eval.secant;
                    let t_val = if eval.d_secant_d_norm_sq == 0.0 {
                        s_val
                    } else {
                        (dv * pair3(w_tan_norm, basis[i], basis[j])) * tan_scale
                    };
                    if !s_val.is_finite() || !t_val.is_finite() {
                        return Err(WeightedError::NonFiniteEntry);
                    }
                    local_sec[i][j] += s_val;
                    local_tan[i][j] += t_val;
                }
            }
        }

        for i in 0..local_count {
            let gi = global_ids[i];
            for j in i..local_count {
                let gj = global_ids[j];
                let sv = local_sec[i][j];
                let tv = local_tan[i][j];
                if !sv.is_finite() || !tv.is_finite() {
                    return Err(WeightedError::NonFiniteEntry);
                }
                if i == j && (sv <= 0.0 || tv <= 0.0) {
                    return Err(WeightedError::InvalidCoefficient {
                        cell,
                        reason: "nonlinear diagonal entry is not representably positive",
                    });
                }
                secant_entries.push((gi, gj, sv));
                tangent_entries.push((gi, gj, tv));
                if gi != gj {
                    secant_entries.push((gj, gi, sv));
                    tangent_entries.push((gj, gi, tv));
                }
            }
        }
    }

    let secant_csr = assemble_triplets(dofs, secant_entries, cancelled)?;
    let tangent_csr = assemble_triplets(dofs, tangent_entries, cancelled)?;
    let mut residual = vec![0.0_f64; dofs];
    secant_csr.spmv(state, &mut residual);
    if residual.iter().any(|v| !v.is_finite()) {
        return Err(WeightedError::NonFiniteEntry);
    }

    Ok(NonlinearMassAssembly {
        residual,
        secant: WeightedMass::from_matrix(secant_csr, degree, coefficient_dims, entry_dims),
        tangent: WeightedMass::from_matrix(tangent_csr, degree, coefficient_dims, entry_dims),
        orientation,
        max_norm_sq,
        min_secant: if cells == 0 { 0.0 } else { min_secant },
        min_differential_slope: if cells == 0 {
            0.0
        } else {
            min_differential_slope
        },
        quadrature_points_per_cell: quad.len(),
    })
}
