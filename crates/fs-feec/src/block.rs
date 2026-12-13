//! Typed block operators, reversible skew-symmetric bulk operators, and
//! explicitly declared nonsymmetric / cross-coupled FEEC assemblies.
//!
//! Real coupled physics includes reversible skew terms (Hall conductivity
//! `σ_H (b × E)`, gyroscopic/Coriolis forces `ω × v`) and off-diagonal
//! cross-couplings (thermoelectric Seebeck/Peltier, piezoelectric, mixed
//! saddle `div`/`grad`, Faraday/Ampère). Those blocks MUST NOT pretend to be
//! symmetric positive-definite.
//!
//! Every [`TypedOperatorBlock`] verifies its declared [`OperatorSymmetry`] on
//! construction and carries explicit SI `entry_dims` and [`OrientationContract`].
//! [`TypedBlockOperator`] enforces row-wise SI dimensional closure across all
//! blocks (`block.entry_dims + col_space.field_dims == row_space.dual_dims`),
//! checks adjoint coupling parity (`+B^T` vs `-B^T`), and provides deterministic
//! block application and global CSR assembly without pretending skew or
//! cross-coupled blocks are SPD.

use crate::orientation::OrientationContract;
use crate::weighted::{
    WeightedAssemblyLimits, WeightedError, assemble_triplets, poll, validate_tensor,
};
use crate::weighted2::barycentric_moments;
use crate::whitney::ElementGeometry;
use fs_qty::Dims;
use fs_rep_mesh::{TetComplex, TriComplex2};
use fs_sparse::Csr;

/// Declared algebraic symmetry class of an operator block.
///
/// Verified structurally at construction time; an asymmetric or skew matrix is
/// refused if tagged `Spd` or `SymmetricSemidefinite`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperatorSymmetry {
    /// Square, bitwise symmetric, strictly positive diagonals (`A = A^T`, `x^T A x > 0`).
    Spd,
    /// Square, bitwise symmetric, nonnegative diagonals (`A = A^T`, `x^T A x >= 0`).
    SymmetricSemidefinite,
    /// Square, bitwise skew-symmetric (`A = -A^T`, zero diagonal, `x^T A x = 0`):
    /// reversible Hall, gyroscopic, Coriolis, and symplectic bulk operators.
    SkewSymmetric,
    /// Off-diagonal or rectangular cross-coupling block (paired with `±B^T` in a
    /// multi-field system such as piezoelectricity, thermoelectricity, or mixed Darcy).
    CrossCoupled,
    /// Explicitly nonsymmetric square block (for example `SPD + Skew` anisotropic
    /// Hall conductivity or advection-diffusion); never claims SPD.
    GeneralNonsymmetric,
}

/// Verified adjoint relationship between off-diagonal coupling blocks `(i, j)` and `(j, i)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CouplingParity {
    /// Symmetric-adjoint coupling `B_{ij} = +B_{ji}^T` (Onsager reciprocal, piezo, thermoelastic).
    SymmetricAdjoint,
    /// Skew-adjoint reversible coupling `B_{ij} = -B_{ji}^T` (gyroscopic, Maxwell, saddle).
    SkewAdjoint,
    /// Non-reciprocal / general coupling where `B_{ij}` is neither `+B_{ji}^T` nor `-B_{ji}^T`.
    NonReciprocal,
}

/// Cellwise 2-D skew-symmetric bulk weight `W = [[0, -g], [g, 0]]` on `TriComplex2` degree 1.
///
/// Acts on 2-D vector proxies as `u^T W v = g (u_y v_x - u_x v_y)` (for example
/// planar Hall conductivity or Coriolis coupling). Zero quadratic work (`u^T W u = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkewWeight2(pub f64);

/// Cellwise 3-D skew-symmetric bulk weight `W v = ω × v` on `TetComplex` degrees 1 and 2.
///
/// Defined by axial vector `ω = [ω_x, ω_y, ω_z]`. Acts on 3-D vector proxies as
/// `u · (ω × v)` (Hall / gyroscopic / Coriolis bulk pairing). Zero quadratic work.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkewWeight3(pub [f64; 3]);

/// Combined 2-D nonsymmetric bulk tensor `T = T_sym + [[0, -g], [g, 0]]`, with
/// `T_sym` certified SPD via outward-interval Schur pivots and `g` skew-reversible.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisoSkewWeight2 {
    /// Symmetric positive-definite dissipative/metric part.
    pub symmetric: [[f64; 2]; 2],
    /// Reversible skew-symmetric Hall/gyroscopic scalar `g`.
    pub skew: f64,
}

/// Combined 3-D nonsymmetric bulk tensor `T v = T_sym v + ω × v`, with
/// `T_sym` certified SPD via outward-interval Schur pivots and `ω` skew-reversible.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnisoSkewWeight3 {
    /// Symmetric positive-definite dissipative/metric part.
    pub symmetric: [[f64; 3]; 3],
    /// Reversible skew-symmetric axial vector `ω`.
    pub skew: [f64; 3],
}

/// One typed operator block with verified symmetry, SI dimensions, and orientation.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedOperatorBlock {
    matrix: Csr,
    symmetry: OperatorSymmetry,
    entry_dims: Dims,
    orientation: OrientationContract,
    symmetric_part_spd: bool,
}

impl TypedOperatorBlock {
    /// Construct and structurally verify a typed operator block.
    ///
    /// Refuses nonfinite entries, nonsquare matrices for square symmetry classes,
    /// asymmetric matrices tagged `Spd`/`SymmetricSemidefinite`, non-positive diagonals
    /// tagged `Spd`, and nonzero diagonals or non-antisymmetric pairs tagged `SkewSymmetric`.
    pub fn new(
        matrix: Csr,
        symmetry: OperatorSymmetry,
        entry_dims: Dims,
        orientation: OrientationContract,
        symmetric_part_spd: bool,
    ) -> Result<Self, WeightedError> {
        let nrows = matrix.nrows();
        let ncols = matrix.ncols();
        for r in 0..nrows {
            let (_, vals) = matrix.row(r);
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(WeightedError::NonFiniteEntry);
            }
        }
        match symmetry {
            OperatorSymmetry::Spd => {
                if nrows != ncols {
                    return Err(WeightedError::InvalidGeometry {
                        cell: 0,
                        reason: "SPD operator block must be square",
                    });
                }
                if !symmetric_part_spd {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: 0,
                        reason: "SPD block must declare symmetric_part_spd == true",
                    });
                }
                verify_bitwise_symmetric(&matrix)?;
                for r in 0..nrows {
                    if matrix.get(r, r) <= 0.0 {
                        return Err(WeightedError::InvalidCoefficient {
                            cell: r,
                            reason: "SPD block must have strictly positive diagonal entries",
                        });
                    }
                }
            }
            OperatorSymmetry::SymmetricSemidefinite => {
                if nrows != ncols {
                    return Err(WeightedError::InvalidGeometry {
                        cell: 0,
                        reason: "symmetric semidefinite block must be square",
                    });
                }
                verify_bitwise_symmetric(&matrix)?;
                for r in 0..nrows {
                    if matrix.get(r, r) < 0.0 {
                        return Err(WeightedError::InvalidCoefficient {
                            cell: r,
                            reason: "symmetric semidefinite block has negative diagonal entry",
                        });
                    }
                }
            }
            OperatorSymmetry::SkewSymmetric => {
                if nrows != ncols {
                    return Err(WeightedError::InvalidGeometry {
                        cell: 0,
                        reason: "skew-symmetric block must be square",
                    });
                }
                if symmetric_part_spd && nrows > 0 {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: 0,
                        reason: "nonzero skew-symmetric block has zero symmetric part and cannot claim symmetric_part_spd",
                    });
                }
                verify_bitwise_skew(&matrix)?;
            }
            OperatorSymmetry::CrossCoupled => {
                if symmetric_part_spd && nrows != ncols {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: 0,
                        reason: "rectangular cross-coupled block cannot claim symmetric_part_spd",
                    });
                }
            }
            OperatorSymmetry::GeneralNonsymmetric => {
                if nrows != ncols {
                    return Err(WeightedError::InvalidGeometry {
                        cell: 0,
                        reason: "GeneralNonsymmetric block must be square (use CrossCoupled for rectangular blocks)",
                    });
                }
            }
        }
        Ok(Self {
            matrix,
            symmetry,
            entry_dims,
            orientation,
            symmetric_part_spd,
        })
    }

    /// Underlying canonical CSR matrix.
    #[must_use]
    pub const fn matrix(&self) -> &Csr {
        &self.matrix
    }

    /// Verified algebraic symmetry classification.
    #[must_use]
    pub const fn symmetry(&self) -> OperatorSymmetry {
        self.symmetry
    }

    /// SI dimensions of each matrix entry.
    #[must_use]
    pub const fn entry_dims(&self) -> Dims {
        self.entry_dims
    }

    /// Orientation contract of the block's target/trial space.
    #[must_use]
    pub const fn orientation(&self) -> OrientationContract {
        self.orientation
    }

    /// Whether the symmetric part `(A + A^T)/2` was independently certified SPD at assembly.
    #[must_use]
    pub const fn symmetric_part_spd(&self) -> bool {
        self.symmetric_part_spd
    }

    /// SI dimensions of `A x` given input cochain dimensions `input_dims`.
    pub fn output_dims(&self, input_dims: Dims) -> Result<Dims, WeightedError> {
        self.entry_dims
            .checked_plus(input_dims)
            .ok_or(WeightedError::DimensionOverflow)
    }
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn verify_bitwise_symmetric(matrix: &Csr) -> Result<(), WeightedError> {
    for r in 0..matrix.nrows() {
        let (cols, vals) = matrix.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            if r != c {
                let transpose = matrix.get(c, r);
                if canonical_zero(v).to_bits() != canonical_zero(transpose).to_bits() {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: r,
                        reason: "matrix declared symmetric fails bitwise A[r,c] == A[c,r]",
                    });
                }
            }
        }
    }
    Ok(())
}

fn verify_bitwise_skew(matrix: &Csr) -> Result<(), WeightedError> {
    for r in 0..matrix.nrows() {
        let (cols, vals) = matrix.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            if r == c {
                if v != 0.0 {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: r,
                        reason: "skew-symmetric block must have zero diagonal entries",
                    });
                }
            } else {
                let transpose = matrix.get(c, r);
                if canonical_zero(v).to_bits() != canonical_zero(-transpose).to_bits() {
                    return Err(WeightedError::InvalidCoefficient {
                        cell: r,
                        reason: "matrix declared skew-symmetric fails bitwise A[r,c] == -A[c,r]",
                    });
                }
            }
        }
    }
    Ok(())
}

/// Assemble a bitwise skew-symmetric 2-D Hall/gyroscopic bulk operator on `TriComplex2`
/// degree-1 Whitney forms.
///
/// Exact closed-form barycentric moments integrate `∫ w_i^T [[0, -g], [g, 0]] w_j dV`
/// for both planar and axisymmetric metrics. Mirroring `(ei, ej, +v)` and `(ej, ei, -v)`
/// guarantees exact bitwise skew-symmetry (`M = -M^T`, zero diagonal, zero quadratic work).
pub fn weighted_skew_matrix_2d(
    complex: &TriComplex2,
    weights: &[SkewWeight2],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TypedOperatorBlock, WeightedError> {
    poll(cancelled)?;
    let cells = complex.faces().len();
    let dofs = complex.edges().len();
    let triplets = cells.checked_mul(6).ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if weights.len() != cells {
        return Err(WeightedError::CoefficientCount {
            expected: cells,
            actual: weights.len(),
        });
    }
    for (cell, &SkewWeight2(g)) in weights.iter().enumerate() {
        poll(cancelled)?;
        if !g.is_finite() {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "2-D skew weight must be finite",
            });
        }
    }
    let entry_dims = coefficient_dims
        .checked_plus(Dims([1, 0, 0, 0, 0, 0]))
        .ok_or(WeightedError::DimensionOverflow)?;
    let orientation = OrientationContract::primal_straight(2, 1)?;

    let mut entries = Vec::new();
    entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;

    for (cell, (&face, &SkewWeight2(g))) in complex.faces().iter().zip(weights).enumerate() {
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
        let moments = barycentric_moments(complex.metric(), points, area);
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
        let skew_pair = |u: [f64; 2], v: [f64; 2]| u[1].mul_add(v[0], -(u[0] * v[1]));
        for i in 0..3 {
            let (ei, p, q) = edges[i];
            for &(ej, r, s) in &edges[i + 1..] {
                let raw = g
                    * (moments[p][r] * skew_pair(grads[q], grads[s])
                        - moments[p][s] * skew_pair(grads[q], grads[r])
                        - moments[q][r] * skew_pair(grads[p], grads[s])
                        + moments[q][s] * skew_pair(grads[p], grads[r]));
                if !raw.is_finite() {
                    return Err(WeightedError::NonFiniteEntry);
                }
                let val = canonical_zero(raw);
                if val != 0.0 {
                    entries.push((ei, ej, val));
                    entries.push((ej, ei, -val));
                }
            }
        }
    }

    let matrix = assemble_triplets(dofs, entries, cancelled)?;
    TypedOperatorBlock::new(
        matrix,
        OperatorSymmetry::SkewSymmetric,
        entry_dims,
        orientation,
        false,
    )
}

/// Assemble a bitwise skew-symmetric 3-D Hall/gyroscopic bulk operator on `TetComplex`
/// Whitney vector forms (`degree` in `{1, 2}`).
///
/// Exact closed-form Whitney moments integrate `∫ w_i · (ω × w_j) dV` and emit
/// strictly mirrored `(row, col, +v)` / `(col, row, -v)` pairs with zero diagonal.
#[allow(clippy::too_many_lines)]
pub fn weighted_skew_matrix_3d(
    complex: &TetComplex,
    geo: &ElementGeometry,
    degree: u8,
    weights: &[SkewWeight3],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TypedOperatorBlock, WeightedError> {
    poll(cancelled)?;
    let off_pairs = match degree {
        1 => 30usize, // 6 * 5 off-diagonal entries per tet
        2 => 12usize, // 4 * 3 off-diagonal entries per tet
        _ => return Err(WeightedError::InvalidDegree(degree)),
    };
    let cells = complex.tets.len();
    let dofs = crate::cochain::cell_count(complex, degree);
    let triplets = cells
        .checked_mul(off_pairs)
        .ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if weights.len() != cells {
        return Err(WeightedError::CoefficientCount {
            expected: cells,
            actual: weights.len(),
        });
    }
    if geo.vol_signed.len() != cells || geo.grads.len() != cells || geo.gram.len() != cells {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "geometry arrays must match tetrahedra",
        });
    }
    for (cell, &SkewWeight3(omega)) in weights.iter().enumerate() {
        poll(cancelled)?;
        if omega.iter().any(|v| !v.is_finite()) {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "3-D skew axial vector must be finite",
            });
        }
    }
    let entry_dims = coefficient_dims
        .checked_plus(Dims([3 - 2 * degree as i8, 0, 0, 0, 0, 0]))
        .ok_or(WeightedError::DimensionOverflow)?;
    let orientation = OrientationContract::primal_straight(3, degree)?;

    let mut entries = Vec::new();
    entries
        .try_reserve_exact(triplets)
        .map_err(|_| WeightedError::Allocation)?;

    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0].mul_add(b[0], a[1].mul_add(b[1], a[2] * b[2]));
    let cross3 = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };

    for (cell, (&tet, &SkewWeight3(omega))) in complex.tets.iter().zip(weights).enumerate() {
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
        let s = |p: usize, q: usize| if p == q { vol / 10.0 } else { vol / 20.0 };
        let skew_pair = |u: [f64; 3], v: [f64; 3]| dot3(u, cross3(omega, v));
        let g = &geo.grads[cell];

        if degree == 1 {
            let mut locals = [(0usize, 0usize, 0usize); 6];
            let mut idx = 0;
            for p in 0..4 {
                for q in (p + 1)..4 {
                    let (gu, gv) = if tet[p] < tet[q] { (p, q) } else { (q, p) };
                    let edge = complex
                        .edges
                        .binary_search(&[tet[gu], tet[gv]])
                        .map_err(|_| WeightedError::InvalidGeometry {
                            cell,
                            reason: "tetrahedron edge is missing from canonical table",
                        })?;
                    locals[idx] = (edge, gu, gv);
                    idx += 1;
                }
            }
            let mut g_skew = [[0.0_f64; 4]; 4];
            for a in 0..4 {
                for b in a + 1..4 {
                    let val = skew_pair(g[a], g[b]);
                    g_skew[a][b] = val;
                    g_skew[b][a] = -val;
                }
            }
            for i in 0..6 {
                let (ei, a, b) = locals[i];
                for &(ej, cc, d) in &locals[i + 1..] {
                    let raw = s(a, cc).mul_add(
                        g_skew[b][d],
                        s(b, d).mul_add(
                            g_skew[a][cc],
                            -(s(a, d) * g_skew[b][cc]) - s(b, cc) * g_skew[a][d],
                        ),
                    );
                    if !raw.is_finite() {
                        return Err(WeightedError::NonFiniteEntry);
                    }
                    let val = canonical_zero(raw);
                    if val != 0.0 {
                        entries.push((ei, ej, val));
                        entries.push((ej, ei, -val));
                    }
                }
            }
        } else {
            let mut faces = [(0usize, [0usize; 3], [[0.0_f64; 3]; 3]); 4];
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
                faces[omit] = (
                    face,
                    [la, lb, lc],
                    [
                        cross3(g[lb], g[lc]),
                        cross3(g[lc], g[la]),
                        cross3(g[la], g[lb]),
                    ],
                );
            }
            for i in 0..4 {
                let (fi, li, ui) = faces[i];
                for &(fj, lj, uj) in &faces[i + 1..] {
                    let mut raw = 0.0_f64;
                    for p in 0..3 {
                        for q in 0..3 {
                            raw = (4.0 * s(li[p], lj[q])).mul_add(skew_pair(ui[p], uj[q]), raw);
                        }
                    }
                    if !raw.is_finite() {
                        return Err(WeightedError::NonFiniteEntry);
                    }
                    let val = canonical_zero(raw);
                    if val != 0.0 {
                        entries.push((fi, fj, val));
                        entries.push((fj, fi, -val));
                    }
                }
            }
        }
    }

    let matrix = assemble_triplets(dofs, entries, cancelled)?;
    TypedOperatorBlock::new(
        matrix,
        OperatorSymmetry::SkewSymmetric,
        entry_dims,
        orientation,
        false,
    )
}

/// Assemble a combined 2-D `SPD + Skew` Hall/gyroscopic operator on `TriComplex2` degree 1.
///
/// The symmetric part is certified SPD via interval Schur pivots; the returned block is
/// explicitly tagged [`OperatorSymmetry::GeneralNonsymmetric`] (NEVER `Spd`) with
/// `symmetric_part_spd() == true`.
pub fn weighted_aniso_skew_matrix_2d(
    complex: &TriComplex2,
    weights: &[AnisoSkewWeight2],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TypedOperatorBlock, WeightedError> {
    poll(cancelled)?;
    let cells = complex.faces().len();
    let dofs = complex.edges().len();
    let triplets = cells.checked_mul(9).ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if weights.len() != cells {
        return Err(WeightedError::CoefficientCount {
            expected: cells,
            actual: weights.len(),
        });
    }
    for (cell, w) in weights.iter().enumerate() {
        poll(cancelled)?;
        validate_tensor(&w.symmetric, cell)?;
        if !w.skew.is_finite() {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "2-D skew weight must be finite",
            });
        }
    }
    let sym_weights: Vec<_> = weights
        .iter()
        .map(|w| crate::weighted2::CellWeight2::Tensor(w.symmetric))
        .collect();
    let skew_weights: Vec<_> = weights.iter().map(|w| SkewWeight2(w.skew)).collect();
    let m_sym = crate::weighted2::weighted_mass_matrix_2d(
        complex,
        1,
        &sym_weights,
        coefficient_dims,
        limits,
        cancelled,
    )?;
    let m_skew =
        weighted_skew_matrix_2d(complex, &skew_weights, coefficient_dims, limits, cancelled)?;
    let combined = add_same_shape_csr(m_sym.matrix(), m_skew.matrix(), limits, cancelled)?;
    TypedOperatorBlock::new(
        combined,
        OperatorSymmetry::GeneralNonsymmetric,
        m_sym.entry_dims(),
        OrientationContract::primal_straight(2, 1)?,
        true,
    )
}

/// Assemble a combined 3-D `SPD + Skew` Hall/gyroscopic operator on `TetComplex`
/// (`degree` in `{1, 2}`).
///
/// Explicitly tagged [`OperatorSymmetry::GeneralNonsymmetric`] with
/// `symmetric_part_spd() == true`.
pub fn weighted_aniso_skew_matrix_3d(
    complex: &TetComplex,
    geo: &ElementGeometry,
    degree: u8,
    weights: &[AnisoSkewWeight3],
    coefficient_dims: Dims,
    limits: WeightedAssemblyLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<TypedOperatorBlock, WeightedError> {
    poll(cancelled)?;
    let local_entries = match degree {
        1 => 36usize,
        2 => 16usize,
        _ => return Err(WeightedError::InvalidDegree(degree)),
    };
    let cells = complex.tets.len();
    let dofs = crate::cochain::cell_count(complex, degree);
    let triplets = cells
        .checked_mul(local_entries)
        .ok_or(WeightedError::SizeOverflow)?;
    limits.check(cells, dofs, triplets)?;
    if weights.len() != cells {
        return Err(WeightedError::CoefficientCount {
            expected: cells,
            actual: weights.len(),
        });
    }
    for (cell, w) in weights.iter().enumerate() {
        poll(cancelled)?;
        validate_tensor(&w.symmetric, cell)?;
        if w.skew.iter().any(|v| !v.is_finite()) {
            return Err(WeightedError::InvalidCoefficient {
                cell,
                reason: "3-D skew axial vector must be finite",
            });
        }
    }
    let sym_weights: Vec<_> = weights
        .iter()
        .map(|w| crate::weighted::CellWeight::Tensor(w.symmetric))
        .collect();
    let skew_weights: Vec<_> = weights.iter().map(|w| SkewWeight3(w.skew)).collect();
    let m_sym = crate::weighted::weighted_mass_matrix(
        complex,
        geo,
        degree,
        &sym_weights,
        coefficient_dims,
        limits,
        cancelled,
    )?;
    let m_skew = weighted_skew_matrix_3d(
        complex,
        geo,
        degree,
        &skew_weights,
        coefficient_dims,
        limits,
        cancelled,
    )?;
    let combined = add_same_shape_csr(m_sym.matrix(), m_skew.matrix(), limits, cancelled)?;
    TypedOperatorBlock::new(
        combined,
        OperatorSymmetry::GeneralNonsymmetric,
        m_sym.entry_dims(),
        OrientationContract::primal_straight(3, degree)?,
        true,
    )
}

fn add_same_shape_csr(
    a: &Csr,
    b: &Csr,
    limits: WeightedAssemblyLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Csr, WeightedError> {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() || a.nrows() != a.ncols() {
        return Err(WeightedError::InvalidGeometry {
            cell: 0,
            reason: "CSR addition requires matching square shapes",
        });
    }
    let n = a.nrows();
    let total = a
        .nnz()
        .checked_add(b.nnz())
        .ok_or(WeightedError::SizeOverflow)?;
    if total > limits.max_triplets {
        return Err(WeightedError::LimitExceeded {
            resource: "combined CSR triplets",
            requested: total,
            limit: limits.max_triplets,
        });
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(total)
        .map_err(|_| WeightedError::Allocation)?;
    for r in 0..n {
        poll(cancelled)?;
        let (cols_a, vals_a) = a.row(r);
        for (&c, &v) in cols_a.iter().zip(vals_a) {
            entries.push((r, c, v));
        }
        let (cols_b, vals_b) = b.row(r);
        for (&c, &v) in cols_b.iter().zip(vals_b) {
            entries.push((r, c, v));
        }
    }
    assemble_triplets(n, entries, cancelled)
}

/// Declaration of one field block in a coupled multi-physics [`TypedBlockOperator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockSpaceSpec {
    /// Human-readable field slot name (for example `"temperature"` or `"electric_potential"`).
    pub name: String,
    /// Number of discrete degrees of freedom in this block.
    pub ndof: usize,
    /// Physical SI dimensions of the primal trial field coordinates `x_i`.
    pub field_dims: Dims,
    /// Physical SI dimensions of the dual residual / test-functional rows `y_i`.
    pub dual_dims: Dims,
    /// Explicit primal/dual and straight/twisted orientation contract.
    pub orientation: OrientationContract,
}

/// One placed block inside a [`TypedBlockOperator`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedBlock {
    /// Target block-row index (`0..spaces.len()`).
    pub row_block: usize,
    /// Source block-column index (`0..spaces.len()`).
    pub col_block: usize,
    /// Verified operator block with declared symmetry and SI dimensions.
    pub block: TypedOperatorBlock,
}

/// Multi-field typed block operator preserving per-block symmetry and SI dimensions.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedBlockOperator {
    spaces: Vec<BlockSpaceSpec>,
    offsets: Vec<usize>,
    total_dofs: usize,
    blocks: Vec<PlacedBlock>,
}

impl TypedBlockOperator {
    /// Build and validate a multi-field block operator.
    ///
    /// Enforces:
    /// - valid block indices and exact `(row_space.ndof x col_space.ndof)` shapes;
    /// - no duplicate `(row_block, col_block)` entries;
    /// - exact SI dimensional balance `block.entry_dims + col_space.field_dims == row_space.dual_dims`;
    /// - bounded total DOFs and nonzeros against `limits`.
    pub fn new(
        spaces: Vec<BlockSpaceSpec>,
        blocks: Vec<PlacedBlock>,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, WeightedError> {
        poll(cancelled)?;
        let mut offsets = Vec::with_capacity(spaces.len());
        let mut total_dofs = 0usize;
        for space in &spaces {
            poll(cancelled)?;
            offsets.push(total_dofs);
            total_dofs = total_dofs
                .checked_add(space.ndof)
                .ok_or(WeightedError::SizeOverflow)?;
        }
        let mut total_nnz = 0usize;
        for (idx, placed) in blocks.iter().enumerate() {
            poll(cancelled)?;
            let row_space =
                spaces
                    .get(placed.row_block)
                    .ok_or(WeightedError::InvalidGeometry {
                        cell: idx,
                        reason: "block row index out of range",
                    })?;
            let col_space =
                spaces
                    .get(placed.col_block)
                    .ok_or(WeightedError::InvalidGeometry {
                        cell: idx,
                        reason: "block column index out of range",
                    })?;
            if placed.block.matrix().nrows() != row_space.ndof
                || placed.block.matrix().ncols() != col_space.ndof
            {
                return Err(WeightedError::InvalidGeometry {
                    cell: idx,
                    reason: "block matrix shape does not match declared block spaces",
                });
            }
            if blocks[..idx]
                .iter()
                .any(|p| p.row_block == placed.row_block && p.col_block == placed.col_block)
            {
                return Err(WeightedError::InvalidGeometry {
                    cell: idx,
                    reason: "duplicate (row_block, col_block) entry in TypedBlockOperator",
                });
            }
            let produced_dims = placed.block.output_dims(col_space.field_dims)?;
            if produced_dims != row_space.dual_dims {
                return Err(WeightedError::InvalidCoefficient {
                    cell: idx,
                    reason: "block SI output dimensions disagree with target row dual_dims",
                });
            }
            total_nnz = total_nnz
                .checked_add(placed.block.matrix().nnz())
                .ok_or(WeightedError::SizeOverflow)?;
        }
        limits.check(blocks.len(), total_dofs, total_nnz)?;
        Ok(Self {
            spaces,
            offsets,
            total_dofs,
            blocks,
        })
    }

    /// Declared field spaces in block order.
    #[must_use]
    pub fn spaces(&self) -> &[BlockSpaceSpec] {
        &self.spaces
    }

    /// Placed operator blocks.
    #[must_use]
    pub fn blocks(&self) -> &[PlacedBlock] {
        &self.blocks
    }

    /// Total coupled DOF count across all field blocks.
    #[must_use]
    pub const fn total_dofs(&self) -> usize {
        self.total_dofs
    }

    /// Starting global offset of field block `idx`.
    #[must_use]
    pub fn block_offset(&self, idx: usize) -> Option<usize> {
        self.offsets.get(idx).copied()
    }

    /// Look up the placed block at `(row_block, col_block)`.
    #[must_use]
    pub fn block_at(&self, row_block: usize, col_block: usize) -> Option<&TypedOperatorBlock> {
        self.blocks
            .iter()
            .find(|p| p.row_block == row_block && p.col_block == col_block)
            .map(|p| &p.block)
    }

    /// Apply the coupled block operator `y = A x` in deterministic block and row order.
    ///
    /// Publication into `y` is atomic: if any intermediate accumulation is nonfinite
    /// or scratch allocation fails, `y` is left untouched.
    pub fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), WeightedError> {
        if x.len() != self.total_dofs || y.len() != self.total_dofs {
            return Err(WeightedError::InvalidGeometry {
                cell: 0,
                reason: "block operator vector length does not match total_dofs",
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(WeightedError::NonFiniteEntry);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.total_dofs)
            .map_err(|_| WeightedError::Allocation)?;
        out.resize(self.total_dofs, 0.0);
        let max_row = self.spaces.iter().map(|s| s.ndof).max().unwrap_or(0);
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(max_row)
            .map_err(|_| WeightedError::Allocation)?;
        for placed in &self.blocks {
            let r_off = self.offsets[placed.row_block];
            let r_len = self.spaces[placed.row_block].ndof;
            let c_off = self.offsets[placed.col_block];
            let c_len = self.spaces[placed.col_block].ndof;
            scratch.clear();
            scratch.resize(r_len, 0.0);
            placed
                .block
                .matrix()
                .spmv(&x[c_off..c_off + c_len], &mut scratch);
            for (dst, &val) in out[r_off..r_off + r_len].iter_mut().zip(&scratch) {
                let sum = *dst + val;
                if !sum.is_finite() {
                    return Err(WeightedError::NonFiniteEntry);
                }
                *dst = sum;
            }
        }
        y.copy_from_slice(&out);
        Ok(())
    }

    /// Assemble the monolithic global square CSR matrix over all coupled spaces.
    pub fn to_global_csr(
        &self,
        limits: WeightedAssemblyLimits,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Csr, WeightedError> {
        poll(cancelled)?;
        let mut total_nnz = 0usize;
        for placed in &self.blocks {
            total_nnz = total_nnz
                .checked_add(placed.block.matrix().nnz())
                .ok_or(WeightedError::SizeOverflow)?;
        }
        limits.check(self.blocks.len(), self.total_dofs, total_nnz)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(total_nnz)
            .map_err(|_| WeightedError::Allocation)?;
        for placed in &self.blocks {
            poll(cancelled)?;
            let r_off = self.offsets[placed.row_block];
            let c_off = self.offsets[placed.col_block];
            let m = placed.block.matrix();
            for r in 0..m.nrows() {
                poll(cancelled)?;
                let (cols, vals) = m.row(r);
                for (&c, &v) in cols.iter().zip(vals) {
                    entries.push((r_off + r, c_off + c, v));
                }
            }
        }
        assemble_triplets(self.total_dofs, entries, cancelled)
    }

    /// Classify the off-diagonal coupling between blocks `i` and `j` (`i != j`)
    /// as [`CouplingParity::SymmetricAdjoint`] (`B_ij == +B_ji^T`),
    /// [`CouplingParity::SkewAdjoint`] (`B_ij == -B_ji^T`), or
    /// [`CouplingParity::NonReciprocal`].
    pub fn verify_coupling_parity(
        &self,
        i: usize,
        j: usize,
        tol: f64,
    ) -> Result<CouplingParity, WeightedError> {
        if i == j || i >= self.spaces.len() || j >= self.spaces.len() {
            return Err(WeightedError::InvalidGeometry {
                cell: 0,
                reason: "coupling parity requires two distinct valid block indices",
            });
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(WeightedError::InvalidCoefficient {
                cell: 0,
                reason: "coupling parity tolerance must be finite and nonnegative",
            });
        }
        let bij = self
            .block_at(i, j)
            .ok_or(WeightedError::InvalidGeometry {
                cell: i,
                reason: "missing off-diagonal block (i, j)",
            })?
            .matrix();
        let bji = self
            .block_at(j, i)
            .ok_or(WeightedError::InvalidGeometry {
                cell: j,
                reason: "missing conjugate off-diagonal block (j, i)",
            })?
            .matrix();

        let mut sym_err = 0.0_f64;
        let mut skew_err = 0.0_f64;
        let mut scale = 0.0_f64;

        for r in 0..bij.nrows() {
            let (cols, vals) = bij.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                let t = bji.get(c, r);
                scale = scale.max(v.abs()).max(t.abs());
                sym_err = sym_err.max((v - t).abs());
                skew_err = skew_err.max((v + t).abs());
            }
        }
        for r in 0..bji.nrows() {
            let (cols, vals) = bji.row(r);
            for (&c, &v) in cols.iter().zip(vals) {
                let t = bij.get(c, r);
                scale = scale.max(v.abs()).max(t.abs());
                sym_err = sym_err.max((t - v).abs());
                skew_err = skew_err.max((t + v).abs());
            }
        }
        let bound = tol * scale.max(1.0);
        if sym_err <= bound {
            Ok(CouplingParity::SymmetricAdjoint)
        } else if skew_err <= bound {
            Ok(CouplingParity::SkewAdjoint)
        } else {
            Ok(CouplingParity::NonReciprocal)
        }
    }

    /// Evaluate the exact quadratic form split `(total_quadratic, max_abs_skew_block_work)`
    /// for a coupled vector `x`. Every `SkewSymmetric` diagonal block contributes zero
    /// net quadratic power (`|x_i^T A_{ii} x_i| <= 1e-14 * scale`).
    pub fn quadratic_form_audit(&self, x: &[f64]) -> Result<(f64, f64), WeightedError> {
        let mut y = vec![0.0_f64; self.total_dofs];
        self.apply(x, &mut y)?;
        let total: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        let mut max_skew_work = 0.0_f64;
        for placed in &self.blocks {
            if placed.row_block == placed.col_block
                && placed.block.symmetry() == OperatorSymmetry::SkewSymmetric
            {
                let off = self.offsets[placed.row_block];
                let len = self.spaces[placed.row_block].ndof;
                let xi = &x[off..off + len];
                let mut yi = vec![0.0_f64; len];
                placed.block.matrix().spmv(xi, &mut yi);
                let work: f64 = xi.iter().zip(&yi).map(|(a, b)| a * b).sum();
                max_skew_work = max_skew_work.max(work.abs());
            }
        }
        if !total.is_finite() || !max_skew_work.is_finite() {
            return Err(WeightedError::NonFiniteEntry);
        }
        Ok((total, max_skew_work))
    }
}
