//! Coarse-cage interpolated deformables (`flex_interp`, K5): tensor-product
//! Lagrange solid cages (`order ∈ {1, 2, 3}`) and Coons Transfinite
//! Interpolation (TFI) boundary-driven shell cages.
//!
//! Mirrors and generalizes MuJoCo 4.x `flex_interp` (`engine_core_util.c:902-1045`,
//! `engine_util_misc.c:1114-1275`) so a high-resolution collision/visual mesh
//! (hundreds to thousands of vertices on a soft gripper pad, silicone bumper,
//! or flexible shell) is driven by a small coarse control lattice:
//!
//! - **Solid mode** (`FlexInterpMode::Solid { order }`): every lattice node
//!   `(i, j, k)` in `(cx*order + 1) × (cy*order + 1) × (cz*order + 1)` is an
//!   independent 3D DOF; each mesh vertex is a fixed linear combination of its
//!   active cell's `(order + 1)³` Lagrange basis nodes (`8`, `27`, or `64`).
//! - **Shell TFI mode** (`FlexInterpMode::ShellTfi { order }`): only boundary
//!   lattice nodes are independent DOFs; every interior node `(i, j, k)` is
//!   completed deterministically in-place by the 26-term Coons Transfinite
//!   Interpolation (6 face, 12 edge, 8 corner terms) from the boundary nodes.
//! - **Exact virtual-work duality**: vertex prolongation `x_v = W q` and force
//!   restriction `f_q = Wᵀ f_v` (including Coons TFI boundary collapse) use the
//!   exact same basis/TFI weights, satisfying `⟨f_q, δq⟩ = ⟨f_v, δx_v⟩` to
//!   machine precision.
//! - **Empty-cell fallback**: supports non-convex bounding cages via an optional
//!   `cell_empty` mask, resolving any vertex in an empty cell deterministically
//!   to its nearest non-empty cell.
//! - **Deformation gradient**: exact analytic cell deformation gradient
//!   `F(p) = ∂x / ∂X` for coarse-cage continuum constitutive models.
//!
//! # Safety & Determinism
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_math::det;

/// Maximum number of basis nodes per cell (`(order + 1)³` for `order <= 3`).
pub const MAX_CELL_NODES: usize = 64;

/// Number of boundary terms in 3D Coons Transfinite Interpolation (6 faces + 12 edges + 8 corners).
pub const TFI_TERM_COUNT: usize = 26;

/// Refusal errors for [`FlexInterpCage`] construction and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum FlexInterpError {
    /// Interpolation order outside supported `1..=3` range.
    UnsupportedOrder {
        /// Supplied order.
        order: u8,
    },
    /// Zero cell count along an axis.
    ZeroCellCount {
        /// Cell counts `[cx, cy, cz]`.
        cell_counts: [usize; 3],
    },
    /// Invalid or degenerate bounding box (`max[a] <= min[a]` or non-finite).
    InvalidBounds {
        /// Axis index `0..3`.
        axis: usize,
        /// Lower bound.
        min: f64,
        /// Upper bound.
        max: f64,
    },
    /// `cell_empty` mask length mismatch or all cells marked empty.
    InvalidCellMask {
        /// Reason string.
        reason: &'static str,
    },
    /// Non-finite input coordinate, position, velocity, or force.
    NonFinite {
        /// Diagnostic field name.
        field: &'static str,
        /// Index of offending element.
        index: usize,
    },
    /// Input or output slice length mismatch.
    LengthMismatch {
        /// Diagnostic field name.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Cell index out of `0..total_cells()`.
    InvalidCellIndex {
        /// Supplied cell index.
        cell: usize,
        /// Total cell count.
        cell_count: usize,
    },
}

impl fmt::Display for FlexInterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOrder { order } => {
                write!(f, "unsupported flex_interp order {order} (supported: 1..=3)")
            }
            Self::ZeroCellCount { cell_counts } => {
                write!(f, "flex_interp cell_counts {cell_counts:?} must all be >= 1")
            }
            Self::InvalidBounds { axis, min, max } => {
                write!(
                    f,
                    "invalid flex_interp bounds on axis {axis}: min={min}, max={max}"
                )
            }
            Self::InvalidCellMask { reason } => {
                write!(f, "invalid flex_interp cell_empty mask: {reason}")
            }
            Self::NonFinite { field, index } => {
                write!(f, "non-finite value in {field}[{index}]")
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field}: expected length {expected}, got {actual}"),
            Self::InvalidCellIndex { cell, cell_count } => {
                write!(f, "cell index {cell} out of range 0..{cell_count}")
            }
        }
    }
}

impl std::error::Error for FlexInterpError {}

/// Coarse-cage interpolation topology mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexInterpMode {
    /// Solid lattice: all `(cx*order + 1) × (cy*order + 1) × (cz*order + 1)` nodes are independent DOFs.
    Solid {
        /// Lagrange polynomial degree (`1` = trilinear, `2` = triquadratic, `3` = tricubic).
        order: u8,
    },
    /// Boundary-driven shell cage (MuJoCo negative `flex_interp`): interior lattice nodes
    /// are exact 26-term Coons TFI interpolants of the boundary nodes.
    ShellTfi {
        /// Lagrange polynomial degree (`1..=3`).
        order: u8,
    },
}

impl FlexInterpMode {
    /// Polynomial interpolation order (`1..=3`).
    #[must_use]
    pub const fn order(self) -> u8 {
        match self {
            Self::Solid { order } | Self::ShellTfi { order } => order,
        }
    }

    /// Returns `true` when interior lattice nodes are driven by Coons TFI from the boundary.
    #[must_use]
    pub const fn is_shell_tfi(self) -> bool {
        matches!(self, Self::ShellTfi { .. })
    }

    /// Validate that `order ∈ 1..=3`.
    ///
    /// # Errors
    /// Refuses orders `0` or `> 3`.
    pub const fn validate(self) -> Result<(), FlexInterpError> {
        let order = self.order();
        if order < 1 || order > 3 {
            return Err(FlexInterpError::UnsupportedOrder { order });
        }
        Ok(())
    }
}

/// Evaluate 1D Lagrange nodal basis function `φ_i^{(order)}(s)` on uniform
/// nodes `t_j = j / order` for `order ∈ {1, 2, 3}` and `i ∈ 0..=order`.
#[must_use]
pub fn lagrange_phi_1d(s: f64, i: usize, order: u8) -> f64 {
    match order {
        1 => match i {
            0 => 1.0 - s,
            1 => s,
            _ => 0.0,
        },
        2 => match i {
            // Exact MuJoCo `mju_flexPhi(s, i, 2)` polynomial evaluation order.
            0 => 2.0 * s * s - 3.0 * s + 1.0,
            1 => 4.0 * (s - s * s),
            2 => 2.0 * s * s - s,
            _ => 0.0,
        },
        3 => {
            // Uniform cubic nodes {0, 1/3, 2/3, 1}.
            let s1 = 3.0 * s - 1.0;
            let s2 = 3.0 * s - 2.0;
            let s3 = 3.0 * s - 3.0;
            match i {
                0 => -s1 * s2 * s3 / 6.0,
                1 => (3.0 * s) * s2 * s3 / 2.0,
                2 => -(3.0 * s) * s1 * s3 / 2.0,
                3 => (3.0 * s) * s1 * s2 / 6.0,
                _ => 0.0,
            }
        }
        _ => 0.0,
    }
}

/// Evaluate first derivative `dφ_i^{(order)} / ds` of the 1D Lagrange basis on
/// uniform nodes `t_j = j / order` for `order ∈ {1, 2, 3}`.
#[must_use]
pub fn lagrange_dphi_1d(s: f64, i: usize, order: u8) -> f64 {
    match order {
        1 => match i {
            0 => -1.0,
            1 => 1.0,
            _ => 0.0,
        },
        2 => match i {
            0 => 4.0 * s - 3.0,
            1 => 4.0 - 8.0 * s,
            2 => 4.0 * s - 1.0,
            _ => 0.0,
        },
        3 => {
            // Derivatives of cubic Lagrange basis on {0, 1/3, 2/3, 1}:
            // φ_0(s) = -4.5 s³ + 9 s² - 5.5 s + 1
            // φ_1(s) =  13.5 s³ - 22.5 s² + 9 s
            // φ_2(s) = -13.5 s³ + 18 s² - 4.5 s
            // φ_3(s) =  4.5 s³ - 4.5 s² + s
            let s2 = s * s;
            match i {
                0 => -13.5 * s2 + 18.0 * s - 5.5,
                1 => 40.5 * s2 - 45.0 * s + 9.0,
                2 => -40.5 * s2 + 36.0 * s - 4.5,
                3 => 13.5 * s2 - 9.0 * s + 1.0,
                _ => 0.0,
            }
        }
        _ => 0.0,
    }
}

/// Compute the 26-term Coons Transfinite Interpolation (TFI) boundary stencil
/// for interior lattice node `(i, j, k)` of an `nx × ny × nz` lattice
/// (`0 < i < nx - 1`, `0 < j < ny - 1`, `0 < k < nz - 1`).
///
/// Returns `(indices, weights)` where each `indices[q]` is a flat lattice node
/// index `i * ny * nz + j * nz + k` strictly on the lattice boundary and
/// `Σ_q weights[q] == 1.0`.
#[must_use]
pub fn coons_tfi_stencil(
    dims: [usize; 3],
    i: usize,
    j: usize,
    k: usize,
) -> ([usize; TFI_TERM_COUNT], [f64; TFI_TERM_COUNT]) {
    let [nx, ny, nz] = dims;
    let nyz = ny * nz;
    let s = (i as f64) / ((nx - 1) as f64);
    let t = (j as f64) / ((ny - 1) as f64);
    let u = (k as f64) / ((nz - 1) as f64);

    let ii = [0usize, nx - 1];
    let jj = [0usize, ny - 1];
    let kk = [0usize, nz - 1];
    let ws = [1.0 - s, s];
    let wt = [1.0 - t, t];
    let wu = [1.0 - u, u];

    let mut idx = [0usize; TFI_TERM_COUNT];
    let mut w = [0.0_f64; TFI_TERM_COUNT];
    let mut n = 0usize;

    // 6 face terms (+1).
    for a in 0..2 {
        idx[n] = ii[a] * nyz + j * nz + k;
        w[n] = ws[a];
        n += 1;

        idx[n] = i * nyz + jj[a] * nz + k;
        w[n] = wt[a];
        n += 1;

        idx[n] = i * nyz + j * nz + kk[a];
        w[n] = wu[a];
        n += 1;
    }

    // 12 edge terms (-1).
    for a in 0..2 {
        for b in 0..2 {
            idx[n] = i * nyz + jj[a] * nz + kk[b];
            w[n] = -wt[a] * wu[b];
            n += 1;

            idx[n] = ii[a] * nyz + j * nz + kk[b];
            w[n] = -ws[a] * wu[b];
            n += 1;

            idx[n] = ii[a] * nyz + jj[b] * nz + k;
            w[n] = -ws[a] * wt[b];
            n += 1;
        }
    }

    // 8 corner terms (+1).
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                idx[n] = ii[a] * nyz + jj[b] * nz + kk[c];
                w[n] = ws[a] * wt[b] * wu[c];
                n += 1;
            }
        }
    }

    (idx, w)
}

/// Precomputed binding of one mesh vertex to its active coarse-cage cell.
#[derive(Clone, Copy, Debug, PartialEq)]
struct VertexBinding {
    /// Active cell flat index `ci * cy * cz + cj * cz + ck`.
    cell: usize,
    /// Offset into `cage.weights` and `cage.node_indices` for this vertex's `(order+1)³` stencil.
    stencil_offset: usize,
    /// Number of basis entries in this vertex's stencil (`(order+1)³`).
    stencil_len: usize,
}

/// Compiled coarse-cage deformable interpolation map (`flex_interp`).
#[derive(Clone, Debug, PartialEq)]
pub struct FlexInterpCage {
    mode: FlexInterpMode,
    cell_counts: [usize; 3],
    node_dims: [usize; 3],
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    cell_empty: Vec<bool>,
    /// Flat lattice index -> boundary DOF index (`Some(bdof)` on boundary, `None` in interior).
    node_to_boundary: Vec<Option<usize>>,
    /// Boundary DOF index -> flat lattice index.
    boundary_to_node: Vec<usize>,
    /// Per-vertex active cell + Lagrange stencil slice.
    vertices: Vec<VertexBinding>,
    /// Flat CSR-like lattice node indices for all vertex stencils.
    vertex_node_indices: Vec<usize>,
    /// Flat CSR-like Lagrange basis weights for all vertex stencils.
    vertex_weights: Vec<f64>,
}

impl FlexInterpCage {
    /// Compile a coarse-cage interpolation map for `rest_vertices` enclosed by
    /// the axis-aligned reference box `[bounds_min, bounds_max]` partitioned
    /// into `cell_counts = [cx, cy, cz]` cells.
    ///
    /// When `cell_empty` is `Some(mask)`, `mask.len()` must equal `cx * cy * cz`
    /// with at least one `false` (non-empty) cell; any vertex whose natural cell
    /// is empty resolves deterministically to the nearest non-empty cell.
    ///
    /// # Errors
    /// Refuses unsupported order, zero cell counts, degenerate or non-finite
    /// bounds, malformed `cell_empty`, or non-finite vertex positions.
    pub fn new(
        mode: FlexInterpMode,
        cell_counts: [usize; 3],
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
        cell_empty: Option<&[bool]>,
        rest_vertices: &[[f64; 3]],
    ) -> Result<Self, FlexInterpError> {
        mode.validate()?;
        if cell_counts[0] == 0 || cell_counts[1] == 0 || cell_counts[2] == 0 {
            return Err(FlexInterpError::ZeroCellCount { cell_counts });
        }
        for axis in 0..3 {
            let lo = bounds_min[axis];
            let hi = bounds_max[axis];
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(FlexInterpError::InvalidBounds {
                    axis,
                    min: lo,
                    max: hi,
                });
            }
        }
        let total_cells = cell_counts[0] * cell_counts[1] * cell_counts[2];
        let empty_vec = match cell_empty {
            Some(mask) => {
                if mask.len() != total_cells {
                    return Err(FlexInterpError::InvalidCellMask {
                        reason: "cell_empty length does not equal cx * cy * cz",
                    });
                }
                if mask.iter().all(|&e| e) {
                    return Err(FlexInterpError::InvalidCellMask {
                        reason: "all cells are marked empty",
                    });
                }
                mask.to_vec()
            }
            None => vec![false; total_cells],
        };

        let order = mode.order() as usize;
        let node_dims = [
            cell_counts[0] * order + 1,
            cell_counts[1] * order + 1,
            cell_counts[2] * order + 1,
        ];
        let total_nodes = node_dims[0] * node_dims[1] * node_dims[2];
        let [nx, ny, nz] = node_dims;
        let mut node_to_boundary = Vec::with_capacity(total_nodes);
        let mut boundary_to_node = Vec::new();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let is_boundary =
                        i == 0 || i + 1 == nx || j == 0 || j + 1 == ny || k == 0 || k + 1 == nz;
                    if is_boundary {
                        let bidx = boundary_to_node.len();
                        boundary_to_node.push(i * ny * nz + j * nz + k);
                        node_to_boundary.push(Some(bidx));
                    } else {
                        node_to_boundary.push(None);
                    }
                }
            }
        }

        let npc = (order + 1) * (order + 1) * (order + 1);
        let mut vertices = Vec::with_capacity(rest_vertices.len());
        let mut vertex_node_indices = Vec::with_capacity(rest_vertices.len() * npc);
        let mut vertex_weights = Vec::with_capacity(rest_vertices.len() * npc);

        let mut tmp_nodes = [0usize; MAX_CELL_NODES];
        let mut tmp_weights = [0.0_f64; MAX_CELL_NODES];

        for (v_idx, &pos) in rest_vertices.iter().enumerate() {
            for coord in pos {
                if !coord.is_finite() {
                    return Err(FlexInterpError::NonFinite {
                        field: "flex_interp.rest_vertices",
                        index: v_idx,
                    });
                }
            }
            let unit = [
                (pos[0] - bounds_min[0]) / (bounds_max[0] - bounds_min[0]),
                (pos[1] - bounds_min[1]) / (bounds_max[1] - bounds_min[1]),
                (pos[2] - bounds_min[2]) / (bounds_max[2] - bounds_min[2]),
            ];
            let cell = resolve_active_cell(unit, cell_counts, &empty_vec);
            let count = eval_cell_basis_into(
                unit,
                cell_counts,
                node_dims,
                mode.order(),
                cell,
                &mut tmp_nodes,
                &mut tmp_weights,
            );
            let offset = vertex_node_indices.len();
            vertex_node_indices.extend_from_slice(&tmp_nodes[..count]);
            vertex_weights.extend_from_slice(&tmp_weights[..count]);
            vertices.push(VertexBinding {
                cell,
                stencil_offset: offset,
                stencil_len: count,
            });
        }

        Ok(Self {
            mode,
            cell_counts,
            node_dims,
            bounds_min,
            bounds_max,
            cell_empty: empty_vec,
            node_to_boundary,
            boundary_to_node,
            vertices,
            vertex_node_indices,
            vertex_weights,
        })
    }

    /// Interpolation mode (`Solid` or `ShellTfi`).
    #[must_use]
    pub const fn mode(&self) -> FlexInterpMode {
        self.mode
    }

    /// Number of cells `[cx, cy, cz]`.
    #[must_use]
    pub const fn cell_counts(&self) -> [usize; 3] {
        self.cell_counts
    }

    /// Lattice node dimensions `[nx, ny, nz]`.
    #[must_use]
    pub const fn node_dims(&self) -> [usize; 3] {
        self.node_dims
    }

    /// Bounding box `(min, max)` of the coarse lattice in local rest coordinates `[m]`.
    #[must_use]
    pub const fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        (self.bounds_min, self.bounds_max)
    }

    /// Per-cell empty mask (`len == total_cells()`).
    #[must_use]
    pub fn cell_empty(&self) -> &[bool] {
        &self.cell_empty
    }

    /// Returns `true` iff lattice node `nid` lies on the outer lattice boundary.
    #[must_use]
    pub fn is_boundary_node(&self, nid: usize) -> bool {
        self.node_to_boundary.get(nid).is_some_and(Option::is_some)
    }

    /// Total number of lattice nodes `nx * ny * nz`.
    #[must_use]
    pub const fn total_node_count(&self) -> usize {
        self.node_dims[0] * self.node_dims[1] * self.node_dims[2]
    }

    /// Number of independent boundary lattice nodes (all nodes when `nx <= 2 || ny <= 2 || nz <= 2`).
    #[must_use]
    pub fn boundary_node_count(&self) -> usize {
        self.boundary_to_node.len()
    }

    /// Number of independent control nodes: `total_node_count()` for `Solid`,
    /// `boundary_node_count()` for `ShellTfi`.
    #[must_use]
    pub fn independent_node_count(&self) -> usize {
        if self.mode.is_shell_tfi() {
            self.boundary_node_count()
        } else {
            self.total_node_count()
        }
    }

    /// Number of compiled mesh vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Total number of coarse cells `cx * cy * cz`.
    #[must_use]
    pub const fn total_cells(&self) -> usize {
        self.cell_counts[0] * self.cell_counts[1] * self.cell_counts[2]
    }

    /// Active cell index cached for vertex `vertex_idx`.
    #[must_use]
    pub fn vertex_active_cell(&self, vertex_idx: usize) -> Option<usize> {
        self.vertices.get(vertex_idx).map(|v| v.cell)
    }

    /// Generate the undeformed rest-configuration coordinates `[x, y, z]` of
    /// every lattice node in flat `(i * ny * nz + j * nz + k)` order.
    #[must_use]
    pub fn rest_lattice_nodes(&self) -> Vec<[f64; 3]> {
        let [nx, ny, nz] = self.node_dims;
        let mut nodes = Vec::with_capacity(nx * ny * nz);
        let dx = (self.bounds_max[0] - self.bounds_min[0]) / ((nx - 1) as f64);
        let dy = (self.bounds_max[1] - self.bounds_min[1]) / ((ny - 1) as f64);
        let dz = (self.bounds_max[2] - self.bounds_min[2]) / ((nz - 1) as f64);
        for i in 0..nx {
            let x = self.bounds_min[0] + (i as f64) * dx;
            for j in 0..ny {
                let y = self.bounds_min[1] + (j as f64) * dy;
                for k in 0..nz {
                    let z = self.bounds_min[2] + (k as f64) * dz;
                    nodes.push([x, y, z]);
                }
            }
        }
        nodes
    }

    /// Extract the boundary-only subset of a full lattice vector (for `ShellTfi`).
    ///
    /// # Errors
    /// Refuses slice length mismatch against [`Self::total_node_count`].
    pub fn extract_boundary_nodes(
        &self,
        full_nodes: &[[f64; 3]],
    ) -> Result<Vec<[f64; 3]>, FlexInterpError> {
        if full_nodes.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.full_nodes",
                expected: self.total_node_count(),
                actual: full_nodes.len(),
            });
        }
        Ok(self
            .boundary_to_node
            .iter()
            .map(|&n| full_nodes[n])
            .collect())
    }

    /// Complete interior lattice nodes in-place via 26-term Coons Transfinite
    /// Interpolation when in [`FlexInterpMode::ShellTfi`] mode (no-op in `Solid` mode).
    ///
    /// Because interior nodes depend strictly on boundary nodes, the update is
    /// order-independent and executes with zero heap allocations.
    ///
    /// # Errors
    /// Refuses length mismatch against [`Self::total_node_count`].
    pub fn complete_tfi_nodes_in_place(
        &self,
        lattice_nodes: &mut [[f64; 3]],
    ) -> Result<(), FlexInterpError> {
        if lattice_nodes.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.lattice_nodes",
                expected: self.total_node_count(),
                actual: lattice_nodes.len(),
            });
        }
        if !self.mode.is_shell_tfi() {
            return Ok(());
        }
        let [nx, ny, nz] = self.node_dims;
        if nx <= 2 || ny <= 2 || nz <= 2 {
            return Ok(());
        }
        let nyz = ny * nz;
        for i in 1..(nx - 1) {
            for j in 1..(ny - 1) {
                for k in 1..(nz - 1) {
                    let (idx, w) = coons_tfi_stencil(self.node_dims, i, j, k);
                    let mut r = [0.0; 3];
                    for q in 0..TFI_TERM_COUNT {
                        let p = lattice_nodes[idx[q]];
                        let wq = w[q];
                        r[0] += wq * p[0];
                        r[1] += wq * p[1];
                        r[2] += wq * p[2];
                    }
                    lattice_nodes[i * nyz + j * nz + k] = r;
                }
            }
        }
        Ok(())
    }

    /// Exact transpose adjoint of [`Self::complete_tfi_nodes_in_place`]: folds
    /// forces accumulated on interior lattice nodes back onto the boundary
    /// nodes using the identical 26-term Coons TFI weights and zeroes interior slots.
    ///
    /// No-op in [`FlexInterpMode::Solid`] mode. Zero heap allocations.
    ///
    /// # Errors
    /// Refuses length mismatch against [`Self::total_node_count`].
    pub fn scatter_tfi_forces_to_boundary_in_place(
        &self,
        lattice_forces: &mut [[f64; 3]],
    ) -> Result<(), FlexInterpError> {
        if lattice_forces.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.lattice_forces",
                expected: self.total_node_count(),
                actual: lattice_forces.len(),
            });
        }
        if !self.mode.is_shell_tfi() {
            return Ok(());
        }
        let [nx, ny, nz] = self.node_dims;
        if nx <= 2 || ny <= 2 || nz <= 2 {
            return Ok(());
        }
        let nyz = ny * nz;
        for i in 1..(nx - 1) {
            for j in 1..(ny - 1) {
                for k in 1..(nz - 1) {
                    let slot = i * nyz + j * nz + k;
                    let f_int = lattice_forces[slot];
                    if f_int == [0.0; 3] {
                        continue;
                    }
                    let (idx, w) = coons_tfi_stencil(self.node_dims, i, j, k);
                    for q in 0..TFI_TERM_COUNT {
                        let wq = w[q];
                        let dst = &mut lattice_forces[idx[q]];
                        dst[0] += wq * f_int[0];
                        dst[1] += wq * f_int[1];
                        dst[2] += wq * f_int[2];
                    }
                    lattice_forces[slot] = [0.0; 3];
                }
            }
        }
        Ok(())
    }

    /// Evaluate mesh vertex positions (or velocities) `vertices_out = W * lattice_nodes`
    /// with zero heap allocations.
    ///
    /// Caller must ensure `lattice_nodes` has already completed interior TFI
    /// nodes (via [`Self::complete_tfi_nodes_in_place`]) when in `ShellTfi` mode.
    ///
    /// # Errors
    /// Refuses slice length mismatches.
    pub fn eval_vertices_from_lattice_into(
        &self,
        lattice_nodes: &[[f64; 3]],
        vertices_out: &mut [[f64; 3]],
    ) -> Result<(), FlexInterpError> {
        if lattice_nodes.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.lattice_nodes",
                expected: self.total_node_count(),
                actual: lattice_nodes.len(),
            });
        }
        if vertices_out.len() != self.vertices.len() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.vertices_out",
                expected: self.vertices.len(),
                actual: vertices_out.len(),
            });
        }
        for (v_idx, bind) in self.vertices.iter().enumerate() {
            let start = bind.stencil_offset;
            let end = start + bind.stencil_len;
            let nodes = &self.vertex_node_indices[start..end];
            let weights = &self.vertex_weights[start..end];
            let mut acc = [0.0; 3];
            for (&nid, &w) in nodes.iter().zip(weights.iter()) {
                let p = lattice_nodes[nid];
                acc[0] += w * p[0];
                acc[1] += w * p[1];
                acc[2] += w * p[2];
            }
            vertices_out[v_idx] = acc;
        }
        Ok(())
    }

    /// Exact virtual-work adjoint force restriction: accumulates
    /// `lattice_forces_out += Wᵀ * vertex_forces` (and when in `ShellTfi` mode,
    /// folds interior forces back to boundary nodes if `collapse_tfi_to_boundary`
    /// is `true`). Zero heap allocations.
    ///
    /// # Errors
    /// Refuses slice length mismatches.
    pub fn scatter_vertex_forces_into(
        &self,
        vertex_forces: &[[f64; 3]],
        collapse_tfi_to_boundary: bool,
        lattice_forces_out: &mut [[f64; 3]],
    ) -> Result<(), FlexInterpError> {
        if vertex_forces.len() != self.vertices.len() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.vertex_forces",
                expected: self.vertices.len(),
                actual: vertex_forces.len(),
            });
        }
        if lattice_forces_out.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.lattice_forces_out",
                expected: self.total_node_count(),
                actual: lattice_forces_out.len(),
            });
        }
        for (v_idx, bind) in self.vertices.iter().enumerate() {
            let fv = vertex_forces[v_idx];
            if fv == [0.0; 3] {
                continue;
            }
            let start = bind.stencil_offset;
            let end = start + bind.stencil_len;
            let nodes = &self.vertex_node_indices[start..end];
            let weights = &self.vertex_weights[start..end];
            for (&nid, &w) in nodes.iter().zip(weights.iter()) {
                let dst = &mut lattice_forces_out[nid];
                dst[0] += w * fv[0];
                dst[1] += w * fv[1];
                dst[2] += w * fv[2];
            }
        }
        if collapse_tfi_to_boundary && self.mode.is_shell_tfi() {
            self.scatter_tfi_forces_to_boundary_in_place(lattice_forces_out)?;
        }
        Ok(())
    }

    /// Compute the exact contact weight stencil `(node_index, weight)` for an
    /// arbitrary reference-configuration point `rest_point`.
    ///
    /// In [`FlexInterpMode::ShellTfi`] mode, every interior node weight is
    /// automatically expanded through the 26-term Coons TFI stencil and merged
    /// onto boundary node indices (deterministic sorted order), so all returned
    /// indices refer strictly to independent control nodes and `Σ w == 1.0`.
    ///
    /// # Errors
    /// Refuses non-finite coordinates in `rest_point`.
    pub fn contact_point_stencil(
        &self,
        rest_point: [f64; 3],
    ) -> Result<Vec<(usize, f64)>, FlexInterpError> {
        for (axis, &c) in rest_point.iter().enumerate() {
            if !c.is_finite() {
                return Err(FlexInterpError::NonFinite {
                    field: "flex_interp.rest_point",
                    index: axis,
                });
            }
        }
        let unit = [
            (rest_point[0] - self.bounds_min[0]) / (self.bounds_max[0] - self.bounds_min[0]),
            (rest_point[1] - self.bounds_min[1]) / (self.bounds_max[1] - self.bounds_min[1]),
            (rest_point[2] - self.bounds_min[2]) / (self.bounds_max[2] - self.bounds_min[2]),
        ];
        let cell = resolve_active_cell(unit, self.cell_counts, &self.cell_empty);
        let mut nodes = [0usize; MAX_CELL_NODES];
        let mut weights = [0.0_f64; MAX_CELL_NODES];
        let count = eval_cell_basis_into(
            unit,
            self.cell_counts,
            self.node_dims,
            self.mode.order(),
            cell,
            &mut nodes,
            &mut weights,
        );

        let mut merged: BTreeMap<usize, f64> = BTreeMap::new();
        let [_, ny, nz] = self.node_dims;
        let nyz = ny * nz;
        for q in 0..count {
            let nid = nodes[q];
            let w = weights[q];
            if self.mode.is_shell_tfi() && self.node_to_boundary[nid].is_none() {
                let i = nid / nyz;
                let rem = nid % nyz;
                let j = rem / nz;
                let k = rem % nz;
                let (tfi_idx, tfi_w) = coons_tfi_stencil(self.node_dims, i, j, k);
                for t in 0..TFI_TERM_COUNT {
                    *merged.entry(tfi_idx[t]).or_insert(0.0) += w * tfi_w[t];
                }
            } else {
                *merged.entry(nid).or_insert(0.0) += w;
            }
        }
        Ok(merged
            .into_iter()
            .filter(|&(_, w)| w.abs() > 1.0e-15)
            .collect())
    }

    /// Evaluate the exact 3×3 deformation gradient `F = ∂x / ∂X` (row-major
    /// `F[row][col] = ∂x_row / ∂X_col`) at local cell coordinates `local ∈ [0, 1]³`
    /// inside coarse cell `cell`.
    ///
    /// # Errors
    /// Refuses out-of-range `cell`, non-finite `local`, or `lattice_nodes` length mismatch.
    pub fn eval_cell_deformation_gradient(
        &self,
        cell: usize,
        local: [f64; 3],
        lattice_nodes: &[[f64; 3]],
    ) -> Result<[[f64; 3]; 3], FlexInterpError> {
        if cell >= self.total_cells() {
            return Err(FlexInterpError::InvalidCellIndex {
                cell,
                cell_count: self.total_cells(),
            });
        }
        for (axis, &c) in local.iter().enumerate() {
            if !c.is_finite() {
                return Err(FlexInterpError::NonFinite {
                    field: "flex_interp.local",
                    index: axis,
                });
            }
        }
        if lattice_nodes.len() != self.total_node_count() {
            return Err(FlexInterpError::LengthMismatch {
                field: "flex_interp.lattice_nodes",
                expected: self.total_node_count(),
                actual: lattice_nodes.len(),
            });
        }

        let order_u8 = self.mode.order();
        let order = order_u8 as usize;
        let [cx, cy, cz] = self.cell_counts;
        let ci = cell / (cy * cz);
        let rem = cell % (cy * cz);
        let cj = rem / cz;
        let ck = rem % cz;

        // Chain rule scaling from local [0,1] cell coordinate to reference world coordinate X:
        // d(local_a) / d(X_a) = cell_counts[a] / (bounds_max[a] - bounds_min[a]).
        let inv_cell_size = [
            (cx as f64) / (self.bounds_max[0] - self.bounds_min[0]),
            (cy as f64) / (self.bounds_max[1] - self.bounds_min[1]),
            (cz as f64) / (self.bounds_max[2] - self.bounds_min[2]),
        ];

        let mut phi = [[0.0_f64; 4]; 3];
        let mut dphi = [[0.0_f64; 4]; 3];
        for axis in 0..3 {
            for a in 0..=order {
                phi[axis][a] = lagrange_phi_1d(local[axis], a, order_u8);
                dphi[axis][a] = lagrange_dphi_1d(local[axis], a, order_u8) * inv_cell_size[axis];
            }
        }

        let [_, ny, nz] = self.node_dims;
        let nyz = ny * nz;
        let gi0 = ci * order;
        let gj0 = cj * order;
        let gk0 = ck * order;

        let mut f_mat = [[0.0_f64; 3]; 3];
        for li in 0..=order {
            let p0 = phi[0][li];
            let dp0 = dphi[0][li];
            let ni = (gi0 + li) * nyz;
            for lj in 0..=order {
                let p1 = phi[1][lj];
                let dp1 = dphi[1][lj];
                let nij = ni + (gj0 + lj) * nz;
                for lk in 0..=order {
                    let p2 = phi[2][lk];
                    let dp2 = dphi[2][lk];
                    let g0 = dp0 * p1 * p2;
                    let g1 = p0 * dp1 * p2;
                    let g2 = p0 * p1 * dp2;
                    let x = lattice_nodes[nij + gk0 + lk];
                    for row in 0..3 {
                        f_mat[row][0] += x[row] * g0;
                        f_mat[row][1] += x[row] * g1;
                        f_mat[row][2] += x[row] * g2;
                    }
                }
            }
        }
        Ok(f_mat)
    }
}

fn resolve_active_cell(unit: [f64; 3], cell_counts: [usize; 3], cell_empty: &[bool]) -> usize {
    let [cx, cy, cz] = cell_counts;
    let nat = [
        ((unit[0] * (cx as f64)).floor() as isize).clamp(0, (cx as isize) - 1) as usize,
        ((unit[1] * (cy as f64)).floor() as isize).clamp(0, (cy as isize) - 1) as usize,
        ((unit[2] * (cz as f64)).floor() as isize).clamp(0, (cz as isize) - 1) as usize,
    ];
    let nat_idx = nat[0] * cy * cz + nat[1] * cz + nat[2];
    if !cell_empty[nat_idx] {
        return nat_idx;
    }

    // Nearest non-empty cell by squared Euclidean distance to the cell's [0,1]^3 box.
    let mut best_cell = 0usize;
    let mut best_dist_sq = f64::INFINITY;
    for ci in 0..cx {
        let lo_x = (ci as f64) / (cx as f64);
        let hi_x = ((ci + 1) as f64) / (cx as f64);
        let dx = if unit[0] < lo_x {
            lo_x - unit[0]
        } else if unit[0] > hi_x {
            unit[0] - hi_x
        } else {
            0.0
        };
        for cj in 0..cy {
            let lo_y = (cj as f64) / (cy as f64);
            let hi_y = ((cj + 1) as f64) / (cy as f64);
            let dy = if unit[1] < lo_y {
                lo_y - unit[1]
            } else if unit[1] > hi_y {
                unit[1] - hi_y
            } else {
                0.0
            };
            for ck in 0..cz {
                let idx = ci * cy * cz + cj * cz + ck;
                if cell_empty[idx] {
                    continue;
                }
                let lo_z = (ck as f64) / (cz as f64);
                let hi_z = ((ck + 1) as f64) / (cz as f64);
                let dz = if unit[2] < lo_z {
                    lo_z - unit[2]
                } else if unit[2] > hi_z {
                    unit[2] - hi_z
                } else {
                    0.0
                };
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_dist_sq {
                    best_dist_sq = d2;
                    best_cell = idx;
                }
            }
        }
    }
    best_cell
}

fn eval_cell_basis_into(
    unit: [f64; 3],
    cell_counts: [usize; 3],
    node_dims: [usize; 3],
    order_u8: u8,
    cell: usize,
    nodes_out: &mut [usize; MAX_CELL_NODES],
    weights_out: &mut [f64; MAX_CELL_NODES],
) -> usize {
    let order = order_u8 as usize;
    let [cx, cy, cz] = cell_counts;
    let ci = cell / (cy * cz);
    let rem = cell % (cy * cz);
    let cj = rem / cz;
    let ck = rem % cz;

    let local = [
        unit[0] * (cx as f64) - (ci as f64),
        unit[1] * (cy as f64) - (cj as f64),
        unit[2] * (cz as f64) - (ck as f64),
    ];

    let mut p = [[0.0_f64; 4]; 3];
    for axis in 0..3 {
        for a in 0..=order {
            p[axis][a] = lagrange_phi_1d(local[axis], a, order_u8);
        }
    }

    let [_, ny, nz] = node_dims;
    let nyz = ny * nz;
    let gi0 = ci * order;
    let gj0 = cj * order;
    let gk0 = ck * order;

    let mut count = 0usize;
    for li in 0..=order {
        let w0 = p[0][li];
        let ni = (gi0 + li) * nyz;
        for lj in 0..=order {
            let w01 = w0 * p[1][lj];
            let nij = ni + (gj0 + lj) * nz;
            for lk in 0..=order {
                nodes_out[count] = nij + gk0 + lk;
                weights_out[count] = w01 * p[2][lk];
                count += 1;
            }
        }
    }
    count
}

// ============================================================================
// Finite Cell Method (FCM) Cut-Cell Quadrature & Winding Number (MuJoCo 522203c)
// ============================================================================

/// Result of Finite Cell Method (FCM) cut-cell solid-fraction quadrature over a
/// coarse `cx × cy × cz` lattice embedding a closed/open triangle surface (`522203c`).
#[derive(Clone, Debug, PartialEq)]
pub struct FcmCellQuadrature {
    /// Solid volume fraction `alpha_c ∈ [0, 1]` per coarse cell (`len == cx*cy*cz`).
    pub cell_volume_fractions: Vec<f64>,
    /// Per-cell empty mask (`true` iff cell carries zero solid quadrature weight and
    /// contains no surface vertices; guaranteed at least one `false` cell).
    pub cell_empty: Vec<bool>,
    /// Per-lattice-node empty-cell auto-pin mask (`len == nx*ny*nz`): `true` iff every
    /// coarse cell incident to that lattice node is empty (`522203c` auto-pinning).
    pub empty_node_mask: Vec<bool>,
    /// Total solid volume fraction averaged across all cells (`Σ alpha_c / n_cells`).
    pub mean_volume_fraction: f64,
}

/// Evaluate the exact Van Oosterom--Strackee generalized winding number `w(p)` of
/// an oriented triangle mesh at query point `p` (`w ≈ +1` inside a closed outward-oriented
/// surface, `w ≈ -1` inside an inward-oriented surface, `w ≈ 0` outside).
#[must_use]
pub fn generalized_winding_number(
    point: [f64; 3],
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> f64 {
    let mut omega_sum = 0.0_f64;
    for &[ia, ib, ic] in triangles {
        let (Some(&va), Some(&vb), Some(&vc)) =
            (vertices.get(ia), vertices.get(ib), vertices.get(ic))
        else {
            continue;
        };
        let a = [va[0] - point[0], va[1] - point[1], va[2] - point[2]];
        let b = [vb[0] - point[0], vb[1] - point[1], vb[2] - point[2]];
        let c = [vc[0] - point[0], vc[1] - point[1], vc[2] - point[2]];
        let la = det::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        let lb = det::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        let lc = det::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        if la <= 1.0e-15 || lb <= 1.0e-15 || lc <= 1.0e-15 {
            continue;
        }
        let bc = [
            b[1] * c[2] - b[2] * c[1],
            b[2] * c[0] - b[0] * c[2],
            b[0] * c[1] - b[1] * c[0],
        ];
        let num = a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
        let ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let bc_dot = b[0] * c[0] + b[1] * c[1] + b[2] * c[2];
        let ca = c[0] * a[0] + c[1] * a[1] + c[2] * a[2];
        let denom = la * lb * lc + ab * lc + ca * lb + bc_dot * la;
        omega_sum += 2.0_f64 * det::atan2(num, denom);
    }
    omega_sum / (4.0_f64 * core::f64::consts::PI)
}

fn gauss_legendre_unit_interval(quad_order: usize) -> (&'static [f64], &'static [f64]) {
    // Nodes & weights mapped from [-1, 1] to [0, 1] (sum of weights == 1.0).
    static P1: [f64; 1] = [0.5];
    static W1: [f64; 1] = [1.0];
    static P2: [f64; 2] = [0.21132486540518713, 0.7886751345948129];
    static W2: [f64; 2] = [0.5, 0.5];
    static P3: [f64; 3] = [0.11270166537925831, 0.5, 0.8872983346207417];
    static W3: [f64; 3] = [0.2777777777777778, 0.4444444444444444, 0.2777777777777778];
    static P4: [f64; 4] = [
        0.06943184420297371,
        0.33000947820757187,
        0.6699905217924281,
        0.9305681557970263,
    ];
    static W4: [f64; 4] = [
        0.17392742256872692,
        0.3260725774312731,
        0.3260725774312731,
        0.17392742256872692,
    ];
    match quad_order {
        0 | 1 => (&P1, &W1),
        2 => (&P2, &W2),
        3 => (&P3, &W3),
        _ => (&P4, &W4),
    }
}

/// Compute Finite Cell Method (FCM) cut-cell solid volume fractions, empty-cell mask,
/// and empty-node auto-pinning mask for a triangle surface embedded inside a coarse
/// `cx × cy × cz` lattice (`MuJoCo 522203c`).
///
/// Each coarse cell is integrated by a `q × q × q` tensor-product Gauss--Legendre rule
/// (`q = quad_order.clamp(1, 4)`) evaluating the exact Van Oosterom--Strackee winding
/// number (`|w(p)| >= 0.5` = inside). When `surface_triangles` is empty or the surface
/// is open/non-volumetric (all quadrature fractions zero), falls back deterministically
/// to vertex-occupancy cells so open shells never mark all cells empty.
///
/// # Errors
/// Refuses invalid `mode`, zero `cell_counts`, or degenerate/non-finite bounds.
pub fn compute_fcm_cell_quadrature(
    mode: FlexInterpMode,
    cell_counts: [usize; 3],
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    surface_vertices: &[[f64; 3]],
    surface_triangles: &[[usize; 3]],
    quad_order: usize,
) -> Result<FcmCellQuadrature, FlexInterpError> {
    mode.validate()?;
    let [cx, cy, cz] = cell_counts;
    if cx == 0 || cy == 0 || cz == 0 {
        return Err(FlexInterpError::ZeroCellCount { cell_counts });
    }
    for axis in 0..3 {
        if !bounds_min[axis].is_finite()
            || !bounds_max[axis].is_finite()
            || bounds_max[axis] <= bounds_min[axis]
        {
            return Err(FlexInterpError::InvalidBounds {
                axis,
                min: bounds_min[axis],
                max: bounds_max[axis],
            });
        }
    }
    let total_cells = cx * cy * cz;
    let dx = (bounds_max[0] - bounds_min[0]) / (cx as f64);
    let dy = (bounds_max[1] - bounds_min[1]) / (cy as f64);
    let dz = (bounds_max[2] - bounds_min[2]) / (cz as f64);

    // Track cells that directly contain any surface vertex so thin/cut boundary cells are retained.
    let mut cell_has_vertex = vec![false; total_cells];
    for p in surface_vertices {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        let ux = (p[0] - bounds_min[0]) / (bounds_max[0] - bounds_min[0]);
        let uy = (p[1] - bounds_min[1]) / (bounds_max[1] - bounds_min[1]);
        let uz = (p[2] - bounds_min[2]) / (bounds_max[2] - bounds_min[2]);
        let ci = ((ux * (cx as f64)).floor() as isize).clamp(0, (cx as isize) - 1) as usize;
        let cj = ((uy * (cy as f64)).floor() as isize).clamp(0, (cy as isize) - 1) as usize;
        let ck = ((uz * (cz as f64)).floor() as isize).clamp(0, (cz as isize) - 1) as usize;
        cell_has_vertex[ci * cy * cz + cj * cz + ck] = true;
    }

    let (pts, wts) = gauss_legendre_unit_interval(quad_order.clamp(1, 4));
    let mut cell_volume_fractions = vec![0.0_f64; total_cells];
    let mut any_solid_quad = false;

    if !surface_triangles.is_empty() && !surface_vertices.is_empty() {
        for ci in 0..cx {
            let x0 = bounds_min[0] + (ci as f64) * dx;
            for cj in 0..cy {
                let y0 = bounds_min[1] + (cj as f64) * dy;
                for ck in 0..cz {
                    let z0 = bounds_min[2] + (ck as f64) * dz;
                    let mut frac = 0.0_f64;
                    for (&qx, &wx) in pts.iter().zip(wts.iter()) {
                        let px = x0 + qx * dx;
                        for (&qy, &wy) in pts.iter().zip(wts.iter()) {
                            let py = y0 + qy * dy;
                            let wxy = wx * wy;
                            for (&qz, &wz) in pts.iter().zip(wts.iter()) {
                                let pz = z0 + qz * dz;
                                let w_num = generalized_winding_number(
                                    [px, py, pz],
                                    surface_vertices,
                                    surface_triangles,
                                );
                                if w_num.abs() >= 0.5_f64 {
                                    frac += wxy * wz;
                                }
                            }
                        }
                    }
                    let idx = ci * cy * cz + cj * cz + ck;
                    let clamped = frac.clamp(0.0_f64, 1.0_f64);
                    if clamped > 1.0e-12 {
                        any_solid_quad = true;
                    }
                    cell_volume_fractions[idx] = clamped;
                }
            }
        }
    }

    let mut cell_empty = vec![false; total_cells];
    if any_solid_quad {
        for idx in 0..total_cells {
            if cell_volume_fractions[idx] <= 1.0e-12 && !cell_has_vertex[idx] {
                cell_empty[idx] = true;
            } else if cell_volume_fractions[idx] <= 1.0e-12 && cell_has_vertex[idx] {
                // Thin surface graze cell: keep active with a small physical floor.
                cell_volume_fractions[idx] = 0.05_f64;
            }
        }
    } else {
        // Open/thin surface fallback: non-empty wherever vertices reside (or full if none).
        let any_vert = cell_has_vertex.iter().any(|&b| b);
        for idx in 0..total_cells {
            let active = if any_vert { cell_has_vertex[idx] } else { true };
            cell_empty[idx] = !active;
            cell_volume_fractions[idx] = if active { 1.0_f64 } else { 0.0_f64 };
        }
    }
    if cell_empty.iter().all(|&e| e) {
        cell_empty[0] = false;
        cell_volume_fractions[0] = 1.0_f64;
    }

    // Auto-pin lattice nodes belonging exclusively to empty cells (MuJoCo 522203c).
    let order = mode.order() as usize;
    let nx = cx * order + 1;
    let ny = cy * order + 1;
    let nz = cz * order + 1;
    let mut node_has_active_cell = vec![false; nx * ny * nz];
    for ci in 0..cx {
        for cj in 0..cy {
            for ck in 0..cz {
                if cell_empty[ci * cy * cz + cj * cz + ck] {
                    continue;
                }
                let gi0 = ci * order;
                let gj0 = cj * order;
                let gk0 = ck * order;
                for li in 0..=order {
                    for lj in 0..=order {
                        for lk in 0..=order {
                            let nid = (gi0 + li) * ny * nz + (gj0 + lj) * nz + (gk0 + lk);
                            node_has_active_cell[nid] = true;
                        }
                    }
                }
            }
        }
    }
    let empty_node_mask: Vec<bool> = node_has_active_cell.into_iter().map(|a| !a).collect();
    let mean_volume_fraction =
        cell_volume_fractions.iter().sum::<f64>() / (total_cells as f64);

    Ok(FcmCellQuadrature {
        cell_volume_fractions,
        cell_empty,
        empty_node_mask,
        mean_volume_fraction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_of_unity_and_affine_completeness_for_orders_1_2_3_solid_and_shell_tfi() {
        let rest_verts = vec![
            [-0.4, -0.2, 0.1],
            [0.12, 0.35, 0.88],
            [0.95, -0.45, 0.52],
            [0.33, 0.07, 0.41],
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 1.0],
        ];
        // Arbitrary invertible affine deformation x(X) = A * X + b (includes rotation + shear + scale).
        let a_mat = [
            [1.15, -0.32, 0.18],
            [0.27, 0.94, -0.41],
            [-0.14, 0.22, 1.08],
        ];
        let b_vec = [0.7, -1.2, 0.45];
        let apply_affine = |p: [f64; 3]| -> [f64; 3] {
            [
                a_mat[0][0] * p[0] + a_mat[0][1] * p[1] + a_mat[0][2] * p[2] + b_vec[0],
                a_mat[1][0] * p[0] + a_mat[1][1] * p[1] + a_mat[1][2] * p[2] + b_vec[1],
                a_mat[2][0] * p[0] + a_mat[2][1] * p[1] + a_mat[2][2] * p[2] + b_vec[2],
            ]
        };

        for order in 1..=3_u8 {
            for is_shell in [false, true] {
                let mode = if is_shell {
                    FlexInterpMode::ShellTfi { order }
                } else {
                    FlexInterpMode::Solid { order }
                };
                let cage = FlexInterpCage::new(
                    mode,
                    [2, 2, 2],
                    [-0.5, -0.5, 0.0],
                    [1.0, 0.5, 1.0],
                    None,
                    &rest_verts,
                )
                .expect("valid cage");

                // Partition of unity via contact stencil at interior point.
                let stencil = cage
                    .contact_point_stencil([0.23, -0.11, 0.67])
                    .expect("contact stencil");
                let w_sum: f64 = stencil.iter().map(|&(_, w)| w).sum();
                assert!(
                    (w_sum - 1.0).abs() < 1.0e-13,
                    "order={order} shell={is_shell} weight sum = {w_sum}"
                );

                // Deform lattice nodes affinely; corrupt interior nodes in ShellTfi to prove TFI overwrites them.
                let rest_nodes = cage.rest_lattice_nodes();
                let mut def_nodes: Vec<[f64; 3]> =
                    rest_nodes.iter().copied().map(apply_affine).collect();
                if is_shell {
                    for (nid, slot) in def_nodes.iter_mut().enumerate() {
                        if cage.node_to_boundary[nid].is_none() {
                            *slot = [999.0, -777.0, 555.0];
                        }
                    }
                    cage.complete_tfi_nodes_in_place(&mut def_nodes)
                        .expect("tfi complete");
                }

                let mut out_verts = vec![[0.0; 3]; rest_verts.len()];
                cage.eval_vertices_from_lattice_into(&def_nodes, &mut out_verts)
                    .expect("eval vertices");
                for (vi, (&rv, &ov)) in rest_verts.iter().zip(out_verts.iter()).enumerate() {
                    let expected = apply_affine(rv);
                    for axis in 0..3 {
                        assert!(
                            (ov[axis] - expected[axis]).abs() < 1.0e-12,
                            "order={order} shell={is_shell} vert[{vi}][{axis}]: got={} expected={}",
                            ov[axis],
                            expected[axis]
                        );
                    }
                }

                // Exact deformation gradient F == A everywhere inside cell 3.
                let f_grad = cage
                    .eval_cell_deformation_gradient(3, [0.37, 0.61, 0.29], &def_nodes)
                    .expect("def grad");
                for r in 0..3 {
                    for c in 0..3 {
                        assert!(
                            (f_grad[r][c] - a_mat[r][c]).abs() < 1.0e-12,
                            "order={order} shell={is_shell} F[{r}][{c}]={} expected={}",
                            f_grad[r][c],
                            a_mat[r][c]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cubic_polynomial_completeness_and_fd_deformation_gradient() {
        // Order-3 tricubic cage must reproduce arbitrary cubic polynomial fields exactly.
        let poly = |p: [f64; 3]| -> [f64; 3] {
            let [x, y, z] = p;
            [
                x * x * x - 2.0 * x * y + 0.5 * z * z + 1.0,
                0.7 * y * y * y + x * z * z - 0.3 * x * x * y,
                -0.4 * z * z * z + 1.2 * x * y * z + 0.8 * y,
            ]
        };
        let rest_verts = vec![[0.21, 0.64, 0.38], [0.77, 0.19, 0.83]];
        let cage = FlexInterpCage::new(
            FlexInterpMode::Solid { order: 3 },
            [1, 1, 1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            None,
            &rest_verts,
        )
        .expect("cubic cage");
        let def_nodes: Vec<[f64; 3]> = cage.rest_lattice_nodes().into_iter().map(poly).collect();
        let mut out = vec![[0.0; 3]; rest_verts.len()];
        cage.eval_vertices_from_lattice_into(&def_nodes, &mut out)
            .expect("eval");
        for (rv, ov) in rest_verts.iter().zip(out.iter()) {
            let exp = poly(*rv);
            for a in 0..3 {
                assert!((ov[a] - exp[a]).abs() < 1.0e-12);
            }
        }

        // Verify analytical F matches central FD on the cubic field.
        let p = [0.31, 0.57, 0.72];
        let f_ana = cage
            .eval_cell_deformation_gradient(0, p, &def_nodes)
            .expect("F");
        let eps = 1.0e-6;
        for col in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[col] += eps;
            pm[col] -= eps;
            let xp = poly(pp);
            let xm = poly(pm);
            for row in 0..3 {
                let fd = (xp[row] - xm[row]) / (2.0 * eps);
                assert!(
                    (f_ana[row][col] - fd).abs() < 1.0e-8,
                    "F[{row}][{col}] ana={} fd={fd}",
                    f_ana[row][col]
                );
            }
        }
    }

    #[test]
    fn exact_virtual_work_duality_for_solid_and_shell_tfi_and_empty_cell_fallback() {
        // L-shaped cage with 1 empty cell (cell 7 at [1, 1, 1]) + vertex inside that empty cell.
        let mut cell_empty = vec![false; 8];
        cell_empty[7] = true;
        let rest_verts = vec![
            [0.15, 0.25, 0.35],
            [0.85, 0.85, 0.85], // falls inside empty cell 7 -> resolves to nearest non-empty cell
            [0.62, 0.18, 0.74],
            [0.44, 0.55, 0.22],
        ];
        let cage = FlexInterpCage::new(
            FlexInterpMode::ShellTfi { order: 2 },
            [2, 2, 2],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            Some(&cell_empty),
            &rest_verts,
        )
        .expect("shell tfi cage with empty cell");
        assert_ne!(cage.vertex_active_cell(1), Some(7));
        assert!(cage.boundary_node_count() < cage.total_node_count());

        // Construct deterministic arbitrary boundary displacement δq_boundary.
        let n_nodes = cage.total_node_count();
        let mut dq = vec![[0.0; 3]; n_nodes];
        for (bi, &nid) in cage.boundary_to_node.iter().enumerate() {
            let k = (bi as f64) + 1.0;
            dq[nid] = [0.01 * (k * 0.7).sin(), -0.02 * (k * 1.1).cos(), 0.015 * (k * 0.3).sin()];
        }
        cage.complete_tfi_nodes_in_place(&mut dq)
            .expect("tfi complete dq");

        // Prolongate δx = W δq.
        let mut dx = vec![[0.0; 3]; rest_verts.len()];
        cage.eval_vertices_from_lattice_into(&dq, &mut dx)
            .expect("prolongate dx");

        // Arbitrary vertex forces f_v -> restrict f_q = Wᵀ f_v collapsed to boundary nodes.
        let fv = vec![
            [3.2, -1.7, 2.5],
            [-4.1, 0.8, 1.9],
            [1.1, 2.3, -3.4],
            [-0.9, -2.6, 1.4],
        ];
        let mut fq = vec![[0.0; 3]; n_nodes];
        cage.scatter_vertex_forces_into(&fv, true, &mut fq)
            .expect("scatter forces");

        // Verify interior force slots are identically zero after boundary collapse.
        for (nid, f_slot) in fq.iter().enumerate() {
            if cage.node_to_boundary[nid].is_none() {
                assert_eq!(*f_slot, [0.0; 3], "interior force slot {nid} not zeroed");
            }
        }

        // Exact virtual work: Σ f_v · δx_v == Σ f_q · δq.
        let w_vert: f64 = fv
            .iter()
            .zip(dx.iter())
            .map(|(f, u)| f[0] * u[0] + f[1] * u[1] + f[2] * u[2])
            .sum();
        let w_node: f64 = fq
            .iter()
            .zip(dq.iter())
            .map(|(f, u)| f[0] * u[0] + f[1] * u[1] + f[2] * u[2])
            .sum();
        assert!(
            (w_vert - w_node).abs() < 1.0e-13,
            "virtual work mismatch: w_vert={w_vert} w_node={w_node}"
        );

        // Contact point stencil must produce identical displacement & virtual work as vertex path.
        let pt = [0.85, 0.85, 0.85];
        let stencil = cage.contact_point_stencil(pt).expect("stencil");
        let mut dx_pt = [0.0; 3];
        for &(nid, w) in &stencil {
            assert!(
                cage.node_to_boundary[nid].is_some(),
                "ShellTfi contact stencil emitted interior node {nid}"
            );
            dx_pt[0] += w * dq[nid][0];
            dx_pt[1] += w * dq[nid][1];
            dx_pt[2] += w * dq[nid][2];
        }
        for a in 0..3 {
            assert!(
                (dx_pt[a] - dx[1][a]).abs() < 1.0e-13,
                "contact stencil mismatch on axis {a}: {} vs {}",
                dx_pt[a],
                dx[1][a]
            );
        }
    }

    #[test]
    fn q2_fcm_cut_cell_quadrature_l_shape_winding_and_empty_node_pinning() {
        // Closed axis-aligned box occupying [0, 0.5] x [0, 1.0] x [0, 1.0] inside a
        // 2x2x1 lattice over [0, 1] x [0, 1] x [0, 1]: left 2 cells are 100% solid,
        // right 2 cells (x in [0.5, 1.0]) are empty, and nodes strictly at x = 1.0
        // (only touching empty cells) must be auto-pinned!
        let verts = vec![
            [0.0, 0.0, 0.0],
            [0.48, 0.0, 0.0],
            [0.48, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.48, 0.0, 1.0],
            [0.48, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        // Outward CCW triangles for box [0, 0.48] x [0, 1] x [0, 1].
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // -z
            [4, 5, 6], [4, 6, 7], // +z
            [0, 1, 5], [0, 5, 4], // -y
            [2, 3, 7], [2, 7, 6], // +y
            [0, 4, 7], [0, 7, 3], // -x
            [1, 2, 6], [1, 6, 5], // +x
        ];
        assert!((generalized_winding_number([0.24, 0.5, 0.5], &verts, &tris) - 1.0).abs() < 1e-12);
        assert!(generalized_winding_number([0.75, 0.5, 0.5], &verts, &tris).abs() < 1e-12);

        let fcm = compute_fcm_cell_quadrature(
            FlexInterpMode::Solid { order: 1 },
            [2, 2, 1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            &verts,
            &tris,
            4,
        )
        .expect("fcm quadrature");
        // Cells (0, 0, 0) & (0, 1, 0) are solid (~0.96); cells (1, 0, 0) & (1, 1, 0) are empty!
        assert!(!fcm.cell_empty[0] && !fcm.cell_empty[1]);
        assert!(fcm.cell_empty[2] && fcm.cell_empty[3]);
        assert!(fcm.cell_volume_fractions[0] > 0.85);
        assert_eq!(fcm.cell_volume_fractions[2], 0.0);
        // Lattice dims = 3 x 3 x 2 = 18 nodes: slice i == 2 (indices 12..18) touches only empty cells!
        for nid in 0..12 {
            assert!(!fcm.empty_node_mask[nid], "active node {nid} must not be auto-pinned");
        }
        for nid in 12..18 {
            assert!(fcm.empty_node_mask[nid], "empty-cell node {nid} must be auto-pinned");
        }
    }
}
