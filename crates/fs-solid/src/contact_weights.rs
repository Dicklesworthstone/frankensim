//! Rest-state surface dual-area contact quadrature weighting (`flexvert_weight0`
//! and `flexelem_weight0`) and deterministic pair-multiplicity stiffness division
//! for 1D, 2D, and 3D deformable meshes (bead `frankensim-mujoco-robotics-k6d9k.38`).
//!
//! # Why rest-state quadrature weights matter
//!
//! Assigning constant per-vertex contact stiffness causes total patch stiffness
//! to grow without bound under mesh refinement (`O(N_surface)`), making resting
//! indentation shrink monotonically and biasing forces toward locally dense
//! triangulation patches. Conversely, assigning uniform `1 / N_total` weights on
//! 3D volumetric meshes causes total surface contact stiffness to **shrink** as
//! `O(N_surface / N_volume) = O(1 / n)` under refinement.
//!
//! Following MuJoCo 4.1.1 (`setFlexContactWeights`), normalized weights are
//! computed once from the rest-state geometry:
//! - **1D edges** (cables, rods, strands): dual arc-length (`0.5 * len / total_len`).
//! - **2D triangles** (cloth, shells, membranes): dual area (`area / 3 / total_area`).
//! - **3D tetrahedra** (volumetric solids): exterior boundary shell dual area
//!   (`area / 3 / total_boundary_area`) extracted via canonical sorted face triples
//!   (`[a, b, c]` with incidence count `== 1` in a `BTreeMap`), with tetrahedral
//!   volume fallback (`vol / 4 / total_vol` for interior vertices;
//!   `vol / total_vol` for strictly interior tetrahedra).
//!
//! All arithmetic is deterministic pure Rust without FMA (using `fs_math::det::sqrt`)
//! and without `HashMap`/`HashSet`.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use fs_math::det;

/// Minimum strictly positive edge length [m], triangle area [m^2], or
/// tetrahedral volume [m^3] accepted as non-degenerate.
pub const DEGENERATE_MEASURE_TOL: f64 = 1.0e-30;

/// Canonical local face vertex indices for a 4-vertex tetrahedron.
const TET_LOCAL_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

/// Typed refusal errors returned by rest-state contact weight computation and
/// pair-multiplicity stiffness scaling.
#[derive(Debug, Clone, PartialEq)]
pub enum ContactWeightError {
    /// Vertex coordinate slice was empty.
    EmptyVertices,
    /// Element connectivity slice was empty.
    EmptyElements,
    /// A vertex carried a NaN or infinite coordinate.
    NonFiniteVertex {
        /// Zero-based vertex index.
        vertex: usize,
        /// Rejected `[x, y, z]` coordinates.
        coords: [f64; 3],
    },
    /// An element referenced a vertex index `>= vertex_count`.
    IndexOutOfBounds {
        /// Zero-based element index.
        element: usize,
        /// Corner slot inside the element (`0..k`).
        slot: usize,
        /// Out-of-bounds vertex index.
        index: usize,
        /// Length of the vertex slice.
        vertex_count: usize,
    },
    /// An element repeated the same vertex index more than once.
    DuplicateElementVertex {
        /// Zero-based element index.
        element: usize,
        /// Repeated vertex index.
        vertex: usize,
    },
    /// An individual element had zero, negative, sub-tolerance, or non-finite measure.
    DegenerateElement {
        /// Zero-based element index.
        element: usize,
        /// Geometric measure name (`"length"`, `"area"`, or `"volume"`).
        measure_kind: &'static str,
        /// Observed measure value.
        measure: f64,
    },
    /// Aggregate surface or volume measure was non-positive, sub-tolerance, or non-finite.
    DegenerateMesh {
        /// Geometric measure name (`"arc_length"`, `"surface_area"`, `"boundary_area"`, or `"volume"`).
        measure_kind: &'static str,
        /// Observed aggregate measure value.
        total_measure: f64,
    },
    /// A canonical triangle face was shared by more than two tetrahedra.
    NonManifoldFace {
        /// Sorted canonical face triple `[a, b, c]`.
        face: [usize; 3],
        /// Number of incident tetrahedra (`>= 3`).
        incidence: usize,
    },
    /// Queried vertex index was out of range.
    VertexOutOfBounds {
        /// Requested vertex index.
        vertex: usize,
        /// Total vertex count stored in the weights table.
        vertex_count: usize,
    },
    /// Queried element index was out of range.
    ElementOutOfBounds {
        /// Requested element index.
        element: usize,
        /// Total element count stored in the weights table.
        element_count: usize,
    },
    /// Pair key slice and stiffness slice lengths disagreed.
    MismatchedSliceLength {
        /// Number of contact pair keys.
        pairs: usize,
        /// Number of stiffness entries.
        stiffnesses: usize,
    },
    /// A contact stiffness value was NaN, infinite, or negative.
    InvalidStiffness {
        /// Index of the offending entry when validating a slice.
        index: Option<usize>,
        /// Rejected stiffness value.
        value: f64,
    },
}

impl fmt::Display for ContactWeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVertices => write!(f, "contact weight mesh has no vertices"),
            Self::EmptyElements => write!(f, "contact weight mesh has no elements"),
            Self::NonFiniteVertex { vertex, coords } => {
                write!(f, "vertex {vertex} has non-finite coordinates {coords:?}")
            }
            Self::IndexOutOfBounds {
                element,
                slot,
                index,
                vertex_count,
            } => write!(
                f,
                "element {element} slot {slot} vertex index {index} out of bounds for {vertex_count} vertices"
            ),
            Self::DuplicateElementVertex { element, vertex } => {
                write!(f, "element {element} repeats vertex index {vertex}")
            }
            Self::DegenerateElement {
                element,
                measure_kind,
                measure,
            } => write!(
                f,
                "element {element} has degenerate {measure_kind} ({measure:.3e})"
            ),
            Self::DegenerateMesh {
                measure_kind,
                total_measure,
            } => write!(
                f,
                "mesh has degenerate total {measure_kind} ({total_measure:.3e})"
            ),
            Self::NonManifoldFace { face, incidence } => write!(
                f,
                "tetrahedral face {face:?} is non-manifold (shared by {incidence} tetrahedra)"
            ),
            Self::VertexOutOfBounds {
                vertex,
                vertex_count,
            } => write!(
                f,
                "vertex {vertex} out of bounds for {vertex_count} contact weights"
            ),
            Self::ElementOutOfBounds {
                element,
                element_count,
            } => write!(
                f,
                "element {element} out of bounds for {element_count} contact weights"
            ),
            Self::MismatchedSliceLength { pairs, stiffnesses } => write!(
                f,
                "pair slice length ({pairs}) disagrees with stiffness slice length ({stiffnesses})"
            ),
            Self::InvalidStiffness {
                index: Some(idx),
                value,
            } => write!(
                f,
                "contact stiffness[{idx}] must be finite and non-negative, got {value:.3e}"
            ),
            Self::InvalidStiffness { index: None, value } => write!(
                f,
                "base contact stiffness must be finite and non-negative, got {value:.3e}"
            ),
        }
    }
}

impl std::error::Error for ContactWeightError {}

/// Simplicial rest-state mesh topology passed to [`rest_surface_contact_weights`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactMeshTopology<'a> {
    /// 1D curve / cable / rod mesh defined by vertex index pairs `[v0, v1]`.
    Edges(&'a [[usize; 2]]),
    /// 2D surface / cloth / shell mesh defined by triangle triples `[v0, v1, v2]`.
    Triangles(&'a [[usize; 3]]),
    /// 3D solid mesh defined by tetrahedral quadruples `[v0, v1, v2, v3]`.
    Tetrahedra(&'a [[usize; 4]]),
}

/// Normalized rest-state contact quadrature weights (`flexvert_weight0` and
/// `flexelem_weight0`) produced by [`rest_surface_contact_weights`].
///
/// For 1D and 2D meshes, all referenced vertices and all elements carry surface
/// weights summing to `1.0`.
///
/// For 3D tetrahedral meshes, exterior boundary vertices carry dual boundary
/// shell area weights summing to `1.0`, while interior vertices carry
/// `vol / 4 / total_vol` fallback weights (matching MuJoCo 4.1.1
/// `setFlexContactWeights`). Likewise, boundary-incident tetrahedra carry
/// incident shell area weights summing to `1.0`, while strictly interior
/// tetrahedra carry `vol / total_vol` fallback weights.
#[derive(Debug, Clone, PartialEq)]
pub struct RestContactWeights {
    /// Per-vertex normalized weights (`flexvert_weight0`), length `n_vert`.
    pub vertex_weights: Vec<f64>,
    /// Per-element normalized weights (`flexelem_weight0`), length `n_elem`.
    pub element_weights: Vec<f64>,
    /// `true` iff vertex carries a primary surface (arc-length / area / shell) weight.
    pub is_boundary_vertex: Vec<bool>,
    /// `true` iff element carries a primary surface (arc-length / area / shell) weight.
    pub is_boundary_element: Vec<bool>,
    /// Count of exterior triangle faces (`0` for 1D, `n_tri` for 2D, count-1 faces for 3D).
    pub boundary_face_count: usize,
    /// Total rest-state surface measure: arc length [m] (1D), triangle area [m^2] (2D),
    /// or exterior boundary shell area [m^2] (3D).
    pub total_surface_measure: f64,
    /// Total rest-state tetrahedral volume [m^3] for 3D meshes (`None` for 1D/2D).
    pub total_volume: Option<f64>,
}

impl RestContactWeights {
    /// Sum of primary boundary vertex weights (equals `1.0` up to floating-point roundoff).
    #[must_use]
    pub fn boundary_vertex_weight_sum(&self) -> f64 {
        let mut sum = 0.0_f64;
        for (idx, &is_b) in self.is_boundary_vertex.iter().enumerate() {
            if is_b {
                sum += self.vertex_weights[idx];
            }
        }
        sum
    }

    /// Sum of primary boundary element weights (equals `1.0` up to floating-point roundoff).
    #[must_use]
    pub fn boundary_element_weight_sum(&self) -> f64 {
        let mut sum = 0.0_f64;
        for (idx, &is_b) in self.is_boundary_element.iter().enumerate() {
            if is_b {
                sum += self.element_weights[idx];
            }
        }
        sum
    }

    /// Number of interior vertices using the 3D volume fallback (`weight > 0` and not boundary).
    #[must_use]
    pub fn interior_vertex_count(&self) -> usize {
        self.is_boundary_vertex
            .iter()
            .zip(&self.vertex_weights)
            .filter(|&(&is_b, &w)| !is_b && w > 0.0_f64)
            .count()
    }

    /// Number of strictly interior tetrahedra using the 3D volume fallback.
    #[must_use]
    pub fn interior_element_count(&self) -> usize {
        self.is_boundary_element
            .iter()
            .zip(&self.element_weights)
            .filter(|&(&is_b, &w)| !is_b && w > 0.0_f64)
            .count()
    }

    /// Quadrature-scaled contact stiffness `base_total_stiffness * vertex_weights[vertex]`.
    pub fn contact_vertex_stiffness(
        &self,
        base_total_stiffness: f64,
        vertex: usize,
    ) -> Result<f64, ContactWeightError> {
        validate_scalar_stiffness(base_total_stiffness, None)?;
        let &w = self
            .vertex_weights
            .get(vertex)
            .ok_or(ContactWeightError::VertexOutOfBounds {
                vertex,
                vertex_count: self.vertex_weights.len(),
            })?;
        Ok(base_total_stiffness * w)
    }

    /// Quadrature-scaled contact stiffness `base_total_stiffness * element_weights[element]`.
    pub fn contact_element_stiffness(
        &self,
        base_total_stiffness: f64,
        element: usize,
    ) -> Result<f64, ContactWeightError> {
        validate_scalar_stiffness(base_total_stiffness, None)?;
        let &w =
            self.element_weights
                .get(element)
                .ok_or(ContactWeightError::ElementOutOfBounds {
                    element,
                    element_count: self.element_weights.len(),
                })?;
        Ok(base_total_stiffness * w)
    }

    /// Compute scaled stiffnesses `base_total_stiffness * w_v` for every vertex.
    pub fn scaled_vertex_stiffnesses(
        &self,
        base_total_stiffness: f64,
    ) -> Result<Vec<f64>, ContactWeightError> {
        validate_scalar_stiffness(base_total_stiffness, None)?;
        Ok(self
            .vertex_weights
            .iter()
            .map(|&w| base_total_stiffness * w)
            .collect())
    }

    /// Compute scaled stiffnesses `base_total_stiffness * w_e` for every element.
    pub fn scaled_element_stiffnesses(
        &self,
        base_total_stiffness: f64,
    ) -> Result<Vec<f64>, ContactWeightError> {
        validate_scalar_stiffness(base_total_stiffness, None)?;
        Ok(self
            .element_weights
            .iter()
            .map(|&w| base_total_stiffness * w)
            .collect())
    }
}

/// Return the sorted canonical vertex triple `[min, mid, max]` for a triangle face.
#[must_use]
pub const fn canonical_face_triple(mut a: usize, mut b: usize, mut c: usize) -> [usize; 3] {
    if a > b {
        let tmp = a;
        a = b;
        b = tmp;
    }
    if b > c {
        let tmp = b;
        b = c;
        c = tmp;
    }
    if a > b {
        let tmp = a;
        a = b;
        b = tmp;
    }
    [a, b, c]
}

/// Order an undirected contact pair key canonically (`(min, max)`).
#[must_use]
pub fn canonical_contact_pair<T: Ord>(a: T, b: T) -> (T, T) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Extract sorted canonical exterior boundary faces (`incidence == 1`) from a
/// 3D tetrahedral mesh using a deterministic `BTreeMap`.
///
/// Refuses empty connectivity, out-of-bounds indices, repeated vertex indices
/// within any tetrahedron, and non-manifold faces shared by 3 or more tetrahedra.
pub fn extract_tet_boundary_faces(
    vertex_count: usize,
    tets: &[[usize; 4]],
) -> Result<Vec<[usize; 3]>, ContactWeightError> {
    if vertex_count == 0 {
        return Err(ContactWeightError::EmptyVertices);
    }
    if tets.is_empty() {
        return Err(ContactWeightError::EmptyElements);
    }
    let face_counts = count_tet_faces(vertex_count, tets)?;
    let mut boundary = Vec::new();
    for (face, count) in face_counts {
        if count == 1 {
            boundary.push(face);
        }
    }
    Ok(boundary)
}

/// Compute normalized rest-state contact quadrature weights (`flexvert_weight0`
/// and `flexelem_weight0`) for a 1D edge, 2D triangle, or 3D tetrahedral mesh.
///
/// Refuses empty vertex/element slices, non-finite coordinates, out-of-bounds
/// or duplicate element indices, degenerate elements/totals, and non-manifold
/// 3D faces shared by more than two tetrahedra.
pub fn rest_surface_contact_weights(
    vertices: &[[f64; 3]],
    topology: ContactMeshTopology<'_>,
) -> Result<RestContactWeights, ContactWeightError> {
    validate_vertices(vertices)?;
    match topology {
        ContactMeshTopology::Edges(edges) => weights_1d(vertices, edges),
        ContactMeshTopology::Triangles(tris) => weights_2d(vertices, tris),
        ContactMeshTopology::Tetrahedra(tets) => weights_3d(vertices, tets),
    }
}

/// Divide each contact's stiffness in-place by the total multiplicity of its
/// pair key across `pairs`, using a deterministic `BTreeMap` (zero `HashMap`).
///
/// Handles both contiguous and non-contiguous duplicate contact pairs. Returns
/// the multiplicity count per entry. On error, `stiffnesses` is untouched.
pub fn divide_pair_stiffness_by_multiplicity<K: Ord>(
    pairs: &[K],
    stiffnesses: &mut [f64],
) -> Result<Vec<usize>, ContactWeightError> {
    validate_pair_stiffnesses(pairs.len(), stiffnesses)?;
    let mut counts: BTreeMap<&K, usize> = BTreeMap::new();
    for key in pairs {
        *counts.entry(key).or_insert(0) += 1;
    }
    let mut multiplicities = Vec::with_capacity(pairs.len());
    for (key, stiff) in pairs.iter().zip(stiffnesses.iter_mut()) {
        let mult = counts[key];
        if mult > 1 {
            *stiff /= mult as f64;
        }
        multiplicities.push(mult);
    }
    Ok(multiplicities)
}

/// Zero-allocation variant of [`divide_pair_stiffness_by_multiplicity`] for
/// contact arrays already grouped by pair (matching MuJoCo's contiguous
/// `contactPairMultiplicity` scan).
///
/// Every maximal contiguous run `[start..end)` of equal keys has its entries
/// divided by `end - start`. On error, `stiffnesses` is untouched.
pub fn divide_contiguous_pair_stiffness_by_multiplicity<K: Eq>(
    pairs: &[K],
    stiffnesses: &mut [f64],
) -> Result<(), ContactWeightError> {
    validate_pair_stiffnesses(pairs.len(), stiffnesses)?;
    let mut start = 0;
    while start < pairs.len() {
        let mut end = start + 1;
        while end < pairs.len() && pairs[end] == pairs[start] {
            end += 1;
        }
        let mult = end - start;
        if mult > 1 {
            let denom = mult as f64;
            for stiff in &mut stiffnesses[start..end] {
                *stiff /= denom;
            }
        }
        start = end;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Internal validation & geometry helpers (no FMA, deterministic det::sqrt)
// ---------------------------------------------------------------------------

fn validate_vertices(vertices: &[[f64; 3]]) -> Result<(), ContactWeightError> {
    if vertices.is_empty() {
        return Err(ContactWeightError::EmptyVertices);
    }
    for (vertex, &coords) in vertices.iter().enumerate() {
        if !(coords[0].is_finite() && coords[1].is_finite() && coords[2].is_finite()) {
            return Err(ContactWeightError::NonFiniteVertex { vertex, coords });
        }
    }
    Ok(())
}

fn validate_scalar_stiffness(value: f64, index: Option<usize>) -> Result<(), ContactWeightError> {
    if !(value.is_finite() && value >= 0.0_f64) {
        return Err(ContactWeightError::InvalidStiffness { index, value });
    }
    Ok(())
}

fn validate_pair_stiffnesses(
    pair_len: usize,
    stiffnesses: &[f64],
) -> Result<(), ContactWeightError> {
    if pair_len != stiffnesses.len() {
        return Err(ContactWeightError::MismatchedSliceLength {
            pairs: pair_len,
            stiffnesses: stiffnesses.len(),
        });
    }
    for (idx, &value) in stiffnesses.iter().enumerate() {
        validate_scalar_stiffness(value, Some(idx))?;
    }
    Ok(())
}

fn validate_element_indices<const K: usize>(
    element: usize,
    indices: &[usize; K],
    vertex_count: usize,
) -> Result<(), ContactWeightError> {
    for (slot, &index) in indices.iter().enumerate() {
        if index >= vertex_count {
            return Err(ContactWeightError::IndexOutOfBounds {
                element,
                slot,
                index,
                vertex_count,
            });
        }
    }
    for i in 0..K {
        for j in (i + 1)..K {
            if indices[i] == indices[j] {
                return Err(ContactWeightError::DuplicateElementVertex {
                    element,
                    vertex: indices[i],
                });
            }
        }
    }
    Ok(())
}

#[inline]
fn vec_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn edge_length(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = vec_sub(b, a);
    det::sqrt(vec_dot(d, d))
}

#[inline]
fn triangle_area(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let cr = vec_cross(vec_sub(b, a), vec_sub(c, a));
    0.5_f64 * det::sqrt(vec_dot(cr, cr))
}

#[inline]
fn tet_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ab = vec_sub(b, a);
    let ac = vec_sub(c, a);
    let ad = vec_sub(d, a);
    vec_dot(ab, vec_cross(ac, ad)).abs() / 6.0_f64
}

fn weights_1d(
    vertices: &[[f64; 3]],
    edges: &[[usize; 2]],
) -> Result<RestContactWeights, ContactWeightError> {
    if edges.is_empty() {
        return Err(ContactWeightError::EmptyElements);
    }
    let n_vert = vertices.len();
    let n_elem = edges.len();
    let mut vertex_weights = vec![0.0_f64; n_vert];
    let mut element_weights = vec![0.0_f64; n_elem];
    let mut is_boundary_vertex = vec![false; n_vert];
    let mut total_len = 0.0_f64;

    for (e, edge) in edges.iter().enumerate() {
        validate_element_indices(e, edge, n_vert)?;
        let len = edge_length(vertices[edge[0]], vertices[edge[1]]);
        if !(len.is_finite() && len > DEGENERATE_MEASURE_TOL) {
            return Err(ContactWeightError::DegenerateElement {
                element: e,
                measure_kind: "length",
                measure: len,
            });
        }
        let half = 0.5_f64 * len;
        element_weights[e] = len;
        vertex_weights[edge[0]] += half;
        vertex_weights[edge[1]] += half;
        is_boundary_vertex[edge[0]] = true;
        is_boundary_vertex[edge[1]] = true;
        total_len += len;
    }

    if !(total_len.is_finite() && total_len > DEGENERATE_MEASURE_TOL) {
        return Err(ContactWeightError::DegenerateMesh {
            measure_kind: "arc_length",
            total_measure: total_len,
        });
    }
    for w in &mut vertex_weights {
        *w /= total_len;
    }
    for w in &mut element_weights {
        *w /= total_len;
    }

    Ok(RestContactWeights {
        vertex_weights,
        element_weights,
        is_boundary_vertex,
        is_boundary_element: vec![true; n_elem],
        boundary_face_count: 0,
        total_surface_measure: total_len,
        total_volume: None,
    })
}

fn weights_2d(
    vertices: &[[f64; 3]],
    tris: &[[usize; 3]],
) -> Result<RestContactWeights, ContactWeightError> {
    if tris.is_empty() {
        return Err(ContactWeightError::EmptyElements);
    }
    let n_vert = vertices.len();
    let n_elem = tris.len();
    let mut vertex_weights = vec![0.0_f64; n_vert];
    let mut element_weights = vec![0.0_f64; n_elem];
    let mut is_boundary_vertex = vec![false; n_vert];
    let mut total_area = 0.0_f64;

    for (e, tri) in tris.iter().enumerate() {
        validate_element_indices(e, tri, n_vert)?;
        let area = triangle_area(vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]);
        if !(area.is_finite() && area > DEGENERATE_MEASURE_TOL) {
            return Err(ContactWeightError::DegenerateElement {
                element: e,
                measure_kind: "area",
                measure: area,
            });
        }
        let third = area / 3.0_f64;
        element_weights[e] = area;
        vertex_weights[tri[0]] += third;
        vertex_weights[tri[1]] += third;
        vertex_weights[tri[2]] += third;
        is_boundary_vertex[tri[0]] = true;
        is_boundary_vertex[tri[1]] = true;
        is_boundary_vertex[tri[2]] = true;
        total_area += area;
    }

    if !(total_area.is_finite() && total_area > DEGENERATE_MEASURE_TOL) {
        return Err(ContactWeightError::DegenerateMesh {
            measure_kind: "surface_area",
            total_measure: total_area,
        });
    }
    for w in &mut vertex_weights {
        *w /= total_area;
    }
    for w in &mut element_weights {
        *w /= total_area;
    }

    Ok(RestContactWeights {
        vertex_weights,
        element_weights,
        is_boundary_vertex,
        is_boundary_element: vec![true; n_elem],
        boundary_face_count: n_elem,
        total_surface_measure: total_area,
        total_volume: None,
    })
}

fn count_tet_faces(
    vertex_count: usize,
    tets: &[[usize; 4]],
) -> Result<BTreeMap<[usize; 3], usize>, ContactWeightError> {
    let mut counts: BTreeMap<[usize; 3], usize> = BTreeMap::new();
    for (e, tet) in tets.iter().enumerate() {
        validate_element_indices(e, tet, vertex_count)?;
        for local in TET_LOCAL_FACES {
            let key = canonical_face_triple(tet[local[0]], tet[local[1]], tet[local[2]]);
            let entry = counts.entry(key).or_insert(0);
            *entry += 1;
            if *entry > 2 {
                return Err(ContactWeightError::NonManifoldFace {
                    face: key,
                    incidence: *entry,
                });
            }
        }
    }
    Ok(counts)
}

#[allow(clippy::too_many_lines)]
fn weights_3d(
    vertices: &[[f64; 3]],
    tets: &[[usize; 4]],
) -> Result<RestContactWeights, ContactWeightError> {
    if tets.is_empty() {
        return Err(ContactWeightError::EmptyElements);
    }
    let n_vert = vertices.len();
    let n_elem = tets.len();
    let face_counts = count_tet_faces(n_vert, tets)?;

    // Validate and accumulate per-tet volumes once (needed both for degeneracy
    // refusal and for interior vertex/element volume fallback).
    let mut tet_volumes = vec![0.0_f64; n_elem];
    let mut vert_volumes = vec![0.0_f64; n_vert];
    let mut total_vol = 0.0_f64;
    for (e, tet) in tets.iter().enumerate() {
        let vol = tet_volume(
            vertices[tet[0]],
            vertices[tet[1]],
            vertices[tet[2]],
            vertices[tet[3]],
        );
        if !(vol.is_finite() && vol > DEGENERATE_MEASURE_TOL) {
            return Err(ContactWeightError::DegenerateElement {
                element: e,
                measure_kind: "volume",
                measure: vol,
            });
        }
        tet_volumes[e] = vol;
        let quarter = 0.25_f64 * vol;
        vert_volumes[tet[0]] += quarter;
        vert_volumes[tet[1]] += quarter;
        vert_volumes[tet[2]] += quarter;
        vert_volumes[tet[3]] += quarter;
        total_vol += vol;
    }
    if !(total_vol.is_finite() && total_vol > DEGENERATE_MEASURE_TOL) {
        return Err(ContactWeightError::DegenerateMesh {
            measure_kind: "volume",
            total_measure: total_vol,
        });
    }

    // Collect boundary shell faces (incidence == 1) and dual boundary vertex areas.
    let mut boundary_areas: BTreeMap<[usize; 3], f64> = BTreeMap::new();
    let mut vertex_weights = vec![0.0_f64; n_vert];
    let mut is_boundary_vertex = vec![false; n_vert];
    let mut total_area = 0.0_f64;
    for (face, count) in face_counts {
        if count == 1 {
            let area = triangle_area(vertices[face[0]], vertices[face[1]], vertices[face[2]]);
            if !(area.is_finite() && area > DEGENERATE_MEASURE_TOL) {
                return Err(ContactWeightError::DegenerateMesh {
                    measure_kind: "boundary_area",
                    total_measure: area,
                });
            }
            let third = area / 3.0_f64;
            vertex_weights[face[0]] += third;
            vertex_weights[face[1]] += third;
            vertex_weights[face[2]] += third;
            is_boundary_vertex[face[0]] = true;
            is_boundary_vertex[face[1]] = true;
            is_boundary_vertex[face[2]] = true;
            total_area += area;
            boundary_areas.insert(face, area);
        }
    }
    if boundary_areas.is_empty() || !(total_area.is_finite() && total_area > DEGENERATE_MEASURE_TOL)
    {
        return Err(ContactWeightError::DegenerateMesh {
            measure_kind: "boundary_area",
            total_measure: total_area,
        });
    }

    // Match each tetrahedron's four faces against the exterior boundary shell.
    let mut element_weights = vec![0.0_f64; n_elem];
    let mut is_boundary_element = vec![false; n_elem];
    for (e, tet) in tets.iter().enumerate() {
        let mut e_area = 0.0_f64;
        for local in TET_LOCAL_FACES {
            let key = canonical_face_triple(tet[local[0]], tet[local[1]], tet[local[2]]);
            if let Some(&f_area) = boundary_areas.get(&key) {
                e_area += f_area;
                is_boundary_element[e] = true;
            }
        }
        if is_boundary_element[e] {
            element_weights[e] = e_area / total_area;
        } else {
            // Volume fallback for strictly interior tetrahedra.
            element_weights[e] = tet_volumes[e] / total_vol;
        }
    }

    // Normalize boundary vertices by exterior shell area; apply vol/4/total_vol
    // fallback for interior vertices (unreferenced vertices remain 0.0).
    for v in 0..n_vert {
        if is_boundary_vertex[v] {
            vertex_weights[v] /= total_area;
        } else if vert_volumes[v] > 0.0_f64 {
            vertex_weights[v] = vert_volumes[v] / total_vol;
        }
    }

    Ok(RestContactWeights {
        vertex_weights,
        element_weights,
        is_boundary_vertex,
        is_boundary_element,
        boundary_face_count: boundary_areas.len(),
        total_surface_measure: total_area,
        total_volume: Some(total_vol),
    })
}
