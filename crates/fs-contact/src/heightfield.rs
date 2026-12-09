//! Heightfield terrain narrowphase with tight 6-support subgrid extraction,
//! 2-bit triangle `zmin` masking, min/max pyramid culling, internal-edge
//! ghost-catch normal-cone clamping, and deterministic greedy farthest-point
//! sampling (FPS) cap reduction (bead `frankensim-mujoco-robotics-k6d9k.16`).
//!
//! Layer: L3 (`fs-contact`). Consumes [`fs_geom::heightfield::HeightFieldChart`]
//! (L2) and reuses [`fs_query::primitives`] (`ColliderPose`, `ColliderShape`,
//! `ContactPoint`, `ContactQuery`, `PosedPrimitive`, `make_contact_frame`,
//! `segment_closest_weights`, `ellipsoid_closest_point`).
//!
//! # Conventions
//!
//! - The heightfield is always **shape 1** and the bounded primitive is
//!   **shape 2**; emitted contact normals point from the heightfield toward
//!   the primitive (`[0, 0, 1]` on a flat horizontal `z = 0` terrain).
//! - `distance` is signed (`< 0` for penetration); only contacts with
//!   `distance <= query.margin` are emitted.
//! - On a pre-warmed [`HeightFieldWorkspace`], [`collide_heightfield`] performs
//!   **zero heap allocations** (all per-prism geometry uses fixed stack arrays
//!   and `slice::sort_unstable_by_key` sorts in place without allocating).
//! - Arithmetic is ordinary IEEE-754 `f64` with no fused multiply-add.

#![forbid(unsafe_code)]

use core::cmp::Ordering;

use fs_geom::heightfield::{
    EdgeClampOutcome, HeightFieldChart, HeightFieldError, SubgridBounds, TriangleId,
    closest_point_on_triangle,
};
pub use fs_query::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, PosedPrimitive, PrimitiveError,
    ShapeKind, make_contact_frame,
};

mod prism;

use prism::{
    LocalCandidate, LocalContactSink, canonical_vec3, collide_primitive_prism, dot3, sub3,
};

/// Default per-pair contact cap matching MuJoCo's `mjMAXCONPAIR` (50).
pub const DEFAULT_MAX_CONTACTS_PER_PAIR: usize = 50;

/// Maximum Euclidean position tolerance base for merging identical contacts
/// emitted by both triangles sharing a seam or convex ridge edge.
const DEDUP_POS_TOL_BASE: f64 = 1.0e-11;

/// Signed-distance tie tolerance base when selecting the canonical owner of two
/// already-coincident seam contacts. Guards against 1-ULP reference-vertex
/// subtraction differences (e.g. `w - v10` vs `w - v00` on a shared coplanar
/// diagonal) flipping `(row, col, tri, vert_idx)` ownership under `SE(3)`
/// rounding, while preserving `<= 1e-12` depth accuracy.
const DEDUP_DIST_TIE_TOL_BASE: f64 = 1.0e-13;

/// Minimum normal dot product required to consider two coincident seam
/// contacts identical during deduplication (`cos(theta) >= 1 - 1e-12`).
const DEDUP_NORMAL_DOT_MIN: f64 = 1.0 - 1.0e-12;

/// Canonical deterministic provenance key for a contact emitted by one
/// heightfield prism, ordered lexicographically by `(row, col, tri, vert_idx)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrismContactKey {
    /// Cell row index in `0..nrow - 1`.
    pub row: u32,
    /// Cell column index in `0..ncol - 1`.
    pub col: u32,
    /// Triangle index within the cell (`0` = upper-left, `1` = lower-right).
    pub tri: u8,
    /// Deterministic feature/vertex slot within the prism kernel.
    pub vert_idx: u8,
}

impl PrismContactKey {
    /// Construct a canonical prism contact key.
    #[must_use]
    pub const fn new(row: u32, col: u32, tri: u8, vert_idx: u8) -> Self {
        Self {
            row,
            col,
            tri,
            vert_idx,
        }
    }
}

/// A world-frame contact paired with its deterministic [`PrismContactKey`].
/// Used by standalone [`reduce_contacts_fps`] callers and tie-break tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TaggedContact {
    /// Deterministic `(row, col, tri, vert_idx)` key.
    pub key: PrismContactKey,
    /// Contact point record.
    pub contact: ContactPoint,
}

/// Typed refusal emitted by heightfield narrowphase queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeightFieldContactError {
    /// Heightfield pose, primitive shape/pose, or query option admission failed.
    Geometry(PrimitiveError),
    /// Subgrid query on [`HeightFieldChart`] failed validation.
    HeightField(HeightFieldError),
    /// An unbounded shape (such as [`ShapeKind::Plane`]) cannot collide with a
    /// heightfield.
    UnsupportedShape(ShapeKind),
    /// `max_contacts_per_pair` must be strictly positive (`>= 1`).
    InvalidContactCap,
    /// The heightfield grid dimensions exceed `u32::MAX` cell indices for
    /// compact canonical [`PrismContactKey`] tagging.
    GridIndexOverflow,
    /// Caller's output slice holds fewer slots than `max_contacts_per_pair`.
    ContactBufferTooSmall {
        /// Required slots (`max_contacts_per_pair`).
        needed: usize,
        /// Supplied slice length.
        available: usize,
    },
    /// Underlying GJK/EPA + MultiCCD prism query refused for a convex-hull collider.
    ConvexPrism(crate::multiccd::GeneralContactError),
}

impl core::fmt::Display for HeightFieldContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::Geometry(e) => write!(f, "heightfield contact refused: {e}"),
            Self::HeightField(e) => write!(f, "heightfield contact refused: {e}"),
            Self::UnsupportedShape(kind) => write!(
                f,
                "heightfield contact refused: unsupported shape kind {}",
                kind.name()
            ),
            Self::InvalidContactCap => {
                write!(
                    f,
                    "heightfield contact refused: max_contacts_per_pair must be >= 1"
                )
            }
            Self::GridIndexOverflow => write!(
                f,
                "heightfield contact refused: cell dimensions exceed u32::MAX"
            ),
            Self::ContactBufferTooSmall { needed, available } => write!(
                f,
                "heightfield contact buffer holds {available} slots but max_contacts_per_pair is {needed}"
            ),
            Self::ConvexPrism(e) => write!(f, "heightfield convex-hull prism refused: {e}"),
        }
    }
}

impl core::error::Error for HeightFieldContactError {}

impl From<PrimitiveError> for HeightFieldContactError {
    fn from(e: PrimitiveError) -> Self {
        Self::Geometry(e)
    }
}

impl From<HeightFieldError> for HeightFieldContactError {
    fn from(e: HeightFieldError) -> Self {
        Self::HeightField(e)
    }
}

/// Tight heightfield-local AABB plus its overlapping cell subgrid `[rmin, rmax) x [cmin, cmax)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalSubgridQuery {
    /// Overlapping cell range in the heightfield grid.
    pub subgrid: SubgridBounds,
    /// Expanded local AABB minimum `[xmin, ymin, zmin]` (includes `-margin`).
    pub min: [f64; 3],
    /// Expanded local AABB maximum `[xmax, ymax, zmax]` (includes `+margin`).
    pub max: [f64; 3],
}

/// Honest summary statistics from one [`collide_heightfield`] evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeightFieldContactReport {
    /// Number of contacts written into `out[..count]` (`<= max_contacts_per_pair`).
    pub count: usize,
    /// Deduplicated candidate count before FPS cap reduction.
    pub candidates_before_reduction: usize,
    /// Number of interior-edge / vertex contacts whose candidate normal was clamped.
    pub clamped_normals: usize,
    /// Number of interior-seam ghost contacts / SAT axes rejected into a neighbor.
    pub rejected_ghost_contacts: usize,
    /// True when `candidates_before_reduction > count` triggered greedy FPS reduction.
    pub reduced_by_fps: bool,
    /// Number of triangular prisms passed to the primitive narrowphase kernel
    /// after pyramid and 2-bit `zmin` mask culling.
    pub tested_triangles: usize,
    /// Overlapping cell subgrid `[rmin, rmax) x [cmin, cmax)`, or `None` if disjoint.
    pub subgrid: Option<SubgridBounds>,
}

/// Buffer capacity snapshot for verifying zero reallocations on a warm
/// [`HeightFieldWorkspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceCapacities {
    /// Capacity of raw candidate storage.
    pub candidates: usize,
    /// Capacity of canonical emitted-key storage.
    pub emitted_keys: usize,
    /// Capacity of FPS selection mask storage.
    pub selected: usize,
    /// Capacity of FPS minimum-squared-distance storage.
    pub min_dist_sq: usize,
}

/// Caller-owned reusable scratch workspace for [`collide_heightfield`].
///
/// Once pre-reserved (or warmed by a representative call), subsequent queries
/// whose candidate counts fit inside the existing capacities perform **zero
/// heap allocations**.
#[derive(Clone, Debug, Default)]
pub struct HeightFieldWorkspace {
    candidates: Vec<LocalCandidate>,
    emitted_keys: Vec<PrismContactKey>,
    selected: Vec<bool>,
    min_dist_sq: Vec<f64>,
}

impl HeightFieldWorkspace {
    /// Construct an empty workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            candidates: Vec::new(),
            emitted_keys: Vec::new(),
            selected: Vec::new(),
            min_dist_sq: Vec::new(),
        }
    }

    /// Construct a workspace pre-reserved for `max_candidates` raw contacts
    /// and `max_emitted` reduced contacts per query.
    #[must_use]
    pub fn with_capacity(max_candidates: usize, max_emitted: usize) -> Self {
        Self {
            candidates: Vec::with_capacity(max_candidates),
            emitted_keys: Vec::with_capacity(max_emitted),
            selected: Vec::with_capacity(max_candidates),
            min_dist_sq: Vec::with_capacity(max_candidates),
        }
    }

    /// Reserve enough capacity for `max_candidates` raw contacts and
    /// `max_emitted` emitted contacts without shrinking existing buffers.
    pub fn reserve(&mut self, max_candidates: usize, max_emitted: usize) {
        if self.candidates.capacity() < max_candidates {
            self.candidates
                .reserve(max_candidates - self.candidates.len());
        }
        if self.emitted_keys.capacity() < max_emitted {
            self.emitted_keys
                .reserve(max_emitted - self.emitted_keys.len());
        }
        if self.selected.capacity() < max_candidates {
            self.selected.reserve(max_candidates - self.selected.len());
        }
        if self.min_dist_sq.capacity() < max_candidates {
            self.min_dist_sq
                .reserve(max_candidates - self.min_dist_sq.len());
        }
    }

    /// Canonical [`PrismContactKey`] sequence corresponding 1-to-1 with the
    /// contacts written into `out[..report.count]` on the most recent call.
    #[must_use]
    pub fn emitted_keys(&self) -> &[PrismContactKey] {
        &self.emitted_keys
    }

    /// Current buffer capacities (useful for zero-reallocation assertions).
    #[must_use]
    pub fn capacities(&self) -> WorkspaceCapacities {
        WorkspaceCapacities {
            candidates: self.candidates.capacity(),
            emitted_keys: self.emitted_keys.capacity(),
            selected: self.selected.capacity(),
            min_dist_sq: self.min_dist_sq.capacity(),
        }
    }

    fn clear(&mut self) {
        self.candidates.clear();
        self.emitted_keys.clear();
        self.selected.clear();
        self.min_dist_sq.clear();
    }
}

// ---------------------------------------------------------------------------
// Tight 6-support subgrid extraction (MuJoCo `mjc_hfieldSubgridGeom`)
// ---------------------------------------------------------------------------

/// Compute `geom`'s tight heightfield-local AABB via 6 support calls (`±x, ±y, ±z`),
/// expanded by `margin`, and map it onto the overlapping cell subgrid
/// `[rmin, rmax) x [cmin, cmax)`.
///
/// Returns `Ok(None)` when the coarse bounding sphere or tight 6-support AABB
/// is disjoint from `chart.local_aabb()`.
pub fn extract_tight_subgrid(
    chart: &HeightFieldChart,
    hf_pose: &ColliderPose,
    geom: &PosedPrimitive,
    margin: f64,
) -> Result<Option<LocalSubgridQuery>, HeightFieldContactError> {
    hf_pose.validate()?;
    geom.shape().validate()?;
    geom.pose().validate()?;
    if !(margin.is_finite() && margin >= 0.0) {
        return Err(PrimitiveError::InvalidQuery {
            reason: "margin must be finite and nonnegative",
        }
        .into());
    }
    let Some(r_bound) = geom.shape().bounding_radius() else {
        return Err(HeightFieldContactError::UnsupportedShape(geom.kind()));
    };

    let rel_pose = hf_pose.inverse().compose(geom.pose());
    extract_tight_subgrid_local(chart, geom.shape(), &rel_pose, r_bound, margin)
}

fn extract_tight_subgrid_local(
    chart: &HeightFieldChart,
    shape: &ColliderShape,
    rel_pose: &ColliderPose,
    r_bound: f64,
    margin: f64,
) -> Result<Option<LocalSubgridQuery>, HeightFieldContactError> {
    let ext = chart.extent();
    let r = r_bound + margin;
    let p = rel_pose.position;

    // Fast coarse box-sphere test matching `mjc_hfieldSubgridGeom`.
    if ext.size_x_m < p[0] - r
        || -ext.size_x_m > p[0] + r
        || ext.size_y_m < p[1] - r
        || -ext.size_y_m > p[1] + r
        || chart.max_elevation_m() < p[2] - r
        || chart.base_z_m() > p[2] + r
    {
        return Ok(None);
    }

    // Tight local AABB via exactly 6 support-point evaluations along ±x, ±y, ±z.
    let mut aabb_min = [0.0_f64; 3];
    let mut aabb_max = [0.0_f64; 3];
    for axis in 0..3_usize {
        let mut dir_pos = [0.0_f64; 3];
        dir_pos[axis] = 1.0;
        let local_pos = rel_pose.inverse_transform_vector(dir_pos);
        let Some(sup_pos_local) = shape.support_local(local_pos) else {
            return Err(HeightFieldContactError::UnsupportedShape(shape.kind()));
        };
        let sup_pos = rel_pose.transform_point(sup_pos_local);
        aabb_max[axis] = sup_pos[axis] + margin;

        let mut dir_neg = [0.0_f64; 3];
        dir_neg[axis] = -1.0;
        let local_neg = rel_pose.inverse_transform_vector(dir_neg);
        let Some(sup_neg_local) = shape.support_local(local_neg) else {
            return Err(HeightFieldContactError::UnsupportedShape(shape.kind()));
        };
        let sup_neg = rel_pose.transform_point(sup_neg_local);
        aabb_min[axis] = sup_neg[axis] - margin;
    }

    let Some(subgrid) = chart.aabb_to_subgrid(aabb_min, aabb_max)? else {
        return Ok(None);
    };
    Ok(Some(LocalSubgridQuery {
        subgrid,
        min: aabb_min,
        max: aabb_max,
    }))
}

// ---------------------------------------------------------------------------
// Deduplication & deterministic greedy FPS cap reduction
// ---------------------------------------------------------------------------

/// Merge coincident seam/ridge duplicates in place (requires `candidates`
/// already sorted in ascending [`PrismContactKey`] order). Retains a strictly
/// deeper contact beyond `DEDUP_DIST_TIE_TOL_BASE * max(scale_m, 1.0)`, and
/// breaks floating-point ties in favor of the smallest canonical key so shared
/// diagonal/edge ownership stays stable under `SE(3)` rounding and across warm-
/// started manifold-cache steps.
fn deduplicate_local_candidates(candidates: &mut Vec<LocalCandidate>, scale_m: f64) {
    if candidates.len() <= 1 {
        return;
    }
    let scale = scale_m.max(1.0);
    let pos_tol = DEDUP_POS_TOL_BASE * scale;
    let pos_tol_sq = pos_tol * pos_tol;
    let dist_tie_tol = DEDUP_DIST_TIE_TOL_BASE * scale;

    let mut unique_len = 0_usize;
    let total = candidates.len();
    for i in 0..total {
        let cand = candidates[i];
        let mut merged = false;
        for existing in &mut candidates[..unique_len] {
            let dp = sub3(cand.position, existing.position);
            if dot3(dp, dp) <= pos_tol_sq
                && dot3(cand.normal, existing.normal) >= DEDUP_NORMAL_DOT_MIN
            {
                let delta_d = cand.distance - existing.distance;
                let replace = if delta_d < -dist_tie_tol {
                    true
                } else if delta_d > dist_tie_tol {
                    false
                } else {
                    cand.key < existing.key
                };
                if replace {
                    *existing = cand;
                }
                merged = true;
                break;
            }
        }
        if !merged {
            candidates[unique_len] = cand;
            unique_len += 1;
        }
    }
    candidates.truncate(unique_len);
    // Re-establish strict canonical key order in case a deeper later key replaced an earlier slot.
    candidates.sort_unstable_by_key(|c| c.key);
}

#[inline]
fn compare_seed_rank(
    depth_a: f64,
    key_a: PrismContactKey,
    depth_b: f64,
    key_b: PrismContactKey,
) -> Ordering {
    match depth_a.total_cmp(&depth_b) {
        Ordering::Equal => key_b.cmp(&key_a), // smaller key wins
        other => other,
    }
}

#[inline]
fn compare_fps_rank(
    d2_a: f64,
    depth_a: f64,
    key_a: PrismContactKey,
    d2_b: f64,
    depth_b: f64,
    key_b: PrismContactKey,
) -> Ordering {
    match d2_a.total_cmp(&d2_b) {
        Ordering::Equal => compare_seed_rank(depth_a, key_a, depth_b, key_b),
        other => other,
    }
}

/// Core zero-allocation greedy FPS selection over a slice already sorted in
/// canonical [`PrismContactKey`] order. Populates `selected[0..len]` with
/// exactly `cap.min(len)` `true` marks.
fn select_fps_mask(
    len: usize,
    cap: usize,
    pos_of: impl Fn(usize) -> [f64; 3],
    dist_of: impl Fn(usize) -> f64,
    key_of: impl Fn(usize) -> PrismContactKey,
    selected: &mut Vec<bool>,
    min_dist_sq: &mut Vec<f64>,
) {
    selected.clear();
    min_dist_sq.clear();
    selected.resize(len, false);
    if len <= cap {
        selected.fill(true);
        return;
    }
    if cap == 0 {
        return;
    }
    min_dist_sq.resize(len, f64::INFINITY);

    // Seed at deepest contact `argmax(-distance)`, deterministic tie-break on
    // smallest canonical `(row, col, tri, vert_idx)`.
    let mut best = 0_usize;
    let mut best_depth = -dist_of(0);
    let mut best_key = key_of(0);
    for i in 1..len {
        let depth = -dist_of(i);
        let key = key_of(i);
        if compare_seed_rank(depth, key, best_depth, best_key) == Ordering::Greater {
            best = i;
            best_depth = depth;
            best_key = key;
        }
    }

    for step in 0..cap {
        selected[best] = true;
        if step + 1 == cap {
            break;
        }
        let bp = pos_of(best);
        let mut next_best: Option<usize> = None;
        let mut next_d2 = -1.0_f64;
        let mut next_depth = f64::NEG_INFINITY;
        let mut next_key = PrismContactKey::new(u32::MAX, u32::MAX, u8::MAX, u8::MAX);

        for i in 0..len {
            if selected[i] {
                continue;
            }
            let dp = sub3(pos_of(i), bp);
            let d2 = dot3(dp, dp);
            if d2 < min_dist_sq[i] {
                min_dist_sq[i] = d2;
            }
            let cand_d2 = min_dist_sq[i];
            let cand_depth = -dist_of(i);
            let cand_key = key_of(i);
            let better = next_best.is_none()
                || compare_fps_rank(cand_d2, cand_depth, cand_key, next_d2, next_depth, next_key)
                    == Ordering::Greater;
            if better {
                next_best = Some(i);
                next_d2 = cand_d2;
                next_depth = cand_depth;
                next_key = cand_key;
            }
        }
        let Some(nb) = next_best else {
            break;
        };
        best = nb;
    }
}

/// Deterministic greedy farthest-point sampling (FPS) contact-set reducer
/// matching MuJoCo `filterPreContacts` (`engine_collision_driver.c:3500-3599`).
///
/// 1. Sorts `candidates` in place by canonical [`PrismContactKey`]
///    `(row, col, tri, vert_idx)`, making output completely invariant to input
///    permutation.
/// 2. Seeds selection at the deepest contact `argmax(-distance)`, breaking
///    exact depth ties by smallest `(row, col, tri, vert_idx)`.
/// 3. Greedily picks the remaining candidate maximizing its minimum squared
///    Euclidean distance to all already-selected contacts (ties broken by
///    deepest `-distance`, then smallest canonical key).
/// 4. Compacts selected contacts into `out[..written]` preserving ascending
///    canonical `(row, col, tri, vert_idx)` slot order.
///
/// Returns the number of contacts written (`candidates.len().min(cap)`).
///
/// # Errors
/// Refuses `cap == 0` ([`HeightFieldContactError::InvalidContactCap`]) or
/// `out.len() < cap.min(candidates.len())`
/// ([`HeightFieldContactError::ContactBufferTooSmall`]).
pub fn reduce_contacts_fps(
    candidates: &mut [TaggedContact],
    cap: usize,
    out: &mut [TaggedContact],
    workspace: &mut HeightFieldWorkspace,
) -> Result<usize, HeightFieldContactError> {
    if cap == 0 {
        return Err(HeightFieldContactError::InvalidContactCap);
    }
    let needed = candidates.len().min(cap);
    if out.len() < needed {
        return Err(HeightFieldContactError::ContactBufferTooSmall {
            needed,
            available: out.len(),
        });
    }
    candidates.sort_unstable_by_key(|c| c.key);
    if candidates.len() <= cap {
        out[..candidates.len()].copy_from_slice(candidates);
        return Ok(candidates.len());
    }
    select_fps_mask(
        candidates.len(),
        cap,
        |i| candidates[i].contact.position,
        |i| candidates[i].contact.distance,
        |i| candidates[i].key,
        &mut workspace.selected,
        &mut workspace.min_dist_sq,
    );
    let mut written = 0_usize;
    for (i, &cand) in candidates.iter().enumerate() {
        if workspace.selected[i] {
            out[written] = cand;
            written += 1;
        }
    }
    Ok(written)
}

// ---------------------------------------------------------------------------
// Public Heightfield Narrowphase Entry Point
// ---------------------------------------------------------------------------

/// Collide a posed [`HeightFieldChart`] (shape 1) against a bounded
/// [`PosedPrimitive`] (shape 2: `Sphere`, `Capsule`, `Box`, `Cylinder`, or
/// `Ellipsoid`), writing up to `max_contacts_per_pair` right-handed orthonormal
/// world-frame [`ContactPoint`]s into `out`.
///
/// Pipeline:
/// 1. Validate `hf_pose`, `geom`, `query`, `max_contacts_per_pair >= 1`, and
///    `out.len() >= max_contacts_per_pair`. Refuse `ColliderShape::Plane`.
/// 2. Compute `rel_pose = hf_pose^-1 ∘ geom.pose()` and extract the tight
///    local cell subgrid `[rmin, rmax) x [cmin, cmax)` via 6 support calls.
/// 3. Traverse the heightfield's 2×2 min/max pyramid iteratively (zero heap
///    allocations) to skip sub-blocks strictly below `zmin = aabb_min.z`, and
///    apply the 2-bit [`HeightFieldChart::cell_zmin_mask`] per cell.
/// 4. Collide each active 6-vertex CCW [`fs_geom::heightfield::TrianglePrism`]
///    against `geom` with internal-edge & vertex-star Voronoi normal-cone
///    clamping so flat and smooth interior seams never generate ghost catches
///    while genuine convex ridges and steps remain active.
/// 5. Sort in canonical `(row, col, tri, vert_idx)` order, merge exact seam
///    duplicates, and (if `count > max_contacts_per_pair`) run deterministic
///    greedy FPS cap reduction seeded at `argmax(-distance)`.
/// 6. Transform surviving contacts back to world coordinates via `hf_pose` and
///    build right-handed orthonormal frames using [`make_contact_frame`].
pub fn collide_heightfield(
    chart: &HeightFieldChart,
    hf_pose: &ColliderPose,
    geom: &PosedPrimitive,
    query: &ContactQuery,
    max_contacts_per_pair: usize,
    out: &mut [ContactPoint],
    workspace: &mut HeightFieldWorkspace,
) -> Result<HeightFieldContactReport, HeightFieldContactError> {
    workspace.clear();
    hf_pose.validate()?;
    geom.shape().validate()?;
    geom.pose().validate()?;
    query.validate()?;
    if max_contacts_per_pair == 0 {
        return Err(HeightFieldContactError::InvalidContactCap);
    }
    if out.len() < max_contacts_per_pair {
        return Err(HeightFieldContactError::ContactBufferTooSmall {
            needed: max_contacts_per_pair,
            available: out.len(),
        });
    }
    if u32::try_from(chart.ncell_rows()).is_err() || u32::try_from(chart.ncell_cols()).is_err() {
        return Err(HeightFieldContactError::GridIndexOverflow);
    }
    let Some(r_bound) = geom.shape().bounding_radius() else {
        return Err(HeightFieldContactError::UnsupportedShape(geom.kind()));
    };

    let rel_pose = hf_pose.inverse().compose(geom.pose());
    let Some(local_query) =
        extract_tight_subgrid_local(chart, geom.shape(), &rel_pose, r_bound, query.margin)?
    else {
        return Ok(HeightFieldContactReport {
            count: 0,
            candidates_before_reduction: 0,
            clamped_normals: 0,
            rejected_ghost_contacts: 0,
            reduced_by_fps: false,
            tested_triangles: 0,
            subgrid: None,
        });
    };

    let sg = local_query.subgrid;
    let zmin = local_query.min[2];
    let mut clamped_normals = 0_usize;
    let mut rejected_ghost_contacts = 0_usize;
    let mut tested_triangles = 0_usize;

    {
        let mut sink = LocalContactSink {
            candidates: &mut workspace.candidates,
            clamped_normals: &mut clamped_normals,
            rejected_ghost_contacts: &mut rejected_ghost_contacts,
        };

        // For small subgrids, iterate directly in row-major order; for larger
        // subgrids, cull coarse sub-blocks against the 2×2 min/max pyramid using
        // a fixed stack (zero heap allocations; depth <= 64).
        if sg.cell_count() <= 16 || chart.pyramid_levels() <= 1 {
            for r in sg.rmin..sg.rmax {
                for c in sg.cmin..sg.cmax {
                    test_cell(
                        chart,
                        r,
                        c,
                        zmin,
                        geom.shape(),
                        &rel_pose,
                        query.margin,
                        &mut tested_triangles,
                        &mut sink,
                    );
                }
            }
        } else {
            let mut stack = [(0_usize, 0_usize, 0_usize); 256];
            let mut sp = 0_usize;
            stack[sp] = (chart.pyramid_levels() - 1, 0, 0);
            sp += 1;
            while sp > 0 {
                sp -= 1;
                let (lvl, n_row, n_col) = stack[sp];
                let Some(span) = chart.pyramid_node_span(lvl, n_row, n_col) else {
                    continue;
                };
                if span.rmax <= sg.rmin
                    || span.rmin >= sg.rmax
                    || span.cmax <= sg.cmin
                    || span.cmin >= sg.cmax
                {
                    continue;
                }
                let Some((_, hi_z)) = chart.pyramid_node_bounds(lvl, n_row, n_col) else {
                    continue;
                };
                if hi_z < zmin {
                    continue;
                }
                if lvl == 0 {
                    test_cell(
                        chart,
                        n_row,
                        n_col,
                        zmin,
                        geom.shape(),
                        &rel_pose,
                        query.margin,
                        &mut tested_triangles,
                        &mut sink,
                    );
                    continue;
                }
                let child_lvl = lvl - 1;
                let Some((c_rows, c_cols)) = chart.pyramid_level_dims(child_lvl) else {
                    continue;
                };
                let cr0 = n_row * 2;
                let cc0 = n_col * 2;
                for dr in [1_usize, 0] {
                    let cr = cr0 + dr;
                    if cr >= c_rows {
                        continue;
                    }
                    for dc in [1_usize, 0] {
                        let cc = cc0 + dc;
                        if cc >= c_cols {
                            continue;
                        }
                        stack[sp] = (child_lvl, cr, cc);
                        sp += 1;
                    }
                }
            }
        }
    }

    // Enforce canonical `(row, col, tri, vert_idx)` order (in-place, zero alloc).
    workspace.candidates.sort_unstable_by_key(|c| c.key);

    let scale_m = chart
        .extent()
        .size_x_m
        .max(chart.extent().size_y_m)
        .max(r_bound);
    deduplicate_local_candidates(&mut workspace.candidates, scale_m);

    let candidates_before_reduction = workspace.candidates.len();
    let reduced_by_fps = candidates_before_reduction > max_contacts_per_pair;

    let written = if reduced_by_fps {
        let cands = &workspace.candidates;
        select_fps_mask(
            candidates_before_reduction,
            max_contacts_per_pair,
            |i| cands[i].position,
            |i| cands[i].distance,
            |i| cands[i].key,
            &mut workspace.selected,
            &mut workspace.min_dist_sq,
        );
        let mut count = 0_usize;
        for (i, &cand) in workspace.candidates.iter().enumerate() {
            if workspace.selected[i] {
                out[count] = to_world_contact(hf_pose, &cand, query)?;
                workspace.emitted_keys.push(cand.key);
                count += 1;
            }
        }
        count
    } else {
        for (i, &cand) in workspace.candidates.iter().enumerate() {
            out[i] = to_world_contact(hf_pose, &cand, query)?;
            workspace.emitted_keys.push(cand.key);
        }
        candidates_before_reduction
    };

    Ok(HeightFieldContactReport {
        count: written,
        candidates_before_reduction,
        clamped_normals,
        rejected_ghost_contacts,
        reduced_by_fps,
        tested_triangles,
        subgrid: Some(sg),
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn test_cell(
    chart: &HeightFieldChart,
    row: usize,
    col: usize,
    zmin: f64,
    shape: &ColliderShape,
    rel_pose: &ColliderPose,
    margin: f64,
    tested_triangles: &mut usize,
    sink: &mut LocalContactSink<'_>,
) {
    let mask = chart.cell_zmin_mask(row, col, zmin);
    if mask & 1 != 0
        && let Some(prism) = chart.prism(TriangleId::new(row, col, 0))
    {
        *tested_triangles += 1;
        collide_primitive_prism(chart, &prism, shape, rel_pose, margin, sink);
    }
    if mask & 2 != 0
        && let Some(prism) = chart.prism(TriangleId::new(row, col, 1))
    {
        *tested_triangles += 1;
        collide_primitive_prism(chart, &prism, shape, rel_pose, margin, sink);
    }
}

/// Collide a heightfield terrain chart (shape 1) against a posed 3D
/// [`fs_query::hull::ConvexHull`] (shape 2) by culling overlapping prisms via
/// the chart's 2-bit `zmin` mask and 2×2 min/max pyramid, evaluating each
/// surviving 6-vertex prism with [`crate::multiccd::collide_convex`], and
/// applying the same deterministic seam deduplication and greedy FPS reduction
/// as [`collide_heightfield`].
///
/// Emitted normals point from the heightfield toward the convex hull.
#[allow(clippy::too_many_arguments)]
pub fn collide_heightfield_hull(
    chart: &HeightFieldChart,
    hf_pose: &ColliderPose,
    hull: &fs_query::hull::ConvexHull,
    hull_pose: &ColliderPose,
    query: &ContactQuery,
    ccd_config: &crate::multiccd::GeneralContactConfig,
    max_contacts_per_pair: usize,
    gjk_scratch: &mut fs_query::gjk_epa::GjkEpaScratch,
    out: &mut [ContactPoint],
    workspace: &mut HeightFieldWorkspace,
) -> Result<HeightFieldContactReport, HeightFieldContactError> {
    workspace.clear();
    hf_pose.validate()?;
    hull_pose.validate()?;
    query.validate()?;
    ccd_config
        .validate()
        .map_err(HeightFieldContactError::ConvexPrism)?;
    if max_contacts_per_pair == 0 {
        return Err(HeightFieldContactError::InvalidContactCap);
    }
    if out.len() < max_contacts_per_pair {
        return Err(HeightFieldContactError::ContactBufferTooSmall {
            needed: max_contacts_per_pair,
            available: out.len(),
        });
    }
    if u32::try_from(chart.ncell_rows()).is_err() || u32::try_from(chart.ncell_cols()).is_err() {
        return Err(HeightFieldContactError::GridIndexOverflow);
    }

    let rel_pose = hf_pose.inverse().compose(hull_pose);
    let mut aabb_min = [f64::INFINITY; 3];
    let mut aabb_max = [f64::NEG_INFINITY; 3];
    let mut r_sq_max = 0.0_f64;
    for &v in hull.vertices() {
        let d2 = dot3(v, v);
        if d2 > r_sq_max {
            r_sq_max = d2;
        }
        let p = rel_pose.transform_point(v);
        for axis in 0..3 {
            if p[axis] < aabb_min[axis] {
                aabb_min[axis] = p[axis];
            }
            if p[axis] > aabb_max[axis] {
                aabb_max[axis] = p[axis];
            }
        }
    }
    let r_bound = r_sq_max.sqrt();
    for axis in 0..3 {
        aabb_min[axis] -= query.margin;
        aabb_max[axis] += query.margin;
    }

    let Some(sg) = chart.aabb_to_subgrid(aabb_min, aabb_max)? else {
        return Ok(HeightFieldContactReport {
            count: 0,
            candidates_before_reduction: 0,
            clamped_normals: 0,
            rejected_ghost_contacts: 0,
            reduced_by_fps: false,
            tested_triangles: 0,
            subgrid: None,
        });
    };

    let zmin = aabb_min[2];
    let mut tested_triangles = 0_usize;
    let mut clamped_normals = 0_usize;
    let mut rejected_ghost_contacts = 0_usize;
    let hull_posed = crate::multiccd::PosedConvexCollider::new(
        crate::multiccd::ConvexCollider::Hull(hull),
        rel_pose,
    );
    let local_query = ContactQuery {
        margin: query.margin,
        tangent_hint_world: None,
    };
    let mut prism_buf = [ContactPoint {
        position: [0.0; 3],
        normal: [0.0, 0.0, 1.0],
        tangent1: [1.0, 0.0, 0.0],
        tangent2: [0.0, 1.0, 0.0],
        distance: 0.0,
    }; crate::multiccd::MAX_MULTICCD_CONTACTS];

    let mut test_hull_cell = |row: usize, col: usize| -> Result<(), HeightFieldContactError> {
        let mask = chart.cell_zmin_mask(row, col, zmin);
        for tri in 0..2_u8 {
            if (mask & (1 << tri)) == 0 {
                continue;
            }
            let Some(prism) = chart.prism(TriangleId::new(row, col, tri)) else {
                continue;
            };
            tested_triangles += 1;
            let verts = [
                prism.top[0],
                prism.top[1],
                prism.top[2],
                prism.bottom[0],
                prism.bottom[1],
                prism.bottom[2],
            ];
            let prism_posed = crate::multiccd::PosedConvexCollider::new(
                crate::multiccd::ConvexCollider::HFieldPrism { vertices: verts },
                ColliderPose::IDENTITY,
            );
            let receipt = crate::multiccd::collide_convex(
                &prism_posed,
                &hull_posed,
                &local_query,
                ccd_config,
                gjk_scratch,
                None,
                &mut prism_buf[..ccd_config.max_contacts],
            )
            .map_err(HeightFieldContactError::ConvexPrism)?;
            for (slot, cp) in prism_buf[..receipt.count].iter().enumerate() {
                let mut normal = cp.normal;
                if normal[2] > -0.5 {
                    let (_, feature, _) = closest_point_on_triangle(
                        cp.position,
                        prism.top[0],
                        prism.top[1],
                        prism.top[2],
                    );
                    if let Some(outcome) = chart.clamp_feature_normal(prism.id, feature, normal) {
                        match outcome {
                            EdgeClampOutcome::Unchanged(n) => normal = n,
                            EdgeClampOutcome::Clamped(n) => {
                                let dn = sub3(n, normal);
                                if dot3(dn, dn) > 1.0e-24 {
                                    clamped_normals += 1;
                                }
                                normal = n;
                            }
                            EdgeClampOutcome::RejectedIntoNeighbor { .. } => {
                                rejected_ghost_contacts += 1;
                                continue;
                            }
                        }
                    }
                }
                let dist = if cp.distance == 0.0 { 0.0 } else { cp.distance };
                workspace.candidates.push(LocalCandidate {
                    key: PrismContactKey::new(row as u32, col as u32, tri, slot as u8),
                    position: canonical_vec3(cp.position),
                    normal: canonical_vec3(normal),
                    distance: dist,
                    intrinsic_tangent: None,
                });
            }
        }
        Ok(())
    };

    if sg.cell_count() <= 16 || chart.pyramid_levels() <= 1 {
        for r in sg.rmin..sg.rmax {
            for c in sg.cmin..sg.cmax {
                test_hull_cell(r, c)?;
            }
        }
    } else {
        let mut stack = [(0_usize, 0_usize, 0_usize); 256];
        let mut sp = 0_usize;
        stack[sp] = (chart.pyramid_levels() - 1, 0, 0);
        sp += 1;
        while sp > 0 {
            sp -= 1;
            let (lvl, n_row, n_col) = stack[sp];
            let Some(span) = chart.pyramid_node_span(lvl, n_row, n_col) else {
                continue;
            };
            if span.rmax <= sg.rmin
                || span.rmin >= sg.rmax
                || span.cmax <= sg.cmin
                || span.cmin >= sg.cmax
            {
                continue;
            }
            let Some((_, hi_z)) = chart.pyramid_node_bounds(lvl, n_row, n_col) else {
                continue;
            };
            if hi_z < zmin {
                continue;
            }
            if lvl == 0 {
                test_hull_cell(n_row, n_col)?;
            } else {
                let child_lvl = lvl - 1;
                let base_r = n_row * 2;
                let base_c = n_col * 2;
                for dr in (0..2).rev() {
                    for dc in (0..2).rev() {
                        if sp < stack.len() {
                            stack[sp] = (child_lvl, base_r + dr, base_c + dc);
                            sp += 1;
                        }
                    }
                }
            }
        }
    }

    workspace.candidates.sort_unstable_by_key(|c| c.key);
    let scale_m = chart
        .extent()
        .size_x_m
        .max(chart.extent().size_y_m)
        .max(r_bound);
    deduplicate_local_candidates(&mut workspace.candidates, scale_m);
    let candidates_before_reduction = workspace.candidates.len();
    let reduced_by_fps = candidates_before_reduction > max_contacts_per_pair;
    let written = if reduced_by_fps {
        let cands = &workspace.candidates;
        select_fps_mask(
            candidates_before_reduction,
            max_contacts_per_pair,
            |i| cands[i].position,
            |i| cands[i].distance,
            |i| cands[i].key,
            &mut workspace.selected,
            &mut workspace.min_dist_sq,
        );
        let mut count = 0_usize;
        for (i, &cand) in workspace.candidates.iter().enumerate() {
            if workspace.selected[i] {
                out[count] = to_world_contact(hf_pose, &cand, query)?;
                workspace.emitted_keys.push(cand.key);
                count += 1;
            }
        }
        count
    } else {
        for (i, &cand) in workspace.candidates.iter().enumerate() {
            out[i] = to_world_contact(hf_pose, &cand, query)?;
            workspace.emitted_keys.push(cand.key);
        }
        candidates_before_reduction
    };

    Ok(HeightFieldContactReport {
        count: written,
        candidates_before_reduction,
        clamped_normals,
        rejected_ghost_contacts,
        reduced_by_fps,
        tested_triangles,
        subgrid: Some(sg),
    })
}

#[inline]
fn to_world_contact(
    hf_pose: &ColliderPose,
    cand: &LocalCandidate,
    query: &ContactQuery,
) -> Result<ContactPoint, PrimitiveError> {
    let position = canonical_vec3(hf_pose.transform_point(cand.position));
    let world_normal = canonical_vec3(hf_pose.transform_vector(cand.normal));
    let hint = query
        .tangent_hint_world
        .or_else(|| cand.intrinsic_tangent.map(|t| hf_pose.transform_vector(t)));
    let frame = make_contact_frame(world_normal, hint)?;
    Ok(ContactPoint {
        position,
        normal: canonical_vec3(frame[0]),
        tangent1: canonical_vec3(frame[1]),
        tangent2: canonical_vec3(frame[2]),
        distance: cand.distance,
    })
}
