//! Deterministic 16-bin SAH + Morton-clustered cache-oblivious van Emde Boas
//! (vEB) scene-level broad phase for `fs-render::tracer`.
//!
//! Replaces the per-ray `O(N)` linear scan over `Scene::primitives` for scenes
//! with at least `MIN_INDEXED_PRIMITIVES` bounded meshes/instances/animated
//! instances while preserving bit-identical closest-hit results (including
//! mixed mesh/instance exact-`t` ties) against [`super::intersect_primitives`].
//!
//! Key invariants:
//! - Outward roundoff padding (`1024 * f64::EPSILON * scale` + `next_down`/`next_up`)
//!   plus outward slab bounds guarantee zero false misses on grazing rays.
//! - Primitives without a certified finite world bound (`Chart`, non-finite
//!   vertices, or `AnimatedInstance` without a shutter) are placed in `always`
//!   and evaluated before tree traversal.
//! - Front-to-back near-child traversal uses a 64-entry inline stack (with
//!   spill fallback) and inclusive `node_t_enter <= best_t` culling so every
//!   exact-`t` tie is visited and folded in ascending `primitive_index` order
//!   through [`super::scene_hit_precedes`].

#![forbid(unsafe_code)]

use core::mem::size_of;

use fs_exec::Cx;
use fs_geom::{Aabb, Point3};
use fs_rep_mesh::{aabb_surface_area, morton30_for_point};

use super::{
    PathTime, Primitive, Scene, SceneIntersection, Shape, TracerError, intersect_primitive,
    intersect_primitives, scene_hit_precedes,
};
use crate::charts::Ray;
use crate::instances::SharedGeometry;
use crate::motion::ShutterInterval;
use crate::motion_bounds::{
    FiniteLocalAabb, RigidMotionSegment, RotationSweep, conservative_world_swept_aabb,
};
use crate::tlas::{MAX_TLAS_INSTANCES, derived_local_bounds, swept_instance_bounds};
use crate::tlas_sah::{TLAS_SAH_MIN_INSTANCES, TlasSahBudget, TlasSahCertificate};

const MIN_INDEXED_PRIMITIVES: usize = 8;
const MAX_SAH_BINS: usize = 32;
const HARD_MAX_DEPTH: usize = 60;
const CANCEL_POLL_NODES: usize = 128;

// Conservative outward broad-phase margin matching `photometric::geometry`.
const ROUNDOFF_MARGIN: f64 = 1024.0 * f64::EPSILON;
const SAFE_COORDINATE: f64 = f64::MAX / 64.0;
const UNIT_NORM_TOLERANCE: f64 = 32.0 * f64::EPSILON;
const MIN_ROUNDOFF_SCALE: f64 = f64::MIN_POSITIVE / ROUNDOFF_MARGIN;

/// Traversal counters exposed for performance audits and regression tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneBroadPhaseStats {
    /// Internal and leaf nodes visited during broad-phase traversal.
    pub nodes_visited: u64,
    /// Outward slab AABB tests performed.
    pub aabb_tests: u64,
    /// Leaf primitive narrow-phase intersections performed (including `always`).
    pub primitive_tests: u64,
}

#[derive(Clone, Copy, Debug)]
enum BroadNode {
    Interior {
        aabb: Aabb,
        left: u32,
        right: u32,
    },
    Leaf {
        aabb: Aabb,
        start: u32,
        count: u32,
    },
}

impl BroadNode {
    #[inline]
    fn aabb(&self) -> &Aabb {
        match self {
            Self::Interior { aabb, .. } | Self::Leaf { aabb, .. } => aabb,
        }
    }
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Option<Aabb>,
    count: usize,
}

impl SahBin {
    const EMPTY: Self = Self {
        bounds: None,
        count: 0,
    };

    #[inline]
    fn add(&mut self, aabb: &Aabb) {
        self.bounds = Some(match self.bounds {
            Some(existing) => union(&existing, aabb),
            None => *aabb,
        });
        self.count += 1;
    }
}

/// Immutable, thread-safe SAH + Morton + van Emde Boas broad phase over a
/// [`Scene`]'s primitive list.
#[derive(Clone, Debug)]
pub struct SceneBroadPhase {
    nodes: Vec<BroadNode>,
    order: Vec<u32>,
    always: Vec<u32>,
    primitive_count: usize,
    has_animated: bool,
    shutter: Option<ShutterInterval>,
    maximum_coordinate: f64,
    certificate: TlasSahCertificate,
}

impl SceneBroadPhase {
    /// Automatically build a broad phase for `scene` when it has at least
    /// `MIN_INDEXED_PRIMITIVES` bounded primitives (within `MAX_TLAS_INSTANCES`),
    /// returning `Ok(None)` for tiny or unindexable scenes.
    pub(super) fn for_scene(
        scene: &Scene,
        shutter: Option<ShutterInterval>,
        cx: &Cx<'_>,
    ) -> Result<Option<Self>, TracerError> {
        cx.checkpoint()?;
        if !(MIN_INDEXED_PRIMITIVES..=MAX_TLAS_INSTANCES).contains(&scene.primitives.len()) {
            return Ok(None);
        }
        Self::build(scene, shutter, cx, TlasSahBudget::default())
    }

    /// Build a deterministic SAH + Morton + van Emde Boas broad phase for
    /// `scene` under an explicit [`TlasSahBudget`].
    ///
    /// Returns `Ok(None)` when fewer than `MIN_INDEXED_PRIMITIVES` primitives
    /// have finite conservative world bounds or coordinates exceed the safe
    /// roundoff envelope.
    pub fn build(
        scene: &Scene,
        shutter: Option<ShutterInterval>,
        cx: &Cx<'_>,
        budget: TlasSahBudget,
    ) -> Result<Option<Self>, TracerError> {
        cx.checkpoint()?;
        let n_prims = scene.primitives.len();
        if n_prims < MIN_INDEXED_PRIMITIVES || n_prims > MAX_TLAS_INSTANCES {
            return Ok(None);
        }
        if !(4..=MAX_SAH_BINS).contains(&budget.num_bins)
            || budget.max_depth == 0
            || budget.max_depth > HARD_MAX_DEPTH
            || budget.max_leaf_size == 0
            || budget.max_leaf_size > 16
            || !budget.c_trav.is_finite()
            || budget.c_trav <= 0.0
            || !budget.c_isect.is_finite()
            || budget.c_isect <= 0.0
        {
            return Err(TracerError::InvalidInput);
        }

        let mut indexed_bounds: Vec<Aabb> = Vec::new();
        let mut indexed_prims: Vec<u32> = Vec::new();
        let mut always: Vec<u32> = Vec::new();
        let mut maximum_coordinate = 0.0_f64;
        let mut has_animated = false;

        for (index, primitive) in scene.primitives.iter().enumerate() {
            cx.checkpoint()?;
            if let Some(bounds) = primitive_world_bounds(primitive, shutter, cx)? {
                let scale = coordinate_scale(&bounds);
                if scale.is_finite() && scale <= SAFE_COORDINATE {
                    maximum_coordinate = maximum_coordinate.max(scale);
                    indexed_bounds.push(bounds);
                    indexed_prims.push(index as u32);
                    if matches!(&primitive.shape, Shape::AnimatedInstance(_)) {
                        has_animated = true;
                    }
                } else {
                    always.push(index as u32);
                }
            } else {
                always.push(index as u32);
            }
        }

        let count = indexed_bounds.len();
        if count < MIN_INDEXED_PRIMITIVES || maximum_coordinate > SAFE_COORDINATE {
            return Ok(None);
        }
        let conservative_bytes = count
            .saturating_mul(2)
            .saturating_mul(size_of::<BroadNode>())
            .saturating_add(count.saturating_mul(size_of::<u32>()));
        if conservative_bytes > budget.max_bytes {
            return Ok(None);
        }

        let mut root_aabb = indexed_bounds[0];
        for b in &indexed_bounds[1..] {
            root_aabb = union(&root_aabb, b);
        }

        let mut med_order: Vec<u32> = (0..count as u32).collect();
        let mut med_logical: Vec<BroadNode> = Vec::with_capacity(count.saturating_mul(2));
        build_median_logical(
            cx,
            &indexed_bounds,
            &indexed_prims,
            &root_aabb,
            &mut med_order,
            &mut med_logical,
            0,
            count,
            1,
            &budget,
        )?;
        let (med_sah, med_leaves, med_depth) =
            evaluate_sah(&med_logical, budget.c_trav, budget.c_isect);

        let force_median = budget.fallback_to_median_if_worse && count < TLAS_SAH_MIN_INSTANCES;
        let (chosen_logical, chosen_order, sah_cost, leaf_count, max_depth, used_median_fallback) =
            if force_median {
                (med_logical, med_order, med_sah, med_leaves, med_depth, true)
            } else {
                let mut sah_order: Vec<u32> = (0..count as u32).collect();
                let mut sah_logical: Vec<BroadNode> = Vec::with_capacity(count.saturating_mul(2));
                build_sah_logical(
                    cx,
                    &indexed_bounds,
                    &indexed_prims,
                    &root_aabb,
                    &mut sah_order,
                    &mut sah_logical,
                    0,
                    count,
                    1,
                    &budget,
                )?;
                let (sah, leaves, depth) =
                    evaluate_sah(&sah_logical, budget.c_trav, budget.c_isect);
                if budget.fallback_to_median_if_worse && sah > 0.98 * med_sah {
                    (med_logical, med_order, med_sah, med_leaves, med_depth, true)
                } else {
                    (sah_logical, sah_order, sah, leaves, depth, false)
                }
            };

        cx.checkpoint()?;
        let veb_nodes = layout_veb(&chosen_logical);
        let order: Vec<u32> = chosen_order
            .into_iter()
            .map(|slot| indexed_prims[slot as usize])
            .collect();
        let predicted_speedup = if sah_cost > 0.0 && med_sah.is_finite() {
            med_sah / sah_cost
        } else {
            1.0
        };
        let certificate = TlasSahCertificate {
            sah_cost,
            median_baseline_sah_cost: med_sah,
            predicted_speedup,
            instance_count: count,
            node_count: veb_nodes.len(),
            leaf_count,
            max_depth,
            used_median_fallback,
        };
        Ok(Some(Self {
            nodes: veb_nodes,
            order,
            always,
            primitive_count: n_prims,
            has_animated,
            shutter,
            maximum_coordinate,
            certificate,
        }))
    }

    /// SAH cost and layout certificate emitted during construction.
    #[must_use]
    pub const fn certificate(&self) -> TlasSahCertificate {
        self.certificate
    }

    /// Number of primitives indexed in the SAH+vEB hierarchy.
    #[must_use]
    pub fn indexed_count(&self) -> usize {
        self.order.len()
    }

    /// Closest-hit intersection bit-identical to [`super::intersect_primitives`].
    pub(super) fn intersect(
        &self,
        primitives: &[Primitive],
        cx: &Cx<'_>,
        ray: &Ray,
        ray_time: Option<&PathTime>,
        distance_limit: Option<f64>,
    ) -> Result<Option<SceneIntersection>, TracerError> {
        let mut stats = SceneBroadPhaseStats::default();
        self.intersect_with_stats(primitives, cx, ray, ray_time, distance_limit, &mut stats)
    }

    /// Closest-hit intersection recording traversal counters.
    pub(super) fn intersect_with_stats(
        &self,
        primitives: &[Primitive],
        cx: &Cx<'_>,
        ray: &Ray,
        ray_time: Option<&PathTime>,
        distance_limit: Option<f64>,
        stats: &mut SceneBroadPhaseStats,
    ) -> Result<Option<SceneIntersection>, TracerError> {
        cx.checkpoint()?;
        let mut linear = || {
            stats.primitive_tests += primitives.len() as u64;
            intersect_primitives(primitives, cx, ray, ray_time, distance_limit)
        };
        if self.nodes.is_empty()
            || primitives.len() != self.primitive_count
            || (self.has_animated
                && match ray_time {
                    None => true,
                    Some(rt) => Some(rt.interval) != self.shutter,
                })
        {
            return linear();
        }
        if let Some(limit) = distance_limit
            && (!limit.is_finite() || limit < f64::MIN_POSITIVE)
        {
            return linear();
        }
        let origin_scale = ray
            .origin
            .x
            .abs()
            .max(ray.origin.y.abs())
            .max(ray.origin.z.abs());
        let dir_norm_sq = ray.dir.dot(ray.dir);
        if [
            ray.origin.x,
            ray.origin.y,
            ray.origin.z,
            ray.dir.x,
            ray.dir.y,
            ray.dir.z,
        ]
        .into_iter()
        .any(|v| !v.is_finite())
            || origin_scale > SAFE_COORDINATE
            || !dir_norm_sq.is_finite()
            || (dir_norm_sq - 1.0).abs() > UNIT_NORM_TOLERANCE
        {
            return linear();
        }
        let roundoff_scale = origin_scale.max(self.maximum_coordinate);
        if roundoff_scale < MIN_ROUNDOFF_SCALE {
            return linear();
        }
        let padding = roundoff_scale * ROUNDOFF_MARGIN;
        let max_t = distance_limit.unwrap_or(f64::INFINITY);

        let mut best: Option<SceneIntersection> = None;
        let mut best_t = max_t;
        // Populated ONLY when two or more primitives hit at the exact same f64
        // bit pattern `t == best_t`, preserving exact linear-order resolution
        // even for non-transitive mixed mesh/instance ties.
        let mut tied_hits: Vec<SceneIntersection> = Vec::new();

        // 1. Evaluate unbounded/uncertain primitives first (in ascending order)
        //    to tighten `best_t` before tree traversal.
        for &prim_u32 in &self.always {
            let idx = prim_u32 as usize;
            stats.primitive_tests += 1;
            let current_best_t = if best.is_some() || !tied_hits.is_empty() {
                Some(best_t)
            } else {
                None
            };
            if let Some(candidate) = intersect_primitive(
                idx,
                &primitives[idx],
                cx,
                ray,
                ray_time,
                distance_limit,
                current_best_t,
            )? {
                record_candidate(candidate, &mut best, &mut best_t, &mut tied_hits);
            }
        }

        // 2. Front-to-back near-child traversal of the SAH+vEB tree.
        stats.aabb_tests += 1;
        let Some(root_enter) = padded_slab_t_enter(self.nodes[0].aabb(), ray, best_t, padding)
        else {
            return Ok(resolve_best(primitives, best, tied_hits));
        };

        let mut inline_stack = [(0u32, 0.0f64); 64];
        inline_stack[0] = (0, root_enter);
        let mut sp = 1usize;
        let mut spill: Vec<(u32, f64)> = Vec::new();
        let mut visited = 0usize;

        while sp > 0 || !spill.is_empty() {
            let (node_idx, node_t_enter) = if let Some(top) = spill.pop() {
                top
            } else {
                sp -= 1;
                inline_stack[sp]
            };

            visited += 1;
            if visited.is_multiple_of(CANCEL_POLL_NODES) {
                cx.checkpoint()?;
            }

            // Inclusive `<=` ensures every exact-`t` tied primitive is visited.
            if node_t_enter > best_t {
                continue;
            }

            stats.nodes_visited += 1;
            match self.nodes[node_idx as usize] {
                BroadNode::Interior { left, right, .. } => {
                    stats.aabb_tests += 2;
                    let hit_l =
                        padded_slab_t_enter(self.nodes[left as usize].aabb(), ray, best_t, padding);
                    let hit_r =
                        padded_slab_t_enter(self.nodes[right as usize].aabb(), ray, best_t, padding);
                    let push = |item: (u32, f64),
                                st: &mut [(u32, f64); 64],
                                sp: &mut usize,
                                ov: &mut Vec<(u32, f64)>| {
                        if *sp < st.len() {
                            st[*sp] = item;
                            *sp += 1;
                        } else {
                            ov.push(item);
                        }
                    };
                    match (hit_l, hit_r) {
                        (Some(tl), Some(tr)) => {
                            if tl <= tr {
                                push((right, tr), &mut inline_stack, &mut sp, &mut spill);
                                push((left, tl), &mut inline_stack, &mut sp, &mut spill);
                            } else {
                                push((left, tl), &mut inline_stack, &mut sp, &mut spill);
                                push((right, tr), &mut inline_stack, &mut sp, &mut spill);
                            }
                        }
                        (Some(tl), None) => {
                            push((left, tl), &mut inline_stack, &mut sp, &mut spill);
                        }
                        (None, Some(tr)) => {
                            push((right, tr), &mut inline_stack, &mut sp, &mut spill);
                        }
                        (None, None) => {}
                    }
                }
                BroadNode::Leaf { start, count, .. } => {
                    for slot in start..(start + count) {
                        let idx = self.order[slot as usize] as usize;
                        stats.primitive_tests += 1;
                        let current_best_t = if best.is_some() || !tied_hits.is_empty() {
                            Some(best_t)
                        } else {
                            None
                        };
                        if let Some(candidate) = intersect_primitive(
                            idx,
                            &primitives[idx],
                            cx,
                            ray,
                            ray_time,
                            distance_limit,
                            current_best_t,
                        )? {
                            record_candidate(candidate, &mut best, &mut best_t, &mut tied_hits);
                        }
                    }
                }
            }
        }

        Ok(resolve_best(primitives, best, tied_hits))
    }
}

#[inline]
fn record_candidate(
    candidate: SceneIntersection,
    best: &mut Option<SceneIntersection>,
    best_t: &mut f64,
    tied_hits: &mut Vec<SceneIntersection>,
) {
    if best.is_none() && tied_hits.is_empty() {
        *best_t = candidate.hit.t;
        *best = Some(candidate);
        return;
    }
    if candidate.hit.t < *best_t {
        tied_hits.clear();
        *best_t = candidate.hit.t;
        *best = Some(candidate);
    } else if candidate.hit.t.total_cmp(best_t) == core::cmp::Ordering::Equal {
        if let Some(prev) = best.take() {
            tied_hits.push(prev);
        }
        tied_hits.push(candidate);
    }
}

#[inline]
fn resolve_best(
    primitives: &[Primitive],
    best: Option<SceneIntersection>,
    mut tied_hits: Vec<SceneIntersection>,
) -> Option<SceneIntersection> {
    if tied_hits.is_empty() {
        return best;
    }
    tied_hits.sort_by_key(|hit| hit.primitive_index);
    let mut resolved: Option<SceneIntersection> = None;
    for candidate in tied_hits {
        if scene_hit_precedes(primitives, &candidate, resolved.as_ref()) {
            resolved = Some(candidate);
        }
    }
    resolved
}

fn primitive_world_bounds(
    primitive: &Primitive,
    shutter: Option<ShutterInterval>,
    cx: &Cx<'_>,
) -> Result<Option<Aabb>, TracerError> {
    match &primitive.shape {
        Shape::Mesh(mesh) => mesh_aabb(mesh, cx),
        Shape::Instance(instance) => {
            let SharedGeometry::Mesh(mesh) = instance.geometry() else {
                return Ok(None);
            };
            let Some(local) = mesh_aabb(mesh, cx)? else {
                return Ok(None);
            };
            let Ok(local) = FiniteLocalAabb::try_new(local) else {
                return Ok(None);
            };
            let placement = instance.transform();
            let Ok(constant) =
                RigidMotionSegment::try_new(placement, placement, 0.0, 1.0, RotationSweep::Constant)
            else {
                return Ok(None);
            };
            Ok(conservative_world_swept_aabb(local, constant).ok())
        }
        Shape::AnimatedInstance(instance) => {
            let Some(shutter) = shutter else {
                return Ok(None);
            };
            if !matches!(instance.geometry(), SharedGeometry::Mesh(_)) {
                return Ok(None);
            }
            let Ok(local) = derived_local_bounds(instance.geometry()) else {
                return Ok(None);
            };
            let Ok(mut swept) =
                swept_instance_bounds(core::slice::from_ref(instance), &[local], shutter)
            else {
                return Ok(None);
            };
            Ok(swept.pop())
        }
        Shape::Chart(_) => Ok(None),
    }
}

fn mesh_aabb(mesh: &crate::charts::TriMesh, cx: &Cx<'_>) -> Result<Option<Aabb>, TracerError> {
    let Some(first) = mesh.vertices.first() else {
        return Ok(None);
    };
    let mut low = *first;
    let mut high = *first;
    for (idx, vertex) in mesh.vertices.iter().enumerate() {
        if idx.is_multiple_of(256) {
            cx.checkpoint()?;
        }
        if vertex.iter().any(|c| !c.is_finite()) {
            return Ok(None);
        }
        for axis in 0..3 {
            low[axis] = low[axis].min(vertex[axis]);
            high[axis] = high[axis].max(vertex[axis]);
        }
    }
    Ok(Some(Aabb {
        min: Point3::new(low[0], low[1], low[2]),
        max: Point3::new(high[0], high[1], high[2]),
    }))
}

#[inline]
fn union(a: &Aabb, b: &Aabb) -> Aabb {
    Aabb {
        min: Point3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        max: Point3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    }
}

#[inline]
fn centroid(a: &Aabb) -> [f64; 3] {
    [
        0.5 * a.min.x + 0.5 * a.max.x,
        0.5 * a.min.y + 0.5 * a.max.y,
        0.5 * a.min.z + 0.5 * a.max.z,
    ]
}

#[inline]
fn coordinate_scale(b: &Aabb) -> f64 {
    [b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z]
        .into_iter()
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
}

#[inline]
fn padded_slab_t_enter(aabb: &Aabb, ray: &Ray, t_max: f64, padding: f64) -> Option<f64> {
    let minimum = [
        (aabb.min.x - padding).next_down(),
        (aabb.min.y - padding).next_down(),
        (aabb.min.z - padding).next_down(),
    ];
    let maximum = [
        (aabb.max.x + padding).next_up(),
        (aabb.max.y + padding).next_up(),
        (aabb.max.z + padding).next_up(),
    ];
    if minimum.into_iter().chain(maximum).any(|v| !v.is_finite()) {
        return Some(0.0);
    }
    let origin = [ray.origin.x, ray.origin.y, ray.origin.z];
    let direction = [ray.dir.x, ray.dir.y, ray.dir.z];
    let mut t_enter = 0.0_f64;
    let mut t_exit = t_max;
    for axis in 0..3 {
        if direction[axis] == 0.0 {
            if origin[axis] < minimum[axis] || origin[axis] > maximum[axis] {
                return None;
            }
            continue;
        }
        let inv = direction[axis].recip();
        let mut near = (minimum[axis] - origin[axis]) * inv;
        let mut far = (maximum[axis] - origin[axis]) * inv;
        if near.is_nan() || far.is_nan() {
            return Some(0.0);
        }
        if near > far {
            core::mem::swap(&mut near, &mut far);
        }
        let near_out = near.next_down().next_down();
        let far_out = far.next_up().next_up();
        t_enter = t_enter.max(near_out);
        t_exit = t_exit.min(far_out);
        if t_enter > t_exit {
            return None;
        }
    }
    Some(t_enter)
}

#[allow(clippy::too_many_arguments)]
fn emit_leaf(
    bounds: &[Aabb],
    prims: &[u32],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<BroadNode>,
    start: usize,
    end: usize,
    aabb: Aabb,
) -> u32 {
    order[start..end].sort_unstable_by(|&a, &b| {
        let ca = centroid(&bounds[a as usize]);
        let cb = centroid(&bounds[b as usize]);
        let ma = morton30_for_point(Point3::new(ca[0], ca[1], ca[2]), root_aabb);
        let mb = morton30_for_point(Point3::new(cb[0], cb[1], cb[2]), root_aabb);
        ma.cmp(&mb)
            .then_with(|| prims[a as usize].cmp(&prims[b as usize]))
    });
    let idx = nodes.len() as u32;
    nodes.push(BroadNode::Leaf {
        aabb,
        start: start as u32,
        count: (end - start) as u32,
    });
    idx
}

#[allow(clippy::too_many_arguments)]
fn build_sah_logical(
    cx: &Cx<'_>,
    bounds: &[Aabb],
    prims: &[u32],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<BroadNode>,
    start: usize,
    end: usize,
    depth: usize,
    budget: &TlasSahBudget,
) -> Result<u32, TracerError> {
    if nodes.len().is_multiple_of(CANCEL_POLL_NODES) {
        cx.checkpoint()?;
    }
    let count = end - start;
    let mut aabb = bounds[order[start] as usize];
    let c0 = centroid(&aabb);
    let mut c_min = c0;
    let mut c_max = c0;
    for &slot in &order[start + 1..end] {
        let b = &bounds[slot as usize];
        aabb = union(&aabb, b);
        let c = centroid(b);
        for axis in 0..3 {
            c_min[axis] = c_min[axis].min(c[axis]);
            c_max[axis] = c_max[axis].max(c[axis]);
        }
    }
    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_leaf(
            bounds, prims, root_aabb, order, nodes, start, end, aabb,
        ));
    }

    let parent_area = aabb_surface_area(&aabb);
    let leaf_cost = budget.c_isect * (count as f64);
    let num_bins = budget.num_bins;
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_bin = 0usize;
    let mut found_split = false;

    if parent_area > 0.0 {
        let inv_parent = 1.0 / parent_area;
        for axis in 0..3 {
            let extent = c_max[axis] - c_min[axis];
            if !extent.is_finite() || extent <= 1e-30 {
                continue;
            }
            let scale = (num_bins as f64) / extent;
            let mut bins = [SahBin::EMPTY; MAX_SAH_BINS];
            for &slot in &order[start..end] {
                let c = centroid(&bounds[slot as usize])[axis];
                let raw = ((c - c_min[axis]) * scale).floor();
                let b = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
                bins[b].add(&bounds[slot as usize]);
            }

            let mut left_area = [0.0f64; MAX_SAH_BINS];
            let mut left_count = [0usize; MAX_SAH_BINS];
            let mut l_box: Option<Aabb> = None;
            let mut l_cnt = 0usize;
            for b in 0..(num_bins - 1) {
                if let Some(bb) = bins[b].bounds {
                    l_box = Some(match l_box {
                        Some(acc) => union(&acc, &bb),
                        None => bb,
                    });
                    l_cnt += bins[b].count;
                }
                left_area[b] = l_box.as_ref().map_or(0.0, aabb_surface_area);
                left_count[b] = l_cnt;
            }

            let mut r_box: Option<Aabb> = None;
            let mut r_cnt = 0usize;
            for b in (1..num_bins).rev() {
                if let Some(bb) = bins[b].bounds {
                    r_box = Some(match r_box {
                        Some(acc) => union(&acc, &bb),
                        None => bb,
                    });
                    r_cnt += bins[b].count;
                }
                let split_idx = b - 1;
                let lc = left_count[split_idx];
                if lc == 0 || r_cnt == 0 {
                    continue;
                }
                let ra = r_box.as_ref().map_or(0.0, aabb_surface_area);
                let cost = budget.c_trav
                    + budget.c_isect
                        * (left_area[split_idx] * (lc as f64) + ra * (r_cnt as f64))
                        * inv_parent;
                if cost.is_finite()
                    && (!found_split
                        || cost < best_cost
                        || (cost.to_bits() == best_cost.to_bits()
                            && (axis, split_idx) < (best_axis, best_split_bin)))
                {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = split_idx;
                    found_split = true;
                }
            }
        }
    }

    if !found_split || (count <= 8 && best_cost >= leaf_cost) {
        return Ok(emit_leaf(
            bounds, prims, root_aabb, order, nodes, start, end, aabb,
        ));
    }

    let extent = c_max[best_axis] - c_min[best_axis];
    let scale = (num_bins as f64) / extent;
    let slice = &mut order[start..end];
    let mut split_rel = 0usize;
    for i in 0..slice.len() {
        let c = centroid(&bounds[slice[i] as usize])[best_axis];
        let raw = ((c - c_min[best_axis]) * scale).floor();
        let b = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
        if b <= best_split_bin {
            slice.swap(split_rel, i);
            split_rel += 1;
        }
    }
    if split_rel == 0 || split_rel == slice.len() {
        slice.sort_unstable_by(|&a, &b| {
            let ca = centroid(&bounds[a as usize])[best_axis];
            let cb = centroid(&bounds[b as usize])[best_axis];
            ca.total_cmp(&cb)
                .then_with(|| prims[a as usize].cmp(&prims[b as usize]))
        });
        split_rel = slice.len() / 2;
    }

    let mid = start + split_rel;
    let node_idx = nodes.len() as u32;
    nodes.push(BroadNode::Interior {
        aabb,
        left: 0,
        right: 0,
    });
    let left = build_sah_logical(
        cx,
        bounds,
        prims,
        root_aabb,
        order,
        nodes,
        start,
        mid,
        depth + 1,
        budget,
    )?;
    let right = build_sah_logical(
        cx,
        bounds,
        prims,
        root_aabb,
        order,
        nodes,
        mid,
        end,
        depth + 1,
        budget,
    )?;
    nodes[node_idx as usize] = BroadNode::Interior { aabb, left, right };
    Ok(node_idx)
}

#[allow(clippy::too_many_arguments)]
fn build_median_logical(
    cx: &Cx<'_>,
    bounds: &[Aabb],
    prims: &[u32],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<BroadNode>,
    start: usize,
    end: usize,
    depth: usize,
    budget: &TlasSahBudget,
) -> Result<u32, TracerError> {
    if nodes.len().is_multiple_of(CANCEL_POLL_NODES) {
        cx.checkpoint()?;
    }
    let count = end - start;
    let mut aabb = bounds[order[start] as usize];
    for &slot in &order[start + 1..end] {
        aabb = union(&aabb, &bounds[slot as usize]);
    }
    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_leaf(
            bounds, prims, root_aabb, order, nodes, start, end, aabb,
        ));
    }
    let extents = [
        aabb.max.x - aabb.min.x,
        aabb.max.y - aabb.min.y,
        aabb.max.z - aabb.min.z,
    ];
    let mut axis = 0usize;
    if extents[1] > extents[axis] {
        axis = 1;
    }
    if extents[2] > extents[axis] {
        axis = 2;
    }
    order[start..end].sort_unstable_by(|&a, &b| {
        centroid(&bounds[a as usize])[axis]
            .total_cmp(&centroid(&bounds[b as usize])[axis])
            .then_with(|| prims[a as usize].cmp(&prims[b as usize]))
    });
    let mid = start + count / 2;
    let node_idx = nodes.len() as u32;
    nodes.push(BroadNode::Interior {
        aabb,
        left: 0,
        right: 0,
    });
    let left = build_median_logical(
        cx,
        bounds,
        prims,
        root_aabb,
        order,
        nodes,
        start,
        mid,
        depth + 1,
        budget,
    )?;
    let right = build_median_logical(
        cx,
        bounds,
        prims,
        root_aabb,
        order,
        nodes,
        mid,
        end,
        depth + 1,
        budget,
    )?;
    nodes[node_idx as usize] = BroadNode::Interior { aabb, left, right };
    Ok(node_idx)
}

fn compute_heights(nodes: &[BroadNode]) -> Vec<usize> {
    let mut heights = vec![1usize; nodes.len()];
    for i in (0..nodes.len()).rev() {
        if let BroadNode::Interior { left, right, .. } = nodes[i] {
            heights[i] = 1 + heights[left as usize].max(heights[right as usize]);
        }
    }
    heights
}

fn emit_veb_subtree(
    logical: &[BroadNode],
    root: usize,
    height: usize,
    heights: &[usize],
    old_to_new: &mut [u32],
    out_order: &mut Vec<usize>,
) {
    if height <= 1 {
        old_to_new[root] = out_order.len() as u32;
        out_order.push(root);
        return;
    }
    let top_h = height / 2;
    let mut boundary: Vec<(usize, usize)> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(root, 1)];
    let mut top_nodes: Vec<usize> = Vec::new();
    while let Some((idx, rel_d)) = stack.pop() {
        top_nodes.push(idx);
        if let BroadNode::Interior { left, right, .. } = logical[idx] {
            if rel_d < top_h {
                stack.push((right as usize, rel_d + 1));
                stack.push((left as usize, rel_d + 1));
            } else {
                boundary.push((left as usize, heights[left as usize]));
                boundary.push((right as usize, heights[right as usize]));
            }
        }
    }
    if top_h <= 2 {
        for idx in top_nodes {
            old_to_new[idx] = out_order.len() as u32;
            out_order.push(idx);
        }
    } else {
        emit_veb_truncated(logical, root, top_h, old_to_new, out_order);
    }
    for (sub_root, sub_h) in boundary {
        emit_veb_subtree(logical, sub_root, sub_h, heights, old_to_new, out_order);
    }
}

fn emit_veb_truncated(
    logical: &[BroadNode],
    root: usize,
    depth_limit: usize,
    old_to_new: &mut [u32],
    out_order: &mut Vec<usize>,
) {
    if depth_limit <= 1 {
        old_to_new[root] = out_order.len() as u32;
        out_order.push(root);
        return;
    }
    let top_h = depth_limit / 2;
    let bot_h = depth_limit - top_h;
    let mut boundary: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, usize)> = vec![(root, 1)];
    let mut top_nodes: Vec<usize> = Vec::new();
    while let Some((idx, rel_d)) = stack.pop() {
        top_nodes.push(idx);
        if let BroadNode::Interior { left, right, .. } = logical[idx] {
            if rel_d < top_h {
                stack.push((right as usize, rel_d + 1));
                stack.push((left as usize, rel_d + 1));
            } else {
                boundary.push(left as usize);
                boundary.push(right as usize);
            }
        }
    }
    if top_h <= 2 {
        for idx in top_nodes {
            old_to_new[idx] = out_order.len() as u32;
            out_order.push(idx);
        }
    } else {
        emit_veb_truncated(logical, root, top_h, old_to_new, out_order);
    }
    for sub_root in boundary {
        emit_veb_truncated(logical, sub_root, bot_h, old_to_new, out_order);
    }
}

fn layout_veb(logical: &[BroadNode]) -> Vec<BroadNode> {
    if logical.is_empty() {
        return Vec::new();
    }
    let heights = compute_heights(logical);
    let mut old_to_new = vec![u32::MAX; logical.len()];
    let mut out_order = Vec::with_capacity(logical.len());
    emit_veb_subtree(logical, 0, heights[0], &heights, &mut old_to_new, &mut out_order);
    let mut out = Vec::with_capacity(logical.len());
    for &old_idx in &out_order {
        let remapped = match logical[old_idx] {
            BroadNode::Interior { aabb, left, right } => BroadNode::Interior {
                aabb,
                left: old_to_new[left as usize],
                right: old_to_new[right as usize],
            },
            leaf @ BroadNode::Leaf { .. } => leaf,
        };
        out.push(remapped);
    }
    out
}

fn evaluate_sah(nodes: &[BroadNode], c_trav: f64, c_isect: f64) -> (f64, usize, usize) {
    if nodes.is_empty() {
        return (0.0, 0, 0);
    }
    let root_area = aabb_surface_area(nodes[0].aabb());
    let mut leaf_count = 0usize;
    let mut total = 0usize;
    let mut internal_area = 0.0f64;
    let mut leaf_weighted = 0.0f64;
    for node in nodes {
        let area = aabb_surface_area(node.aabb());
        match *node {
            BroadNode::Leaf { count, .. } => {
                leaf_count += 1;
                total += count as usize;
                leaf_weighted += area * (count as f64);
            }
            BroadNode::Interior { .. } => {
                internal_area += area;
            }
        }
    }
    let max_depth = compute_heights(nodes)[0];
    if root_area <= 0.0 {
        return (c_isect * (total as f64), leaf_count, max_depth);
    }
    let sah = (c_trav * internal_area + c_isect * leaf_weighted) / root_area;
    (sah, leaf_count, max_depth)
}

#[cfg(test)]
mod tests {
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_blake3::hash_domain;
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};
    use fs_geom::Vec3;

    use super::*;
    use crate::animated_instances::{
        AnimatedGeometryInstance, RigidTransformTrajectory, TransformKeyframe,
    };
    use crate::charts::TriMesh;
    use crate::instances::{GeometryInstance, RigidTransform};
    use crate::lighting::RectLight;
    use crate::motion::{
        NormalizedShutterTime, ShotTimeBounds, ShutterConvention, ShutterDistribution,
    };
    use crate::spectral::lift_rgb;
    use crate::tracer::{Camera, DirectStrategy, Material, Sampler, Settings, render};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 19,
                    kernel_id: 23,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    fn box_mesh(min: [f64; 3], max: [f64; 3]) -> TriMesh {
        let verts = vec![
            [min[0], min[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], max[1], min[2]],
            [min[0], max[1], min[2]],
            [min[0], min[1], max[2]],
            [max[0], min[1], max[2]],
            [max[0], max[1], max[2]],
            [min[0], max[1], max[2]],
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriMesh::new(verts, tris)
    }

    fn unit_cube_shared() -> SharedGeometry {
        SharedGeometry::mesh(box_mesh([-0.15, -0.15, -0.15], [0.15, 0.15, 0.15]))
    }

    fn lambert(v: f64) -> Material {
        Material::Lambertian {
            reflectance: lift_rgb([v, v, v]),
        }
    }

    fn test_camera() -> Camera {
        Camera {
            eye: Point3::new(0.0, 0.0, 2.0),
            forward: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            half_tan: 0.5,
        }
    }

    #[test]
    fn scene_broad_phase_sah_veb_matches_linear_intersect_bit_identically_on_mixed_primitives_and_ties()
    {
        with_cx(|cx| {
            let shared = unit_cube_shared();
            let shared_id = hash_domain("test.broad_phase.shared_cube", b"v1");
            let mut primitives = Vec::new();
            let shutter = ShutterInterval::resolve(
                0.0,
                1.0,
                ShutterConvention::FrontLoaded,
                ShutterDistribution::UniformCounterV1,
                ShotTimeBounds::try_new(-10.0, 10.0).unwrap(),
            )
            .unwrap();

            // 1. 48 spatially separated static meshes, static instances, and animated
            //    instances in a 4x4x3 grid.
            let mut next_id = 100u64;
            for ix in 0..4 {
                for iy in 0..4 {
                    for iz in 0..3 {
                        let cx_pos = -3.0 + 2.0 * (ix as f64);
                        let cy_pos = -3.0 + 2.0 * (iy as f64);
                        let cz_pos = -2.0 - 2.0 * (iz as f64);
                        let shape = if (ix + iy + iz) % 3 == 0 {
                            Shape::Mesh(box_mesh(
                                [cx_pos - 0.15, cy_pos - 0.15, cz_pos - 0.15],
                                [cx_pos + 0.15, cy_pos + 0.15, cz_pos + 0.15],
                            ))
                        } else if (ix + iy + iz) % 3 == 1 {
                            let inst = GeometryInstance::try_new(
                                next_id,
                                shared_id,
                                shared.clone(),
                                RigidTransform::try_new(
                                    [0.0, 0.0, 0.0, 1.0],
                                    [cx_pos, cy_pos, cz_pos],
                                )
                                .unwrap(),
                            )
                            .unwrap();
                            next_id += 1;
                            Shape::Instance(inst)
                        } else {
                            let vel = [0.05, 0.0, 0.0];
                            let k0 = TransformKeyframe::try_new(
                                0.0,
                                RigidTransform::try_new(
                                    [0.0, 0.0, 0.0, 1.0],
                                    [cx_pos, cy_pos, cz_pos],
                                )
                                .unwrap(),
                                vel,
                            )
                            .unwrap();
                            let k1 = TransformKeyframe::try_new(
                                1.0,
                                RigidTransform::try_new(
                                    [0.0, 0.0, 0.0, 1.0],
                                    [cx_pos + 0.05, cy_pos, cz_pos],
                                )
                                .unwrap(),
                                vel,
                            )
                            .unwrap();
                            let traj = RigidTransformTrajectory::try_new(vec![k0, k1]).unwrap();
                            let anim = AnimatedGeometryInstance::try_new(
                                next_id,
                                shared_id,
                                shared.clone(),
                                traj,
                            )
                            .unwrap();
                            next_id += 1;
                            Shape::AnimatedInstance(anim)
                        };
                        primitives.push(Primitive {
                            shape,
                            material: lambert(0.6),
                            emission: None,
                        });
                    }
                }
            }

            // 2. Deliberate 3-way exact-t coincident tie cluster:
            //    Instance(id=50) @ idx 48, Mesh @ idx 49, Instance(id=10) @ idx 50.
            let tie_t = RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, -1.0]).unwrap();
            primitives.push(Primitive {
                shape: Shape::Instance(
                    GeometryInstance::try_new(50, shared_id, shared.clone(), tie_t).unwrap(),
                ),
                material: lambert(0.4),
                emission: None,
            });
            primitives.push(Primitive {
                shape: Shape::Mesh(box_mesh([-0.15, -0.15, -1.15], [0.15, 0.15, -0.85])),
                material: lambert(0.5),
                emission: None,
            });
            primitives.push(Primitive {
                shape: Shape::Instance(
                    GeometryInstance::try_new(10, shared_id, shared, tie_t).unwrap(),
                ),
                material: lambert(0.6),
                emission: None,
            });

            let scene = Scene {
                primitives,
                lights: Vec::new(),
                environment: None,
                camera: test_camera(),
            };

            let bp = SceneBroadPhase::build(&scene, Some(shutter), cx, TlasSahBudget::default())
                .expect("broad phase build succeeds")
                .expect("scene with 51 bounded primitives builds hierarchy");
            let cert = bp.certificate();
            assert_eq!(bp.indexed_count(), 51);
            assert!(cert.sah_cost.is_finite() && cert.sah_cost > 0.0);
            assert!(cert.sah_cost <= cert.median_baseline_sah_cost + 1e-12);
            assert!(cert.predicted_speedup >= 1.0 - 1e-12);

            let path_time = PathTime {
                interval: shutter,
                normalized: NormalizedShutterTime::try_new(0.35).unwrap(),
                cached_animated: [const { None }; super::super::PATH_ANIMATED_INSTANCE_CACHE_CAPACITY],
            };

            let mut stats = SceneBroadPhaseStats::default();
            let mut total_hits = 0usize;
            let mut rays = Vec::new();
            // Direct ray into the 3-way coincident tie cluster.
            rays.push(Ray {
                origin: Point3::new(0.0, 0.0, 1.0),
                dir: Vec3::new(0.0, 0.0, -1.0),
            });
            // Targeted rays through every (ix, iy) column of the 4x4x3 grid so
            // static meshes, static instances, and animated instances are all
            // directly hit and bit-compared against linear traversal.
            for ix in 0..4 {
                for iy in 0..4 {
                    let cx_pos = -3.0 + 2.0 * (ix as f64);
                    let cy_pos = -3.0 + 2.0 * (iy as f64);
                    rays.push(Ray {
                        origin: Point3::new(cx_pos, cy_pos, 1.0),
                        dir: Vec3::new(0.0, 0.0, -1.0),
                    });
                }
            }
            // Deterministic fan of 120 rays across the 4x4x3 grid.
            for k in 0..120u32 {
                let u = ((k % 12) as f64 - 5.5) * 0.65;
                let v = ((k / 12) as f64 - 4.5) * 0.65;
                let raw = Vec3::new(u, v, -4.0);
                let dir = raw.scale(1.0 / raw.norm());
                rays.push(Ray {
                    origin: Point3::new(0.1 * ((k % 3) as f64 - 1.0), 0.0, 2.5),
                    dir,
                });
            }

            for ray in &rays {
                let expected =
                    intersect_primitives(&scene.primitives, cx, ray, Some(&path_time), None)
                        .expect("linear intersect");
                let actual = bp
                    .intersect_with_stats(
                        &scene.primitives,
                        cx,
                        ray,
                        Some(&path_time),
                        None,
                        &mut stats,
                    )
                    .expect("broad phase intersect");
                match (expected, actual) {
                    (None, None) => {}
                    (Some(e), Some(a)) => {
                        total_hits += 1;
                        assert_eq!(a.primitive_index, e.primitive_index);
                        assert_eq!(a.hit.t.to_bits(), e.hit.t.to_bits());
                        assert_eq!(a.hit.point.x.to_bits(), e.hit.point.x.to_bits());
                        assert_eq!(a.hit.point.y.to_bits(), e.hit.point.y.to_bits());
                        assert_eq!(a.hit.point.z.to_bits(), e.hit.point.z.to_bits());
                        assert_eq!(
                            a.instance_hit.as_ref().map(|h| h.object_id),
                            e.instance_hit.as_ref().map(|h| h.object_id)
                        );
                    }
                    (e, a) => panic!(
                        "mismatch on ray {ray:?}: expected={:?}, actual={:?}",
                        e.map(|h| (h.primitive_index, h.hit.t)),
                        a.map(|h| (h.primitive_index, h.hit.t)),
                    ),
                }
            }

            assert!(total_hits >= 10, "expected substantial ray hits, got {total_hits}");
            let linear_prim_tests = (rays.len() * scene.primitives.len()) as u64;
            assert!(
                stats.primitive_tests * 3 < linear_prim_tests,
                "SAH+vEB broad phase must cut primitive tests by >3x: {} vs linear {}",
                stats.primitive_tests,
                linear_prim_tests
            );
        });
    }

    #[test]
    fn scene_broad_phase_wired_into_path_tracer_renders_clean_multi_object_film() {
        with_cx(|cx| {
            let shared = unit_cube_shared();
            let shared_id = hash_domain("test.broad_phase.render_cube", b"v1");
            let mut primitives = Vec::new();
            // Ceiling area light at y = 2.0 matching RectLight corner/edges.
            let light_verts = vec![
                [-0.6, 2.0, -2.6],
                [0.6, 2.0, -2.6],
                [0.6, 2.0, -1.4],
                [-0.6, 2.0, -1.4],
            ];
            let light_tris = vec![[0, 1, 2], [0, 2, 3]];
            let light_spec = lift_rgb([1.0, 1.0, 1.0]);
            primitives.push(Primitive {
                shape: Shape::Mesh(TriMesh::new(light_verts, light_tris)),
                material: lambert(0.05),
                emission: Some((light_spec, 12.0)),
            });
            // Floor plane at y = -1.0.
            primitives.push(Primitive {
                shape: Shape::Mesh(box_mesh([-4.0, -1.1, -6.0], [4.0, -1.0, 2.0])),
                material: lambert(0.7),
                emission: None,
            });
            // 16 instanced blocks so `scene.primitives.len() == 18 >= 8`
            // automatically engages `SceneBroadPhase` inside `tracer::render`.
            let mut obj_id = 1u64;
            for ix in 0..4 {
                for iz in 0..4 {
                    let x = -1.2 + 0.8 * (ix as f64);
                    let z = -1.2 - 0.8 * (iz as f64);
                    let inst = GeometryInstance::try_new(
                        obj_id,
                        shared_id,
                        shared.clone(),
                        RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], [x, -0.85, z]).unwrap(),
                    )
                    .unwrap();
                    obj_id += 1;
                    primitives.push(Primitive {
                        shape: Shape::Instance(inst),
                        material: lambert(0.55),
                        emission: None,
                    });
                }
            }
            let light = RectLight {
                corner: Point3::new(-0.6, 2.0, -2.6),
                edge_u: Vec3::new(1.2, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 0.0, 1.2),
                prim: 0,
                emission: (light_spec, 12.0),
            };
            let scene = Scene {
                primitives,
                lights: vec![light],
                environment: None,
                camera: test_camera(),
            };
            let settings = Settings {
                width: 8,
                height: 8,
                spp: 4,
                max_depth: 3,
                sampler: Sampler::Iid,
                strategy: DirectStrategy::Mis,
                seed: 2026,
            };

            let lighting = super::super::validate_scene(&scene, cx, None).expect("validate_scene");
            assert!(
                lighting.broad_phase.is_some(),
                "18-primitive scene must engage SAH+vEB broad phase"
            );
            let film_a = render(&scene, cx, &settings).expect("render A");
            let film_b = render(&scene, cx, &settings).expect("render B");
            assert_eq!(film_a.xyz.len(), 64);
            let max_y = film_a
                .xyz
                .iter()
                .map(|c| c[1])
                .fold(0.0_f64, f64::max);
            assert!(
                max_y > 0.0 && max_y.is_finite(),
                "expected lit image, max_y={max_y}"
            );
            for (pa, pb) in film_a.xyz.iter().zip(&film_b.xyz) {
                for ch in 0..3 {
                    assert_eq!(pa[ch].to_bits(), pb[ch].to_bits());
                }
            }
        });
    }
}
