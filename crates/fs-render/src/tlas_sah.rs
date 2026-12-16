//! Opt-in deterministic 16-bin SAH + Morton-clustered cache-oblivious van Emde
//! Boas (vEB) TLAS for `fs-render` (bead `frankensim-alien-w2-root-wbmsu.2`).
//!
//! Legacy [`AnimatedTlas::build`] (median-split DFS layout) and its
//! [`crate::tlas::TLAS_FINGERPRINT_DOMAIN`] receipts remain untouched. Callers
//! opting into [`AnimatedTlas::build_sah_veb`] or
//! [`AnimatedTlas::build_derived_sah_veb`] receive:
//!
//! - identical shutter/trajectory/swept-bound admission checks and outward
//!   `next_down`/`next_up` slab rounding;
//! - deterministic binned SAH partitioning over swept instance AABBs with
//!   strict `(axis, bin, object_id)` tie-breaking and 30-bit Morton leaf
//!   clustering (reusing `fs_rep_mesh::{aabb_surface_area, morton30_for_point}`);
//! - cache-oblivious van Emde Boas (vEB) half-height flat layout preserving
//!   `parent_idx < child_idx` for every edge so [`AnimatedTlas::refit`]'s
//!   bottom-up reverse pass works unchanged;
//! - zero-allocation inline-stack front-to-back near-child traversal
//!   ([`AnimatedTlas::intersect_front_to_back`]) with inclusive
//!   `t_enter <= best_t` culling so tie-breaking `(min t, min object_id)` is
//!   bit-identical to [`crate::tlas::brute_force_intersect`];
//! - domain-separated fingerprint ([`TLAS_SAH_VEB_FINGERPRINT_DOMAIN`]) and an
//!   explicit [`TlasSahCertificate`].

use core::mem::size_of;
use fs_exec::Cx;
use fs_geom::{Aabb, Point3};
use fs_rep_mesh::{aabb_surface_area, morton30_for_point};

use crate::animated_instances::AnimatedGeometryInstance;
use crate::charts::Ray;
use crate::instances::InstanceHit;
use crate::motion::{ShutterInterval, TimedRay};
use crate::motion_bounds::FiniteLocalAabb;
use crate::tlas::{
    AnimatedTlas, CANCEL_POLL_NODES, TlasError, TlasNode, TlasTraversalCounters, centroid,
    derived_local_bounds, fingerprint_of_with_domain, swept_instance_bounds, union,
};

/// Versioned domain for SAH+vEB TLAS fingerprints (distinct from legacy median
/// `TLAS_FINGERPRINT_DOMAIN` so replay caches never conflate acceleration layouts).
pub const TLAS_SAH_VEB_FINGERPRINT_DOMAIN: &str =
    "org.frankensim.fs-render.animated-tlas-sah-veb.v1";

/// Minimum instance count below which TLAS SAH deterministically falls back to
/// median splitting.
pub const TLAS_SAH_MIN_INSTANCES: usize = 32;

const MAX_TLAS_SAH_BINS: usize = 32;
const HARD_TLAS_MAX_DEPTH: usize = 60;

/// Explicit work, depth, and memory budget for SAH+vEB TLAS construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TlasSahBudget {
    /// Centroid bins per axis (`4..=32`, default `16`).
    pub num_bins: usize,
    /// Maximum tree depth (`1..=60`, default `48`).
    pub max_depth: usize,
    /// Maximum instances per leaf (`1..=16`, default `2`).
    pub max_leaf_size: usize,
    /// Retained node+order byte ceiling.
    pub max_bytes: usize,
    /// SAH traversal cost `C_trav` (default `1.0`).
    pub c_trav: f64,
    /// SAH instance-intersection cost `C_isect` (default `2.0`).
    pub c_isect: f64,
    /// Fall back to median partitioning when `n < 32` or SAH fails to beat
    /// `0.98 * median_sah_cost`.
    pub fallback_to_median_if_worse: bool,
}

impl Default for TlasSahBudget {
    fn default() -> Self {
        Self {
            num_bins: 16,
            max_depth: 48,
            max_leaf_size: 2,
            max_bytes: 64 * 1024 * 1024,
            c_trav: 1.0,
            c_isect: 2.0,
            fallback_to_median_if_worse: true,
        }
    }
}

/// Compiled SAH cost and locality certificate for a SAH+vEB [`AnimatedTlas`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TlasSahCertificate {
    /// Achieved SAH cost of the returned TLAS.
    pub sah_cost: f64,
    /// Deterministic median-split baseline SAH cost on the same swept bounds.
    pub median_baseline_sah_cost: f64,
    /// Predicted traversal speedup (`median_baseline_sah_cost / sah_cost`).
    pub predicted_speedup: f64,
    /// Instance count.
    pub instance_count: usize,
    /// Flat node count (internal + leaf).
    pub node_count: usize,
    /// Leaf count.
    pub leaf_count: usize,
    /// Maximum root-to-leaf tree depth.
    pub max_depth: usize,
    /// Whether the deterministic median-split fallback was engaged.
    pub used_median_fallback: bool,
}

/// Opt-in BLAS/TLAS acceleration policy for scene construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AccelBuildPolicy {
    /// Legacy median-split DFS acceleration (preserves all existing fingerprints).
    MedianLegacy,
    /// Deterministic binned SAH + Morton + van Emde Boas acceleration.
    SahVeb(TlasSahBudget),
}

impl Default for AccelBuildPolicy {
    fn default() -> Self {
        Self::MedianLegacy
    }
}

#[derive(Clone, Copy)]
struct TlasBin {
    bounds: Option<Aabb>,
    count: usize,
}

impl TlasBin {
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

fn validate_tlas_budget(budget: &TlasSahBudget, n: usize) -> Result<(), TlasError> {
    if !(4..=MAX_TLAS_SAH_BINS).contains(&budget.num_bins)
        || budget.max_depth == 0
        || budget.max_depth > HARD_TLAS_MAX_DEPTH
        || budget.max_leaf_size == 0
        || budget.max_leaf_size > 16
        || !budget.c_trav.is_finite()
        || budget.c_trav <= 0.0
        || !budget.c_isect.is_finite()
        || budget.c_isect <= 0.0
    {
        return Err(TlasError::InstanceBudgetExceeded { supplied: n });
    }
    let conservative_bytes = n
        .saturating_mul(2)
        .saturating_mul(size_of::<TlasNode>())
        .saturating_add(n.saturating_mul(size_of::<u32>()));
    if conservative_bytes > budget.max_bytes {
        return Err(TlasError::InstanceBudgetExceeded { supplied: n });
    }
    Ok(())
}

fn emit_tlas_leaf(
    swept: &[Aabb],
    instances: &[AnimatedGeometryInstance],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<TlasNode>,
    start: usize,
    end: usize,
    aabb: Aabb,
) -> u32 {
    order[start..end].sort_unstable_by(|&a, &b| {
        let ca = centroid(&swept[a as usize]);
        let cb = centroid(&swept[b as usize]);
        let ma = morton30_for_point(Point3::new(ca[0], ca[1], ca[2]), root_aabb);
        let mb = morton30_for_point(Point3::new(cb[0], cb[1], cb[2]), root_aabb);
        ma.cmp(&mb).then_with(|| {
            instances[a as usize]
                .object_id()
                .cmp(&instances[b as usize].object_id())
        })
    });
    let idx = nodes.len() as u32;
    nodes.push(TlasNode::Leaf {
        aabb,
        start: start as u32,
        count: (end - start) as u32,
    });
    idx
}

#[allow(clippy::too_many_arguments)]
fn build_tlas_sah_logical(
    cx: &Cx<'_>,
    swept: &[Aabb],
    instances: &[AnimatedGeometryInstance],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<TlasNode>,
    start: usize,
    end: usize,
    depth: usize,
    budget: &TlasSahBudget,
) -> Result<u32, TlasError> {
    if nodes.len().is_multiple_of(CANCEL_POLL_NODES) {
        cx.checkpoint()?;
    }
    let count = end - start;
    let mut aabb = swept[order[start] as usize];
    let c0 = centroid(&aabb);
    let mut c_min = c0;
    let mut c_max = c0;
    for &slot in &order[start + 1..end] {
        let b = &swept[slot as usize];
        aabb = union(&aabb, b);
        let c = centroid(b);
        for axis in 0..3 {
            c_min[axis] = c_min[axis].min(c[axis]);
            c_max[axis] = c_max[axis].max(c[axis]);
        }
    }

    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_tlas_leaf(
            swept, instances, root_aabb, order, nodes, start, end, aabb,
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
            let mut bins = [TlasBin::EMPTY; MAX_TLAS_SAH_BINS];
            for &slot in &order[start..end] {
                let c = centroid(&swept[slot as usize])[axis];
                let raw = ((c - c_min[axis]) * scale).floor();
                let b = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
                bins[b].add(&swept[slot as usize]);
            }

            let mut left_area = [0.0f64; MAX_TLAS_SAH_BINS];
            let mut left_count = [0usize; MAX_TLAS_SAH_BINS];
            let mut l_box: Option<Aabb> = None;
            let mut l_cnt = 0usize;
            for i in 0..(num_bins - 1) {
                if let Some(bb) = bins[i].bounds {
                    l_box = Some(match l_box {
                        Some(ex) => union(&ex, &bb),
                        None => bb,
                    });
                }
                l_cnt += bins[i].count;
                left_count[i] = l_cnt;
                left_area[i] = l_box.as_ref().map_or(0.0, aabb_surface_area);
            }

            let mut right_area = [0.0f64; MAX_TLAS_SAH_BINS];
            let mut right_count = [0usize; MAX_TLAS_SAH_BINS];
            let mut r_box: Option<Aabb> = None;
            let mut r_cnt = 0usize;
            for i in (0..(num_bins - 1)).rev() {
                if let Some(bb) = bins[i + 1].bounds {
                    r_box = Some(match r_box {
                        Some(ex) => union(&ex, &bb),
                        None => bb,
                    });
                }
                r_cnt += bins[i + 1].count;
                right_count[i] = r_cnt;
                right_area[i] = r_box.as_ref().map_or(0.0, aabb_surface_area);
            }

            for i in 0..(num_bins - 1) {
                if left_count[i] == 0 || right_count[i] == 0 {
                    continue;
                }
                let cost = budget.c_trav
                    + budget.c_isect
                        * ((left_area[i] * inv_parent) * (left_count[i] as f64)
                            + (right_area[i] * inv_parent) * (right_count[i] as f64));
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = i;
                    found_split = true;
                }
            }
        }
    }

    let middle = if found_split && best_cost < leaf_cost {
        let extent = c_max[best_axis] - c_min[best_axis];
        let scale = (num_bins as f64) / extent;
        // Sort deterministically by `(bin <= best_split_bin ? 0 : 1, object_id)`
        // so left/right subsets are independent of input permutation.
        order[start..end].sort_unstable_by(|&a, &b| {
            let bin_of = |slot: u32| {
                let c = centroid(&swept[slot as usize])[best_axis];
                let raw = ((c - c_min[best_axis]) * scale).floor();
                let bin = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
                u8::from(bin > best_split_bin)
            };
            bin_of(a).cmp(&bin_of(b)).then_with(|| {
                instances[a as usize]
                    .object_id()
                    .cmp(&instances[b as usize].object_id())
            })
        });
        let split_count = order[start..end]
            .iter()
            .take_while(|&&slot| {
                let c = centroid(&swept[slot as usize])[best_axis];
                let raw = ((c - c_min[best_axis]) * scale).floor();
                let bin = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
                bin <= best_split_bin
            })
            .count();
        if split_count == 0 || split_count == count {
            start + count / 2
        } else {
            start + split_count
        }
    } else if count <= budget.max_leaf_size * 2 {
        return Ok(emit_tlas_leaf(
            swept, instances, root_aabb, order, nodes, start, end, aabb,
        ));
    } else {
        let mut axis = 0usize;
        let mut widest = c_max[0] - c_min[0];
        for cand in 1..3 {
            let w = c_max[cand] - c_min[cand];
            if w > widest {
                widest = w;
                axis = cand;
            }
        }
        order[start..end].sort_unstable_by(|&a, &b| {
            centroid(&swept[a as usize])[axis]
                .total_cmp(&centroid(&swept[b as usize])[axis])
                .then_with(|| {
                    instances[a as usize]
                        .object_id()
                        .cmp(&instances[b as usize].object_id())
                })
        });
        start + count / 2
    };

    let idx = nodes.len() as u32;
    nodes.push(TlasNode::Interior {
        aabb,
        left: 0,
        right: 0,
    });
    let left = build_tlas_sah_logical(
        cx,
        swept,
        instances,
        root_aabb,
        order,
        nodes,
        start,
        middle,
        depth + 1,
        budget,
    )?;
    let right = build_tlas_sah_logical(
        cx,
        swept,
        instances,
        root_aabb,
        order,
        nodes,
        middle,
        end,
        depth + 1,
        budget,
    )?;
    nodes[idx as usize] = TlasNode::Interior { aabb, left, right };
    Ok(idx)
}

fn build_tlas_median_logical(
    cx: &Cx<'_>,
    swept: &[Aabb],
    instances: &[AnimatedGeometryInstance],
    root_aabb: &Aabb,
    order: &mut [u32],
    nodes: &mut Vec<TlasNode>,
    start: usize,
    end: usize,
    depth: usize,
    budget: &TlasSahBudget,
) -> Result<u32, TlasError> {
    if nodes.len().is_multiple_of(CANCEL_POLL_NODES) {
        cx.checkpoint()?;
    }
    let count = end - start;
    let mut aabb = swept[order[start] as usize];
    let c0 = centroid(&aabb);
    let mut c_min = c0;
    let mut c_max = c0;
    for &slot in &order[start + 1..end] {
        let b = &swept[slot as usize];
        aabb = union(&aabb, b);
        let c = centroid(b);
        for axis in 0..3 {
            c_min[axis] = c_min[axis].min(c[axis]);
            c_max[axis] = c_max[axis].max(c[axis]);
        }
    }
    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_tlas_leaf(
            swept, instances, root_aabb, order, nodes, start, end, aabb,
        ));
    }
    let mut axis = 0usize;
    let mut widest = c_max[0] - c_min[0];
    for cand in 1..3 {
        let w = c_max[cand] - c_min[cand];
        if w > widest {
            widest = w;
            axis = cand;
        }
    }
    order[start..end].sort_unstable_by(|&a, &b| {
        centroid(&swept[a as usize])[axis]
            .total_cmp(&centroid(&swept[b as usize])[axis])
            .then_with(|| {
                instances[a as usize]
                    .object_id()
                    .cmp(&instances[b as usize].object_id())
            })
    });
    let middle = start + count / 2;
    let idx = nodes.len() as u32;
    nodes.push(TlasNode::Interior {
        aabb,
        left: 0,
        right: 0,
    });
    let left = build_tlas_median_logical(
        cx,
        swept,
        instances,
        root_aabb,
        order,
        nodes,
        start,
        middle,
        depth + 1,
        budget,
    )?;
    let right = build_tlas_median_logical(
        cx,
        swept,
        instances,
        root_aabb,
        order,
        nodes,
        middle,
        end,
        depth + 1,
        budget,
    )?;
    nodes[idx as usize] = TlasNode::Interior { aabb, left, right };
    Ok(idx)
}

fn compute_tlas_heights(logical: &[TlasNode]) -> Vec<usize> {
    let mut heights = vec![0usize; logical.len()];
    if logical.is_empty() {
        return heights;
    }
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(logical.len().min(128));
    stack.push((0, false));
    while let Some((u, expanded)) = stack.pop() {
        match logical[u] {
            TlasNode::Leaf { .. } => {
                heights[u] = 1;
            }
            TlasNode::Interior { left, right, .. } => {
                if expanded {
                    heights[u] = 1 + heights[left as usize].max(heights[right as usize]);
                } else {
                    stack.push((u, true));
                    stack.push((right as usize, false));
                    stack.push((left as usize, false));
                }
            }
        }
    }
    heights
}

fn emit_tlas_veb_capped(
    old_root: usize,
    max_levels: usize,
    logical: &[TlasNode],
    out: &mut Vec<TlasNode>,
    frontier: &mut Vec<(usize, bool, usize)>,
) -> u32 {
    match logical[old_root] {
        TlasNode::Leaf { aabb, start, count } => {
            let new_idx = out.len();
            out.push(TlasNode::Leaf { aabb, start, count });
            new_idx as u32
        }
        TlasNode::Interior { aabb, left, right } if max_levels <= 1 => {
            let new_idx = out.len();
            out.push(TlasNode::Interior {
                aabb,
                left: 0,
                right: 0,
            });
            frontier.push((new_idx, false, left as usize));
            frontier.push((new_idx, true, right as usize));
            new_idx as u32
        }
        TlasNode::Interior { .. } => {
            let top_levels = max_levels / 2;
            let bottom_levels = max_levels - top_levels;
            let mut local_frontier = Vec::new();
            let new_root =
                emit_tlas_veb_capped(old_root, top_levels, logical, out, &mut local_frontier);
            for (parent_new, is_right, child_old) in local_frontier {
                let child_new =
                    emit_tlas_veb_capped(child_old, bottom_levels, logical, out, frontier);
                if let TlasNode::Interior { left, right, .. } = &mut out[parent_new] {
                    if is_right {
                        *right = child_new;
                    } else {
                        *left = child_new;
                    }
                }
            }
            new_root
        }
    }
}

fn layout_tlas_veb(logical: &[TlasNode]) -> Vec<TlasNode> {
    if logical.is_empty() {
        return Vec::new();
    }
    let heights = compute_tlas_heights(logical);
    let mut out = Vec::with_capacity(logical.len());
    let mut frontier = Vec::new();
    let root = emit_tlas_veb_capped(0, heights[0], logical, &mut out, &mut frontier);
    debug_assert_eq!(root, 0);
    debug_assert!(frontier.is_empty());
    debug_assert_eq!(out.len(), logical.len());
    out
}

fn evaluate_tlas_sah(nodes: &[TlasNode], c_trav: f64, c_isect: f64) -> (f64, usize, usize) {
    if nodes.is_empty() {
        return (0.0, 0, 0);
    }
    let root_area = aabb_surface_area(nodes[0].aabb());
    let mut leaf_count = 0usize;
    let mut total_inst = 0usize;
    let mut internal_area = 0.0f64;
    let mut leaf_weighted = 0.0f64;
    for node in nodes {
        let area = aabb_surface_area(node.aabb());
        match *node {
            TlasNode::Leaf { count, .. } => {
                leaf_count += 1;
                total_inst += count as usize;
                leaf_weighted += area * (count as f64);
            }
            TlasNode::Interior { .. } => {
                internal_area += area;
            }
        }
    }
    let max_depth = compute_tlas_heights(nodes)[0];
    if root_area <= 0.0 {
        return (c_isect * (total_inst as f64), leaf_count, max_depth);
    }
    let sah = (c_trav * internal_area + c_isect * leaf_weighted) / root_area;
    (sah, leaf_count, max_depth)
}

#[inline]
fn slab_t_enter(aabb: &Aabb, ray: &Ray, t_max: f64) -> Option<f64> {
    let mut t_enter = 0.0_f64;
    let mut t_exit = t_max;
    let origin = [ray.origin.x, ray.origin.y, ray.origin.z];
    let direction = [ray.dir.x, ray.dir.y, ray.dir.z];
    let minimum = [aabb.min.x, aabb.min.y, aabb.min.z];
    let maximum = [aabb.max.x, aabb.max.y, aabb.max.z];
    for axis in 0..3 {
        if direction[axis] == 0.0 {
            if origin[axis] < minimum[axis] || origin[axis] > maximum[axis] {
                return None;
            }
            continue;
        }
        let inverse = direction[axis].recip();
        let mut near = (minimum[axis] - origin[axis]) * inverse;
        let mut far = (maximum[axis] - origin[axis]) * inverse;
        if near > far {
            core::mem::swap(&mut near, &mut far);
        }
        t_enter = t_enter.max(near);
        t_exit = t_exit.min(far);
        if t_enter > t_exit {
            return None;
        }
    }
    Some(t_enter)
}

impl AnimatedTlas {
    /// Build an opt-in deterministic 16-bin SAH + Morton + van Emde Boas TLAS
    /// over conservative shutter-swept instance bounds.
    ///
    /// Preserves every admission check of [`Self::build`] and preserves
    /// `parent_idx < child_idx` so [`Self::refit`] works identically.
    pub fn build_sah_veb(
        cx: &Cx<'_>,
        instances: &[AnimatedGeometryInstance],
        local_bounds: &[FiniteLocalAabb],
        shutter: ShutterInterval,
        budget: TlasSahBudget,
    ) -> Result<(Self, TlasSahCertificate), TlasError> {
        cx.checkpoint()?;
        let swept = swept_instance_bounds(instances, local_bounds, shutter)?;
        let n = instances.len();
        validate_tlas_budget(&budget, n)?;

        let mut root_aabb = swept[0];
        for b in &swept[1..] {
            root_aabb = union(&root_aabb, b);
        }

        let mut med_order: Vec<u32> = (0..n as u32).collect();
        let mut med_logical = Vec::with_capacity(n.saturating_mul(2));
        build_tlas_median_logical(
            cx,
            &swept,
            instances,
            &root_aabb,
            &mut med_order,
            &mut med_logical,
            0,
            n,
            1,
            &budget,
        )?;
        let (med_sah, med_leaves, med_depth) =
            evaluate_tlas_sah(&med_logical, budget.c_trav, budget.c_isect);

        let force_median = budget.fallback_to_median_if_worse && n < TLAS_SAH_MIN_INSTANCES;
        let (chosen_logical, chosen_order, sah_cost, leaf_count, max_depth, used_median_fallback) =
            if force_median {
                (med_logical, med_order, med_sah, med_leaves, med_depth, true)
            } else {
                let mut sah_order: Vec<u32> = (0..n as u32).collect();
                let mut sah_logical = Vec::with_capacity(n.saturating_mul(2));
                build_tlas_sah_logical(
                    cx,
                    &swept,
                    instances,
                    &root_aabb,
                    &mut sah_order,
                    &mut sah_logical,
                    0,
                    n,
                    1,
                    &budget,
                )?;
                let (sah, leaves, depth) =
                    evaluate_tlas_sah(&sah_logical, budget.c_trav, budget.c_isect);
                if budget.fallback_to_median_if_worse && sah > 0.98 * med_sah {
                    (med_logical, med_order, med_sah, med_leaves, med_depth, true)
                } else {
                    (sah_logical, sah_order, sah, leaves, depth, false)
                }
            };

        cx.checkpoint()?;
        let veb_nodes = layout_tlas_veb(&chosen_logical);
        let fingerprint = fingerprint_of_with_domain(
            TLAS_SAH_VEB_FINGERPRINT_DOMAIN,
            &veb_nodes,
            &chosen_order,
            &swept,
            instances,
            shutter,
        );
        let predicted_speedup = if sah_cost > 0.0 && med_sah.is_finite() {
            med_sah / sah_cost
        } else {
            1.0
        };
        let cert = TlasSahCertificate {
            sah_cost,
            median_baseline_sah_cost: med_sah,
            predicted_speedup,
            instance_count: n,
            node_count: veb_nodes.len(),
            leaf_count,
            max_depth,
            used_median_fallback,
        };
        let tlas = Self::from_parts(
            veb_nodes,
            chosen_order,
            swept,
            shutter,
            fingerprint,
            TLAS_SAH_VEB_FINGERPRINT_DOMAIN,
        );
        Ok((tlas, cert))
    }

    /// Build a SAH+vEB TLAS with per-instance local bounds derived from each
    /// instance's geometry (matching [`Self::build_derived`]).
    pub fn build_derived_sah_veb(
        cx: &Cx<'_>,
        instances: &[AnimatedGeometryInstance],
        shutter: ShutterInterval,
        budget: TlasSahBudget,
    ) -> Result<(Self, TlasSahCertificate), TlasError> {
        let mut local_bounds = Vec::with_capacity(instances.len());
        for (index, instance) in instances.iter().enumerate() {
            let bounds = derived_local_bounds(instance.geometry()).map_err(|error| {
                if let TlasError::NonFiniteSweptBounds { .. } = error {
                    TlasError::NonFiniteSweptBounds {
                        instance_index: index as u32,
                    }
                } else {
                    error
                }
            })?;
            local_bounds.push(bounds);
        }
        Self::build_sah_veb(cx, instances, &local_bounds, shutter, budget)
    }

    /// Goldsmith–Salmon SAH cost of this TLAS for caller-supplied weights.
    #[must_use]
    pub fn sah_cost(&self, c_trav: f64, c_isect: f64) -> f64 {
        evaluate_tlas_sah(&self.nodes, c_trav, c_isect).0
    }

    /// Front-to-back near-child ordered closest-hit traversal using a
    /// zero-allocation inline stack (`64` entries + spill) and inclusive
    /// `t_enter <= best_t` culling so tie-breaking `(min t, min object_id)` is
    /// bit-identical to [`crate::tlas::brute_force_intersect`].
    pub fn intersect_front_to_back(
        &self,
        cx: &Cx<'_>,
        instances: &[AnimatedGeometryInstance],
        timed_ray: &TimedRay<Ray>,
        t_max: f64,
        eps: f64,
        counters: &mut TlasTraversalCounters,
    ) -> Result<Option<InstanceHit>, TlasError> {
        cx.checkpoint()?;
        if self.nodes.is_empty() || t_max.is_nan() || t_max < 0.0 {
            return Ok(None);
        }
        let ray = timed_ray.spatial();
        counters.aabb_tests += 1;
        let Some(root_enter) = slab_t_enter(self.nodes[0].aabb(), ray, t_max) else {
            return Ok(None);
        };

        let mut best: Option<InstanceHit> = None;
        let mut best_t = t_max;

        let mut inline_stack = [(0u32, 0.0f64); 64];
        inline_stack[0] = (0, root_enter);
        let mut sp = 1usize;
        let mut spill: Vec<(u32, f64)> = Vec::new();
        let mut visited = 0usize;

        while sp > 0 || !spill.is_empty() {
            let (index, node_t_enter) = if let Some(top) = spill.pop() {
                top
            } else {
                sp -= 1;
                inline_stack[sp]
            };

            visited += 1;
            if visited.is_multiple_of(CANCEL_POLL_NODES) {
                cx.checkpoint()?;
            }

            // Inclusive `<=` preserves exact-t equal tie-breaking by object_id.
            if node_t_enter > best_t {
                continue;
            }

            counters.nodes_visited += 1;
            match self.nodes[index as usize] {
                TlasNode::Interior { left, right, .. } => {
                    counters.aabb_tests += 2;
                    let hit_l = slab_t_enter(self.nodes[left as usize].aabb(), ray, best_t);
                    let hit_r = slab_t_enter(self.nodes[right as usize].aabb(), ray, best_t);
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
                TlasNode::Leaf { start, count, .. } => {
                    for slot in start..(start + count) {
                        let instance_index = self.order[slot as usize] as usize;
                        counters.instance_tests += 1;
                        let candidate =
                            instances[instance_index].intersect(cx, timed_ray, best_t, eps)?;
                        if let Some(candidate) = candidate {
                            let wins = match &best {
                                None => true,
                                Some(current) => {
                                    candidate.hit.t < current.hit.t
                                        || (candidate.hit.t.to_bits() == current.hit.t.to_bits()
                                            && candidate.object_id < current.object_id)
                                }
                            };
                            if wins {
                                best_t = candidate.hit.t;
                                best = Some(candidate);
                            }
                        }
                    }
                }
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use asupersync::types::Budget;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_blake3::hash_domain;
    use fs_exec::{CancelGate, ExecMode, StreamKey};
    use fs_geom::{Point3, Vec3};

    use super::*;
    use crate::animated_instances::{RigidTransformTrajectory, TransformKeyframe};
    use crate::charts::TriMesh;
    use crate::instances::{RigidTransform, SharedGeometry};
    use crate::motion::{
        NormalizedShutterTime, ShotTimeBounds, ShutterConvention, ShutterDistribution,
    };
    use crate::tlas::brute_force_intersect;

    fn with_cx<R>(f: impl FnOnce(&CancelGate, &Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 71,
                    kernel_id: 5,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&gate, &cx)
        })
    }

    fn scaled_cube_mesh(half: f64, use_sah: bool) -> TriMesh {
        let verts = vec![
            [-half, -half, -half],
            [half, -half, -half],
            [half, half, -half],
            [-half, half, -half],
            [-half, -half, half],
            [half, -half, half],
            [half, half, half],
            [-half, half, half],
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
        if use_sah {
            TriMesh::new_sah_veb(verts, tris).expect("sah scaled cube").0
        } else {
            TriMesh::new(verts, tris)
        }
    }

    fn make_moving_instance(
        object_id: u64,
        mesh: TriMesh,
        p0: [f64; 3],
        p1: [f64; 3],
    ) -> AnimatedGeometryInstance {
        let vel = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let kf0 = TransformKeyframe::try_new(
            0.0,
            RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], p0).expect("rt0"),
            vel,
        )
        .expect("kf0");
        let kf1 = TransformKeyframe::try_new(
            1.0,
            RigidTransform::try_new([0.0, 0.0, 0.0, 1.0], p1).expect("rt1"),
            vel,
        )
        .expect("kf1");
        let traj = RigidTransformTrajectory::try_new(vec![kf0, kf1]).expect("trajectory");
        let geom_id = hash_domain("test.tlas_sah.geom", &object_id.to_le_bytes());
        AnimatedGeometryInstance::try_new(object_id, geom_id, SharedGeometry::mesh(mesh), traj)
            .expect("animated instance")
    }

    fn shutter_0_1() -> ShutterInterval {
        ShutterInterval::resolve(
            0.0,
            1.0,
            ShutterConvention::FrontLoaded,
            ShutterDistribution::UniformCounterV1,
            ShotTimeBounds::try_new(-10.0, 10.0).expect("shot bounds"),
        )
        .expect("shutter")
    }

    #[test]
    fn tlas_sah_veb_admission_and_cancellation() {
        let shutter = shutter_0_1();
        with_cx(|gate, cx| {
            assert!(matches!(
                AnimatedTlas::build_sah_veb(cx, &[], &[], shutter, TlasSahBudget::default()),
                Err(TlasError::EmptyScene)
            ));

            let inst = make_moving_instance(1, scaled_cube_mesh(0.5, false), [0.0; 3], [1.0, 0.0, 0.0]);
            assert!(matches!(
                AnimatedTlas::build_sah_veb(cx, &[inst.clone()], &[], shutter, TlasSahBudget::default()),
                Err(TlasError::BoundsArityMismatch)
            ));

            gate.request();
            assert!(matches!(
                AnimatedTlas::build_derived_sah_veb(cx, &[inst], shutter, TlasSahBudget::default()),
                Err(TlasError::Cancelled)
            ));
        });
    }

    #[test]
    fn tlas_sah_veb_refit_preserves_exact_hits() {
        let shutter = shutter_0_1();
        with_cx(|_gate, cx| {
            let mesh = scaled_cube_mesh(0.5, true);
            let mut instances = Vec::new();
            for i in 0..48u64 {
                let x = (i % 8) as f64 * 2.5;
                let y = (i / 8) as f64 * 2.5;
                instances.push(make_moving_instance(
                    i + 1,
                    mesh.clone(),
                    [x, y, 0.0],
                    [x + 0.3, y, 0.2],
                ));
            }
            let (mut tlas, _cert) =
                AnimatedTlas::build_derived_sah_veb(cx, &instances, shutter, TlasSahBudget::default())
                    .expect("build sah tlas");

            for step in 1..=3 {
                let shift = step as f64 * 1.1;
                let shifted: Vec<_> = (0..48u64)
                    .map(|i| {
                        let x = (i % 8) as f64 * 2.5 + shift;
                        let y = (i / 8) as f64 * 2.5;
                        make_moving_instance(
                            i + 1,
                            mesh.clone(),
                            [x, y, 0.0],
                            [x + 0.3, y, 0.2],
                        )
                    })
                    .collect();
                let local_bounds: Vec<_> = shifted
                    .iter()
                    .map(|ins| derived_local_bounds(ins.geometry()).expect("bounds"))
                    .collect();
                let inflation = tlas
                    .refit(cx, &shifted, &local_bounds, shutter)
                    .expect("refit succeeds");
                assert!(inflation.is_finite());

                let tau = NormalizedShutterTime::try_new(0.5).expect("tau");
                for k in 0..24 {
                    let ray = Ray {
                        origin: Point3::new(shift + (k % 8) as f64 * 2.5, (k / 8) as f64 * 2.5, -10.0),
                        dir: Vec3::new(0.0, 0.0, 1.0),
                    };
                    let timed = TimedRay::at_normalized(ray, shutter, tau);
                    let mut cnt = TlasTraversalCounters::default();
                    let hit_sah = tlas
                        .intersect_front_to_back(cx, &shifted, &timed, 100.0, 1e-9, &mut cnt)
                        .expect("intersect");
                    let hit_bf =
                        brute_force_intersect(cx, &shifted, &timed, 100.0, 1e-9).expect("bf");
                    assert_eq!(hit_sah, hit_bf);
                }
            }
        });
    }

    #[test]
    fn tlas_sah_veb_skewed_scene_isomorphism_and_work_reduction_e2e() {
        let shutter = shutter_0_1();
        with_cx(|_gate, cx| {
            let small_med = scaled_cube_mesh(0.15, false);
            let small_sah = scaled_cube_mesh(0.15, true);
            let room_med = scaled_cube_mesh(25.0, false);
            let room_sah = scaled_cube_mesh(25.0, true);

            let mut inst_med = Vec::new();
            let mut inst_sah = Vec::new();
            for (idx, pos) in [
                [0.0, 0.0, 30.0],
                [0.0, 30.0, 0.0],
                [30.0, 0.0, 0.0],
                [-30.0, 0.0, 0.0],
            ]
            .iter()
            .enumerate()
            {
                let oid = (idx + 1) as u64;
                inst_med.push(make_moving_instance(oid, room_med.clone(), *pos, *pos));
                inst_sah.push(make_moving_instance(oid, room_sah.clone(), *pos, *pos));
            }
            for i in 0..120u64 {
                let cluster = if i < 60 { [-10.0, -10.0, -5.0] } else { [8.0, 7.0, 3.0] };
                let local = i % 60;
                let p0 = [
                    cluster[0] + (local % 5) as f64 * 0.4,
                    cluster[1] + ((local / 5) % 4) as f64 * 0.4,
                    cluster[2] + (local / 20) as f64 * 0.4,
                ];
                let p1 = [p0[0] + 0.05, p0[1], p0[2]];
                let oid = 100 + i;
                inst_med.push(make_moving_instance(oid, small_med.clone(), p0, p1));
                inst_sah.push(make_moving_instance(oid, small_sah.clone(), p0, p1));
            }

            let legacy = AnimatedTlas::build_derived(cx, &inst_med, shutter).expect("legacy tlas");
            let (sah, cert) = AnimatedTlas::build_derived_sah_veb(
                cx,
                &inst_sah,
                shutter,
                TlasSahBudget::default(),
            )
            .expect("sah tlas");

            assert_ne!(legacy.fingerprint(), sah.fingerprint());

            let tau = NormalizedShutterTime::try_new(0.37).expect("tau");
            let mut legacy_cnt = TlasTraversalCounters::default();
            let mut sah_cnt = TlasTraversalCounters::default();
            let mut mismatches = 0usize;

            let mut seed = 0xDEAD_BEEF_1234_5678u64;
            let mut next_f64 = || {
                seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = seed;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
            };

            let num_rays = 400usize;
            for _ in 0..num_rays {
                let ox = -20.0 + 40.0 * next_f64();
                let oy = -20.0 + 40.0 * next_f64();
                let oz = -20.0 + 40.0 * next_f64();
                let dx = -1.0 + 2.0 * next_f64();
                let dy = -1.0 + 2.0 * next_f64();
                let dz = -1.0 + 2.0 * next_f64();
                let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-9);
                let ray = Ray {
                    origin: Point3::new(ox, oy, oz),
                    dir: Vec3::new(dx / len, dy / len, dz / len),
                };
                let timed = TimedRay::at_normalized(ray, shutter, tau);

                let h_leg = legacy
                    .intersect(cx, &inst_med, &timed, 200.0, 1e-9, &mut legacy_cnt)
                    .expect("legacy intersect");
                let h_sah = sah
                    .intersect_front_to_back(cx, &inst_sah, &timed, 200.0, 1e-9, &mut sah_cnt)
                    .expect("sah intersect");
                let eq = match (&h_leg, &h_sah) {
                    (None, None) => true,
                    (Some(a), Some(b)) => {
                        a.object_id == b.object_id
                            && a.hit.t.to_bits() == b.hit.t.to_bits()
                            && a.hit.point.x.to_bits() == b.hit.point.x.to_bits()
                            && a.hit.point.y.to_bits() == b.hit.point.y.to_bits()
                            && a.hit.point.z.to_bits() == b.hit.point.z.to_bits()
                    }
                    _ => false,
                };
                if !eq {
                    mismatches += 1;
                }
            }

            let leg_work = (legacy_cnt.nodes_visited + legacy_cnt.instance_tests) as f64;
            let sah_work = (sah_cnt.nodes_visited + sah_cnt.instance_tests) as f64;
            let reduction_pct = 100.0 * (1.0 - sah_work / leg_work);

            eprintln!(
                "TLAS_SAH_VEB_E2E instances={} legacy_sah={:.3} sah_veb_sah={:.3} predicted_speedup={:.2}x leg_nodes={} sah_nodes={} leg_inst={} sah_inst={} work_reduction_pct={:.1}% mismatches={mismatches}",
                cert.instance_count,
                cert.median_baseline_sah_cost,
                cert.sah_cost,
                cert.predicted_speedup,
                legacy_cnt.nodes_visited,
                sah_cnt.nodes_visited,
                legacy_cnt.instance_tests,
                sah_cnt.instance_tests,
                reduction_pct,
            );

            assert_eq!(mismatches, 0, "TLAS SAH+vEB hit mismatch against legacy");
            assert!(
                cert.predicted_speedup >= 1.5,
                "expected substantial SAH reduction, got {:.2}x",
                cert.predicted_speedup
            );
            assert!(
                reduction_pct >= 25.0,
                "expected >= 25% traversal work reduction, got {:.1}%",
                reduction_pct
            );
        });
    }
}
