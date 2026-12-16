//! Deterministic 16-bin Surface Area Heuristic (SAH) + Morton-clustered
//! cache-oblivious van Emde Boas (vEB) BVH for `fs-rep-mesh` (bead
//! `frankensim-alien-w2-root-wbmsu.1`).
//!
//! Legacy [`Bvh::build`] (median-split DFS layout) remains completely
//! untouched so existing golden fingerprints and callers preserve exact
//! behavior. Callers opting into [`Bvh::build_sah_veb`] or
//! [`Bvh::build_sah_veb_budgeted`] receive:
//!
//! - deterministic 16-bin Goldsmith–Salmon / MacDonald–Booth SAH partitioning
//!   with fixed `(axis, bin, tri_id)` tie-breaking (cross-ISA reproducible,
//!   zero `.powi`, zero `unsafe`, zero randomness);
//! - 30-bit quantized Morton-code clustering of triangles within leaves;
//! - Prokop/Bender–Demaine–Farach-Colton cache-oblivious van Emde Boas (vEB)
//!   recursive half-height flat layout over 64-byte-friendly [`BvhNode`]s;
//! - zero-allocation fixed-stack front-to-back near-child ray traversal with
//!   inclusive `t_enter <= best_t` culling so exact shared-edge/vertex ties
//!   resolve identically to brute-force triangle scan;
//! - an explicit [`SahCostCertificate`] comparing achieved SAH cost against
//!   the deterministic median-split baseline, with automatic fail-safe
//!   fallback when `n < 64` or SAH fails to beat `0.98 * median_sah_cost`.

use crate::chart::{Bvh, BvhNode, ray_triangle_watertight};
use crate::winding::Soup;
use core::mem::size_of;
use fs_geom::{Aabb, Point3, Vec3};

/// Minimum triangle count below which binned SAH deterministically falls back
/// to the simpler median split (avoiding binning overhead on tiny meshes).
pub const SAH_MIN_TRIANGLES: usize = 64;

/// Default maximum recursion depth enforced by the fixed-stack ray traversal.
pub const DEFAULT_SAH_MAX_DEPTH: usize = 48;

/// Hard upper bound on recursion depth so the zero-allocation traversal stack
/// (`[u32; 64]`) is always strictly sufficient.
pub const HARD_SAH_MAX_DEPTH: usize = 60;

/// Minimum admissible SAH bin count.
pub const MIN_SAH_BINS: usize = 4;

/// Maximum admissible SAH bin count (stack-allocated bin arrays).
pub const MAX_SAH_BINS: usize = 32;

/// Explicit work, depth, and retained-memory budget for SAH+vEB BVH building.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SahBuildBudget {
    /// Number of centroid bins evaluated per axis (`4..=32`, default `16`).
    pub num_bins: usize,
    /// Maximum binary tree depth (`1..=60`, default `48`).
    pub max_depth: usize,
    /// Target maximum triangle count per leaf (`1..=64`, default `4`).
    pub max_leaf_size: usize,
    /// Maximum retained bytes for `nodes` + `order` arrays.
    pub max_bytes: usize,
    /// Relative AABB traversal cost `C_trav` in the SAH objective (default `1.0`).
    pub c_trav: f64,
    /// Relative triangle intersection cost `C_isect` in the SAH objective (default `1.5`).
    pub c_isect: f64,
    /// If true, deterministically fall back to median-split partitioning when
    /// `n < SAH_MIN_TRIANGLES` or SAH cost exceeds `0.98 * median_sah_cost`.
    pub fallback_to_median_if_worse: bool,
}

impl Default for SahBuildBudget {
    fn default() -> Self {
        Self {
            num_bins: 16,
            max_depth: DEFAULT_SAH_MAX_DEPTH,
            max_leaf_size: 4,
            max_bytes: 256 * 1024 * 1024,
            c_trav: 1.0,
            c_isect: 1.5,
            fallback_to_median_if_worse: true,
        }
    }
}

impl SahBuildBudget {
    /// Validate budget invariants before any heap allocation.
    pub fn validate(&self) -> Result<(), BvhBuildError> {
        if !(MIN_SAH_BINS..=MAX_SAH_BINS).contains(&self.num_bins) {
            return Err(BvhBuildError::InvalidBudget(
                "num_bins must be in 4..=32",
            ));
        }
        if self.max_depth == 0 || self.max_depth > HARD_SAH_MAX_DEPTH {
            return Err(BvhBuildError::InvalidBudget(
                "max_depth must be in 1..=60",
            ));
        }
        if self.max_leaf_size == 0 || self.max_leaf_size > 64 {
            return Err(BvhBuildError::InvalidBudget(
                "max_leaf_size must be in 1..=64",
            ));
        }
        if !self.c_trav.is_finite() || self.c_trav <= 0.0 {
            return Err(BvhBuildError::InvalidBudget(
                "c_trav must be finite and positive",
            ));
        }
        if !self.c_isect.is_finite() || self.c_isect <= 0.0 {
            return Err(BvhBuildError::InvalidBudget(
                "c_isect must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Structured build refusal for budgeted SAH+vEB construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BvhBuildError {
    /// Caller supplied invalid budget fields.
    InvalidBudget(&'static str),
    /// Estimated retained memory exceeds `SahBuildBudget::max_bytes`.
    BudgetExceeded {
        /// Conservative upper bound on retained bytes required.
        required_bytes: usize,
        /// Caller-supplied byte ceiling.
        max_bytes: usize,
    },
    /// One or more triangle vertex indices were out of range or had non-finite coordinates.
    NonFiniteGeometry {
        /// First offending triangle index.
        tri_index: usize,
    },
}

/// Which partitioning + memory layout was emitted by the builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BvhLayoutKind {
    /// Empty soup (0 triangles, 0 nodes).
    Empty,
    /// Legacy median-split DFS flat layout ([`Bvh::build`]).
    MedianDfs,
    /// 16-bin SAH partitioning + Morton leaf order + cache-oblivious vEB layout.
    SahVeb,
    /// Median-split partitioning + Morton leaf order + cache-oblivious vEB layout
    /// selected by the deterministic fail-safe fallback.
    MedianFallbackVeb,
}

/// Compiled SAH cost & cache-locality certificate emitted by SAH+vEB builds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SahCostCertificate {
    /// Achieved Goldsmith–Salmon SAH cost of the returned tree.
    pub sah_cost: f64,
    /// Exact SAH cost of the deterministic median-split baseline on the same soup.
    pub median_baseline_sah_cost: f64,
    /// Predicted traversal speedup `median_baseline_sah_cost / sah_cost` (`1.0` on empty/fallback).
    pub predicted_speedup: f64,
    /// Expected internal node visits per uniformly random root-hitting ray.
    pub expected_node_visits: f64,
    /// Expected triangle intersection tests per uniformly random root-hitting ray.
    pub expected_tri_tests: f64,
    /// Total BVH nodes (internal + leaf).
    pub node_count: usize,
    /// Number of leaf nodes.
    pub leaf_count: usize,
    /// Maximum root-to-leaf tree depth (root has depth `1`).
    pub max_depth: usize,
    /// Total retained bytes (`nodes` + `order`).
    pub retained_bytes: usize,
    /// Partitioning & layout variant selected.
    pub layout: BvhLayoutKind,
    /// Whether the deterministic median-split fallback was engaged.
    pub used_median_fallback: bool,
}

/// Read-only flat node view returned by [`Bvh::export_flat_nodes`], enabling
/// downstream crates (such as `fs-render::charts::TriMesh`) to consume
/// `fs-rep-mesh`'s deterministic SAH+vEB topology without duplicating builder
/// code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhFlatNode {
    /// Conservative node bounding box.
    pub bounds: Aabb,
    /// Leaf: start index into [`Bvh::order`]; internal: left child node index.
    pub a: u32,
    /// Leaf: `0`; internal: right child node index.
    pub b: u32,
    /// Leaf: number of triangles (`> 0`); internal: `0`.
    pub leaf_count: u32,
}

/// Deterministic nearest-hit record returned by [`Bvh::raycast_hit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BvhHit {
    /// Ray parameter `t >= 0.0` at intersection.
    pub t: f64,
    /// Original triangle index in [`Soup::triangles`].
    pub tri_index: u32,
}

/// Exact ray-traversal counters collected without hot-loop allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BvhTraversalStats {
    /// Number of BVH nodes popped and AABB-tested.
    pub node_visits: u64,
    /// Number of leaf nodes entered.
    pub leaf_visits: u64,
    /// Number of watertight ray-triangle tests executed.
    pub tri_tests: u64,
    /// Number of child AABBs culled because `t_enter > best_t`.
    pub early_t_culls: u64,
}

/// Surface area of an AABB (`2 * (dx*dy + dy*dz + dz*dx)`), clamped non-negative.
#[inline]
#[must_use]
pub fn aabb_surface_area(b: &Aabb) -> f64 {
    let dx = (b.max.x - b.min.x).max(0.0);
    let dy = (b.max.y - b.min.y).max(0.0);
    let dz = (b.max.z - b.min.z).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x0000_03FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Deterministic 30-bit Z-order Morton code for a 3D point inside `bounds`.
///
/// Shared utility usable by both mesh BLAS leaf clustering and `fs-render` TLAS
/// instance clustering.
#[inline]
#[must_use]
pub fn morton30_for_point(p: Point3, bounds: &Aabb) -> u32 {
    let quant = |val: f64, lo: f64, hi: f64| -> u32 {
        let span = hi - lo;
        if !span.is_finite() || span <= 0.0 {
            return 0;
        }
        let u = ((val - lo) / span).clamp(0.0, 1.0);
        let q = (u * 1023.0).round();
        (q as i64).clamp(0, 1023) as u32
    };
    let qx = quant(p.x, bounds.min.x, bounds.max.x);
    let qy = quant(p.y, bounds.min.y, bounds.max.y);
    let qz = quant(p.z, bounds.min.z, bounds.max.z);
    (expand_bits_10(qx) << 2) | (expand_bits_10(qy) << 1) | expand_bits_10(qz)
}

#[derive(Clone, Copy)]
struct PrimInfo {
    tri_id: u32,
    bounds: Aabb,
    centroid: Point3,
    morton: u32,
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Option<Aabb>,
    count: usize,
}

impl Bin {
    const EMPTY: Self = Self {
        bounds: None,
        count: 0,
    };

    #[inline]
    fn add(&mut self, b: &Aabb) {
        self.bounds = Some(match self.bounds {
            Some(existing) => existing.union(b),
            None => *b,
        });
        self.count += 1;
    }
}

#[inline]
fn point_axis(p: Point3, axis: usize) -> f64 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

fn validate_and_extract_prims(soup: &Soup) -> Result<(Vec<PrimInfo>, Aabb), BvhBuildError> {
    let n = soup.triangles.len();
    if n == 0 {
        let zero = Point3::new(0.0, 0.0, 0.0);
        return Ok((Vec::new(), Aabb::new(zero, zero)));
    }
    let mut prims = Vec::with_capacity(n);
    let mut root_bounds: Option<Aabb> = None;

    for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
        let Some(&a) = soup.positions.get(ia as usize) else {
            return Err(BvhBuildError::NonFiniteGeometry { tri_index: ti });
        };
        let Some(&b) = soup.positions.get(ib as usize) else {
            return Err(BvhBuildError::NonFiniteGeometry { tri_index: ti });
        };
        let Some(&c) = soup.positions.get(ic as usize) else {
            return Err(BvhBuildError::NonFiniteGeometry { tri_index: ti });
        };
        let bounds = Aabb::new(a, b).union(&Aabb::new(c, c));
        if !bounds.is_finite() {
            return Err(BvhBuildError::NonFiniteGeometry { tri_index: ti });
        }
        let centroid = Point3::new(
            (a.x + b.x + c.x) / 3.0,
            (a.y + b.y + c.y) / 3.0,
            (a.z + b.z + c.z) / 3.0,
        );
        if !centroid.x.is_finite() || !centroid.y.is_finite() || !centroid.z.is_finite() {
            return Err(BvhBuildError::NonFiniteGeometry { tri_index: ti });
        }
        root_bounds = Some(match root_bounds {
            Some(rb) => rb.union(&bounds),
            None => bounds,
        });
        prims.push(PrimInfo {
            tri_id: ti as u32,
            bounds,
            centroid,
            morton: 0,
        });
    }

    let root = root_bounds.unwrap_or_else(|| {
        let z = Point3::new(0.0, 0.0, 0.0);
        Aabb::new(z, z)
    });
    for p in &mut prims {
        p.morton = morton30_for_point(p.centroid, &root);
    }
    Ok((prims, root))
}

fn emit_leaf(
    prims: &mut [PrimInfo],
    start: usize,
    count: usize,
    bounds: Aabb,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    // Cluster triangles inside each leaf deterministically by 30-bit Morton code,
    // breaking ties by original `tri_id`.
    prims[start..start + count].sort_unstable_by(|a, b| {
        a.morton.cmp(&b.morton).then_with(|| a.tri_id.cmp(&b.tri_id))
    });
    let idx = nodes.len() as u32;
    nodes.push(BvhNode {
        bounds,
        a: start as u32,
        b: 0,
        leaf_count: count as u32,
    });
    idx
}

fn build_sah_logical(
    prims: &mut [PrimInfo],
    start: usize,
    count: usize,
    depth: usize,
    budget: &SahBuildBudget,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bounds = prims[start].bounds;
    let mut c_bounds = Aabb::new(prims[start].centroid, prims[start].centroid);
    for p in &prims[start + 1..start + count] {
        bounds = bounds.union(&p.bounds);
        c_bounds = c_bounds.union(&Aabb::new(p.centroid, p.centroid));
    }

    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return emit_leaf(prims, start, count, bounds, nodes);
    }

    let parent_area = aabb_surface_area(&bounds);
    let leaf_cost = budget.c_isect * (count as f64);

    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split_bin = 0usize;
    let mut found_split = false;

    let num_bins = budget.num_bins;

    if parent_area > 0.0 {
        for axis in 0..3 {
            let c_lo = point_axis(c_bounds.min, axis);
            let c_hi = point_axis(c_bounds.max, axis);
            let extent = c_hi - c_lo;
            if !extent.is_finite() || extent <= 1e-30 {
                continue;
            }
            let scale = (num_bins as f64) / extent;
            let mut bins = [Bin::EMPTY; MAX_SAH_BINS];
            for p in &prims[start..start + count] {
                let raw = ((point_axis(p.centroid, axis) - c_lo) * scale).floor();
                let b = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
                bins[b].add(&p.bounds);
            }

            // Prefix sweep (left of split plane `i`, i.e., bins `0..=i`).
            let mut left_area = [0.0f64; MAX_SAH_BINS];
            let mut left_count = [0usize; MAX_SAH_BINS];
            let mut acc_bounds: Option<Aabb> = None;
            let mut acc_count = 0usize;
            for i in 0..(num_bins - 1) {
                if let Some(bb) = bins[i].bounds {
                    acc_bounds = Some(match acc_bounds {
                        Some(existing) => existing.union(&bb),
                        None => bb,
                    });
                }
                acc_count += bins[i].count;
                left_count[i] = acc_count;
                left_area[i] = acc_bounds.as_ref().map_or(0.0, aabb_surface_area);
            }

            // Suffix sweep (right of split plane `i`, i.e., bins `i+1..num_bins`).
            let mut right_area = [0.0f64; MAX_SAH_BINS];
            let mut right_count = [0usize; MAX_SAH_BINS];
            let mut r_bounds: Option<Aabb> = None;
            let mut r_count = 0usize;
            for i in (0..(num_bins - 1)).rev() {
                if let Some(bb) = bins[i + 1].bounds {
                    r_bounds = Some(match r_bounds {
                        Some(existing) => existing.union(&bb),
                        None => bb,
                    });
                }
                r_count += bins[i + 1].count;
                right_count[i] = r_count;
                right_area[i] = r_bounds.as_ref().map_or(0.0, aabb_surface_area);
            }

            // Evaluate candidate split planes in strict deterministic order `0..(num_bins-1)`.
            let inv_parent = 1.0 / parent_area;
            for i in 0..(num_bins - 1) {
                if left_count[i] == 0 || right_count[i] == 0 {
                    continue;
                }
                let cost = budget.c_trav
                    + budget.c_isect
                        * ((left_area[i] * inv_parent) * (left_count[i] as f64)
                            + (right_area[i] * inv_parent) * (right_count[i] as f64));
                // Strict `<` guarantees fixed `(axis, bin)` tie-breaking across ISAs.
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_bin = i;
                    found_split = true;
                }
            }
        }
    }

    // If SAH finds a split better than a leaf, partition cleanly; otherwise if
    // the node is still larger than `max_leaf_size`, fall back to a deterministic
    // object-median split along the widest centroid axis (or emit a leaf when
    // `count <= max_leaf_size * 2` and SAH explicitly prefers a leaf).
    let mid = if found_split && best_cost < leaf_cost {
        let c_lo = point_axis(c_bounds.min, best_axis);
        let extent = point_axis(c_bounds.max, best_axis) - c_lo;
        let scale = (num_bins as f64) / extent;
        let slice = &mut prims[start..start + count];
        // Deterministic two-pointer in-place partition preserving relative
        // determinism via `tri_id` ordering when needed.
        let mut left_len = 0usize;
        for i in 0..count {
            let raw = ((point_axis(slice[i].centroid, best_axis) - c_lo) * scale).floor();
            let b = (raw as isize).clamp(0, (num_bins - 1) as isize) as usize;
            if b <= best_split_bin {
                slice.swap(left_len, i);
                left_len += 1;
            }
        }
        if left_len == 0 || left_len == count {
            count / 2
        } else {
            left_len
        }
    } else if count <= budget.max_leaf_size * 2 {
        return emit_leaf(prims, start, count, bounds, nodes);
    } else {
        // Fallback deterministic median split for oversized degenerate clusters.
        let ex = c_bounds.max.x - c_bounds.min.x;
        let ey = c_bounds.max.y - c_bounds.min.y;
        let ez = c_bounds.max.z - c_bounds.min.z;
        let axis = if ex >= ey && ex >= ez {
            0
        } else if ey >= ez {
            1
        } else {
            2
        };
        let slice = &mut prims[start..start + count];
        slice.sort_unstable_by(|a, b| {
            point_axis(a.centroid, axis)
                .total_cmp(&point_axis(b.centroid, axis))
                .then_with(|| a.tri_id.cmp(&b.tri_id))
        });
        count / 2
    };

    let idx = nodes.len() as u32;
    nodes.push(BvhNode {
        bounds,
        a: 0,
        b: 0,
        leaf_count: 0,
    });
    let left = build_sah_logical(prims, start, mid, depth + 1, budget, nodes);
    let right = build_sah_logical(prims, start + mid, count - mid, depth + 1, budget, nodes);
    nodes[idx as usize].a = left;
    nodes[idx as usize].b = right;
    idx
}

fn build_median_logical(
    prims: &mut [PrimInfo],
    start: usize,
    count: usize,
    depth: usize,
    budget: &SahBuildBudget,
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let mut bounds = prims[start].bounds;
    for p in &prims[start + 1..start + count] {
        bounds = bounds.union(&p.bounds);
    }
    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return emit_leaf(prims, start, count, bounds, nodes);
    }
    let ex = bounds.max.x - bounds.min.x;
    let ey = bounds.max.y - bounds.min.y;
    let ez = bounds.max.z - bounds.min.z;
    let axis = if ex >= ey && ex >= ez {
        0
    } else if ey >= ez {
        1
    } else {
        2
    };
    let slice = &mut prims[start..start + count];
    slice.sort_unstable_by(|a, b| {
        point_axis(a.centroid, axis)
            .total_cmp(&point_axis(b.centroid, axis))
            .then_with(|| a.tri_id.cmp(&b.tri_id))
    });
    let mid = count / 2;
    let idx = nodes.len() as u32;
    nodes.push(BvhNode {
        bounds,
        a: 0,
        b: 0,
        leaf_count: 0,
    });
    let left = build_median_logical(prims, start, mid, depth + 1, budget, nodes);
    let right = build_median_logical(prims, start + mid, count - mid, depth + 1, budget, nodes);
    nodes[idx as usize].a = left;
    nodes[idx as usize].b = right;
    idx
}

/// Compute exact subtree height (leaf = 1) for every node in `logical`.
fn compute_heights(logical: &[BvhNode]) -> Vec<usize> {
    let mut heights = vec![0usize; logical.len()];
    if logical.is_empty() {
        return heights;
    }
    // Iterative post-order traversal to avoid stack overflow on skewed trees.
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(logical.len().min(128));
    stack.push((0, false));
    while let Some((u, expanded)) = stack.pop() {
        let node = &logical[u];
        if node.leaf_count > 0 {
            heights[u] = 1;
            continue;
        }
        if expanded {
            let hl = heights[node.a as usize];
            let hr = heights[node.b as usize];
            heights[u] = 1 + hl.max(hr);
        } else {
            stack.push((u, true));
            stack.push((node.b as usize, false));
            stack.push((node.a as usize, false));
        }
    }
    heights
}

/// Recursive cache-oblivious van Emde Boas (vEB) layout emitter.
///
/// Emits the subtree rooted at `old_root` (up to `max_levels` levels from
/// `old_root`, where `max_levels >= 1`). Any children strictly below
/// `max_levels` are NOT emitted yet; instead `(new_parent_idx, is_right,
/// old_child_idx)` is pushed into `frontier` so the caller emits each bottom
/// subtree contiguously in its own recursive vEB block.
fn emit_veb_capped(
    old_root: usize,
    max_levels: usize,
    logical: &[BvhNode],
    out: &mut Vec<BvhNode>,
    frontier: &mut Vec<(usize, bool, usize)>,
) -> u32 {
    let node = &logical[old_root];
    if node.leaf_count > 0 || max_levels <= 1 {
        let new_idx = out.len();
        out.push(BvhNode {
            bounds: node.bounds,
            a: if node.leaf_count > 0 { node.a } else { 0 },
            b: 0,
            leaf_count: node.leaf_count,
        });
        if node.leaf_count == 0 {
            frontier.push((new_idx, false, node.a as usize));
            frontier.push((new_idx, true, node.b as usize));
        }
        return new_idx as u32;
    }

    let top_levels = max_levels / 2;
    let bottom_levels = max_levels - top_levels;

    let mut local_frontier: Vec<(usize, bool, usize)> = Vec::new();
    let new_root = emit_veb_capped(old_root, top_levels, logical, out, &mut local_frontier);

    for (parent_new, is_right, child_old) in local_frontier {
        let child_new = emit_veb_capped(child_old, bottom_levels, logical, out, frontier);
        if is_right {
            out[parent_new].b = child_new;
        } else {
            out[parent_new].a = child_new;
        }
    }
    new_root
}

/// Permute a logical BVH into cache-oblivious van Emde Boas flat order with
/// the root guaranteed at index `0`.
pub(crate) fn layout_veb(logical: &[BvhNode]) -> Vec<BvhNode> {
    if logical.is_empty() {
        return Vec::new();
    }
    let heights = compute_heights(logical);
    let total_height = heights[0];
    let mut out = Vec::with_capacity(logical.len());
    let mut frontier = Vec::new();
    let root = emit_veb_capped(0, total_height, logical, &mut out, &mut frontier);
    debug_assert_eq!(root, 0);
    debug_assert!(frontier.is_empty());
    debug_assert_eq!(out.len(), logical.len());
    out
}

/// Evaluate exact Goldsmith–Salmon SAH cost plus expected node visits and
/// expected triangle tests per uniformly random root-hitting ray.
fn evaluate_sah_metrics(
    nodes: &[BvhNode],
    c_trav: f64,
    c_isect: f64,
) -> (f64, f64, f64, usize, usize) {
    if nodes.is_empty() {
        return (0.0, 0.0, 0.0, 0, 0);
    }
    let root_area = aabb_surface_area(&nodes[0].bounds);
    let mut leaf_count = 0usize;
    let mut total_prims = 0usize;
    let mut internal_area_sum = 0.0f64;
    let mut weighted_leaf_area_sum = 0.0f64;
    for node in nodes {
        let area = aabb_surface_area(&node.bounds);
        if node.leaf_count > 0 {
            leaf_count += 1;
            total_prims += node.leaf_count as usize;
            weighted_leaf_area_sum += area * (node.leaf_count as f64);
        } else {
            internal_area_sum += area;
        }
    }
    let heights = compute_heights(nodes);
    let max_depth = heights[0];

    if root_area <= 0.0 {
        let fallback_cost = c_isect * (total_prims as f64);
        return (
            fallback_cost,
            nodes.len() as f64,
            total_prims as f64,
            leaf_count,
            max_depth,
        );
    }
    let inv_root = 1.0 / root_area;
    let expected_node_visits = internal_area_sum * inv_root;
    let expected_tri_tests = weighted_leaf_area_sum * inv_root;
    let sah_cost = c_trav * expected_node_visits + c_isect * expected_tri_tests;
    (
        sah_cost,
        expected_node_visits,
        expected_tri_tests,
        leaf_count,
        max_depth,
    )
}

/// Slab test returning the entry ray parameter `t_enter >= 0.0` if the ray
/// intersects `bounds` within `[0.0, t_max]`. Safe when any `dir[axis] == 0.0`.
#[inline]
fn ray_aabb_t_enter(bounds: &Aabb, origin: Point3, dir: Vec3, t_max: f64) -> Option<f64> {
    let mut t0 = 0.0f64;
    let mut t1 = t_max;
    for axis in 0..3 {
        let (o, d, lo, hi) = match axis {
            0 => (origin.x, dir.x, bounds.min.x, bounds.max.x),
            1 => (origin.y, dir.y, bounds.min.y, bounds.max.y),
            _ => (origin.z, dir.z, bounds.min.z, bounds.max.z),
        };
        if d.abs() < 1e-300 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let (mut ta, mut tb) = ((lo - o) * inv, (hi - o) * inv);
        if ta > tb {
            core::mem::swap(&mut ta, &mut tb);
        }
        t0 = t0.max(ta);
        t1 = t1.min(tb);
        if t0 > t1 {
            return None;
        }
    }
    Some(t0)
}

impl Bvh {
    /// Build a deterministic 16-bin SAH + Morton-clustered van Emde Boas BVH
    /// using [`SahBuildBudget::default`].
    pub fn build_sah_veb(soup: &Soup) -> Result<(Self, SahCostCertificate), BvhBuildError> {
        Self::build_sah_veb_budgeted(soup, SahBuildBudget::default())
    }

    /// Build a deterministic binned SAH + Morton-clustered van Emde Boas BVH
    /// under an explicit work, depth, and memory [`SahBuildBudget`].
    pub fn build_sah_veb_budgeted(
        soup: &Soup,
        budget: SahBuildBudget,
    ) -> Result<(Self, SahCostCertificate), BvhBuildError> {
        budget.validate()?;
        let n = soup.triangles.len();
        if n == 0 {
            return Ok((
                Bvh {
                    nodes: Vec::new(),
                    order: Vec::new(),
                },
                SahCostCertificate {
                    sah_cost: 0.0,
                    median_baseline_sah_cost: 0.0,
                    predicted_speedup: 1.0,
                    expected_node_visits: 0.0,
                    expected_tri_tests: 0.0,
                    node_count: 0,
                    leaf_count: 0,
                    max_depth: 0,
                    retained_bytes: 0,
                    layout: BvhLayoutKind::Empty,
                    used_median_fallback: false,
                },
            ));
        }

        // Preflight conservative upper bound on retained payload before allocating.
        let max_nodes = 2usize.saturating_mul(n);
        let required_bytes = max_nodes
            .saturating_mul(size_of::<BvhNode>())
            .saturating_add(n.saturating_mul(size_of::<u32>()));
        if required_bytes > budget.max_bytes {
            return Err(BvhBuildError::BudgetExceeded {
                required_bytes,
                max_bytes: budget.max_bytes,
            });
        }

        let (base_prims, _root) = validate_and_extract_prims(soup)?;

        // Compute deterministic median baseline (used both for the certificate's
        // comparator AND for the fail-safe fallback when `n < SAH_MIN_TRIANGLES`
        // or SAH does not beat `0.98 * median_sah_cost`).
        let mut median_prims = base_prims.clone();
        let mut median_logical = Vec::with_capacity(n.saturating_mul(2));
        build_median_logical(&mut median_prims, 0, n, 1, &budget, &mut median_logical);
        let (median_sah, med_visits, med_tris, med_leaves, med_depth) =
            evaluate_sah_metrics(&median_logical, budget.c_trav, budget.c_isect);

        let force_median = budget.fallback_to_median_if_worse && n < SAH_MIN_TRIANGLES;

        let (chosen_logical, chosen_prims, metrics, layout, used_median_fallback) = if force_median
        {
            (
                median_logical,
                median_prims,
                (median_sah, med_visits, med_tris, med_leaves, med_depth),
                BvhLayoutKind::MedianFallbackVeb,
                true,
            )
        } else {
            let mut sah_prims = base_prims;
            let mut sah_logical = Vec::with_capacity(n.saturating_mul(2));
            build_sah_logical(&mut sah_prims, 0, n, 1, &budget, &mut sah_logical);
            let sah_metrics = evaluate_sah_metrics(&sah_logical, budget.c_trav, budget.c_isect);

            if budget.fallback_to_median_if_worse && sah_metrics.0 > 0.98 * median_sah {
                (
                    median_logical,
                    median_prims,
                    (median_sah, med_visits, med_tris, med_leaves, med_depth),
                    BvhLayoutKind::MedianFallbackVeb,
                    true,
                )
            } else {
                (
                    sah_logical,
                    sah_prims,
                    sah_metrics,
                    BvhLayoutKind::SahVeb,
                    false,
                )
            }
        };

        let veb_nodes = layout_veb(&chosen_logical);
        let order: Vec<u32> = chosen_prims.into_iter().map(|p| p.tri_id).collect();
        let retained_bytes = veb_nodes
            .len()
            .saturating_mul(size_of::<BvhNode>())
            .saturating_add(order.len().saturating_mul(size_of::<u32>()));

        if retained_bytes > budget.max_bytes {
            return Err(BvhBuildError::BudgetExceeded {
                required_bytes: retained_bytes,
                max_bytes: budget.max_bytes,
            });
        }

        let (sah_cost, expected_node_visits, expected_tri_tests, leaf_count, max_depth) = metrics;
        let predicted_speedup = if sah_cost > 0.0 && median_sah.is_finite() {
            median_sah / sah_cost
        } else {
            1.0
        };

        let cert = SahCostCertificate {
            sah_cost,
            median_baseline_sah_cost: median_sah,
            predicted_speedup,
            expected_node_visits,
            expected_tri_tests,
            node_count: veb_nodes.len(),
            leaf_count,
            max_depth,
            retained_bytes,
            layout,
            used_median_fallback,
        };

        Ok((
            Bvh {
                nodes: veb_nodes,
                order,
            },
            cert,
        ))
    }

    /// Goldsmith–Salmon SAH cost of this BVH for caller-supplied traversal and
    /// intersection weights.
    #[must_use]
    pub fn sah_cost(&self, c_trav: f64, c_isect: f64) -> f64 {
        evaluate_sah_metrics(&self.nodes, c_trav, c_isect).0
    }

    /// Number of flat BVH nodes (internal + leaf).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of leaf nodes in this BVH.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.leaf_count > 0).count()
    }

    /// Maximum root-to-leaf tree depth (0 if empty, 1 for a single-leaf tree).
    #[must_use]
    pub fn max_depth(&self) -> usize {
        if self.nodes.is_empty() {
            0
        } else {
            compute_heights(&self.nodes)[0]
        }
    }

    /// Borrow the permuted triangle index table referenced by leaf ranges.
    #[must_use]
    pub fn order(&self) -> &[u32] {
        &self.order
    }

    /// Export a read-only flat copy of the internal+leaf node table (root at `0`).
    #[must_use]
    pub fn export_flat_nodes(&self) -> Vec<BvhFlatNode> {
        self.nodes
            .iter()
            .map(|n| BvhFlatNode {
                bounds: n.bounds,
                a: n.a,
                b: n.b,
                leaf_count: n.leaf_count,
            })
            .collect()
    }

    /// Zero-allocation front-to-back nearest ray hit returning `(t, tri_index)`
    /// with deterministic smallest-`tri_index` tie-breaking at exact equal `t`.
    #[must_use]
    pub fn raycast_hit(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
    ) -> Option<BvhHit> {
        self.raycast_with_stats(soup, origin, dir, t_max).0
    }

    /// Zero-allocation front-to-back nearest ray hit paired with exact
    /// [`BvhTraversalStats`] counters.
    ///
    /// Uses a fixed `[u32; 64]` traversal stack (zero heap allocations for all
    /// trees of depth `<= 63`), falling back to a temporary overflow vector
    /// only if a legacy unbalanced tree ever exceeds depth 63.
    #[must_use]
    pub fn raycast_with_stats(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
    ) -> (Option<BvhHit>, BvhTraversalStats) {
        let mut stats = BvhTraversalStats::default();
        if self.nodes.is_empty() || t_max.is_nan() || t_max < 0.0 {
            return (None, stats);
        }

        stats.node_visits += 1;
        if ray_aabb_t_enter(&self.nodes[0].bounds, origin, dir, t_max).is_none() {
            return (None, stats);
        }

        let mut best: Option<BvhHit> = None;
        let mut best_t = t_max;

        let mut fixed_stack = [(0u32, 0.0f64); 64];
        let mut sp = 1usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let (ni, node_t_enter) = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                fixed_stack[sp]
            };

            // Inclusive `<=`: never cull a node whose AABB enters at exact
            // `best_t` so exact equal-`t` shared-edge ties preserve smallest `tri_index`.
            if node_t_enter > best_t {
                stats.early_t_culls += 1;
                continue;
            }

            let node = &self.nodes[ni as usize];
            if node.leaf_count > 0 {
                stats.leaf_visits += 1;
                let end = node.a + node.leaf_count;
                for i in node.a..end {
                    let tri_idx = self.order[i as usize];
                    let [a, b, c] = soup.tri(tri_idx as usize);
                    stats.tri_tests += 1;
                    if let Some(hit_t) = ray_triangle_watertight(origin, dir, a, b, c) {
                        let accept = match best {
                            None => hit_t <= best_t,
                            Some(prev) => {
                                hit_t < prev.t
                                    || (hit_t == prev.t && tri_idx < prev.tri_index)
                            }
                        };
                        if accept {
                            best = Some(BvhHit {
                                t: hit_t,
                                tri_index: tri_idx,
                            });
                            best_t = hit_t;
                        }
                    }
                }
            } else {
                let left_idx = node.a;
                let right_idx = node.b;
                stats.node_visits += 2;
                let hit_l = ray_aabb_t_enter(&self.nodes[left_idx as usize].bounds, origin, dir, best_t);
                let hit_r = ray_aabb_t_enter(&self.nodes[right_idx as usize].bounds, origin, dir, best_t);

                let push_item = |item: (u32, f64),
                                 fs: &mut [(u32, f64); 64],
                                 sp: &mut usize,
                                 ov: &mut Vec<(u32, f64)>| {
                    if *sp < fs.len() {
                        fs[*sp] = item;
                        *sp += 1;
                    } else {
                        ov.push(item);
                    }
                };

                match (hit_l, hit_r) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is popped immediately.
                        if tl <= tr {
                            push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                            push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                        } else {
                            push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                            push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                        }
                    }
                    (Some(tl), None) => {
                        push_item((left_idx, tl), &mut fixed_stack, &mut sp, &mut overflow);
                    }
                    (None, Some(tr)) => {
                        push_item((right_idx, tr), &mut fixed_stack, &mut sp, &mut overflow);
                    }
                    (None, None) => {}
                }
            }
        }

        (best, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::icosphere;

    const ORIGIN: Point3 = Point3::new(0.0, 0.0, 0.0);

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    fn brute_force_hit(soup: &Soup, origin: Point3, dir: Vec3, t_max: f64) -> Option<BvhHit> {
        let mut best: Option<BvhHit> = None;
        for ti in 0..soup.triangles.len() {
            let [a, b, c] = soup.tri(ti);
            if let Some(hit_t) = ray_triangle_watertight(origin, dir, a, b, c) {
                let accept = match best {
                    None => hit_t <= t_max,
                    Some(prev) => {
                        hit_t < prev.t || (hit_t == prev.t && (ti as u32) < prev.tri_index)
                    }
                };
                if accept {
                    best = Some(BvhHit {
                        t: hit_t,
                        tri_index: ti as u32,
                    });
                }
            }
        }
        best
    }

    fn append_soup(dst: &mut Soup, src: &Soup, scale: f64, offset: [f64; 3]) {
        let base = dst.positions.len() as u32;
        for &p in &src.positions {
            dst.positions.push(Point3::new(
                p.x * scale + offset[0],
                p.y * scale + offset[1],
                p.z * scale + offset[2],
            ));
        }
        for &[a, b, c] in &src.triangles {
            dst.triangles.push([a + base, b + base, c + base]);
        }
    }

    /// Skewed CAD engineering scene: dense small multi-cluster fillets inside a
    /// large enclosing room/domain box.
    fn skewed_cad_in_room_soup() -> Soup {
        let mut soup = Soup {
            positions: Vec::new(),
            triangles: Vec::new(),
        };
        // Large enclosing room shell (radius 25 m).
        let room = icosphere(ORIGIN, 1.0, 1);
        append_soup(&mut soup, &room, 25.0, [0.0, 0.0, 0.0]);
        // 4 dense fine CAD clusters (subdivision 3 => 1280 tris each, radius 0.2 m).
        let fine = icosphere(ORIGIN, 1.0, 3);
        append_soup(&mut soup, &fine, 0.20, [-12.0, -8.0, -6.0]);
        append_soup(&mut soup, &fine, 0.15, [11.0, 9.0, 4.0]);
        append_soup(&mut soup, &fine, 0.25, [-3.0, 14.0, -10.0]);
        soup
    }

    /// Disconnected multi-component soup with skinny diagonal slivers.
    fn skinny_sliver_soup() -> Soup {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for i in 0..160u32 {
            let t = i as f64 * 0.1;
            let base = positions.len() as u32;
            positions.push(Point3::new(t, t * 0.5, 0.0));
            positions.push(Point3::new(t + 4.0, t * 0.5 + 4.0, 0.02));
            positions.push(Point3::new(t + 4.0, t * 0.5 + 4.02, 0.0));
            triangles.push([base, base + 1, base + 2]);
        }
        Soup {
            positions,
            triangles,
        }
    }

    #[test]
    fn bvh_node_is_64_bytes_cache_line_sized() {
        assert_eq!(size_of::<BvhNode>(), 64);
    }

    #[test]
    fn sah_veb_empty_and_tiny_soups() {
        let empty = Soup {
            positions: Vec::new(),
            triangles: Vec::new(),
        };
        let (bvh, cert) = Bvh::build_sah_veb(&empty).expect("empty soup succeeds");
        assert_eq!(cert.layout, BvhLayoutKind::Empty);
        assert_eq!(bvh.node_count(), 0);
        assert!(
            bvh.raycast_hit(&empty, Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 100.0)
                .is_none()
        );

        // 1, 4, 20 triangles (< 64 => deterministic median fallback in vEB layout).
        let ico = icosphere(ORIGIN, 1.0, 0); // 20 triangles
        for keep in [1usize, 4, 20] {
            let sub = Soup {
                positions: ico.positions.clone(),
                triangles: ico.triangles[..keep].to_vec(),
            };
            let (bvh, cert) = Bvh::build_sah_veb(&sub).expect("tiny soup builds");
            assert!(cert.used_median_fallback);
            assert_eq!(cert.layout, BvhLayoutKind::MedianFallbackVeb);
            let origin = Point3::new(0.0, 0.0, -5.0);
            let dir = Vec3::new(0.0, 0.0, 1.0);
            assert_eq!(
                bvh.raycast_hit(&sub, origin, dir, 20.0),
                brute_force_hit(&sub, origin, dir, 20.0)
            );
        }
    }

    #[test]
    fn sah_veb_degenerate_coplanar_and_nonfinite_refusal() {
        // 80 identical coplanar triangles -> centroid extent = 0, deterministic leaf/median fallback.
        let mut coplanar = Soup {
            positions: vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
            triangles: vec![[0, 1, 2]; 80],
        };
        let (bvh, cert) = Bvh::build_sah_veb(&coplanar).expect("coplanar soup builds cleanly");
        assert!(cert.node_count >= 1);
        let hit = bvh
            .raycast_hit(
                &coplanar,
                Point3::new(0.25, 0.25, -2.0),
                Vec3::new(0.0, 0.0, 1.0),
                10.0,
            )
            .expect("hits coplanar stack");
        // Deterministic smallest tri_id tie-break!
        assert_eq!(hit.tri_index, 0);
        assert!((hit.t - 2.0).abs() < 1e-12);

        // NaN vertex must fail admission cleanly.
        coplanar.positions[1].x = f64::NAN;
        assert!(matches!(
            Bvh::build_sah_veb(&coplanar),
            Err(BvhBuildError::NonFiniteGeometry { tri_index: 0 })
        ));
    }

    #[test]
    fn sah_veb_budget_refusal_and_depth_cap() {
        let soup = icosphere(ORIGIN, 1.0, 2); // 320 tris
        let tight = SahBuildBudget {
            max_bytes: 128,
            ..SahBuildBudget::default()
        };
        assert!(matches!(
            Bvh::build_sah_veb_budgeted(&soup, tight),
            Err(BvhBuildError::BudgetExceeded { .. })
        ));

        let bad_bins = SahBuildBudget {
            num_bins: 2,
            ..SahBuildBudget::default()
        };
        assert!(matches!(
            Bvh::build_sah_veb_budgeted(&soup, bad_bins),
            Err(BvhBuildError::InvalidBudget(_))
        ));

        // Depth cap = 2 must preserve all 320 triangles losslessly.
        let shallow = SahBuildBudget {
            max_depth: 2,
            fallback_to_median_if_worse: false,
            ..SahBuildBudget::default()
        };
        let (bvh, cert) = Bvh::build_sah_veb_budgeted(&soup, shallow).expect("shallow build");
        assert!(cert.max_depth <= 2);
        let mut seen = vec![false; soup.triangles.len()];
        for &tid in &bvh.order {
            seen[tid as usize] = true;
        }
        assert!(seen.iter().all(|&x| x));
    }

    #[test]
    fn sah_veb_layout_invariants_and_determinism() {
        let soup = skewed_cad_in_room_soup();
        let (bvh_a, cert_a) = Bvh::build_sah_veb(&soup).expect("build A");
        let (bvh_b, cert_b) = Bvh::build_sah_veb(&soup).expect("build B");
        assert_eq!(cert_a, cert_b);
        assert_eq!(bvh_a.order, bvh_b.order);
        assert_eq!(bvh_a.nodes.len(), bvh_b.nodes.len());
        for (na, nb) in bvh_a.nodes.iter().zip(&bvh_b.nodes) {
            assert_eq!(na.a, nb.a);
            assert_eq!(na.b, nb.b);
            assert_eq!(na.leaf_count, nb.leaf_count);
            assert_eq!(na.bounds.min.x.to_bits(), nb.bounds.min.x.to_bits());
            assert_eq!(na.bounds.max.z.to_bits(), nb.bounds.max.z.to_bits());
        }

        // Verify exact partition permutation of 0..n with zero omissions or duplicates.
        let mut visited_nodes = vec![0usize; bvh_a.nodes.len()];
        let mut visited_tris = vec![0usize; soup.triangles.len()];
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            visited_nodes[u] += 1;
            let node = &bvh_a.nodes[u];
            if node.leaf_count > 0 {
                for i in node.a..node.a + node.leaf_count {
                    visited_tris[bvh_a.order[i as usize] as usize] += 1;
                }
            } else {
                stack.push(node.a as usize);
                stack.push(node.b as usize);
            }
        }
        assert!(visited_nodes.iter().all(|&c| c == 1));
        assert!(visited_tris.iter().all(|&c| c == 1));
    }

    #[test]
    fn sah_veb_translation_validation_and_perf_audit() {
        let fixtures: [(&str, Soup, bool); 3] = [
            ("icosphere_sub2", icosphere(ORIGIN, 1.0, 2), false),
            ("skewed_cad_in_room", skewed_cad_in_room_soup(), true),
            ("skinny_diagonal_slivers", skinny_sliver_soup(), false),
        ];

        let mut rng = SplitMix64::new(0x5A4B_0E8B_CAFE_BABEu64);
        let rays_per_fixture = 3_500usize; // > 10,000 rays total across fixtures

        for (name, soup, expect_big_speedup) in &fixtures {
            let median_bvh = Bvh::build(soup);
            let (sah_bvh, cert) = Bvh::build_sah_veb(soup).expect("sah build succeeds");

            let root = sah_bvh.nodes[0].bounds;
            let mut med_visits = 0u64;
            let mut med_tri_tests = 0u64;
            let mut sah_visits = 0u64;
            let mut sah_tri_tests = 0u64;
            let mut mismatches = 0usize;

            for r in 0..rays_per_fixture {
                // Mix of interior, exterior, and axis-aligned (`dir_i == 0.0`) rays.
                let origin = Point3::new(
                    rng.range(root.min.x - 5.0, root.max.x + 5.0),
                    rng.range(root.min.y - 5.0, root.max.y + 5.0),
                    rng.range(root.min.z - 5.0, root.max.z + 5.0),
                );
                let dir = match r % 20 {
                    0 => Vec3::new(1.0, 0.0, 0.0),
                    1 => Vec3::new(0.0, -1.0, 0.0),
                    2 => Vec3::new(0.0, 0.0, 1.0),
                    _ => {
                        let dx = rng.range(-1.0, 1.0);
                        let dy = rng.range(-1.0, 1.0);
                        let dz = rng.range(-1.0, 1.0);
                        let norm = (dx * dx + dy * dy + dz * dz).sqrt();
                        if norm < 1e-12 {
                            Vec3::new(0.0, 0.0, 1.0)
                        } else {
                            Vec3::new(dx / norm, dy / norm, dz / norm)
                        }
                    }
                };
                let t_max = 100.0;

                let (hit_med, st_med) = median_bvh.raycast_with_stats(soup, origin, dir, t_max);
                let (hit_sah, st_sah) = sah_bvh.raycast_with_stats(soup, origin, dir, t_max);
                med_visits += st_med.node_visits;
                med_tri_tests += st_med.tri_tests;
                sah_visits += st_sah.node_visits;
                sah_tri_tests += st_sah.tri_tests;

                // Exact hit isomorphism against legacy median BVH + brute-force spot checks.
                if hit_med != hit_sah {
                    mismatches += 1;
                }
                if r < 250 {
                    let hit_bf = brute_force_hit(soup, origin, dir, t_max);
                    if hit_bf != hit_sah {
                        mismatches += 1;
                    }
                }
            }

            let med_work = (med_visits + med_tri_tests) as f64;
            let sah_work = (sah_visits + sah_tri_tests) as f64;
            let work_reduction_pct = if med_work > 0.0 {
                100.0 * (1.0 - sah_work / med_work)
            } else {
                0.0
            };

            eprintln!(
                "SAH_VEB_AUDIT fixture={name} tris={} median_sah={:.3} sah_veb_sah={:.3} predicted_speedup={:.2}x med_avg_work={:.2} sah_avg_work={:.2} work_reduction_pct={:.1}% layout={:?} mismatches={mismatches}",
                soup.triangles.len(),
                cert.median_baseline_sah_cost,
                cert.sah_cost,
                cert.predicted_speedup,
                med_work / (rays_per_fixture as f64),
                sah_work / (rays_per_fixture as f64),
                work_reduction_pct,
                cert.layout,
            );

            assert_eq!(mismatches, 0, "ray-hit isomorphism failed on {name}");
            if *expect_big_speedup {
                assert_eq!(cert.layout, BvhLayoutKind::SahVeb);
                assert!(
                    cert.predicted_speedup >= 2.0,
                    "expected >= 2.0x SAH cost reduction on {name}, got {:.3}x",
                    cert.predicted_speedup
                );
                assert!(
                    work_reduction_pct >= 40.0,
                    "expected >= 40% ray work reduction on {name}, got {:.1}%",
                    work_reduction_pct
                );
            }
        }
    }
}
