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
use crate::exact_ray::{ExactBvhHit, ray_triangle_exact_volume_classified, ray_triangle_exact_volume_strict_min};
use crate::winding::Soup;
use core::fmt;
use core::mem::size_of;
use fs_exec::Cx;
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

impl fmt::Display for BvhBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBudget(msg) => write!(f, "invalid SAH BVH budget: {msg}"),
            Self::BudgetExceeded {
                required_bytes,
                max_bytes,
            } => write!(
                f,
                "SAH BVH memory budget exceeded: required {required_bytes} bytes > max {max_bytes} bytes"
            ),
            Self::NonFiniteGeometry { tri_index } => {
                write!(f, "non-finite or out-of-range geometry at triangle {tri_index}")
            }
        }
    }
}

impl std::error::Error for BvhBuildError {}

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

fn validate_and_extract_prims(
    soup: &Soup,
    cx: Option<&Cx<'_>>,
) -> Result<(Vec<PrimInfo>, Aabb), SlabBvhError> {
    let n = soup.triangles.len();
    if n == 0 {
        let zero = Point3::new(0.0, 0.0, 0.0);
        return Ok((Vec::new(), Aabb::new(zero, zero)));
    }
    let mut prims = Vec::with_capacity(n);
    let mut root_bounds: Option<Aabb> = None;

    for (ti, &[ia, ib, ic]) in soup.triangles.iter().enumerate() {
        if (ti & 1023) == 0
            && let Some(cx_ref) = cx
            && cx_ref.checkpoint().is_err()
        {
            return Err(SlabBvhError::Cancelled);
        }
        let Some(&a) = soup.positions.get(ia as usize) else {
            return Err(SlabBvhError::Build(BvhBuildError::NonFiniteGeometry {
                tri_index: ti,
            }));
        };
        let Some(&b) = soup.positions.get(ib as usize) else {
            return Err(SlabBvhError::Build(BvhBuildError::NonFiniteGeometry {
                tri_index: ti,
            }));
        };
        let Some(&c) = soup.positions.get(ic as usize) else {
            return Err(SlabBvhError::Build(BvhBuildError::NonFiniteGeometry {
                tri_index: ti,
            }));
        };
        let bounds = Aabb::new(a, b).union(&Aabb::new(c, c));
        if !bounds.is_finite() {
            return Err(SlabBvhError::Build(BvhBuildError::NonFiniteGeometry {
                tri_index: ti,
            }));
        }
        // Use the primitive AABB midpoint (standard Wald 2007 / PBRT binned SAH
        // centroid) rather than vertex average `(a + b + c) / 3` so diagonal-split
        // triangles forming a rectangular panel or slat share identical centroids
        // instead of separating by `±L/6` along the long edge.
        let centroid = Point3::new(
            0.5 * (bounds.min.x + bounds.max.x),
            0.5 * (bounds.min.y + bounds.max.y),
            0.5 * (bounds.min.z + bounds.max.z),
        );
        if !centroid.x.is_finite() || !centroid.y.is_finite() || !centroid.z.is_finite() {
            return Err(SlabBvhError::Build(BvhBuildError::NonFiniteGeometry {
                tri_index: ti,
            }));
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
    for (idx, p) in prims.iter_mut().enumerate() {
        if (idx & 1023) == 0
            && let Some(cx_ref) = cx
            && cx_ref.checkpoint().is_err()
        {
            return Err(SlabBvhError::Cancelled);
        }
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
    cx: Option<&Cx<'_>>,
) -> Result<u32, SlabBvhError> {
    if (nodes.len() & 63) == 0
        && let Some(cx_ref) = cx
        && cx_ref.checkpoint().is_err()
    {
        return Err(SlabBvhError::Cancelled);
    }
    let mut bounds = prims[start].bounds;
    let mut c_bounds = Aabb::new(prims[start].centroid, prims[start].centroid);
    for p in &prims[start + 1..start + count] {
        bounds = bounds.union(&p.bounds);
        c_bounds = c_bounds.union(&Aabb::new(p.centroid, p.centroid));
    }

    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_leaf(prims, start, count, bounds, nodes));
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
        return Ok(emit_leaf(prims, start, count, bounds, nodes));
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
    let left = build_sah_logical(prims, start, mid, depth + 1, budget, nodes, cx)?;
    let right = build_sah_logical(prims, start + mid, count - mid, depth + 1, budget, nodes, cx)?;
    nodes[idx as usize].a = left;
    nodes[idx as usize].b = right;
    Ok(idx)
}

fn build_median_logical(
    prims: &mut [PrimInfo],
    start: usize,
    count: usize,
    depth: usize,
    budget: &SahBuildBudget,
    nodes: &mut Vec<BvhNode>,
    cx: Option<&Cx<'_>>,
) -> Result<u32, SlabBvhError> {
    if (nodes.len() & 63) == 0
        && let Some(cx_ref) = cx
        && cx_ref.checkpoint().is_err()
    {
        return Err(SlabBvhError::Cancelled);
    }
    let mut bounds = prims[start].bounds;
    for p in &prims[start + 1..start + count] {
        bounds = bounds.union(&p.bounds);
    }
    if count <= budget.max_leaf_size || depth >= budget.max_depth {
        return Ok(emit_leaf(prims, start, count, bounds, nodes));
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
    let left = build_median_logical(prims, start, mid, depth + 1, budget, nodes, cx)?;
    let right = build_median_logical(prims, start + mid, count - mid, depth + 1, budget, nodes, cx)?;
    nodes[idx as usize].a = left;
    nodes[idx as usize].b = right;
    Ok(idx)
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
        let coord_pad = 8.0 * f64::EPSILON * (o.abs() + lo.abs().max(hi.abs()));
        let lo_p = lo - coord_pad;
        let hi_p = hi + coord_pad;
        if d.abs() < 1e-300 {
            if o < lo_p || o > hi_p {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let (mut ta, mut tb) = ((lo_p - o) * inv, (hi_p - o) * inv);
        if ta > tb {
            core::mem::swap(&mut ta, &mut tb);
        }
        // Ize (2013) robust BVH traversal outward widening for `1/d` and multiply rounding.
        ta -= 8.0 * f64::EPSILON * ta.abs();
        tb += 8.0 * f64::EPSILON * tb.abs();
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

        let (base_prims, _root) = match validate_and_extract_prims(soup, None) {
            Ok(res) => res,
            Err(SlabBvhError::Build(err)) => return Err(err),
            Err(SlabBvhError::Cancelled) => {
                return Err(BvhBuildError::InvalidBudget("unexpected cancellation"));
            }
        };

        // Compute deterministic median baseline (used both for the certificate's
        // comparator AND for the fail-safe fallback when `n < SAH_MIN_TRIANGLES`
        // or SAH does not beat `0.98 * median_sah_cost`).
        let mut median_prims = base_prims.clone();
        let mut median_logical = Vec::with_capacity(n.saturating_mul(2));
        let _ = build_median_logical(&mut median_prims, 0, n, 1, &budget, &mut median_logical, None);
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
            let _ = build_sah_logical(&mut sah_prims, 0, n, 1, &budget, &mut sah_logical, None);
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

/// Maximum `(slab_width / leaf_aabb_diag)` ratio for recording a leaf [`OrientedSlab`].
pub const ORIENTED_SLAB_LEAF_RATIO: f64 = 0.25;

/// Maximum `(merged_slab_width / parent_aabb_extent_along_axis)` ratio for
/// propagating an [`OrientedSlab`] upward to an internal BVH node.
pub const ORIENTED_SLAB_MERGE_RATIO: f64 = 0.5;

/// Minimum absolute dot product between two child slab axes to treat them as
/// collinear during bottom-up slab propagation.
pub const ORIENTED_SLAB_AXIS_DOT_MIN: f64 = 1.0 - 1.0e-12;

/// Canonical oriented thin-axis secondary bounding slab attached optionally to
/// a BVH node to prune diagonal/rotated thin-slat AABB overlap.
///
/// Every vertex `v` inside the node's subtree is conservatively guaranteed to
/// satisfy `self.low <= v · self.axis <= self.high`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrientedSlab {
    /// Canonical unit normal axis (largest-magnitude component strictly positive).
    pub axis: [f64; 3],
    /// Conservative padded lower projection bound `min_v(v · axis) - pad`.
    pub low: f64,
    /// Conservative padded upper projection bound `max_v(v · axis) + pad`.
    pub high: f64,
}

impl OrientedSlab {
    /// Normalize `v` to a canonical unit vector so parallel opposite normals
    /// always map to the same sign without flipping on `1e-17` noise near zero.
    ///
    /// Picks the first axis whose magnitude is within `0.1%` of the maximum
    /// component magnitude (preventing `±Y`/`±Z` noise flips while keeping exact
    /// `45°` diagonal axes deterministic despite 1-ULP rounding) and enforces
    /// that component to be strictly positive.
    #[must_use]
    pub fn canonicalize_axis(v: [f64; 3]) -> Option<[f64; 3]> {
        if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
            return None;
        }
        let max_abs = v[0].abs().max(v[1].abs()).max(v[2].abs());
        if max_abs <= 0.0 || !max_abs.is_finite() {
            return None;
        }
        let inv_scale = 1.0 / max_abs;
        let sx = v[0] * inv_scale;
        let sy = v[1] * inv_scale;
        let sz = v[2] * inv_scale;
        let norm = (sx * sx + sy * sy + sz * sz).sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let mut u = [sx / norm, sy / norm, sz / norm];
        let u_max = u[0].abs().max(u[1].abs()).max(u[2].abs());
        let threshold = 0.999 * u_max;
        let anchor = if u[0].abs() >= threshold {
            0
        } else if u[1].abs() >= threshold {
            1
        } else {
            2
        };
        if u[anchor] < 0.0 {
            u = [-u[0], -u[1], -u[2]];
        }
        for c in &mut u {
            if *c == 0.0 {
                *c = 0.0;
            }
        }
        Some(u)
    }

    /// Projected width of an axis-aligned bounding box along unit `axis`:
    /// `dx * |ax| + dy * |ay| + dz * |az|`.
    #[inline]
    #[must_use]
    pub fn aabb_extent_along(bounds: &Aabb, axis: [f64; 3]) -> f64 {
        let dx = (bounds.max.x - bounds.min.x).max(0.0);
        let dy = (bounds.max.y - bounds.min.y).max(0.0);
        let dz = (bounds.max.z - bounds.min.z).max(0.0);
        dx * axis[0].abs() + dy * axis[1].abs() + dz * axis[2].abs()
    }

    /// Build a conservative padded slab for a point cloud along `raw_axis`.
    #[must_use]
    pub fn from_points_and_axis(points: &[Point3], raw_axis: [f64; 3]) -> Option<Self> {
        if points.is_empty() {
            return None;
        }
        let axis = Self::canonicalize_axis(raw_axis)?;
        let mut raw_min = f64::INFINITY;
        let mut raw_max = f64::NEG_INFINITY;
        let mut max_abs_dot = 0.0f64;
        for &p in points {
            let proj = p.x * axis[0] + p.y * axis[1] + p.z * axis[2];
            if !proj.is_finite() {
                return None;
            }
            let abs_dot = (p.x * axis[0]).abs() + (p.y * axis[1]).abs() + (p.z * axis[2]).abs();
            raw_min = raw_min.min(proj);
            raw_max = raw_max.max(proj);
            max_abs_dot = max_abs_dot.max(abs_dot);
        }
        let mag = raw_min.abs().max(raw_max.abs()).max(max_abs_dot);
        let pad = 16.0 * f64::EPSILON * mag;
        let low = raw_min - pad;
        let high = raw_max + pad;
        if !low.is_finite() || !high.is_finite() {
            return None;
        }
        Some(Self { axis, low, high })
    }

    /// Construct an oriented thin-axis slab for a leaf node when its thickness
    /// along its thinnest candidate axis satisfies `(high - low) < 0.25 * aabb_diag`.
    #[must_use]
    pub fn from_leaf_triangles(
        soup: &Soup,
        tri_indices: &[u32],
        bounds: &Aabb,
    ) -> Option<Self> {
        if tri_indices.is_empty() {
            return None;
        }
        let dx = (bounds.max.x - bounds.min.x).max(0.0);
        let dy = (bounds.max.y - bounds.min.y).max(0.0);
        let dz = (bounds.max.z - bounds.min.z).max(0.0);
        let aabb_diag = (dx * dx + dy * dy + dz * dz).sqrt();
        if !aabb_diag.is_finite() || aabb_diag <= 0.0 {
            return None;
        }

        let mut max_area2 = -1.0f64;
        let mut largest_normal: Option<[f64; 3]> = None;
        let mut raw_normals: Vec<([f64; 3], f64)> = Vec::with_capacity(tri_indices.len());
        let mut mean_pt = [0.0f64; 3];
        let mut vert_count = 0usize;

        for &ti in tri_indices {
            let [a, b, c] = soup.tri(ti as usize);
            for p in [a, b, c] {
                mean_pt[0] += p.x;
                mean_pt[1] += p.y;
                mean_pt[2] += p.z;
                vert_count += 1;
            }
            let ab = b.delta_from(a);
            let ac = c.delta_from(a);
            let cross = [
                ab.y * ac.z - ab.z * ac.y,
                ab.z * ac.x - ab.x * ac.z,
                ab.x * ac.y - ab.y * ac.x,
            ];
            let area2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
            if area2 > 0.0 && area2.is_finite() {
                let area = area2.sqrt();
                let unit = [cross[0] / area, cross[1] / area, cross[2] / area];
                raw_normals.push((unit, area));
                if area2 > max_area2 {
                    max_area2 = area2;
                    largest_normal = Some(unit);
                }
            }
        }

        let mut candidates: [[f64; 3]; 3] = [[0.0; 3]; 3];
        let mut cand_len = 0usize;

        if let Some(ref_n) = largest_normal {
            let mut sum = [0.0f64; 3];
            for &(n, weight) in &raw_normals {
                let dot = n[0] * ref_n[0] + n[1] * ref_n[1] + n[2] * ref_n[2];
                let s = if dot < 0.0 { -weight } else { weight };
                sum[0] += n[0] * s;
                sum[1] += n[1] * s;
                sum[2] += n[2] * s;
            }
            candidates[cand_len] = sum;
            cand_len += 1;
            candidates[cand_len] = ref_n;
            cand_len += 1;
        }

        if vert_count > 0 {
            let inv_v = 1.0 / (vert_count as f64);
            mean_pt[0] *= inv_v;
            mean_pt[1] *= inv_v;
            mean_pt[2] *= inv_v;
            let mut cov = [0.0f64; 6];
            for &ti in tri_indices {
                let [a, b, c] = soup.tri(ti as usize);
                for p in [a, b, c] {
                    let rx = p.x - mean_pt[0];
                    let ry = p.y - mean_pt[1];
                    let rz = p.z - mean_pt[2];
                    cov[0] += rx * rx;
                    cov[1] += rx * ry;
                    cov[2] += rx * rz;
                    cov[3] += ry * ry;
                    cov[4] += ry * rz;
                    cov[5] += rz * rz;
                }
            }
            if let Some(min_eig) = smallest_eigenvector_sym3(cov) {
                candidates[cand_len] = min_eig;
                cand_len += 1;
            }
        }

        let mut best: Option<Self> = None;
        let mut best_span = f64::INFINITY;
        for cand in candidates.iter().take(cand_len) {
            let Some(axis) = Self::canonicalize_axis(*cand) else {
                continue;
            };
            if let Some(slab) = slab_for_leaf_tris(soup, tri_indices, axis) {
                let span = slab.high - slab.low;
                if span < best_span {
                    best_span = span;
                    best = Some(slab);
                }
            }
        }

        best.filter(|s| (s.high - s.low) < ORIENTED_SLAB_LEAF_RATIO * aabb_diag)
    }

    /// Merge two collinear child slabs into a parent slab if their canonical
    /// axes agree (`|a · b| >= 1 - 1e-12`) and the merged slab narrows the
    /// parent AABB (`merged_width < 0.5 * parent_aabb_extent_along(axis)`).
    #[must_use]
    pub fn try_merge(
        &self,
        other: &Self,
        other_bounds: &Aabb,
        parent_bounds: &Aabb,
    ) -> Option<Self> {
        let dot = self.axis[0] * other.axis[0]
            + self.axis[1] * other.axis[1]
            + self.axis[2] * other.axis[2];
        if dot.abs() < ORIENTED_SLAB_AXIS_DOT_MIN {
            return None;
        }
        let (other_axis, other_low, other_high) = if dot < 0.0 {
            (
                [-other.axis[0], -other.axis[1], -other.axis[2]],
                -other.high,
                -other.low,
            )
        } else {
            (other.axis, other.low, other.high)
        };

        // Conservative angular-drift expansion when `self.axis` and `other_axis`
        // differ by up to `sqrt(2e-12)` radians; identically zero when equal.
        let drift = if self.axis == other_axis {
            0.0
        } else {
            let dx = (self.axis[0] - other_axis[0]).abs();
            let dy = (self.axis[1] - other_axis[1]).abs();
            let dz = (self.axis[2] - other_axis[2]).abs();
            let mx = other_bounds.min.x.abs().max(other_bounds.max.x.abs());
            let my = other_bounds.min.y.abs().max(other_bounds.max.y.abs());
            let mz = other_bounds.min.z.abs().max(other_bounds.max.z.abs());
            let bound = mx * dx + my * dy + mz * dz;
            let mag = other_low.abs().max(other_high.abs()).max(bound);
            bound + 16.0 * f64::EPSILON * mag
        };

        let merged_low = self.low.min(other_low - drift);
        let merged_high = self.high.max(other_high + drift);
        let merged_width = merged_high - merged_low;
        let aabb_extent = Self::aabb_extent_along(parent_bounds, self.axis);
        if !merged_width.is_finite()
            || !aabb_extent.is_finite()
            || aabb_extent <= 0.0
            || merged_width >= ORIENTED_SLAB_MERGE_RATIO * aabb_extent
        {
            return None;
        }
        Some(Self {
            axis: self.axis,
            low: merged_low,
            high: merged_high,
        })
    }

    /// True if `p` projects inside `[self.low, self.high]`.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, p: Point3) -> bool {
        let proj = p.x * self.axis[0] + p.y * self.axis[1] + p.z * self.axis[2];
        proj >= self.low && proj <= self.high
    }

    /// True if the AABB's projection onto `self.axis` overlaps `[self.low, self.high]`.
    #[inline]
    #[must_use]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        let cx = 0.5 * (aabb.min.x + aabb.max.x);
        let cy = 0.5 * (aabb.min.y + aabb.max.y);
        let cz = 0.5 * (aabb.min.z + aabb.max.z);
        let hx = 0.5 * (aabb.max.x - aabb.min.x).max(0.0);
        let hy = 0.5 * (aabb.max.y - aabb.min.y).max(0.0);
        let hz = 0.5 * (aabb.max.z - aabb.min.z).max(0.0);
        let c_proj = cx * self.axis[0] + cy * self.axis[1] + cz * self.axis[2];
        let r_proj = hx * self.axis[0].abs() + hy * self.axis[1].abs() + hz * self.axis[2].abs();
        let err = 4.0
            * f64::EPSILON
            * ((cx * self.axis[0]).abs()
                + (cy * self.axis[1]).abs()
                + (cz * self.axis[2]).abs()
                + r_proj);
        (c_proj + r_proj + err) >= self.low && (c_proj - r_proj - err) <= self.high
    }

    /// Conservative segment-slab overlap test (`true` iff segment `[a, b]` may
    /// touch the slab; `false` proves the segment lies strictly outside).
    #[inline]
    #[must_use]
    pub fn intersects_segment(&self, a: Point3, b: Point3) -> bool {
        let pa = a.x * self.axis[0] + a.y * self.axis[1] + a.z * self.axis[2];
        let pb = b.x * self.axis[0] + b.y * self.axis[1] + b.z * self.axis[2];
        if !pa.is_finite() || !pb.is_finite() {
            return true;
        }
        let err_a = 4.0
            * f64::EPSILON
            * ((a.x * self.axis[0]).abs()
                + (a.y * self.axis[1]).abs()
                + (a.z * self.axis[2]).abs());
        let err_b = 4.0
            * f64::EPSILON
            * ((b.x * self.axis[0]).abs()
                + (b.y * self.axis[1]).abs()
                + (b.z * self.axis[2]).abs());
        let lo = (pa - err_a).min(pb - err_b);
        let hi = (pa + err_a).max(pb + err_b);
        lo <= self.high && hi >= self.low
    }

    /// Intersect ray interval `[t_enter, t_exit]` with this slab, handling
    /// parallel rays (`|d · axis| == 0`) without division by zero and guarding
    /// large-offset cancellation conservatively.
    #[inline]
    #[must_use]
    pub fn intersect_ray_interval(
        &self,
        origin: Point3,
        dir: Vec3,
        t_enter: f64,
        t_exit: f64,
    ) -> Option<(f64, f64)> {
        let ax = self.axis[0];
        let ay = self.axis[1];
        let az = self.axis[2];
        let o_proj = origin.x * ax + origin.y * ay + origin.z * az;
        let d_proj = dir.x * ax + dir.y * ay + dir.z * az;
        if !o_proj.is_finite() || !d_proj.is_finite() {
            return Some((t_enter, t_exit));
        }
        let o_abs_sum = (origin.x * ax).abs() + (origin.y * ay).abs() + (origin.z * az).abs();
        let d_abs_sum = (dir.x * ax).abs() + (dir.y * ay).abs() + (dir.z * az).abs();
        let t_scale = t_enter.abs().max(t_exit.abs()).min(1.0e150);
        let o_err = 8.0
            * f64::EPSILON
            * (o_abs_sum + self.low.abs().max(self.high.abs()) + d_abs_sum * t_scale);

        if d_proj.abs() <= (8.0 * f64::EPSILON * d_abs_sum).max(1.0e-300) {
            return if (o_proj + o_err) >= self.low && (o_proj - o_err) <= self.high {
                Some((t_enter, t_exit))
            } else {
                None
            };
        }

        let inv_d = 1.0 / d_proj;
        let (mut ts0, mut ts1) = if d_proj > 0.0 {
            (
                ((self.low - o_err) - o_proj) * inv_d,
                ((self.high + o_err) - o_proj) * inv_d,
            )
        } else {
            (
                ((self.high + o_err) - o_proj) * inv_d,
                ((self.low - o_err) - o_proj) * inv_d,
            )
        };
        if !ts0.is_finite() || !ts1.is_finite() {
            return Some((t_enter, t_exit));
        }
        ts0 -= 16.0 * f64::EPSILON * ts0.abs();
        ts1 += 16.0 * f64::EPSILON * ts1.abs();
        let lo = t_enter.max(ts0);
        let hi = t_exit.min(ts1);
        if lo <= hi { Some((lo, hi)) } else { None }
    }
}

fn slab_for_leaf_tris(soup: &Soup, tri_indices: &[u32], axis: [f64; 3]) -> Option<OrientedSlab> {
    let mut raw_min = f64::INFINITY;
    let mut raw_max = f64::NEG_INFINITY;
    let mut max_abs_dot = 0.0f64;
    for &ti in tri_indices {
        let [a, b, c] = soup.tri(ti as usize);
        for p in [a, b, c] {
            let proj = p.x * axis[0] + p.y * axis[1] + p.z * axis[2];
            if !proj.is_finite() {
                return None;
            }
            let abs_dot = (p.x * axis[0]).abs() + (p.y * axis[1]).abs() + (p.z * axis[2]).abs();
            raw_min = raw_min.min(proj);
            raw_max = raw_max.max(proj);
            max_abs_dot = max_abs_dot.max(abs_dot);
        }
    }
    let mag = raw_min.abs().max(raw_max.abs()).max(max_abs_dot);
    let pad = 16.0 * f64::EPSILON * mag;
    let low = raw_min - pad;
    let high = raw_max + pad;
    if !low.is_finite() || !high.is_finite() {
        return None;
    }
    Some(OrientedSlab { axis, low, high })
}

/// Deterministic 3x3 symmetric Jacobi eigensolver returning the eigenvector
/// associated with the smallest eigenvalue of `[c00, c01, c02, c11, c12, c22]`.
fn smallest_eigenvector_sym3(cov: [f64; 6]) -> Option<[f64; 3]> {
    let scale = cov.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let inv = 1.0 / scale;
    let mut a = [
        [cov[0] * inv, cov[1] * inv, cov[2] * inv],
        [cov[1] * inv, cov[3] * inv, cov[4] * inv],
        [cov[2] * inv, cov[4] * inv, cov[5] * inv],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _ in 0..12 {
        let pairs = [(0usize, 1usize), (0, 2), (1, 2)];
        let mut best_pair = (0usize, 1usize);
        let mut best_off = 0.0f64;
        for (p, q) in pairs {
            let val = a[p][q].abs();
            if val > best_off {
                best_off = val;
                best_pair = (p, q);
            }
        }
        if best_off <= 1.0e-15 {
            break;
        }
        let (p, q) = best_pair;
        let apq = a[p][q];
        let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = a[p][p] - t * apq;
        let aqq = a[q][q] + t * apq;
        a[p][p] = app;
        a[q][q] = aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        let r = 3 - p - q;
        let arp = c * a[r][p] - s * a[r][q];
        let arq = s * a[r][p] + c * a[r][q];
        a[r][p] = arp;
        a[p][r] = arp;
        a[r][q] = arq;
        a[q][r] = arq;

        for row in &mut v {
            let vp = c * row[p] - s * row[q];
            let vq = s * row[p] + c * row[q];
            row[p] = vp;
            row[q] = vq;
        }
    }

    let mut min_col = 0usize;
    if a[1][1] < a[min_col][min_col] {
        min_col = 1;
    }
    if a[2][2] < a[min_col][min_col] {
        min_col = 2;
    }
    Some([v[0][min_col], v[1][min_col], v[2][min_col]])
}

/// Structured refusal for [`BvhWithSlabs`] construction (wrapping
/// [`BvhBuildError`] plus cooperative [`Cx`] cancellation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlabBvhError {
    /// Underlying SAH+vEB budget or geometry admission refusal.
    Build(BvhBuildError),
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl From<BvhBuildError> for SlabBvhError {
    fn from(err: BvhBuildError) -> Self {
        Self::Build(err)
    }
}

impl fmt::Display for SlabBvhError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(err) => write!(f, "{err}"),
            Self::Cancelled => write!(f, "oriented-slab BVH build cancelled"),
        }
    }
}

impl std::error::Error for SlabBvhError {}

/// Ray/segment traversal counters for [`BvhWithSlabs`], pairing standard
/// [`BvhTraversalStats`] with the exact count of nodes rejected by
/// [`OrientedSlab`] tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SlabTraversalStats {
    /// Standard AABB node visits, leaf visits, triangle tests, and early-`t` culls.
    pub base: BvhTraversalStats,
    /// Number of candidate nodes whose AABB intersected the ray/segment but
    /// whose [`OrientedSlab`] pruned the subtree before descent.
    pub slab_culls: u64,
}

/// Triangle-facing filter used during [`BvhWithSlabs`] traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrontFaceMode {
    /// Accept both front- and back-facing hits (matching `Bvh::raycast_hit`).
    TwoSided,
    /// Accept only front-facing incident hits (`((b - a) × (c - a)) · dir < 0`).
    FrontFacingOnly,
}

/// Conservative AABB ray interval `[t_enter, t_exit]` over `[t_min, t_max]`
/// with 2-ULP outward `t_exit` widening to avoid missing grazing/shared-edge hits.
#[inline]
fn ray_aabb_interval(
    bounds: &Aabb,
    origin: Point3,
    dir: Vec3,
    t_min: f64,
    t_max: f64,
) -> Option<(f64, f64)> {
    let mut t0 = t_min;
    let mut t1 = t_max;
    for axis in 0..3 {
        let (o, d, lo, hi) = match axis {
            0 => (origin.x, dir.x, bounds.min.x, bounds.max.x),
            1 => (origin.y, dir.y, bounds.min.y, bounds.max.y),
            _ => (origin.z, dir.z, bounds.min.z, bounds.max.z),
        };
        let coord_pad = 8.0 * f64::EPSILON * (o.abs() + lo.abs().max(hi.abs()));
        let lo_p = lo - coord_pad;
        let hi_p = hi + coord_pad;
        if d.abs() < 1.0e-300 {
            if o < lo_p || o > hi_p {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d;
        let (mut ta, mut tb) = ((lo_p - o) * inv, (hi_p - o) * inv);
        if ta > tb {
            core::mem::swap(&mut ta, &mut tb);
        }
        let eps_a = 8.0 * f64::EPSILON * ta.abs().max(1.0);
        let eps_b = 8.0 * f64::EPSILON * tb.abs().max(1.0);
        t0 = t0.max(ta - eps_a);
        t1 = t1.min(tb + eps_b);
        if t0 > t1 {
            return None;
        }
    }
    Some((t0, t1))
}

#[inline]
fn triangle_front_facing(a: Point3, b: Point3, c: Point3, dir: Vec3) -> bool {
    let ab = b.delta_from(a);
    let ac = c.delta_from(a);
    let nx = ab.y * ac.z - ab.z * ac.y;
    let ny = ab.z * ac.x - ab.x * ac.z;
    let nz = ab.x * ac.y - ab.y * ac.x;
    (nx * dir.x + ny * dir.y + nz * dir.z) < 0.0
}

#[inline]
fn aabb_overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.x <= b.max.x
        && a.max.x >= b.min.x
        && a.min.y <= b.max.y
        && a.max.y >= b.min.y
        && a.min.z <= b.max.z
        && a.max.z >= b.min.z
}

/// Opt-in wrapper pairing a cache-oblivious SAH+vEB [`Bvh`] with a parallel
/// side-table of propagated [`OrientedSlab`]s, leaving [`Bvh`] and 64-byte
/// [`BvhFlatNode`] layouts 100% untouched.
pub struct BvhWithSlabs {
    /// Underlying SAH+vEB AABB BVH (root at index `0`).
    pub bvh: Bvh,
    /// Parallel oriented thin-axis secondary slabs indexed identically to `bvh.nodes`.
    pub slabs: Vec<Option<OrientedSlab>>,
}

impl BvhWithSlabs {
    /// Build a deterministic SAH+vEB BVH with bottom-up propagated oriented
    /// thin-axis secondary slabs under an explicit [`SahBuildBudget`] and [`Cx`].
    pub fn build_sah_veb(
        soup: &Soup,
        budget: SahBuildBudget,
        cx: &Cx<'_>,
    ) -> Result<(Self, SahCostCertificate), SlabBvhError> {
        if cx.checkpoint().is_err() {
            return Err(SlabBvhError::Cancelled);
        }
        budget.validate()?;
        let n = soup.triangles.len();
        if n == 0 {
            let empty_bvh = Bvh {
                nodes: Vec::new(),
                order: Vec::new(),
            };
            let cert = SahCostCertificate {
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
            };
            return Ok((
                Self {
                    bvh: empty_bvh,
                    slabs: Vec::new(),
                },
                cert,
            ));
        }

        // Preflight conservative upper bound including both `BvhNode` and
        // `Option<OrientedSlab>` side-table bytes before allocating.
        let max_nodes = 2usize.saturating_mul(n);
        let per_node = size_of::<BvhNode>().saturating_add(size_of::<Option<OrientedSlab>>());
        let required_bytes = max_nodes
            .saturating_mul(per_node)
            .saturating_add(n.saturating_mul(size_of::<u32>()));
        if required_bytes > budget.max_bytes {
            return Err(SlabBvhError::Build(BvhBuildError::BudgetExceeded {
                required_bytes,
                max_bytes: budget.max_bytes,
            }));
        }

        let (base_prims, _root) = validate_and_extract_prims(soup, Some(cx))?;

        let mut median_prims = base_prims.clone();
        let mut median_logical = Vec::with_capacity(n.saturating_mul(2));
        build_median_logical(
            &mut median_prims,
            0,
            n,
            1,
            &budget,
            &mut median_logical,
            Some(cx),
        )?;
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
            build_sah_logical(
                &mut sah_prims,
                0,
                n,
                1,
                &budget,
                &mut sah_logical,
                Some(cx),
            )?;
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

        if cx.checkpoint().is_err() {
            return Err(SlabBvhError::Cancelled);
        }

        let veb_nodes = layout_veb(&chosen_logical);
        let order: Vec<u32> = chosen_prims.into_iter().map(|p| p.tri_id).collect();
        let retained_bytes = veb_nodes
            .len()
            .saturating_mul(per_node)
            .saturating_add(order.len().saturating_mul(size_of::<u32>()));
        if retained_bytes > budget.max_bytes {
            return Err(SlabBvhError::Build(BvhBuildError::BudgetExceeded {
                required_bytes: retained_bytes,
                max_bytes: budget.max_bytes,
            }));
        }

        let bvh = Bvh {
            nodes: veb_nodes,
            order,
        };
        let slabs = compute_slabs_bottom_up(&bvh, soup, cx)?;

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
            node_count: bvh.nodes.len(),
            leaf_count,
            max_depth,
            retained_bytes,
            layout,
            used_median_fallback,
        };

        Ok((Self { bvh, slabs }, cert))
    }

    /// Attach propagated [`OrientedSlab`]s to an existing [`Bvh`] over `soup`.
    pub fn from_bvh(bvh: Bvh, soup: &Soup, cx: &Cx<'_>) -> Result<Self, SlabBvhError> {
        let slabs = compute_slabs_bottom_up(&bvh, soup, cx)?;
        Ok(Self { bvh, slabs })
    }

    /// Total BVH node count (internal + leaf).
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.bvh.nodes.len()
    }

    /// Number of nodes carrying an active propagated [`OrientedSlab`].
    #[must_use]
    pub fn slab_count(&self) -> usize {
        self.slabs.iter().filter(|s| s.is_some()).count()
    }

    /// Total retained memory in bytes (`nodes` + `order` + `slabs`).
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.bvh
            .nodes
            .len()
            .saturating_mul(size_of::<BvhNode>())
            .saturating_add(self.bvh.order.len().saturating_mul(size_of::<u32>()))
            .saturating_add(self.slabs.len().saturating_mul(size_of::<Option<OrientedSlab>>()))
    }

    /// Nearest ray hit (`t in [0, t_max]`) using Woop watertight intersection
    /// with oriented-slab subtree pruning.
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

    /// Nearest ray hit (`t in [0, t_max]`) paired with [`SlabTraversalStats`].
    #[must_use]
    pub fn raycast_with_stats(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
    ) -> (Option<BvhHit>, SlabTraversalStats) {
        self.raycast_woop_internal(soup, origin, dir, t_max, false, FrontFaceMode::TwoSided)
    }

    /// Exact-volume watertight ray hit (`t in [t_min, t_max]` or `(t_min, t_max]`)
    /// paired with [`SlabTraversalStats`].
    #[must_use]
    pub fn raycast_exact_with_stats(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        strict_min: bool,
    ) -> (Option<ExactBvhHit>, SlabTraversalStats) {
        self.raycast_exact_internal(
            soup,
            origin,
            dir,
            t_min,
            t_max,
            strict_min,
            None,
            FrontFaceMode::TwoSided,
        )
    }

    /// Segment hit over `p(t) = start + t * (end - start)` for `t in [0, 1]`
    /// (or `(0, 1]` when `strict_min == true`), pruning subtrees with both
    /// endpoint-projection slab rejection and ray-interval slab intersection.
    #[must_use]
    pub fn segment_hit_with_stats(
        &self,
        soup: &Soup,
        start: Point3,
        end: Point3,
        exact: bool,
        strict_min: bool,
    ) -> (Option<BvhHit>, SlabTraversalStats) {
        let delta = end.delta_from(start);
        if exact {
            let (hit, stats) = self.raycast_exact_internal(
                soup,
                start,
                delta,
                0.0,
                1.0,
                strict_min,
                Some(end),
                FrontFaceMode::TwoSided,
            );
            (
                hit.map(|h| BvhHit {
                    t: h.t,
                    tri_index: h.tri_index,
                }),
                stats,
            )
        } else {
            self.raycast_woop_internal(
                soup,
                start,
                delta,
                1.0,
                strict_min,
                FrontFaceMode::TwoSided,
            )
        }
    }

    /// Visit all leaf triangle index slices whose node AABB and optional
    /// [`OrientedSlab`] intersect `query`.
    pub fn query_aabb_leaves(&self, query: &Aabb, mut visitor: impl FnMut(&[u32])) {
        if self.bvh.nodes.is_empty() || !query.is_finite() {
            return;
        }
        if !self.node_overlaps_aabb(0, query) {
            return;
        }
        let mut fixed_stack = [0u32; 64];
        let mut sp = 1usize;
        let mut overflow: Vec<u32> = Vec::new();
        while sp > 0 || !overflow.is_empty() {
            let ni = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                fixed_stack[sp]
            };
            let node = &self.bvh.nodes[ni as usize];
            if node.leaf_count > 0 {
                let start = node.a as usize;
                let end = start + node.leaf_count as usize;
                visitor(&self.bvh.order[start..end]);
            } else {
                for child in [node.b, node.a] {
                    if self.node_overlaps_aabb(child as usize, query) {
                        if sp < fixed_stack.len() {
                            fixed_stack[sp] = child;
                            sp += 1;
                        } else {
                            overflow.push(child);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn node_overlaps_aabb(&self, idx: usize, query: &Aabb) -> bool {
        if !aabb_overlaps(&self.bvh.nodes[idx].bounds, query) {
            return false;
        }
        if let Some(slab) = self.slabs[idx]
            && !slab.intersects_aabb(query)
        {
            return false;
        }
        true
    }

    #[inline]
    fn test_node_ray(
        &self,
        idx: usize,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        segment_end: Option<Point3>,
        stats: &mut SlabTraversalStats,
    ) -> Option<f64> {
        let (t_enter, t_exit) =
            ray_aabb_interval(&self.bvh.nodes[idx].bounds, origin, dir, t_min, t_max)?;
        if let Some(slab) = self.slabs[idx] {
            if let Some(end_pt) = segment_end
                && !slab.intersects_segment(origin, end_pt)
            {
                stats.slab_culls += 1;
                return None;
            }
            let Some((s_enter, _s_exit)) = slab.intersect_ray_interval(origin, dir, t_enter, t_exit)
            else {
                stats.slab_culls += 1;
                return None;
            };
            return Some(s_enter);
        }
        Some(t_enter)
    }

    pub(crate) fn raycast_woop_internal(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_max: f64,
        strict_min: bool,
        face_mode: FrontFaceMode,
    ) -> (Option<BvhHit>, SlabTraversalStats) {
        let mut stats = SlabTraversalStats::default();
        if self.bvh.nodes.is_empty()
            || t_max.is_nan()
            || t_max < 0.0
            || !origin.x.is_finite()
            || !origin.y.is_finite()
            || !origin.z.is_finite()
            || !dir.x.is_finite()
            || !dir.y.is_finite()
            || !dir.z.is_finite()
        {
            return (None, stats);
        }
        let seg_end = if t_max == 1.0 {
            Some(origin.offset(dir))
        } else {
            None
        };
        stats.base.node_visits += 1;
        let Some(root_enter) =
            self.test_node_ray(0, origin, dir, 0.0, t_max, seg_end, &mut stats)
        else {
            return (None, stats);
        };

        let mut best: Option<BvhHit> = None;
        let mut best_t = t_max;
        let mut fixed_stack = [(0u32, root_enter); 64];
        let mut sp = 1usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let (ni, node_t_enter) = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                fixed_stack[sp]
            };
            if node_t_enter > best_t {
                stats.base.early_t_culls += 1;
                continue;
            }
            let node = &self.bvh.nodes[ni as usize];
            if node.leaf_count > 0 {
                stats.base.leaf_visits += 1;
                let end = node.a + node.leaf_count;
                for i in node.a..end {
                    let tri_idx = self.bvh.order[i as usize];
                    let [a, b, c] = soup.tri(tri_idx as usize);
                    stats.base.tri_tests += 1;
                    if face_mode == FrontFaceMode::FrontFacingOnly
                        && !triangle_front_facing(a, b, c, dir)
                    {
                        continue;
                    }
                    if let Some(hit_t) = ray_triangle_watertight(origin, dir, a, b, c) {
                        if strict_min && !(hit_t > 0.0) {
                            continue;
                        }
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
                stats.base.node_visits += 2;
                let hit_l = self.test_node_ray(
                    left_idx as usize,
                    origin,
                    dir,
                    0.0,
                    best_t,
                    seg_end,
                    &mut stats,
                );
                let hit_r = self.test_node_ray(
                    right_idx as usize,
                    origin,
                    dir,
                    0.0,
                    best_t,
                    seg_end,
                    &mut stats,
                );
                push_ordered_children(
                    left_idx,
                    hit_l,
                    right_idx,
                    hit_r,
                    &mut fixed_stack,
                    &mut sp,
                    &mut overflow,
                );
            }
        }
        (best, stats)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raycast_exact_internal(
        &self,
        soup: &Soup,
        origin: Point3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        strict_min: bool,
        segment_end: Option<Point3>,
        face_mode: FrontFaceMode,
    ) -> (Option<ExactBvhHit>, SlabTraversalStats) {
        let mut stats = SlabTraversalStats::default();
        if self.bvh.nodes.is_empty()
            || t_min.is_nan()
            || t_max.is_nan()
            || t_min > t_max
            || !origin.x.is_finite()
            || !origin.y.is_finite()
            || !origin.z.is_finite()
            || !dir.x.is_finite()
            || !dir.y.is_finite()
            || !dir.z.is_finite()
        {
            return (None, stats);
        }

        stats.base.node_visits += 1;
        let Some(root_enter) =
            self.test_node_ray(0, origin, dir, t_min, t_max, segment_end, &mut stats)
        else {
            return (None, stats);
        };

        let mut best: Option<ExactBvhHit> = None;
        let mut best_t = t_max;
        let mut fixed_stack = [(0u32, root_enter); 64];
        let mut sp = 1usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();

        while sp > 0 || !overflow.is_empty() {
            let (ni, node_t_enter) = if let Some(top) = overflow.pop() {
                top
            } else {
                sp -= 1;
                fixed_stack[sp]
            };
            if node_t_enter > best_t {
                stats.base.early_t_culls += 1;
                continue;
            }
            let node = &self.bvh.nodes[ni as usize];
            if node.leaf_count > 0 {
                stats.base.leaf_visits += 1;
                let end = node.a + node.leaf_count;
                for i in node.a..end {
                    let tri_idx = self.bvh.order[i as usize];
                    let [a, b, c] = soup.tri(tri_idx as usize);
                    stats.base.tri_tests += 1;
                    let hit = if strict_min {
                        ray_triangle_exact_volume_strict_min(origin, dir, a, b, c, t_min, best_t)
                    } else {
                        ray_triangle_exact_volume_classified(origin, dir, a, b, c, t_min, best_t)
                    };
                    if let Some(hit) = hit {
                        if face_mode == FrontFaceMode::FrontFacingOnly && hit.orientation_sign >= 0
                        {
                            continue;
                        }
                        let accept = match best {
                            None => true,
                            Some(prev) => {
                                hit.t < prev.t || (hit.t == prev.t && tri_idx < prev.tri_index)
                            }
                        };
                        if accept {
                            best = Some(ExactBvhHit {
                                t: hit.t,
                                tri_index: tri_idx,
                                kind: hit.kind,
                                orientation_sign: hit.orientation_sign,
                            });
                            best_t = hit.t;
                        }
                    }
                }
            } else {
                let left_idx = node.a;
                let right_idx = node.b;
                stats.base.node_visits += 2;
                let hit_l = self.test_node_ray(
                    left_idx as usize,
                    origin,
                    dir,
                    t_min,
                    best_t,
                    segment_end,
                    &mut stats,
                );
                let hit_r = self.test_node_ray(
                    right_idx as usize,
                    origin,
                    dir,
                    t_min,
                    best_t,
                    segment_end,
                    &mut stats,
                );
                push_ordered_children(
                    left_idx,
                    hit_l,
                    right_idx,
                    hit_r,
                    &mut fixed_stack,
                    &mut sp,
                    &mut overflow,
                );
            }
        }
        (best, stats)
    }
}

#[inline]
fn push_ordered_children(
    left_idx: u32,
    hit_l: Option<f64>,
    right_idx: u32,
    hit_r: Option<f64>,
    fixed_stack: &mut [(u32, f64); 64],
    sp: &mut usize,
    overflow: &mut Vec<(u32, f64)>,
) {
    let mut push = |item: (u32, f64)| {
        if *sp < fixed_stack.len() {
            fixed_stack[*sp] = item;
            *sp += 1;
        } else {
            overflow.push(item);
        }
    };
    match (hit_l, hit_r) {
        (Some(tl), Some(tr)) => {
            if tl <= tr {
                push((right_idx, tr));
                push((left_idx, tl));
            } else {
                push((left_idx, tl));
                push((right_idx, tr));
            }
        }
        (Some(tl), None) => push((left_idx, tl)),
        (None, Some(tr)) => push((right_idx, tr)),
        (None, None) => {}
    }
}

/// Iterative post-order bottom-up slab builder and propagator over `bvh.nodes`.
fn compute_slabs_bottom_up(
    bvh: &Bvh,
    soup: &Soup,
    cx: &Cx<'_>,
) -> Result<Vec<Option<OrientedSlab>>, SlabBvhError> {
    let n_nodes = bvh.nodes.len();
    let mut slabs: Vec<Option<OrientedSlab>> = vec![None; n_nodes];
    if n_nodes == 0 {
        return Ok(slabs);
    }

    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n_nodes.min(128));
    stack.push((0, false));
    let mut visited = 0usize;

    while let Some((u, expanded)) = stack.pop() {
        if (visited & 63) == 0 && cx.checkpoint().is_err() {
            return Err(SlabBvhError::Cancelled);
        }
        visited += 1;
        let node = &bvh.nodes[u];
        if node.leaf_count > 0 {
            let start = node.a as usize;
            let end = start + node.leaf_count as usize;
            slabs[u] = OrientedSlab::from_leaf_triangles(
                soup,
                &bvh.order[start..end],
                &node.bounds,
            );
            continue;
        }
        if expanded {
            let l_idx = node.a as usize;
            let r_idx = node.b as usize;
            if let (Some(sl), Some(sr)) = (slabs[l_idx], slabs[r_idx]) {
                slabs[u] = sl.try_merge(&sr, &bvh.nodes[r_idx].bounds, &node.bounds);
            }
        } else {
            stack.push((u, true));
            stack.push((node.b as usize, false));
            stack.push((node.a as usize, false));
        }
    }

    Ok(slabs)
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
