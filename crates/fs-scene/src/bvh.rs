//! Spatial BVH acceleration for [`StaticScene`](crate::StaticScene).
//!
//! Combines:
//! - Shifted single-pass covariance frame alignment (matching MuJoCo 4.1.1
//!   `makeSAPFrame`, eliminating catastrophic cancellation far from the origin
//!   and tightening diagonal corridors);
//! - Tightened sphere-intersect-OBB bounds with relative ULP slack
//!   `1e-12 * (1 + max(|lo|, |hi|))` so flush zero-margin contacts never suffer
//!   false pruning;
//! - Separate unbounded-body bypass list for `HalfSpace` and `Plane` geoms so
//!   infinite floors never bloat finite subtrees;
//! - `O(log N)` AVL-balanced dynamic SAH insertion on incremental `push()` plus
//!   top-down 12-bin SAH covariance-aligned [`SceneBvh::build_covariance_aligned`]
//!   for `rebuild_index()` and [`IndexedScene`];
//! - Zero-allocation fixed-stack traversal on `&self` (no `RefCell`).

#![forbid(unsafe_code)]

use fs_query::primitives::ColliderShape;

use crate::{PreparedBody, SceneBody, SceneEntry, ScenePenetration};

/// Relative ULP rounding slack applied to `SceneBvh` bounding boxes.
pub const SCENE_AAMM_EPS: f64 = 1.0e-12;

/// Minimum covariance norm for eigenvector extraction.
const MIN_VAL: f64 = 1.0e-15;

/// Off-diagonal ratio below which the covariance frame stays world-aligned.
const OFF_DIAG_RATIO: f64 = 0.1;

/// Number of SAH histogram bins evaluated per axis during top-down rebuilds.
const SAH_BINS: usize = 12;

/// Fixed DFS stack capacity for zero-allocation traversal on `&self`.
const INLINE_STACK_CAP: usize = 128;

/// Depth threshold where top-down SAH switches to strict median splits so tree
/// height stays far below [`INLINE_STACK_CAP`] even on exponential spacing.
const SAH_MEDIAN_FALLBACK_DEPTH: usize = 56;

/// Relative ULP slack `SCENE_AAMM_EPS * (1 + max(|lo|, |hi|))`.
#[inline]
#[must_use]
fn slack(lo: f64, hi: f64) -> f64 {
    SCENE_AAMM_EPS * (1.0 + lo.abs().max(hi.abs()))
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn mul_sym3_vec(s: &[f64; 6], v: [f64; 3]) -> [f64; 3] {
    [
        s[0] * v[0] + s[1] * v[1] + s[2] * v[2],
        s[1] * v[0] + s[3] * v[1] + s[4] * v[2],
        s[2] * v[0] + s[4] * v[1] + s[5] * v[2],
    ]
}

#[inline]
fn normalize_min(v: [f64; 3], min_norm: f64) -> Option<[f64; 3]> {
    if !(v[0].is_finite() && v[1].is_finite() && v[2].is_finite()) {
        return None;
    }
    let m = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if !(m > 0.0) {
        return None;
    }
    let s = [v[0] / m, v[1] / m, v[2] / m];
    let len = m * dot3(s, s).sqrt();
    if !(len >= min_norm) || !len.is_finite() {
        return None;
    }
    let inv = 1.0 / len;
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn half_surface_area(min: [f64; 3], max: [f64; 3]) -> f64 {
    let dx = (max[0] - min[0]).max(0.0);
    let dy = (max[1] - min[1]).max(0.0);
    let dz = (max[2] - min[2]).max(0.0);
    dx * dy + dy * dz + dz * dx
}

#[inline]
fn union_aabb(
    a_min: [f64; 3],
    a_max: [f64; 3],
    b_min: [f64; 3],
    b_max: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    (
        [
            a_min[0].min(b_min[0]),
            a_min[1].min(b_min[1]),
            a_min[2].min(b_min[2]),
        ],
        [
            a_max[0].max(b_max[0]),
            a_max[1].max(b_max[1]),
            a_max[2].max(b_max[2]),
        ],
    )
}

#[inline]
fn is_finite3(p: [f64; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

/// Deterministic penetration tie-breaker matching the exact declaration-order
/// outer loop + collider-order inner loop of [`StaticScene::deepest_sphere_penetration`](crate::StaticScene::deepest_sphere_penetration).
///
/// Greater `excess` wins; on bitwise-equal positive `excess`, smaller
/// `(body_index, collider_index)` wins regardless of BVH visitation order.
#[inline]
#[must_use]
pub(crate) fn is_better_penetration(
    current: Option<ScenePenetration>,
    excess: f64,
    body_index: usize,
    collider_index: usize,
) -> bool {
    match current {
        None => true,
        Some(c) => {
            excess > c.excess_m
                || (excess.to_bits() == c.excess_m.to_bits()
                    && (body_index, collider_index) < (c.body_index, c.collider_index))
        }
    }
}

/// Orthonormal shifted projection frame used by [`SceneBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneFrame {
    /// Right-handed orthonormal basis rows `[e0, e1, e2]`.
    pub rows: [[f64; 3]; 3],
    /// Shift origin `p0` subtracted before projection for far-from-origin accuracy.
    pub origin: [f64; 3],
    /// True when `rows` is the world identity matrix.
    pub axis_aligned: bool,
}

impl SceneFrame {
    /// World identity frame anchored at the origin.
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        origin: [0.0; 3],
        axis_aligned: true,
    };

    /// World identity frame shifted to `origin`.
    #[inline]
    #[must_use]
    pub const fn identity_shifted(origin: [f64; 3]) -> Self {
        Self {
            rows: Self::IDENTITY.rows,
            origin,
            axis_aligned: true,
        }
    }

    /// Build a covariance-aligned shifted frame over the bounded entries of a scene.
    #[must_use]
    pub fn from_entries(entries: &[SceneEntry]) -> Self {
        let mut p0 = [0.0; 3];
        let mut sum = [0.0; 3];
        let mut s = [0.0; 6];
        let mut count = 0usize;

        for entry in entries {
            let Some(p) = entry.body.center_m() else {
                continue;
            };
            if count == 0 {
                p0 = p;
            } else {
                let dx = p[0] - p0[0];
                let dy = p[1] - p0[1];
                let dz = p[2] - p0[2];
                sum[0] += dx;
                sum[1] += dy;
                sum[2] += dz;
                s[0] += dx * dx;
                s[1] += dx * dy;
                s[2] += dx * dz;
                s[3] += dy * dy;
                s[4] += dy * dz;
                s[5] += dz * dz;
            }
            count += 1;
        }

        if count == 0 {
            return Self::IDENTITY;
        }
        let inv = 1.0 / (count as f64);
        let mx = sum[0] * inv;
        let my = sum[1] * inv;
        let mz = sum[2] * inv;
        let mut c = [
            (s[0] - sum[0] * mx).max(0.0),
            s[1] - sum[0] * my,
            s[2] - sum[0] * mz,
            (s[3] - sum[1] * my).max(0.0),
            s[4] - sum[1] * mz,
            (s[5] - sum[2] * mz).max(0.0),
        ];
        let dmax = c[0].max(c[3]).max(c[5]);
        let off = c[1].abs().max(c[2].abs()).max(c[4].abs());
        let best_axis = if c[0] >= c[3] && c[0] >= c[5] {
            0
        } else if c[3] >= c[5] {
            1
        } else {
            2
        };
        if !dmax.is_finite() || !off.is_finite() || dmax <= MIN_VAL || off <= OFF_DIAG_RATIO * dmax
        {
            return Self::identity_shifted(p0);
        }
        let trace = c[0] + c[3] + c[5];
        if !trace.is_finite() || trace <= MIN_VAL {
            return Self::identity_shifted(p0);
        }
        let inv_trace = 1.0 / trace;
        for entry in &mut c {
            *entry *= inv_trace;
        }
        let mut e0 = match best_axis {
            0 => [c[0], c[1], c[2]],
            1 => [c[1], c[3], c[4]],
            _ => [c[2], c[4], c[5]],
        };
        for _ in 0..3 {
            e0 = mul_sym3_vec(&c, e0);
        }
        let Some(e0) = normalize_min(e0, MIN_VAL) else {
            return Self::identity_shifted(p0);
        };
        let ce0 = mul_sym3_vec(&c, e0);
        let lam0 = dot3(e0, ce0);
        let d_mat = [
            c[0] - lam0 * e0[0] * e0[0],
            c[1] - lam0 * e0[0] * e0[1],
            c[2] - lam0 * e0[0] * e0[2],
            c[3] - lam0 * e0[1] * e0[1],
            c[4] - lam0 * e0[1] * e0[2],
            c[5] - lam0 * e0[2] * e0[2],
        ];
        let ax = e0[0].abs();
        let ay = e0[1].abs();
        let az = e0[2].abs();
        let min_axis = if ax <= ay && ax <= az {
            0
        } else if ay <= az {
            1
        } else {
            2
        };
        let mut u = [0.0; 3];
        u[min_axis] = 1.0;
        let proj = e0[min_axis];
        u[0] -= proj * e0[0];
        u[1] -= proj * e0[1];
        u[2] -= proj * e0[2];
        let Some(u) = normalize_min(u, MIN_VAL) else {
            return Self::identity_shifted(p0);
        };
        let mut e1 = u;
        for _ in 0..2 {
            e1 = mul_sym3_vec(&d_mat, e1);
        }
        let overlap = dot3(e1, e0);
        e1[0] -= overlap * e0[0];
        e1[1] -= overlap * e0[1];
        e1[2] -= overlap * e0[2];
        let e1 = normalize_min(e1, 1.0e-6).unwrap_or(u);
        let Some(e2) = normalize_min(cross3(e0, e1), MIN_VAL) else {
            return Self::identity_shifted(p0);
        };
        Self {
            rows: [e0, e1, e2],
            origin: p0,
            axis_aligned: false,
        }
    }

    /// Project a world point into this shifted frame.
    #[inline]
    #[must_use]
    pub fn project_point(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
        if self.axis_aligned {
            d
        } else {
            [
                dot3(self.rows[0], d),
                dot3(self.rows[1], d),
                dot3(self.rows[2], d),
            ]
        }
    }

    /// Project a world direction vector into this frame.
    #[inline]
    #[must_use]
    pub fn project_vec(&self, v: [f64; 3]) -> [f64; 3] {
        if self.axis_aligned {
            v
        } else {
            [
                dot3(self.rows[0], v),
                dot3(self.rows[1], v),
                dot3(self.rows[2], v),
            ]
        }
    }
}

/// Compute tightened (sphere ∩ projected OBB + ULP slack) bounds for a bounded
/// [`SceneBody`] in `frame`, or `None` for unbounded half-spaces and planes.
#[must_use]
pub fn body_bounds_in_frame(body: &SceneBody, frame: &SceneFrame) -> Option<([f64; 3], [f64; 3])> {
    let (shape, pose) = match *body {
        SceneBody::HalfSpace { .. }
        | SceneBody::Primitive {
            shape: ColliderShape::Plane,
            ..
        } => return None,
        SceneBody::Box { .. } | SceneBody::Primitive { .. } => body.collider(),
    };

    let r_bound = shape.bounding_radius()?;
    let size = match shape {
        ColliderShape::Plane => return None,
        ColliderShape::Sphere { radius } => [radius, radius, radius],
        ColliderShape::Capsule {
            radius,
            half_length,
        } => [radius, radius, radius + half_length],
        ColliderShape::Ellipsoid { radii } => radii,
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => [radius, radius, half_length],
        ColliderShape::Box { half_extents } => half_extents,
    };

    let cen = frame.project_point(pose.position);
    let (mut lo, mut hi) = if size[0] >= r_bound && size[1] >= r_bound && size[2] >= r_bound {
        (
            [cen[0] - r_bound, cen[1] - r_bound, cen[2] - r_bound],
            [cen[0] + r_bound, cen[1] + r_bound, cen[2] + r_bound],
        )
    } else {
        let rot = pose.rotation;
        let m0 = frame.project_vec([rot[0][0], rot[1][0], rot[2][0]]);
        let m1 = frame.project_vec([rot[0][1], rot[1][1], rot[2][1]]);
        let m2 = frame.project_vec([rot[0][2], rot[1][2], rot[2][2]]);
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for j in 0..3 {
            let half_obb = m0[j].abs() * size[0] + m1[j].abs() * size[1] + m2[j].abs() * size[2];
            let half = r_bound.min(half_obb);
            lo[j] = cen[j] - half;
            hi[j] = cen[j] + half;
        }
        (lo, hi)
    };

    for j in 0..3 {
        let tol = slack(lo[j], hi[j]);
        lo[j] -= tol;
        hi[j] += tol;
    }
    Some((lo, hi))
}

/// One node of a [`SceneBvh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneBvhNode {
    /// Lower corner of the node's box in the owning [`SceneFrame`].
    pub min: [f64; 3],
    /// Upper corner of the node's box in the owning [`SceneFrame`].
    pub max: [f64; 3],
    /// Minimum `skin_m` across all descendant entries (enables conservative
    /// penetration-only radius tightening without false negatives).
    pub min_skin_m: f64,
    /// Parent node index, or [`Self::NONE`] at the root.
    pub parent: u32,
    /// Left child index, or [`Self::NONE`] for a leaf.
    pub left: u32,
    /// Right child index, or [`Self::NONE`] for a leaf.
    pub right: u32,
    /// Subtree height (`0` for leaves).
    pub height: i32,
    /// Declaration-order body index in `StaticScene` when leaf, else [`Self::NONE`].
    pub body_index: u32,
}

impl SceneBvhNode {
    /// Sentinel value for absent parent/child or internal-node `body_index`.
    pub const NONE: u32 = u32::MAX;

    /// Returns `true` iff this node is a leaf.
    #[inline]
    #[must_use]
    pub const fn is_leaf(&self) -> bool {
        self.left == Self::NONE
    }
}

/// Binary BVH indexing a [`StaticScene`](crate::StaticScene)'s bounded bodies,
/// paired with a separate bypass list for unbounded half-spaces and planes.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneBvh {
    nodes: Vec<SceneBvhNode>,
    unbounded: Vec<usize>,
    root: u32,
    leaf_count: usize,
    frame: SceneFrame,
}

impl Default for SceneBvh {
    fn default() -> Self {
        Self::empty()
    }
}

#[derive(Clone, Copy)]
struct BuildItem {
    body_index: u32,
    min: [f64; 3],
    max: [f64; 3],
    center: [f64; 3],
    skin_m: f64,
}

impl SceneBvh {
    /// Empty BVH (`const fn` so `StaticScene::new()` remains `const fn`).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            unbounded: Vec::new(),
            root: SceneBvhNode::NONE,
            leaf_count: 0,
            frame: SceneFrame::IDENTITY,
        }
    }

    /// Build a top-down SAH BVH in a covariance-aligned shifted frame over `entries`.
    #[must_use]
    pub fn build_covariance_aligned(entries: &[SceneEntry]) -> Self {
        let frame = SceneFrame::from_entries(entries);
        let mut items = Vec::with_capacity(entries.len());
        let mut unbounded = Vec::new();

        for (idx, entry) in entries.iter().enumerate() {
            if let Some((min, max)) = body_bounds_in_frame(&entry.body, &frame) {
                items.push(BuildItem {
                    body_index: idx as u32,
                    min,
                    max,
                    center: [
                        0.5 * (min[0] + max[0]),
                        0.5 * (min[1] + max[1]),
                        0.5 * (min[2] + max[2]),
                    ],
                    skin_m: entry.skin_m,
                });
            } else {
                unbounded.push(idx);
            }
        }

        let leaf_count = items.len();
        if leaf_count == 0 {
            return Self {
                nodes: Vec::new(),
                unbounded,
                root: SceneBvhNode::NONE,
                leaf_count: 0,
                frame,
            };
        }

        let mut nodes = Vec::with_capacity(2 * leaf_count - 1);
        let root = build_sah_recursive(&mut items, SceneBvhNode::NONE, 0, &mut nodes);
        Self {
            nodes,
            unbounded,
            root,
            leaf_count,
            frame,
        }
    }

    /// Incrementally insert one admitted entry in `O(log N)` using SAH sibling
    /// selection and AVL height rotations.
    pub fn insert(&mut self, body_index: usize, entry: &SceneEntry) {
        if self.leaf_count == 0
            && self.frame.axis_aligned
            && self.frame.origin == [0.0; 3]
            && let Some(c) = entry.body.center_m()
        {
            // Anchor shifted frame at the first bounded body so far-from-origin
            // scenes avoid large-coordinate precision loss even before rebuild_index().
            self.frame.origin = c;
        }
        let Some((min, max)) = body_bounds_in_frame(&entry.body, &self.frame) else {
            self.unbounded.push(body_index);
            return;
        };

        let leaf_idx = self.nodes.len() as u32;
        self.nodes.push(SceneBvhNode {
            min,
            max,
            min_skin_m: entry.skin_m,
            parent: SceneBvhNode::NONE,
            left: SceneBvhNode::NONE,
            right: SceneBvhNode::NONE,
            height: 0,
            body_index: body_index as u32,
        });
        self.leaf_count += 1;

        if self.root == SceneBvhNode::NONE {
            self.root = leaf_idx;
            return;
        }

        // Greedy SAH descent to pick the best sibling for the new leaf.
        let mut sibling = self.root;
        while !self.nodes[sibling as usize].is_leaf() {
            let s_node = self.nodes[sibling as usize];
            let area = half_surface_area(s_node.min, s_node.max);
            let (u_min, u_max) = union_aabb(s_node.min, s_node.max, min, max);
            let combined_area = half_surface_area(u_min, u_max);
            let cost_here = 2.0 * combined_area;
            let inheritance_cost = 2.0 * (combined_area - area);

            let left = s_node.left;
            let right = s_node.right;
            let cost_left =
                child_insert_cost(&self.nodes[left as usize], min, max, inheritance_cost);
            let cost_right =
                child_insert_cost(&self.nodes[right as usize], min, max, inheritance_cost);

            if cost_here < cost_left && cost_here < cost_right {
                break;
            }
            sibling = if cost_left <= cost_right { left } else { right };
        }

        // Splice a new internal parent above `sibling` and `leaf_idx`.
        let old_parent = self.nodes[sibling as usize].parent;
        let (p_min, p_max) = union_aabb(
            self.nodes[sibling as usize].min,
            self.nodes[sibling as usize].max,
            min,
            max,
        );
        let p_skin = self.nodes[sibling as usize].min_skin_m.min(entry.skin_m);
        let p_height = self.nodes[sibling as usize].height + 1;
        let new_parent = self.nodes.len() as u32;
        self.nodes.push(SceneBvhNode {
            min: p_min,
            max: p_max,
            min_skin_m: p_skin,
            parent: old_parent,
            left: sibling,
            right: leaf_idx,
            height: p_height,
            body_index: SceneBvhNode::NONE,
        });

        self.nodes[sibling as usize].parent = new_parent;
        self.nodes[leaf_idx as usize].parent = new_parent;
        if old_parent == SceneBvhNode::NONE {
            self.root = new_parent;
        } else if self.nodes[old_parent as usize].left == sibling {
            self.nodes[old_parent as usize].left = new_parent;
        } else {
            self.nodes[old_parent as usize].right = new_parent;
        }

        // Walk back to the root, refitting bounds and applying AVL rotations.
        let mut cursor = new_parent;
        while cursor != SceneBvhNode::NONE {
            self.refit_internal(cursor);
            cursor = self.balance(cursor);
            cursor = self.nodes[cursor as usize].parent;
        }
    }

    #[inline]
    fn refit_internal(&mut self, idx: u32) {
        let left = self.nodes[idx as usize].left as usize;
        let right = self.nodes[idx as usize].right as usize;
        let (min, max) = union_aabb(
            self.nodes[left].min,
            self.nodes[left].max,
            self.nodes[right].min,
            self.nodes[right].max,
        );
        let min_skin_m = self.nodes[left]
            .min_skin_m
            .min(self.nodes[right].min_skin_m);
        let height = 1 + self.nodes[left].height.max(self.nodes[right].height);
        let node = &mut self.nodes[idx as usize];
        node.min = min;
        node.max = max;
        node.min_skin_m = min_skin_m;
        node.height = height;
    }

    /// Single AVL tree rotation (Box2D `b2DynamicTree::Balance`) keeping height
    /// bounded by `1.44 * log2(N)` even under sorted sequential insertion.
    fn balance(&mut self, a: u32) -> u32 {
        let a_node = self.nodes[a as usize];
        if a_node.is_leaf() || a_node.height < 2 {
            return a;
        }
        let b = a_node.left;
        let c = a_node.right;
        let balance = self.nodes[c as usize].height - self.nodes[b as usize].height;

        if balance > 1 {
            // Rotate `c` up.
            let f = self.nodes[c as usize].left;
            let g = self.nodes[c as usize].right;
            let old_parent = self.nodes[a as usize].parent;

            self.nodes[c as usize].left = a;
            self.nodes[c as usize].parent = old_parent;
            self.nodes[a as usize].parent = c;
            if old_parent == SceneBvhNode::NONE {
                self.root = c;
            } else if self.nodes[old_parent as usize].left == a {
                self.nodes[old_parent as usize].left = c;
            } else {
                self.nodes[old_parent as usize].right = c;
            }

            if self.nodes[f as usize].height > self.nodes[g as usize].height {
                self.nodes[c as usize].right = f;
                self.nodes[a as usize].right = g;
                self.nodes[g as usize].parent = a;
            } else {
                self.nodes[c as usize].right = g;
                self.nodes[a as usize].right = f;
                self.nodes[f as usize].parent = a;
            }
            self.refit_internal(a);
            self.refit_internal(c);
            return c;
        }

        if balance < -1 {
            // Rotate `b` up.
            let d = self.nodes[b as usize].left;
            let e = self.nodes[b as usize].right;
            let old_parent = self.nodes[a as usize].parent;

            self.nodes[b as usize].left = a;
            self.nodes[b as usize].parent = old_parent;
            self.nodes[a as usize].parent = b;
            if old_parent == SceneBvhNode::NONE {
                self.root = b;
            } else if self.nodes[old_parent as usize].left == a {
                self.nodes[old_parent as usize].left = b;
            } else {
                self.nodes[old_parent as usize].right = b;
            }

            if self.nodes[d as usize].height > self.nodes[e as usize].height {
                self.nodes[b as usize].right = d;
                self.nodes[a as usize].left = e;
                self.nodes[e as usize].parent = a;
            } else {
                self.nodes[b as usize].right = e;
                self.nodes[a as usize].left = d;
                self.nodes[d as usize].parent = a;
            }
            self.refit_internal(a);
            self.refit_internal(b);
            return b;
        }

        a
    }

    /// Visit every body index whose tightened box could overlap the sphere
    /// `(center_m, radius_m)`, plus every unbounded half-space / plane body.
    ///
    /// When `use_skin_slack` is `true`, each node reduces the query radius to
    /// `(radius_m - node.min_skin_m).max(0.0)` so only potential skin breaches
    /// (`depth > skin_m`) are visited. Zero heap allocations.
    pub fn visit_sphere(
        &self,
        center_m: [f64; 3],
        radius_m: f64,
        use_skin_slack: bool,
        mut visit: impl FnMut(usize),
    ) {
        for &idx in &self.unbounded {
            visit(idx);
        }
        if self.root == SceneBvhNode::NONE {
            return;
        }
        // Fail closed on non-finite queries to preserve brute-force semantics.
        if !is_finite3(center_m) || !radius_m.is_finite() {
            for node in &self.nodes {
                if node.is_leaf() {
                    visit(node.body_index as usize);
                }
            }
            return;
        }

        let p = self.frame.project_point(center_m);
        let p_abs = p[0].abs().max(p[1].abs()).max(p[2].abs());
        let mut stack = [0u32; INLINE_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let idx = stack[sp];
            let node = &self.nodes[idx as usize];
            if !sphere_overlaps_node(p, p_abs, radius_m, node, use_skin_slack) {
                continue;
            }
            if node.is_leaf() {
                visit(node.body_index as usize);
            } else if sp + 2 <= INLINE_STACK_CAP {
                stack[sp] = node.right;
                stack[sp + 1] = node.left;
                sp += 2;
            } else {
                self.visit_sphere_recursive(
                    node.left,
                    p,
                    p_abs,
                    radius_m,
                    use_skin_slack,
                    &mut visit,
                );
                self.visit_sphere_recursive(
                    node.right,
                    p,
                    p_abs,
                    radius_m,
                    use_skin_slack,
                    &mut visit,
                );
            }
        }
    }

    fn visit_sphere_recursive(
        &self,
        idx: u32,
        p: [f64; 3],
        p_abs: f64,
        radius_m: f64,
        use_skin_slack: bool,
        visit: &mut impl FnMut(usize),
    ) {
        let node = &self.nodes[idx as usize];
        if !sphere_overlaps_node(p, p_abs, radius_m, node, use_skin_slack) {
            return;
        }
        if node.is_leaf() {
            visit(node.body_index as usize);
        } else {
            self.visit_sphere_recursive(node.left, p, p_abs, radius_m, use_skin_slack, visit);
            self.visit_sphere_recursive(node.right, p, p_abs, radius_m, use_skin_slack, visit);
        }
    }

    /// Visit every body index overlapping the closed world AABB `[min_m, max_m]`,
    /// plus every unbounded half-space / plane body. Zero heap allocations.
    pub fn visit_aabb(&self, min_m: [f64; 3], max_m: [f64; 3], mut visit: impl FnMut(usize)) {
        if min_m[0] > max_m[0] || min_m[1] > max_m[1] || min_m[2] > max_m[2] {
            return;
        }
        for &idx in &self.unbounded {
            visit(idx);
        }
        if self.root == SceneBvhNode::NONE {
            return;
        }
        if !is_finite3(min_m) || !is_finite3(max_m) {
            for node in &self.nodes {
                if node.is_leaf() {
                    visit(node.body_index as usize);
                }
            }
            return;
        }

        let center = [
            0.5 * (min_m[0] + max_m[0]),
            0.5 * (min_m[1] + max_m[1]),
            0.5 * (min_m[2] + max_m[2]),
        ];
        let half = [
            (0.5 * (max_m[0] - min_m[0])).max(0.0),
            (0.5 * (max_m[1] - min_m[1])).max(0.0),
            (0.5 * (max_m[2] - min_m[2])).max(0.0),
        ];
        let fc = self.frame.project_point(center);
        let mut q_min = [0.0; 3];
        let mut q_max = [0.0; 3];
        for j in 0..3 {
            let fh = if self.frame.axis_aligned {
                half[j]
            } else {
                let row = self.frame.rows[j];
                row[0].abs() * half[0] + row[1].abs() * half[1] + row[2].abs() * half[2]
            };
            let lo = fc[j] - fh;
            let hi = fc[j] + fh;
            let tol = slack(lo, hi);
            q_min[j] = lo - tol;
            q_max[j] = hi + tol;
        }

        let mut stack = [0u32; INLINE_STACK_CAP];
        let mut sp = 1usize;
        stack[0] = self.root;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !aabb_overlaps_node(q_min, q_max, node) {
                continue;
            }
            if node.is_leaf() {
                visit(node.body_index as usize);
            } else if sp + 2 <= INLINE_STACK_CAP {
                stack[sp] = node.right;
                stack[sp + 1] = node.left;
                sp += 2;
            } else {
                self.visit_aabb_recursive(node.left, q_min, q_max, &mut visit);
                self.visit_aabb_recursive(node.right, q_min, q_max, &mut visit);
            }
        }
    }

    fn visit_aabb_recursive(
        &self,
        idx: u32,
        q_min: [f64; 3],
        q_max: [f64; 3],
        visit: &mut impl FnMut(usize),
    ) {
        let node = &self.nodes[idx as usize];
        if !aabb_overlaps_node(q_min, q_max, node) {
            return;
        }
        if node.is_leaf() {
            visit(node.body_index as usize);
        } else {
            self.visit_aabb_recursive(node.left, q_min, q_max, visit);
            self.visit_aabb_recursive(node.right, q_min, q_max, visit);
        }
    }

    /// Flat array of BVH nodes.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[SceneBvhNode] {
        &self.nodes
    }

    /// Declaration-order indices of unbounded bodies (`HalfSpace` / `Plane`).
    #[inline]
    #[must_use]
    pub fn unbounded(&self) -> &[usize] {
        &self.unbounded
    }

    /// Number of bounded leaf bodies stored in the tree.
    #[inline]
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.leaf_count
    }

    /// Height of the bounded tree (`0` when empty or single leaf).
    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        if self.root == SceneBvhNode::NONE {
            0
        } else {
            self.nodes[self.root as usize].height.max(0) as usize
        }
    }

    /// Active projection frame of this BVH.
    #[inline]
    #[must_use]
    pub const fn frame(&self) -> &SceneFrame {
        &self.frame
    }

    /// True if neither bounded nor unbounded bodies are indexed.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.leaf_count == 0 && self.unbounded.is_empty()
    }

    /// Verify parent/child linkage, AABB containment, `min_skin_m`, heights,
    /// and reachable leaf count (intended for verification & tests).
    pub fn verify_invariants(&self) -> Result<(), &'static str> {
        if self.root == SceneBvhNode::NONE {
            if self.leaf_count == 0 && self.nodes.is_empty() {
                return Ok(());
            }
            return Err("empty root with non-empty nodes or leaf_count");
        }
        let root_node = self
            .nodes
            .get(self.root as usize)
            .ok_or("root index out of bounds")?;
        if root_node.parent != SceneBvhNode::NONE {
            return Err("root has non-NONE parent");
        }
        let mut seen_leaves = 0usize;
        let mut stack = vec![self.root];
        let mut visited = 0usize;
        while let Some(idx) = stack.pop() {
            visited += 1;
            if visited > self.nodes.len() {
                return Err("cycle detected in SceneBvh");
            }
            let node = self
                .nodes
                .get(idx as usize)
                .ok_or("node index out of bounds")?;
            for k in 0..3 {
                if !(node.min[k] <= node.max[k]) {
                    return Err("inverted or NaN node AABB");
                }
            }
            if node.is_leaf() {
                if node.right != SceneBvhNode::NONE || node.height != 0 {
                    return Err("malformed leaf node");
                }
                seen_leaves += 1;
            } else {
                let left = self
                    .nodes
                    .get(node.left as usize)
                    .ok_or("left child out of bounds")?;
                let right = self
                    .nodes
                    .get(node.right as usize)
                    .ok_or("right child out of bounds")?;
                if left.parent != idx || right.parent != idx {
                    return Err("child parent pointer mismatch");
                }
                let expected_h = 1 + left.height.max(right.height);
                if node.height != expected_h {
                    return Err("incorrect internal node height");
                }
                if node.min_skin_m > left.min_skin_m || node.min_skin_m > right.min_skin_m {
                    return Err("min_skin_m exceeds child skin");
                }
                for k in 0..3 {
                    if node.min[k] > left.min[k]
                        || node.min[k] > right.min[k]
                        || node.max[k] < left.max[k]
                        || node.max[k] < right.max[k]
                    {
                        return Err("parent AABB fails to enclose child");
                    }
                }
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        if seen_leaves != self.leaf_count {
            return Err("reachable leaf count mismatch");
        }
        Ok(())
    }
}

#[inline]
fn child_insert_cost(
    child: &SceneBvhNode,
    leaf_min: [f64; 3],
    leaf_max: [f64; 3],
    inheritance_cost: f64,
) -> f64 {
    let (u_min, u_max) = union_aabb(child.min, child.max, leaf_min, leaf_max);
    let u_area = half_surface_area(u_min, u_max);
    if child.is_leaf() {
        u_area + inheritance_cost
    } else {
        (u_area - half_surface_area(child.min, child.max)) + inheritance_cost
    }
}

#[inline]
fn sphere_overlaps_node(
    p: [f64; 3],
    p_abs: f64,
    radius_m: f64,
    node: &SceneBvhNode,
    use_skin_slack: bool,
) -> bool {
    let r_eff = if use_skin_slack {
        (radius_m - node.min_skin_m).max(0.0)
    } else {
        radius_m.max(0.0)
    };
    let q_tol = SCENE_AAMM_EPS * (1.0 + p_abs.max(r_eff));
    let reach = r_eff + q_tol;
    let dx = p[0] - p[0].clamp(node.min[0], node.max[0]);
    let dy = p[1] - p[1].clamp(node.min[1], node.max[1]);
    let dz = p[2] - p[2].clamp(node.min[2], node.max[2]);
    if dx.abs() > reach || dy.abs() > reach || dz.abs() > reach {
        return false;
    }
    !(dx * dx + dy * dy + dz * dz > reach * reach)
}

#[inline]
fn aabb_overlaps_node(q_min: [f64; 3], q_max: [f64; 3], node: &SceneBvhNode) -> bool {
    !(node.min[0] > q_max[0]
        || q_min[0] > node.max[0]
        || node.min[1] > q_max[1]
        || q_min[1] > node.max[1]
        || node.min[2] > q_max[2]
        || q_min[2] > node.max[2])
}

fn build_sah_recursive(
    items: &mut [BuildItem],
    parent: u32,
    depth: usize,
    nodes: &mut Vec<SceneBvhNode>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    if items.len() == 1 {
        let it = items[0];
        nodes.push(SceneBvhNode {
            min: it.min,
            max: it.max,
            min_skin_m: it.skin_m,
            parent,
            left: SceneBvhNode::NONE,
            right: SceneBvhNode::NONE,
            height: 0,
            body_index: it.body_index,
        });
        return node_idx;
    }

    let mut b_min = items[0].min;
    let mut b_max = items[0].max;
    let mut c_min = items[0].center;
    let mut c_max = items[0].center;
    let mut min_skin_m = items[0].skin_m;
    for it in items.iter() {
        for k in 0..3 {
            b_min[k] = b_min[k].min(it.min[k]);
            b_max[k] = b_max[k].max(it.max[k]);
            c_min[k] = c_min[k].min(it.center[k]);
            c_max[k] = c_max[k].max(it.center[k]);
        }
        if it.skin_m < min_skin_m {
            min_skin_m = it.skin_m;
        }
    }

    nodes.push(SceneBvhNode {
        min: b_min,
        max: b_max,
        min_skin_m,
        parent,
        left: SceneBvhNode::NONE,
        right: SceneBvhNode::NONE,
        height: 0,
        body_index: SceneBvhNode::NONE,
    });

    let mid = partition_scene_items(items, c_min, c_max, depth);
    let (left_slice, right_slice) = items.split_at_mut(mid);
    let left_idx = build_sah_recursive(left_slice, node_idx, depth + 1, nodes);
    let right_idx = build_sah_recursive(right_slice, node_idx, depth + 1, nodes);
    let h = 1 + nodes[left_idx as usize]
        .height
        .max(nodes[right_idx as usize].height);
    let node = &mut nodes[node_idx as usize];
    node.left = left_idx;
    node.right = right_idx;
    node.height = h;
    node_idx
}

fn partition_scene_items(
    items: &mut [BuildItem],
    c_min: [f64; 3],
    c_max: [f64; 3],
    depth: usize,
) -> usize {
    let n = items.len();
    let ext = [
        c_max[0] - c_min[0],
        c_max[1] - c_min[1],
        c_max[2] - c_min[2],
    ];

    if n > 8 && depth < SAH_MEDIAN_FALLBACK_DEPTH {
        let mut best_cost = f64::INFINITY;
        let mut best_axis = None;
        let mut best_coord = 0.0_f64;

        for axis in 0..3 {
            let span = ext[axis];
            if !(span > 0.0) || !span.is_finite() {
                continue;
            }
            let scale = (SAH_BINS as f64) / span;
            let mut bin_cnt = [0usize; SAH_BINS];
            let mut bin_box: [Option<([f64; 3], [f64; 3])>; SAH_BINS] = [None; SAH_BINS];
            for it in items.iter() {
                let raw = ((it.center[axis] - c_min[axis]) * scale) as usize;
                let b = raw.min(SAH_BINS - 1);
                bin_cnt[b] += 1;
                bin_box[b] = Some(match bin_box[b] {
                    Some((mn, mx)) => union_aabb(mn, mx, it.min, it.max),
                    None => (it.min, it.max),
                });
            }

            let mut left_area = [0.0_f64; SAH_BINS - 1];
            let mut left_cnt = [0usize; SAH_BINS - 1];
            let mut acc_box: Option<([f64; 3], [f64; 3])> = None;
            let mut acc_cnt = 0usize;
            for i in 0..(SAH_BINS - 1) {
                acc_cnt += bin_cnt[i];
                if let Some((mn, mx)) = bin_box[i] {
                    acc_box = Some(match acc_box {
                        Some((amn, amx)) => union_aabb(amn, amx, mn, mx),
                        None => (mn, mx),
                    });
                }
                left_cnt[i] = acc_cnt;
                left_area[i] = acc_box.map_or(0.0, |(mn, mx)| half_surface_area(mn, mx));
            }

            let mut r_box: Option<([f64; 3], [f64; 3])> = None;
            let mut r_cnt = 0usize;
            for i in (1..SAH_BINS).rev() {
                r_cnt += bin_cnt[i];
                if let Some((mn, mx)) = bin_box[i] {
                    r_box = Some(match r_box {
                        Some((rmn, rmx)) => union_aabb(rmn, rmx, mn, mx),
                        None => (mn, mx),
                    });
                }
                let lc = left_cnt[i - 1];
                if lc == 0 || r_cnt == 0 {
                    continue;
                }
                let r_area = r_box.map_or(0.0, |(mn, mx)| half_surface_area(mn, mx));
                let cost = (lc as f64) * left_area[i - 1] + (r_cnt as f64) * r_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = Some(axis);
                    best_coord = c_min[axis] + (i as f64) * (span / (SAH_BINS as f64));
                }
            }
        }

        if let Some(axis) = best_axis {
            items.sort_unstable_by(|a, b| {
                a.center[axis]
                    .total_cmp(&b.center[axis])
                    .then_with(|| a.body_index.cmp(&b.body_index))
            });
            let split = items.partition_point(|it| it.center[axis] < best_coord);
            if split > 0 && split < n {
                return split;
            }
        }
    }

    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    items.sort_unstable_by(|a, b| {
        a.center[axis]
            .total_cmp(&b.center[axis])
            .then_with(|| a.body_index.cmp(&b.body_index))
    });
    n / 2
}

/// Prepared static environment pairing hoisted [`PreparedBody`] constants with
/// a covariance-aligned top-down SAH [`SceneBvh`].
#[derive(Clone, Debug, PartialEq)]
pub struct IndexedScene {
    bodies: Vec<PreparedBody>,
    bvh: SceneBvh,
}

impl IndexedScene {
    /// Build an indexed prepared snapshot from admitted scene entries.
    #[must_use]
    pub fn from_entries(entries: &[SceneEntry]) -> Self {
        let bodies = entries.iter().map(PreparedBody::new).collect();
        let bvh = SceneBvh::build_covariance_aligned(entries);
        Self { bodies, bvh }
    }

    /// Prepared bodies in declaration order.
    #[inline]
    #[must_use]
    pub fn bodies(&self) -> &[PreparedBody] {
        &self.bodies
    }

    /// Underlying covariance-aligned BVH.
    #[inline]
    #[must_use]
    pub const fn bvh(&self) -> &SceneBvh {
        &self.bvh
    }

    /// Total number of bodies.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    /// True if empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Deepest violation across `(collider, body)` pairs, bitwise identical to
    /// [`StaticScene::deepest_sphere_penetration`](crate::StaticScene::deepest_sphere_penetration)
    /// (including tie breaking by smallest `(body_index, collider_index)`),
    /// with zero heap allocations.
    #[must_use]
    pub fn deepest_sphere_penetration(
        &self,
        colliders: &[([f64; 3], f64)],
    ) -> Option<ScenePenetration> {
        if self.bodies.is_empty() || colliders.is_empty() {
            return None;
        }
        let mut worst: Option<ScenePenetration> = None;
        for (collider_index, (center, radius)) in colliders.iter().enumerate() {
            self.bvh.visit_sphere(*center, *radius, true, |body_index| {
                let prepared = &self.bodies[body_index];
                let depth = prepared.sphere_overlap_depth(center, *radius);
                if depth <= prepared.skin_m {
                    return;
                }
                let excess = depth - prepared.skin_m;
                if is_better_penetration(worst, excess, body_index, collider_index) {
                    worst = Some(ScenePenetration {
                        body_index,
                        depth_m: depth,
                        excess_m: excess,
                        role: prepared.role,
                        collider_index,
                    });
                }
            });
        }
        worst
    }

    /// Populate `out` with declaration-order candidate body indices whose bounds
    /// overlap the sphere `(center_m, radius_m)` (plus all unbounded bodies).
    /// Zero heap allocations once `out` has capacity.
    pub fn query_sphere_candidates(&self, center_m: [f64; 3], radius_m: f64, out: &mut Vec<usize>) {
        out.clear();
        self.bvh
            .visit_sphere(center_m, radius_m, false, |idx| out.push(idx));
        out.sort_unstable();
    }

    /// Populate `out` with declaration-order candidate body indices whose bounds
    /// overlap the closed world AABB `[min_m, max_m]` (plus all unbounded bodies).
    /// Zero heap allocations once `out` has capacity.
    pub fn query_aabb_candidates(&self, min_m: [f64; 3], max_m: [f64; 3], out: &mut Vec<usize>) {
        out.clear();
        self.bvh.visit_aabb(min_m, max_m, |idx| out.push(idx));
        out.sort_unstable();
    }
}
