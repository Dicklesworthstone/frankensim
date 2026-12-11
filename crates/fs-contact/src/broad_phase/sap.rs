//! Covariance-aligned shifted-origin 4-pass IEEE-754 LSD radix-sort SAP
//! broad phase (MuJoCo 4.1.1 `engine_collision_driver.c:2066-3051`).
//!
//! Mechanisms:
//! 1. **Shifted single-pass covariance (`CovAccum` / `make_sap_frame`)**:
//!    anchored at the canonical first point `p0` to eliminate catastrophic
//!    cancellation far from the origin; identity fallback when
//!    `off_diag <= 0.1 * d_max`; otherwise trace-normalized 3-iteration power
//!    method for `e0`, Hotelling deflation `D = C - lam0 * e0 * e0^T`,
//!    2-iteration power method + Gram-Schmidt for `e1`, `e2 = e0 x e1`.
//! 2. **Tightened AAMM bounds (`make_aamm`)**: intersects bounding-sphere
//!    interval `c +/- r` with projected OBB interval `c +/- half_obb`, adds
//!    margin and relative ULP slack `1e-12 * (1 + max(|lo|, |hi|))` (`f64`) /
//!    `1e-5 * (...)` (`f32`), and bypasses unbounded `Plane` geoms directly.
//! 3. **4-pass 8-bit IEEE-754 LSD radix sort (`sap_radix_sort`)**:
//!    order-preserving float key flip canonicalizing `-0.0 -> +0.0`, skipping
//!    constant bytes, folding key decoding into the final active scatter, and
//!    falling back to stable insertion sort for `n < 96`.
//! 4. **Contiguous SoA active list with swap-remove expiration** and canonical
//!    `(hi, lo)` pair ordering, integrated with [`CollisionFilter`] and
//!    dual-BVH [`super::mid_phase`] with reusable [`SapWorkspace`] for zero
//!    warm heap allocations.

#![forbid(unsafe_code)]

use fs_query::primitives::{ColliderPose, ColliderShape};

use super::MAX_SWEEP_ITEMS;
use super::filter::{
    BodyFilterState, CanonicalPair, CollisionFilter, MergedBodyPair, is_collidable_mask,
};
use super::mid_phase::{
    BodyBvh, BodyTreeRef, MidPhaseError, MidPhaseGeom, MidPhasePair, MidPhaseWorkspace,
    collide_body_trees_into, leaf_sphere_overlap, sort_midphase_pairs,
};

/// Relative AAMM ULP rounding slack for `f64` bounds (MuJoCo `mjAAMM_EPS`).
pub const AAMM_EPS_F64: f64 = 1.0e-12;

/// Relative AAMM ULP rounding slack for `f32` bounds (MuJoCo `mjAAMM_EPS`).
pub const AAMM_EPS_F32: f32 = 1.0e-5;

/// Minimum endpoint count for 4-pass 8-bit LSD radix sort; smaller slices use
/// stable insertion sort (MuJoCo `mjSAP_RADIX_MIN`).
pub const SAP_RADIX_MIN: usize = 96;

/// Minimum pair count for 4-pass 8-bit LSD radix sort on `u16`-range canonical pairs.
const PAIR_RADIX_MIN: usize = 128;

/// Number of 8-bit radix buckets (`2^8`).
const RADIX_BUCKETS: usize = 256;

/// Minimum admissible covariance denominator / eigenvector norm (MuJoCo `mjMINVAL`).
const MIN_VAL: f64 = 1.0e-15;

/// Off-diagonal ratio below which `make_sap_frame` keeps the world identity frame.
const OFF_DIAG_RATIO: f64 = 0.1;

/// Compute relative ULP slack `AAMM_EPS_F64 * (1 + max(|lo|, |hi|))`.
#[inline]
#[must_use]
pub fn aamm_slack_f64(lo: f64, hi: f64) -> f64 {
    AAMM_EPS_F64 * (1.0 + lo.abs().max(hi.abs()))
}

/// Compute relative ULP slack `AAMM_EPS_F32 * (1 + max(|lo|, |hi|))`.
#[inline]
#[must_use]
pub fn aamm_slack_f32(lo: f32, hi: f32) -> f32 {
    AAMM_EPS_F32 * (1.0 + lo.abs().max(hi.abs()))
}

/// Map a non-NaN IEEE-754 `f32` to an order-preserving `u32` radix key,
/// canonicalizing `-0.0` to `+0.0` (MuJoCo `floatToRadixKey`).
#[inline]
#[must_use]
pub const fn float_to_radix_key(f: f32) -> u32 {
    let mut bits = f.to_bits();
    if bits == 0x8000_0000 {
        bits = 0;
    }
    // Flip sign bit for >= 0; flip all bits for < 0.
    let mask = 0u32.wrapping_sub(bits >> 31) | 0x8000_0000;
    bits ^ mask
}

/// Exact inverse of [`float_to_radix_key`] (`-0.0` decodes to `+0.0`).
#[inline]
#[must_use]
pub const fn radix_key_to_float(key: u32) -> f32 {
    let mask = (key >> 31).wrapping_sub(1) | 0x8000_0000;
    f32::from_bits(key ^ mask)
}

/// One sweep-axis endpoint entry sorted during SAP.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SapEndpoint {
    /// Order-preserving encoded radix key of `value`.
    pub key: u32,
    /// Decoded `f32` lower endpoint (`-0.0` canonicalized to `+0.0`).
    pub value: f32,
    /// Dense slot index into the SAP body arrays.
    pub id: u32,
}

/// Stable 4-pass 8-bit IEEE-754 LSD radix sort over `x_min` endpoints.
///
/// Skips any byte lane whose values are identical across all `n` items, folds
/// [`radix_key_to_float`] decoding into the final active scatter pass, and
/// performs zero heap allocations. `sortbuf` and `scratch` must each have
/// length `>= x_min.len()`.
pub fn sap_radix_sort(sortbuf: &mut [SapEndpoint], scratch: &mut [SapEndpoint], x_min: &[f64]) {
    let n = x_min.len();
    if n == 0 {
        return;
    }
    assert!(
        sortbuf.len() >= n && scratch.len() >= n,
        "sap_radix_sort buffers ({}, {}) shorter than input length {n}",
        sortbuf.len(),
        scratch.len()
    );

    let mut cnt = [[0usize; RADIX_BUCKETS]; 4];
    for (i, &val) in x_min.iter().enumerate() {
        let key = float_to_radix_key(val as f32);
        sortbuf[i] = SapEndpoint {
            key,
            value: 0.0,
            id: i as u32,
        };
        cnt[0][(key & 0xFF) as usize] += 1;
        cnt[1][((key >> 8) & 0xFF) as usize] += 1;
        cnt[2][((key >> 16) & 0xFF) as usize] += 1;
        cnt[3][(key >> 24) as usize] += 1;
    }

    let k0 = sortbuf[0].key;
    let mut last_pass: Option<usize> = None;
    for (pass, hist) in cnt.iter().enumerate() {
        let b0 = ((k0 >> (8 * pass)) & 0xFF) as usize;
        if hist[b0] < n {
            last_pass = Some(pass);
        }
    }

    let Some(final_pass) = last_pass else {
        let decoded = radix_key_to_float(k0);
        for item in &mut sortbuf[..n] {
            item.value = decoded;
        }
        return;
    };

    let mut src_is_sortbuf = true;
    for (pass, hist) in cnt.iter_mut().enumerate() {
        let shift = 8 * pass;
        let b0 = ((k0 >> shift) & 0xFF) as usize;
        if hist[b0] == n {
            continue;
        }
        exclusive_prefix_sum(hist);
        let (src, dst) = if src_is_sortbuf {
            (&sortbuf[..n], &mut scratch[..n])
        } else {
            (&scratch[..n], &mut sortbuf[..n])
        };
        if pass == final_pass {
            for &item in src {
                let bucket = ((item.key >> shift) & 0xFF) as usize;
                let dst_idx = hist[bucket];
                hist[bucket] = dst_idx + 1;
                dst[dst_idx] = SapEndpoint {
                    key: item.key,
                    value: radix_key_to_float(item.key),
                    id: item.id,
                };
            }
        } else {
            for &item in src {
                let bucket = ((item.key >> shift) & 0xFF) as usize;
                let dst_idx = hist[bucket];
                hist[bucket] = dst_idx + 1;
                dst[dst_idx] = item;
            }
        }
        src_is_sortbuf = !src_is_sortbuf;
    }

    if !src_is_sortbuf {
        sortbuf[..n].copy_from_slice(&scratch[..n]);
    }
}

/// Sort SAP endpoints using [`sap_radix_sort`] for `n >= SAP_RADIX_MIN` (96)
/// and stable insertion sort for `n < 96`. Returns `true` if radix sort ran.
pub fn sap_sort_endpoints(
    sortbuf: &mut [SapEndpoint],
    scratch: &mut [SapEndpoint],
    x_min: &[f64],
) -> bool {
    let n = x_min.len();
    if n >= SAP_RADIX_MIN {
        sap_radix_sort(sortbuf, scratch, x_min);
        return true;
    }
    assert!(
        sortbuf.len() >= n,
        "sap_sort_endpoints buffer ({}) shorter than input length {n}",
        sortbuf.len()
    );
    for (i, &val) in x_min.iter().enumerate() {
        let key = float_to_radix_key(val as f32);
        sortbuf[i] = SapEndpoint {
            key,
            value: radix_key_to_float(key),
            id: i as u32,
        };
    }
    for i in 1..n {
        let tmp = sortbuf[i];
        let mut j = i;
        while j > 0 && sortbuf[j - 1].key > tmp.key {
            sortbuf[j] = sortbuf[j - 1];
            j -= 1;
        }
        sortbuf[j] = tmp;
    }
    false
}

#[inline]
fn exclusive_prefix_sum(hist: &mut [usize; RADIX_BUCKETS]) {
    let mut sum = 0usize;
    for slot in hist.iter_mut() {
        let c = *slot;
        *slot = sum;
        sum += c;
    }
}

/// Single-pass shifted covariance accumulator anchored at the first point `p0`
/// (MuJoCo `mjCovAccum`, `engine_collision_driver.c:2604-2635`).
///
/// Subtracting `p0` before squaring prevents catastrophic cancellation when
/// scenes reside far from the world origin (e.g. `+/- 10_000 m`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CovAccum {
    p0: [f64; 3],
    sum: [f64; 3],
    s: [f64; 6],
    count: usize,
}

impl CovAccum {
    /// Create an empty accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            p0: [0.0; 3],
            sum: [0.0; 3],
            s: [0.0; 6],
            count: 0,
        }
    }

    /// Accumulate one 3D sample point.
    #[inline]
    pub fn push(&mut self, p: [f64; 3]) {
        if self.count == 0 {
            self.p0 = p;
        } else {
            let dx = p[0] - self.p0[0];
            let dy = p[1] - self.p0[1];
            let dz = p[2] - self.p0[2];
            self.sum[0] += dx;
            self.sum[1] += dy;
            self.sum[2] += dz;
            self.s[0] += dx * dx;
            self.s[1] += dx * dy;
            self.s[2] += dx * dz;
            self.s[3] += dy * dy;
            self.s[4] += dy * dz;
            self.s[5] += dz * dz;
        }
        self.count += 1;
    }

    /// Number of accumulated points.
    #[inline]
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// First-sample shift origin `p0` (`[0, 0, 0]` when empty).
    #[inline]
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.p0
    }

    /// Centered covariance matrix scaled by `count` (upper triangle
    /// `[c00, c01, c02, c11, c12, c22]`), or `None` if empty.
    #[inline]
    #[must_use]
    pub fn centered_scaled(&self) -> Option<[f64; 6]> {
        if self.count == 0 {
            return None;
        }
        let inv = 1.0 / (self.count as f64);
        let mx = self.sum[0] * inv;
        let my = self.sum[1] * inv;
        let mz = self.sum[2] * inv;
        Some([
            (self.s[0] - self.sum[0] * mx).max(0.0),
            self.s[1] - self.sum[0] * my,
            self.s[2] - self.sum[0] * mz,
            (self.s[3] - self.sum[1] * my).max(0.0),
            self.s[4] - self.sum[1] * mz,
            (self.s[5] - self.sum[2] * mz).max(0.0),
        ])
    }
}

/// Orthonormal projection frame used by SAP.
///
/// `rows` stores the three right-handed unit basis vectors `[e0, e1, e2]`.
/// `origin` holds the first-sample shift `p0`, subtracted before projection so
/// `f32` radix sort endpoints retain full local precision far from the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SapFrame {
    /// Orthonormal right-handed basis rows `[e0, e1, e2]`.
    pub rows: [[f64; 3]; 3],
    /// Shift origin subtracted before projecting points.
    pub origin: [f64; 3],
    /// True when `rows` equals the world identity matrix.
    pub axis_aligned: bool,
}

impl SapFrame {
    /// World identity frame centered at the origin.
    pub const IDENTITY: Self = Self {
        rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        origin: [0.0; 3],
        axis_aligned: true,
    };

    /// World identity frame shifted by `origin`.
    #[inline]
    #[must_use]
    pub const fn identity_shifted(origin: [f64; 3]) -> Self {
        Self {
            rows: Self::IDENTITY.rows,
            origin,
            axis_aligned: true,
        }
    }

    /// Project a world-space point `p` into the shifted SAP frame.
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

    /// Project a world-space direction / column vector into the SAP frame.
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

/// Build a covariance-aligned orthonormal SAP frame and primary sweep axis
/// (`0`, `1`, or `2`) from a slice of world-space points, or `None` if empty.
///
/// Matches MuJoCo `makeSAPFrame` (`engine_collision_driver.c:2661-2789`).
#[must_use]
pub fn make_sap_frame(points: &[[f64; 3]]) -> Option<(SapFrame, usize)> {
    let mut acc = CovAccum::new();
    for &p in points {
        acc.push(p);
    }
    make_sap_frame_from_accum(&acc)
}

/// Build a covariance-aligned orthonormal SAP frame from a populated [`CovAccum`].
#[must_use]
pub fn make_sap_frame_from_accum(acc: &CovAccum) -> Option<(SapFrame, usize)> {
    let mut c = acc.centered_scaled()?;
    let origin = acc.origin();

    let dmax = c[0].max(c[3]).max(c[5]);
    let off = c[1].abs().max(c[2].abs()).max(c[4].abs());
    let best_axis = if c[0] >= c[3] && c[0] >= c[5] {
        0
    } else if c[3] >= c[5] {
        1
    } else {
        2
    };

    if !dmax.is_finite() || !off.is_finite() || dmax <= MIN_VAL || off <= OFF_DIAG_RATIO * dmax {
        return Some((SapFrame::identity_shifted(origin), best_axis));
    }

    let trace = c[0] + c[3] + c[5];
    if !trace.is_finite() || trace <= MIN_VAL {
        return Some((SapFrame::identity_shifted(origin), best_axis));
    }
    let inv_trace = 1.0 / trace;
    for entry in &mut c {
        *entry *= inv_trace;
    }

    // Power iteration for primary eigenvector e0, seeded with column `best_axis` of C.
    let mut e0 = match best_axis {
        0 => [c[0], c[1], c[2]],
        1 => [c[1], c[3], c[4]],
        _ => [c[2], c[4], c[5]],
    };
    for _ in 0..3 {
        e0 = mul_sym3_vec(&c, e0);
    }
    let Some(e0) = normalize_min(e0, MIN_VAL) else {
        return Some((SapFrame::identity_shifted(origin), best_axis));
    };

    // Hotelling deflation along e0: D = C - lam0 * e0 * e0^T.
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

    // Seed orthogonal vector `u` from the world axis least aligned with e0.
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
        return Some((SapFrame::identity_shifted(origin), best_axis));
    };

    // 2 power iterations on D + Gram-Schmidt re-orthogonalization against e0.
    let mut e1 = u;
    for _ in 0..2 {
        e1 = mul_sym3_vec(&d_mat, e1);
    }
    let overlap = dot3(e1, e0);
    e1[0] -= overlap * e0[0];
    e1[1] -= overlap * e0[1];
    e1[2] -= overlap * e0[2];
    let e1 = normalize_min(e1, 1.0e-6).unwrap_or(u);

    // Complete right-handed orthonormal frame: e2 = e0 x e1.
    let raw_e2 = cross3(e0, e1);
    let Some(e2) = normalize_min(raw_e2, MIN_VAL) else {
        return Some((SapFrame::identity_shifted(origin), best_axis));
    };

    Some((
        SapFrame {
            rows: [e0, e1, e2],
            origin,
            axis_aligned: false,
        },
        0,
    ))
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
fn robust_norm3(v: [f64; 3]) -> f64 {
    let m = v[0].abs().max(v[1].abs()).max(v[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let s = [v[0] / m, v[1] / m, v[2] / m];
    m * dot3(s, s).sqrt()
}

/// Geometry descriptor for SAP tightened AAMM bounds and midphase BVH bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SapGeomShape {
    /// Infinite solid half-space below local `z = 0` (outward normal `+z`).
    /// Bypasses SAP and pairs directly with collidable bodies.
    Plane,
    /// Sphere of radius `radius` centered at the geom origin.
    Sphere {
        /// Strictly positive finite radius \[m\].
        radius: f64,
    },
    /// Capsule along local `z`: segment `|z| <= half_length` swept by `radius`.
    Capsule {
        /// Strictly positive finite radius \[m\].
        radius: f64,
        /// Strictly positive finite half segment length \[m\].
        half_length: f64,
    },
    /// Ellipsoid with semi-axes `radii` along local x, y, z.
    Ellipsoid {
        /// Strictly positive finite semi-axes \[m\].
        radii: [f64; 3],
    },
    /// Cylinder along local `z` (`x^2 + y^2 <= radius^2`, `|z| <= half_length`).
    Cylinder {
        /// Strictly positive finite radius \[m\].
        radius: f64,
        /// Strictly positive finite half barrel length \[m\].
        half_length: f64,
    },
    /// Box with half-extents along local x, y, z.
    Box {
        /// Strictly positive finite half-extents \[m\].
        half_extents: [f64; 3],
    },
    /// General bounded geom (e.g. convex hull or mesh) with an offset local AABB
    /// and a bounding sphere centered at the geom origin (`pose.position`).
    ///
    /// Both the sphere `||x_local|| <= bounding_radius` and the box
    /// `|x_local - local_center| <= local_half_extents` must enclose the geom so
    /// their intersection remains a conservative bound.
    Bounded {
        /// Center of the local AABB relative to the geom origin \[m\].
        local_center: [f64; 3],
        /// Nonnegative half-extents of the local AABB \[m\].
        local_half_extents: [f64; 3],
        /// Nonnegative bounding-sphere radius about the geom origin \[m\].
        bounding_radius: f64,
    },
}

impl From<ColliderShape> for SapGeomShape {
    #[inline]
    fn from(shape: ColliderShape) -> Self {
        match shape {
            ColliderShape::Plane => Self::Plane,
            ColliderShape::Sphere { radius } => Self::Sphere { radius },
            ColliderShape::Capsule {
                radius,
                half_length,
            } => Self::Capsule {
                radius,
                half_length,
            },
            ColliderShape::Ellipsoid { radii } => Self::Ellipsoid { radii },
            ColliderShape::Cylinder {
                radius,
                half_length,
            } => Self::Cylinder {
                radius,
                half_length,
            },
            ColliderShape::Box { half_extents } => Self::Box { half_extents },
        }
    }
}

impl SapGeomShape {
    /// Returns `true` for unbounded [`Self::Plane`] geoms.
    #[inline]
    #[must_use]
    pub const fn is_plane(&self) -> bool {
        matches!(self, Self::Plane)
    }

    /// Validate shape parameters.
    pub fn validate(&self) -> Result<(), &'static str> {
        let pos = |v: f64| v.is_finite() && v > 0.0;
        let nonneg = |v: f64| v.is_finite() && v >= 0.0;
        match *self {
            Self::Plane => Ok(()),
            Self::Sphere { radius } => {
                if pos(radius) {
                    Ok(())
                } else {
                    Err("sphere radius must be finite and positive")
                }
            }
            Self::Capsule {
                radius,
                half_length,
            }
            | Self::Cylinder {
                radius,
                half_length,
            } => {
                if pos(radius) && pos(half_length) {
                    Ok(())
                } else {
                    Err("radius and half_length must be finite and positive")
                }
            }
            Self::Ellipsoid { radii } => {
                if radii.iter().all(|&r| pos(r)) {
                    Ok(())
                } else {
                    Err("ellipsoid radii must be finite and positive")
                }
            }
            Self::Box { half_extents } => {
                if half_extents.iter().all(|&h| pos(h)) {
                    Ok(())
                } else {
                    Err("box half_extents must be finite and positive")
                }
            }
            Self::Bounded {
                local_center,
                local_half_extents,
                bounding_radius,
            } => {
                if !local_center.iter().all(|v| v.is_finite()) {
                    Err("bounded local_center must be finite")
                } else if !local_half_extents.iter().all(|&h| nonneg(h)) {
                    Err("bounded local_half_extents must be finite and nonnegative")
                } else if !nonneg(bounding_radius) {
                    Err("bounded bounding_radius must be finite and nonnegative")
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Radius of a bounding sphere centered at the geom origin, or `None` for `Plane`.
    #[inline]
    #[must_use]
    pub fn bounding_radius(&self) -> Option<f64> {
        match *self {
            Self::Plane => None,
            Self::Sphere { radius } => Some(radius),
            Self::Capsule {
                radius,
                half_length,
            } => Some(radius + half_length),
            Self::Ellipsoid { radii } => Some(radii[0].max(radii[1]).max(radii[2])),
            Self::Cylinder {
                radius,
                half_length,
            } => Some(robust_norm3([radius, half_length, 0.0])),
            Self::Box { half_extents } => Some(robust_norm3(half_extents)),
            Self::Bounded {
                bounding_radius, ..
            } => Some(bounding_radius),
        }
    }

    /// Local AABB `(center, half_extents)` in the geom's own frame, or `None` for `Plane`.
    #[inline]
    #[must_use]
    pub const fn local_center_and_half_extents(&self) -> Option<([f64; 3], [f64; 3])> {
        match *self {
            Self::Plane => None,
            Self::Sphere { radius } => Some(([0.0; 3], [radius, radius, radius])),
            Self::Capsule {
                radius,
                half_length,
            } => Some(([0.0; 3], [radius, radius, radius + half_length])),
            Self::Ellipsoid { radii } => Some(([0.0; 3], radii)),
            Self::Cylinder {
                radius,
                half_length,
            } => Some(([0.0; 3], [radius, radius, half_length])),
            Self::Box { half_extents } => Some(([0.0; 3], half_extents)),
            Self::Bounded {
                local_center,
                local_half_extents,
                ..
            } => Some((local_center, local_half_extents)),
        }
    }
}

/// One posed geom belonging to a body submitted to [`SapBroadPhase`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SapGeomInput {
    /// Stable caller geom identifier.
    pub geom_id: u32,
    /// Geom shape.
    pub shape: SapGeomShape,
    /// World pose (`SO(3)` rotation + translation).
    pub pose: ColliderPose,
    /// Collision type bitmask.
    pub contype: u32,
    /// Collision affinity bitmask.
    pub conaffinity: u32,
    /// Contact inclusion margin \[m\] (finite, `>= 0`).
    pub margin: f64,
    /// Contact gap \[m\] (finite, `>= 0`).
    pub gap: f64,
}

/// One body submitted to [`SapBroadPhase::detect_body_pairs_into`].
#[derive(Clone, Copy, Debug)]
pub struct SapBodyInput<'a> {
    /// Body topology, sleep, and aggregate bitmask state.
    pub filter: BodyFilterState,
    /// Geoms attached to this body (in world coordinates).
    pub geoms: &'a [SapGeomInput],
    /// Force this body to bypass SAP and pair directly (e.g. a world body holding
    /// many static fixtures). Bodies containing any collidable [`SapGeomShape::Plane`]
    /// bypass SAP automatically regardless of this flag.
    pub always_colliding: bool,
}

/// One composite multi-geom body submitted to [`SapBroadPhase::detect_geom_pairs_into`].
#[derive(Clone, Copy, Debug)]
pub struct SapCompositeBody<'a> {
    /// Body topology, sleep, and aggregate bitmask state.
    pub filter: BodyFilterState,
    /// Current pose of the body's local/inertial frame in world coordinates.
    pub body_pose: ColliderPose,
    /// Geoms belonging to this body (`world_pose` kept synchronized with `body_pose`).
    pub geoms: &'a [MidPhaseGeom],
    /// Pre-built static local-frame BVH over `geoms`.
    pub bvh: &'a BodyBvh,
    /// Force always-colliding bypass (automatic when `geoms` includes a collidable `Plane`).
    pub always_colliding: bool,
}

/// Compute a single geom's tightened `(min, max)` interval inside `frame`
/// (without the final body-level ULP slack). Returns `None` for `Plane`.
#[inline]
fn geom_tightened_interval(
    shape: &SapGeomShape,
    pose: &ColliderPose,
    margin: f64,
    frame: &SapFrame,
) -> Option<([f64; 3], [f64; 3])> {
    let r_half = shape.bounding_radius()?;
    let (local_center, size) = shape.local_center_and_half_extents()?;
    let r_cen = frame.project_point(pose.position);
    let centered = local_center[0] == 0.0 && local_center[1] == 0.0 && local_center[2] == 0.0;

    let (mut lo, mut hi) =
        if centered && size[0] >= r_half && size[1] >= r_half && size[2] >= r_half {
            // Fast path (MuJoCo L2111): box encloses bounding sphere (e.g. sphere).
            (
                [r_cen[0] - r_half, r_cen[1] - r_half, r_cen[2] - r_half],
                [r_cen[0] + r_half, r_cen[1] + r_half, r_cen[2] + r_half],
            )
        } else {
            let aabb_cen = if centered {
                r_cen
            } else {
                let rot = pose.rotation;
                let pos = [
                    pose.position[0]
                        + rot[0][0] * local_center[0]
                        + rot[0][1] * local_center[1]
                        + rot[0][2] * local_center[2],
                    pose.position[1]
                        + rot[1][0] * local_center[0]
                        + rot[1][1] * local_center[1]
                        + rot[1][2] * local_center[2],
                    pose.position[2]
                        + rot[2][0] * local_center[0]
                        + rot[2][1] * local_center[1]
                        + rot[2][2] * local_center[2],
                ];
                frame.project_point(pos)
            };
            let rot = pose.rotation;
            let m0 = frame.project_vec([rot[0][0], rot[1][0], rot[2][0]]);
            let m1 = frame.project_vec([rot[0][1], rot[1][1], rot[2][1]]);
            let m2 = frame.project_vec([rot[0][2], rot[1][2], rot[2][2]]);
            let mut lo = [0.0; 3];
            let mut hi = [0.0; 3];
            for j in 0..3 {
                let half_obb =
                    m0[j].abs() * size[0] + m1[j].abs() * size[1] + m2[j].abs() * size[2];
                // Tighten interval by intersecting bounding sphere and projected OBB.
                let a = (r_cen[j] - r_half).max(aabb_cen[j] - half_obb);
                let b = (r_cen[j] + r_half).min(aabb_cen[j] + half_obb);
                if a <= b {
                    lo[j] = a;
                    hi[j] = b;
                } else {
                    let mid = 0.5 * (a + b);
                    lo[j] = mid;
                    hi[j] = mid;
                }
            }
            (lo, hi)
        };

    for j in 0..3 {
        lo[j] -= margin;
        hi[j] += margin;
    }
    Some((lo, hi))
}

/// Compute tightened AAMM `(min, max)` bounds in `frame` over a body's bounded
/// collidable geoms, adding relative ULP slack `AAMM_EPS_F64 * (1 + max(|lo|, |hi|))`.
///
/// Unbounded `Plane` geoms are skipped (they bypass SAP). Returns `None` if no
/// bounded collidable geom is present. Matches MuJoCo `makeAAMM`
/// (`engine_collision_driver.c:2066-2223`).
#[must_use]
pub fn make_aamm(
    geoms: &[SapGeomInput],
    frame: &SapFrame,
    ignore_bitmask: bool,
) -> Option<([f64; 3], [f64; 3])> {
    let mut acc: Option<([f64; 3], [f64; 3])> = None;
    for g in geoms {
        if !ignore_bitmask && !is_collidable_mask(g.contype, g.conaffinity) {
            continue;
        }
        let Some((lo, hi)) = geom_tightened_interval(&g.shape, &g.pose, g.margin + g.gap, frame)
        else {
            continue;
        };
        acc = Some(match acc {
            None => (lo, hi),
            Some((cur_lo, cur_hi)) => (
                [
                    cur_lo[0].min(lo[0]),
                    cur_lo[1].min(lo[1]),
                    cur_lo[2].min(lo[2]),
                ],
                [
                    cur_hi[0].max(hi[0]),
                    cur_hi[1].max(hi[1]),
                    cur_hi[2].max(hi[2]),
                ],
            ),
        });
    }
    acc.map(|(mut lo, mut hi)| {
        for j in 0..3 {
            let tol = aamm_slack_f64(lo[j], hi[j]);
            lo[j] -= tol;
            hi[j] += tol;
        }
        (lo, hi)
    })
}

fn make_aamm_midphase(geoms: &[MidPhaseGeom], frame: &SapFrame) -> Option<([f64; 3], [f64; 3])> {
    let mut acc: Option<([f64; 3], [f64; 3])> = None;
    for g in geoms {
        if !is_collidable_mask(g.contype, g.conaffinity) {
            continue;
        }
        let Some((lo, hi)) =
            geom_tightened_interval(&g.shape, &g.world_pose, g.margin + g.gap, frame)
        else {
            continue;
        };
        acc = Some(match acc {
            None => (lo, hi),
            Some((cur_lo, cur_hi)) => (
                [
                    cur_lo[0].min(lo[0]),
                    cur_lo[1].min(lo[1]),
                    cur_lo[2].min(lo[2]),
                ],
                [
                    cur_hi[0].max(hi[0]),
                    cur_hi[1].max(hi[1]),
                    cur_hi[2].max(hi[2]),
                ],
            ),
        });
    }
    acc.map(|(mut lo, mut hi)| {
        for j in 0..3 {
            let tol = aamm_slack_f64(lo[j], hi[j]);
            lo[j] -= tol;
            hi[j] += tol;
        }
        (lo, hi)
    })
}

/// Configuration for [`SapBroadPhase`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SapConfig {
    /// Explicit upper bound on emitted candidate pairs; breaching returns
    /// `Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded { .. }))` instead
    /// of silently truncating.
    pub max_pairs: usize,
    /// When `true` (default, matching MuJoCo `mj_filterSphere`), explicit `<pair>`
    /// overrides in `detect_geom_pairs_into` still undergo the conservative
    /// bounding-sphere / half-space overlap test (with ULP slack). When `false`,
    /// explicit `<pair>` overrides are emitted regardless of separation.
    pub filter_explicit_pairs_spatially: bool,
    /// When `true` (default), validate `SO(3)` pose orthonormality (`det = +1`)
    /// in addition to finiteness on every call.
    pub validate_poses: bool,
}

impl Default for SapConfig {
    fn default() -> Self {
        Self {
            max_pairs: usize::MAX,
            filter_explicit_pairs_spatially: true,
            validate_poses: true,
        }
    }
}

/// Typed budget refusal returned when candidate pairs exceed `max_pairs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BroadPhaseBudgetExceeded {
    /// Caller's configured `max_pairs` cap.
    pub max_pairs: usize,
    /// Lower bound on actual pairs (`max_pairs + 1`, saturating).
    pub observed_at_least: usize,
}

impl core::fmt::Display for BroadPhaseBudgetExceeded {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "broad-phase pair budget {} exceeded (at least {} pairs required)",
            self.max_pairs, self.observed_at_least
        )
    }
}

impl core::error::Error for BroadPhaseBudgetExceeded {}

/// Typed refusal returned by [`SapBroadPhase`] queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SapError {
    /// Emitted pair count would exceed [`SapConfig::max_pairs`].
    BudgetExceeded(BroadPhaseBudgetExceeded),
    /// Supplied body count exceeds [`MAX_SWEEP_ITEMS`].
    TooManyBodies {
        /// Supplied body count.
        bodies: usize,
        /// Admitted ceiling.
        max: usize,
    },
    /// Two input bodies shared the same `body_id`.
    DuplicateBodyId {
        /// Repeated body identifier.
        body_id: u32,
    },
    /// Two input geoms shared the same `geom_id`.
    DuplicateGeomId {
        /// Repeated geom identifier.
        geom_id: u32,
    },
    /// Invalid body/geom shape, pose, margin, or gap.
    InvalidInput {
        /// Index in the supplied body slice.
        body_index: usize,
        /// Optional geom index within that body.
        geom_index: Option<usize>,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// An explicit `<pair>` referenced a body or geom not present in the scene,
    /// or a geom not belonging to its declared body pair.
    UnknownExplicitTarget {
        /// `pair_index` of the explicit override.
        pair_index: u32,
        /// Missing/mismatched reason.
        reason: &'static str,
    },
    /// Midphase tree traversal failure.
    MidPhase(MidPhaseError),
}

impl From<BroadPhaseBudgetExceeded> for SapError {
    #[inline]
    fn from(err: BroadPhaseBudgetExceeded) -> Self {
        Self::BudgetExceeded(err)
    }
}

impl From<MidPhaseError> for SapError {
    #[inline]
    fn from(err: MidPhaseError) -> Self {
        match err {
            MidPhaseError::BudgetExceeded(b) => Self::BudgetExceeded(b),
            other => Self::MidPhase(other),
        }
    }
}

impl core::fmt::Display for SapError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BudgetExceeded(e) => write!(f, "{e}"),
            Self::TooManyBodies { bodies, max } => {
                write!(
                    f,
                    "{bodies} bodies exceed the {max}-body broad-phase ceiling"
                )
            }
            Self::DuplicateBodyId { body_id } => {
                write!(f, "duplicate broad-phase body_id {body_id}")
            }
            Self::DuplicateGeomId { geom_id } => {
                write!(f, "duplicate broad-phase geom_id {geom_id}")
            }
            Self::InvalidInput {
                body_index,
                geom_index: Some(gi),
                reason,
            } => write!(f, "body {body_index} geom {gi} refused: {reason}"),
            Self::InvalidInput {
                body_index,
                geom_index: None,
                reason,
            } => write!(f, "body {body_index} refused: {reason}"),
            Self::UnknownExplicitTarget { pair_index, reason } => {
                write!(f, "explicit pair {pair_index} refused: {reason}")
            }
            Self::MidPhase(e) => write!(f, "midphase refused: {e}"),
        }
    }
}

impl core::error::Error for SapError {}

/// Diagnostic metadata returned by a completed [`SapBroadPhase`] detection call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SapReport {
    /// Orthonormal projection frame selected for this step.
    pub frame: SapFrame,
    /// Primary sweep axis (`0`, `1`, or `2`; always `0` when covariance-rotated).
    pub sweep_axis: usize,
    /// Number of bodies that entered SAP (excludes non-collidable & bypass bodies).
    pub sap_body_count: usize,
    /// Number of bodies routed through the always-colliding (`Plane` / forced) bypass.
    pub always_colliding_count: usize,
    /// Number of candidate pairs written to the output buffer.
    pub pair_count: usize,
    /// True when the 4-pass 8-bit LSD radix sort path ran (`sap_body_count >= 96`).
    pub used_radix_sort: bool,
    /// Composite body pairs whose midphase was bypassed to direct single-geom checks.
    pub midphase_bypassed_count: usize,
    /// Composite body pairs processed by dual-BVH midphase.
    pub midphase_tree_count: usize,
}

/// Snapshot of `(pointer_address, capacity)` for every buffer inside [`SapWorkspace`],
/// used to assert zero warm heap reallocations without requiring `unsafe` allocators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SapWorkspaceSnapshot {
    /// `(as_ptr() as usize, capacity())` pairs across all 20 owned scratch vectors.
    pub buffers: [(usize, usize); 20],
}

/// Reusable caller-owned scratch storage for zero-allocation warm SAP + midphase calls.
#[derive(Clone, Debug, Default)]
pub struct SapWorkspace {
    /// Body indices ordered by ascending `body_id` (ensures exact permutation invariance).
    order: Vec<(u32, usize)>,
    /// Input indices of always-colliding (e.g. `Plane`-bearing) bodies.
    bypass_indices: Vec<usize>,
    /// Input indices of collidable bodies participating in SAP.
    bf_indices: Vec<usize>,
    /// Active flag per SAP slot (`true` = awake dynamic or active mocap under sleep filter).
    bf_active: Vec<bool>,
    /// Column-major AAMM storage: `6 * n` (`xmin, ymin, zmin, xmax, ymax, zmax`).
    aamm: Vec<f64>,
    sortbuf: Vec<SapEndpoint>,
    sort_scratch: Vec<SapEndpoint>,
    /// Contiguous SoA active interval arrays (swap-removed on expiration).
    act_xmax: Vec<f32>,
    act_xmax_f64: Vec<f64>,
    act_ymin: Vec<f64>,
    act_ymax: Vec<f64>,
    act_zmin: Vec<f64>,
    act_zmax: Vec<f64>,
    act_id: Vec<u32>,
    act_passive: Vec<bool>,
    /// Dynamic canonical pairs before `<exclude>` / `<pair>` merge scan.
    raw_pairs: Vec<CanonicalPair>,
    /// Scratch buffer for 4-pass 8-bit LSD radix sort of canonical pairs.
    pair_scratch: Vec<CanonicalPair>,
    /// Merged body-pair actions from [`CollisionFilter::merge_body_pairs_into`].
    merged: Vec<MergedBodyPair>,
    /// Sorted `(geom_id, body_slot, geom_slot)` index for explicit `<pair>` resolution.
    geom_lookup: Vec<(u32, usize, usize)>,
    /// Dual-BVH DFS stack scratch.
    mid_phase: MidPhaseWorkspace,
}

impl SapWorkspace {
    /// Create an empty workspace (buffers grow on cold calls and stay allocated).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            order: Vec::new(),
            bypass_indices: Vec::new(),
            bf_indices: Vec::new(),
            bf_active: Vec::new(),
            aamm: Vec::new(),
            sortbuf: Vec::new(),
            sort_scratch: Vec::new(),
            act_xmax: Vec::new(),
            act_xmax_f64: Vec::new(),
            act_ymin: Vec::new(),
            act_ymax: Vec::new(),
            act_zmin: Vec::new(),
            act_zmax: Vec::new(),
            act_id: Vec::new(),
            act_passive: Vec::new(),
            raw_pairs: Vec::new(),
            pair_scratch: Vec::new(),
            merged: Vec::new(),
            geom_lookup: Vec::new(),
            mid_phase: MidPhaseWorkspace::new(),
        }
    }

    /// Pre-reserve capacity for scenes up to `max_bodies`, `max_pairs`, `max_geoms`,
    /// and combined BVH depth `max_bvh_depth_sum`.
    pub fn preallocate(
        &mut self,
        max_bodies: usize,
        max_pairs: usize,
        max_geoms: usize,
        max_bvh_depth_sum: usize,
    ) {
        reserve_to(&mut self.order, max_bodies);
        reserve_to(&mut self.bypass_indices, max_bodies);
        reserve_to(&mut self.bf_indices, max_bodies);
        reserve_to(&mut self.bf_active, max_bodies);
        reserve_to(&mut self.aamm, max_bodies.saturating_mul(6));
        reserve_to(&mut self.sortbuf, max_bodies);
        reserve_to(&mut self.sort_scratch, max_bodies);
        reserve_to(&mut self.act_xmax, max_bodies);
        reserve_to(&mut self.act_xmax_f64, max_bodies);
        reserve_to(&mut self.act_ymin, max_bodies);
        reserve_to(&mut self.act_ymax, max_bodies);
        reserve_to(&mut self.act_zmin, max_bodies);
        reserve_to(&mut self.act_zmax, max_bodies);
        reserve_to(&mut self.act_id, max_bodies);
        reserve_to(&mut self.act_passive, max_bodies);
        reserve_to(&mut self.raw_pairs, max_pairs);
        reserve_to(&mut self.pair_scratch, max_pairs);
        reserve_to(&mut self.merged, max_pairs);
        reserve_to(&mut self.geom_lookup, max_geoms);
        self.mid_phase.reserve_depth(max_bvh_depth_sum);
    }

    /// Capture `(as_ptr, capacity)` for every internal buffer (zero allocation).
    #[must_use]
    pub fn snapshot(&self) -> SapWorkspaceSnapshot {
        SapWorkspaceSnapshot {
            buffers: [
                sig(&self.order),
                sig(&self.bypass_indices),
                sig(&self.bf_indices),
                sig(&self.bf_active),
                sig(&self.aamm),
                sig(&self.sortbuf),
                sig(&self.sort_scratch),
                sig(&self.act_xmax),
                sig(&self.act_xmax_f64),
                sig(&self.act_ymin),
                sig(&self.act_ymax),
                sig(&self.act_zmin),
                sig(&self.act_zmax),
                sig(&self.act_id),
                sig(&self.act_passive),
                sig(&self.raw_pairs),
                sig(&self.pair_scratch),
                sig(&self.merged),
                sig(&self.geom_lookup),
                self.mid_phase.buffer_signature(),
            ],
        }
    }

    /// Capture `(as_ptr, capacity)` of the explicit-pair geom lookup buffer.
    #[inline]
    #[must_use]
    pub fn geom_lookup_signature(&self) -> (usize, usize) {
        sig(&self.geom_lookup)
    }

    fn prepare_sap_buffers(&mut self, n: usize) {
        self.aamm.clear();
        self.aamm.resize(n * 6, 0.0);
        self.sortbuf.clear();
        self.sortbuf.resize(n, SapEndpoint::default());
        self.sort_scratch.clear();
        self.sort_scratch.resize(n, SapEndpoint::default());
        self.act_xmax.clear();
        self.act_xmax.resize(n, 0.0);
        self.act_xmax_f64.clear();
        self.act_xmax_f64.resize(n, 0.0);
        self.act_ymin.clear();
        self.act_ymin.resize(n, 0.0);
        self.act_ymax.clear();
        self.act_ymax.resize(n, 0.0);
        self.act_zmin.clear();
        self.act_zmin.resize(n, 0.0);
        self.act_zmax.clear();
        self.act_zmax.resize(n, 0.0);
        self.act_id.clear();
        self.act_id.resize(n, 0);
        self.act_passive.clear();
        self.act_passive.resize(n, false);
    }
}

#[inline]
fn reserve_to<T>(v: &mut Vec<T>, target: usize) {
    if v.capacity() < target {
        v.reserve(target - v.capacity());
    }
}

#[inline]
fn sig<T>(v: &Vec<T>) -> (usize, usize) {
    (v.as_ptr() as usize, v.capacity())
}

/// Sort canonical `(hi, lo)` pairs using 4-pass 8-bit LSD radix sort when
/// `n >= 128` and all IDs fit in `u16`, otherwise `sort_unstable` (zero alloc).
fn sort_and_dedup_pairs(pairs: &mut Vec<CanonicalPair>, scratch: &mut Vec<CanonicalPair>) {
    let n = pairs.len();
    if n <= 1 {
        return;
    }
    let max_id = pairs.iter().fold(0u32, |acc, p| acc.max(p.hi).max(p.lo));
    if n >= PAIR_RADIX_MIN && max_id <= u32::from(u16::MAX) {
        scratch.clear();
        scratch.resize(n, CanonicalPair::default());
        let mut cnt = [[0usize; RADIX_BUCKETS]; 4];
        for p in pairs.iter() {
            cnt[0][(p.lo & 0xFF) as usize] += 1;
            cnt[1][((p.lo >> 8) & 0xFF) as usize] += 1;
            cnt[2][(p.hi & 0xFF) as usize] += 1;
            cnt[3][((p.hi >> 8) & 0xFF) as usize] += 1;
        }
        let p0 = pairs[0];
        let b0 = [
            (p0.lo & 0xFF) as usize,
            ((p0.lo >> 8) & 0xFF) as usize,
            (p0.hi & 0xFF) as usize,
            ((p0.hi >> 8) & 0xFF) as usize,
        ];
        let mut src_is_pairs = true;
        for (pass, hist) in cnt.iter_mut().enumerate() {
            if hist[b0[pass]] == n {
                continue;
            }
            exclusive_prefix_sum(hist);
            let (src, dst) = if src_is_pairs {
                (&pairs[..n], &mut scratch[..n])
            } else {
                (&scratch[..n], &mut pairs[..n])
            };
            for &item in src {
                let bucket = match pass {
                    0 => (item.lo & 0xFF) as usize,
                    1 => ((item.lo >> 8) & 0xFF) as usize,
                    2 => (item.hi & 0xFF) as usize,
                    _ => ((item.hi >> 8) & 0xFF) as usize,
                };
                let idx = hist[bucket];
                hist[bucket] = idx + 1;
                dst[idx] = item;
            }
            src_is_pairs = !src_is_pairs;
        }
        if !src_is_pairs {
            pairs.copy_from_slice(&scratch[..n]);
        }
    } else {
        pairs.sort_unstable();
    }
    pairs.dedup();
}

/// Validate a geom's shape, pose, margin, and gap.
#[inline]
fn validate_geom_fields(
    shape: &SapGeomShape,
    pose: &ColliderPose,
    margin: f64,
    gap: f64,
    validate_poses: bool,
    body_index: usize,
    geom_index: usize,
) -> Result<(), SapError> {
    if let Err(reason) = shape.validate() {
        return Err(SapError::InvalidInput {
            body_index,
            geom_index: Some(geom_index),
            reason,
        });
    }
    if !margin.is_finite() || margin < 0.0 {
        return Err(SapError::InvalidInput {
            body_index,
            geom_index: Some(geom_index),
            reason: "margin must be finite and nonnegative",
        });
    }
    if !gap.is_finite() || gap < 0.0 {
        return Err(SapError::InvalidInput {
            body_index,
            geom_index: Some(geom_index),
            reason: "gap must be finite and nonnegative",
        });
    }
    if validate_poses {
        if pose.validate().is_err() {
            return Err(SapError::InvalidInput {
                body_index,
                geom_index: Some(geom_index),
                reason: "pose must be finite, orthonormal, and proper (det +1)",
            });
        }
    } else if !pose.position.iter().all(|v| v.is_finite())
        || !pose
            .rotation
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()))
    {
        return Err(SapError::InvalidInput {
            body_index,
            geom_index: Some(geom_index),
            reason: "pose must be finite",
        });
    }
    Ok(())
}

#[inline]
fn populate_canonical_order(
    len: usize,
    body_id_at: impl Fn(usize) -> u32,
    order: &mut Vec<(u32, usize)>,
) -> Result<(), SapError> {
    if len > MAX_SWEEP_ITEMS {
        return Err(SapError::TooManyBodies {
            bodies: len,
            max: MAX_SWEEP_ITEMS,
        });
    }
    order.clear();
    let mut strictly_sorted = true;
    let mut prev_id = 0u32;
    for i in 0..len {
        let id = body_id_at(i);
        if i > 0 && id <= prev_id {
            strictly_sorted = false;
        }
        prev_id = id;
        order.push((id, i));
    }
    if !strictly_sorted {
        order.sort_unstable_by_key(|&(id, _)| id);
        for win in order.windows(2) {
            if win[0].0 == win[1].0 {
                return Err(SapError::DuplicateBodyId { body_id: win[0].0 });
            }
        }
    }
    Ok(())
}

#[inline]
fn lookup_body_slot(order: &[(u32, usize)], body_id: u32) -> Option<usize> {
    order
        .binary_search_by_key(&body_id, |&(id, _)| id)
        .ok()
        .map(|pos| order[pos].1)
}

/// Run the contiguous SoA sweep loop over `ws.aamm` and append surviving dynamic
/// body pairs into `ws.raw_pairs`, enforcing `raw_budget`.
#[allow(clippy::too_many_arguments)]
fn run_soa_sweep(
    ws: &mut SapWorkspace,
    n: usize,
    sweep_axis: usize,
    use_active_mask: bool,
    filter_at: &impl Fn(usize) -> BodyFilterState,
    filter: &CollisionFilter,
    raw_budget: usize,
    user_max_pairs: usize,
) -> Result<bool, SapError> {
    let (axis_y, axis_z) = match sweep_axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let x_min_off = sweep_axis * n;
    let x_max_off = (sweep_axis + 3) * n;
    let y_min_off = axis_y * n;
    let y_max_off = (axis_y + 3) * n;
    let z_min_off = axis_z * n;
    let z_max_off = (axis_z + 3) * n;

    let used_radix = sap_sort_endpoints(
        &mut ws.sortbuf[..n],
        &mut ws.sort_scratch[..n],
        &ws.aamm[x_min_off..x_min_off + n],
    );
    let simd = fs_simd::wide4::wide4_ops();
    let exp_mask4 = simd.sap_xmax_expired_mask4_f32;
    let yz_mask4 = simd.sap_yz_overlap_mask4_f64;

    let mut active_count = 0usize;
    for i in 0..n {
        let ep = ws.sortbuf[i];
        let id2 = ep.id as usize;
        let x2_min_f32 = ep.value;
        let x2_min_f64 = ws.aamm[x_min_off + id2];
        let x2_max_f64 = ws.aamm[x_max_off + id2];
        let x2_max_f32 = x2_max_f64 as f32;
        if x2_max_f32 < x2_min_f32 || x2_max_f64 < x2_min_f64 {
            continue;
        }
        let passive2 = use_active_mask && !ws.bf_active[id2];
        let y2_min = ws.aamm[y_min_off + id2];
        let y2_max = ws.aamm[y_max_off + id2];
        let z2_min = ws.aamm[z_min_off + id2];
        let z2_max = ws.aamm[z_max_off + id2];
        let body2_idx = ws.bf_indices[id2];
        let body2_filter = filter_at(body2_idx);

        let mut j = 0usize;
        while j + 4 <= active_count {
            let xmax4 = [
                ws.act_xmax[j],
                ws.act_xmax[j + 1],
                ws.act_xmax[j + 2],
                ws.act_xmax[j + 3],
            ];
            let expired = exp_mask4(&xmax4, x2_min_f32);
            if expired != 0 {
                let drop_slot = j + (expired.trailing_zeros() as usize);
                swap_remove_active(ws, drop_slot, &mut active_count);
                continue;
            }
            let ymin4 = [
                ws.act_ymin[j],
                ws.act_ymin[j + 1],
                ws.act_ymin[j + 2],
                ws.act_ymin[j + 3],
            ];
            let ymax4 = [
                ws.act_ymax[j],
                ws.act_ymax[j + 1],
                ws.act_ymax[j + 2],
                ws.act_ymax[j + 3],
            ];
            let zmin4 = [
                ws.act_zmin[j],
                ws.act_zmin[j + 1],
                ws.act_zmin[j + 2],
                ws.act_zmin[j + 3],
            ];
            let zmax4 = [
                ws.act_zmax[j],
                ws.act_zmax[j + 1],
                ws.act_zmax[j + 2],
                ws.act_zmax[j + 3],
            ];
            let mut mask = yz_mask4(
                &ymin4, &ymax4, &zmin4, &zmax4, y2_min, y2_max, z2_min, z2_max,
            );
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let slot = j + lane;
                if !(passive2 && ws.act_passive[slot]) {
                    let id1 = ws.act_id[slot] as usize;
                    let x1_min_f64 = ws.aamm[x_min_off + id1];
                    if !(ws.act_xmax_f64[slot] < x2_min_f64 || x2_max_f64 < x1_min_f64) {
                        let body1_idx = ws.bf_indices[id1];
                        let body1_filter = filter_at(body1_idx);
                        if filter.allows_body_pair(&body1_filter, &body2_filter) {
                            if ws.raw_pairs.len() >= raw_budget {
                                return Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
                                    max_pairs: user_max_pairs,
                                    observed_at_least: user_max_pairs.saturating_add(1),
                                }));
                            }
                            ws.raw_pairs.push(CanonicalPair::new(
                                body1_filter.body_id,
                                body2_filter.body_id,
                            ));
                        }
                    }
                }
            }
            j += 4;
        }
        while j < active_count {
            if ws.act_xmax[j] < x2_min_f32 {
                swap_remove_active(ws, j, &mut active_count);
                continue;
            }

            if !(passive2 && ws.act_passive[j])
                && !(ws.act_ymin[j] > y2_max
                    || y2_min > ws.act_ymax[j]
                    || ws.act_zmin[j] > z2_max
                    || z2_min > ws.act_zmax[j])
            {
                let id1 = ws.act_id[j] as usize;
                // Full-precision f64 refinement along sweep axis (also handles f32 ties).
                let x1_min_f64 = ws.aamm[x_min_off + id1];
                if !(ws.act_xmax_f64[j] < x2_min_f64 || x2_max_f64 < x1_min_f64) {
                    let body1_idx = ws.bf_indices[id1];
                    let body1_filter = filter_at(body1_idx);
                    if filter.allows_body_pair(&body1_filter, &body2_filter) {
                        if ws.raw_pairs.len() >= raw_budget {
                            return Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
                                max_pairs: user_max_pairs,
                                observed_at_least: user_max_pairs.saturating_add(1),
                            }));
                        }
                        ws.raw_pairs.push(CanonicalPair::new(
                            body1_filter.body_id,
                            body2_filter.body_id,
                        ));
                    }
                }
            }
            j += 1;
        }

        // Insert current box into contiguous SoA active list.
        ws.act_xmax[active_count] = x2_max_f32;
        ws.act_xmax_f64[active_count] = x2_max_f64;
        ws.act_ymin[active_count] = y2_min;
        ws.act_ymax[active_count] = y2_max;
        ws.act_zmin[active_count] = z2_min;
        ws.act_zmax[active_count] = z2_max;
        ws.act_id[active_count] = id2 as u32;
        ws.act_passive[active_count] = passive2;
        active_count += 1;
    }

    Ok(used_radix)
}

#[inline]
fn swap_remove_active(ws: &mut SapWorkspace, slot: usize, active_count: &mut usize) {
    *active_count -= 1;
    let last = *active_count;
    if slot < last {
        ws.act_xmax[slot] = ws.act_xmax[last];
        ws.act_xmax_f64[slot] = ws.act_xmax_f64[last];
        ws.act_ymin[slot] = ws.act_ymin[last];
        ws.act_ymax[slot] = ws.act_ymax[last];
        ws.act_zmin[slot] = ws.act_zmin[last];
        ws.act_zmax[slot] = ws.act_zmax[last];
        ws.act_id[slot] = ws.act_id[last];
        ws.act_passive[slot] = ws.act_passive[last];
    }
}

/// Evaluate 4-wide SAP Y/Z interval overlap bitmask (low 4 bits, bit `k` set
/// iff active slot `k` overlaps `[y2_min, y2_max] x [z2_min, z2_max]`) using
/// an explicit [`fs_simd::wide4::Wide4Ops`] table. Exact across `NaN` and `-0.0`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[must_use]
pub fn sap_yz_overlap_mask4_with_ops(
    ymin: &[f64; 4],
    ymax: &[f64; 4],
    zmin: &[f64; 4],
    zmax: &[f64; 4],
    y2_min: f64,
    y2_max: f64,
    z2_min: f64,
    z2_max: f64,
    ops: &fs_simd::wide4::Wide4Ops,
) -> u8 {
    (ops.sap_yz_overlap_mask4_f64)(ymin, ymax, zmin, zmax, y2_min, y2_max, z2_min, z2_max)
}

/// Emit always-colliding bypass pairs (`Plane`-bearing or forced bodies against
/// every other collidable body) into `ws.raw_pairs`.
fn emit_bypass_pairs(
    ws: &mut SapWorkspace,
    filter_at: &impl Fn(usize) -> BodyFilterState,
    is_bypass_at: &impl Fn(usize) -> bool,
    filter: &CollisionFilter,
    raw_budget: usize,
    user_max_pairs: usize,
) -> Result<(), SapError> {
    for bi in 0..ws.bypass_indices.len() {
        let idx1 = ws.bypass_indices[bi];
        let f1 = filter_at(idx1);
        for oi in 0..ws.order.len() {
            let idx2 = ws.order[oi].1;
            if idx1 == idx2 {
                continue;
            }
            let f2 = filter_at(idx2);
            if !f2.is_collidable() {
                continue;
            }
            // Emit bypass-vs-bypass pairs once using canonical body_id order.
            if is_bypass_at(idx2) && f1.body_id >= f2.body_id {
                continue;
            }
            if filter.allows_body_pair(&f1, &f2) {
                if ws.raw_pairs.len() >= raw_budget {
                    return Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
                        max_pairs: user_max_pairs,
                        observed_at_least: user_max_pairs.saturating_add(1),
                    }));
                }
                ws.raw_pairs
                    .push(CanonicalPair::new(f1.body_id, f2.body_id));
            }
        }
    }
    Ok(())
}

/// Covariance-aligned radix-sort SAP broad phase with reusable scratch workspace.
#[derive(Clone, Debug, Default)]
pub struct SapBroadPhase {
    config: SapConfig,
    workspace: SapWorkspace,
}

impl SapBroadPhase {
    /// Construct a broad-phase driver with `config` and an empty workspace.
    #[must_use]
    pub const fn new(config: SapConfig) -> Self {
        Self {
            config,
            workspace: SapWorkspace::new(),
        }
    }

    /// Borrow the active configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &SapConfig {
        &self.config
    }

    /// Mutably update the configuration.
    #[inline]
    pub const fn config_mut(&mut self) -> &mut SapConfig {
        &mut self.config
    }

    /// Borrow the owned reusable workspace (e.g. for [`SapWorkspace::snapshot`]).
    #[inline]
    #[must_use]
    pub const fn workspace(&self) -> &SapWorkspace {
        &self.workspace
    }

    /// Pre-allocate scratch capacity for zero-allocation warm runs.
    pub fn preallocate(
        &mut self,
        max_bodies: usize,
        max_pairs: usize,
        max_geoms: usize,
        max_bvh_depth_sum: usize,
    ) {
        self.workspace
            .preallocate(max_bodies, max_pairs, max_geoms, max_bvh_depth_sum);
    }

    /// Run body-level broad-phase detection using this instance's workspace.
    pub fn detect_body_pairs(
        &mut self,
        bodies: &[SapBodyInput<'_>],
        filter: &CollisionFilter,
        out: &mut Vec<CanonicalPair>,
    ) -> Result<SapReport, SapError> {
        Self::detect_body_pairs_into(bodies, filter, self.config, &mut self.workspace, out)
    }

    /// Run combined broad-phase + dual-BVH midphase geom-pair detection using
    /// this instance's workspace.
    pub fn detect_geom_pairs(
        &mut self,
        bodies: &[SapCompositeBody<'_>],
        filter: &CollisionFilter,
        out: &mut Vec<MidPhasePair>,
    ) -> Result<SapReport, SapError> {
        Self::detect_geom_pairs_into(bodies, filter, self.config, &mut self.workspace, out)
    }

    /// Stateless body-level broad phase writing canonical, sorted, deduplicated
    /// `(hi, lo)` pairs into `out` with zero warm heap allocations.
    ///
    /// On error (including [`SapError::BudgetExceeded`]), `out` is cleared so a
    /// truncated candidate list is never left behind.
    pub fn detect_body_pairs_into(
        bodies: &[SapBodyInput<'_>],
        filter: &CollisionFilter,
        config: SapConfig,
        ws: &mut SapWorkspace,
        out: &mut Vec<CanonicalPair>,
    ) -> Result<SapReport, SapError> {
        out.clear();

        // Validate all bodies & geoms first.
        for (bi, body) in bodies.iter().enumerate() {
            for (gi, g) in body.geoms.iter().enumerate() {
                validate_geom_fields(
                    &g.shape,
                    &g.pose,
                    g.margin,
                    g.gap,
                    config.validate_poses,
                    bi,
                    gi,
                )?;
            }
        }

        // Canonical ascending `body_id` order makes shifted covariance `p0`,
        // summation order, SapFrame, and emitted near-misses strictly invariant
        // under input permutation!
        populate_canonical_order(bodies.len(), |i| bodies[i].filter.body_id, &mut ws.order)?;

        let has_plane_at = |i: usize| -> bool {
            bodies[i].always_colliding
                || bodies[i]
                    .geoms
                    .iter()
                    .any(|g| g.shape.is_plane() && is_collidable_mask(g.contype, g.conaffinity))
        };

        ws.bypass_indices.clear();
        ws.bf_indices.clear();
        ws.bf_active.clear();
        ws.raw_pairs.clear();

        let sleep_filter = filter.sleep_filter();
        let mut active_count = 0usize;
        let mut awake_count = 0usize;
        let mut has_mocap = false;
        let mut has_asleep = false;
        let mut cov = CovAccum::new();

        for oi in 0..ws.order.len() {
            let idx = ws.order[oi].1;
            let body = &bodies[idx];
            if !body.filter.is_collidable() || body.geoms.is_empty() {
                continue;
            }
            if has_plane_at(idx) {
                ws.bypass_indices.push(idx);
                continue;
            }
            let has_bounded_collidable = body
                .geoms
                .iter()
                .any(|g| !g.shape.is_plane() && is_collidable_mask(g.contype, g.conaffinity));
            if !has_bounded_collidable {
                continue;
            }

            // Accumulate shifted covariance from bounded collidable geoms.
            for g in body.geoms {
                if !g.shape.is_plane() && is_collidable_mask(g.contype, g.conaffinity) {
                    cov.push(g.pose.position);
                }
            }

            let is_awake = body.filter.has_awake_dofs(sleep_filter);
            let is_mocap = body.filter.is_active_mocap();
            if sleep_filter && matches!(body.filter.sleep_state, super::filter::SleepState::Asleep)
            {
                has_asleep = true;
            }
            let act = body.filter.is_active_for_sap(sleep_filter);
            ws.bf_indices.push(idx);
            ws.bf_active.push(act);
            if act {
                active_count += 1;
            }
            if is_awake {
                awake_count += 1;
            }
            has_mocap |= is_mocap;
        }

        // Allow room in `raw_pairs` for dynamic pairs later dropped by `<exclude>`.
        let raw_budget = config.max_pairs.saturating_add(filter.excludes().len());
        let filter_at = |i: usize| bodies[i].filter;

        emit_bypass_pairs(
            ws,
            &filter_at,
            &has_plane_at,
            filter,
            raw_budget,
            config.max_pairs,
        )?;

        let n_sap = ws.bf_indices.len();
        let mut chosen_frame = SapFrame::IDENTITY;
        let mut sweep_axis = 0usize;
        let mut used_radix = false;

        if n_sap > 1
            && (awake_count > 0 || (has_mocap && has_asleep))
            && let Some((frame, axis)) = make_sap_frame_from_accum(&cov)
        {
            chosen_frame = frame;
            sweep_axis = axis;
            ws.prepare_sap_buffers(n_sap);

            for slot in 0..n_sap {
                let b_idx = ws.bf_indices[slot];
                if let Some((lo, hi)) = make_aamm(bodies[b_idx].geoms, &frame, false) {
                    ws.aamm[slot] = lo[0];
                    ws.aamm[n_sap + slot] = lo[1];
                    ws.aamm[2 * n_sap + slot] = lo[2];
                    ws.aamm[3 * n_sap + slot] = hi[0];
                    ws.aamm[4 * n_sap + slot] = hi[1];
                    ws.aamm[5 * n_sap + slot] = hi[2];
                } else {
                    // Empty inverted sentinel skipped in sweep loop.
                    ws.aamm[slot] = 1.0;
                    ws.aamm[3 * n_sap + slot] = -1.0;
                }
            }

            let use_active_mask = active_count < n_sap;
            used_radix = run_soa_sweep(
                ws,
                n_sap,
                axis,
                use_active_mask,
                &filter_at,
                filter,
                raw_budget,
                config.max_pairs,
            )?;
        }

        sort_and_dedup_pairs(&mut ws.raw_pairs, &mut ws.pair_scratch);

        // O(N + M) merge scan against sorted `<exclude>` and explicit `<pair>` tables.
        filter.merge_body_pairs_into(&ws.raw_pairs, &mut ws.merged);
        for m_idx in 0..ws.merged.len() {
            let entry = ws.merged[m_idx];
            let mut emit = entry.run_dynamic;
            if !emit && entry.explicit_start < entry.explicit_end {
                let first_ep = filter.explicit_pairs()[entry.explicit_start];
                let Some(slot1) = lookup_body_slot(&ws.order, entry.pair.hi) else {
                    out.clear();
                    return Err(SapError::UnknownExplicitTarget {
                        pair_index: first_ep.pair_index,
                        reason: "explicit pair references unknown body_id",
                    });
                };
                let Some(slot2) = lookup_body_slot(&ws.order, entry.pair.lo) else {
                    out.clear();
                    return Err(SapError::UnknownExplicitTarget {
                        pair_index: first_ep.pair_index,
                        reason: "explicit pair references unknown body_id",
                    });
                };
                if filter.allows_explicit_pair_sleep(&bodies[slot1].filter, &bodies[slot2].filter) {
                    emit = true;
                }
            }
            if emit {
                if out.len() >= config.max_pairs {
                    out.clear();
                    return Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
                        max_pairs: config.max_pairs,
                        observed_at_least: config.max_pairs.saturating_add(1),
                    }));
                }
                out.push(entry.pair);
            }
        }

        Ok(SapReport {
            frame: chosen_frame,
            sweep_axis,
            sap_body_count: n_sap,
            always_colliding_count: ws.bypass_indices.len(),
            pair_count: out.len(),
            used_radix_sort: used_radix,
            midphase_bypassed_count: 0,
            midphase_tree_count: 0,
        })
    }

    /// Full broad-phase + 4-layer filter + dual-BVH 6-axis OBB midphase pipeline,
    /// writing deterministically ordered [`MidPhasePair`]s into `out` with zero
    /// warm heap allocations.
    ///
    /// - Single-geom body pairs bypass dual-BVH traversal automatically.
    /// - Explicit `<pair>` overrides bypass bitmask, `<exclude>`, weld, and
    ///   parent-child filters and suppress dynamic duplicate emission for the
    ///   exact same geom pair (while other dynamic geom pairs on the same body
    ///   pair continue to be emitted unless the body pair is in `<exclude>`).
    /// - On error (including [`SapError::BudgetExceeded`]), `out` is cleared.
    pub fn detect_geom_pairs_into(
        bodies: &[SapCompositeBody<'_>],
        filter: &CollisionFilter,
        config: SapConfig,
        ws: &mut SapWorkspace,
        out: &mut Vec<MidPhasePair>,
    ) -> Result<SapReport, SapError> {
        out.clear();

        // Validate body poses and geom fields.
        for (bi, body) in bodies.iter().enumerate() {
            if config.validate_poses {
                if body.body_pose.validate().is_err() {
                    return Err(SapError::InvalidInput {
                        body_index: bi,
                        geom_index: None,
                        reason: "body_pose must be finite, orthonormal, and proper (det +1)",
                    });
                }
            } else if !body.body_pose.position.iter().all(|v| v.is_finite())
                || !body
                    .body_pose
                    .rotation
                    .iter()
                    .all(|row| row.iter().all(|v| v.is_finite()))
            {
                return Err(SapError::InvalidInput {
                    body_index: bi,
                    geom_index: None,
                    reason: "body_pose must be finite",
                });
            }
            for (gi, g) in body.geoms.iter().enumerate() {
                validate_geom_fields(
                    &g.shape,
                    &g.world_pose,
                    g.margin,
                    g.gap,
                    config.validate_poses,
                    bi,
                    gi,
                )?;
            }
        }

        populate_canonical_order(bodies.len(), |i| bodies[i].filter.body_id, &mut ws.order)?;

        // Build sorted geom lookup table only when explicit `<pair>` overrides exist.
        ws.geom_lookup.clear();
        if !filter.explicit_pairs().is_empty() {
            for (bi, body) in bodies.iter().enumerate() {
                for (gi, g) in body.geoms.iter().enumerate() {
                    ws.geom_lookup.push((g.geom_id, bi, gi));
                }
            }
            ws.geom_lookup.sort_unstable_by_key(|&(gid, _, _)| gid);
            for win in ws.geom_lookup.windows(2) {
                if win[0].0 == win[1].0 {
                    return Err(SapError::DuplicateGeomId { geom_id: win[0].0 });
                }
            }
        }

        let has_plane_at = |i: usize| -> bool {
            bodies[i].always_colliding || !bodies[i].bvh.unbounded_leaves().is_empty()
        };

        ws.bypass_indices.clear();
        ws.bf_indices.clear();
        ws.bf_active.clear();
        ws.raw_pairs.clear();

        let sleep_filter = filter.sleep_filter();
        let mut active_count = 0usize;
        let mut awake_count = 0usize;
        let mut has_mocap = false;
        let mut has_asleep = false;
        let mut cov = CovAccum::new();

        for oi in 0..ws.order.len() {
            let idx = ws.order[oi].1;
            let body = &bodies[idx];
            if !body.filter.is_collidable() || body.bvh.is_empty() {
                continue;
            }
            if has_plane_at(idx) {
                ws.bypass_indices.push(idx);
                continue;
            }
            if body.bvh.nodes().is_empty() {
                continue;
            }
            for g in body.geoms {
                if !g.shape.is_plane() && is_collidable_mask(g.contype, g.conaffinity) {
                    cov.push(g.world_pose.position);
                }
            }
            let is_awake = body.filter.has_awake_dofs(sleep_filter);
            let is_mocap = body.filter.is_active_mocap();
            if sleep_filter && matches!(body.filter.sleep_state, super::filter::SleepState::Asleep)
            {
                has_asleep = true;
            }
            let act = body.filter.is_active_for_sap(sleep_filter);
            ws.bf_indices.push(idx);
            ws.bf_active.push(act);
            if act {
                active_count += 1;
            }
            if is_awake {
                awake_count += 1;
            }
            has_mocap |= is_mocap;
        }

        // Dynamic body-pair broad phase can legitimately emit pairs whose geoms later
        // fail midphase OBB/sphere checks, so do not apply `config.max_pairs` prematurely
        // at the body level unless `raw_pairs` exceeds all possible pairs.
        let filter_at = |i: usize| bodies[i].filter;
        emit_bypass_pairs(
            ws,
            &filter_at,
            &has_plane_at,
            filter,
            usize::MAX,
            config.max_pairs,
        )?;

        let n_sap = ws.bf_indices.len();
        let mut chosen_frame = SapFrame::IDENTITY;
        let mut sweep_axis = 0usize;
        let mut used_radix = false;

        if n_sap > 1
            && (awake_count > 0 || (has_mocap && has_asleep))
            && let Some((frame, axis)) = make_sap_frame_from_accum(&cov)
        {
            chosen_frame = frame;
            sweep_axis = axis;
            ws.prepare_sap_buffers(n_sap);

            for slot in 0..n_sap {
                let b_idx = ws.bf_indices[slot];
                if let Some((lo, hi)) = make_aamm_midphase(bodies[b_idx].geoms, &frame) {
                    ws.aamm[slot] = lo[0];
                    ws.aamm[n_sap + slot] = lo[1];
                    ws.aamm[2 * n_sap + slot] = lo[2];
                    ws.aamm[3 * n_sap + slot] = hi[0];
                    ws.aamm[4 * n_sap + slot] = hi[1];
                    ws.aamm[5 * n_sap + slot] = hi[2];
                } else {
                    ws.aamm[slot] = 1.0;
                    ws.aamm[3 * n_sap + slot] = -1.0;
                }
            }

            let use_active_mask = active_count < n_sap;
            used_radix = run_soa_sweep(
                ws,
                n_sap,
                axis,
                use_active_mask,
                &filter_at,
                filter,
                usize::MAX,
                config.max_pairs,
            )?;
        }

        sort_and_dedup_pairs(&mut ws.raw_pairs, &mut ws.pair_scratch);
        filter.merge_body_pairs_into(&ws.raw_pairs, &mut ws.merged);

        let mut bypassed_count = 0usize;
        let mut tree_count = 0usize;
        let explicit_all = filter.explicit_pairs();

        for m_idx in 0..ws.merged.len() {
            let entry = ws.merged[m_idx];
            let explicit_slice = &explicit_all[entry.explicit_start..entry.explicit_end];

            // 1) Emit explicit `<pair>` overrides for this body pair first.
            for ep in explicit_slice {
                let Some((b1_idx, g1_idx)) = lookup_geom(&ws.geom_lookup, ep.geom_a) else {
                    out.clear();
                    return Err(SapError::UnknownExplicitTarget {
                        pair_index: ep.pair_index,
                        reason: "explicit pair geom_a not found in scene",
                    });
                };
                let Some((b2_idx, g2_idx)) = lookup_geom(&ws.geom_lookup, ep.geom_b) else {
                    out.clear();
                    return Err(SapError::UnknownExplicitTarget {
                        pair_index: ep.pair_index,
                        reason: "explicit pair geom_b not found in scene",
                    });
                };
                let actual_bp = CanonicalPair::new(
                    bodies[b1_idx].filter.body_id,
                    bodies[b2_idx].filter.body_id,
                );
                if actual_bp != ep.body_pair {
                    out.clear();
                    return Err(SapError::UnknownExplicitTarget {
                        pair_index: ep.pair_index,
                        reason: "explicit pair body_pair does not match geoms' owning bodies",
                    });
                }
                if !filter
                    .allows_explicit_pair_sleep(&bodies[b1_idx].filter, &bodies[b2_idx].filter)
                {
                    continue;
                }
                let g1 = &bodies[b1_idx].geoms[g1_idx];
                let g2 = &bodies[b2_idx].geoms[g2_idx];
                if g1.shape.is_plane() && g2.shape.is_plane() {
                    continue;
                }
                if config.filter_explicit_pairs_spatially {
                    let margin_eff = ep
                        .margin_override
                        .unwrap_or_else(|| g1.margin + g2.margin);
                    let gap_eff = ep.gap_override.unwrap_or_else(|| g1.gap + g2.gap);
                    let bound = margin_eff + gap_eff;
                    if !leaf_sphere_overlap(g1, g2, bound) {
                        continue;
                    }
                }
                if out.len() >= config.max_pairs {
                    out.clear();
                    return Err(SapError::BudgetExceeded(BroadPhaseBudgetExceeded {
                        max_pairs: config.max_pairs,
                        observed_at_least: config.max_pairs.saturating_add(1),
                    }));
                }
                out.push(MidPhasePair::geom_geom(
                    ep.geom_a,
                    ep.geom_b,
                    Some(ep.pair_index),
                ));
            }

            // 2) Run dynamic single-geom or dual-BVH midphase unless `<exclude>` suppressed it.
            if !entry.run_dynamic {
                continue;
            }
            let Some(b1_idx) = lookup_body_slot(&ws.order, entry.pair.hi) else {
                continue;
            };
            let Some(b2_idx) = lookup_body_slot(&ws.order, entry.pair.lo) else {
                continue;
            };
            let b1 = &bodies[b1_idx];
            let b2 = &bodies[b2_idx];
            let stats = match collide_body_trees_into(
                BodyTreeRef {
                    bvh: b1.bvh,
                    geoms: b1.geoms,
                    pose: &b1.body_pose,
                },
                BodyTreeRef {
                    bvh: b2.bvh,
                    geoms: b2.geoms,
                    pose: &b2.body_pose,
                },
                explicit_slice,
                config.max_pairs,
                &mut ws.mid_phase,
                out,
            ) {
                Ok(s) => s,
                Err(err) => {
                    out.clear();
                    return Err(SapError::from(err));
                }
            };
            if stats.bypassed_to_single_geom {
                bypassed_count += 1;
            } else {
                tree_count += 1;
            }
        }

        // Canonical total order across the entire step: (group, kind, obj1, obj2, sub1, sub2).
        sort_midphase_pairs(out);

        Ok(SapReport {
            frame: chosen_frame,
            sweep_axis,
            sap_body_count: n_sap,
            always_colliding_count: ws.bypass_indices.len(),
            pair_count: out.len(),
            used_radix_sort: used_radix,
            midphase_bypassed_count: bypassed_count,
            midphase_tree_count: tree_count,
        })
    }
}

#[inline]
fn lookup_geom(table: &[(u32, usize, usize)], geom_id: u32) -> Option<(usize, usize)> {
    table
        .binary_search_by_key(&geom_id, |&(gid, _, _)| gid)
        .ok()
        .map(|pos| (table[pos].1, table[pos].2))
}
