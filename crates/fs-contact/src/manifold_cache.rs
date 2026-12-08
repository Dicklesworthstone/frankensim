//! Persistent contact manifold cache with deterministic witness migration and
//! minimal-rotation parallel transport of tangential friction impulses.
//!
//! Designed for explicit caller-owned, retry-pure time stepping:
//! - Contacts are keyed deterministically by `(geom_a, geom_b, feature_tag)`.
//! - When a rolling edge or corner changes `feature_tag`, unmatched active
//!   contacts on the same `(geom_a, geom_b)` pair fall back to canonical
//!   body-local proximity matching (tie-broken by ascending `ManifoldKey`).
//! - Cached tangential impulses `p_t` are parallel-transported from `n_old` to
//!   `n_new` via the exact minimal-angle `SO(3)` rotation `R(n_old -> n_new)`
//!   and projected onto the caller-supplied `tangent1`/`tangent2` frame so
//!   anisotropic roller/wheel frames (e.g. `±45°` mecanum or `90°` omni axes)
//!   are strictly preserved across witness migration.
//! - Transported impulses are clamped to the circular Coulomb disk or elliptic
//!   friction cone (including exact-zero single-axis friction `[mu_drive, 0.0]`).
//! - Separating witnesses (`gap > activation_tolerance` or solved `p_n <= 0`)
//!   are evicted cleanly with zero sticky ghost impulse.

#![forbid(unsafe_code)]

use core::fmt;
use fs_math::det;

/// Deterministic persistent identity of a contact witness on a geometry pair.
///
/// Ordering between `geom_a` and `geom_b` is preserved because the contact
/// normal points from `geom_b` toward `geom_a`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ManifoldKey {
    /// Receiving geometry identifier (receives positive normal impulse `+p_n * n`).
    pub geom_a: u64,
    /// Opposite geometry or environment feature identifier.
    pub geom_b: u64,
    /// Deterministic topological feature tag (face/edge/vertex index pair).
    pub feature_tag: u64,
}

impl ManifoldKey {
    /// Construct a deterministic witness key.
    #[must_use]
    pub const fn new(geom_a: u64, geom_b: u64, feature_tag: u64) -> Self {
        Self {
            geom_a,
            geom_b,
            feature_tag,
        }
    }

    /// Geometry pair ignoring `feature_tag`, used for rolling edge proximity handoff.
    #[must_use]
    pub const fn geom_pair(self) -> (u64, u64) {
        (self.geom_a, self.geom_b)
    }
}

/// Errors returned by [`ContactFrame`] or [`ContactManifoldCache`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifoldCacheError {
    /// Input scalar or vector was `NaN` or infinite.
    NonFinite(&'static str),
    /// Normal or tangent vector was degenerate, or tangent hint was parallel to normal.
    DegenerateFrame(&'static str),
    /// Invalid configuration or friction parameter.
    InvalidParameter(&'static str),
    /// Query and solved-impulse slice lengths disagreed.
    LengthMismatch {
        /// Number of queries supplied.
        queries: usize,
        /// Number of impulse vectors supplied.
        impulses: usize,
    },
    /// Active witness count exceeded `ManifoldCacheConfig::max_entries`.
    CapacityExceeded {
        /// Demanded active cache entries.
        demand: usize,
        /// Configured ceiling.
        limit: usize,
    },
}

impl fmt::Display for ManifoldCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(field) => write!(f, "non-finite manifold value: {field}"),
            Self::DegenerateFrame(reason) => write!(f, "degenerate contact frame: {reason}"),
            Self::InvalidParameter(reason) => write!(f, "invalid manifold parameter: {reason}"),
            Self::LengthMismatch { queries, impulses } => {
                write!(
                    f,
                    "manifold commit length mismatch: {queries} queries vs {impulses} impulses"
                )
            }
            Self::CapacityExceeded { demand, limit } => {
                write!(
                    f,
                    "manifold cache capacity exceeded: demand {demand} > limit {limit}"
                )
            }
        }
    }
}

impl std::error::Error for ManifoldCacheError {}

#[inline]
fn is_finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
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
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    det::hypot(det::hypot(v[0], v[1]), v[2])
}

fn normalize3(v: [f64; 3], label: &'static str) -> Result<[f64; 3], ManifoldCacheError> {
    if !is_finite3(v) {
        return Err(ManifoldCacheError::NonFinite(label));
    }
    let n = norm3(v);
    if !n.is_finite() || n <= 1.0e-15 {
        return Err(ManifoldCacheError::DegenerateFrame(label));
    }
    let out = [v[0] / n, v[1] / n, v[2] / n];
    if !is_finite3(out) {
        return Err(ManifoldCacheError::NonFinite(label));
    }
    Ok(out)
}

/// Right-handed orthonormal contact basis `(normal, tangent1, tangent2)` in
/// world coordinates (`tangent2 = normal x tangent1`).
///
/// Preserves the caller-declared primary tangent direction `tangent1` (e.g.
/// `±45°` mecanum or `90°` omni-wheel roller axis) after removing any normal
/// component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactFrame {
    /// Unit contact normal pointing from `geom_b` toward `geom_a`.
    pub normal: [f64; 3],
    /// Unit primary tangent axis (aligned with caller's tangent hint).
    pub tangent1: [f64; 3],
    /// Unit secondary tangent axis (`normal x tangent1`).
    pub tangent2: [f64; 3],
}

impl ContactFrame {
    /// Construct an orthonormal frame preserving `tangent1_hint`'s projection
    /// onto the tangent plane orthogonal to `normal`.
    pub fn from_normal_and_tangent_hint(
        normal: [f64; 3],
        tangent1_hint: [f64; 3],
    ) -> Result<Self, ManifoldCacheError> {
        let n = normalize3(normal, "contact normal")?;
        if !is_finite3(tangent1_hint) {
            return Err(ManifoldCacheError::NonFinite("tangent1_hint"));
        }
        let proj = dot3(tangent1_hint, n);
        let raw_t1 = [
            tangent1_hint[0] - proj * n[0],
            tangent1_hint[1] - proj * n[1],
            tangent1_hint[2] - proj * n[2],
        ];
        let t1 = normalize3(raw_t1, "tangent1 parallel to normal")?;
        let t2 = normalize3(cross3(n, t1), "tangent2")?;
        Ok(Self {
            normal: n,
            tangent1: t1,
            tangent2: t2,
        })
    }

    /// Construct a deterministic orthonormal frame from `normal` alone by
    /// picking the least-aligned coordinate axis (`x < y < z` tie-break).
    pub fn from_normal_canonical(normal: [f64; 3]) -> Result<Self, ManifoldCacheError> {
        let n = normalize3(normal, "contact normal")?;
        let ax = n[0].abs();
        let ay = n[1].abs();
        let az = n[2].abs();
        let hint = if ax <= ay && ax <= az {
            [1.0, 0.0, 0.0]
        } else if ay <= az {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        Self::from_normal_and_tangent_hint(n, hint)
    }

    /// Reconstruct a world-space vector from local `[normal, t1, t2]` components.
    #[must_use]
    pub fn to_world(self, local: [f64; 3]) -> [f64; 3] {
        [
            local[0] * self.normal[0] + local[1] * self.tangent1[0] + local[2] * self.tangent2[0],
            local[0] * self.normal[1] + local[1] * self.tangent1[1] + local[2] * self.tangent2[1],
            local[0] * self.normal[2] + local[1] * self.tangent1[2] + local[2] * self.tangent2[2],
        ]
    }

    /// Project a world-space vector into local `[normal, t1, t2]` components.
    #[must_use]
    pub fn to_local(self, world: [f64; 3]) -> [f64; 3] {
        [
            dot3(world, self.normal),
            dot3(world, self.tangent1),
            dot3(world, self.tangent2),
        ]
    }

    /// Verify finite unit orthonormal right-handed axes within `1e-9`.
    pub fn validate(self) -> Result<(), ManifoldCacheError> {
        if !is_finite3(self.normal) || !is_finite3(self.tangent1) || !is_finite3(self.tangent2) {
            return Err(ManifoldCacheError::NonFinite("contact frame"));
        }
        let tol = 1.0e-9;
        if (norm3(self.normal) - 1.0).abs() > tol
            || (norm3(self.tangent1) - 1.0).abs() > tol
            || (norm3(self.tangent2) - 1.0).abs() > tol
        {
            return Err(ManifoldCacheError::DegenerateFrame("non-unit frame axis"));
        }
        if dot3(self.normal, self.tangent1).abs() > tol
            || dot3(self.normal, self.tangent2).abs() > tol
            || dot3(self.tangent1, self.tangent2).abs() > tol
        {
            return Err(ManifoldCacheError::DegenerateFrame(
                "non-orthogonal frame axes",
            ));
        }
        if dot3(cross3(self.normal, self.tangent1), self.tangent2) < 1.0 - tol {
            return Err(ManifoldCacheError::DegenerateFrame("left-handed frame"));
        }
        Ok(())
    }
}

/// Apply the minimal-angle `SO(3)` rotation `R(n_old -> n_new)` to `vec`.
///
/// Uses exact, cancellation-free Rodrigues branches across the full `[0, pi]`
/// interval:
/// - `c = n_old · n_new >= 0`: `v + k x v + (k x (k x v)) / (1 + c)` (`1 + c >= 1`).
/// - `c < 0` and `||k|| > 1e-12`: `u = k / ||k||`, `v + ||k|| (u x v) + (1 - c) (u x (u x v))`
///   (`1 - c > 1`, avoiding near-antipodal `1 + c` cancellation at `179.9999°`).
/// - Antipodal (`c < 0` and `||k|| <= 1e-12`): deterministic 180° rotation
///   `2 (u · v) u - v` about the canonical least-aligned orthogonal unit axis
///   (`det(R) = +1`, preserves `||vec||`).
#[must_use]
pub fn minimal_rotation_transport(n_old: [f64; 3], n_new: [f64; 3], vec: [f64; 3]) -> [f64; 3] {
    let c = dot3(n_old, n_new);
    let k = cross3(n_old, n_new);
    if c >= 0.0 {
        let kxv = cross3(k, vec);
        let kxkxv = cross3(k, kxv);
        let inv = 1.0 / (1.0 + c);
        return [
            vec[0] + kxv[0] + kxkxv[0] * inv,
            vec[1] + kxv[1] + kxkxv[1] * inv,
            vec[2] + kxv[2] + kxkxv[2] * inv,
        ];
    }
    let sin_th = norm3(k);
    if sin_th > 1.0e-12 {
        let u = [k[0] / sin_th, k[1] / sin_th, k[2] / sin_th];
        let uxv = cross3(u, vec);
        let uxuxv = cross3(u, uxv);
        let one_minus_c = 1.0 - c;
        return [
            vec[0] + sin_th * uxv[0] + one_minus_c * uxuxv[0],
            vec[1] + sin_th * uxv[1] + one_minus_c * uxuxv[1],
            vec[2] + sin_th * uxv[2] + one_minus_c * uxuxv[2],
        ];
    }
    // Antipodal: 180-degree rotation about canonical unit axis u orthogonal to n_old.
    let ax = n_old[0].abs();
    let ay = n_old[1].abs();
    let az = n_old[2].abs();
    let e = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let raw_u = cross3(e, n_old);
    let un = norm3(raw_u);
    if un <= 1.0e-15 {
        return [-vec[0], -vec[1], -vec[2]];
    }
    let u = [raw_u[0] / un, raw_u[1] / un, raw_u[2] / un];
    let two_uv = 2.0 * dot3(u, vec);
    [
        two_uv * u[0] - vec[0],
        two_uv * u[1] - vec[1],
        two_uv * u[2] - vec[2],
    ]
}

/// Parallel-transport a cached tangential impulse `p_t_old = [p_t1, p_t2]` from
/// `old_frame` into `new_frame` via `R(old_frame.normal -> new_frame.normal)`,
/// expressing the result in `new_frame`'s caller-provided `(tangent1, tangent2)`
/// axes without altering `new_frame.tangent1`.
#[must_use]
pub fn parallel_transport_tangent_impulse(
    old_frame: ContactFrame,
    new_frame: ContactFrame,
    p_t_old: [f64; 2],
) -> [f64; 2] {
    if p_t_old[0] == 0.0 && p_t_old[1] == 0.0 {
        return [0.0, 0.0];
    }
    let world_old = [
        p_t_old[0] * old_frame.tangent1[0] + p_t_old[1] * old_frame.tangent2[0],
        p_t_old[0] * old_frame.tangent1[1] + p_t_old[1] * old_frame.tangent2[1],
        p_t_old[0] * old_frame.tangent1[2] + p_t_old[1] * old_frame.tangent2[2],
    ];
    let world_rot = minimal_rotation_transport(old_frame.normal, new_frame.normal, world_old);
    [
        dot3(world_rot, new_frame.tangent1),
        dot3(world_rot, new_frame.tangent2),
    ]
}

/// Non-associated Coulomb tangential impulse bound expressed in the contact's
/// `(tangent1, tangent2)` axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FrictionBound {
    /// Isotropic circular Coulomb disk `hypot(p_t1, p_t2) <= mu * p_n`.
    Circular {
        /// Nonnegative friction coefficient `mu >= 0`.
        mu: f64,
    },
    /// Principal-axis elliptic cone `(p_t1/(mu1*p_n))^2 + (p_t2/(mu2*p_n))^2 <= 1`,
    /// aligned with the caller's `(tangent1, tangent2)` frame.
    ///
    /// Supports exact-zero single-axis friction (e.g. `[mu_drive, 0.0]` for
    /// mecanum `±45°` or omni `90°` free-rolling rollers), strictly zeroing
    /// the free-slip component without adding artificial lateral compliance.
    Elliptic {
        /// Nonnegative principal friction coefficients `[mu_t1, mu_t2]`.
        mu: [f64; 2],
    },
}

impl FrictionBound {
    /// Validate finite nonnegative friction coefficients.
    pub fn validate(self) -> Result<(), ManifoldCacheError> {
        match self {
            Self::Circular { mu } => {
                if !mu.is_finite() {
                    return Err(ManifoldCacheError::NonFinite("friction mu"));
                }
                if mu < 0.0 {
                    return Err(ManifoldCacheError::InvalidParameter("negative friction mu"));
                }
                Ok(())
            }
            Self::Elliptic { mu } => {
                if !mu[0].is_finite() || !mu[1].is_finite() {
                    return Err(ManifoldCacheError::NonFinite("elliptic friction mu"));
                }
                if mu[0] < 0.0 || mu[1] < 0.0 {
                    return Err(ManifoldCacheError::InvalidParameter(
                        "negative elliptic friction mu",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Returns `true` when both tangent directions share the same scalar coefficient.
    #[must_use]
    pub fn isotropic_mu(self) -> Option<f64> {
        match self {
            Self::Circular { mu } => Some(mu),
            Self::Elliptic { mu } if mu[0] == mu[1] => Some(mu[0]),
            Self::Elliptic { .. } => None,
        }
    }

    /// Clamp tangential impulse `p_t` into the admissible cone at normal
    /// impulse `p_n`. Returns `(clamped_pt, was_clamped)`.
    #[must_use]
    pub fn clamp_tangent(self, p_n: f64, p_t: [f64; 2]) -> ([f64; 2], bool) {
        if !(p_n.is_finite() && p_t[0].is_finite() && p_t[1].is_finite()) || p_n <= 0.0 {
            let changed = p_t[0] != 0.0 || p_t[1] != 0.0;
            return ([0.0, 0.0], changed);
        }
        match self {
            Self::Circular { mu } => {
                let radius = mu * p_n;
                if radius <= 0.0 {
                    let changed = p_t[0] != 0.0 || p_t[1] != 0.0;
                    return ([0.0, 0.0], changed);
                }
                let mag = det::hypot(p_t[0], p_t[1]);
                if mag <= radius {
                    (p_t, false)
                } else {
                    let s = radius / mag;
                    ([p_t[0] * s, p_t[1] * s], true)
                }
            }
            Self::Elliptic { mu } => {
                let r1 = mu[0] * p_n;
                let r2 = mu[1] * p_n;
                match (r1 <= 0.0, r2 <= 0.0) {
                    (true, true) => {
                        let changed = p_t[0] != 0.0 || p_t[1] != 0.0;
                        ([0.0, 0.0], changed)
                    }
                    (false, true) => {
                        let c1 = p_t[0].clamp(-r1, r1);
                        let changed = c1.to_bits() != p_t[0].to_bits() || p_t[1] != 0.0;
                        ([c1, 0.0], changed)
                    }
                    (true, false) => {
                        let c2 = p_t[1].clamp(-r2, r2);
                        let changed = p_t[0] != 0.0 || c2.to_bits() != p_t[1].to_bits();
                        ([0.0, c2], changed)
                    }
                    (false, false) => {
                        let gauge = det::hypot(p_t[0] / r1, p_t[1] / r2);
                        if gauge <= 1.0 {
                            (p_t, false)
                        } else {
                            let inv = 1.0 / gauge;
                            ([p_t[0] * inv, p_t[1] * inv], true)
                        }
                    }
                }
            }
        }
    }
}

/// Configuration for [`ContactManifoldCache`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ManifoldCacheConfig {
    /// Maximum body-local distance `max(||Δp_a||, ||Δp_b||)` [m] for matching
    /// an unmatched active contact to an unclaimed cached witness on the same
    /// `(geom_a, geom_b)` pair when `feature_tag` changes across a rolling edge.
    pub proximity_tolerance_m: f64,
    /// Minimum body-local point shift [m] that classifies a matched witness as
    /// migrated (`migrated_witness_count += 1`).
    pub migration_distance_epsilon_m: f64,
    /// Minimum Euclidean normal change `||n_new - n_old||` that classifies a
    /// matched witness as migrated (`migrated_witness_count += 1`).
    pub normal_rotation_epsilon: f64,
    /// Hard deterministic ceiling on retained cached witnesses.
    pub max_entries: usize,
}

impl Default for ManifoldCacheConfig {
    fn default() -> Self {
        Self {
            proximity_tolerance_m: 0.025,
            migration_distance_epsilon_m: 1.0e-12,
            normal_rotation_epsilon: 1.0e-12,
            max_entries: 4096,
        }
    }
}

impl ManifoldCacheConfig {
    /// Validate configuration parameters.
    pub fn validate(self) -> Result<(), ManifoldCacheError> {
        if !self.proximity_tolerance_m.is_finite()
            || !self.migration_distance_epsilon_m.is_finite()
            || !self.normal_rotation_epsilon.is_finite()
        {
            return Err(ManifoldCacheError::NonFinite("ManifoldCacheConfig"));
        }
        if self.proximity_tolerance_m < 0.0
            || self.migration_distance_epsilon_m < 0.0
            || self.normal_rotation_epsilon < 0.0
            || self.max_entries == 0
        {
            return Err(ManifoldCacheError::InvalidParameter(
                "ManifoldCacheConfig tolerances must be >= 0 and max_entries >= 1",
            ));
        }
        Ok(())
    }
}

/// One retained contact witness stored inside [`ContactManifoldCache`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedWitness {
    /// Deterministic `(geom_a, geom_b, feature_tag)` key.
    pub key: ManifoldKey,
    /// Body-local contact witness position on `geom_a`, in metres.
    pub local_point_a: [f64; 3],
    /// Body-local (or world for static environment) witness on `geom_b`, in metres.
    pub local_point_b: [f64; 3],
    /// World contact frame in which `impulse` was solved.
    pub frame_world: ContactFrame,
    /// Cached impulse `[p_n, p_t1, p_t2]` in `frame_world`, in N s.
    pub impulse: [f64; 3],
    /// Consecutive active steps this witness (including migrated lineage) has persisted.
    pub age_steps: u64,
}

/// Caller query for one candidate contact in the current step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WitnessQuery {
    /// Deterministic `(geom_a, geom_b, feature_tag)` identity.
    pub key: ManifoldKey,
    /// Signed normal gap `gap` [m]; contacts with `gap <= activation_tolerance` are active.
    pub gap: f64,
    /// Nonnegative activation tolerance [m].
    pub activation_tolerance: f64,
    /// Body-local witness point on `geom_a`, in metres.
    pub local_point_a: [f64; 3],
    /// Body-local (or world for static env) witness point on `geom_b`, in metres.
    pub local_point_b: [f64; 3],
    /// Current world contact frame (caller's `tangent1` is strictly preserved).
    pub frame_world: ContactFrame,
    /// Current friction bound (circular or elliptic, incl. `[mu_drive, 0.0]`).
    pub friction: FrictionBound,
}

impl WitnessQuery {
    /// Returns `true` when this query is active (`gap <= activation_tolerance`).
    #[must_use]
    pub fn is_active(self) -> bool {
        self.gap <= self.activation_tolerance
    }

    fn validate(self) -> Result<(), ManifoldCacheError> {
        if !self.gap.is_finite()
            || !self.activation_tolerance.is_finite()
            || !is_finite3(self.local_point_a)
            || !is_finite3(self.local_point_b)
        {
            return Err(ManifoldCacheError::NonFinite("WitnessQuery"));
        }
        if self.activation_tolerance < 0.0 {
            return Err(ManifoldCacheError::InvalidParameter(
                "negative activation_tolerance",
            ));
        }
        self.frame_world.validate()?;
        self.friction.validate()?;
        Ok(())
    }
}

/// How an individual [`WitnessQuery`] matched against [`ContactManifoldCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifoldMatchKind {
    /// Matched by exact `(geom_a, geom_b, feature_tag)` with stationary witness and normal.
    ExactStationary,
    /// Matched by exact key, with rolling local-point shift or normal rotation transported.
    ExactMigrated,
    /// Matched by body-local proximity on the same `(geom_a, geom_b)` after `feature_tag` changed.
    ProximityMigrated,
    /// No prior witness matched; cold-seeded with `[0.0; 3]`.
    New,
    /// Contact separated (`gap > activation_tolerance`); cold-seeded with `[0.0; 3]`.
    Separated,
}

/// Non-mutating lookup receipt returned by [`ContactManifoldCache::query_seeds`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ManifoldQueryReceipt {
    /// Parallel-transported, cone-clamped impulse seeds `[p_n, p_t1, p_t2]` in caller query order.
    pub seeds: Vec<[f64; 3]>,
    /// Match classification per query, in caller order.
    pub match_kinds: Vec<ManifoldMatchKind>,
    /// Previous `age_steps` of matched witness (`0` for `New` / `Separated`), in caller order.
    pub matched_ages: Vec<u64>,
    /// Number of active queries matching an exact `ManifoldKey` (stationary or migrated).
    pub exact_match_count: usize,
    /// Number of active queries whose witness shifted locally, rotated normal, or changed `feature_tag`.
    pub migrated_witness_count: usize,
    /// Number of transported tangential impulses clamped to the circular/elliptic friction bound.
    pub clamped_tangent_count: usize,
    /// Number of active queries with no prior cached witness.
    pub new_witness_count: usize,
    /// Number of previously cached entries unclaimed by any active query (evicted on separation/loss).
    pub evicted_count: usize,
}

/// Summary receipt returned when producing the next [`ContactManifoldCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ManifoldCommitReceipt {
    /// Entries retained in the returned cache (active with solved `p_n > 0`).
    pub retained_count: usize,
    /// Entries from the prior cache evicted due to separation, disappearance, or `p_n <= 0`.
    pub evicted_count: usize,
    /// Exact-key matches carried forward.
    pub exact_match_count: usize,
    /// Witness migrations carried forward (local shift, normal rotation, or proximity handoff).
    pub migrated_witness_count: usize,
    /// Fresh active witnesses inserted with `age_steps = 1`.
    pub inserted_count: usize,
}

/// Pure, caller-owned, deterministic persistent contact manifold cache.
///
/// Entries are kept strictly sorted by [`ManifoldKey`]. All query and commit
/// methods have non-mutating variants (`query_seeds`, `commit_next`) so time
/// steppers remain strictly retry-pure with zero hidden mutable state.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactManifoldCache {
    config: ManifoldCacheConfig,
    entries: Vec<CachedWitness>,
}

impl Default for ContactManifoldCache {
    fn default() -> Self {
        Self {
            config: ManifoldCacheConfig::default(),
            entries: Vec::new(),
        }
    }
}

impl ContactManifoldCache {
    /// Create an empty cache with validated configuration.
    pub fn new(config: ManifoldCacheConfig) -> Result<Self, ManifoldCacheError> {
        config.validate()?;
        Ok(Self {
            config,
            entries: Vec::new(),
        })
    }

    /// Borrow the cache configuration.
    #[must_use]
    pub const fn config(&self) -> ManifoldCacheConfig {
        self.config
    }

    /// Number of currently cached active witnesses.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no witnesses are cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inspect all cached witnesses in deterministic ascending [`ManifoldKey`] order.
    #[must_use]
    pub fn entries(&self) -> &[CachedWitness] {
        &self.entries
    }

    /// Look up a cached witness by exact key.
    #[must_use]
    pub fn get(&self, key: ManifoldKey) -> Option<&CachedWitness> {
        self.entries
            .binary_search_by_key(&key, |e| e.key)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    /// Clear all cached witnesses in place.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Perform deterministic 2-pass matching, minimal-rotation parallel
    /// transport, and circular/elliptic friction clamping **without mutating
    /// `self`** (retry-pure).
    pub fn query_seeds(
        &self,
        queries: &[WitnessQuery],
    ) -> Result<ManifoldQueryReceipt, ManifoldCacheError> {
        for q in queries {
            q.validate()?;
        }
        let n = queries.len();
        let mut receipt = ManifoldQueryReceipt {
            seeds: vec![[0.0; 3]; n],
            match_kinds: vec![ManifoldMatchKind::New; n],
            matched_ages: vec![0; n],
            ..ManifoldQueryReceipt::default()
        };
        let mut claimed = vec![false; self.entries.len()];
        let mut matched_entry: Vec<Option<(usize, bool)>> = vec![None; n]; // (entry_idx, is_exact)

        // Canonical processing order by (ManifoldKey, original_index) so matching
        // is completely independent of caller slice ordering even on duplicate keys.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| queries[a].key.cmp(&queries[b].key).then(a.cmp(&b)));

        // Pass 1: exact (geom_a, geom_b, feature_tag) matches for active queries.
        for &qi in &order {
            let q = queries[qi];
            if !q.is_active() {
                receipt.match_kinds[qi] = ManifoldMatchKind::Separated;
                continue;
            }
            if let Ok(ei) = self.entries.binary_search_by_key(&q.key, |e| e.key)
                && !claimed[ei]
            {
                claimed[ei] = true;
                matched_entry[qi] = Some((ei, true));
            }
        }

        // Pass 2: proximity tie-break on same (geom_a, geom_b) pair for rolling
        // feature-tag transitions (minimizing dist_a^2 + dist_b^2, tie-broken by key).
        let prox = self.config.proximity_tolerance_m;
        if prox > 0.0 {
            for &qi in &order {
                let q = queries[qi];
                if !q.is_active() || matched_entry[qi].is_some() {
                    continue;
                }
                let pair = q.key.geom_pair();
                let mut best: Option<(usize, f64)> = None;
                for (ei, entry) in self.entries.iter().enumerate() {
                    if claimed[ei] || entry.key.geom_pair() != pair {
                        continue;
                    }
                    let da = norm3(sub3(q.local_point_a, entry.local_point_a));
                    let db = norm3(sub3(q.local_point_b, entry.local_point_b));
                    if da <= prox && db <= prox {
                        let score = da * da + db * db;
                        let better = match best {
                            None => true,
                            Some((best_ei, best_score)) => {
                                score < best_score
                                    || (score == best_score
                                        && entry.key < self.entries[best_ei].key)
                            }
                        };
                        if better {
                            best = Some((ei, score));
                        }
                    }
                }
                if let Some((ei, _)) = best {
                    claimed[ei] = true;
                    matched_entry[qi] = Some((ei, false));
                }
            }
        }

        let d_eps = self.config.migration_distance_epsilon_m;
        let n_eps = self.config.normal_rotation_epsilon;
        for qi in 0..n {
            let q = queries[qi];
            if !q.is_active() {
                continue;
            }
            let Some((ei, is_exact)) = matched_entry[qi] else {
                receipt.match_kinds[qi] = ManifoldMatchKind::New;
                receipt.new_witness_count += 1;
                continue;
            };
            let prev = self.entries[ei];
            receipt.matched_ages[qi] = prev.age_steps;
            let transported_pt = parallel_transport_tangent_impulse(
                prev.frame_world,
                q.frame_world,
                [prev.impulse[1], prev.impulse[2]],
            );
            let pn = if prev.impulse[0].is_finite() && prev.impulse[0] > 0.0 {
                prev.impulse[0]
            } else {
                0.0
            };
            let (clamped_pt, was_clamped) = q.friction.clamp_tangent(pn, transported_pt);
            if was_clamped {
                receipt.clamped_tangent_count += 1;
            }
            receipt.seeds[qi] = [pn, clamped_pt[0], clamped_pt[1]];

            if is_exact {
                receipt.exact_match_count += 1;
                let da = norm3(sub3(q.local_point_a, prev.local_point_a));
                let db = norm3(sub3(q.local_point_b, prev.local_point_b));
                let dn = norm3(sub3(q.frame_world.normal, prev.frame_world.normal));
                if da > d_eps || db > d_eps || dn > n_eps {
                    receipt.match_kinds[qi] = ManifoldMatchKind::ExactMigrated;
                    receipt.migrated_witness_count += 1;
                } else {
                    receipt.match_kinds[qi] = ManifoldMatchKind::ExactStationary;
                }
            } else {
                receipt.match_kinds[qi] = ManifoldMatchKind::ProximityMigrated;
                receipt.migrated_witness_count += 1;
            }
        }

        receipt.evicted_count = claimed.iter().filter(|&&c| !c).count();
        Ok(receipt)
    }

    /// Return the next [`ContactManifoldCache`] after solving `queries` to
    /// `solved_impulses`, **without mutating `self`** (retry-pure).
    ///
    /// Separated queries (`gap > activation_tolerance`) and zero/non-positive
    /// normal impulses (`p_n <= 0`) are evicted cleanly (zero sticky ghost
    /// impulse). If duplicate `ManifoldKey`s appear in `queries`, the active
    /// entry with larger `p_n` wins deterministically.
    pub fn commit_next(
        &self,
        queries: &[WitnessQuery],
        solved_impulses: &[[f64; 3]],
    ) -> Result<(Self, ManifoldCommitReceipt), ManifoldCacheError> {
        if queries.len() != solved_impulses.len() {
            return Err(ManifoldCacheError::LengthMismatch {
                queries: queries.len(),
                impulses: solved_impulses.len(),
            });
        }
        let query_receipt = self.query_seeds(queries)?;
        for &imp in solved_impulses {
            if !is_finite3(imp) {
                return Err(ManifoldCacheError::NonFinite("solved impulse"));
            }
        }
        let mut next_entries: Vec<CachedWitness> = Vec::new();
        let mut commit = ManifoldCommitReceipt {
            evicted_count: query_receipt.evicted_count,
            ..ManifoldCommitReceipt::default()
        };

        for (qi, (&q, &imp)) in queries.iter().zip(solved_impulses).enumerate() {
            let kind = query_receipt.match_kinds[qi];
            if !q.is_active() || imp[0] <= 0.0 {
                if matches!(
                    kind,
                    ManifoldMatchKind::ExactStationary
                        | ManifoldMatchKind::ExactMigrated
                        | ManifoldMatchKind::ProximityMigrated
                ) {
                    commit.evicted_count += 1;
                }
                continue;
            }
            let (clamped_pt, _) = q.friction.clamp_tangent(imp[0], [imp[1], imp[2]]);
            let age_steps = query_receipt.matched_ages[qi].saturating_add(1);
            match kind {
                ManifoldMatchKind::ExactStationary => commit.exact_match_count += 1,
                ManifoldMatchKind::ExactMigrated => {
                    commit.exact_match_count += 1;
                    commit.migrated_witness_count += 1;
                }
                ManifoldMatchKind::ProximityMigrated => commit.migrated_witness_count += 1,
                ManifoldMatchKind::New => commit.inserted_count += 1,
                ManifoldMatchKind::Separated => {}
            }
            next_entries.push(CachedWitness {
                key: q.key,
                local_point_a: q.local_point_a,
                local_point_b: q.local_point_b,
                frame_world: q.frame_world,
                impulse: [imp[0], clamped_pt[0], clamped_pt[1]],
                age_steps,
            });
        }

        // Canonical ascending key order; deduplicate duplicate keys deterministically.
        next_entries.sort_unstable_by(|a, b| a.key.cmp(&b.key));
        let mut deduped: Vec<CachedWitness> = Vec::with_capacity(next_entries.len());
        for entry in next_entries {
            if let Some(last) = deduped.last_mut()
                && last.key == entry.key
            {
                if entry.impulse[0] > last.impulse[0] {
                    *last = entry;
                }
                continue;
            }
            deduped.push(entry);
        }
        if deduped.len() > self.config.max_entries {
            return Err(ManifoldCacheError::CapacityExceeded {
                demand: deduped.len(),
                limit: self.config.max_entries,
            });
        }
        commit.retained_count = deduped.len();
        Ok((
            Self {
                config: self.config,
                entries: deduped,
            },
            commit,
        ))
    }

    /// In-place convenience wrapper around [`Self::commit_next`].
    pub fn commit_in_place(
        &mut self,
        queries: &[WitnessQuery],
        solved_impulses: &[[f64; 3]],
    ) -> Result<ManifoldCommitReceipt, ManifoldCacheError> {
        let (next, receipt) = self.commit_next(queries, solved_impulses)?;
        *self = next;
        Ok(receipt)
    }
}
