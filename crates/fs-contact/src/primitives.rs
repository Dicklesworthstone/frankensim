//! Symmetric analytic primitive narrowphase (bead
//! `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! The pure-geometry pieces — shapes, `SO(3)` poses, contact points and
//! frames, and the pair kernels — live in `fs-query::primitives` (L2) so
//! `fs-scene` and this crate share them without a sibling dependency. This
//! module owns the routing: an upper-triangular table in MuJoCo's shape
//! order (plane, sphere, capsule, ellipsoid, cylinder, box). A pair below
//! the diagonal is swapped onto it and every emitted contact is flipped
//! (normal and second tangent negated), so `collide(A, B)` and
//! `collide(B, A)` are exact mirror images. Two shapes of the same kind are
//! put in a deterministic order (size parameters, then pose numbers, by
//! total order) for the same reason.
//!
//! Pairs without a closed-form kernel (any ellipsoid pair except plane and
//! sphere, capsule-cylinder, cylinder-cylinder, cylinder-box) are refused
//! with [`PrimitiveContactError::NeedsGeneralConvexRoute`]: they belong to
//! the general GJK/EPA + MultiCCD route (bead `.19`), which consumes
//! [`PosedPrimitive::support_map`]. Two infinite planes have no contact
//! model.
//!
//! Nothing here allocates: contacts go into the caller's slice, which must
//! hold [`max_contacts`] for the pair (at most [`MAX_PRIMITIVE_CONTACTS`]).

use core::cmp::Ordering;

use fs_query::primitives as kernels;
pub use fs_query::primitives::{
    BOX_BOX_MAX_CONTACTS, ColliderPose, ColliderShape, ContactPoint, ContactQuery,
    MAX_PRIMITIVE_CONTACTS, PosedPrimitive, PrimitiveError, PrimitiveSupportMap, ShapeKind,
    make_contact_frame,
};

/// How a shape pair is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairRoute {
    /// A closed-form kernel emitting at most `max_contacts` contacts.
    Analytic {
        /// Output slots the kernel may fill.
        max_contacts: usize,
    },
    /// No closed form: the general convex (GJK/EPA) route is required.
    GeneralConvex,
    /// Two unbounded planes: no contact model.
    NoContactModel,
}

/// Typed narrowphase refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveContactError {
    /// Shape, pose, query or buffer admission failed.
    Geometry(PrimitiveError),
    /// The pair has no analytic kernel; route it to GJK/EPA.
    NeedsGeneralConvexRoute {
        /// Lower-ranked kind of the pair.
        first: ShapeKind,
        /// Higher-ranked kind of the pair.
        second: ShapeKind,
    },
    /// The pair has no contact model at all.
    NoContactModel {
        /// Lower-ranked kind of the pair.
        first: ShapeKind,
        /// Higher-ranked kind of the pair.
        second: ShapeKind,
    },
}

impl core::fmt::Display for PrimitiveContactError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Geometry(e) => write!(f, "primitive narrowphase refused: {e}"),
            Self::NeedsGeneralConvexRoute { first, second } => write!(
                f,
                "{}-{} has no analytic kernel; it needs the general convex (GJK/EPA) route",
                first.name(),
                second.name()
            ),
            Self::NoContactModel { first, second } => {
                write!(f, "{}-{} has no contact model", first.name(), second.name())
            }
        }
    }
}

impl core::error::Error for PrimitiveContactError {}

impl From<PrimitiveError> for PrimitiveContactError {
    fn from(e: PrimitiveError) -> Self {
        Self::Geometry(e)
    }
}

type Kernel = fn(
    &mut [ContactPoint],
    &ContactQuery,
    &PosedPrimitive,
    &PosedPrimitive,
) -> Result<usize, PrimitiveError>;

#[derive(Clone, Copy)]
struct Cell {
    route: PairRoute,
    kernel: Option<Kernel>,
}

const fn analytic(max_contacts: usize, kernel: Kernel) -> Cell {
    Cell {
        route: PairRoute::Analytic { max_contacts },
        kernel: Some(kernel),
    }
}

const GENERAL: Cell = Cell {
    route: PairRoute::GeneralConvex,
    kernel: None,
};

const NONE: Cell = Cell {
    route: PairRoute::NoContactModel,
    kernel: None,
};

/// Below-diagonal cells are never read: pairs are swapped onto the upper
/// triangle first.
const MIRROR: Cell = NONE;

/// Upper-triangular dispatch table, rows and columns in [`ShapeKind`] rank.
const TABLE: [[Cell; 6]; 6] = [
    // plane
    [
        NONE,
        analytic(1, plane_sphere),
        analytic(2, plane_capsule),
        analytic(1, plane_ellipsoid),
        analytic(4, plane_cylinder),
        analytic(4, plane_box),
    ],
    // sphere
    [
        MIRROR,
        analytic(1, sphere_sphere),
        analytic(1, sphere_capsule),
        analytic(1, sphere_ellipsoid),
        analytic(1, sphere_cylinder),
        analytic(1, sphere_box),
    ],
    // capsule
    [
        MIRROR,
        MIRROR,
        analytic(2, capsule_capsule),
        GENERAL,
        GENERAL,
        analytic(2, capsule_box),
    ],
    // ellipsoid
    [MIRROR, MIRROR, MIRROR, GENERAL, GENERAL, GENERAL],
    // cylinder
    [MIRROR, MIRROR, MIRROR, MIRROR, GENERAL, GENERAL],
    // box
    [
        MIRROR,
        MIRROR,
        MIRROR,
        MIRROR,
        MIRROR,
        analytic(BOX_BOX_MAX_CONTACTS, box_box),
    ],
];

fn cell(a: ShapeKind, b: ShapeKind) -> Cell {
    let (lo, hi) = if a.rank() <= b.rank() { (a, b) } else { (b, a) };
    TABLE[lo.rank()][hi.rank()]
}

/// How the pair `(a, b)` is resolved (symmetric in its arguments).
#[must_use]
pub fn route(a: ShapeKind, b: ShapeKind) -> PairRoute {
    cell(a, b).route
}

/// Output slots needed for the pair, or `None` without an analytic kernel.
#[must_use]
pub fn max_contacts(a: ShapeKind, b: ShapeKind) -> Option<usize> {
    match route(a, b) {
        PairRoute::Analytic { max_contacts } => Some(max_contacts),
        PairRoute::GeneralConvex | PairRoute::NoContactModel => None,
    }
}

fn lexicographic(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        match x.total_cmp(y) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

/// Deterministic order of two same-kind primitives: size parameters, then
/// pose numbers (IEEE total order).
fn same_kind_order(a: &PosedPrimitive, b: &PosedPrimitive) -> Ordering {
    match lexicographic(&a.shape().size_key(), &b.shape().size_key()) {
        Ordering::Equal => lexicographic(&a.pose().key(), &b.pose().key()),
        other => other,
    }
}

/// Contacts between two primitives, written into `out`; returns the count.
///
/// Normals point from `a` toward `b`; `distance` is signed (negative is
/// penetration) and only contacts with `distance <= query.margin` are
/// reported. Every frame `[normal, tangent1, tangent2]` is orthonormal and
/// right handed; `tangent1` follows `query.tangent_hint_world` when given
/// (wheel roller axes), else the kernel's intrinsic tangent, else the
/// default of [`make_contact_frame`].
///
/// # Errors
/// - [`PrimitiveContactError::Geometry`] for a refused query or a slice
///   shorter than [`max_contacts`] for the pair;
/// - [`PrimitiveContactError::NeedsGeneralConvexRoute`] /
///   [`PrimitiveContactError::NoContactModel`] for pairs without a kernel.
pub fn collide(
    a: &PosedPrimitive,
    b: &PosedPrimitive,
    query: &ContactQuery,
    out: &mut [ContactPoint],
) -> Result<usize, PrimitiveContactError> {
    query.validate()?;
    let swap = match a.kind().rank().cmp(&b.kind().rank()) {
        Ordering::Less => false,
        Ordering::Greater => true,
        Ordering::Equal => same_kind_order(a, b) == Ordering::Greater,
    };
    let (first, second) = if swap { (b, a) } else { (a, b) };
    let entry = cell(first.kind(), second.kind());
    let Some(kernel) = entry.kernel else {
        let (first, second) = (first.kind(), second.kind());
        return Err(match entry.route {
            PairRoute::GeneralConvex => {
                PrimitiveContactError::NeedsGeneralConvexRoute { first, second }
            }
            PairRoute::Analytic { .. } | PairRoute::NoContactModel => {
                PrimitiveContactError::NoContactModel { first, second }
            }
        });
    };
    let n = kernel(out, query, first, second)?;
    if swap {
        for contact in &mut out[..n] {
            *contact = contact.flipped();
        }
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Table entries: unpack the (already validated) shapes for each kernel.
// ---------------------------------------------------------------------------

fn mismatch(kind: ShapeKind) -> PrimitiveError {
    PrimitiveError::InvalidShape {
        kind,
        reason: "shape kind does not match its dispatch cell",
    }
}

fn sphere_radius(p: &PosedPrimitive) -> Result<f64, PrimitiveError> {
    match *p.shape() {
        ColliderShape::Sphere { radius } => Ok(radius),
        _ => Err(mismatch(p.kind())),
    }
}

fn capsule_size(p: &PosedPrimitive) -> Result<(f64, f64), PrimitiveError> {
    match *p.shape() {
        ColliderShape::Capsule {
            radius,
            half_length,
        } => Ok((radius, half_length)),
        _ => Err(mismatch(p.kind())),
    }
}

fn cylinder_size(p: &PosedPrimitive) -> Result<(f64, f64), PrimitiveError> {
    match *p.shape() {
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => Ok((radius, half_length)),
        _ => Err(mismatch(p.kind())),
    }
}

fn ellipsoid_radii(p: &PosedPrimitive) -> Result<[f64; 3], PrimitiveError> {
    match *p.shape() {
        ColliderShape::Ellipsoid { radii } => Ok(radii),
        _ => Err(mismatch(p.kind())),
    }
}

fn box_size(p: &PosedPrimitive) -> Result<[f64; 3], PrimitiveError> {
    match *p.shape() {
        ColliderShape::Box { half_extents } => Ok(half_extents),
        _ => Err(mismatch(p.kind())),
    }
}

fn plane_pose(p: &PosedPrimitive) -> Result<&ColliderPose, PrimitiveError> {
    match p.shape() {
        ColliderShape::Plane => Ok(p.pose()),
        _ => Err(mismatch(p.kind())),
    }
}

fn plane_sphere(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::plane_sphere(out, q, plane_pose(a)?, b.pose(), sphere_radius(b)?)
}

fn plane_capsule(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r, h) = capsule_size(b)?;
    kernels::plane_capsule(out, q, plane_pose(a)?, b.pose(), r, h)
}

fn plane_ellipsoid(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::plane_ellipsoid(out, q, plane_pose(a)?, b.pose(), ellipsoid_radii(b)?)
}

fn plane_cylinder(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r, h) = cylinder_size(b)?;
    kernels::plane_cylinder(out, q, plane_pose(a)?, b.pose(), r, h)
}

fn plane_box(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::plane_box(out, q, plane_pose(a)?, b.pose(), box_size(b)?)
}

fn sphere_sphere(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::sphere_sphere(
        out,
        q,
        a.pose(),
        sphere_radius(a)?,
        b.pose(),
        sphere_radius(b)?,
    )
}

fn sphere_capsule(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r, h) = capsule_size(b)?;
    kernels::sphere_capsule(out, q, a.pose(), sphere_radius(a)?, b.pose(), r, h)
}

fn sphere_ellipsoid(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::sphere_ellipsoid(
        out,
        q,
        a.pose(),
        sphere_radius(a)?,
        b.pose(),
        ellipsoid_radii(b)?,
    )
}

fn sphere_cylinder(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r, h) = cylinder_size(b)?;
    kernels::sphere_cylinder(out, q, a.pose(), sphere_radius(a)?, b.pose(), r, h)
}

fn sphere_box(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::sphere_box(out, q, a.pose(), sphere_radius(a)?, b.pose(), box_size(b)?)
}

fn capsule_capsule(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r1, h1) = capsule_size(a)?;
    let (r2, h2) = capsule_size(b)?;
    kernels::capsule_capsule(out, q, a.pose(), r1, h1, b.pose(), r2, h2)
}

fn capsule_box(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    let (r, h) = capsule_size(a)?;
    kernels::capsule_box(out, q, a.pose(), r, h, b.pose(), box_size(b)?)
}

fn box_box(
    out: &mut [ContactPoint],
    q: &ContactQuery,
    a: &PosedPrimitive,
    b: &PosedPrimitive,
) -> Result<usize, PrimitiveError> {
    kernels::box_box(out, q, a.pose(), box_size(a)?, b.pose(), box_size(b)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn posed(shape: ColliderShape, pose: ColliderPose) -> PosedPrimitive {
        PosedPrimitive::new(shape, pose).expect("admits")
    }

    #[test]
    fn primitives_table_is_symmetric_and_names_every_route() {
        let analytic_pairs = [
            (ShapeKind::Plane, ShapeKind::Sphere, 1),
            (ShapeKind::Plane, ShapeKind::Capsule, 2),
            (ShapeKind::Plane, ShapeKind::Ellipsoid, 1),
            (ShapeKind::Plane, ShapeKind::Cylinder, 4),
            (ShapeKind::Plane, ShapeKind::Box, 4),
            (ShapeKind::Sphere, ShapeKind::Sphere, 1),
            (ShapeKind::Sphere, ShapeKind::Capsule, 1),
            (ShapeKind::Sphere, ShapeKind::Ellipsoid, 1),
            (ShapeKind::Sphere, ShapeKind::Cylinder, 1),
            (ShapeKind::Sphere, ShapeKind::Box, 1),
            (ShapeKind::Capsule, ShapeKind::Capsule, 2),
            (ShapeKind::Capsule, ShapeKind::Box, 2),
            (ShapeKind::Box, ShapeKind::Box, 8),
        ];
        let mut analytic_count = 0;
        for a in ShapeKind::ALL {
            for b in ShapeKind::ALL {
                assert_eq!(route(a, b), route(b, a), "{a:?}-{b:?}");
                let expected = analytic_pairs
                    .iter()
                    .find(|(x, y, _)| (*x == a && *y == b) || (*x == b && *y == a))
                    .map(|(_, _, m)| *m);
                assert_eq!(max_contacts(a, b), expected, "{a:?}-{b:?}");
                if a.rank() <= b.rank() && expected.is_some() {
                    analytic_count += 1;
                }
                if expected.is_none() {
                    let want = if a == ShapeKind::Plane && b == ShapeKind::Plane {
                        PairRoute::NoContactModel
                    } else {
                        PairRoute::GeneralConvex
                    };
                    assert_eq!(route(a, b), want, "{a:?}-{b:?}");
                }
                if let Some(m) = expected {
                    assert!(m <= MAX_PRIMITIVE_CONTACTS);
                }
            }
        }
        assert_eq!(analytic_count, analytic_pairs.len());
    }

    #[test]
    fn primitives_swapped_pair_flips_normal_and_swaps_witnesses() {
        let plane = posed(ColliderShape::Plane, ColliderPose::IDENTITY);
        let ball = posed(
            ColliderShape::Sphere { radius: 0.5 },
            ColliderPose::from_translation([0.1, -0.2, 0.4]),
        );
        let q = ContactQuery::EXACT;
        let mut ab = [ContactPoint::ZERO; 1];
        let mut ba = [ContactPoint::ZERO; 1];
        assert_eq!(collide(&plane, &ball, &q, &mut ab), Ok(1));
        assert_eq!(collide(&ball, &plane, &q, &mut ba), Ok(1));
        assert_eq!(ab[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(ba[0].normal, [-0.0, -0.0, -1.0]);
        assert_eq!(ab[0].distance, ba[0].distance);
        assert_eq!(ab[0].witness_1(), ba[0].witness_2());
        assert_eq!(ab[0].witness_2(), ba[0].witness_1());
        assert!((ab[0].distance + 0.1).abs() < 1e-15);
    }

    #[test]
    fn primitives_same_kind_pairs_are_exact_mirrors() {
        let a = posed(
            ColliderShape::Box {
                half_extents: [0.5, 0.4, 0.3],
            },
            ColliderPose::from_quaternion([0.0, 0.0, 0.0], [0.9, 0.1, 0.2, 0.3]).expect("pose"),
        );
        let b = posed(
            ColliderShape::Box {
                half_extents: [0.5, 0.4, 0.3],
            },
            ColliderPose::from_quaternion([0.3, 0.2, 0.55], [0.8, -0.3, 0.1, 0.4]).expect("pose"),
        );
        let q = ContactQuery::new(0.01);
        let mut ab = [ContactPoint::ZERO; BOX_BOX_MAX_CONTACTS];
        let mut ba = [ContactPoint::ZERO; BOX_BOX_MAX_CONTACTS];
        let n = collide(&a, &b, &q, &mut ab).expect("collides");
        assert!(n > 0);
        assert_eq!(collide(&b, &a, &q, &mut ba), Ok(n));
        for k in 0..n {
            assert_eq!(ab[k].flipped(), ba[k]);
        }
    }

    #[test]
    fn primitives_unrouted_pairs_and_short_buffers_are_refused() {
        let ellipsoid = posed(
            ColliderShape::Ellipsoid {
                radii: [0.3, 0.2, 0.1],
            },
            ColliderPose::IDENTITY,
        );
        let cube = posed(
            ColliderShape::Box {
                half_extents: [0.2; 3],
            },
            ColliderPose::IDENTITY,
        );
        let plane = posed(ColliderShape::Plane, ColliderPose::IDENTITY);
        let mut out = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
        assert_eq!(
            collide(&cube, &ellipsoid, &ContactQuery::EXACT, &mut out),
            Err(PrimitiveContactError::NeedsGeneralConvexRoute {
                first: ShapeKind::Ellipsoid,
                second: ShapeKind::Box,
            })
        );
        assert_eq!(
            collide(&plane, &plane, &ContactQuery::EXACT, &mut out),
            Err(PrimitiveContactError::NoContactModel {
                first: ShapeKind::Plane,
                second: ShapeKind::Plane,
            })
        );
        assert_eq!(
            collide(&cube, &cube, &ContactQuery::EXACT, &mut out[..4]),
            Err(PrimitiveContactError::Geometry(
                PrimitiveError::ContactBufferTooSmall {
                    needed: 8,
                    available: 4,
                }
            ))
        );
        assert_eq!(
            collide(&cube, &plane, &ContactQuery::new(-1.0), &mut out),
            Err(PrimitiveContactError::Geometry(
                PrimitiveError::InvalidQuery {
                    reason: "margin must be finite and nonnegative",
                }
            ))
        );
    }
}
