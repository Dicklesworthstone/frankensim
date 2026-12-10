//! Symmetric general-convex narrowphase adapter wiring `fs-query`'s
//! [`ConvexHull`], shrunk-core GJK/EPA ([`ccd_query`]), and MultiCCD patch
//! clipping ([`multi_contact_patch`], [`plane_convex_contacts`]) into
//! `fs-contact`.
//!
//! Completes every pair marked `GeneralConvex` in [`crate::primitives`]
//! (`Capsule–Ellipsoid`, `Capsule–Cylinder`, `Ellipsoid–Ellipsoid`,
//! `Ellipsoid–Cylinder`, `Ellipsoid–Box`, `Cylinder–Cylinder`, `Cylinder–Box`)
//! and adds `ConvexHull` and `HFieldPrism` (including `Plane–Hull` and
//! `Plane–HFieldPrism`) with bit-deterministic argument-swap symmetry and zero
//! warm heap allocations via caller-owned [`GjkEpaScratch`].
#![forbid(unsafe_code)]

use core::cmp::Ordering;
use core::fmt;

use crate::primitives::{self, PairRoute, PrimitiveContactError};
use fs_evidence::NumericalKind;
pub use fs_query::gjk_epa::{
    CcdConfig, CcdWarmStart, ConvexGeom, DEFAULT_CCD_ITERATIONS, DEFAULT_CCD_TOLERANCE, EpaStatus,
    GjkEpaError, GjkEpaScratch, HausdorffConfig, HausdorffResult, MAX_EPA_ITERATIONS, PosedConvex,
    directed_hausdorff_convex, fix_convex_contact_normal,
};
pub use fs_query::hull::{ConvexHull, HullEdgeBlocks4, HullError, HullPolygon};
pub use fs_query::multiccd::{
    CYLINDER_CAP_SIDES, FACE_ALIGN_COS_TOL, FACE_EDGE_SIN_TOL, MAX_MULTICCD_CONTACTS, PatchKind,
    PatchResult, PatchWitness,
};
use fs_query::multiccd::{multi_contact_patch, plane_convex_contacts};
pub use fs_query::primitives::{
    ColliderPose, ColliderShape, ContactPoint, ContactQuery, PosedPrimitive, PrimitiveError,
    make_contact_frame,
};

/// A convex collider accepted by [`collide_convex`].
#[derive(Clone, Copy, Debug)]
pub enum ConvexCollider<'a> {
    /// Any of the six analytic primitive shapes.
    Primitive(ColliderShape),
    /// A validated 3D convex hull polytope with 4-wide SoA edge blocks and `polymap`.
    Hull(&'a ConvexHull),
    /// A six-vertex triangular heightfield prism (`0..3` top CCW viewed from `+z`,
    /// `3..6` bottom triangle).
    HFieldPrism {
        /// Local prism vertices `[top0, top1, top2, bot0, bot1, bot2]`.
        vertices: [[f64; 3]; 6],
    },
}

impl<'a> ConvexCollider<'a> {
    #[inline]
    const fn rank(&self) -> usize {
        match self {
            Self::Primitive(shape) => shape.kind().rank(),
            Self::HFieldPrism { .. } => 6,
            Self::Hull(_) => 7,
        }
    }

    #[inline]
    const fn as_geom(&self) -> ConvexGeom<'a> {
        match *self {
            Self::Primitive(shape) => ConvexGeom::from_shape(shape),
            Self::Hull(hull) => ConvexGeom::Hull(hull),
            Self::HFieldPrism { vertices } => ConvexGeom::HFieldPrism { vertices },
        }
    }
}

/// A posed convex collider in world coordinates (`world = R * local + p`).
#[derive(Clone, Copy, Debug)]
pub struct PosedConvexCollider<'a> {
    /// Local shape geometry.
    pub collider: ConvexCollider<'a>,
    /// Rigid `SO(3)` world pose.
    pub pose: ColliderPose,
    /// Optional per-collider margin `[m]` (default `0.0`; pair detection margin
    /// lives on [`ContactQuery::margin`]).
    pub margin: f64,
}

impl<'a> PosedConvexCollider<'a> {
    /// Construct from a [`ConvexCollider`] and [`ColliderPose`] with zero local margin.
    #[must_use]
    pub const fn new(collider: ConvexCollider<'a>, pose: ColliderPose) -> Self {
        Self {
            collider,
            pose,
            margin: 0.0,
        }
    }

    /// Construct from an analytic [`ColliderShape`] and pose.
    #[must_use]
    pub const fn from_shape(shape: ColliderShape, pose: ColliderPose) -> Self {
        Self::new(ConvexCollider::Primitive(shape), pose)
    }

    /// Construct from an already-admitted [`PosedPrimitive`].
    #[must_use]
    pub fn from_primitive(primitive: &PosedPrimitive) -> Self {
        Self::from_shape(*primitive.shape(), *primitive.pose())
    }

    /// Construct from a [`ConvexHull`] reference and pose.
    #[must_use]
    pub const fn from_hull(hull: &'a ConvexHull, pose: ColliderPose) -> Self {
        Self::new(ConvexCollider::Hull(hull), pose)
    }

    /// Construct from a heightfield prism and pose.
    #[must_use]
    pub const fn from_hfield_prism(vertices: [[f64; 3]; 6], pose: ColliderPose) -> Self {
        Self::new(ConvexCollider::HFieldPrism { vertices }, pose)
    }

    /// Attach a nonnegative per-object margin `[m]`.
    #[must_use]
    pub const fn with_margin(mut self, margin: f64) -> Self {
        self.margin = margin;
        self
    }

    #[inline]
    const fn as_posed_convex(&self) -> PosedConvex<'a> {
        PosedConvex {
            geom: self.collider.as_geom(),
            pose: self.pose,
            margin: self.margin,
        }
    }
}

/// Solver options for [`collide_convex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneralContactConfig {
    /// Maximum GJK and EPA iterations (`1..=MAX_EPA_ITERATIONS`).
    pub max_iterations: usize,
    /// Convergence tolerance `[m]` (`> 0`, finite).
    pub tolerance: f64,
    /// Maximum contacts to emit for general-convex / MultiCCD pairs (`1..=8`).
    pub max_contacts: usize,
    /// Enable MultiCCD face-face and face-edge patch clipping (`hull4` reduction
    /// when `max_contacts <= 4`).
    pub enable_multiccd: bool,
    /// Delegate primitive pairs with a closed-form kernel to [`crate::primitives::collide`].
    ///
    /// Set to `false` to route even analytic primitive pairs through GJK/EPA + MultiCCD.
    pub prefer_analytic_primitives: bool,
    /// Refine post-EPA convex normals on smooth surfaces (`Sphere`, `Capsule`,
    /// `Ellipsoid`, and `Cylinder` barrels with the 95%/4x endcap guard) via
    /// [`fix_convex_contact_normal`] (`mjc_fixNormal`, default `true`).
    pub fix_smooth_normals: bool,
}

impl Default for GeneralContactConfig {
    fn default() -> Self {
        Self {
            max_iterations: DEFAULT_CCD_ITERATIONS,
            tolerance: DEFAULT_CCD_TOLERANCE,
            max_contacts: 4,
            enable_multiccd: true,
            prefer_analytic_primitives: true,
            fix_smooth_normals: true,
        }
    }
}

impl GeneralContactConfig {
    /// Validate configuration parameters.
    ///
    /// # Errors
    /// Returns [`GeneralContactError::InvalidConfig`].
    pub fn validate(&self) -> Result<(), GeneralContactError> {
        if self.max_iterations == 0 || self.max_iterations > MAX_EPA_ITERATIONS {
            return Err(GeneralContactError::InvalidConfig(
                "max_iterations must be in 1..=1000",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(GeneralContactError::InvalidConfig(
                "tolerance must be finite and positive",
            ));
        }
        if self.max_contacts == 0 || self.max_contacts > MAX_MULTICCD_CONTACTS {
            return Err(GeneralContactError::InvalidConfig(
                "max_contacts must be in 1..=8",
            ));
        }
        Ok(())
    }
}

/// Diagnostic receipt returned alongside emitted [`ContactPoint`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneralContactReceipt {
    /// Number of valid contacts written to `out[..count]`.
    pub count: usize,
    /// `true` when routed to a closed-form analytic primitive kernel.
    pub used_analytic: bool,
    /// `true` when shrunk-core GJK resolved the contact without running EPA.
    pub used_shrunk_core: bool,
    /// Number of GJK iterations run (`0` for analytic / plane-convex routes).
    pub gjk_iterations: usize,
    /// Number of EPA iterations run (`0` when EPA was skipped).
    pub epa_iterations: usize,
    /// Outcome status of the EPA phase.
    pub epa_status: EpaStatus,
    /// Patch feature pairing emitted by MultiCCD.
    pub patch_kind: PatchKind,
    /// Nonnegative dual gap `[m]` between upper and lower distance/depth bounds.
    pub dual_gap: f64,
    /// `true` when the iterative solver met its convergence criterion.
    pub converged: bool,
    /// Evidence authority tag (`NumericalKind::Estimate` for nominal queries).
    pub authority: NumericalKind,
    /// `true` when `(a, b)` were canonically swapped internally and contacts flipped back.
    pub swapped: bool,
}

/// Typed refusal for [`collide_convex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneralContactError {
    /// Primitive shape, pose, query, or contact buffer error.
    Geometry(PrimitiveError),
    /// Two unbounded infinite planes have no contact model.
    NoContactModel,
    /// Invalid [`GeneralContactConfig`].
    InvalidConfig(&'static str),
    /// Underlying GJK/EPA refusal (e.g. undersized scratch or invalid prism).
    Ccd(GjkEpaError),
}

impl fmt::Display for GeneralContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(e) => write!(f, "general convex narrowphase refused: {e}"),
            Self::NoContactModel => f.write_str("plane-plane pair has no contact model"),
            Self::InvalidConfig(reason) => write!(f, "invalid general contact config: {reason}"),
            Self::Ccd(e) => write!(f, "GJK/EPA failed: {e}"),
        }
    }
}

impl core::error::Error for GeneralContactError {}

impl From<PrimitiveError> for GeneralContactError {
    fn from(value: PrimitiveError) -> Self {
        Self::Geometry(value)
    }
}

impl From<GjkEpaError> for GeneralContactError {
    fn from(value: GjkEpaError) -> Self {
        match value {
            GjkEpaError::Geometry(pe) => Self::Geometry(pe),
            other => Self::Ccd(other),
        }
    }
}

/// How two [`ConvexCollider`]s will be dispatched under `prefer_analytic_primitives`.
#[must_use]
pub fn classify_pair(
    a: &ConvexCollider<'_>,
    b: &ConvexCollider<'_>,
    prefer_analytic_primitives: bool,
) -> PairRoute {
    match (a, b) {
        (
            ConvexCollider::Primitive(ColliderShape::Plane),
            ConvexCollider::Primitive(ColliderShape::Plane),
        ) => PairRoute::NoContactModel,
        (ConvexCollider::Primitive(sa), ConvexCollider::Primitive(sb))
            if prefer_analytic_primitives =>
        {
            primitives::route(sa.kind(), sb.kind())
        }
        _ => PairRoute::GeneralConvex,
    }
}

/// Symmetric zero-allocation general-convex narrowphase query.
///
/// Writes emitted [`ContactPoint`]s into `out` with `normal` pointing **from `a`
/// toward `b`** and signed `distance <= query.margin` (negative = penetration).
/// Swapping `(a, b)` produces exact mirror-image contacts (`contact.flipped()`)
/// with identical `position` and `distance`.
///
/// # Errors
/// Refuses invalid shapes, poses, query, config, plane-plane pairs, undersized
/// `out` slice, or undersized [`GjkEpaScratch`].
#[allow(clippy::too_many_lines)]
pub fn collide_convex(
    a: &PosedConvexCollider<'_>,
    b: &PosedConvexCollider<'_>,
    query: &ContactQuery,
    config: &GeneralContactConfig,
    scratch: &mut GjkEpaScratch,
    mut warm_start: Option<&mut CcdWarmStart>,
    out: &mut [ContactPoint],
) -> Result<GeneralContactReceipt, GeneralContactError> {
    query.validate()?;
    config.validate()?;
    let pa_conv = a.as_posed_convex();
    let pb_conv = b.as_posed_convex();
    pa_conv.validate()?;
    pb_conv.validate()?;

    if matches!(a.collider, ConvexCollider::Primitive(ColliderShape::Plane))
        && matches!(b.collider, ConvexCollider::Primitive(ColliderShape::Plane))
    {
        return Err(GeneralContactError::NoContactModel);
    }

    // Fast analytic primitive delegation when enabled and available (zero local margin).
    if config.prefer_analytic_primitives
        && a.margin == 0.0
        && b.margin == 0.0
        && let (ConvexCollider::Primitive(sa), ConvexCollider::Primitive(sb)) =
            (a.collider, b.collider)
        && let PairRoute::Analytic { .. } = primitives::route(sa.kind(), sb.kind())
    {
        let pp_a = PosedPrimitive::new(sa, a.pose)?;
        let pp_b = PosedPrimitive::new(sb, b.pose)?;
        let count = match primitives::collide(&pp_a, &pp_b, query, out) {
            Ok(n) => n,
            Err(PrimitiveContactError::Geometry(e)) => {
                return Err(GeneralContactError::Geometry(e));
            }
            Err(PrimitiveContactError::NoContactModel { .. }) => {
                return Err(GeneralContactError::NoContactModel);
            }
            Err(PrimitiveContactError::NeedsGeneralConvexRoute { .. }) => unreachable!(),
        };
        return Ok(GeneralContactReceipt {
            count,
            used_analytic: true,
            used_shrunk_core: false,
            gjk_iterations: 0,
            epa_iterations: 0,
            epa_status: EpaStatus::NoContact,
            patch_kind: if count == 0 {
                PatchKind::Empty
            } else if count == 1 {
                PatchKind::Single
            } else {
                PatchKind::FaceFace
            },
            dual_gap: 0.0,
            converged: true,
            authority: NumericalKind::Estimate,
            swapped: false,
        });
    }

    if out.len() < config.max_contacts {
        return Err(GeneralContactError::Geometry(
            PrimitiveError::ContactBufferTooSmall {
                needed: config.max_contacts,
                available: out.len(),
            },
        ));
    }

    // Canonical deterministic ordering for exact argument-swap symmetry.
    let swap = canonical_order(a, b) == Ordering::Greater;
    let (first, second) = if swap {
        (pb_conv, pa_conv)
    } else {
        (pa_conv, pb_conv)
    };
    if swap && let Some(ws) = warm_start.as_deref_mut() {
        swap_warm_start(ws);
    }

    let mut witnesses = [PatchWitness::default(); MAX_MULTICCD_CONTACTS];
    let patch_limit = if config.enable_multiccd {
        config.max_contacts
    } else {
        1
    };

    let receipt = if matches!(first.geom, ConvexGeom::Plane) {
        let patch = plane_convex_contacts(
            &first.pose,
            &second,
            query.margin,
            patch_limit,
            scratch,
            &mut witnesses,
        )?;
        write_contact_points(&witnesses[..patch.count], patch.normal, query, out)?;
        GeneralContactReceipt {
            count: patch.count,
            used_analytic: false,
            used_shrunk_core: false,
            gjk_iterations: 0,
            epa_iterations: 0,
            epa_status: EpaStatus::NoContact,
            patch_kind: patch.kind,
            dual_gap: 0.0,
            converged: true,
            authority: NumericalKind::Estimate,
            swapped: swap,
        }
    } else {
        let ccd_cfg = CcdConfig {
            max_iterations: config.max_iterations,
            tolerance: config.tolerance,
            dist_cutoff: query.margin,
            run_epa: true,
        };
        let mut ccd = fs_query::gjk_epa::ccd_query(
            &first,
            &second,
            &ccd_cfg,
            scratch,
            warm_start.as_deref_mut(),
        )?;
        let eff_margin = query.margin + 0.5 * (first.margin + second.margin);
        if ccd.cutoff_exceeded || ccd.distance > eff_margin + 1.0e-12 {
            GeneralContactReceipt {
                count: 0,
                used_analytic: false,
                used_shrunk_core: ccd.used_shrunk_core,
                gjk_iterations: ccd.gjk_iterations,
                epa_iterations: ccd.epa_iterations,
                epa_status: ccd.epa_status,
                patch_kind: PatchKind::Empty,
                dual_gap: ccd.dual_gap,
                converged: ccd.converged,
                authority: ccd.authority,
                swapped: swap,
            }
        } else {
            // Refine post-EPA polytope facet normals on smooth shapes (`Sphere`,
            // `Capsule`, `Ellipsoid`, `Cylinder` barrels), guarding against
            // 180-degree flips under catastrophic deep center-crossing penetration.
            if config.fix_smooth_normals && ccd.epa_status == EpaStatus::Success {
                let contact_pos = [
                    0.5 * (ccd.x1[0] + ccd.x2[0]),
                    0.5 * (ccd.x1[1] + ccd.x2[1]),
                    0.5 * (ccd.x1[2] + ccd.x2[2]),
                ];
                let refined = fix_convex_contact_normal(&first, &second, contact_pos, ccd.normal);
                let align = refined[0] * ccd.normal[0]
                    + refined[1] * ccd.normal[1]
                    + refined[2] * ccd.normal[2];
                if align > 0.0 {
                    ccd.normal = refined;
                }
            }
            if config.enable_multiccd && config.max_contacts > 1 {
                let patch = multi_contact_patch(
                    &first,
                    &second,
                    &ccd,
                    eff_margin,
                    config.max_contacts,
                    scratch,
                    &mut witnesses,
                );
                write_contact_points(&witnesses[..patch.count], patch.normal, query, out)?;
                GeneralContactReceipt {
                    count: patch.count,
                    used_analytic: false,
                    used_shrunk_core: ccd.used_shrunk_core,
                    gjk_iterations: ccd.gjk_iterations,
                    epa_iterations: ccd.epa_iterations,
                    epa_status: ccd.epa_status,
                    patch_kind: patch.kind,
                    dual_gap: ccd.dual_gap,
                    converged: ccd.converged,
                    authority: ccd.authority,
                    swapped: swap,
                }
            } else {
                witnesses[0] = PatchWitness {
                    x1: ccd.x1,
                    x2: ccd.x2,
                    distance: ccd.distance,
                };
                write_contact_points(&witnesses[..1], ccd.normal, query, out)?;
                GeneralContactReceipt {
                    count: 1,
                    used_analytic: false,
                    used_shrunk_core: ccd.used_shrunk_core,
                    gjk_iterations: ccd.gjk_iterations,
                    epa_iterations: ccd.epa_iterations,
                    epa_status: ccd.epa_status,
                    patch_kind: PatchKind::Single,
                    dual_gap: ccd.dual_gap,
                    converged: ccd.converged,
                    authority: ccd.authority,
                    swapped: swap,
                }
            }
        }
    };

    if swap {
        if let Some(ws) = warm_start.as_deref_mut() {
            swap_warm_start(ws);
        }
        for contact in &mut out[..receipt.count] {
            *contact = contact.flipped();
        }
    }
    Ok(receipt)
}

fn write_contact_points(
    witnesses: &[PatchWitness],
    normal: [f64; 3],
    query: &ContactQuery,
    out: &mut [ContactPoint],
) -> Result<(), GeneralContactError> {
    if witnesses.is_empty() {
        return Ok(());
    }
    let frame = make_contact_frame(normal, query.tangent_hint_world)?;
    for (dst, w) in out.iter_mut().zip(witnesses) {
        let position = [
            0.5 * (w.x1[0] + w.x2[0]),
            0.5 * (w.x1[1] + w.x2[1]),
            0.5 * (w.x1[2] + w.x2[2]),
        ];
        *dst = ContactPoint {
            position,
            normal: frame[0],
            tangent1: frame[1],
            tangent2: frame[2],
            distance: w.distance,
        };
    }
    Ok(())
}

fn swap_warm_start(ws: &mut CcdWarmStart) {
    core::mem::swap(&mut ws.x1, &mut ws.x2);
    core::mem::swap(&mut ws.vert_index1, &mut ws.vert_index2);
}

fn cmp_f64_slice(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        match x.total_cmp(y) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    a.len().cmp(&b.len())
}

fn canonical_order(a: &PosedConvexCollider<'_>, b: &PosedConvexCollider<'_>) -> Ordering {
    match a.collider.rank().cmp(&b.collider.rank()) {
        Ordering::Equal => {}
        other => return other,
    }
    let geom_ord = match (a.collider, b.collider) {
        (ConvexCollider::Primitive(sa), ConvexCollider::Primitive(sb)) => {
            cmp_f64_slice(&sa.size_key(), &sb.size_key())
        }
        (
            ConvexCollider::HFieldPrism { vertices: va },
            ConvexCollider::HFieldPrism { vertices: vb },
        ) => {
            let mut ord = Ordering::Equal;
            for (pa, pb) in va.iter().zip(&vb) {
                ord = cmp_f64_slice(pa, pb);
                if ord != Ordering::Equal {
                    break;
                }
            }
            ord
        }
        (ConvexCollider::Hull(ha), ConvexCollider::Hull(hb)) => ha
            .vertices()
            .len()
            .cmp(&hb.vertices().len())
            .then_with(|| ha.polygons().len().cmp(&hb.polygons().len()))
            .then_with(|| cmp_f64_slice(&ha.center(), &hb.center()))
            .then_with(|| ha.bounding_radius().total_cmp(&hb.bounding_radius()))
            .then_with(|| {
                for (va, vb) in ha.vertices().iter().zip(hb.vertices()) {
                    let o = cmp_f64_slice(va, vb);
                    if o != Ordering::Equal {
                        return o;
                    }
                }
                Ordering::Equal
            }),
        _ => Ordering::Equal,
    };
    geom_ord
        .then_with(|| a.margin.total_cmp(&b.margin))
        .then_with(|| cmp_f64_slice(&a.pose.key(), &b.pose.key()))
}
