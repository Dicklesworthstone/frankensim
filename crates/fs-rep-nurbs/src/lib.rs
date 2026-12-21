//! fs-rep-nurbs (plan §7.2): rational B-spline charts — bounded EXACT spline
//! algebra (knot insertion and degree elevation in i128 rational arithmetic,
//! so "identical before/after refinement" is provable equality rather than a
//! tolerance while every intermediate remains representable), trimmed patches with CERTIFIED point
//! classification (convex-hull winding with exact subdivision), measured
//! closest-point bracket estimates, a feature-gated outward unsigned-distance
//! enclosure for admitted surfaces with exact trim coupling, continuous segment
//! and swept-ball clearance against those surfaces, and the
//! HONEST Boolean position: route through SDF by default, refuse direct
//! B-rep Booleans without a certificate.
//!
//! Layer: L2 (MORPH). Runtime deps: `std`, fs-evidence, fs-exec, fs-geom,
//! fs-ivl, fs-math.

pub mod basis;
pub mod boolean;
/// Independent structural, topological, coverage, and Lipschitz verifier for certified NURBS charts.
pub mod certified_checker;
/// Certified outward-rounded affine-arithmetic rational NURBS unsigned distance enclosures.
pub mod certified_distance;
/// Homotopy-guarded certified signed distance classification and uniform field charts for closed NURBS shells.
pub mod certified_sign;
pub mod closest;
pub mod curve;
#[cfg(feature = "nurbs-distance")]
pub mod distance;
pub mod rat;
#[cfg(feature = "nurbs-refit")]
pub mod refit;
#[cfg(feature = "nurbs-sdf")]
pub mod sdf;
pub mod surface;
pub mod trim;

pub use basis::{
    AdmittedKnotVector, BasisRun, KnotAdmissionRun, KnotCloneRun, KnotConstructionRun,
    KnotDomainRun, KnotSpanRun, KnotVector, Scalar,
};
pub use boolean::{BooleanOp, BooleanPolicy, BooleanRefusal, boolean};
pub use closest::{
    ClosestPointRun, DistanceBracketEstimate, closest_point_curve, closest_point_curve_with_cx,
    closest_point_surface, closest_point_surface_with_cx,
};
pub use curve::{
    AdmittedNurbsCurve, CurveAdmissionRun, CurveBezierRun, CurveCloneRun, CurveConstructionRun,
    CurveDerivativesRun, CurveElevationRun, CurveEvaluationRun, CurveHomogeneousEvaluationRun,
    CurveInsertionRun, CurveRemovalRun, CurveSpanBoxesRun, NurbsCurve,
};
#[cfg(feature = "nurbs-distance")]
pub use distance::{
    SegmentDistance, SegmentDistanceBudget, SegmentDistanceRun, SegmentDistanceStop,
    SegmentDistanceWitness, SegmentDistanceWork, SurfaceDistanceBudget, SurfaceDistanceEnclosure,
    SurfaceDistanceRun, SurfaceDistanceStop, SurfaceDistanceWork, SweptBallClearance,
    TrimmedSurfaceDistance, TrimmedSurfaceDistanceRun, TrimmedSurfaceDistanceStop,
    TrimmedSurfaceDistanceWork,
};
pub use rat::Rat;
pub use surface::{
    AdmittedNurbsSurface, NurbsSurface, SurfaceAdmissionRun, SurfaceCloneRun,
    SurfaceConstructionRun, SurfaceEvaluationRun, SurfaceHomogeneousEvaluationRun,
    SurfaceInsertionRun, SurfacePartialsRun, SurfaceSpanBoxesRun,
};
pub use trim::{
    AdmittedTrimLoop, AdmittedTrimmedPatch, Classification, TrimClassificationRun, TrimLoop,
    TrimLoopAdmissionRun, TrimLoopCloneRun, TrimLoopConstructionRun, TrimLoopReversalRun,
    TrimmedPatch, TrimmedPatchAdmissionRun, TrimmedPatchCloneRun,
};

use core::fmt;

/// Crate version (compile-time stamp).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Structured spline failures (Decalogue P10).
#[derive(Debug, Clone, PartialEq)]
pub enum NurbsError {
    /// A structurally invalid spline (knot ordering, count mismatches,
    /// non-positive weights).
    Structure {
        /// Diagnosis.
        what: String,
    },
    /// A parameter-domain violation or defensive work/memory envelope refusal.
    Domain {
        /// Diagnosis.
        what: String,
    },
    /// The current execution context lacks the required geometry memory capability.
    MemoryCapability {
        /// The operation that requires a compatible lease.
        stage: &'static str,
    },
    /// Geometry storage was refused by the caller's shared memory lease.
    MemoryLease(fs_alloc::LeaseRefusal),
    /// The exact-arithmetic domain was exceeded. Fallible exact helpers return
    /// this refusal; current `Rat` operator traits cannot transport it and fail
    /// with a named panic at that boundary rather than wrapping.
    Exactness {
        /// Diagnosis.
        what: String,
    },
}

impl fmt::Display for NurbsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NurbsError::Structure { what } => write!(f, "invalid spline: {what}"),
            NurbsError::Domain { what } => write!(f, "parameter out of domain: {what}"),
            NurbsError::MemoryCapability { stage } => {
                write!(f, "{stage} requires the admitted geometry memory lease")
            }
            NurbsError::MemoryLease(refusal) => fmt::Display::fmt(refusal, f),
            NurbsError::Exactness { what } => write!(f, "exact-arithmetic overflow: {what}"),
        }
    }
}

impl std::error::Error for NurbsError {}

fn reserve_geometry_bytes(
    lease: Option<&fs_alloc::OperationMemoryLease>,
    site: &'static str,
    bytes: u128,
) -> Result<Option<fs_alloc::LeaseCharge>, NurbsError> {
    let Some(lease) = lease.filter(|_| bytes != 0) else {
        return Ok(None);
    };
    let bytes = u64::try_from(bytes).map_err(|_| NurbsError::Domain {
        what: format!("{site} storage does not fit the shared lease's byte accounting"),
    })?;
    lease
        .reserve(site, bytes)
        .map(Some)
        .map_err(NurbsError::MemoryLease)
}
