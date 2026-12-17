//! Homotopy-guarded certified signed distance classification for closed
//! rational NURBS shells (`fs-rep-nurbs`; bead `frankensim-alien-w2-root-wbmsu.4`,
//! supporting P0 `frankensim-sj31i.57.2`).
//!
//! Combines:
//! 1. [`crate::certified_distance::certified_distance_nurbs_surface`] producing
//!    a rigorous outward-rounded unsigned distance enclosure `[d_lo, d_hi]` to
//!    every NURBS patch in the shell; and
//! 2. [`fs_rep_mesh::CertifiedWindingTree`] evaluating an outward-rounded
//!    hierarchical dipole solid-angle winding enclosure over a watertight
//!    tessellated enclosure cage whose Hausdorff deviation from the exact NURBS
//!    shell is strictly bounded outward by `cage_hausdorff_ub`.
//!
//! **Topological Homotopy Invariance Theorem**: whenever `d_lo > cage_hausdorff_ub`,
//! the straight-line homotopy between every exact NURBS surface point and its
//! cage counterpart never crosses the query point `q`. Consequently, the exact
//! NURBS shell's winding number at `q` equals the cage's winding number at `q`
//! identically! If `d_lo <= cage_hausdorff_ub`, this module refuses to guess
//! and returns honest `CertifiedNurbsSign::Indeterminate(WithinCageTolerance)`.

use crate::certified_distance::{
    CertifiedDistanceBudget, CertifiedDistanceRefusal, certified_distance_nurbs_surface,
};
use crate::surface::NurbsSurface;
use fs_exec::Cx;
use fs_geom::Point3;
use fs_rep_mesh::{
    CertifiedWindingBudget, CertifiedWindingStats, CertifiedWindingTree, IndeterminateReason,
    SignVerdict, Soup,
};

/// Closed rational NURBS shell paired with a watertight cage mesh and a
/// rigorously certified upper bound `cage_hausdorff_ub >= d_H(NURBS, cage)`.
#[derive(Debug, Clone)]
pub struct CertifiedNurbsShell<'a> {
    /// Patches forming the closed NURBS shell.
    pub patches: &'a [NurbsSurface<f64>],
    /// Watertight outward-oriented tessellation cage approximating `patches`.
    pub cage: Soup,
    /// Certified hierarchical dipole tree built over `cage`.
    pub winding_tree: CertifiedWindingTree,
    /// Rigorous upper bound on the Hausdorff distance between `patches` and `cage`.
    pub cage_hausdorff_ub: f64,
}

impl<'a> CertifiedNurbsShell<'a> {
    /// Construct a certified NURBS shell wrapper with pre-built dipole tree.
    pub fn new(
        patches: &'a [NurbsSurface<f64>],
        cage: Soup,
        cage_hausdorff_ub: f64,
        winding_leaf_size: usize,
    ) -> Result<Self, CertifiedDistanceRefusal> {
        if patches.is_empty() {
            return Err(CertifiedDistanceRefusal::InvalidSurface(
                "NURBS shell must contain at least one patch",
            ));
        }
        if !cage_hausdorff_ub.is_finite() || cage_hausdorff_ub < 0.0 {
            return Err(CertifiedDistanceRefusal::InvalidInput(
                "cage_hausdorff_ub must be finite and >= 0",
            ));
        }
        let winding_tree = CertifiedWindingTree::build(&cage, winding_leaf_size);
        Ok(Self {
            patches,
            cage,
            winding_tree,
            cage_hausdorff_ub,
        })
    }
}

/// Reason a NURBS shell signed-distance query returned `Indeterminate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NurbsSignIndeterminateReason {
    /// Query lies within the `cage_hausdorff_ub` homotopy tube (`d_lo <= cage_hausdorff_ub`),
    /// so cage winding cannot certify exact NURBS sign without tighter tessellation.
    WithinCageTolerance,
    /// Cage dipole winding remained ambiguous around `0.5`.
    WindingAmbiguous(IndeterminateReason),
}

/// Complete homotopy-certified signed distance result for a closed NURBS shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CertifiedNurbsSdfQuery {
    /// Strictly certified inside (`signed_lo <= signed_dist <= signed_hi < 0`).
    CertifiedInside {
        /// Outward lower bound on signed distance (`-d_hi`).
        signed_lo: f64,
        /// Outward upper bound on signed distance (`-d_lo`).
        signed_hi: f64,
        /// Winding audit counters.
        winding_stats: CertifiedWindingStats,
    },
    /// Strictly certified outside (`0 < signed_lo <= signed_dist <= signed_hi`).
    CertifiedOutside {
        /// Outward lower bound on signed distance (`+d_lo`).
        signed_lo: f64,
        /// Outward upper bound on signed distance (`+d_hi`).
        signed_hi: f64,
        /// Winding audit counters.
        winding_stats: CertifiedWindingStats,
    },
    /// Unsigned distance bracket is valid, but sign could not be certified.
    IndeterminateSign {
        /// Valid unsigned distance lower bound across all shell patches.
        unsigned_lo: f64,
        /// Valid unsigned distance upper bound across all shell patches.
        unsigned_hi: f64,
        /// Honest reason sign could not be certified.
        reason: NurbsSignIndeterminateReason,
    },
}

/// Evaluate homotopy-certified signed distance to `shell` at query `q`.
pub fn certified_signed_distance_nurbs_shell(
    shell: &CertifiedNurbsShell<'_>,
    q: Point3,
    dist_budget: CertifiedDistanceBudget,
    winding_budget: CertifiedWindingBudget,
    cx: Option<&Cx<'_>>,
) -> Result<CertifiedNurbsSdfQuery, CertifiedDistanceRefusal> {
    let mut global_lo = f64::INFINITY;
    let mut global_hi = f64::INFINITY;

    for patch in shell.patches {
        let verdict = certified_distance_nurbs_surface(patch, q, dist_budget, cx)?;
        let (p_lo, p_hi) = verdict.bracket();
        global_lo = global_lo.min(p_lo);
        global_hi = global_hi.min(p_hi);
    }

    // Homotopy guard: strictly require `global_lo > cage_hausdorff_ub`!
    if global_lo <= shell.cage_hausdorff_ub {
        return Ok(CertifiedNurbsSdfQuery::IndeterminateSign {
            unsigned_lo: global_lo,
            unsigned_hi: global_hi,
            reason: NurbsSignIndeterminateReason::WithinCageTolerance,
        });
    }

    let (sign_verdict, winding_stats) =
        shell
            .winding_tree
            .classify_sign(&shell.cage, q, winding_budget, cx);

    match sign_verdict {
        SignVerdict::CertifiedInside { .. } => Ok(CertifiedNurbsSdfQuery::CertifiedInside {
            signed_lo: -global_hi,
            signed_hi: -global_lo,
            winding_stats,
        }),
        SignVerdict::CertifiedOutside { .. } => Ok(CertifiedNurbsSdfQuery::CertifiedOutside {
            signed_lo: global_lo,
            signed_hi: global_hi,
            winding_stats,
        }),
        SignVerdict::Indeterminate { reason, .. } => Ok(CertifiedNurbsSdfQuery::IndeterminateSign {
            unsigned_lo: global_lo,
            unsigned_hi: global_hi,
            reason: NurbsSignIndeterminateReason::WindingAmbiguous(reason),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::KnotVector;
    use fs_rep_mesh::shapes::cube;

    fn bilinear_face(p00: [f64; 3], p10: [f64; 3], p01: [f64; 3], p11: [f64; 3]) -> NurbsSurface<f64> {
        let ku = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("ku");
        let kv = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("kv");
        let points = vec![vec![p00, p01], vec![p10, p11]];
        let weights = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        NurbsSurface::new(ku, kv, &points, &weights).expect("face")
    }

    #[test]
    fn nurbs_certified_sdf_homotopy_sign_e2e() {
        // Exact closed NURBS unit cube `[-0.5, 0.5]^3` matching `fs_rep_mesh::shapes::unit_cube()`
        // (`cage_hausdorff_ub = 1e-12` because planar bilinear NURBS faces match exact triangles!).
        let c = 0.5;
        let patches = vec![
            bilinear_face([-c, -c, -c], [c, -c, -c], [-c, c, -c], [c, c, -c]),
            bilinear_face([-c, -c, c], [c, -c, c], [-c, c, c], [c, c, c]),
            bilinear_face([-c, -c, -c], [c, -c, -c], [-c, -c, c], [c, -c, c]),
            bilinear_face([-c, c, -c], [c, c, -c], [-c, c, c], [c, c, c]),
            bilinear_face([-c, -c, -c], [-c, c, -c], [-c, -c, c], [-c, c, c]),
            bilinear_face([c, -c, -c], [c, c, -c], [c, -c, c], [c, c, c]),
        ];
        let cage = cube(Point3::new(0.0, 0.0, 0.0), 0.5);
        let shell = CertifiedNurbsShell::new(&patches, cage, 1e-4, 4).expect("shell");
        let db = CertifiedDistanceBudget {
            tol: 1e-5,
            ..CertifiedDistanceBudget::default()
        };
        let wb = CertifiedWindingBudget::default();

        // Deep interior query -> CertifiedInside at exact signed distance -0.5!
        let q_in = certified_signed_distance_nurbs_shell(&shell, Point3::new(0.0, 0.0, 0.0), db, wb, None)
            .expect("inside");
        match q_in {
            CertifiedNurbsSdfQuery::CertifiedInside { signed_lo, signed_hi, .. } => {
                assert!(signed_lo <= -0.5 + 1e-12 && -0.5 <= signed_hi + 1e-12);
            }
            other => panic!("expected CertifiedInside, got {other:?}"),
        }

        // Far exterior query -> CertifiedOutside at exact signed distance +2.5!
        let q_out = certified_signed_distance_nurbs_shell(&shell, Point3::new(3.0, 0.0, 0.0), db, wb, None)
            .expect("outside");
        match q_out {
            CertifiedNurbsSdfQuery::CertifiedOutside { signed_lo, signed_hi, .. } => {
                assert!(signed_lo <= 2.5 + 1e-12 && 2.5 <= signed_hi + 1e-12);
            }
            other => panic!("expected CertifiedOutside, got {other:?}"),
        }

        // Query inside homotopy cage tolerance (`dist = 1e-5 <= 1e-4`) -> honest IndeterminateSign!
        let q_near =
            certified_signed_distance_nurbs_shell(&shell, Point3::new(0.5 + 1e-5, 0.0, 0.0), db, wb, None)
                .expect("near");
        assert!(matches!(
            q_near,
            CertifiedNurbsSdfQuery::IndeterminateSign {
                reason: NurbsSignIndeterminateReason::WithinCageTolerance,
                ..
            }
        ));
    }
}
