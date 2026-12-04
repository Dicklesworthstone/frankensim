//! Self-intersection freedom as a PROOF over ADMITTED soups: sweep-and-
//! prune broad phase, EXACT narrow phase — plane-separation early exits,
//! then exact edge-vs-triangle tests (four `orient3d` signs each;
//! complete for non-coplanar pairs because every intersection-segment
//! endpoint lies on some edge), with exact 2D `orient2d` handling for the
//! coplanar case.
//!
//! Faces that share a vertex INDEX are not skipped: they are decided
//! against their SHARED FEATURE (the shared vertex, or the shared edge),
//! so a face that pierces a neighbour it happens to touch is caught. The
//! shared-feature decision is exact too — see
//! [`intersect_indexed`] for the argument.
//!
//! What a PASS proves is bounded by ADMISSION. The certificate refuses,
//! before any predicate runs, on out-of-range vertex indices, on
//! non-finite coordinates (`orient3d`'s own finiteness assertion is
//! unreachable behind a NaN-dropping broad phase, so the guard has to be
//! here), and on exactly-degenerate faces (a zero-area face has no plane,
//! and every plane-based argument below silently degenerates on one). A
//! refusal is recorded, never absorbed: [`SelfIntersectReport::proven_free`]
//! is false whenever any refusal is present.
//!
//! Exactness makes a false PASS impossible on the pairs actually decided;
//! configurations in exact contact (shared plane touching, coincident
//! patches) are reported CONSERVATIVELY as intersections of kind
//! `Touching` — the bounded, listed false-FAIL class the acceptance
//! contract allows.

use fs_geom::Point3;
pub use fs_ivl::triangle::IntersectKind;
use fs_ivl::triangle::{intersect, intersect_indexed, projection_axis};
use fs_rep_mesh::Soup;
use std::collections::BTreeSet;

/// Why the certificate refused part of its input. A report carrying any
/// refusal proves NOTHING about the soup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfIntersectRefusal {
    /// A triangle references a vertex index outside `positions`. Nothing
    /// was tested.
    VertexIndexOutOfRange {
        /// Face index.
        face: usize,
        /// The out-of-range vertex index.
        vertex: u32,
    },
    /// A referenced vertex position carries a non-finite coordinate.
    /// Nothing was tested: NaN silently survives an AABB broad phase
    /// (`min`/`max` drop it) and would cull every pair containing it.
    NonFiniteVertex {
        /// The offending vertex index.
        vertex: u32,
    },
    /// A face has EXACTLY zero area (a repeated index, or three exactly
    /// collinear corners). It has no supporting plane, so no pair
    /// containing it was tested.
    DegenerateFace {
        /// Face index.
        face: usize,
    },
}

/// The certificate.
#[derive(Debug, Clone)]
pub struct SelfIntersectReport {
    /// Flagged face pairs. Empty AND `refusals` empty ⟺ PROVEN free of
    /// self-intersections outside the faces' shared vertices/edges
    /// (exact arithmetic).
    pub intersections: Vec<(usize, usize, IntersectKind)>,
    /// Candidate pairs the exact narrow phase examined.
    pub pairs_tested: u64,
    /// The subset of `pairs_tested` that share at least one vertex index
    /// and were decided against their shared feature rather than skipped.
    pub shared_feature_pairs_tested: u64,
    /// Inputs the certificate REFUSED, in deterministic order. Non-empty
    /// ⟹ no proof is claimed for any part of the soup.
    pub refusals: Vec<SelfIntersectRefusal>,
}

impl SelfIntersectReport {
    /// True when the whole soup was ADMITTED: in-range indices, finite
    /// coordinates, no exactly-degenerate face. A report that is not
    /// admitted carries no claim.
    #[must_use]
    pub fn admitted(&self) -> bool {
        self.refusals.is_empty()
    }

    /// True when non-intersection is PROVEN.
    ///
    /// The proof covers every face pair whose bounding boxes overlap,
    /// including pairs that share a vertex or an edge: those are decided
    /// against their shared feature, so a legitimate adjacency contact
    /// passes while a neighbour-piercing face does not. It is false
    /// whenever the soup was not [admitted](Self::admitted).
    #[must_use]
    pub fn proven_free(&self) -> bool {
        self.refusals.is_empty() && self.intersections.is_empty()
    }
}

fn p3(p: Point3) -> [f64; 3] {
    [p.x, p.y, p.z]
}

fn finite_point(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// Exact triangle-triangle intersection (closed triangles). `None`
/// means PROVEN disjoint; `Some(kind)` localizes the contact class.
///
/// Every coordinate must be FINITE — `orient3d` asserts it. An exactly
/// degenerate (zero-area) triangle has no supporting plane, so the
/// plane-based argument cannot prove disjointness; such a pair is
/// reported CONSERVATIVELY as `Touching` rather than passed.
#[must_use]
pub fn tri_tri_intersect(t1: [Point3; 3], t2: [Point3; 3]) -> Option<IntersectKind> {
    let a = [p3(t1[0]), p3(t1[1]), p3(t1[2])];
    let b = [p3(t2[0]), p3(t2[1]), p3(t2[2])];
    intersect(&a, &b)
}

/// Admission: everything that must hold before an exact predicate may
/// run. Returns the refusals in deterministic order, plus the per-face
/// degeneracy mask (only meaningful when indices and coordinates passed).
fn admit(soup: &Soup) -> (Vec<SelfIntersectRefusal>, Vec<[[f64; 3]; 3]>, Vec<bool>) {
    let mut refusals = Vec::new();
    let vertices = soup.positions.len();
    for (face, t) in soup.triangles.iter().enumerate() {
        for &vertex in t {
            if vertex as usize >= vertices {
                refusals.push(SelfIntersectRefusal::VertexIndexOutOfRange { face, vertex });
            }
        }
    }
    if !refusals.is_empty() {
        return (refusals, Vec::new(), Vec::new());
    }
    let mut non_finite: BTreeSet<u32> = BTreeSet::new();
    for t in &soup.triangles {
        for &vertex in t {
            if !finite_point(soup.positions[vertex as usize]) {
                non_finite.insert(vertex);
            }
        }
    }
    if !non_finite.is_empty() {
        refusals.extend(
            non_finite
                .into_iter()
                .map(|vertex| SelfIntersectRefusal::NonFiniteVertex { vertex }),
        );
        return (refusals, Vec::new(), Vec::new());
    }
    let corners: Vec<[[f64; 3]; 3]> = soup
        .triangles
        .iter()
        .map(|t| t.map(|v| p3(soup.positions[v as usize])))
        .collect();
    let mut degenerate = vec![false; corners.len()];
    for (face, t) in soup.triangles.iter().enumerate() {
        let repeated = t[0] == t[1] || t[1] == t[2] || t[0] == t[2];
        if repeated || projection_axis(&corners[face]).is_none() {
            degenerate[face] = true;
            refusals.push(SelfIntersectRefusal::DegenerateFace { face });
        }
    }
    (refusals, corners, degenerate)
}

/// Prove a soup free of self-intersections. Sweep-and-prune on x, then
/// an exact narrow phase; faces sharing a vertex or an edge are decided
/// against their SHARED FEATURE rather than skipped.
///
/// The soup is ADMITTED first: out-of-range indices, non-finite
/// coordinates, and exactly-degenerate faces are recorded as
/// [`SelfIntersectRefusal`]s and make [`SelfIntersectReport::proven_free`]
/// false. Non-finite coordinates stop the run outright — `orient3d`
/// asserts finiteness, and a NaN would otherwise be dropped by the
/// broad-phase `min`/`max` into an inverted box that culls every pair.
#[must_use]
pub fn self_intersection_certificate(soup: &Soup) -> SelfIntersectReport {
    let (refusals, corners, degenerate) = admit(soup);
    if corners.is_empty() && !soup.triangles.is_empty() {
        // Admission stopped before any geometry was read.
        return SelfIntersectReport {
            intersections: Vec::new(),
            pairs_tested: 0,
            shared_feature_pairs_tested: 0,
            refusals,
        };
    }
    let nf = corners.len();
    // AABBs + sweep order. Every coordinate is finite here (admitted).
    let mut boxes = Vec::with_capacity(nf);
    for ps in &corners {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in ps {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        boxes.push((lo, hi));
    }
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&i, &j| {
        boxes[i].0[0]
            .partial_cmp(&boxes[j].0[0])
            .expect("admission proved every coordinate finite")
            .then(i.cmp(&j))
    });
    let mut intersections = Vec::new();
    let mut pairs_tested = 0u64;
    let mut shared_feature_pairs_tested = 0u64;
    for (oi, &i) in order.iter().enumerate() {
        if degenerate[i] {
            continue;
        }
        for &j in order.iter().skip(oi + 1) {
            if boxes[j].0[0] > boxes[i].1[0] {
                break; // sweep axis separation: no further overlaps
            }
            if degenerate[j] {
                continue; // already refused; it has no plane to argue with
            }
            // Remaining axes.
            if boxes[j].0[1] > boxes[i].1[1]
                || boxes[i].0[1] > boxes[j].1[1]
                || boxes[j].0[2] > boxes[i].1[2]
                || boxes[i].0[2] > boxes[j].1[2]
            {
                continue;
            }
            let ti = soup.triangles[i];
            let tj = soup.triangles[j];
            let shares_vertex = ti.iter().any(|v| tj.contains(v));
            pairs_tested += 1;
            let kind = if shares_vertex {
                shared_feature_pairs_tested += 1;
                intersect_indexed(ti, tj, &corners[i], &corners[j])
            } else {
                intersect(&corners[i], &corners[j])
            };
            if let Some(kind) = kind {
                let (lo, hi) = (i.min(j), i.max(j));
                intersections.push((lo, hi, kind));
            }
        }
    }
    intersections.sort_unstable_by_key(|&(a, b, _)| (a, b));
    SelfIntersectReport {
        intersections,
        pairs_tested,
        shared_feature_pairs_tested,
        refusals,
    }
}
