//! G2 grazing-contact EPA at large world offsets (bead
//! `frankensim-physika-uplift-root-0vyf4.4`, item 1).
//!
//! A box (or the same box as a convex hull) presses face-first into a larger
//! box. The pair sits at the origin and at a `(1e6, -1e6, 1e6)` m world offset,
//! with the pressing face tilted by 0, 1e-11 and 1e-9 rad. Every case has an
//! analytic answer along the larger box's face normal: the depth `d` plus what
//! the tilt adds at the deepest edge, `h_y sin(t) - h_z (1 - cos(t))` for the
//! pressing box's half-extents (5e-10 m at 1e-9 rad, above the 1e-12 tolerance
//! at the origin, so it is part of the expected value). The
//! sweep records every case and asserts at the end, so one run reports all of
//! the configurations that fail.
#![forbid(unsafe_code)]
use fs_query::gjk_epa::{CcdConfig, ConvexGeom, EpaStatus, GjkEpaScratch, PosedConvex, ccd_query};
use fs_query::hull::ConvexHull;
use fs_query::primitives::ColliderPose;

const BASE_HALF: [f64; 3] = [1.0, 0.8, 0.6];
const TOP_HALF: [f64; 3] = [0.5, 0.5, 0.5];

fn corners(h: [f64; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::with_capacity(8);
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                out.push([sx * h[0], sy * h[1], sz * h[2]]);
            }
        }
    }
    out
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[test]
fn g2_grazing_face_contact_converges_at_large_world_offsets() {
    let cfg = CcdConfig {
        max_iterations: 256,
        tolerance: 1.0e-12,
        dist_cutoff: f64::INFINITY,
        run_epa: true,
    };
    let mut scratch = GjkEpaScratch::new(cfg.max_iterations);
    let base_hull = ConvexHull::from_points(&corners(BASE_HALF)).expect("base hull");
    let top_hull = ConvexHull::from_points(&corners(TOP_HALF)).expect("top hull");

    let mut cases = 0usize;
    let mut failures = Vec::new();
    for offset in [[0.0, 0.0, 0.0], [1.0e6, -1.0e6, 1.0e6]] {
        // A generic orientation, so no face of either body is axis-aligned in world space.
        let base_pose =
            ColliderPose::from_axis_angle(offset, [0.3, 0.7, -0.5], 0.45).expect("pose");
        let face_normal = base_pose.axis(2);
        // At a world offset R the support points carry absolute rounding of order
        // eps * R, so depth and normal are held to two of those units (4.4e-10 at
        // R = 1e6 m, about two ULPs of the coordinates). An EPA that stops early
        // at large offsets (depth errors near 6e-10 here) fails this bound.
        let (tol_distance, tol_normal) = if offset[0] == 0.0 {
            (1.0e-12, 1.0e-12)
        } else {
            let reach = offset.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
            (2.0 * f64::EPSILON * reach, 2.0 * f64::EPSILON * reach)
        };
        for depth in [1.0e-3, 1.0e-6] {
            for tilt in [0.0, 1.0e-11, 1.0e-9] {
                let center = [0.1, -0.05, BASE_HALF[2] + TOP_HALF[2] - depth];
                let rel =
                    ColliderPose::from_axis_angle(center, [1.0, 0.0, 0.0], tilt).expect("rel");
                let top_pose = base_pose.compose(&rel);
                for (kind, base_geom, top_geom) in [
                    (
                        "box",
                        ConvexGeom::Box {
                            half_extents: BASE_HALF,
                        },
                        ConvexGeom::Box {
                            half_extents: TOP_HALF,
                        },
                    ),
                    (
                        "hull",
                        ConvexGeom::Hull(&base_hull),
                        ConvexGeom::Hull(&top_hull),
                    ),
                ] {
                    cases += 1;
                    let label = format!(
                        "{kind} offset={:e} depth={depth:e} tilt={tilt:e}",
                        offset[0]
                    );
                    let base = PosedConvex::new(base_geom, base_pose);
                    let top = PosedConvex::new(top_geom, top_pose);
                    let res = match ccd_query(&base, &top, &cfg, &mut scratch, None) {
                        Ok(res) => res,
                        Err(err) => {
                            failures.push(format!("{label}: refused {err:?}"));
                            continue;
                        }
                    };
                    let normal_err = norm([
                        res.normal[0] - face_normal[0],
                        res.normal[1] - face_normal[1],
                        res.normal[2] - face_normal[2],
                    ]);
                    // Rotating the pressing box by `tilt` about x lowers its deepest edge to
                    // -(h_y sin(t) + h_z cos(t)) from its center: 1 - cos(t) = 2 sin^2(t/2).
                    let want = depth + TOP_HALF[1] * tilt.sin()
                        - TOP_HALF[2] * 2.0 * (0.5 * tilt).sin().powi(2);
                    let distance_err = (res.distance + want).abs();
                    println!(
                        "{label}: status={:?} converged={} epa_iterations={} distance={:e} \
                         distance_err={distance_err:e} normal_err={normal_err:e}",
                        res.epa_status, res.converged, res.epa_iterations, res.distance
                    );
                    if res.epa_status != EpaStatus::Success
                        || !res.converged
                        || !(distance_err <= tol_distance)
                        || !(normal_err <= tol_normal)
                    {
                        failures.push(format!(
                            "{label}: status={:?} converged={} distance={:e} (want {:e}) \
                             normal_err={normal_err:e}",
                            res.epa_status, res.converged, res.distance, -want
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(cases, 24);
    assert!(
        failures.is_empty(),
        "{} of {cases} cases failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
