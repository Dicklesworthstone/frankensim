//! Gauntlet G5 bitwise backend parity & timing tests for 4-wide SIMD
//! `HullEdgeBlocks4::hillclimb_support` (`fs-query`).

#![forbid(unsafe_code)]

use std::time::Instant;

use fs_query::hull::ConvexHull;
use fs_simd::wide4::{scalar_wide4_ops, wide4_ops};

/// Deterministic Fibonacci-sphere convex polytope with `n` unit-sphere points.
fn fibonacci_sphere_points(n: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let y = 1.0 - (2.0 * (i as f64) + 1.0) / (n as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * (i as f64);
            // Slight anisotropic stretch to eliminate ties.
            [1.07 * r * theta.cos(), 0.93 * y, 1.13 * r * theta.sin()]
        })
        .collect()
}

fn pseudo_dir(seed: u64) -> [f64; 3] {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5
    };
    [next(), next(), next()]
}

#[test]
fn hull_edge_blocks4_hillclimb_bit_identical_active_vs_scalar() {
    let act = wide4_ops();
    let sca = scalar_wide4_ops();

    for &n_pts in &[12usize, 32, 64, 128] {
        let pts = fibonacci_sphere_points(n_pts);
        let hull = ConvexHull::from_points(&pts).expect("valid convex hull");
        let n_verts = hull.vertices().len();
        assert!(n_verts >= 10, "edge_blocks4 activates for >= 10 vertices");

        let mut warm: Option<u32> = None;
        for q in 0..500u64 {
            let dir = pseudo_dir(q * 31 + (n_pts as u64));
            let (ia, pa) = hull.hillclimb_support_with_ops(dir, warm, act);
            let (is, ps) = hull.hillclimb_support_with_ops(dir, warm, sca);
            let (id, pd) = hull.hillclimb_support(dir, warm);
            assert_eq!(ia, is, "index mismatch on n={n_pts} query={q}");
            assert_eq!(ia, id, "default dispatch mismatch on n={n_pts} query={q}");
            for k in 0..3 {
                assert_eq!(pa[k].to_bits(), ps[k].to_bits());
                assert_eq!(pa[k].to_bits(), pd[k].to_bits());
            }

            // Verify global optimality against exhaustive brute-force dot scan.
            let best_dot = dir[0] * pa[0] + dir[1] * pa[1] + dir[2] * pa[2];
            let mut max_all = f64::NEG_INFINITY;
            for v in hull.vertices() {
                let d = dir[0] * v[0] + dir[1] * v[1] + dir[2] * v[2];
                if d > max_all {
                    max_all = d;
                }
            }
            assert!(
                (best_dot - max_all).abs() <= 1.0e-12 * max_all.abs().max(1.0),
                "hillclimb dot {best_dot} < global max {max_all} on n={n_pts}"
            );
            warm = if q % 3 == 0 { None } else { Some(ia) };
        }
    }
}

#[test]
fn hull_edge_blocks4_roofline_timing_receipt() {
    let pts = fibonacci_sphere_points(128);
    let hull = ConvexHull::from_points(&pts).expect("valid hull");
    let dirs: Vec<[f64; 3]> = (0..1_000u64).map(|i| pseudo_dir(i * 17 + 7)).collect();
    let act = wide4_ops();
    let sca = scalar_wide4_ops();

    let t0 = Instant::now();
    let mut sum_s = 0u64;
    for &d in &dirs {
        sum_s = sum_s.wrapping_add(u64::from(hull.hillclimb_support_with_ops(d, None, sca).0));
    }
    let dt_scalar = t0.elapsed();

    let t1 = Instant::now();
    let mut sum_a = 0u64;
    for &d in &dirs {
        sum_a = sum_a.wrapping_add(u64::from(hull.hillclimb_support_with_ops(d, None, act).0));
    }
    let dt_active = t1.elapsed();

    assert_eq!(sum_a, sum_s, "active and scalar index checksums must match");
    let _ = (dt_scalar, dt_active);
}
