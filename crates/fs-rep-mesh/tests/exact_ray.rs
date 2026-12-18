//! Gauntlet G0–G5 verification suite for `fs-rep-mesh::exact_ray`
//! (bead `frankensim-physika-uplift-root-0vyf4.1`).
//!
//! Covers:
//! - G0: bitwise antisymmetry under `(x, y)` and `(z, w)` swaps across
//!   adversarial near-cancellation inputs, exact `i128` oracle verification on
//!   catastrophic cancellation cases where naive `f64` returns the wrong sign,
//!   and extreme mismatched scales (`1e150` vs `1e-150`, tiny `1e-120`).
//! - G1: analytic ray-triangle intersections (interior, edge, vertex, flipped
//!   orientation), coplanar/degenerate/non-finite refusal, and `strict_min`.
//! - G3: metamorphic invariance under large world translations (`+1e6`, `+1e7`),
//!   uniform scaling (`1e-6..1e6`), and cyclic vertex permutations.
//! - Watertightness: 100,000 edge/vertex/grazing (`1e-15 rad`) rays across
//!   closed cube, icosphere, `1e7 m` translated mesh, and `1e-120` tiny mesh
//!   with 0 leaks and 100% BVH-vs-brute-force agreement.
//! - Quantized BVH: 16-bit and 21-bit monotone global + per-leaf codecs on DFS
//!   and SAH+vEB layouts, plus a synthetic seam-grazing ray that misses before
//!   `encapsulate_decoded_extrema` and hits 100% after.
//! - G5: multi-threaded bitwise determinism (zero-allocation is enforced by the
//!   dedicated `exact_ray_zero_alloc` integration test binary).

use fs_geom::{Aabb, Point3, Vec3};
use fs_rep_mesh::shapes::{cube, icosphere};
use fs_rep_mesh::{
    Bvh, ExactBvhHit, ExactHitKind, MeshChart, Soup, encapsulate_decoded_extrema,
    ray_triangle_exact_volume, ray_triangle_exact_volume_classified,
    ray_triangle_exact_volume_strict_min, signed_volume_exact, signed_volume_exact_scaled,
    signed_volume_exact_sign,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }
}

fn naive_signed_volume(x: [f64; 3], y: [f64; 3], o: [f64; 3], z: [f64; 3], w: [f64; 3]) -> f64 {
    let a = [x[0] - o[0], x[1] - o[1], x[2] - o[2]];
    let b = [y[0] - o[0], y[1] - o[1], y[2] - o[2]];
    let c = [z[0] - w[0], z[1] - w[1], z[2] - w[2]];
    let cx = a[1] * b[2] - a[2] * b[1];
    let cy = a[2] * b[0] - a[0] * b[2];
    let cz = a[0] * b[1] - a[1] * b[0];
    cx * c[0] + cy * c[1] + cz * c[2]
}

fn exact_i128_signed_volume(
    x: [i128; 3],
    y: [i128; 3],
    o: [i128; 3],
    z: [i128; 3],
    w: [i128; 3],
) -> i128 {
    let a = [x[0] - o[0], x[1] - o[1], x[2] - o[2]];
    let b = [y[0] - o[0], y[1] - o[1], y[2] - o[2]];
    let c = [z[0] - w[0], z[1] - w[1], z[2] - w[2]];
    let cx = a[1] * b[2] - a[2] * b[1];
    let cy = a[2] * b[0] - a[0] * b[2];
    let cz = a[0] * b[1] - a[1] * b[0];
    cx * c[0] + cy * c[1] + cz * c[2]
}

fn translate_and_scale_soup(src: &Soup, scale: f64, offset: [f64; 3]) -> Soup {
    Soup {
        positions: src
            .positions
            .iter()
            .map(|&p| {
                Point3::new(
                    p.x * scale + offset[0],
                    p.y * scale + offset[1],
                    p.z * scale + offset[2],
                )
            })
            .collect(),
        triangles: src.triangles.clone(),
    }
}

fn brute_force_exact_hit(
    soup: &Soup,
    origin: Point3,
    dir: Vec3,
    t_min: f64,
    t_max: f64,
) -> Option<ExactBvhHit> {
    let mut best: Option<ExactBvhHit> = None;
    for (ti, _) in soup.triangles.iter().enumerate() {
        let [a, b, c] = soup.tri(ti);
        let limit = best.map_or(t_max, |b_hit| b_hit.t);
        if let Some(hit) = ray_triangle_exact_volume_classified(origin, dir, a, b, c, t_min, limit)
        {
            let tri_index = ti as u32;
            let accept = match best {
                None => true,
                Some(prev) => hit.t < prev.t || (hit.t == prev.t && tri_index < prev.tri_index),
            };
            if accept {
                best = Some(ExactBvhHit {
                    t: hit.t,
                    tri_index,
                    kind: hit.kind,
                    orientation_sign: hit.orientation_sign,
                });
            }
        }
    }
    best
}

fn quantize_uniform(val: f64, lo: f64, hi: f64, levels: u32) -> f64 {
    let span = hi - lo;
    if span <= 0.0 || !span.is_finite() {
        return lo;
    }
    let u = ((val - lo) / span).clamp(0.0, 1.0);
    let q = (u * (levels as f64)).round();
    lo + (q / (levels as f64)) * span
}

#[test]
fn g0_bitwise_antisymmetry_and_extreme_scales() {
    let mut rng = SplitMix64::new(0xA11CE_0001_u64);
    let scales = [
        (1.0, 1.0),
        (1.0e8, 1.0),
        (1.0e150, 1.0e-150),
        (1.0e-150, 1.0e150),
        (1.0e-120, 1.0e-120),
        (1.0e-120, 1.0),
    ];

    for case_idx in 0..3000 {
        let (s_xyo, s_zw) = scales[case_idx % scales.len()];
        let base_o = [
            rng.range(-1.0, 1.0) * s_xyo,
            rng.range(-1.0, 1.0) * s_xyo,
            rng.range(-1.0, 1.0) * s_xyo,
        ];
        // Mix near-collinear / near-coplanar / general perturbations to force
        // heavy expansion fallback traffic.
        let eps = if case_idx % 3 == 0 { 1.0e-14 } else { 1.0 };
        let dx = [
            rng.range(-1.0, 1.0) * s_xyo,
            rng.range(-1.0, 1.0) * s_xyo,
            rng.range(-1.0, 1.0) * s_xyo,
        ];
        let x = [base_o[0] + dx[0], base_o[1] + dx[1], base_o[2] + dx[2]];
        let y = [
            base_o[0] + dx[0] * (1.0 + eps * rng.range(-1.0, 1.0)),
            base_o[1] + dx[1] * (1.0 + eps * rng.range(-1.0, 1.0)),
            base_o[2] + dx[2] * (1.0 + eps * rng.range(-1.0, 1.0)),
        ];
        let w = [
            rng.range(-1.0, 1.0) * s_zw,
            rng.range(-1.0, 1.0) * s_zw,
            rng.range(-1.0, 1.0) * s_zw,
        ];
        let z = [
            w[0] + rng.range(-1.0, 1.0) * s_zw,
            w[1] + rng.range(-1.0, 1.0) * s_zw,
            w[2] + rng.range(-1.0, 1.0) * s_zw,
        ];

        if x != y {
            let v_xy = signed_volume_exact(x, y, base_o, z, w);
            let v_yx = signed_volume_exact(y, x, base_o, z, w);
            assert_eq!(
                v_xy.to_bits(),
                (-v_yx).to_bits(),
                "bitwise (x, y) antisymmetry failed at case {case_idx}: v_xy={v_xy:e}, v_yx={v_yx:e}"
            );

            let s_xy = signed_volume_exact_scaled(x, y, base_o, z, w).unwrap();
            let s_yx = signed_volume_exact_scaled(y, x, base_o, z, w).unwrap();
            assert_eq!(s_xy.mantissa.to_bits(), (-s_yx.mantissa).to_bits());
            assert_eq!(s_xy.exp, s_yx.exp);
        }

        if z != w {
            let v_zw = signed_volume_exact(x, y, base_o, z, w);
            let v_wz = signed_volume_exact(x, y, base_o, w, z);
            assert_eq!(
                v_zw.to_bits(),
                (-v_wz).to_bits(),
                "bitwise (z, w) antisymmetry failed at case {case_idx}: v_zw={v_zw:e}, v_wz={v_wz:e}"
            );
        }
    }

    // Explicit mismatched extreme scale oracle:
    // ((1e150, 0, 0) × (0, 1e150, 0)) · (0, 0, 1e-150) = +1e150 (naive overflows!).
    let v_hi_lo = signed_volume_exact(
        [1.0e150, 0.0, 0.0],
        [0.0, 1.0e150, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e-150],
        [0.0, 0.0, 0.0],
    );
    assert!(v_hi_lo.is_finite() && v_hi_lo > 0.0);
    assert!((v_hi_lo / 1.0e150 - 1.0).abs() < 1.0e-12);

    // ((1e-150, 0, 0) × (0, 1e-150, 0)) · (0, 0, 1e150) = +1e-150 (naive underflows!).
    let v_lo_hi = signed_volume_exact(
        [1.0e-150, 0.0, 0.0],
        [0.0, 1.0e-150, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e150],
        [0.0, 0.0, 0.0],
    );
    assert!(v_lo_hi.is_finite() && v_lo_hi > 0.0);
    assert!((v_lo_hi / 1.0e-150 - 1.0).abs() < 1.0e-12);

    // Extreme tiny volume (1e-120)^3 = 1e-360: scaled representation keeps exact sign!
    let sv_tiny = signed_volume_exact_scaled(
        [1.0e-120, 0.0, 0.0],
        [0.0, 1.0e-120, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0e-120],
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    assert_eq!(sv_tiny.sign(), 1);
    assert_eq!(
        signed_volume_exact_sign(
            [1.0e-120, 0.0, 0.0],
            [0.0, 1.0e-120, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0e-120],
            [0.0, 0.0, 0.0],
        ),
        Some(1)
    );
}

#[test]
fn g0_exact_i128_oracle_catastrophic_cancellation_beats_naive_f64() {
    // 1. Contrived 2^27 + small_int coordinates where a_i * b_j ~ 2^54 loses
    //    bottom mantissa bits in naive f64, causing naive cross-dot to flip sign
    //    or vanish while `signed_volume_exact` agrees 100% with exact i128.
    let base: i128 = 1_i128 << 27; // 134_217_728 ~ 1.34e8
    let mut rng = SplitMix64::new(0xCA7A_5700_u64);
    let mut naive_wrong_sign = 0usize;
    let mut naive_false_zero = 0usize;

    for _ in 0..4000 {
        let k = |r: &mut SplitMix64| r.range_i64(-8, 8) as i128;
        let o = [0_i128; 3];
        let x = [base + k(&mut rng), base + k(&mut rng), base + k(&mut rng)];
        let y = [base + k(&mut rng), base + k(&mut rng), base + k(&mut rng)];
        let w = [0_i128; 3];
        let z = [base + k(&mut rng), base + k(&mut rng), base + k(&mut rng)];

        let exact = exact_i128_signed_volume(x, y, o, z, w);
        let exact_sign = exact.signum() as i8;

        let xf = [x[0] as f64, x[1] as f64, x[2] as f64];
        let yf = [y[0] as f64, y[1] as f64, y[2] as f64];
        let of = [0.0; 3];
        let zf = [z[0] as f64, z[1] as f64, z[2] as f64];
        let wf = [0.0; 3];

        let got_sign = signed_volume_exact_sign(xf, yf, of, zf, wf).unwrap();
        assert_eq!(
            got_sign, exact_sign,
            "exact expansion sign mismatch against i128 oracle: exact={exact}, got={got_sign}"
        );

        let naive = naive_signed_volume(xf, yf, of, zf, wf);
        let naive_sign = if naive > 0.0 {
            1
        } else if naive < 0.0 {
            -1
        } else {
            0
        };
        if exact_sign != 0 && naive_sign == -exact_sign {
            naive_wrong_sign += 1;
        }
        if exact_sign != 0 && naive_sign == 0 {
            naive_false_zero += 1;
        }
    }

    assert!(
        naive_wrong_sign >= 20 && naive_false_zero >= 1,
        "expected adversarial generator to break naive f64 (wrong_sign={naive_wrong_sign}, false_zero={naive_false_zero})"
    );

    // 2. Contrived `1e8 + 1e-8` dyadic offset cancellation: every coordinate is
    //    `2^27 + k * 2^-25` (exact in IEEE-754 f64!), shifted by `2^25` into exact
    //    i128 integers.
    let big_offset: i128 = 1_i128 << 52; // represents 2^27 * 2^25
    let inv_scale = f64::from_bits(((1023 - 25) as u64) << 52); // exact 2^-25
    for _ in 0..2000 {
        let k = |r: &mut SplitMix64| r.range_i64(-16, 16) as i128;
        let o = [
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
        ];
        let x = [
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
        ];
        let y = [
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
        ];
        let w = [
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
        ];
        let z = [
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
            big_offset + k(&mut rng),
        ];

        // Exact integer differences fit comfortably in i128 (|diff| <= 32).
        let exact = exact_i128_signed_volume(x, y, o, z, w);
        let exact_sign = exact.signum() as i8;

        let to_f = |v: [i128; 3]| {
            [
                (v[0] as f64) * inv_scale,
                (v[1] as f64) * inv_scale,
                (v[2] as f64) * inv_scale,
            ]
        };
        let got_sign = signed_volume_exact_sign(to_f(x), to_f(y), to_f(o), to_f(z), to_f(w))
            .unwrap();
        assert_eq!(got_sign, exact_sign);
    }
}

#[test]
fn g1_analytic_ray_triangle_classification_and_refusals() {
    let a = Point3::new(0.0, 0.0, 5.0);
    let b = Point3::new(2.0, 0.0, 5.0);
    let c = Point3::new(0.0, 2.0, 5.0);

    // Interior hit (front face: N = (0,0,+4), N·dir = +4 > 0).
    let hit = ray_triangle_exact_volume_classified(
        Point3::new(0.5, 0.5, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        a,
        b,
        c,
        0.0,
        10.0,
    )
    .expect("interior hit");
    assert_eq!(hit.kind, ExactHitKind::Interior);
    assert_eq!(hit.orientation_sign, 1);
    assert!((hit.t - 5.0).abs() < 1.0e-15);

    // Flipped winding -> backface orientation_sign = -1, identical t.
    let hit_back = ray_triangle_exact_volume_classified(
        Point3::new(0.5, 0.5, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        a,
        c,
        b,
        0.0,
        10.0,
    )
    .expect("backface interior hit");
    assert_eq!(hit_back.kind, ExactHitKind::Interior);
    assert_eq!(hit_back.orientation_sign, -1);
    assert!((hit_back.t - 5.0).abs() < 1.0e-15);

    // Exact edge hit on AB.
    let hit_edge = ray_triangle_exact_volume_classified(
        Point3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        a,
        b,
        c,
        0.0,
        10.0,
    )
    .expect("edge hit");
    assert_eq!(hit_edge.kind, ExactHitKind::Edge);
    assert!((hit_edge.t - 5.0).abs() < 1.0e-15);

    // Exact vertex hit at C.
    let hit_vert = ray_triangle_exact_volume_classified(
        Point3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        a,
        b,
        c,
        0.0,
        10.0,
    )
    .expect("vertex hit");
    assert_eq!(hit_vert.kind, ExactHitKind::Vertex);
    assert!((hit_vert.t - 5.0).abs() < 1.0e-15);

    // Rotated oblique plane: plane x + y + z = 3.0.
    let ra = Point3::new(3.0, 0.0, 0.0);
    let rb = Point3::new(0.0, 3.0, 0.0);
    let rc = Point3::new(0.0, 0.0, 3.0);
    let origin = Point3::new(0.0, 0.0, 0.0);
    let dir = Vec3::new(1.0, 1.0, 1.0);
    let t_rot = ray_triangle_exact_volume(origin, dir, ra, rb, rc, 0.0, f64::INFINITY)
        .expect("rotated plane hit");
    assert!((t_rot - 1.0).abs() < 1.0e-15);

    // Strict t > t_min excludes exact t == 0.0 self-hit, whereas inclusive accepts it.
    let self_origin = Point3::new(0.5, 0.5, 5.0);
    let inc = ray_triangle_exact_volume_classified(
        self_origin,
        Vec3::new(0.0, 0.0, 1.0),
        a,
        b,
        c,
        0.0,
        10.0,
    )
    .expect("inclusive t==0 hit");
    assert_eq!(inc.t.to_bits(), 0.0_f64.to_bits());
    assert!(
        ray_triangle_exact_volume_strict_min(
            self_origin,
            Vec3::new(0.0, 0.0, 1.0),
            a,
            b,
            c,
            0.0,
            10.0,
        )
        .is_none()
    );

    // Coplanar ray in z = 5 plane must refuse cleanly with None (no 0/0 NaN).
    assert!(
        ray_triangle_exact_volume(
            Point3::new(-1.0, 0.5, 5.0),
            Vec3::new(1.0, 0.0, 0.0),
            a,
            b,
            c,
            0.0,
            100.0,
        )
        .is_none()
    );
    // Parallel ray above plane refuses cleanly.
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.5, 0.5, 6.0),
            Vec3::new(1.0, 0.0, 0.0),
            a,
            b,
            c,
            0.0,
            100.0,
        )
        .is_none()
    );
    // Degenerate zero-area triangle refuses cleanly.
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.5, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            a,
            b,
            Point3::new(1.0, 0.0, 5.0),
            0.0,
            10.0,
        )
        .is_none()
    );
    // Non-finite inputs refuse cleanly (`None` / `NaN`).
    assert!(
        ray_triangle_exact_volume(
            Point3::new(f64::NAN, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            a,
            b,
            c,
            0.0,
            10.0,
        )
        .is_none()
    );
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.5, 0.5, 0.0),
            Vec3::new(0.0, 0.0, f64::INFINITY),
            a,
            b,
            c,
            0.0,
            10.0,
        )
        .is_none()
    );
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.5, 0.5, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            a,
            b,
            c,
            10.0,
            5.0,
        )
        .is_none()
    );
    assert!(
        signed_volume_exact(
            [f64::INFINITY, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0, 0.0, 1.0],
            [0.0; 3],
        )
        .is_nan()
    );
}

#[test]
fn g3_metamorphic_translation_scale_and_cyclic_permutation() {
    let a = Point3::new(0.25, -0.5, 3.0);
    let b = Point3::new(1.75, 0.25, 3.5);
    let c = Point3::new(-0.5, 1.5, 2.75);
    let origin = Point3::new(0.375, 0.25, -1.0);
    let dir = Vec3::new(0.125, 0.0, 1.0);

    let base = ray_triangle_exact_volume_classified(origin, dir, a, b, c, 0.0, f64::INFINITY)
        .expect("base hit");

    // Cyclic vertex permutations preserve exact hit, kind, orientation, and t.
    for (p0, p1, p2) in [(b, c, a), (c, a, b)] {
        let perm =
            ray_triangle_exact_volume_classified(origin, dir, p0, p1, p2, 0.0, f64::INFINITY)
                .expect("cyclic permutation hit");
        assert_eq!(perm.kind, base.kind);
        assert_eq!(perm.orientation_sign, base.orientation_sign);
        assert!((perm.t - base.t).abs() <= 4.0 * f64::EPSILON * base.t.abs());
    }

    // Large exact-dyadic world translations (+2^20 ~ 1.05e6 and +2^24 ~ 1.68e7).
    for shift in [1_048_576.0, 16_777_216.0] {
        let tr = |p: Point3| Point3::new(p.x + shift, p.y - shift, p.z + 0.5 * shift);
        let shifted = ray_triangle_exact_volume_classified(
            tr(origin),
            dir,
            tr(a),
            tr(b),
            tr(c),
            0.0,
            f64::INFINITY,
        )
        .expect("translated hit");
        assert_eq!(shifted.kind, base.kind);
        assert_eq!(shifted.orientation_sign, base.orientation_sign);
        assert!(
            (shifted.t - base.t).abs() <= 1.0e-12 * base.t.abs(),
            "translation shift {shift}: base={}, shifted={}",
            base.t,
            shifted.t
        );
    }

    // Uniform scaling across 12 orders of magnitude (1e-6 to 1e6).
    for scale in [1.0e-6, 1.0e-3, 1.0e3, 1.0e6] {
        let sc = |p: Point3| Point3::new(p.x * scale, p.y * scale, p.z * scale);
        let scaled = ray_triangle_exact_volume_classified(
            sc(origin),
            dir,
            sc(a),
            sc(b),
            sc(c),
            0.0,
            f64::INFINITY,
        )
        .expect("scaled hit");
        assert_eq!(scaled.kind, base.kind);
        assert_eq!(scaled.orientation_sign, base.orientation_sign);
        let expected_t = base.t * scale;
        assert!(
            (scaled.t - expected_t).abs() <= 1.0e-12 * expected_t.abs(),
            "scale {scale}: expected={expected_t:e}, got={:e}",
            scaled.t
        );
    }
}

/// Shoot `count` rays from inside a closed mesh aimed directly at shared edges,
/// vertices, and `1e-15 rad` near-grazing offsets; assert ZERO leaks (every ray
/// must hit) and exact BVH-vs-brute-force agreement on sampled rays.
fn assert_closed_mesh_watertight(
    label: &str,
    soup: &Soup,
    center: Point3,
    scale: f64,
    dir_scale: f64,
    count: usize,
    seed: u64,
) {
    let bvh_dfs = Bvh::build(soup);
    let (bvh_veb, _) = Bvh::build_sah_veb(soup).expect("sah_veb build");
    let mut rng = SplitMix64::new(seed);
    let n_tris = soup.triangles.len();

    for i in 0..count {
        let ti = (rng.next_u64() as usize) % n_tris;
        let [a, b, c] = soup.tri(ti);
        // Target either an exact shared edge midpoint/point, an exact vertex, or
        // a 1e-15 rad grazing offset off an edge.
        let target = match i % 4 {
            0 => {
                // Exact shared edge (parametrized point along AB, BC, or CA).
                let u = rng.range(0.0, 1.0);
                let (p0, p1) = match (i / 4) % 3 {
                    0 => (a, b),
                    1 => (b, c),
                    _ => (c, a),
                };
                Point3::new(
                    p0.x + u * (p1.x - p0.x),
                    p0.y + u * (p1.y - p0.y),
                    p0.z + u * (p1.z - p0.z),
                )
            }
            1 => {
                // Exact vertex.
                match (i / 4) % 3 {
                    0 => a,
                    1 => b,
                    _ => c,
                }
            }
            2 => {
                // Near-grazing 1e-15 rad offset around a shared edge.
                let u = rng.range(0.05, 0.95);
                let mid = Point3::new(
                    a.x + u * (b.x - a.x),
                    a.y + u * (b.y - a.y),
                    a.z + u * (b.z - a.z),
                );
                let jitter = 1.0e-15 * scale;
                Point3::new(
                    mid.x + rng.range(-jitter, jitter),
                    mid.y + rng.range(-jitter, jitter),
                    mid.z + rng.range(-jitter, jitter),
                )
            }
            _ => {
                // Near-grazing 1e-15 rad offset around a vertex.
                let jitter = 1.0e-15 * scale;
                Point3::new(
                    a.x + rng.range(-jitter, jitter),
                    a.y + rng.range(-jitter, jitter),
                    a.z + rng.range(-jitter, jitter),
                )
            }
        };

        let raw_dir = target.delta_from(center);
        let dir = Vec3::new(
            raw_dir.x * dir_scale,
            raw_dir.y * dir_scale,
            raw_dir.z * dir_scale,
        );
        if dir.x == 0.0 && dir.y == 0.0 && dir.z == 0.0 {
            continue;
        }

        let hit_veb = bvh_veb.raycast_exact_classified(soup, center, dir, 0.0, f64::INFINITY);
        assert!(
            hit_veb.is_some(),
            "WATER-TIGHTNESS LEAK on {label} at ray {i} (mode={}): center={center:?}, dir={dir:?}",
            i % 4
        );
        let hit_dfs = bvh_dfs.raycast_exact_classified(soup, center, dir, 0.0, f64::INFINITY);
        assert_eq!(
            hit_veb, hit_dfs,
            "DFS vs SAH+vEB exact hit mismatch on {label} ray {i}"
        );

        // Spot-check exact match against brute-force scan (including exact t & tri_index).
        if i % 250 == 0 {
            let bf = brute_force_exact_hit(soup, center, dir, 0.0, f64::INFINITY);
            assert_eq!(
                hit_veb, bf,
                "BVH vs brute-force exact hit mismatch on {label} ray {i}"
            );
        }
    }
}

#[test]
fn watertight_100k_grazing_rays_cube_icosphere_large_offset_and_tiny_1e_120() {
    let origin = Point3::new(0.0, 0.0, 0.0);

    // 1. Unit closed cube: 25,000 shared-edge/vertex/grazing rays.
    let unit_cube = cube(origin, 1.0);
    assert_closed_mesh_watertight(
        "unit_cube",
        &unit_cube,
        Point3::new(0.013, -0.027, 0.019),
        1.0,
        1.0,
        25_000,
        0x1111_0001,
    );

    // 2. Closed icosphere (320 triangles, high-valence vertices & dense shared edges): 30,000 rays.
    let ico = icosphere(origin, 1.0, 2);
    assert_closed_mesh_watertight(
        "icosphere_sub2",
        &ico,
        Point3::new(0.07, -0.11, 0.05),
        1.0,
        1.0,
        30_000,
        0x2222_0002,
    );

    // 3. Large world-offset translated closed icosphere at ~1e7 m: 25,000 rays.
    let offset = [1.0e7, -1.0e7, 1.0e7];
    let ico_far = translate_and_scale_soup(&ico, 1.0, offset);
    assert_closed_mesh_watertight(
        "icosphere_1e7_offset",
        &ico_far,
        Point3::new(offset[0] + 0.03, offset[1] - 0.04, offset[2] + 0.02),
        1.0,
        1.0,
        25_000,
        0x3333_0003,
    );

    // 4. Tiny 1e-120 scaled closed cube (both matched dir ~ 1e-120 and unit dir ~ 1.0): 20,000 rays.
    let tiny_scale = 1.0e-120;
    let tiny_cube = translate_and_scale_soup(&unit_cube, tiny_scale, [0.0; 3]);
    assert_closed_mesh_watertight(
        "tiny_cube_1e-120_matched_dir",
        &tiny_cube,
        Point3::new(0.01 * tiny_scale, -0.02 * tiny_scale, 0.015 * tiny_scale),
        tiny_scale,
        1.0,
        10_000,
        0x4444_0004,
    );
    assert_closed_mesh_watertight(
        "tiny_cube_1e-120_unit_dir",
        &tiny_cube,
        Point3::new(0.01 * tiny_scale, -0.02 * tiny_scale, 0.015 * tiny_scale),
        tiny_scale,
        1.0e120,
        10_000,
        0x5555_0005,
    );
}

#[test]
fn quantized_bvh_extrema_inflation_16bit_21bit_and_seam_grazing_recovery() {
    let origin = Point3::new(0.0, 0.0, 0.0);
    let mesh = icosphere(origin, 1.0, 2);
    let root_bounds = mesh.positions.iter().fold(
        Aabb::new(mesh.positions[0], mesh.positions[0]),
        |acc, &p| acc.union(&Aabb::new(p, p)),
    );

    // Verify 16-bit (65535) and 21-bit (2097151) global monotone codecs across
    // both DFS and SAH+vEB layouts + standalone `encapsulate_decoded_extrema`.
    for levels in [65_535_u32, 2_097_151_u32] {
        let codec = |p: [f64; 3]| -> [f64; 3] {
            [
                quantize_uniform(p[0], root_bounds.min.x - 0.1, root_bounds.max.x + 0.1, levels),
                quantize_uniform(p[1], root_bounds.min.y - 0.1, root_bounds.max.y + 0.1, levels),
                quantize_uniform(p[2], root_bounds.min.z - 0.1, root_bounds.max.z + 0.1, levels),
            ]
        };

        let mut bvh_dfs = Bvh::build(&mesh);
        bvh_dfs.encapsulate_decoded_extrema(codec);
        let (mut bvh_veb, _) = Bvh::build_sah_veb(&mesh).expect("sah_veb");
        bvh_veb.encapsulate_decoded_extrema(codec);

        let mut flat = Bvh::build_sah_veb(&mesh).expect("sah_veb").0.export_flat_nodes();
        encapsulate_decoded_extrema(&mut flat, codec);
        assert_eq!(flat, bvh_veb.export_flat_nodes());

        for (layout_name, bvh) in [("dfs", &bvh_dfs), ("veb", &bvh_veb)] {
            let nodes = bvh.export_flat_nodes();
            let order = bvh.order();
            // Recursive check from root 0: every decoded vertex inside a leaf
            // must be contained by that leaf AND every ancestor all the way to root.
            fn verify_subtree(
                nodes: &[fs_rep_mesh::BvhFlatNode],
                order: &[u32],
                mesh: &Soup,
                codec: &impl Fn([f64; 3]) -> [f64; 3],
                idx: usize,
                ancestors: &mut Vec<Aabb>,
                layout_name: &str,
                levels: u32,
            ) {
                let n = &nodes[idx];
                ancestors.push(n.bounds);
                if n.leaf_count > 0 {
                    for i in n.a..(n.a + n.leaf_count) {
                        let [a, b, c] = mesh.tri(order[i as usize] as usize);
                        for p in [a, b, c] {
                            let q = codec([p.x, p.y, p.z]);
                            let qp = Point3::new(q[0], q[1], q[2]);
                            for (depth, anc) in ancestors.iter().enumerate() {
                                assert!(
                                    anc.contains(qp),
                                    "{layout_name} levels={levels}: decoded vertex {qp:?} escaped ancestor at depth {depth}: {anc:?}"
                                );
                            }
                        }
                    }
                } else {
                    verify_subtree(
                        nodes,
                        order,
                        mesh,
                        codec,
                        n.a as usize,
                        ancestors,
                        layout_name,
                        levels,
                    );
                    verify_subtree(
                        nodes,
                        order,
                        mesh,
                        codec,
                        n.b as usize,
                        ancestors,
                        layout_name,
                        levels,
                    );
                }
                ancestors.pop();
            }

            let mut ancestors = Vec::new();
            verify_subtree(&nodes, order, &mesh, &codec, 0, &mut ancestors, layout_name, levels);
        }
    }

    // Also verify per-leaf local monotone quantization codec (`encapsulate_decoded_extrema_per_leaf`).
    let (mut bvh_local, _) = Bvh::build_sah_veb(&mesh).expect("sah_veb");
    let orig_nodes = bvh_local.export_flat_nodes();
    bvh_local.encapsulate_decoded_extrema_per_leaf(|_idx, lb, p| {
        // Slightly expanded local grid quantization (16-bit over a 1% padded local box).
        let pad = 0.01;
        [
            quantize_uniform(p[0], lb.min.x - pad, lb.max.x + pad, 65_535),
            quantize_uniform(p[1], lb.min.y - pad, lb.max.y + pad, 65_535),
            quantize_uniform(p[2], lb.min.z - pad, lb.max.z + pad, 65_535),
        ]
    });
    let inflated_local = bvh_local.export_flat_nodes();
    assert!(inflated_local[0].bounds.min.x <= orig_nodes[0].bounds.min.x);
    assert!(inflated_local[0].bounds.max.x >= orig_nodes[0].bounds.max.x);

    // Synthetic seam-grazing regression test:
    // Build BVH from pre-quantized vertices, decode mesh vertices through a 16-bit
    // monotone codec whose quantization rounds `x_max` outward past the original
    // leaf AABB, and shoot a ray grazing the decoded seam.
    // Without `encapsulate_decoded_extrema`: the uninflated BVH culls the leaf (MISS!).
    // With `encapsulate_decoded_extrema`: the inflated BVH hits 100%!
    let grid_lo = 0.0;
    let grid_hi = 10.0;
    let levels_16 = 65_535_u32;
    let step = (grid_hi - grid_lo) / (levels_16 as f64);
    let codec_16 = |p: [f64; 3]| -> [f64; 3] {
        [
            quantize_uniform(p[0], grid_lo, grid_hi, levels_16),
            quantize_uniform(p[1], grid_lo, grid_hi, levels_16),
            quantize_uniform(p[2], grid_lo, grid_hi, levels_16),
        ]
    };

    // Place edge vertex at `0.6 * step` above grid line `k = 1000`, so rounding
    // pushes it UP by `+0.4 * step` beyond the pre-quantized leaf AABB `max.x`.
    let x_raw = 1000.6 * step;
    let x_quant = codec_16([x_raw, 0.0, 0.0])[0];
    assert!(
        x_quant > x_raw + 0.3 * step,
        "test setup requires upward quantization rounding"
    );

    let raw_soup = Soup {
        positions: vec![
            Point3::new(0.0, 0.0, 5.0),
            Point3::new(x_raw, 0.0, 5.0),
            Point3::new(x_raw, 1.0, 5.0),
            Point3::new(0.0, 1.0, 5.0),
        ],
        triangles: vec![[0, 1, 2], [0, 2, 3]],
    };
    let decoded_soup = Soup {
        positions: raw_soup
            .positions
            .iter()
            .map(|&p| {
                let q = codec_16([p.x, p.y, p.z]);
                Point3::new(q[0], q[1], q[2])
            })
            .collect(),
        triangles: raw_soup.triangles.clone(),
    };

    let bvh_uninflated = Bvh::build(&raw_soup);
    let mut bvh_inflated = Bvh::build(&raw_soup);
    bvh_inflated.encapsulate_decoded_extrema(codec_16);

    // Ray grazes between `x_raw` and `x_quant` inside the decoded triangle.
    let x_ray = 0.5 * (x_raw + x_quant);
    let ray_o = Point3::new(x_ray, 0.5, 0.0);
    let ray_d = Vec3::new(0.0, 0.0, 1.0);

    // Brute-force on the decoded triangle definitely hits.
    assert!(
        brute_force_exact_hit(&decoded_soup, ray_o, ray_d, 0.0, 20.0).is_some(),
        "ray must hit the decoded triangle"
    );
    // Uninflated BVH (built on pre-quantized bounds) falsely culls the ray!
    assert!(
        bvh_uninflated
            .raycast_exact_classified(&decoded_soup, ray_o, ray_d, 0.0, 20.0)
            .is_none(),
        "uninflated BVH should falsely cull a ray in the quantization overhang"
    );
    // Inflated BVH hits 100% identically to brute-force!
    let hit_inflated = bvh_inflated
        .raycast_exact_classified(&decoded_soup, ray_o, ray_d, 0.0, 20.0)
        .expect("inflated BVH must hit the decoded triangle");
    assert_eq!(
        Some(hit_inflated),
        brute_force_exact_hit(&decoded_soup, ray_o, ray_d, 0.0, 20.0)
    );
}

#[test]
fn g5_multithreaded_bitwise_determinism() {
    let ico = icosphere(Point3::new(0.0, 0.0, 0.0), 1.0, 2);
    let (bvh, _) = Bvh::build_sah_veb(&ico).expect("sah_veb");

    let mut rng = SplitMix64::new(0xDE7E_1234_u64);
    let rays: Vec<(Point3, Vec3)> = (0..1024)
        .map(|i| {
            let [a, b, _] = ico.tri(i % ico.triangles.len());
            let o = Point3::new(
                rng.range(-0.1, 0.1),
                rng.range(-0.1, 0.1),
                rng.range(-0.1, 0.1),
            );
            let mid = Point3::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z));
            (o, mid.delta_from(o))
        })
        .collect();

    let eval_all = || -> Vec<Option<(u64, u32, ExactHitKind, i8)>> {
        rays.iter()
            .map(|&(o, d)| {
                bvh.raycast_exact_classified(&ico, o, d, 0.0, f64::INFINITY)
                    .map(|h| (h.t.to_bits(), h.tri_index, h.kind, h.orientation_sign))
            })
            .collect()
    };

    let baseline = eval_all();
    assert_eq!(baseline, eval_all());

    std::thread::scope(|s| {
        let handles: Vec<_> = (0..4).map(|_| s.spawn(|| eval_all())).collect();
        for h in handles {
            assert_eq!(baseline, h.join().expect("worker thread"));
        }
    });
}

#[test]
fn g0_adversarial_fast_path_underflow_and_anisotropic_column_scaling() {
    // Regression 1: nonzero `a[1] * b[2] = 1e-400` underflows to `0.0` in naive f64,
    // while `c[0] = -1e300` amplifies it to `-1e-100`, dominating `+1.0 * 1e-280`.
    // Fast path MUST NOT short-circuit to `+1e-280`; exact volume is `-1e-100 < 0`!
    let x = [1.0, 1.0e-200, 0.0];
    let y = [0.0, 1.0, 1.0e-200];
    let o = [0.0, 0.0, 0.0];
    let z = [-1.0e300, 0.0, 1.0e-280];
    let w = [0.0, 0.0, 0.0];
    let sv = signed_volume_exact_scaled(x, y, o, z, w).expect("finite inputs");
    assert_eq!(sv.sign(), -1, "underflowing cross term amplified by 1e300 must be negative");
    let v = sv.to_f64();
    assert!(
        (v / (-1.0e-100) - 1.0).abs() < 1.0e-12,
        "expected -1e-100, got {v:e}"
    );
    assert_eq!(
        signed_volume_exact(x, y, o, z, w).to_bits(),
        (-signed_volume_exact(y, x, o, z, w)).to_bits()
    );

    // Regression 2: anisotropic coordinate scales (`1e100` on axis 0 vs `1e-100` on
    // axes 1 and 2) with cancelling `z[1] == w[1]`, `z[2] == w[2]` — exact volume is
    // `(1e-100)*(1e-100)*1.0 = +1e-200` (row-only scaling would underflow `two_prod`!).
    let v_aniso = signed_volume_exact(
        [1.0e100, 1.0e-100, 0.0],
        [1.0e100, 0.0, 1.0e-100],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    );
    assert!(v_aniso > 0.0 && (v_aniso / 1.0e-200 - 1.0).abs() < 1.0e-12, "got {v_aniso:e}");

    // Even at `1e200` vs `1e-200` (true volume = `1e-400`), scaled volume keeps exact sign!
    let sv_aniso = signed_volume_exact_scaled(
        [1.0e200, 1.0e-200, 0.0],
        [1.0e200, 0.0, 1.0e-200],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    )
    .expect("finite anisotropic inputs");
    assert_eq!(sv_aniso.sign(), 1);
}

#[test]
fn g1_high_cancellation_hit_distance_accuracy_and_underflow_sign_rejection() {
    // Regression 3: oblique triangle whose `num = ((b-a) × (c-a)) · (a - o)` suffers
    // ~14 digits of cancellation (`value / scale ~ 3e-15 > 8 * EPSILON`), where an
    // unrefined fast-path magnitude would lose ~40% of `t` and break cyclic invariance.
    // Every vertex is an exact integer lying in the exact plane `-11x - 13y + 10z = 0`,
    // and `(0, 0, 0)` lies strictly inside the triangle (barycentric ~ (0.5, 0.067, 0.433)).
    let ta = Point3::new(1.3e7, -1.1e7, 0.0);
    let tb = Point3::new(-1.3e7, 1.1e7 + 10.0, 13.0);
    let tc = Point3::new(-1.3e7 + 10.0, 1.1e7 - 10.0, -2.0);
    // Ray from `(0, 0, -1e-7)` along `(0, 0, 1)` hits the plane at exact `t = 1e-7`.
    let origin = Point3::new(0.0, 0.0, -1.0e-7);
    let dir = Vec3::new(0.0, 0.0, 1.0);
    let h0 = ray_triangle_exact_volume_classified(origin, dir, ta, tb, tc, 0.0, 10.0)
        .expect("oblique cancellation hit");
    assert!(
        (h0.t - 1.0e-7).abs() <= 1.0e-12 * 1.0e-7,
        "expected exact t=1e-7 under 14-digit cancellation, got {:.16e}",
        h0.t
    );
    // Cyclic permutations must match to tight relative tolerance!
    for (p0, p1, p2) in [(tb, tc, ta), (tc, ta, tb)] {
        let hp = ray_triangle_exact_volume_classified(origin, dir, p0, p1, p2, 0.0, 10.0)
            .expect("cyclic permutation hit");
        assert!(
            (hp.t - h0.t).abs() <= 1.0e-12 * h0.t,
            "cyclic permutation mismatch: h0={:.16e}, hp={:.16e}",
            h0.t,
            hp.t
        );
    }

    // Regression 4: tiny backward hit (`t = -1e-350`) must NOT underflow to `-0.0`
    // and falsely satisfy `t >= 0.0`; tiny forward hit (`t = +1e-350`) must NOT
    // falsely satisfy `t <= 0.0`.
    let tiny_a = Point3::new(-1.0, -1.0, 0.0);
    let tiny_b = Point3::new(1.0, -1.0, 0.0);
    let tiny_c = Point3::new(0.0, 1.0, 0.0);
    // Triangle at z = 0, origin at z = 1e-200, dir = (0, 0, 1e150) => exact t = -1e-350 < 0!
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.0, 0.0, 1.0e-200),
            Vec3::new(0.0, 0.0, 1.0e150),
            tiny_a,
            tiny_b,
            tiny_c,
            0.0,
            1.0,
        )
        .is_none(),
        "backward hit at t=-1e-350 must be rejected for t_min=0.0"
    );
    // Origin at z = -1e-200, dir = (0, 0, 1e150) => exact t = +1e-350 > 0, must be rejected for t_max=0.0!
    assert!(
        ray_triangle_exact_volume(
            Point3::new(0.0, 0.0, -1.0e-200),
            Vec3::new(0.0, 0.0, 1.0e150),
            tiny_a,
            tiny_b,
            tiny_c,
            -1.0,
            0.0,
        )
        .is_none(),
        "forward hit at t=+1e-350 must be rejected for t_max=0.0"
    );

    // Regression 5: MeshChart::raycast_exact and MeshChart::raycast_exact_classified parity.
    let chart = MeshChart::new(cube(Point3::new(0.0, 0.0, 0.0), 1.0));
    let hit = chart
        .raycast_exact(Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), 0.0, 10.0)
        .expect("MeshChart::raycast_exact hits cube shared edge");
    let hit_c = chart
        .raycast_exact_classified(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            0.0,
            10.0,
        )
        .expect("MeshChart::raycast_exact_classified hits cube shared edge");
    assert_eq!(hit.t.to_bits(), hit_c.t.to_bits());
    assert_eq!(hit.tri_index, hit_c.tri_index);
    assert_eq!(hit_c.kind, ExactHitKind::Edge);
    assert!((hit.t - 1.0).abs() < 1.0e-15);
}
