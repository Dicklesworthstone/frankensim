//! Analytic primitive narrowphase gauntlet (bead
//! `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! - G3 `SE(3)` invariance: for each of the 13 analytic pairs, 10,000
//!   random configurations under 10,000 random rigid motions keep the
//!   contact count, depth to <= 1e-12, and transform normal, position and
//!   both witnesses to <= 1e-12 (plane pairs at arbitrary tilts; only rare
//!   near-coincident sphere/capsule pairs with `1e-15 < sep < 1e-3` use the
//!   explicit `4 * eps * scale / sep` `f64` subtraction-conditioning bound);
//! - symmetry: `collide(B, A)` is the exact mirror of `collide(A, B)`
//!   (negated normal and second tangent, swapped witnesses);
//! - frame law on every emitted contact: `| |n| - 1 |`, `|n.t1|`,
//!   `|n.t2|` <= 1e-14 and `det [n, t1, t2] = +1`;
//! - G0 oracles computed here independently of the kernels: sphere pairs
//!   against signed distance, plane pairs against the deepest support
//!   point, capsule-capsule and capsule-box against golden-section
//!   segment distances and the zonotope penetration depth, box-box
//!   against a world-frame 15-axis SAT; witnesses lie on the surfaces;
//! - degeneracy regressions: parallel capsules (angles 0, 1e-6, 1e-4),
//!   a capsule centreline piercing a box centre (MuJoCo `026907613`), a
//!   flat cylinder cap on a tilted plane (MuJoCo `#1949`), coincident
//!   sphere centres, the 8-vertex rotated square-on-square manifold, a
//!   crossed edge-edge box contact and a capsule lying on a box face;
//! - resting stack: a ground plane plus 4 alternately yawed plates keep
//!   their full 4 + 8 + 8 + 8 manifold under 1,000 steps of 1e-13 pose
//!   noise with < 1e-12 jitter, while the 4 deepest points of each 8-point
//!   patch (what a cull-to-4 would keep) jump by centimetres;
//! - roller tangent hints align `tangent1` (mecanum 45 deg, omni 90 deg).

use fs_contact::primitives::{
    BOX_BOX_MAX_CONTACTS, ColliderPose, ColliderShape, ContactPoint, ContactQuery,
    MAX_PRIMITIVE_CONTACTS, PosedPrimitive, ShapeKind, collide, make_contact_frame, max_contacts,
};

// ---------------------------------------------------------------------------
// Deterministic helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn direction(&mut self) -> [f64; 3] {
        loop {
            let v = [
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            ];
            let n2 = dot(v, v);
            if n2 > 1e-4 && n2 <= 1.0 {
                return scale(v, 1.0 / n2.sqrt());
            }
        }
    }

    fn quaternion(&mut self) -> [f64; 4] {
        let d = self.direction();
        [self.range(-1.0, 1.0), d[0], d[1], d[2]]
    }

    fn pose(&mut self, spread: f64) -> ColliderPose {
        let p = [
            self.range(-spread, spread),
            self.range(-spread, spread),
            self.range(-spread, spread),
        ];
        ColliderPose::from_quaternion(p, self.quaternion()).expect("pose")
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn max_abs(a: [f64; 3]) -> f64 {
    a[0].abs().max(a[1].abs()).max(a[2].abs())
}

fn posed(shape: ColliderShape, pose: ColliderPose) -> PosedPrimitive {
    PosedPrimitive::new(shape, pose).expect("admits")
}

fn collide_vec(a: &PosedPrimitive, b: &PosedPrimitive, q: &ContactQuery) -> Vec<ContactPoint> {
    let mut out = [ContactPoint::ZERO; MAX_PRIMITIVE_CONTACTS];
    let n = collide(a, b, q, &mut out).expect("analytic pair");
    out[..n].to_vec()
}

fn assert_frame_law(c: &ContactPoint, context: &str) {
    let f = c.frame();
    for row in f {
        assert!((norm(row) - 1.0).abs() <= 1e-14, "{context}: unit {c:?}");
    }
    assert!(dot(f[0], f[1]).abs() <= 1e-14, "{context}: n.t1 {c:?}");
    assert!(dot(f[0], f[2]).abs() <= 1e-14, "{context}: n.t2 {c:?}");
    assert!(dot(f[1], f[2]).abs() <= 1e-14, "{context}: t1.t2 {c:?}");
    let det = dot(cross(f[0], f[1]), f[2]);
    assert!((det - 1.0).abs() <= 1e-14, "{context}: det {det}");
    assert!(c.distance.is_finite() && c.position.iter().all(|v| v.is_finite()));
}

const PAIRS: [(ShapeKind, ShapeKind); 13] = [
    (ShapeKind::Plane, ShapeKind::Sphere),
    (ShapeKind::Plane, ShapeKind::Capsule),
    (ShapeKind::Plane, ShapeKind::Ellipsoid),
    (ShapeKind::Plane, ShapeKind::Cylinder),
    (ShapeKind::Plane, ShapeKind::Box),
    (ShapeKind::Sphere, ShapeKind::Sphere),
    (ShapeKind::Sphere, ShapeKind::Capsule),
    (ShapeKind::Sphere, ShapeKind::Ellipsoid),
    (ShapeKind::Sphere, ShapeKind::Cylinder),
    (ShapeKind::Sphere, ShapeKind::Box),
    (ShapeKind::Capsule, ShapeKind::Capsule),
    (ShapeKind::Capsule, ShapeKind::Box),
    (ShapeKind::Box, ShapeKind::Box),
];

fn random_shape(kind: ShapeKind, rng: &mut Rng) -> ColliderShape {
    match kind {
        ShapeKind::Plane => ColliderShape::Plane,
        ShapeKind::Sphere => ColliderShape::Sphere {
            radius: rng.range(0.1, 0.8),
        },
        ShapeKind::Capsule => ColliderShape::Capsule {
            radius: rng.range(0.05, 0.4),
            half_length: rng.range(0.1, 0.8),
        },
        ShapeKind::Ellipsoid => ColliderShape::Ellipsoid {
            radii: [
                rng.range(0.1, 0.8),
                rng.range(0.1, 0.8),
                rng.range(0.1, 0.8),
            ],
        },
        ShapeKind::Cylinder => ColliderShape::Cylinder {
            radius: rng.range(0.1, 0.6),
            half_length: rng.range(0.1, 0.8),
        },
        ShapeKind::Box => ColliderShape::Box {
            half_extents: [
                rng.range(0.1, 0.8),
                rng.range(0.1, 0.8),
                rng.range(0.1, 0.8),
            ],
        },
    }
}

/// A random configuration of the pair, biased toward contact.
fn random_pair(ka: ShapeKind, kb: ShapeKind, rng: &mut Rng) -> (PosedPrimitive, PosedPrimitive) {
    let sa = random_shape(ka, rng);
    let sb = random_shape(kb, rng);
    let pa = rng.pose(0.5);
    let rb = sb.bounding_radius().expect("second shape is bounded");
    let mut pb = rng.pose(0.0);
    pb.position = if ka == ShapeKind::Plane {
        let h = rng.range(-0.5 * rb, 1.1 * rb);
        let lateral = scale(rng.direction(), 0.7);
        add(add(pa.position, scale(pa.axis(2), h)), lateral)
    } else {
        let ra = sa.bounding_radius().expect("bounded");
        let reach = rng.range(0.0, 1.05) * (ra + rb);
        add(pa.position, scale(rng.direction(), reach))
    };
    (posed(sa, pa), posed(sb, pb))
}

fn moved(p: &PosedPrimitive, motion: &ColliderPose) -> PosedPrimitive {
    posed(*p.shape(), motion.compose(p.pose()))
}

// ---------------------------------------------------------------------------
// G3 invariance and symmetry
// ---------------------------------------------------------------------------

const G3_BASE_TOL: f64 = 1e-12;

fn round_pair_radius_and_half_length(p: &PosedPrimitive) -> Option<(f64, f64)> {
    match *p.shape() {
        ColliderShape::Sphere { radius } => Some((radius, 0.0)),
        ColliderShape::Capsule {
            radius,
            half_length,
        } => Some((radius, half_length)),
        _ => None,
    }
}

/// Per-component `[position, normal, witness_1, witness_2]` invariance
/// tolerances. Every pair and every well-separated pose keeps `G3_BASE_TOL`
/// (`1e-12`). For sphere/capsule pairs whose normal is `normalize(v2 - v1)`
/// at tiny separation `sep = distance + r1 + r2` (`1e-15 < sep < 1e-3`),
/// separately transforming `a` and `b` in `f64` adds irreducible
/// `O(f64::EPSILON * scale)` endpoint rounding before subtraction, rotating
/// the exact unit normal by `O(f64::EPSILON * scale / sep)` (propagating
/// `r1 * dn`, `r2 * dn`, and `0.5 * |r1 - r2| * dn` into the witnesses and
/// midpoint; depth itself stays strictly `<= 1e-12`).
fn g3_tolerances(
    a: &PosedPrimitive,
    b: &PosedPrimitive,
    ma: &PosedPrimitive,
    mb: &PosedPrimitive,
    motion: &ColliderPose,
    distance: f64,
) -> ([f64; 4], bool) {
    let Some(((r1, h1), (r2, h2))) =
        round_pair_radius_and_half_length(a).zip(round_pair_radius_and_half_length(b))
    else {
        return ([G3_BASE_TOL; 4], false);
    };
    let sep = distance + r1 + r2;
    if !(sep > 1e-15 && sep < 1e-3) {
        return ([G3_BASE_TOL; 4], false);
    }
    let pos_scale = norm(a.pose().position)
        .max(norm(b.pose().position))
        .max(norm(ma.pose().position))
        .max(norm(mb.pose().position))
        .max(norm(motion.position))
        .max(1.0)
        + h1
        + h2;
    let cond = 4.0 * f64::EPSILON * pos_scale / sep;
    if cond <= G3_BASE_TOL {
        return ([G3_BASE_TOL; 4], false);
    }
    let pos_tol = G3_BASE_TOL.max(0.5 * (r1 - r2).abs() * cond);
    let w1_tol = G3_BASE_TOL.max(r1 * cond);
    let w2_tol = G3_BASE_TOL.max(r2 * cond);
    ([pos_tol, cond, w1_tol, w2_tol], true)
}

#[test]
fn g3_rigid_motion_invariance_ten_thousand_poses_per_pair() {
    let mut rng = Rng(0x0063_D9A3);
    let q = ContactQuery::new(0.02);
    let mut cond_relaxed = 0_usize;
    for (ka, kb) in PAIRS {
        let mut seen = 0_usize;
        for case in 0..10_000 {
            let (a, b) = random_pair(ka, kb, &mut rng);
            let motion = rng.pose(2.0);
            let ctx = format!("{ka:?}-{kb:?} case {case}");
            let base = collide_vec(&a, &b, &q);
            let ma = moved(&a, &motion);
            let mb = moved(&b, &motion);
            let image = collide_vec(&ma, &mb, &q);
            assert_eq!(base.len(), image.len(), "{ctx}: count");
            for (c, d) in base.iter().zip(&image) {
                assert_frame_law(c, &ctx);
                assert_frame_law(d, &ctx);
                let (tols, relaxed) = g3_tolerances(&a, &b, &ma, &mb, &motion, c.distance);
                cond_relaxed += usize::from(relaxed);
                let checks = [
                    (
                        "position",
                        sub(motion.transform_point(c.position), d.position),
                        tols[0],
                    ),
                    (
                        "normal",
                        sub(motion.transform_vector(c.normal), d.normal),
                        tols[1],
                    ),
                    (
                        "witness_1",
                        sub(motion.transform_point(c.witness_1()), d.witness_1()),
                        tols[2],
                    ),
                    (
                        "witness_2",
                        sub(motion.transform_point(c.witness_2()), d.witness_2()),
                        tols[3],
                    ),
                ];
                for (what, err, tol) in checks {
                    assert!(
                        max_abs(err) <= tol,
                        "{ctx}: {what} moved by {err:?} (tol {tol:.3e})"
                    );
                }
                assert!(
                    (c.distance - d.distance).abs() <= G3_BASE_TOL,
                    "{ctx}: depth"
                );
            }
            seen += base.len();
        }
        assert!(
            seen >= 1_000,
            "{ka:?}-{kb:?}: only {seen} contacts exercised"
        );
    }
    assert!(
        cond_relaxed <= 100,
        "only rare near-coincident round-pair poses may relax past {G3_BASE_TOL:.1e}; got {cond_relaxed}"
    );
}

#[test]
fn swapped_arguments_give_the_exact_mirror_manifold() {
    let mut rng = Rng(0x5133);
    let q = ContactQuery::new(0.02);
    for (ka, kb) in PAIRS {
        for case in 0..2_000 {
            let (a, b) = random_pair(ka, kb, &mut rng);
            let ab = collide_vec(&a, &b, &q);
            let ba = collide_vec(&b, &a, &q);
            assert_eq!(ab.len(), ba.len(), "{ka:?}-{kb:?} case {case}");
            for (x, y) in ab.iter().zip(&ba) {
                assert_eq!(x.flipped(), *y, "{ka:?}-{kb:?} case {case}");
                assert_eq!(x.witness_1(), y.witness_2());
                assert_eq!(x.witness_2(), y.witness_1());
                assert_frame_law(y, "mirror");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// G0 oracles (independent of the kernels)
// ---------------------------------------------------------------------------

fn golden_min(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (lo, hi);
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    for _ in 0..200 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - g * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + g * (b - a);
            fd = f(d);
        }
    }
    f(lo).min(f(hi)).min(fc).min(fd)
}

fn point_segment_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab)).clamp(0.0, 1.0);
    norm(sub(p, add(a, scale(ab, t))))
}

fn point_box_distance(p_local: [f64; 3], h: [f64; 3]) -> f64 {
    let d = [
        (p_local[0].abs() - h[0]).max(0.0),
        (p_local[1].abs() - h[1]).max(0.0),
        (p_local[2].abs() - h[2]).max(0.0),
    ];
    norm(d)
}

fn segment_ends(p: &PosedPrimitive) -> ([f64; 3], [f64; 3], f64) {
    let ColliderShape::Capsule {
        radius,
        half_length,
    } = *p.shape()
    else {
        panic!("capsule expected")
    };
    let axis = scale(p.pose().axis(2), half_length);
    (
        sub(p.pose().position, axis),
        add(p.pose().position, axis),
        radius,
    )
}

/// Penetration of a segment (box frame centre `c`, unit axis `u`, half
/// length `l`) into a box and the corresponding box-frame exit unit vector
/// pointing toward the shifted capsule: support of the zonotope minus
/// `|offset|` over its six facet normals (box axes and box axis x segment
/// axis).
fn zonotope_depth_and_exit(c: [f64; 3], u: [f64; 3], l: f64, h: [f64; 3]) -> (f64, [f64; 3]) {
    let mut normals = vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for e in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
        let x = cross(e, u);
        let nx = norm(x);
        if nx > 1e-9 {
            normals.push(scale(x, 1.0 / nx));
        }
    }
    let mut best_depth = f64::INFINITY;
    let mut best_exit = [0.0; 3];
    for n in normals {
        let cp = dot(n, c);
        let d = h[0] * n[0].abs() + h[1] * n[1].abs() + h[2] * n[2].abs() + l * dot(n, u).abs()
            - cp.abs();
        if d < best_depth {
            best_depth = d;
            best_exit = scale(n, if cp < 0.0 { -1.0 } else { 1.0 });
        }
    }
    (best_depth, best_exit)
}

/// Independent `(shift, world_exit_dir)` for a capsule-box pair whose
/// centreline pierces the box interior (MuJoCo 4.1.1 `engine_collision_box.c`
/// `026907613` depth-shift branch).
fn capsule_box_depth_shift(a: &PosedPrimitive, b: &PosedPrimitive) -> Option<(f64, [f64; 3])> {
    let ColliderShape::Capsule {
        radius,
        half_length,
    } = *a.shape()
    else {
        return None;
    };
    let ColliderShape::Box { half_extents } = *b.shape() else {
        return None;
    };
    let c_loc = b.pose().inverse_transform_point(a.pose().position);
    let u_loc = b.pose().inverse_transform_vector(a.pose().axis(2));
    let (depth, exit_loc) = zonotope_depth_and_exit(c_loc, u_loc, half_length, half_extents);
    (depth > 0.0).then(|| (depth + radius, b.pose().transform_vector(exit_loc)))
}

/// World-frame separating-axis maximum for two boxes.
fn box_box_sat(a: &PosedPrimitive, b: &PosedPrimitive) -> f64 {
    let half = |p: &PosedPrimitive| match *p.shape() {
        ColliderShape::Box { half_extents } => half_extents,
        _ => panic!("box expected"),
    };
    let (ha, hb) = (half(a), half(b));
    let support = |p: &PosedPrimitive, h: [f64; 3], n: [f64; 3]| {
        (0..3)
            .map(|k| h[k] * dot(n, p.pose().axis(k)).abs())
            .sum::<f64>()
    };
    let d = sub(b.pose().position, a.pose().position);
    let mut axes = Vec::new();
    for k in 0..3 {
        axes.push(a.pose().axis(k));
        axes.push(b.pose().axis(k));
        for j in 0..3 {
            let x = cross(a.pose().axis(k), b.pose().axis(j));
            if norm(x) > 1e-6 {
                axes.push(scale(x, 1.0 / norm(x)));
            }
        }
    }
    axes.iter()
        .map(|n| dot(*n, d).abs() - support(a, ha, *n) - support(b, hb, *n))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Whether a contact normal is parallel to any face normal of two boxes.
fn is_face_normal(n: [f64; 3], a: &PosedPrimitive, b: &PosedPrimitive) -> bool {
    (0..3).any(|k| {
        dot(n, a.pose().axis(k)).abs() > 1.0 - 1e-9 || dot(n, b.pose().axis(k)).abs() > 1.0 - 1e-9
    })
}

#[test]
fn g0_oracles_agree_with_every_analytic_pair() {
    const TOL: f64 = 1e-11;
    let mut rng = Rng(0x00AC_1E00);
    let margin = 0.02;
    let q = ContactQuery::new(margin);
    for (ka, kb) in PAIRS {
        let mut hits = 0_usize;
        for case in 0..2_000 {
            let (a, b) = random_pair(ka, kb, &mut rng);
            let ctx = format!("{ka:?}-{kb:?} case {case}");
            let contacts = collide_vec(&a, &b, &q);
            hits += usize::from(!contacts.is_empty());
            let min_dist = contacts
                .iter()
                .map(|c| c.distance)
                .fold(f64::INFINITY, f64::min);

            // Witnesses lie on (or, for capsule sweeps, inside) the surfaces.
            // For depth-shifted Capsule-Box (MuJoCo `026907613`), the kernel
            // shifts the capsule by `+shift * dif`, collides, and shifts every
            // contact back via `distance -= shift`, `position -= 0.5 * shift * dif`.
            // The primary contact (`ci == 0`) has `normal == -dif` so its raw
            // witnesses lie on the surfaces; secondary contacts (`ci > 0`) keep
            // their shifted sphere-box normal `n != -dif`, adding the exact
            // offset `+-0.5 * shift * (dif + n)` to raw `witness_1`/`witness_2`.
            // Undoing the shift verifies both pre-shift witnesses to full `TOL`.
            let cb_shift = capsule_box_depth_shift(&a, &b);
            for (ci, c) in contacts.iter().enumerate() {
                let (w1, w2) = match cb_shift {
                    Some((shift, dif)) if ci > 0 => {
                        let upos = add(c.position, scale(dif, 0.5 * shift));
                        let udist = c.distance + shift;
                        let uw1 = sub(sub(upos, scale(c.normal, 0.5 * udist)), scale(dif, shift));
                        let uw2 = add(upos, scale(c.normal, 0.5 * udist));
                        (uw1, uw2)
                    }
                    _ => (c.witness_1(), c.witness_2()),
                };
                let s1 = a.signed_distance(w1);
                let s2 = b.signed_distance(w2);
                let edge_box = ka == ShapeKind::Box && !is_face_normal(c.normal, &a, &b);
                for (kind, sd, side) in [(ka, s1, "witness_1"), (kb, s2, "witness_2")] {
                    if kind == ShapeKind::Capsule {
                        // A sphere swept along a segment: the witness of an
                        // end or interior sphere may sit inside the capsule.
                        assert!(sd <= TOL, "{ctx}: capsule {side} outside {sd}");
                    } else if !edge_box {
                        assert!(sd.abs() <= TOL, "{ctx}: {side} off surface {sd}");
                    }
                }
            }

            let expected = match (ka, kb) {
                (ShapeKind::Plane, _) => {
                    let n = a.pose().axis(2);
                    let deepest = b.support_world(scale(n, -1.0)).expect("bounded");
                    Some(dot(sub(deepest, a.pose().position), n))
                }
                (ShapeKind::Sphere, _) => {
                    let ColliderShape::Sphere { radius } = *a.shape() else {
                        unreachable!()
                    };
                    Some(b.signed_distance(a.pose().position) - radius)
                }
                (ShapeKind::Capsule, ShapeKind::Capsule) => {
                    let (p1, p2, r1) = segment_ends(&a);
                    let (q1, q2, r2) = segment_ends(&b);
                    let d = golden_min(
                        |s| point_segment_distance(add(p1, scale(sub(p2, p1), s)), q1, q2),
                        0.0,
                        1.0,
                    );
                    // Parallel segments (sin^2 < 1e-8) are answered at the
                    // overlap ends; generic random poses never are.
                    Some(d - r1 - r2)
                }
                (ShapeKind::Capsule, ShapeKind::Box) => {
                    let (p1, p2, r) = segment_ends(&a);
                    let ColliderShape::Box { half_extents } = *b.shape() else {
                        unreachable!()
                    };
                    let local = |p| b.pose().inverse_transform_point(p);
                    let d = golden_min(
                        |s| point_box_distance(local(add(p1, scale(sub(p2, p1), s))), half_extents),
                        0.0,
                        1.0,
                    );
                    if d > 0.0 {
                        Some(d - r)
                    } else {
                        let c = local(a.pose().position);
                        let u = b.pose().inverse_transform_vector(a.pose().axis(2));
                        let ColliderShape::Capsule { half_length, .. } = *a.shape() else {
                            unreachable!()
                        };
                        Some(-(zonotope_depth_and_exit(c, u, half_length, half_extents).0 + r))
                    }
                }
                (ShapeKind::Box, ShapeKind::Box) => {
                    let sat = box_box_sat(&a, &b);
                    if sat > margin + 1e-9 {
                        assert!(contacts.is_empty(), "{ctx}: SAT {sat} separates");
                    } else if sat < -1e-9 {
                        assert!(!contacts.is_empty(), "{ctx}: SAT {sat} overlaps");
                        let deepest = -min_dist;
                        assert!(deepest <= -sat * 1.06 + 1e-9, "{ctx}: {deepest} vs {sat}");
                    }
                    None
                }
                _ => unreachable!("pairs are listed in dispatch order"),
            };
            if let Some(expected) = expected {
                if expected > margin + 1e-9 {
                    assert!(contacts.is_empty(), "{ctx}: expected {expected} > margin");
                } else if expected < margin - 1e-9 {
                    assert!(!contacts.is_empty(), "{ctx}: missed contact at {expected}");
                    let tol = if ka == ShapeKind::Capsule { 1e-9 } else { TOL };
                    assert!(
                        (min_dist - expected).abs() <= tol,
                        "{ctx}: deepest {min_dist} vs oracle {expected}"
                    );
                }
            }
        }
        assert!(hits >= 200, "{ka:?}-{kb:?}: only {hits} touching cases");
    }
}

// ---------------------------------------------------------------------------
// Degeneracy regressions
// ---------------------------------------------------------------------------

#[test]
fn parallel_and_near_parallel_capsules_report_the_overlap_ends() {
    // Capsule 1 along x; capsule 2 rotated by `angle` about z and raised by
    // dz: their axes cross (in projection) at the origin, so the true gap is
    // dz - r1 - r2 at every angle.
    let (r1, r2, h, dz) = (0.05, 0.07, 1.0, 0.11);
    let along_x =
        ColliderPose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], core::f64::consts::FRAC_PI_2)
            .expect("pose");
    let c1 = posed(
        ColliderShape::Capsule {
            radius: r1,
            half_length: h,
        },
        along_x,
    );
    let q = ContactQuery::new(0.0);
    let truth = dz - r1 - r2;
    for angle in [0.0, 1e-6, 1e-4, 1e-3] {
        let turn =
            ColliderPose::from_axis_angle([0.0, 0.0, dz], [0.0, 0.0, 1.0], angle).expect("pose");
        let c2 = posed(
            ColliderShape::Capsule {
                radius: r2,
                half_length: h,
            },
            turn.compose(&along_x),
        );
        let contacts = collide_vec(&c1, &c2, &q);
        let sin = f64::sin(angle);
        if angle < 1e-4 + 1e-12 {
            // sin^2 <= 1e-8: treated as parallel, two closest pairs.
            assert_eq!(contacts.len(), 2, "angle {angle}");
        } else {
            assert_eq!(contacts.len(), 1, "angle {angle}");
        }
        // Overlap ends sit at most (h sin)^2 / dz above the true minimum.
        let bound = (h * sin) * (h * sin) / dz + 1e-13;
        for c in &contacts {
            assert_frame_law(c, "parallel capsules");
            assert!(c.distance >= truth - 1e-13, "angle {angle}: {c:?}");
            assert!(c.distance <= truth + bound, "angle {angle}: {c:?}");
            assert!(c.normal[2] > 0.999, "angle {angle}: normal {:?}", c.normal);
        }
        if contacts.len() == 2 {
            // The two pairs straddle the overlap: one near each end.
            let x0 = contacts[0].position[0];
            let x1 = contacts[1].position[0];
            assert!((x0 - x1).abs() > 1.9, "angle {angle}: {x0} {x1}");
        }
    }
}

#[test]
fn a_capsule_piercing_a_box_centre_is_pushed_out_the_shortest_way() {
    // MuJoCo 4.1.0 `026907613`: with the centreline through the interior,
    // the capsule is shifted out by (segment depth + radius), collided with
    // the widened margin, and the contacts shifted back. Without the shift
    // the closest-feature search lands on a face the segment crosses and
    // reports a radius-deep contact along the capsule axis.
    let half = [1.0, 0.5, 0.3];
    let cube = posed(
        ColliderShape::Box { half_extents: half },
        ColliderPose::IDENTITY,
    );
    let r = 0.1;
    let cases = [
        // Along x through the centre: shortest exit is +-z (0.3).
        (
            ColliderPose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], core::f64::consts::FRAC_PI_2)
                .expect("pose"),
            0.3,
            2,
        ),
        // Along z through the centre: shortest exit is +-y (0.5).
        (ColliderPose::IDENTITY, 0.5, 1),
    ];
    for (pose, exit, axis) in cases {
        let capsule = posed(
            ColliderShape::Capsule {
                radius: r,
                half_length: 2.0,
            },
            pose,
        );
        let contacts = collide_vec(&capsule, &cube, &ContactQuery::EXACT);
        assert!(!contacts.is_empty());
        for c in &contacts {
            assert_frame_law(c, "pierced box");
            assert!((c.distance + exit + r).abs() <= 1e-12, "{c:?}");
            assert!((c.normal[axis].abs() - 1.0).abs() <= 1e-12, "{c:?}");
        }
    }
}

#[test]
fn a_flat_cylinder_cap_on_a_tilted_plane_gets_three_rim_contacts() {
    // MuJoCo `#1949`: the cap parallel to a tilted plane takes the disk
    // fallback (cylinder x axis) and yields the rim point plus the two
    // equilateral-triangle points, all at the same depth, each with an
    // orthonormal frame.
    let mut rng = Rng(1949);
    let (radius, half_length, delta) = (0.4, 0.25, 0.01);
    for case in 0..200 {
        let tilt = rng.pose(1.0);
        let n = tilt.axis(2);
        let plane = posed(ColliderShape::Plane, tilt);
        let cylinder = posed(
            ColliderShape::Cylinder {
                radius,
                half_length,
            },
            ColliderPose {
                position: add(tilt.position, scale(n, half_length - delta)),
                rotation: tilt.rotation,
            },
        );
        let contacts = collide_vec(&plane, &cylinder, &ContactQuery::EXACT);
        assert_eq!(contacts.len(), 3, "case {case}");
        let cap_centre = add(tilt.position, scale(n, -0.5 * delta));
        for c in &contacts {
            assert_frame_law(c, "tilted cap");
            assert!((c.distance + delta).abs() <= 1e-12, "case {case}: {c:?}");
            assert!(max_abs(sub(c.normal, n)) <= 1e-15, "case {case}");
            let rim = norm(sub(c.position, cap_centre));
            assert!((rim - radius).abs() <= 1e-12, "case {case}: rim {rim}");
        }
        for (i, j) in [(0, 1), (1, 2), (0, 2)] {
            let side = norm(sub(contacts[i].position, contacts[j].position));
            assert!(
                (side - radius * 3.0_f64.sqrt()).abs() <= 1e-12,
                "case {case}: {side}"
            );
        }
    }
}

#[test]
fn coincident_sphere_centres_use_the_cross_of_the_z_axes() {
    let centre = [0.3, -0.2, 1.1];
    let pa = ColliderPose::from_axis_angle(centre, [1.0, 0.0, 0.0], 0.4).expect("pose");
    let pb = ColliderPose::from_axis_angle(centre, [0.0, 1.0, 0.0], -0.9).expect("pose");
    let a = posed(ColliderShape::Sphere { radius: 0.3 }, pa);
    let b = posed(ColliderShape::Sphere { radius: 0.2 }, pb);
    let contacts = collide_vec(&a, &b, &ContactQuery::EXACT);
    assert_eq!(contacts.len(), 1);
    let c = contacts[0];
    assert_frame_law(&c, "coincident");
    assert!((c.distance + 0.5).abs() <= 1e-15);
    let z = cross(pa.axis(2), pb.axis(2));
    let z = scale(z, 1.0 / norm(z));
    assert!(max_abs(sub(c.normal, z)) <= 1e-15, "{c:?} vs {z:?}");
    // Parallel z axes: the fixed fallback direction (+-x by argument order).
    let a = posed(
        ColliderShape::Sphere { radius: 0.3 },
        ColliderPose::from_translation(centre),
    );
    let b = posed(
        ColliderShape::Sphere { radius: 0.2 },
        ColliderPose::from_translation(centre),
    );
    let ab = collide_vec(&a, &b, &ContactQuery::EXACT);
    let ba = collide_vec(&b, &a, &ContactQuery::EXACT);
    assert_eq!(ab.len(), 1);
    assert_eq!(ab[0].normal[0].abs(), 1.0);
    assert_eq!(ab[0].normal[1], 0.0);
    assert_eq!(ba[0], ab[0].flipped());
}

fn plate(half: [f64; 3], position: [f64; 3], yaw: f64) -> PosedPrimitive {
    posed(
        ColliderShape::Box { half_extents: half },
        ColliderPose::from_axis_angle(position, [0.0, 0.0, 1.0], yaw).expect("pose"),
    )
}

#[test]
fn a_square_on_a_square_turned_45_degrees_keeps_all_8_octagon_vertices() {
    let half = [0.5, 0.5, 0.05];
    let delta = 1e-3;
    let lower = plate(half, [0.0; 3], 0.0);
    let upper = plate(half, [0.0, 0.0, 0.1 - delta], core::f64::consts::FRAC_PI_4);
    let contacts = collide_vec(&lower, &upper, &ContactQuery::EXACT);
    assert_eq!(contacts.len(), BOX_BOX_MAX_CONTACTS);
    let k = core::f64::consts::SQRT_2 * 0.5 - 0.5;
    let mut expected = vec![
        [0.5, k],
        [0.5, -k],
        [-0.5, k],
        [-0.5, -k],
        [k, 0.5],
        [-k, 0.5],
        [k, -0.5],
        [-k, -0.5],
    ];
    for c in &contacts {
        assert_frame_law(c, "octagon");
        assert!((c.distance + delta).abs() <= 1e-12, "{c:?}");
        assert!(max_abs(sub(c.normal, [0.0, 0.0, 1.0])) <= 1e-15);
        assert!((c.position[2] - (0.05 - 0.5 * delta)).abs() <= 1e-12);
        let at = expected
            .iter()
            .position(|v| {
                (v[0] - c.position[0]).abs() <= 1e-12 && (v[1] - c.position[1]).abs() <= 1e-12
            })
            .unwrap_or_else(|| panic!("unexpected vertex {:?}", c.position));
        expected.swap_remove(at);
    }
    assert!(expected.is_empty(), "missing vertices {expected:?}");

    // The same manifold, rigidly moved anywhere.
    let mut rng = Rng(8);
    for _ in 0..100 {
        let m = rng.pose(3.0);
        let moved_contacts =
            collide_vec(&moved(&lower, &m), &moved(&upper, &m), &ContactQuery::EXACT);
        assert_eq!(moved_contacts.len(), 8);
        for c in &moved_contacts {
            assert!((c.distance + delta).abs() <= 1e-12);
        }
    }
}

#[test]
fn crossed_edges_give_one_edge_contact_at_the_crossing() {
    // Box A rolled 45 deg about x: its top is an edge along x at height s.
    // Box B pitched 45 deg about y: its bottom is an edge along y. They
    // overlap by delta at the origin of the xy plane.
    let s = core::f64::consts::FRAC_1_SQRT_2;
    let delta = 2e-3;
    let a = posed(
        ColliderShape::Box {
            half_extents: [0.5; 3],
        },
        ColliderPose::from_axis_angle([0.0; 3], [1.0, 0.0, 0.0], core::f64::consts::FRAC_PI_4)
            .expect("pose"),
    );
    let b = posed(
        ColliderShape::Box {
            half_extents: [0.5; 3],
        },
        ColliderPose::from_axis_angle(
            [0.0, 0.0, 2.0 * s - delta],
            [0.0, 1.0, 0.0],
            core::f64::consts::FRAC_PI_4,
        )
        .expect("pose"),
    );
    let contacts = collide_vec(&a, &b, &ContactQuery::EXACT);
    assert_eq!(contacts.len(), 1);
    let c = contacts[0];
    assert_frame_law(&c, "edge-edge");
    assert!((c.distance + delta).abs() <= 1e-12, "{c:?}");
    assert!(max_abs(sub(c.normal, [0.0, 0.0, 1.0])) <= 1e-12, "{c:?}");
    assert!(
        max_abs(sub(c.position, [0.0, 0.0, s - 0.5 * delta])) <= 1e-12,
        "{c:?}"
    );
}

#[test]
fn a_capsule_lying_on_a_box_face_touches_at_both_ends() {
    let cube = posed(
        ColliderShape::Box {
            half_extents: [1.0, 0.5, 0.3],
        },
        ColliderPose::IDENTITY,
    );
    let delta = 1e-3;
    let lying = ColliderPose::from_axis_angle(
        [0.1, 0.05, 0.3 + 0.1 - delta],
        [0.0, 1.0, 0.0],
        core::f64::consts::FRAC_PI_2,
    )
    .expect("pose");
    let capsule = posed(
        ColliderShape::Capsule {
            radius: 0.1,
            half_length: 0.6,
        },
        lying,
    );
    let contacts = collide_vec(&capsule, &cube, &ContactQuery::EXACT);
    assert_eq!(contacts.len(), 2);
    let mut xs = Vec::new();
    for c in &contacts {
        assert_frame_law(c, "lying capsule");
        assert!((c.distance + delta).abs() <= 1e-12, "{c:?}");
        assert!(max_abs(sub(c.normal, [0.0, 0.0, -1.0])) <= 1e-12, "{c:?}");
        xs.push(c.position[0]);
    }
    xs.sort_by(f64::total_cmp);
    assert!(
        (xs[0] - (0.1 - 0.6)).abs() <= 1e-12 && (xs[1] - (0.1 + 0.6)).abs() <= 1e-12,
        "{xs:?}"
    );
}

// ---------------------------------------------------------------------------
// Resting stack
// ---------------------------------------------------------------------------

fn stack_manifold(ground: &PosedPrimitive, plates: &[PosedPrimitive]) -> Vec<Vec<ContactPoint>> {
    let q = ContactQuery::new(1e-6);
    let mut out = vec![collide_vec(ground, &plates[0], &q)];
    for w in plates.windows(2) {
        out.push(collide_vec(&w[0], &w[1], &q));
    }
    out
}

fn deepest_four_centroid(contacts: &[ContactPoint]) -> [f64; 3] {
    let mut order: Vec<usize> = (0..contacts.len()).collect();
    order.sort_by(|&i, &j| {
        contacts[i]
            .distance
            .total_cmp(&contacts[j].distance)
            .then(i.cmp(&j))
    });
    let mut c = [0.0; 3];
    for &i in order.iter().take(4) {
        c = add(c, scale(contacts[i].position, 0.25));
    }
    c
}

#[test]
fn a_resting_plate_stack_keeps_its_full_manifold_without_jitter() {
    let half = [0.5, 0.5, 0.05];
    let delta = 1e-4;
    let ground = posed(ColliderShape::Plane, ColliderPose::IDENTITY);
    let base: Vec<PosedPrimitive> = (0..4)
        .map(|k| {
            let z = 0.05 - delta + k as f64 * (0.1 - delta);
            let yaw = if k % 2 == 1 {
                core::f64::consts::FRAC_PI_4
            } else {
                0.0
            };
            plate(half, [0.0, 0.0, z], yaw)
        })
        .collect();
    let reference = stack_manifold(&ground, &base);
    let counts: Vec<usize> = reference.iter().map(Vec::len).collect();
    assert_eq!(counts, vec![4, 8, 8, 8]);
    for pair in &reference {
        for c in pair {
            assert!((c.distance + delta).abs() <= 1e-12, "{c:?}");
        }
    }
    let reference_cull: Vec<[f64; 3]> = reference[1..]
        .iter()
        .map(|p| deepest_four_centroid(p))
        .collect();

    let mut rng = Rng(0x57AC);
    let noise = 1e-13;
    let mut max_jitter = 0.0_f64;
    let mut max_cull_jump = 0.0_f64;
    for step in 0..1_000 {
        let plates: Vec<PosedPrimitive> = base
            .iter()
            .map(|p| {
                let wobble = ColliderPose::from_axis_angle(
                    scale(rng.direction(), noise),
                    rng.direction(),
                    noise,
                )
                .expect("pose");
                moved(p, &wobble)
            })
            .collect();
        let now = stack_manifold(&ground, &plates);
        for (pair, (current, was)) in now.iter().zip(&reference).enumerate() {
            assert_eq!(current.len(), was.len(), "step {step} pair {pair}");
            for c in current {
                assert_frame_law(c, "stack");
                // Same manifold as a set: match each point to its nearest.
                let jitter = was
                    .iter()
                    .map(|w| {
                        max_abs(sub(c.position, w.position))
                            .max((c.distance - w.distance).abs())
                            .max(max_abs(sub(c.normal, w.normal)))
                    })
                    .fold(f64::INFINITY, f64::min);
                max_jitter = max_jitter.max(jitter);
            }
        }
        for (pair, current) in now[1..].iter().enumerate() {
            let jump = max_abs(sub(deepest_four_centroid(current), reference_cull[pair]));
            max_cull_jump = max_cull_jump.max(jump);
        }
    }
    assert!(max_jitter < 1e-12, "full-manifold jitter {max_jitter}");
    // A cull to the 4 deepest points would follow the 1e-13 tilt noise.
    assert!(max_cull_jump > 1e-2, "cull-to-4 jump {max_cull_jump}");
}

// ---------------------------------------------------------------------------
// Tangent hints
// ---------------------------------------------------------------------------

#[test]
fn capsule_axes_and_roller_hints_orient_the_first_tangent() {
    let mut rng = Rng(14);
    for case in 0..200 {
        let tilt = rng.pose(1.0);
        let n = tilt.axis(2);
        let plane = posed(ColliderShape::Plane, tilt);
        // A capsule lying on the tilted plane along the plane's x axis.
        let axis_pose = ColliderPose {
            position: add(tilt.position, scale(n, 0.1 - 1e-3)),
            rotation: tilt.rotation,
        }
        .compose(
            &ColliderPose::from_axis_angle([0.0; 3], [0.0, 1.0, 0.0], core::f64::consts::FRAC_PI_2)
                .expect("pose"),
        );
        let capsule = posed(
            ColliderShape::Capsule {
                radius: 0.1,
                half_length: 0.3,
            },
            axis_pose,
        );
        let plain = collide_vec(&plane, &capsule, &ContactQuery::EXACT);
        assert_eq!(plain.len(), 2, "case {case}");
        let x = axis_pose.axis(2);
        for c in &plain {
            assert_frame_law(c, "capsule tangent");
            let proj = sub(x, scale(n, dot(x, n)));
            let proj = scale(proj, 1.0 / norm(proj));
            assert!(max_abs(sub(c.tangent1, proj)) <= 1e-14, "case {case}");
        }
        // Mecanum (+-45 deg) and omni (90 deg) roller axes in the plane.
        let s = core::f64::consts::FRAC_1_SQRT_2;
        for roller_local in [[s, s, 0.0], [s, -s, 0.0], [0.0, 1.0, 0.0]] {
            let roller = tilt.transform_vector(roller_local);
            let hinted = collide_vec(&plane, &capsule, &ContactQuery::hinted(0.0, roller));
            assert_eq!(hinted.len(), 2);
            let expect = make_contact_frame(n, Some(roller)).expect("frame");
            for c in &hinted {
                assert_frame_law(c, "roller");
                assert!(max_abs(sub(c.tangent1, expect[1])) <= 1e-15);
                assert!(
                    max_abs(sub(c.tangent1, roller)) <= 1e-14,
                    "in-plane roller kept"
                );
            }
        }
    }
    assert_eq!(max_contacts(ShapeKind::Plane, ShapeKind::Capsule), Some(2));
}
