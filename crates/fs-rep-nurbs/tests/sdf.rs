//! NURBS→SDF converter conformance (the wqd.11 bead; runs under the
//! `nurbs-sdf` feature). Acceptance: against exactly-representable
//! revolution fixtures (sphere/cylinder/torus as rational quadratics)
//! measured brackets are cross-checked against analytic distance everywhere
//! sampled; near-trim behavior widens honestly on adversarial trims;
//! sign assignment follows declared orientation with the unsigned
//! fallback named; G3 frame invariance; adaptive tiled generation with
//! throughput evidence.
#![cfg(feature = "nurbs-sdf")]

use asupersync::time::TimeSource;
use asupersync::types::{Budget, Time};
use core::ops::ControlFlow;
use fs_alloc::{AllocError, OperationMemoryLease};
use fs_evidence::NumericalKind;
use fs_exec::{
    AdmittedBudget, BudgetConsumption, BudgetRefusal, CancelGate, Cancelled, Cx, ExecMode,
    RunError, RunId, StreamKey, TileFailure, TileKernel, TilePlan, TilePool,
    TilePoolCompletionDisposition,
};
use fs_geom::{Aabb, Chart, Differentiability, Point3};
use fs_rep_nurbs::sdf::{
    ControlAabbRun, Orientation, SdfDistanceBudget, SdfDistanceRun, SdfTile, SdfTileOutput,
    SdfTileRequest, SdfTileRun, ShellSdf, ShellSdfChart, generate_tile, generate_tile_with_cx,
};
use fs_rep_nurbs::{KnotVector, NurbsCurve, NurbsError, NurbsSurface, Rat, TrimLoop, TrimmedPatch};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

fn verdict(case: &str, detail: &str) {
    println!(
        "{{\"suite\":\"fs-rep-nurbs/sdf\",\"case\":\"{case}\",\"verdict\":\"pass\",\
         \"detail\":\"{detail}\"}}"
    );
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    with_cx_state(false, f)
}

fn with_cx_state<R>(cancelled: bool, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    if cancelled {
        gate.request();
    }
    with_tile_context(&gate, Budget::INFINITE, None, f)
}

fn with_tile_context<R>(
    gate: &CancelGate,
    budget: Budget,
    clock: Option<&dyn TimeSource>,
    f: impl FnOnce(&Cx<'_>) -> R,
) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 3,
                tile: 0,
                iteration: 0,
            },
            budget,
            ExecMode::Deterministic,
        );
        match clock {
            Some(clock) => f(&cx.with_time_source(clock)),
            None => f(&cx),
        }
    })
}

const S2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The standard 9-point rational-quadratic full circle template:
/// (cos, sin) pairs at radius 1 with weights [1, s, 1, s, …].
const CIRCLE_XY: [[f64; 2]; 9] = [
    [1.0, 0.0],
    [1.0, 1.0],
    [0.0, 1.0],
    [-1.0, 1.0],
    [-1.0, 0.0],
    [-1.0, -1.0],
    [0.0, -1.0],
    [1.0, -1.0],
    [1.0, 0.0],
];

fn circle_knots() -> KnotVector<f64> {
    KnotVector::new(
        vec![
            0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
        ],
        2,
    )
    .expect("circle knots")
}

fn circle_weight(i: usize) -> f64 {
    if i.is_multiple_of(2) { 1.0 } else { S2 }
}

/// Surface of revolution about z: profile points (radius_j, z_j) with
/// weights wv_j swept by the circle template (exactly representable —
/// the classic rational construction).
fn revolve(profile: &[([f64; 2], f64)], knots_v: KnotVector<f64>) -> NurbsSurface<f64> {
    let mut points: Vec<Vec<[f64; 3]>> = Vec::with_capacity(9);
    let mut weights: Vec<Vec<f64>> = Vec::with_capacity(9);
    for (i, c) in CIRCLE_XY.iter().enumerate() {
        let mut prow = Vec::with_capacity(profile.len());
        let mut wrow = Vec::with_capacity(profile.len());
        for &([radius, z], wv) in profile {
            prow.push([radius * c[0], radius * c[1], z]);
            wrow.push(circle_weight(i) * wv);
        }
        points.push(prow);
        weights.push(wrow);
    }
    NurbsSurface::new(circle_knots(), knots_v, &points, &weights).expect("revolution")
}

/// Exact unit sphere (half-circle profile revolved).
fn sphere() -> NurbsSurface<f64> {
    let half = KnotVector::new(vec![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0], 2).expect("half");
    // Profile runs SOUTH -> NORTH so du x dv points outward.
    revolve(
        &[
            ([0.0, -1.0], 1.0),
            ([1.0, -1.0], S2),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], S2),
            ([0.0, 1.0], 1.0),
        ],
        half,
    )
}

fn collapsed_surface() -> NurbsSurface<f64> {
    let line = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("line");
    let points = vec![vec![[0.0; 3]; 2]; 2];
    let weights = vec![vec![1.0; 2]; 2];
    NurbsSurface::new(line.clone(), line, &points, &weights).expect("collapsed surface")
}

/// Cylinder SIDE surface (radius r, z in [0, h]).
fn cylinder(r: f64, h: f64) -> NurbsSurface<f64> {
    let line = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("line");
    revolve(&[([r, 0.0], 1.0), ([r, h], 1.0)], line)
}

/// Torus (major R, minor r): full-circle profile offset by R.
fn torus(big: f64, small: f64) -> NurbsSurface<f64> {
    let profile: Vec<([f64; 2], f64)> = CIRCLE_XY
        .iter()
        .enumerate()
        .map(|(i, c)| (([big + small * c[0], small * c[1]]), circle_weight(i)))
        .collect();
    revolve(&profile, circle_knots())
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / (1u64 << 53) as f64
}

fn sample_box(state: &mut u64, half: f64) -> [f64; 3] {
    [
        (lcg(state) - 0.5) * 2.0 * half,
        (lcg(state) - 0.5) * 2.0 * half,
        (lcg(state) - 0.5) * 2.0 * half,
    ]
}

#[test]
fn ns_000_query_validation_precedes_surface_work() {
    let shell = ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell");
    let point_error = shell
        .distance([f64::NAN, 0.0, 0.0], 1e-6, u32::MAX)
        .expect_err("non-finite point must refuse before surface work");
    assert!(
        point_error.to_string().contains("query point"),
        "query-point refusal must have deterministic precedence: {point_error}"
    );
    let tolerance_error = shell
        .distance([0.0; 3], f64::INFINITY, u32::MAX)
        .expect_err("non-finite tolerance must refuse before surface work");
    assert!(
        tolerance_error.to_string().contains("tolerance"),
        "tolerance refusal must have deterministic precedence: {tolerance_error}"
    );
}

#[test]
fn ns_000_control_support_is_transactional_and_preflighted() {
    let shell = ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell");
    let expected = shell.control_aabb(0.125).expect("synchronous support");
    with_cx_state(false, |cx| {
        assert_eq!(
            shell
                .control_aabb_with_cx(0.125, cx)
                .expect("active control-support traversal"),
            ControlAabbRun::Complete { aabb: expected }
        );
    });
    with_cx_state(true, |cx| {
        assert_eq!(
            shell
                .control_aabb_with_cx(0.125, cx)
                .expect("pre-cancelled control-support traversal"),
            ControlAabbRun::Cancelled
        );
        assert!(matches!(
            shell.control_aabb_with_cx(f64::NAN, cx),
            Err(fs_rep_nurbs::NurbsError::Domain { ref what })
                if what.contains("padding")
        ));
    });
}

#[test]
fn ns_001_containment_battery_vs_analytic() {
    type Case<'a> = (&'a ShellSdf, &'a dyn Fn([f64; 3]) -> f64, f64, &'a str);
    let sph = ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell");
    let cyl =
        ShellSdf::new(vec![cylinder(0.7, 1.2)], vec![None], Orientation::Unknown).expect("shell");
    let tor =
        ShellSdf::new(vec![torus(1.0, 0.3)], vec![None], Orientation::Outward).expect("shell");
    let analytic_sphere =
        |q: [f64; 3]| ((q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() - 1.0).abs();
    let analytic_cyl = |q: [f64; 3]| {
        let rho = (q[0] * q[0] + q[1] * q[1]).sqrt();
        let dz = (0.0f64).max(q[2] - 1.2).max(-q[2]);
        ((rho - 0.7).powi(2) + dz * dz).sqrt()
    };
    let analytic_torus = |q: [f64; 3]| {
        let rho = (q[0] * q[0] + q[1] * q[1]).sqrt();
        (((rho - 1.0).powi(2) + q[2] * q[2]).sqrt() - 0.3).abs()
    };
    let cases: [Case<'_>; 3] = [
        (&sph, &analytic_sphere, 1.6, "sphere"),
        (&cyl, &analytic_cyl, 1.8, "cylinder"),
        (&tor, &analytic_torus, 1.8, "torus"),
    ];
    let mut state = 0x5eed_cafe;
    let mut worst_width = 0.0f64;
    for (shell, analytic, half, name) in cases {
        for _ in 0..50 {
            let q = sample_box(&mut state, half);
            let query = shell.distance(q, 1e-6, 4000).expect("query");
            let truth = analytic(q);
            assert!(
                query.lower - 1e-7 <= truth && truth <= query.upper + 1e-7,
                "{name}: measured bracket [{}, {}] missed analytic {truth} at {q:?}",
                query.lower,
                query.upper
            );
            worst_width = worst_width.max(query.upper - query.lower);
        }
    }
    assert!(
        worst_width < 5e-3,
        "brackets converge: worst width {worst_width}"
    );
    verdict(
        "ns-001",
        "150 sampled points across sphere/cylinder/torus: measured brackets contain \
         the sampled analytic oracle; worst observed width < 5e-3 (no enclosure claim)",
    );
}

#[test]
fn ns_002_sign_follows_declared_orientation() {
    with_cx(|cx| {
        let signed = ShellSdfChart::new(
            ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell"),
            1e-6,
            4000,
            0.5,
        )
        .expect("admissible signed chart settings");
        let inside = signed.eval(Point3::new(0.3, 0.1, -0.2), cx);
        assert!(inside.signed_distance < 0.0, "inside is negative");
        let center = signed.eval(Point3::new(0.0, 0.0, 0.0), cx);
        assert!(
            center.signed_distance < 0.0,
            "a singular-pole closest witness must use a regular oriented fallback at the sphere center: {center:?}"
        );
        let axial_inside = signed.eval(Point3::new(0.0, 0.0, -0.5), cx);
        assert!(
            axial_inside.signed_distance < 0.0,
            "inside axial query at a pole-degenerate closest parameter must remain negative"
        );
        let axial_outside = signed.eval(Point3::new(0.0, 0.0, -1.5), cx);
        assert!(
            axial_outside.signed_distance > 0.0,
            "outside axial query at a pole-degenerate closest parameter must remain positive"
        );
        let outside = signed.eval(Point3::new(1.5, 0.0, 0.0), cx);
        assert!(outside.signed_distance > 0.0, "outside is positive");
        assert!(
            (outside.signed_distance - 0.5).abs() < 1e-4,
            "sphere distance at 1.5: {}",
            outside.signed_distance
        );
        let g = outside.gradient.expect("gradient off the surface");
        assert!(g.x > 0.99, "gradient points outward: {g:?}");
        assert_eq!(signed.name(), "nurbs-sdf/estimated-signed");
        assert_eq!(
            signed.differentiability(),
            Differentiability::Unknown,
            "finite-budget witness switching grants no continuity claim"
        );
        assert_eq!(outside.error.kind, NumericalKind::Estimate);
        assert!(
            outside.lipschitz.is_none(),
            "measured field grants no Lipschitz authority"
        );
        assert_eq!(
            inside.lipschitz, None,
            "the measured field must not claim a certified Lipschitz constant"
        );
        // Unknown orientation: unsigned field, named as such.
        let unsigned = ShellSdfChart::new(
            ShellSdf::new(vec![sphere()], vec![None], Orientation::Unknown).expect("shell"),
            1e-6,
            4000,
            0.5,
        )
        .expect("admissible unsigned chart settings");
        let u_inside = unsigned.eval(Point3::new(0.3, 0.1, -0.2), cx);
        assert!(
            u_inside.signed_distance > 0.0,
            "no sign claim: non-negative"
        );
        assert_eq!(unsigned.name(), "nurbs-sdf/estimated-unsigned");
        let degenerate = ShellSdfChart::new(
            ShellSdf::new(vec![collapsed_surface()], vec![None], Orientation::Outward)
                .expect("degenerate shell remains diagnosable"),
            1e-6,
            8,
            0.5,
        )
        .expect("admissible degenerate chart settings");
        let no_sign = degenerate.eval(Point3::new(0.5, 0.0, 0.0), cx);
        assert_eq!(no_sign.error.kind, NumericalKind::NoClaim);
        assert!(
            no_sign.signed_distance.is_infinite(),
            "zero tangents/normals must fail closed instead of defaulting to outside"
        );
        verdict(
            "ns-002",
            "outward orientation signs correctly with outward gradients; unknown \
             orientation stays unsigned and says so in the chart name",
        );
    });
}

/// A closed degree-1 rational polyline loop in parameter space.
fn poly_loop(pts: &[[i64; 2]], scale_den: i64) -> TrimLoop {
    let n = pts.len();
    let mut knots = vec![Rat::int(0), Rat::int(0)];
    for k in 1..n {
        knots.push(Rat::new(k as i128, n as i128));
    }
    knots.push(Rat::int(1));
    knots.push(Rat::int(1));
    let kv = KnotVector::new(knots, 1).expect("polyline knots");
    let mut points: Vec<[Rat; 2]> = pts
        .iter()
        .map(|p| {
            [
                Rat::new(i128::from(p[0]), i128::from(scale_den)),
                Rat::new(i128::from(p[1]), i128::from(scale_den)),
            ]
        })
        .collect();
    points.push(points[0]);
    let weights = vec![Rat::int(1); points.len()];
    TrimLoop::new(NurbsCurve::new(kv, &points, &weights).expect("loop")).expect("closed")
}

fn unit_plane() -> NurbsSurface<f64> {
    let knots = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("plane knots");
    NurbsSurface::new(
        knots.clone(),
        knots,
        &[
            vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]],
        ],
        &[vec![1.0; 2], vec![1.0; 2]],
    )
    .expect("plane")
}

fn square_hole_trim() -> TrimmedPatch {
    let outer = poly_loop(&[[0, 0], [4, 0], [4, 4], [0, 4]], 4);
    let hole = poly_loop(&[[1, 1], [1, 3], [3, 3], [3, 1]], 4);
    TrimmedPatch::new(vec![outer, hole])
}

fn curved_square_hole_trim() -> TrimmedPatch {
    // A quadratic outer curve with the bottom edge bowed outward. This
    // exercises actual Bézier subdivision beyond the piecewise-linear lane.
    let knots = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4].map(|knot| Rat::new(knot, 4));
    let points = [
        [0, 0],
        [16, -1],
        [32, 0],
        [32, 16],
        [32, 32],
        [16, 32],
        [0, 32],
        [0, 16],
        [0, 0],
    ]
    .map(|point| point.map(|coordinate| Rat::new(coordinate, 32)));
    let outer = NurbsCurve::new(
        KnotVector::new(knots.to_vec(), 2).expect("quadratic trim knots"),
        &points,
        &[Rat::int(1); 9],
    )
    .expect("curved outer trim");
    let hole = poly_loop(&[[1, 1], [1, 3], [3, 3], [3, 1]], 4);
    TrimmedPatch::new(vec![
        TrimLoop::new(outer).expect("closed curved trim"),
        hole,
    ])
}

fn plane_with_square_hole() -> ShellSdf {
    ShellSdf::new(
        vec![unit_plane()],
        vec![Some(square_hole_trim())],
        Orientation::Unknown,
    )
    .expect("plane with a hole")
}

#[test]
fn ns_003_hole_search_returns_a_kept_witness_and_never_polishes_into_the_hole() {
    let shell = plane_with_square_hole();
    let query = shell
        .distance([0.5, 0.5, 1.0], 1e-4, 256)
        .expect("hole search");
    let expected = (1.0f64 + 0.25f64.powi(2)).sqrt();
    assert!(!query.trim_downgrade, "the surrounding face is nonempty");
    assert!(query.lower <= expected + 1e-12, "{query:?}");
    assert!(
        query.upper >= expected - 1e-12 && query.upper < expected + 0.005,
        "{query:?}"
    );
    assert!(
        query.param[0] < 0.25
            || query.param[0] > 0.75
            || query.param[1] < 0.25
            || query.param[1] > 0.75,
        "optional unconstrained polish must not reinstate the removed point: {query:?}"
    );
    let witness = unit_plane()
        .eval(query.param[0], query.param[1])
        .expect("witness evaluation");
    let measured = ((witness[0] - 0.5).powi(2) + (witness[1] - 0.5).powi(2) + 1.0).sqrt();
    assert!((query.upper - measured).abs() < 1e-12);
    let again = shell
        .distance([0.5, 0.5, 1.0], 1e-4, 256)
        .expect("deterministic repeat");
    assert_eq!(query, again);
}

#[test]
fn ns_003_disconnected_trim_islands_are_searched_without_an_interior_seed() {
    let trim = TrimmedPatch::new(vec![
        poly_loop(&[[1, 1], [3, 1], [3, 3], [1, 3]], 16),
        poly_loop(&[[12, 12], [14, 12], [14, 14], [12, 14]], 16),
    ]);
    let shell =
        ShellSdf::new(vec![unit_plane()], vec![Some(trim)], Orientation::Unknown).expect("islands");
    let query = shell
        .distance([0.7, 0.8, 0.2], 1e-4, 256)
        .expect("island search");
    let expected = (0.05f64.powi(2) + 0.2f64.powi(2)).sqrt();
    assert!(!query.trim_downgrade);
    assert!(query.param[0] > 0.75 && query.param[0] < 0.875, "{query:?}");
    assert!(query.param[1] > 0.75 && query.param[1] < 0.875, "{query:?}");
    assert!(
        query.upper >= expected - 1e-12 && query.upper < expected + 0.01,
        "{query:?}"
    );
}

#[test]
fn ns_003_no_kept_witness_trim_work_refusal_and_cancellation_stay_distinct() {
    let shell = plane_with_square_hole();
    let no_witness = shell
        .distance([0.5, 0.5, 1.0], 1e-4, 0)
        .expect("bounded search");
    assert!(no_witness.trim_downgrade && no_witness.upper.is_infinite());
    let budget = SdfDistanceBudget {
        max_splits_per_surface: 256,
        max_trim_work_units: 0,
    };
    with_cx(|cx| {
        let refusal = shell
            .distance_with_budget_and_cx([0.5, 0.5, 1.0], 1e-4, budget, cx)
            .expect_err("trim work cannot renew a zero caller allowance");
        assert!(refusal.to_string().contains("trim"));
        let admitted = SdfDistanceBudget {
            max_trim_work_units: 8_388_608,
            ..budget
        };
        let SdfDistanceRun::Complete { query } = shell
            .distance_with_budget_and_cx([0.5, 0.5, 1.0], 1e-4, admitted, cx)
            .expect("budgeted query")
        else {
            panic!("active query must complete")
        };
        assert!(!query.trim_downgrade);
    });
    with_cx_state(true, |cx| {
        assert_eq!(
            shell
                .distance_with_budget_and_cx([0.5, 0.5, 1.0], 1e-4, budget, cx)
                .expect("pre-cancellation wins before trim work"),
            SdfDistanceRun::Cancelled,
        );
        assert!(
            shell
                .distance_with_budget_and_cx([f64::NAN, 0.5, 1.0], 1e-4, budget, cx)
                .is_err()
        );
        let chart = ShellSdfChart::new(plane_with_square_hole(), 1e-4, 256, 0.1)
            .expect("cancellable chart");
        let sample = chart.eval(Point3::new(0.5, 0.5, 1.0), cx);
        assert_eq!(sample.error.kind, NumericalKind::NoClaim);
        assert!(sample.signed_distance.is_infinite() && sample.gradient.is_none());
    });
    with_cx(|cx| {
        let chart =
            ShellSdfChart::new(plane_with_square_hole(), 1e-4, 0, 0.1).expect("zero-split chart");
        let sample = chart.eval(Point3::new(0.5, 0.5, 1.0), cx);
        assert_eq!(sample.error.kind, NumericalKind::NoClaim);
        assert!(sample.signed_distance.is_infinite());
    });
}

#[test]
fn ns_003_searches_the_kept_region_when_the_untrimmed_minimum_is_removed() {
    // Keep only the NORTHERN parameter half (v in [1/2, 1] is north because
    // the sphere profile runs south to north): CCW square in (u, v).
    let keep_north = poly_loop(&[[0, 8], [16, 8], [16, 16], [0, 16]], 16);
    let trim = TrimmedPatch::with_max_subdivision(vec![keep_north], 24);
    assert_eq!(
        trim.admit()
            .expect("sealed trim admission")
            .max_subdivision(),
        24,
        "shell ingestion receives an immutable validated trim snapshot"
    );
    let shell =
        ShellSdf::new(vec![sphere()], vec![Some(trim)], Orientation::Outward).expect("shell");
    // A point nearest the SOUTH pole: its closest point is trimmed away.
    let south = shell
        .distance([0.0, 0.99, -0.99], 1e-6, 4000)
        .expect("query");
    assert!(
        !south.trim_downgrade,
        "the kept northern surface supplies its own witness"
    );
    assert!(
        south.upper.is_finite() && south.param[1] > 0.5,
        "the witness must lie in the kept half: {south:?}"
    );
    let expected_south = (0.01f64.powi(2) + 0.99f64.powi(2)).sqrt();
    assert!(south.upper >= expected_south - 1e-12);
    assert!((south.upper - expected_south).abs() < 2e-3);
    let alternate = ShellSdf::new(
        vec![sphere(), sphere()],
        vec![
            Some(TrimmedPatch::with_max_subdivision(
                vec![poly_loop(&[[0, 8], [16, 8], [16, 16], [0, 16]], 16)],
                24,
            )),
            None,
        ],
        Orientation::Outward,
    )
    .expect("shell with an untrimmed alternate");
    let alternate_south = alternate
        .distance([0.0, 0.99, -0.99], 1e-6, 4000)
        .expect("alternate query");
    assert!(
        !alternate_south.trim_downgrade && alternate_south.upper.is_finite(),
        "both surfaces are searched for kept witnesses"
    );
    assert_eq!(alternate_south.surface, 1, "the untrimmed sphere is closer");
    // A point nearest the NORTH pole: kept region, finite measured estimate.
    let north = shell
        .distance([0.0, 0.99, 0.99], 1e-6, 4000)
        .expect("query");
    assert!(!north.trim_downgrade, "northern closest point is kept");
    let expect = (0.99f64 * 0.99 * 2.0).sqrt() - 1.0;
    assert!(
        (north.upper - expect).abs() < 1e-4,
        "{} vs {expect}",
        north.upper
    );
    // The improved search reaches the chart without changing its authority.
    with_cx(|cx| {
        let chart = ShellSdfChart::new(
            ShellSdf::new(
                vec![sphere()],
                vec![Some(TrimmedPatch::with_max_subdivision(
                    vec![poly_loop(&[[0, 8], [16, 8], [16, 16], [0, 16]], 16)],
                    24,
                ))],
                Orientation::Outward,
            )
            .expect("shell"),
            1e-6,
            4000,
            0.5,
        )
        .expect("admissible trimmed chart settings");
        let s = chart.eval(Point3::new(0.0, 0.99, -0.99), cx);
        assert!(
            s.error.hi.is_finite(),
            "kept-surface search supplies a measured estimate: {:?}",
            s.error
        );
        assert_eq!(s.error.kind, NumericalKind::Estimate);
        assert!(
            s.signed_distance.is_finite(),
            "the chart samples the retained surface witness"
        );
        assert!(s.lipschitz.is_none());
        let n = chart.eval(Point3::new(0.0, 0.99, 0.99), cx);
        assert!(
            n.error.hi.is_finite(),
            "kept region retains a finite estimate"
        );
        assert_eq!(n.error.kind, NumericalKind::Estimate);
    });
    verdict(
        "ns-003",
        "trim-aware search finds the kept northern hemisphere, selects the closest \
         shell witness, and keeps chart output at Estimate with no Lipschitz claim",
    );
}

#[test]
fn ns_004_frame_invariance_g3() {
    // Translate the whole shell (control points) and the query by the
    // same offset: the measured bracket should agree tightly.
    let base =
        ShellSdf::new(vec![torus(1.0, 0.3)], vec![None], Orientation::Outward).expect("shell");
    let source_surface = torus(1.0, 0.3);
    let mut moved_controls = source_surface.homogeneous_control_net().to_vec();
    let t = [13.0, -7.0, 3.5];
    for row in &mut moved_controls {
        for h in row.iter_mut() {
            let w = h[3];
            h[0] += t[0] * w;
            h[1] += t[1] * w;
            h[2] += t[2] * w;
        }
    }
    let moved_surface = NurbsSurface::from_homogeneous(
        source_surface.knots_u().clone(),
        source_surface.knots_v().clone(),
        moved_controls,
    )
    .expect("translated sealed surface");
    let moved =
        ShellSdf::new(vec![moved_surface], vec![None], Orientation::Outward).expect("shell");
    let mut state = 0xfeed_f00d;
    for _ in 0..25 {
        let q = sample_box(&mut state, 1.6);
        let a = base.distance(q, 1e-6, 4000).expect("base");
        let b = moved
            .distance([q[0] + t[0], q[1] + t[1], q[2] + t[2]], 1e-6, 4000)
            .expect("moved");
        assert!(
            (a.upper - b.upper).abs() < 1e-6,
            "translation invariance: {} vs {}",
            a.upper,
            b.upper
        );
    }
    verdict(
        "ns-004",
        "25 translated queries agree to 1e-6 (G3 metamorphic)",
    );
}

#[test]
fn ns_005_adaptive_tile_generation() {
    let chart = ShellSdfChart::new(
        ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell"),
        1e-5,
        4000,
        0.5,
    )
    .expect("admissible adaptive chart settings");
    let aabb = fs_geom::Aabb::new(Point3::new(-1.4, -1.4, -1.4), Point3::new(1.4, 1.4, 1.4));
    let oversized = generate_tile(&chart, &aabb, 8, 1e-5, 2000)
        .expect_err("the original 2,000-split request exceeds the tile work ceiling");
    assert!(
        matches!(oversized, NurbsError::Domain { ref what }
        if what.contains("1738725376") && what.contains("1073741824")),
        "{oversized}"
    );
    let tile = generate_tile(&chart, &aabb, 8, 1e-5, 1000).expect("tile within the work ceiling");
    assert_eq!(tile.values.len(), 512);
    assert_eq!(tile.downgraded, 0, "untrimmed shell never downgrades");
    assert_eq!(
        (
            tile.trim_downgraded,
            tile.sign_downgraded,
            tile.range_downgraded
        ),
        (0, 0, 0)
    );
    assert!(generate_tile(&chart, &aabb, 1, 1e-5, 1).is_err());
    assert!(generate_tile(&chart, &aabb, usize::MAX, 1e-5, 1).is_err());
    assert!(generate_tile(&chart, &aabb, 2, f64::NAN, 1).is_err());
    assert!(generate_tile(&chart, &aabb, 2, 1e-5, u32::MAX).is_err());
    assert!(
        ShellSdfChart::new(
            ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("shell"),
            1e-5,
            1_048_576,
            0.0,
        )
        .is_err(),
        "chart construction must reject a configured query that can only fail its work ceiling"
    );
    // A biquadratic patch at this split count crosses the retained frontier
    // ceiling before it crosses the work ceiling.
    let quadratic =
        KnotVector::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2).expect("quadratic knots");
    let row = vec![[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 1.0, 0.0]];
    let frontier_surface = NurbsSurface::new(
        quadratic.clone(),
        quadratic,
        &vec![row; 3],
        &vec![vec![1.0; 3]; 3],
    )
    .expect("quadratic surface");
    let envelope_error = ShellSdfChart::new(
        ShellSdf::new(vec![frontier_surface], vec![None], Orientation::Unknown)
            .expect("quadratic shell"),
        1e-5,
        800_000,
        0.0,
    )
    .expect_err("chart admission must share the delegated closest frontier envelope");
    assert!(
        matches!(envelope_error, NurbsError::Domain { ref what }
            if what.starts_with("closest-surface request can retain ")
                && what.ends_with("bytes above defensive ceiling 268435456")),
        "closest frontier refusal must happen at chart construction: {envelope_error}"
    );
    assert!(
        ShellSdfChart::new(
            ShellSdf::new(vec![sphere()], vec![None], Orientation::Unknown).expect("shell"),
            f64::NAN,
            0,
            0.0,
        )
        .is_err(),
        "invalid chart settings must return a structured error, not panic"
    );
    let support_knots = KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("support test knots");
    let extreme_surface = NurbsSurface::new(
        support_knots.clone(),
        support_knots,
        &vec![vec![[f64::MAX, 0.0, 0.0]; 2]; 2],
        &vec![vec![1.0; 2]; 2],
    )
    .expect("finite extreme surface");
    let extreme_shell = ShellSdf::new(vec![extreme_surface], vec![None], Orientation::Unknown)
        .expect("finite shell inputs remain diagnosable");
    assert!(
        extreme_shell.control_aabb(0.0).is_err(),
        "one-ULP outward support at f64::MAX must refuse infinity rather than admit an unbounded chart"
    );
    // The admitted 1,000-split request must meet the original near-band
    // width and concentrate refinement near the surface.
    assert!(
        tile.worst_near_width < 5e-3,
        "near band bounded at the documented budget: {}",
        tile.worst_near_width
    );
    assert!(
        tile.worst_near_width < tile.worst_far_width,
        "effort concentrates near the surface: near {} vs far {}",
        tile.worst_near_width,
        tile.worst_far_width
    );
    // The center sample (inside) is negative; a corner is positive.
    let mid = tile.values[3 + 8 * 3 + 64 * 3]; // grid point (-0.2)^3, inside
    let corner = tile.values[0];
    assert!(corner > 0.0, "corner outside: {corner}");
    assert!(mid < 0.0, "center inside: {mid}");
    let source_surface = sphere();
    let mut far_controls = source_surface.homogeneous_control_net().to_vec();
    for row in &mut far_controls {
        for control in row {
            control[0] += 1.0e39 * control[3];
        }
    }
    let far_surface = NurbsSurface::from_homogeneous(
        source_surface.knots_u().clone(),
        source_surface.knots_v().clone(),
        far_controls,
    )
    .expect("far translated sealed surface");
    let far_chart = ShellSdfChart::new(
        ShellSdf::new(vec![far_surface], vec![None], Orientation::Unknown)
            .expect("finite far shell"),
        1e-5,
        0,
        0.0,
    )
    .expect("admissible far-field chart settings");
    let small_box = fs_geom::Aabb::new(Point3::new(-1.0, -1.0, -1.0), Point3::new(1.0, 1.0, 1.0));
    let far_tile = generate_tile(&far_chart, &small_box, 2, 1e-5, 0)
        .expect("f64-finite distances outside f32 range downgrade");
    assert_eq!(far_tile.values, vec![f32::INFINITY; 8]);
    assert_eq!(far_tile.downgraded, 8);
    assert_eq!(far_tile.range_downgraded, 8);
    assert_eq!(far_tile.trim_downgraded, 0);
    assert_eq!(far_tile.sign_downgraded, 0);
    assert!(tile.worst_near_storage_error.is_finite());
    assert!(tile.worst_far_storage_error.is_finite());
    assert_eq!(far_tile.worst_near_storage_error, 0.0);
    assert_eq!(far_tile.worst_far_storage_error, f64::INFINITY);
    // Throughput evidence for the ledger line.
    println!(
        "{{\"metric\":\"nurbs-sdf-tile\",\"cells\":512,\"total_splits\":{},\
         \"near_width\":{:.2e},\"far_width\":{:.2e},\
         \"near_storage_error\":{:.2e},\"far_storage_error\":{:.2e}}}",
        tile.total_splits,
        tile.worst_near_width,
        tile.worst_far_width,
        tile.worst_near_storage_error,
        tile.worst_far_storage_error
    );
    verdict(
        "ns-005",
        "8^3 adaptive tile: near band tight, signs correct, splits ledgered",
    );
}

const TILE_REQUEST: SdfTileRequest = SdfTileRequest {
    n: 2,
    tol_near: 1e-4,
    max_splits: 48,
    max_samples: 8,
    max_output_bytes: 32,
};

struct GeometryLeaseProbe<F>(F);

impl<F: Fn(&Cx<'_>) + Sync> TileKernel for GeometryLeaseProbe<F> {
    type Out = u64;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("nurbs/geometry-lease-probe", 1)
    }

    fn run(&self, _tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, u64> {
        (self.0)(cx);
        match cx.checkpoint() {
            Ok(()) => ControlFlow::Continue(1),
            Err(cancelled) => ControlFlow::Break(cancelled),
        }
    }
}

fn tile_plane() -> (ShellSdfChart, Aabb) {
    let shell = ShellSdf::new(vec![unit_plane()], vec![None], Orientation::Outward).expect("plane");
    let support = shell.control_aabb(0.125).expect("control support");
    let chart = ShellSdfChart::new(shell, 1e-4, 48, 0.125).expect("chart");
    assert_eq!(chart.support(), support);
    let aabb = Aabb::new(
        Point3::new(0.125, 0.125, 0.25),
        Point3::new(0.875, 0.875, 0.75),
    );
    (chart, aabb)
}

#[test]
fn budgeted_tile_matches_legacy_samples_and_the_analytic_plane() {
    let (chart, aabb) = tile_plane();
    let trimmed =
        ShellSdfChart::new(plane_with_square_hole(), 1e-4, 48, 0.125).expect("trimmed chart");
    with_cx(|cx| {
        let malformed = chart.eval(Point3::new(f64::NAN, 0.5, 0.5), cx);
        assert!(malformed.signed_distance.is_infinite() && malformed.gradient.is_none());
        assert_eq!(malformed.error.kind, NumericalKind::NoClaim);
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("ambient budget");
        for chart in [&chart, &trimmed] {
            let legacy = generate_tile(chart, &aabb, 2, 1e-4, 48).expect("legacy tile");
            let SdfTileRun::Complete { tile } =
                generate_tile_with_cx(chart, &aabb, TILE_REQUEST, &mut budget, cx).expect("tile")
            else {
                panic!("the real grid conversion must complete");
            };
            assert_eq!(tile.n, legacy.n);
            assert_eq!(tile.values.len(), legacy.values.len());
            for (sample, old) in tile.values.iter().zip(&legacy.values) {
                assert_eq!(sample.to_bits(), old.to_bits());
            }
            assert_eq!(
                tile.worst_near_width.to_bits(),
                legacy.worst_near_width.to_bits()
            );
            assert_eq!(
                tile.worst_far_width.to_bits(),
                legacy.worst_far_width.to_bits()
            );
            assert_eq!(
                tile.worst_near_storage_error.to_bits(),
                legacy.worst_near_storage_error.to_bits()
            );
            assert_eq!(
                tile.worst_far_storage_error.to_bits(),
                legacy.worst_far_storage_error.to_bits()
            );
            assert_eq!(tile.total_splits, legacy.total_splits);
            assert_eq!(tile.downgraded, legacy.downgraded);
            assert_eq!(tile.trim_downgraded, legacy.trim_downgraded);
            assert_eq!(tile.sign_downgraded, legacy.sign_downgraded);
            assert_eq!(tile.range_downgraded, legacy.range_downgraded);
        }
        let answer = generate_tile(&chart, &aabb, 2, 1e-4, 48).expect("plane tile");
        assert_eq!(
            answer.values,
            [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75]
        );
        for request in [
            SdfTileRequest {
                max_output_bytes: 31,
                ..TILE_REQUEST
            },
            SdfTileRequest {
                max_samples: 7,
                ..TILE_REQUEST
            },
        ] {
            let before = budget.consumption();
            assert!(generate_tile_with_cx(&chart, &aabb, request, &mut budget, cx).is_err());
            assert_eq!(budget.consumption(), before);
        }
    });
}

#[test]
fn budgeted_sphere_tile_passes_geometric_gate_within_the_work_ceiling() {
    const WORK_CEILING: u64 = 1_073_741_824;
    let chart = ShellSdfChart::new(
        ShellSdf::new(vec![sphere()], vec![None], Orientation::Outward).expect("sphere"),
        1e-5,
        1000,
        0.5,
    )
    .expect("chart");
    let aabb = Aabb::new(Point3::new(-1.4, -1.4, -1.4), Point3::new(1.4, 1.4, 1.4));
    let request = SdfTileRequest {
        n: 8,
        tol_near: 1e-5,
        max_splits: 1000,
        max_samples: 512,
        max_output_bytes: 2048,
    };
    let lease = OperationMemoryLease::bounded(8 * 1024 * 1024);
    let published = Mutex::new(None);
    let kernel = GeometryLeaseProbe(|cx: &Cx<'_>| {
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("ambient budget");
        let SdfTileRun::Complete { tile } =
            generate_tile_with_cx(&chart, &aabb, request, &mut budget, cx).expect("sphere tile")
        else {
            panic!("the admitted sphere tile must complete");
        };
        assert!(budget.consumption().cost_charged <= WORK_CEILING);
        *published.lock().expect("tile result") = Some(tile);
    });
    let (outcome, _) = TilePool::for_host(1, 7).run_declared_leased_budgeted(
        &kernel,
        &CancelGate::new(),
        RunId(1),
        Budget {
            cost_quota: Some(WORK_CEILING),
            ..Budget::INFINITE
        },
        &lease,
    );
    assert_eq!(outcome.expect("native sphere worker"), 1);
    let tile = published
        .into_inner()
        .expect("tile result")
        .expect("sphere tile");
    assert_eq!(lease.receipt().used_bytes, 2048);
    assert!(lease.receipt().peak_bytes > 2048);
    assert_eq!(tile.values.len(), 512);
    assert_eq!(tile.downgraded, 0);
    assert!(
        tile.worst_near_width < 5e-3,
        "near-band width {}",
        tile.worst_near_width
    );
    let mut worst_error = 0.0_f64;
    for (index, value) in tile.values.iter().copied().enumerate() {
        let index = u32::try_from(index).expect("grid sample index fits u32");
        let [x, y, z] = [index % 8, (index / 8) % 8, index / 64]
            .map(|cell| -1.4 + f64::from(cell) * (2.8 / 7.0));
        let truth = (x * x + y * y + z * z).sqrt() - 1.0;
        assert_eq!(
            f64::from(value).is_sign_negative(),
            truth.is_sign_negative()
        );
        worst_error = worst_error.max((f64::from(value) - truth).abs());
    }
    assert!(
        worst_error < 5e-3,
        "max spherical sample error {worst_error}"
    );
    println!(
        "512 sphere samples, worst signed distance error {worst_error:.6e}, near width {:.6e}, splits {}",
        tile.worst_near_width, tile.total_splits
    );
    drop(tile);
    assert_eq!(lease.receipt().used_bytes, 0);
}

#[test]
fn geometry_lease_binds_chart_inputs_and_published_tiles() {
    let pool = TilePool::for_host(1, 7);
    let lease = OperationMemoryLease::bounded(8 * 1024 * 1024);
    let output = Mutex::new(None);
    let aabb = Aabb::new(
        Point3::new(0.0625, 0.0625, 0.25),
        Point3::new(0.1875, 0.1875, 0.75),
    );
    let build = GeometryLeaseProbe(|cx: &Cx<'_>| {
        let lease = cx.lease().expect("pool memory");
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("geometry budget");
        let at_entry = lease.receipt().used_bytes;
        let ControlFlow::Continue(small) = ShellSdf::new_with_cx(
            vec![unit_plane()],
            vec![Some(square_hole_trim())],
            Orientation::Unknown,
            &mut budget,
            cx,
        )
        .expect("small shell") else {
            panic!("small shell admission stopped");
        };
        let small_capacity = lease.receipt().used_bytes - at_entry;
        assert!(small_capacity > 0);
        drop(small);
        assert_eq!(lease.receipt().used_bytes, at_entry);

        let mut surfaces = Vec::with_capacity(5);
        surfaces.push(unit_plane());
        let mut trims = Vec::with_capacity(7);
        trims.push(Some(square_hole_trim()));
        let extra_capacity = (surfaces.capacity() - 1) * core::mem::size_of::<NurbsSurface<f64>>()
            + (trims.capacity() - 1) * core::mem::size_of::<Option<TrimmedPatch>>();
        let unleased = ShellSdf::new(surfaces, trims, Orientation::Unknown).expect("legacy shell");
        let ControlFlow::Continue(chart) =
            ShellSdfChart::new_with_cx(unleased, 1e-4, 48, 0.125, &mut budget, cx)
                .expect("adopt buffered geometry")
        else {
            panic!("chart adoption stopped");
        };
        let chart_live = lease.receipt().used_bytes;
        assert_eq!(
            chart_live - at_entry,
            small_capacity + extra_capacity as u64
        );

        let stripped = Cx::new(
            cx.cancel_gate(),
            cx.arena(),
            cx.stream_key(),
            cx.budget(),
            cx.mode(),
        );
        let stripped = if let Some(clock) = cx.time_source() {
            stripped.with_time_source(clock)
        } else {
            stripped
        };
        let before = budget.consumption();
        assert!(!budget.matches_ambient_context(&stripped));
        assert!(
            chart
                .eval_with_cx(aabb.min, &mut budget, &stripped)
                .is_err()
        );
        assert_eq!(budget.consumption(), before);
        assert_eq!(
            chart.eval(aabb.min, &stripped).error.kind,
            NumericalKind::NoClaim
        );
        assert!(matches!(
            generate_tile(&chart, &aabb, 2, 1e-4, 48),
            Err(NurbsError::MemoryCapability { .. })
        ));

        let SdfTileRun::Complete { tile } =
            generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                .expect("leased tile")
        else {
            panic!("leased tile did not finish");
        };
        let output_bytes = TILE_REQUEST.max_output_bytes as u64;
        assert_trimmed_plane_tile(&tile);
        assert_eq!(lease.receipt().used_bytes, chart_live + output_bytes);
        let live = lease.receipt();
        let limit = live.limit_bytes.expect("bounded lease");
        let pressure = lease
            .reserve(
                "test competing geometry",
                limit - live.used_bytes - (output_bytes - 1),
            )
            .expect("leave one byte too little for another tile");
        match generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx) {
            Err(NurbsError::MemoryLease(refusal)) => {
                assert_eq!(refusal.what, "nurbs-tile-values");
                assert_eq!(refusal.requested_bytes, output_bytes);
                assert_eq!(refusal.used_bytes + output_bytes, limit + 1);
            }
            other => panic!("second tile must refuse before allocation: {other:?}"),
        }
        drop(pressure);
        drop(tile);
        assert_eq!(lease.receipt().used_bytes, chart_live);
        *output.lock().expect("publish chart") = Some(chart);
    });
    let (built, _) = pool.run_declared_leased_budgeted(
        &build,
        &CancelGate::new(),
        RunId(2),
        Budget::INFINITE,
        &lease,
    );
    assert_eq!(built.expect("geometry worker"), 1);
    let chart = output
        .into_inner()
        .expect("stored chart")
        .expect("leased chart");
    let retained = lease.receipt().used_bytes;
    assert!(retained > 0);
    let foreign = OperationMemoryLease::bounded(8 * 1024 * 1024);
    let probe = GeometryLeaseProbe(|cx: &Cx<'_>| {
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("point admission");
        if cx.lease().expect("pool lease").shares_ledger_with(&lease) {
            let ControlFlow::Continue(sample) = chart
                .eval_with_cx(aabb.min, &mut budget, cx)
                .expect("original lease")
            else {
                panic!("original lease did not finish");
            };
            assert_eq!(sample.error.kind, NumericalKind::Estimate);
            assert!((sample.signed_distance - 0.25).abs() < 1e-4);
        } else {
            let before = budget.consumption();
            assert!(matches!(
                chart.eval_with_cx(aabb.min, &mut budget, cx),
                Err(NurbsError::MemoryCapability {
                    stage: "nurbs-chart-point"
                })
            ));
            assert_eq!(budget.consumption(), before);
            assert_eq!(chart.eval(aabb.min, cx).error.kind, NumericalKind::NoClaim);
        }
    });
    assert_eq!(
        pool.run_declared_leased_budgeted(
            &probe,
            &CancelGate::new(),
            RunId(3),
            Budget::INFINITE,
            &foreign,
        )
        .0
        .expect("foreign executor rejected geometry"),
        1
    );
    assert_eq!(
        pool.run_declared_leased_budgeted(
            &probe,
            &CancelGate::new(),
            RunId(4),
            Budget::INFINITE,
            &lease.clone(),
        )
        .0
        .expect("cloned handle retains capability"),
        1
    );
    assert_eq!(foreign.receipt().used_bytes, 0);
    assert_eq!(lease.receipt().used_bytes, retained);

    let starved_point = GeometryLeaseProbe(|cx: &Cx<'_>| {
        let lease = cx.lease().expect("pool lease");
        let live = lease.receipt();
        let _pressure = lease
            .reserve(
                "test chart allocation pressure",
                live.limit_bytes.expect("bounded") - live.used_bytes,
            )
            .expect("hold remaining space before normal Chart evaluation");
        let sample = chart.eval(aabb.min, cx);
        assert!(sample.signed_distance.is_infinite());
        assert_eq!(sample.error.kind, NumericalKind::NoClaim);
        assert!(
            cx.is_cancel_requested(),
            "the normal chart path requests fault drain"
        );
    });
    let result = pool
        .run_declared_leased_budgeted_witnessed(
            &starved_point,
            &CancelGate::new(),
            RunId(5),
            Budget::INFINITE,
            &lease,
        )
        .expect("chart allocation fault witness");
    result.verify_bundle().expect("chart refusal verifies");
    let (outcome, _, witness) = result.into_parts();
    assert!(matches!(
        outcome,
        Err(RunError::TileFailed {
            failure: TileFailure::Allocation(AllocError::LeaseExhausted {
                site: "nurbs-closest-surface",
                ..
            }),
            completed: 0,
            ..
        })
    ));
    assert_eq!(
        witness.lease_refusals_after() - witness.lease_refusals_before(),
        1
    );
    assert_eq!(witness.joined_workers(), witness.launched_workers());
    assert_eq!(witness.live_tile_scopes_at_seal(), 0);
    assert_eq!(witness.lease_used_before(), retained);
    assert_eq!(witness.lease_used_after(), retained);
    drop(chart);
    assert_eq!(lease.receipt().used_bytes, 0);
    assert_eq!(lease.receipt().release_invariant_violations, 0);
    println!("retained chart {retained} B, retained tile 32 B, missing and foreign leases refused");
}

#[test]
fn tile_budget_is_shared_across_tiles_and_enforced_at_publication() {
    let (chart, aabb) = tile_plane();
    let gate = CancelGate::new();
    let (work, polls) = with_tile_context(
        &gate,
        Budget {
            poll_quota: 10_000,
            ..Budget::INFINITE
        },
        None,
        |cx| {
            let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("ambient budget");
            assert!(matches!(
                generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx).expect("tile"),
                SdfTileRun::Complete { .. },
            ));
            let used = budget.consumption();
            assert!(used.cost_charged > 0 && used.polls_used > 5);
            (used.cost_charged, used.polls_used)
        },
    );
    with_tile_context(
        &gate,
        Budget {
            cost_quota: Some(work),
            ..Budget::INFINITE
        },
        None,
        |cx| {
            let mut budget = AdmittedBudget::admit_ambient(cx, work).expect("exact one-tile work");
            assert!(matches!(
                generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                    .expect("first tile"),
                SdfTileRun::Complete { .. },
            ));
            assert!(matches!(
                generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                    .expect("next tile"),
                SdfTileRun::Stopped {
                    reason: BudgetRefusal::CostExhausted { remaining: 0, .. }
                },
            ));
            assert_eq!(budget.consumption().cost_charged, work);
        },
    );
    with_tile_context(
        &gate,
        Budget {
            poll_quota: polls - 1,
            ..Budget::INFINITE
        },
        None,
        |cx| {
            let mut budget = AdmittedBudget::admit_ambient(cx, work).expect("finite polls");
            assert!(matches!(
                generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx).expect("tile"),
                SdfTileRun::Stopped {
                    reason: BudgetRefusal::PollsExhausted {
                        phase: "nurbs-tile-publication",
                        ..
                    }
                },
            ));
            assert_eq!(budget.consumption().cost_charged, work);
        },
    );
}

struct CheckpointClock<'a> {
    next: AtomicU64,
    cancel: Option<(&'a CancelGate, u64)>,
}

impl TimeSource for CheckpointClock<'_> {
    fn now(&self) -> Time {
        let tick = self.next.fetch_add(1, Ordering::Relaxed);
        if let Some((gate, at)) = self.cancel
            && at == tick
        {
            gate.request();
        }
        Time::from_nanos(tick)
    }
}

#[test]
fn chart_deadline_stops_normal_evaluation_and_drains_the_executor() {
    let chart = ShellSdfChart::new(plane_with_square_hole(), 1e-4, 48, 0.125).expect("chart");
    let point = Point3::new(0.125, 0.125, 0.25);
    let reference = with_cx(|cx| chart.eval(point, cx));
    assert_eq!(reference.error.kind, NumericalKind::Estimate);

    let limits = Budget {
        deadline: Some(Time::from_nanos(10_000)),
        ..Budget::INFINITE
    };
    let expired_clock = CheckpointClock {
        next: AtomicU64::new(10_000),
        cancel: None,
    };
    for clock in [Some(&expired_clock as &dyn TimeSource), None] {
        let gate = CancelGate::new();
        with_tile_context(&gate, limits, clock, |cx| {
            let sample = chart.eval(point, cx);
            assert_eq!(sample.error.kind, NumericalKind::NoClaim);
            assert!(sample.signed_distance.is_infinite() && sample.gradient.is_none());
            assert!(cx.is_cancel_requested());
        });
    }

    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    with_tile_context(&CancelGate::new(), limits, Some(&clock), |cx| {
        let sample = chart.eval(point, cx);
        assert_eq!(
            sample.signed_distance.to_bits(),
            reference.signed_distance.to_bits()
        );
        assert_eq!(sample.error.kind, NumericalKind::Estimate);
        assert!(!cx.is_cancel_requested());
    });
    let live_reads = clock.next.swap(0, Ordering::Relaxed);
    assert!(live_reads > 8 && live_reads < 10_000, "{live_reads}");
    let expires_at = live_reads / 2;

    let pool = TilePool::for_host(2, 7);
    let lease = OperationMemoryLease::bounded(8 * 1024 * 1024);
    let kernel = GeometryLeaseProbe(|cx: &Cx<'_>| {
        let cx = cx
            .with_stream_seed(cx.stream_key().seed)
            .with_time_source(&clock);
        let sample = chart.eval(point, &cx);
        assert_eq!(sample.error.kind, NumericalKind::NoClaim);
        assert!(sample.signed_distance.is_infinite() && sample.gradient.is_none());
    });
    let run = pool
        .run_declared_leased_budgeted_witnessed(
            &kernel,
            &CancelGate::new(),
            RunId(17),
            Budget {
                deadline: Some(Time::from_nanos(expires_at)),
                ..limits
            },
            &lease,
        )
        .expect("real executor deadline run");
    run.verify_bundle().expect("executor witness");
    let (outcome, _, witness) = run.into_parts();
    assert!(matches!(
        outcome,
        Err(RunError::Cancelled {
            completed: 0,
            total: 1,
            ..
        })
    ));
    assert_eq!(clock.next.load(Ordering::Relaxed), expires_at + 1);
    assert_eq!(witness.joined_workers(), witness.launched_workers());
    assert_eq!(witness.live_tile_scopes_at_seal(), 0);
    assert_eq!(lease.receipt().used_bytes, 0);
    println!(
        "Chart deadline at tick {expires_at}, zero published tiles, all workers joined and lease bytes released"
    );
}

#[test]
fn direct_shell_distance_stops_at_the_ambient_deadline() {
    let shell = plane_with_square_hole();
    let work = SdfDistanceBudget {
        max_splits_per_surface: 48,
        max_trim_work_units: 8_388_608,
    };
    let point = [0.125, 0.125, 0.25];
    let reference = shell.distance(point, 1e-4, 48).expect("reference query");
    assert!(reference.upper.is_finite() && !reference.trim_downgrade);
    let limits = Budget {
        deadline: Some(Time::from_nanos(10_000)),
        ..Budget::INFINITE
    };
    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    let gate = CancelGate::new();
    with_tile_context(&gate, limits, Some(&clock), |cx| {
        assert_eq!(
            shell
                .distance_with_budget_and_cx(point, 1e-4, work, cx)
                .unwrap(),
            SdfDistanceRun::Complete { query: reference }
        );
        assert!(!cx.is_cancel_requested());
    });
    let live_reads = clock.next.swap(0, Ordering::Relaxed);
    assert!(live_reads > 8);
    let expires_at = live_reads / 2;
    let limits = Budget {
        deadline: Some(Time::from_nanos(expires_at)),
        ..limits
    };
    with_tile_context(&gate, limits, Some(&clock), |cx| {
        assert_eq!(
            shell
                .distance_with_budget_and_cx(point, 1e-4, work, cx)
                .unwrap(),
            SdfDistanceRun::Cancelled
        );
    });
    assert!(gate.is_requested());
    assert_eq!(clock.next.load(Ordering::Relaxed), expires_at + 1);
}

#[test]
fn shell_budget_refuses_a_replaced_cancellation_gate_or_deadline_clock() {
    let gate = CancelGate::new();
    let other_gate = CancelGate::new();
    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    let expired_clock = CheckpointClock {
        next: AtomicU64::new(100),
        cancel: None,
    };
    let limits = Budget {
        deadline: Some(Time::from_nanos(100)),
        poll_quota: 100,
        ..Budget::INFINITE
    };
    let (chart, aabb) = tile_plane();
    with_tile_context(&gate, limits, Some(&clock), |cx| {
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("ambient budget");
        let admitted = budget.consumption();
        let replaced_gate = Cx::new(&other_gate, cx.arena(), cx.stream_key(), limits, cx.mode())
            .with_time_source(&clock);
        let replaced_clock = Cx::new(&gate, cx.arena(), cx.stream_key(), limits, cx.mode())
            .with_time_source(&expired_clock);
        for (replacement, cancel_original) in [(&replaced_clock, false), (&replaced_gate, true)] {
            if cancel_original {
                gate.request();
            }
            assert!(
                ShellSdf::new_with_cx(
                    vec![unit_plane()],
                    vec![None],
                    Orientation::Outward,
                    &mut budget,
                    replacement,
                )
                .is_err()
            );
            assert!(
                ShellSdfChart::new_with_cx(
                    plane_with_square_hole(),
                    1e-4,
                    48,
                    0.125,
                    &mut budget,
                    replacement,
                )
                .is_err()
            );
            assert!(
                chart
                    .eval_with_cx(aabb.min, &mut budget, replacement)
                    .is_err()
            );
            assert!(
                generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, replacement)
                    .is_err()
            );
            assert_eq!(admitted, budget.consumption());
        }
        assert!(matches!(
            chart.eval_with_cx(aabb.min, &mut budget, &cx.with_stream_seed(19)),
            Ok(ControlFlow::Break(BudgetRefusal::Cancelled { .. }))
        ));
    });
}

#[derive(Default)]
struct ShellWorkflowPolls {
    before_chart: u32,
    before_point: u32,
    before_tile: u32,
}

fn trimmed_shell_workflow(
    trim: TrimmedPatch,
    budget: &mut AdmittedBudget<'_>,
    cx: &Cx<'_>,
    polls: &mut ShellWorkflowPolls,
) -> Result<ControlFlow<BudgetRefusal, SdfTileOutput>, fs_rep_nurbs::NurbsError> {
    let shell = match ShellSdf::new_with_cx(
        vec![unit_plane()],
        vec![Some(trim)],
        Orientation::Unknown,
        budget,
        cx,
    )? {
        ControlFlow::Continue(shell) => shell,
        ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
    };
    polls.before_chart = budget.consumption().polls_used;
    let chart = match ShellSdfChart::new_with_cx(shell, 1e-4, 48, 0.125, budget, cx)? {
        ControlFlow::Continue(chart) => chart,
        ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
    };
    let min = Point3::new(0.0625, 0.0625, 0.25);
    polls.before_point = budget.consumption().polls_used;
    let sample = match chart.eval_with_cx(min, budget, cx)? {
        ControlFlow::Continue(sample) => sample,
        ControlFlow::Break(reason) => return Ok(ControlFlow::Break(reason)),
    };
    assert_eq!(sample.error.kind, NumericalKind::Estimate);
    assert!(sample.lipschitz.is_none());
    assert!((sample.signed_distance - 0.25).abs() < 1e-4, "{sample:?}");
    let aabb = Aabb::new(min, Point3::new(0.1875, 0.1875, 0.75));
    polls.before_tile = budget.consumption().polls_used;
    Ok(
        match generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, budget, cx)? {
            SdfTileRun::Complete { tile } => ControlFlow::Continue(tile),
            SdfTileRun::Stopped { reason } => ControlFlow::Break(reason),
        },
    )
}

fn assert_trimmed_plane_tile(tile: &SdfTile) {
    assert_eq!(tile.downgraded, 0);
    assert_eq!(tile.values.len(), 8);
    for (i, &observed) in tile.values.iter().enumerate() {
        let analytic = if i < 4 { 0.25 } else { 0.75 };
        assert!(
            (f64::from(observed) - analytic).abs() < 1e-4,
            "{i}: {observed}"
        );
    }
}

#[test]
fn shell_chart_point_and_tile_share_one_cost_and_poll_budget() {
    let gate = CancelGate::new();
    let run = |cost, poll_quota| {
        with_tile_context(
            &gate,
            Budget {
                cost_quota: cost,
                poll_quota,
                ..Budget::INFINITE
            },
            None,
            |cx| {
                let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("ambient budget");
                let mut phase_polls = ShellWorkflowPolls::default();
                let result =
                    trimmed_shell_workflow(square_hole_trim(), &mut budget, cx, &mut phase_polls)
                        .expect("sealed trimmed plane");
                (result, budget.consumption())
            },
        )
    };
    let (ControlFlow::Continue(reference), consumption) = run(None, 500_000) else {
        panic!("the reference must complete");
    };
    assert_trimmed_plane_tile(&reference);
    let (work, polls) = (consumption.cost_charged, consumption.polls_used);
    let (ControlFlow::Continue(exact), exact_use) = run(Some(work), polls) else {
        panic!("the exact allowance must complete");
    };
    assert_eq!(exact_use.cost_charged, work);
    assert_eq!(exact_use.polls_used, polls);
    assert_eq!(exact.values, reference.values);
    assert!(matches!(
        run(Some(work - 1), polls).0,
        ControlFlow::Break(BudgetRefusal::CostExhausted {
            phase: "nurbs-tile-work",
            ..
        })
    ));
    let (stopped, consumed) = run(Some(work), polls - 1);
    let reason = BudgetRefusal::PollsExhausted {
        phase: "nurbs-tile-publication",
        quota: polls - 1,
    };
    assert!(matches!(stopped, ControlFlow::Break(observed) if observed == reason));
    assert_eq!(consumed.refusal, Some(reason));
    assert!(matches!(
        run(Some(3), polls).0,
        ControlFlow::Break(BudgetRefusal::CostExhausted {
            phase: "nurbs-shell-trim-work",
            remaining: 0,
            ..
        })
    ));
    println!("trimmed shell, chart, point and tile consumed {work} work units and {polls} polls");
}

#[test]
fn shell_refuses_before_publication_during_large_trim_admission() {
    with_cx_state(true, |cx| {
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("caller budget");
        let result = ShellSdf::new_with_cx(
            vec![unit_plane()],
            vec![Some(square_hole_trim())],
            Orientation::Unknown,
            &mut budget,
            cx,
        )
        .expect("pre-cancel is terminal");
        assert!(matches!(
            result,
            ControlFlow::Break(BudgetRefusal::Cancelled {
                phase: "nurbs-shell-admission"
            })
        ));
        assert_eq!(budget.consumption().cost_charged, 0);
        assert!(
            ShellSdf::new_with_cx(
                Vec::new(),
                Vec::new(),
                Orientation::Unknown,
                &mut budget,
                cx,
            )
            .is_err(),
            "empty shell is refused before examining cancellation"
        );
    });
    let gate = CancelGate::new();
    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    with_tile_context(
        &gate,
        Budget {
            deadline: Some(Time::from_nanos(6)),
            ..Budget::INFINITE
        },
        Some(&clock),
        |cx| {
            // A 256-span exact square so the nested knot/control scan is real.
            let mut vertices: Vec<_> = (0_i64..64).map(|i| [i, 0]).collect();
            vertices.extend((0_i64..64).map(|i| [64, i]));
            vertices.extend((0_i64..64).map(|i| [64 - i, 64]));
            vertices.extend((0_i64..64).map(|i| [0, 64 - i]));
            let patch = TrimmedPatch::new(vec![poly_loop(&vertices, 64)]);
            let mut budget =
                AdmittedBudget::admit_ambient(cx, 0).expect("admission before deadline");
            let result = ShellSdf::new_with_cx(
                vec![unit_plane()],
                vec![Some(patch)],
                Orientation::Unknown,
                &mut budget,
                cx,
            )
            .expect("typed deadline stop");
            assert!(matches!(
                result,
                ControlFlow::Break(BudgetRefusal::DeadlineExpired {
                    phase: "nurbs-shell-trim-validation",
                    deadline_ns: 6,
                    observed_ns: 6,
                })
            ));
            assert!(budget.consumption().cost_charged > 3);
        },
    );
}

#[test]
fn shell_surface_planning_polls_inside_validation_and_span_scans() {
    let mut u_knots = vec![0.0, 0.0];
    u_knots.extend((1..160).map(|entry| f64::from(entry) / 160.0));
    u_knots.extend([1.0, 1.0]);
    let controls: Vec<_> = (0..161)
        .map(|row| {
            vec![
                [f64::from(row), 0.0, 0.0, 1.0],
                [f64::from(row), 1.0, 0.0, 1.0],
            ]
        })
        .collect();
    let surface = NurbsSurface::from_homogeneous(
        KnotVector::new(u_knots, 1).expect("long U knot vector"),
        KnotVector::new(vec![0.0, 0.0, 1.0, 1.0], 1).expect("linear V knots"),
        controls,
    )
    .expect("long plane");
    let gate = CancelGate::new();
    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    with_tile_context(
        &gate,
        Budget {
            deadline: Some(Time::from_nanos(6)),
            ..Budget::INFINITE
        },
        Some(&clock),
        |cx| {
            let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("planning budget");
            let result = ShellSdf::new_with_cx(
                vec![surface.try_clone().expect("copy long plane")],
                vec![None],
                Orientation::Unknown,
                &mut budget,
                cx,
            )
            .expect("surface planning");
            assert!(
                matches!(
                    result,
                    ControlFlow::Break(BudgetRefusal::DeadlineExpired {
                        phase: "nurbs-shell-surface-plan",
                        deadline_ns: 6,
                        observed_ns: 6,
                    })
                ),
                "{result:?}"
            );
            assert!(budget.consumption().cost_charged > 3);
        },
    );

    let shell =
        ShellSdf::new(vec![surface], vec![None], Orientation::Unknown).expect("sealed shell");
    let chart = ShellSdfChart::new(shell, 1e-4, 48, 0.125).expect("chart");
    let aabb = Aabb::new(
        Point3::new(0.125, 0.125, 0.25),
        Point3::new(0.875, 0.875, 0.75),
    );
    let clock = CheckpointClock {
        next: AtomicU64::new(0),
        cancel: None,
    };
    with_tile_context(
        &gate,
        Budget {
            deadline: Some(Time::from_nanos(2)),
            ..Budget::INFINITE
        },
        Some(&clock),
        |cx| {
            let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("tile planning budget");
            let result = generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                .expect("cancellable subdivision preflight");
            assert!(
                matches!(
                    result,
                    SdfTileRun::Stopped {
                        reason: BudgetRefusal::DeadlineExpired {
                            phase: "nurbs-tile-preflight",
                            deadline_ns: 2,
                            observed_ns: 2,
                        }
                    }
                ),
                "{result:?}"
            );
            assert_eq!(budget.consumption().cost_charged, 0);
        },
    );
}

struct TrimmedShellKernel {
    cancel_at: Option<u64>,
    observed: Mutex<Option<(ShellWorkflowPolls, BudgetConsumption)>>,
}

impl TileKernel for TrimmedShellKernel {
    type Out = u64;

    fn tiles(&self) -> TilePlan {
        TilePlan::new("nurbs/trimmed-shell-sampling", 1)
    }

    fn run(&self, _tile: u64, cx: &Cx<'_>) -> ControlFlow<Cancelled, u64> {
        let clock = CheckpointClock {
            next: AtomicU64::new(0),
            cancel: self.cancel_at.map(|at| (cx.cancel_gate(), at)),
        };
        let cx = cx
            .with_stream_seed(cx.stream_key().seed)
            .with_time_source(&clock);
        let mut budget = AdmittedBudget::admit_ambient(&cx, 0).expect("worker admission");
        let mut phase_polls = ShellWorkflowPolls::default();
        let result = trimmed_shell_workflow(
            curved_square_hole_trim(),
            &mut budget,
            &cx,
            &mut phase_polls,
        );
        *self.observed.lock().expect("worker output") = Some((phase_polls, budget.consumption()));
        match result {
            Ok(ControlFlow::Continue(tile)) => {
                assert_trimmed_plane_tile(&tile);
                let lease = cx.lease().expect("worker lease");
                let live = lease.receipt().used_bytes;
                assert_eq!(tile.leased_bytes(), TILE_REQUEST.max_output_bytes as u64);
                let fingerprint = tile.values.iter().fold(0_u64, |hash, value| {
                    hash.rotate_left(7) ^ u64::from(value.to_bits())
                });
                drop(tile);
                assert_eq!(
                    live - lease.receipt().used_bytes,
                    TILE_REQUEST.max_output_bytes as u64
                );
                ControlFlow::Continue(fingerprint)
            }
            Ok(ControlFlow::Break(BudgetRefusal::Cancelled { .. })) => {
                ControlFlow::Break(Cancelled)
            }
            Ok(ControlFlow::Break(other)) => panic!("unexpected worker budget stop: {other:?}"),
            Err(NurbsError::MemoryLease(fault)) => {
                ControlFlow::Break(cx.refuse(TileFailure::Allocation(fault.into())))
            }
            Err(error) => panic!("trimmed SDF workflow: {error}"),
        }
    }
}

#[test]
fn trimmed_shell_cancel_drains_the_executor_and_restarts() {
    let pool = TilePool::for_host(2, 7);
    let lease = OperationMemoryLease::bounded(8 * 1024 * 1024);
    let run = |lease: &OperationMemoryLease, ordinal, cancel_at| {
        let kernel = TrimmedShellKernel {
            cancel_at,
            observed: Mutex::new(None),
        };
        let gate = CancelGate::new();
        let result = pool
            .run_declared_leased_budgeted_witnessed(
                &kernel,
                &gate,
                RunId(ordinal),
                Budget {
                    deadline: Some(Time::from_nanos(1_000_000)),
                    poll_quota: 500_000,
                    cost_quota: Some(1_073_741_824),
                    ..Budget::INFINITE
                },
                lease,
            )
            .expect("real executor completion");
        result
            .verify_bundle()
            .expect("executor witness must verify");
        let (outcome, _, witness) = result.into_parts();
        assert!(witness.launched_workers() > 0);
        assert_eq!(witness.joined_workers(), witness.launched_workers());
        assert!(witness.executor_transients_quiescent());
        assert_eq!(witness.lease_used_after(), witness.lease_used_before());
        assert_eq!(lease.receipt().used_bytes, 0);
        let (phase_polls, used) = kernel
            .observed
            .into_inner()
            .expect("observed worker")
            .expect("real kernel must have run");
        (outcome, witness, phase_polls, used)
    };
    let (reference, _, polls, reference_use) = run(&lease, 1, None);
    let reference = reference.expect("normal trimmed tile output");
    let peak = lease.receipt().peak_bytes;
    assert!(polls.before_chart > 7);
    for (ordinal, tick, phase) in [
        (2, 7, "nurbs-shell-trim-validation"),
        (
            3,
            u64::from(polls.before_chart) - 1,
            "nurbs-shell-publication",
        ),
        (4, u64::from(polls.before_chart) + 7, "nurbs-chart-support"),
        (5, u64::from(polls.before_point) + 2, "nurbs-chart-point"),
        (6, u64::from(polls.before_tile) + 11, "nurbs-tile-coarse"),
        (
            7,
            u64::from(reference_use.polls_used) - 1,
            "nurbs-tile-publication",
        ),
    ] {
        let (outcome, witness, _, used) = run(&lease, ordinal, Some(tick));
        assert!(matches!(
            outcome,
            Err(RunError::Cancelled {
                completed: 0,
                total: 1,
                ..
            })
        ));
        assert_eq!(used.refusal, Some(BudgetRefusal::Cancelled { phase }));
        assert_eq!(
            witness.disposition(),
            TilePoolCompletionDisposition::Cancelled
        );
        assert!(!witness.cancellation_requested_at_entry());
        assert!(witness.cancellation_requested_at_terminal());
        assert_eq!(witness.break_tiles(), 1);
        println!(
            "cancelled {phase}, joined {}/{} workers, live scopes {}, lease bytes {}",
            witness.joined_workers(),
            witness.launched_workers(),
            witness.live_tile_scopes_at_seal(),
            witness.lease_used_after()
        );
    }
    let (restart, _, _, restart_use) = run(&lease, 8, None);
    assert_eq!(restart.expect("restarted output"), reference);
    assert_eq!(restart_use, reference_use);
    let exact = OperationMemoryLease::bounded(peak);
    let (replay, _, _, replay_use) = run(&exact, 9, None);
    assert_eq!(replay.expect("exact peak admits a full run"), reference);
    assert_eq!(replay_use, reference_use);
    assert_eq!(exact.receipt().peak_bytes, peak);

    let short = OperationMemoryLease::bounded(peak - 1);
    let (outcome, witness, _, _) = run(&short, 10, None);
    let Err(RunError::TileFailed {
        failure: TileFailure::Allocation(AllocError::LeaseExhausted { site, .. }),
        completed: 0,
        ..
    }) = outcome
    else {
        panic!("one byte below the real peak must drain a typed tile fault: {outcome:?}");
    };
    assert!(site.starts_with("nurbs-"));
    let receipt = short.receipt();
    let fault = receipt
        .first_refusal
        .expect("geometry fault recorded on the lease");
    assert_eq!(fault.what, site);
    assert_eq!(fault.requested_bytes + fault.used_bytes, peak);
    assert_eq!(receipt.refusals, 1);
    assert_eq!(receipt.release_invariant_violations, 0);
    assert_eq!(witness.joined_workers(), witness.launched_workers());
    assert_eq!(witness.live_tile_scopes_at_seal(), 0);
    println!(
        "geometry lease peak {peak} B, one-byte-short fault at {site}, joined {}/{} workers, live scopes {}, lease bytes {}",
        witness.joined_workers(),
        witness.launched_workers(),
        witness.live_tile_scopes_at_seal(),
        receipt.used_bytes
    );
}

#[test]
fn tile_stops_inside_the_real_nested_search_on_cancel_or_deadline() {
    let (chart, aabb) = tile_plane();
    with_cx_state(true, |cx| {
        let sample = chart.eval(Point3::new(0.5, 0.5, 0.5), cx);
        assert!(sample.signed_distance.is_infinite() && sample.gradient.is_none());
        assert_eq!(sample.error.kind, NumericalKind::NoClaim);
        let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("admitted budget");
        assert!(matches!(
            generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                .expect("pre-cancel"),
            SdfTileRun::Stopped {
                reason: BudgetRefusal::Cancelled {
                    phase: "nurbs-tile-preflight"
                }
            }
        ));
        assert_eq!(budget.consumption().cost_charged, 0);
    });
    for cancel in [false, true] {
        let gate = CancelGate::new();
        let clock = CheckpointClock {
            next: AtomicU64::new(0),
            cancel: cancel.then_some((&gate, 11)),
        };
        let deadline = Time::from_nanos(if cancel { 100 } else { 11 });
        with_tile_context(
            &gate,
            Budget {
                deadline: Some(deadline),
                ..Budget::INFINITE
            },
            Some(&clock),
            |cx| {
                let mut budget = AdmittedBudget::admit_ambient(cx, 0).expect("future deadline");
                let result = generate_tile_with_cx(&chart, &aabb, TILE_REQUEST, &mut budget, cx)
                    .expect("cooperative stop");
                let SdfTileRun::Stopped { reason } = result else {
                    panic!("an interrupted search cannot publish a tile");
                };
                if cancel {
                    assert_eq!(
                        reason,
                        BudgetRefusal::Cancelled {
                            phase: "nurbs-tile-coarse"
                        }
                    );
                } else {
                    assert_eq!(
                        reason,
                        BudgetRefusal::DeadlineExpired {
                            phase: "nurbs-tile-coarse",
                            deadline_ns: 11,
                            observed_ns: 11,
                        }
                    );
                }
                assert_eq!(budget.consumption().refusal, Some(reason));
                assert!(budget.consumption().cost_charged > 0);
            },
        );
    }
}
