//! Gauntlet G0--G5 integration tests for deterministic Davis--Yin 3-operator
//! splitting multi-bearing support redistribution
//! (`frankensim-physika-uplift-root-0vyf4.6`).

use fs_contact::support_balance::{
    BearingReference, SupportBalanceConfig, SupportBalanceError, SupportBalanceStatus,
    SupportBalanceWorkspace, SupportContact, balance_supports, coulomb_cone_violation,
    project_coulomb_cone,
};
use fs_evidence::NumericalKind;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Point3, Vec3};
use fs_math::det;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    if TRACK_ALLOC.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: Delegates directly to `System` unchanged, updating only a
// const-initialized thread-local counter when tracking is enabled.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Forward valid allocation layout to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Forward valid allocation layout to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        // SAFETY: Forward valid reallocation args to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forward valid deallocation args to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOC.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOC.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    (out, count)
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x06_da15_11,
                kernel_id: 6,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Deterministic SplitMix64 generator for reproducible Gauntlet randomized tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

const VEC3_ZERO: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

fn vec_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

fn vec_add(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

fn vec_sub(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

fn vec_norm(v: Vec3) -> f64 {
    det::sqrt(v.dot(v))
}

fn rotate_axis_angle(v: Vec3, unit_axis: Vec3, angle_rad: f64) -> Vec3 {
    let (s, c) = det::sin_cos(angle_rad);
    let term1 = v.scale(c);
    let term2 = vec_cross(unit_axis, v).scale(s);
    let term3 = unit_axis.scale(unit_axis.dot(v) * (1.0 - c));
    vec_add(vec_add(term1, term2), term3)
}

fn rotate_point(p: Point3, unit_axis: Vec3, angle_rad: f64) -> Point3 {
    let v = rotate_axis_angle(Vec3::new(p.x, p.y, p.z), unit_axis, angle_rad);
    Point3::new(v.x, v.y, v.z)
}

#[test]
fn coulomb_cone_projection_idempotence_optimality_and_zero_shear_guard() {
    let n = Vec3::new(0.0, 0.0, 1.0);

    // Zero-shear negative normal guard (`s == 0`, `n_comp < 0`): must return ZERO without NaN.
    let p_neg = project_coulomb_cone(Vec3::new(0.0, 0.0, -5.0), n, 0.6);
    assert_eq!(p_neg, VEC3_ZERO);
    assert!((coulomb_cone_violation(Vec3::new(0.0, 0.0, -5.0), n, 0.6) - 5.0).abs() < 1e-12);

    // Zero friction (`mu == 0`): clamps tangential to zero and normal to >= 0.
    let p_fric0 = project_coulomb_cone(Vec3::new(3.0, -4.0, 2.5), n, 0.0);
    assert!(vec_norm(vec_sub(p_fric0, Vec3::new(0.0, 0.0, 2.5))) < 1e-14);
    assert_eq!(project_coulomb_cone(Vec3::new(3.0, -4.0, -1.0), n, 0.0), VEC3_ZERO);

    // Polar cone interior (`n_comp + mu * s <= 0`) projects to exact ZERO.
    let p_polar = project_coulomb_cone(Vec3::new(1.0, 0.0, -2.0), n, 0.5);
    assert_eq!(p_polar, VEC3_ZERO);

    // 200 seeded trials verifying idempotence, feasibility, and variational optimality:
    // `<x - proj(x), y - proj(x)> <= 0` for arbitrary feasible `y in K_mu(n)`.
    let mut rng = Rng::new(0x5eed_c0de_0001);
    for _ in 0..200 {
        let raw_n = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        let rn = vec_norm(raw_n);
        if rn < 0.1 {
            continue;
        }
        let unit_n = raw_n.scale(1.0 / rn);
        let mu = rng.range(0.0, 1.5);
        let x = Vec3::new(
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
            rng.range(-10.0, 10.0),
        );
        let px = project_coulomb_cone(x, unit_n, mu);
        let ppx = project_coulomb_cone(px, unit_n, mu);
        assert!(
            vec_norm(vec_sub(px, ppx)) < 1e-12,
            "cone projection must be idempotent"
        );
        assert!(
            coulomb_cone_violation(px, unit_n, mu) < 1e-12,
            "projected point must lie in Coulomb cone"
        );

        let diff = vec_sub(x, px);
        for _ in 0..10 {
            let yn = rng.range(0.0, 10.0);
            let rand_v = Vec3::new(
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            );
            let t_raw = vec_sub(rand_v, unit_n.scale(rand_v.dot(unit_n)));
            let tn = vec_norm(t_raw);
            let t_unit = if tn > 1e-12 {
                t_raw.scale(1.0 / tn)
            } else {
                VEC3_ZERO
            };
            let y = vec_add(unit_n.scale(yn), t_unit.scale(rng.range(0.0, mu * yn)));
            let inner = diff.dot(vec_sub(y, px));
            assert!(
                inner <= 1e-10,
                "variational optimality violated: <x - p, y - p> = {inner}"
            );
        }
    }
}

#[test]
fn adversarial_four_leg_table_balances_to_minimal_bending_with_exact_conservation() {
    let gate = CancelGate::new();
    let w = 100.0_f64;
    // 4-leg square table: feet at (+/-1, +/-1, 0), inward-set apron joints at (+/-0.5, +/-0.5, 1.0).
    let bearings = [
        BearingReference::at_centroid(0, Point3::new(0.5, 0.5, 1.0)),
        BearingReference::at_centroid(1, Point3::new(-0.5, 0.5, 1.0)),
        BearingReference::at_centroid(2, Point3::new(-0.5, -0.5, 1.0)),
        BearingReference::at_centroid(3, Point3::new(0.5, -0.5, 1.0)),
    ];
    // Adversarial raw contact solver dumps 100% of load onto opposite diagonal legs 0 and 2!
    let contacts = [
        SupportContact {
            bearing: 0,
            point_m: Point3::new(1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: Vec3::new(0.0, 0.0, 0.5 * w),
        },
        SupportContact {
            bearing: 1,
            point_m: Point3::new(-1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: VEC3_ZERO,
        },
        SupportContact {
            bearing: 2,
            point_m: Point3::new(-1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: Vec3::new(0.0, 0.0, 0.5 * w),
        },
        SupportContact {
            bearing: 3,
            point_m: Point3::new(1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: VEC3_ZERO,
        },
    ];

    let mut ws = SupportBalanceWorkspace::new();
    let config = SupportBalanceConfig {
        max_iterations: 256,
        ..SupportBalanceConfig::default()
    };

    with_cx(&gate, |cx| {
        let receipt =
            balance_supports(&contacts, &bearings, &config, &mut ws, cx).expect("balance 4-leg");
        assert_eq!(receipt.authority, NumericalKind::Estimate);
        assert_eq!(receipt.status, SupportBalanceStatus::Balanced);
        assert_eq!(receipt.bearing_count, 4);
        assert_eq!(receipt.contact_count, 4);
        assert!(
            receipt.max_force_resultant_residual_ns < 1e-12 * w,
            "force residual {}",
            receipt.max_force_resultant_residual_ns
        );
        assert!(
            receipt.max_torque_resultant_residual_nms < 1e-12 * w,
            "torque residual {}",
            receipt.max_torque_resultant_residual_nms
        );
        assert!(
            receipt.max_cone_violation_ns < 1e-12,
            "cone violation {}",
            receipt.max_cone_violation_ns
        );
        assert!(
            receipt.final_bending_energy < 0.6 * receipt.initial_bending_energy,
            "bending energy did not drop substantially: {} -> {}",
            receipt.initial_bending_energy,
            receipt.final_bending_energy
        );

        // By symmetry, vertical loads must converge to [W/4, W/4, W/4, W/4]
        // (horizontal self-equilibrating shear may also reduce leg bending even further
        // while remaining inside the mu=0.5 cone!).
        // Test frictionless (`mu = 0`) to check exact [W/4, W/4, W/4, W/4] analytic minimum!
        let mut frictionless = contacts;
        for c in &mut frictionless {
            c.friction_mu = 0.0;
        }
        let rec0 = balance_supports(&frictionless, &bearings, &config, &mut ws, cx)
            .expect("balance frictionless 4-leg");
        assert_eq!(rec0.status, SupportBalanceStatus::Balanced);
        assert!(rec0.max_force_resultant_residual_ns < 1e-12 * w);
        assert!(rec0.max_torque_resultant_residual_nms < 1e-12 * w);
        assert!(rec0.max_cone_violation_ns < 1e-12);
        for (idx, f) in ws.balanced_impulses_ns().iter().enumerate() {
            assert!(
                (f.z - 0.25 * w).abs() < 1e-10,
                "frictionless leg {idx} should carry W/4 = {}, got {:?}",
                0.25 * w,
                f
            );
            assert!(f.x.abs() < 1e-12 && f.y.abs() < 1e-12);
        }
    });
}

#[test]
fn three_leg_tripod_determinacy_short_circuit_single_and_four_point_patches() {
    let gate = CancelGate::new();
    let legs = [
        Point3::new(1.0, 0.0, 0.0),
        Point3::new(-0.5, 0.866_025_403_784_438_6, 0.0),
        Point3::new(-0.5, -0.866_025_403_784_438_6, 0.0),
    ];
    let bearings = [
        BearingReference::at_centroid(0, Point3::new(0.5, 0.0, 1.0)),
        BearingReference::at_centroid(1, Point3::new(-0.25, 0.433, 1.0)),
        BearingReference::at_centroid(2, Point3::new(-0.25, -0.433, 1.0)),
    ];

    // 1-point-per-foot tripod:
    let single_pts: Vec<SupportContact> = legs
        .iter()
        .enumerate()
        .map(|(b, &p)| SupportContact {
            bearing: b,
            point_m: p,
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.4,
            impulse_ns: Vec3::new(0.0, 0.0, 10.0),
        })
        .collect();

    // 4-point-patch-per-foot tripod (12 contacts total across only 3 bearings!):
    let patch_offsets = [
        Vec3::new(0.05, 0.05, 0.0),
        Vec3::new(-0.05, 0.05, 0.0),
        Vec3::new(-0.05, -0.05, 0.0),
        Vec3::new(0.05, -0.05, 0.0),
    ];
    let mut patch_pts = Vec::new();
    for (b, &leg) in legs.iter().enumerate() {
        for (k, &off) in patch_offsets.iter().enumerate() {
            patch_pts.push(SupportContact {
                bearing: b,
                point_m: Point3::new(leg.x + off.x, leg.y + off.y, leg.z + off.z),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.4,
                impulse_ns: Vec3::new(0.0, 0.0, if k == 0 { 10.0 } else { 0.0 }),
            });
        }
    }

    let mut ws = SupportBalanceWorkspace::new();
    let cfg = SupportBalanceConfig::default();

    with_cx(&gate, |cx| {
        let r1 = balance_supports(&single_pts, &bearings, &cfg, &mut ws, cx).expect("tripod 1-pt");
        assert_eq!(r1.status, SupportBalanceStatus::StaticallyDeterminate);
        assert_eq!(r1.iterations, 0);
        for (c, &f) in single_pts.iter().zip(ws.balanced_impulses_ns().iter()) {
            assert_eq!(f, c.impulse_ns);
        }

        let r4 = balance_supports(&patch_pts, &bearings, &cfg, &mut ws, cx).expect("tripod 4-pt");
        assert_eq!(
            r4.status,
            SupportBalanceStatus::StaticallyDeterminate,
            "bearing-scale determinacy must short-circuit 3-leg tripod even with 4-point foot patches"
        );
        assert_eq!(r4.iterations, 0);
        for (c, &f) in patch_pts.iter().zip(ws.balanced_impulses_ns().iter()) {
            assert_eq!(f, c.impulse_ns);
        }
    });
}

#[test]
fn two_bearing_collinear_rank5_and_sloped_friction_bridge_deck() {
    let gate = CancelGate::new();
    let mut ws = SupportBalanceWorkspace::new();
    let cfg = SupportBalanceConfig {
        max_iterations: 256,
        ..SupportBalanceConfig::default()
    };

    with_cx(&gate, |cx| {
        // 1. Collinear 4-pier bridge beam along X (rank-5 equilibrium basis!).
        let beam_bearings = [
            BearingReference::at_centroid(0, Point3::new(-3.0, 0.0, 1.0)),
            BearingReference::at_centroid(1, Point3::new(-1.0, 0.0, 1.0)),
            BearingReference::at_centroid(2, Point3::new(1.0, 0.0, 1.0)),
            BearingReference::at_centroid(3, Point3::new(3.0, 0.0, 1.0)),
        ];
        // Offset centroids horizontally toward beam center so pier bending is active.
        let beam_bearings_offset = [
            BearingReference::at_centroid(0, Point3::new(-2.0, 0.0, 1.0)),
            BearingReference::at_centroid(1, Point3::new(-0.5, 0.0, 1.0)),
            BearingReference::at_centroid(2, Point3::new(0.5, 0.0, 1.0)),
            BearingReference::at_centroid(3, Point3::new(2.0, 0.0, 1.0)),
        ];
        let _ = beam_bearings;
        let beam_contacts = [
            SupportContact {
                bearing: 0,
                point_m: Point3::new(-3.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.3,
                impulse_ns: VEC3_ZERO,
            },
            SupportContact {
                bearing: 1,
                point_m: Point3::new(-1.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.3,
                impulse_ns: Vec3::new(0.0, 0.0, 50.0),
            },
            SupportContact {
                bearing: 2,
                point_m: Point3::new(1.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.3,
                impulse_ns: Vec3::new(0.0, 0.0, 50.0),
            },
            SupportContact {
                bearing: 3,
                point_m: Point3::new(3.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.3,
                impulse_ns: VEC3_ZERO,
            },
        ];
        let r_beam = balance_supports(&beam_contacts, &beam_bearings_offset, &cfg, &mut ws, cx)
            .expect("collinear beam");
        assert_eq!(
            r_beam.equilibrium_rank, 5,
            "collinear contacts along X must yield rank-5 equilibrium basis"
        );
        assert!(r_beam.max_force_resultant_residual_ns < 1e-12);
        assert!(r_beam.max_torque_resultant_residual_nms < 1e-12);
        assert!(r_beam.max_cone_violation_ns < 1e-12);
        assert!(r_beam.final_bending_energy < r_beam.initial_bending_energy);

        // 2. Sloped-friction 4-pier bridge deck under gravity + lateral shear.
        let (s_tilt, c_tilt) = det::sin_cos(0.2);
        let n_slope = Vec3::new(s_tilt, 0.0, c_tilt);
        let deck_bearings = [
            BearingReference::at_centroid(0, Point3::new(-1.5, -0.8, 1.2)),
            BearingReference::at_centroid(1, Point3::new(1.5, -0.8, 1.2)),
            BearingReference::at_centroid(2, Point3::new(-1.5, 0.8, 1.2)),
            BearingReference::at_centroid(3, Point3::new(1.5, 0.8, 1.2)),
        ];
        // Dump entire load + tangential shear onto piers 0 and 3.
        let deck_contacts = [
            SupportContact {
                bearing: 0,
                point_m: Point3::new(-2.0, -1.0, 0.0),
                normal: n_slope,
                friction_mu: 0.4,
                impulse_ns: Vec3::new(15.0, 5.0, 80.0),
            },
            SupportContact {
                bearing: 1,
                point_m: Point3::new(2.0, -1.0, 0.0),
                normal: n_slope,
                friction_mu: 0.4,
                impulse_ns: VEC3_ZERO,
            },
            SupportContact {
                bearing: 2,
                point_m: Point3::new(-2.0, 1.0, 0.0),
                normal: n_slope,
                friction_mu: 0.4,
                impulse_ns: VEC3_ZERO,
            },
            SupportContact {
                bearing: 3,
                point_m: Point3::new(2.0, 1.0, 0.0),
                normal: n_slope,
                friction_mu: 0.4,
                impulse_ns: Vec3::new(15.0, 5.0, 80.0),
            },
        ];
        let r_deck = balance_supports(&deck_contacts, &deck_bearings, &cfg, &mut ws, cx)
            .expect("sloped bridge deck");
        assert!(r_deck.max_force_resultant_residual_ns < 1e-11);
        assert!(r_deck.max_torque_resultant_residual_nms < 1e-11);
        assert!(r_deck.max_cone_violation_ns < 1e-11);
        assert!(r_deck.final_bending_energy < r_deck.initial_bending_energy);
    });
}

#[test]
fn randomized_500_geometries_exact_resultant_conservation_and_cone_feasibility() {
    let gate = CancelGate::new();
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    let mut ws = SupportBalanceWorkspace::new();
    let cfg = SupportBalanceConfig {
        max_iterations: 128,
        ..SupportBalanceConfig::default()
    };

    with_cx(&gate, |cx| {
        for case in 0..500usize {
            let n_bearings = 2 + (rng.next_u64() as usize % 6); // 2..=7 bearings
            let mut bearings = Vec::with_capacity(n_bearings);
            for b in 0..n_bearings {
                bearings.push(BearingReference::at_centroid(
                    b,
                    Point3::new(
                        rng.range(-2.0, 2.0),
                        rng.range(-2.0, 2.0),
                        rng.range(-1.0, 2.0),
                    ),
                ));
            }
            let n_contacts = n_bearings + (rng.next_u64() as usize % 10);
            let mut contacts = Vec::with_capacity(n_contacts);
            for j in 0..n_contacts {
                let b = if j < n_bearings {
                    j
                } else {
                    rng.next_u64() as usize % n_bearings
                };
                let p = if case % 10 == 0 {
                    // Collinear along X
                    Point3::new(rng.range(-3.0, 3.0), 0.0, 0.0)
                } else if case % 10 == 1 {
                    // Coplanar Z = 0
                    Point3::new(rng.range(-3.0, 3.0), rng.range(-3.0, 3.0), 0.0)
                } else {
                    Point3::new(
                        rng.range(-3.0, 3.0),
                        rng.range(-3.0, 3.0),
                        rng.range(-0.5, 0.5),
                    )
                };
                let raw_n = Vec3::new(
                    rng.range(-0.4, 0.4),
                    rng.range(-0.4, 0.4),
                    rng.range(0.5, 1.5),
                );
                let unit_n = raw_n.scale(1.0 / vec_norm(raw_n));
                let mu = if case % 7 == 0 {
                    0.0
                } else {
                    rng.range(0.1, 1.2)
                };
                // Generate an initially cone-feasible impulse on a subset of contacts.
                let f = if j % 2 == 0 {
                    let fn_mag = rng.range(1.0, 20.0);
                    let raw_t = Vec3::new(
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                    );
                    let t = vec_sub(raw_t, unit_n.scale(raw_t.dot(unit_n)));
                    let tn = vec_norm(t);
                    let t_part = if tn > 1e-12 && mu > 0.0 {
                        t.scale(rng.range(0.0, 0.9 * mu * fn_mag) / tn)
                    } else {
                        VEC3_ZERO
                    };
                    vec_add(unit_n.scale(fn_mag), t_part)
                } else {
                    VEC3_ZERO
                };
                contacts.push(SupportContact {
                    bearing: b,
                    point_m: p,
                    normal: unit_n,
                    friction_mu: mu,
                    impulse_ns: f,
                });
            }

            let receipt = balance_supports(&contacts, &bearings, &cfg, &mut ws, cx)
                .expect("randomized case must succeed");
            let total_scale: f64 = contacts
                .iter()
                .map(|c| vec_norm(c.impulse_ns))
                .sum::<f64>()
                .max(1.0);
            assert!(
                receipt.max_force_resultant_residual_ns <= 1e-11 * total_scale,
                "case {case}: force residual {} vs scale {total_scale}",
                receipt.max_force_resultant_residual_ns
            );
            assert!(
                receipt.max_torque_resultant_residual_nms <= 1e-11 * total_scale * 4.0,
                "case {case}: torque residual {}",
                receipt.max_torque_resultant_residual_nms
            );
            if receipt.status == SupportBalanceStatus::Balanced {
                assert!(
                    receipt.max_cone_violation_ns <= 1e-7 * total_scale,
                    "case {case}: converged cone violation {}",
                    receipt.max_cone_violation_ns
                );
            }
            assert!(
                receipt.final_bending_energy <= receipt.initial_bending_energy + 1e-8 * total_scale * total_scale,
                "case {case}: bending energy grew from {} to {}",
                receipt.initial_bending_energy,
                receipt.final_bending_energy
            );
        }
    });
}

#[test]
fn permutation_bitwise_invariance_and_so3_equivariance() {
    let gate = CancelGate::new();
    let bearings = [
        BearingReference::at_centroid(0, Point3::new(0.4, 0.5, 0.9)),
        BearingReference::at_centroid(1, Point3::new(-0.5, 0.4, 0.9)),
        BearingReference::at_centroid(2, Point3::new(-0.4, -0.5, 0.9)),
        BearingReference::at_centroid(3, Point3::new(0.5, -0.4, 0.9)),
    ];
    let base_contacts = [
        SupportContact {
            bearing: 0,
            point_m: Point3::new(1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.45,
            impulse_ns: Vec3::new(4.0, -2.0, 60.0),
        },
        SupportContact {
            bearing: 1,
            point_m: Point3::new(-1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.45,
            impulse_ns: VEC3_ZERO,
        },
        SupportContact {
            bearing: 2,
            point_m: Point3::new(-1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.45,
            impulse_ns: Vec3::new(2.0, 3.0, 40.0),
        },
        SupportContact {
            bearing: 3,
            point_m: Point3::new(1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.45,
            impulse_ns: VEC3_ZERO,
        },
    ];

    let cfg = SupportBalanceConfig::default();
    let mut ws1 = SupportBalanceWorkspace::new();
    let mut ws2 = SupportBalanceWorkspace::new();

    with_cx(&gate, |cx| {
        let r_base =
            balance_supports(&base_contacts, &bearings, &cfg, &mut ws1, cx).expect("base");
        let base_out = ws1.balanced_impulses_ns().to_vec();

        // Permute contact order and bearing order: outputs must be BITWISE IDENTICAL.
        let perm = [2usize, 0, 3, 1];
        let perm_contacts: Vec<SupportContact> = perm.iter().map(|&i| base_contacts[i]).collect();
        let perm_bearings = [bearings[3], bearings[1], bearings[0], bearings[2]];
        let r_perm =
            balance_supports(&perm_contacts, &perm_bearings, &cfg, &mut ws2, cx).expect("perm");
        assert_eq!(r_base, r_perm);
        for (slot, &orig_idx) in perm.iter().enumerate() {
            let a = ws2.balanced_impulses_ns()[slot];
            let b = base_out[orig_idx];
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.z.to_bits(), b.z.to_bits());
        }

        // Global SO(3) rotation equivariance.
        let axis_raw = Vec3::new(0.3, -0.7, 0.65);
        let axis = axis_raw.scale(1.0 / vec_norm(axis_raw));
        let angle = 1.17;
        let rot_bearings: Vec<BearingReference> = bearings
            .iter()
            .map(|b| BearingReference::at_centroid(b.bearing, rotate_point(b.joint_centroid_m, axis, angle)))
            .collect();
        let rot_contacts: Vec<SupportContact> = base_contacts
            .iter()
            .map(|c| SupportContact {
                bearing: c.bearing,
                point_m: rotate_point(c.point_m, axis, angle),
                normal: rotate_axis_angle(c.normal, axis, angle),
                friction_mu: c.friction_mu,
                impulse_ns: rotate_axis_angle(c.impulse_ns, axis, angle),
            })
            .collect();
        let r_rot =
            balance_supports(&rot_contacts, &rot_bearings, &cfg, &mut ws2, cx).expect("rot");
        assert!((r_rot.final_bending_energy - r_base.final_bending_energy).abs() < 1e-9);
        for (i, &f_rot) in ws2.balanced_impulses_ns().iter().enumerate() {
            let expected = rotate_axis_angle(base_out[i], axis, angle);
            assert!(
                vec_norm(vec_sub(f_rot, expected)) < 1e-10,
                "SO(3) equivariance drifted on contact {i}: got {f_rot:?} vs {expected:?}"
            );
        }
    });
}

#[test]
fn zero_warm_step_allocations_cancellation_and_hostile_refusals() {
    let gate = CancelGate::new();
    let bearings = [
        BearingReference::at_centroid(0, Point3::new(0.5, 0.5, 1.0)),
        BearingReference::at_centroid(1, Point3::new(-0.5, 0.5, 1.0)),
        BearingReference::at_centroid(2, Point3::new(-0.5, -0.5, 1.0)),
        BearingReference::at_centroid(3, Point3::new(0.5, -0.5, 1.0)),
    ];
    let contacts = [
        SupportContact {
            bearing: 0,
            point_m: Point3::new(1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: Vec3::new(0.0, 0.0, 50.0),
        },
        SupportContact {
            bearing: 1,
            point_m: Point3::new(-1.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: VEC3_ZERO,
        },
        SupportContact {
            bearing: 2,
            point_m: Point3::new(-1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: Vec3::new(0.0, 0.0, 50.0),
        },
        SupportContact {
            bearing: 3,
            point_m: Point3::new(1.0, -1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            friction_mu: 0.5,
            impulse_ns: VEC3_ZERO,
        },
    ];

    let cfg = SupportBalanceConfig::default();
    let mut ws = SupportBalanceWorkspace::new();
    ws.reserve(contacts.len(), bearings.len());

    with_cx(&gate, |cx| {
        // Warm-up call + 10 timed zero-allocation calls.
        let r0 = balance_supports(&contacts, &bearings, &cfg, &mut ws, cx).expect("warm-up");
        let snapshot = ws.balanced_impulses_ns().to_vec();

        let (last_r, allocs) = count_allocs(|| {
            let mut rec = r0;
            for _ in 0..10 {
                rec = balance_supports(&contacts, &bearings, &cfg, &mut ws, cx)
                    .expect("warm call");
            }
            rec
        });
        assert_eq!(
            allocs, 0,
            "SupportBalanceWorkspace must perform 0 heap allocations on warm calls"
        );
        assert_eq!(r0, last_r);
        assert_eq!(ws.balanced_impulses_ns(), snapshot.as_slice());

        // Hostile refusals: negative friction, zero normal, missing bearing, budget cap.
        let mut bad_mu = contacts;
        bad_mu[0].friction_mu = -0.1;
        assert!(matches!(
            balance_supports(&bad_mu, &bearings, &cfg, &mut ws, cx),
            Err(SupportBalanceError::InvalidInput { what: "friction_mu", .. })
        ));

        let mut bad_n = contacts;
        bad_n[1].normal = VEC3_ZERO;
        assert!(matches!(
            balance_supports(&bad_n, &bearings, &cfg, &mut ws, cx),
            Err(SupportBalanceError::InvalidInput { what: "normal", .. })
        ));

        assert!(matches!(
            balance_supports(&contacts, &bearings[..3], &cfg, &mut ws, cx),
            Err(SupportBalanceError::InvalidInput { what: "bearing", .. })
        ));

        let tight = SupportBalanceConfig {
            max_contacts: 2,
            ..cfg
        };
        assert!(matches!(
            balance_supports(&contacts, &bearings, &tight, &mut ws, cx),
            Err(SupportBalanceError::BudgetExceeded { what: "contacts", .. })
        ));
    });

    // Pre-cancelled context refuses without modifying previously stored output.
    let saved = ws.balanced_impulses_ns().to_vec();
    gate.request();
    with_cx(&gate, |cancelled_cx| {
        let err = balance_supports(&contacts, &bearings, &cfg, &mut ws, cancelled_cx)
            .expect_err("cancelled must refuse");
        assert_eq!(err, SupportBalanceError::Cancelled);
        assert_eq!(ws.balanced_impulses_ns(), saved.as_slice());
    });
}
