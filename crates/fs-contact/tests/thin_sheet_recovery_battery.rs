//! Gauntlet G0–G5 verification battery for post-step leaf-center thin-sheet
//! anti-tunneling sweep, multi-pass concave-corner recovery, and moving-panel
//! static-obstruction casting (`frankensim-physika-uplift-root-0vyf4.5`).
//!
//! Includes a thread-local counting `GlobalAlloc` proving `0` heap allocations
//! on warm substeps.
//!
//! Temporarily cfg-gated while MaroonMarsh gate g47 completes before wiring
//! `fs-rep-mesh` into `crates/fs-contact/Cargo.toml` and `pub mod thin_sheet_recovery`
//! in `crates/fs-contact/src/lib.rs`.

#[cfg(any())]
mod pending_g47_wire {

use core::f64::consts::PI;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_contact::multiccd::{ConvexCollider, PosedConvexCollider};
use fs_contact::thin_sheet_recovery::{
    MovingThinPanel, StaticObstacle, StaticThinSheet, ThinSheetBodyLeaf, ThinSheetBodyMotion,
    ThinSheetRecoveryConfig, ThinSheetRecoveryError, ThinSheetRecoveryWorkspace, is_thin_collider,
    recover_thin_sheet_crossings,
};
use fs_evidence::NumericalKind;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::Point3;
use fs_math::det::{sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_query::gjk_epa::ConvexGeom;
use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_rep_mesh::{DegeneratePolicy, DualWindingMeshBvh, SahBuildBudget, Soup};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn count_alloc() {
    if TRACK_ALLOCS.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: test-only counting wrapper forwarding every allocation unchanged to `System`.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_alloc();
        // SAFETY: forwarding caller's valid layout to System allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_alloc();
        // SAFETY: forwarding caller's valid layout to System allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: pointer and layout originated from System allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_alloc();
        // SAFETY: forwarding caller's valid allocation and new_size to System allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    (out, count)
}

const IDENTITY_ROT: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    with_gate_cx(&gate, f)
}

fn with_gate_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0x0505_2026_1218,
                kernel_id: 5,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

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
}

fn build_flat_sheet(half_x: f64, half_y: f64, z: f64, nx: usize, ny: usize) -> Soup {
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut triangles = Vec::with_capacity(nx * ny * 2);
    for iy in 0..=ny {
        let v = (iy as f64) / (ny as f64);
        let y = -half_y + 2.0 * half_y * v;
        for ix in 0..=nx {
            let u = (ix as f64) / (nx as f64);
            let x = -half_x + 2.0 * half_x * u;
            positions.push(Point3::new(x, y, z));
        }
    }
    let stride = (nx + 1) as u32;
    for iy in 0..ny as u32 {
        for ix in 0..nx as u32 {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = (iy + 1) * stride + ix;
            let v11 = v01 + 1;
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);
        }
    }
    Soup {
        positions,
        triangles,
    }
}

/// Build a zero-thickness triangulated V-valley surface `z(x, y) = slope * |x|`.
/// For a 60-degree interior trough, pass `slope = tan(60 deg) = sqrt(3)`.
fn build_v_valley(half_x: f64, half_y: f64, slope: f64, nx_half: usize, ny: usize) -> Soup {
    let nx = 2 * nx_half;
    let mut positions = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut triangles = Vec::with_capacity(nx * ny * 2);
    for iy in 0..=ny {
        let v = (iy as f64) / (ny as f64);
        let y = -half_y + 2.0 * half_y * v;
        for ix in 0..=nx {
            let u = (ix as f64) / (nx as f64);
            let x = -half_x + 2.0 * half_x * u;
            let z = slope * x.abs();
            positions.push(Point3::new(x, y, z));
        }
    }
    let stride = (nx + 1) as u32;
    for iy in 0..ny as u32 {
        for ix in 0..nx as u32 {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = (iy + 1) * stride + ix;
            let v11 = v01 + 1;
            triangles.push([v00, v10, v11]);
            triangles.push([v00, v11, v01]);
        }
    }
    Soup {
        positions,
        triangles,
    }
}

/// Build a zero-thickness vertical gate sheet in the local YZ plane (`x = 0`).
fn build_yz_panel_sheet(half_y: f64, half_z: f64) -> Soup {
    let positions = vec![
        Point3::new(0.0, -half_y, -half_z),
        Point3::new(0.0, half_y, -half_z),
        Point3::new(0.0, half_y, half_z),
        Point3::new(0.0, -half_y, half_z),
    ];
    let triangles = vec![[0, 1, 2], [0, 2, 3]];
    Soup {
        positions,
        triangles,
    }
}

fn flip_soup_winding(soup: &Soup) -> Soup {
    Soup {
        positions: soup.positions.clone(),
        triangles: soup.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect(),
    }
}

fn rodrigues_rot3(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let inv = 1.0 / det_sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
    let [x, y, z] = [axis[0] * inv, axis[1] * inv, axis[2] * inv];
    let (s, c) = det_sin_cos(angle);
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn rotate_soup(soup: &Soup, rot: [[f64; 3]; 3]) -> Soup {
    Soup {
        positions: soup
            .positions
            .iter()
            .map(|p| {
                let r = mat3_vec(rot, [p.x, p.y, p.z]);
                Point3::new(r[0], r[1], r[2])
            })
            .collect(),
        triangles: soup.triangles.clone(),
    }
}

#[test]
fn g0_g1_thin_predicate_free_fall_analytic_oracle_and_60deg_concave_trough() {
    // 1. Explicit `is_thin_collider` predicate: meshes always qualify; thick blocks don't.
    assert!(is_thin_collider(true, 1.0, 0.0, 0.05, 0.2));
    assert!(is_thin_collider(false, 0.008, 0.001, 0.05, 0.2)); // 0.007 <= 0.01
    assert!(!is_thin_collider(false, 0.25, 0.001, 0.05, 0.2)); // 0.249 > 0.01

    // 2. Analytic free-falling sphere onto thin sheet `z = 0` with huge substep.
    let floor_soup = build_flat_sheet(10.0, 10.0, 0.0, 4, 4);
    let floor_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &floor_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("floor bvh")
    });
    let sheet = StaticThinSheet::new(1, &floor_bvh).expect("static sheet");

    let r = 0.15_f64;
    let margin = 0.01_f64;
    let mass = 2.5_f64;
    let g = [0.0, 0.0, -9.81];
    let mut motions = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.2, -0.3, 0.40],
        rot_start: IDENTITY_ROT,
        com_end_m: [0.5, -0.1, -0.85], // tunneled 0.85 m below z = 0!
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [3.0, -2.0, -18.0],
        angular_velocity_rad_s: [1.5, -0.7, 2.2],
        mass_kg: mass,
        is_sleeping: false,
    }];
    let leaves = vec![
        ThinSheetBodyLeaf::from_centered_geom(0, ConvexGeom::Sphere { radius: r }, margin)
            .expect("sphere leaf"),
    ];
    let cfg = ThinSheetRecoveryConfig {
        gravity_world_m_s2: g,
        ..ThinSheetRecoveryConfig::default()
    };
    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(4, 2, 0);

    let receipt = with_cx(|cx| {
        recover_thin_sheet_crossings(&mut motions, &leaves, &[sheet], &[], &[], &cfg, &mut ws, cx)
            .expect("recovery succeeds")
    });

    assert_eq!(receipt.authority, NumericalKind::Estimate);
    assert_eq!(receipt.recoveries, 1);
    assert_eq!(receipt.corner_clamps, 0);
    // Exact tangent plane placement: `z = r + margin = 0.16 m`, x/y untouched!
    assert!((motions[0].com_end_m[2] - (r + margin)).abs() < 1.0e-12);
    assert!((motions[0].com_end_m[0] - 0.5).abs() < 1.0e-12);
    assert!((motions[0].com_end_m[1] - (-0.1)).abs() < 1.0e-12);
    // Closing normal velocity stripped to 0; tangential velocity and spin untouched!
    assert!(motions[0].linear_velocity_m_s[2].abs() < 1.0e-12);
    assert!((motions[0].linear_velocity_m_s[0] - 3.0).abs() < 1.0e-12);
    assert!((motions[0].linear_velocity_m_s[1] - (-2.0)).abs() < 1.0e-12);
    assert_eq!(motions[0].angular_velocity_rad_s, [1.5, -0.7, 2.2]);

    // Exact kinetic & potential energy accounting:
    //   dKE = -0.5 * m * (-18)^2 = -405.0 J
    //   dPE = -m * (-9.81) * (0.16 - (-0.85)) = +2.5 * 9.81 * 1.01 J
    let expected_dke = -0.5 * mass * 18.0 * 18.0;
    let expected_dpe = mass * 9.81 * ((r + margin) - (-0.85));
    assert!(receipt.total_kinetic_delta_j <= 0.0);
    assert!((receipt.total_kinetic_delta_j - expected_dke).abs() < 1.0e-11);
    assert!((receipt.total_potential_delta_j - expected_dpe).abs() < 1.0e-11);

    // 3. Initial resting overlap at `t == 0` (center on sheet, moving tangentially) must NOT trigger.
    let mut resting = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.0, 0.0, 0.0],
        rot_start: IDENTITY_ROT,
        com_end_m: [0.3, 0.0, 0.0],
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [3.0, 0.0, 0.0],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 1.0,
        is_sleeping: false,
    }];
    let rest_rec = with_cx(|cx| {
        recover_thin_sheet_crossings(&mut resting, &leaves, &[sheet], &[], &[], &cfg, &mut ws, cx)
            .expect("resting tangential slide")
    });
    assert_eq!(rest_rec.recoveries, 0);

    // 4. 60-degree concave V-trough (`z = sqrt(3) * |x|`, interior angle = 60 deg):
    //    body shoved straight down past BOTH trough faces must recover cleanly inside BOTH!
    let slope_60 = det_sqrt(3.0);
    let trough_soup = build_v_valley(4.0, 4.0, slope_60, 4, 4);
    let trough_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &trough_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("60-deg trough bvh")
    });
    let trough_sheet = StaticThinSheet::new(2, &trough_bvh).expect("trough sheet");

    let mut trough_motions = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.05, 0.0, 1.20], // cleanly above both walls of the 60-deg V
        rot_start: IDENTITY_ROT,
        com_end_m: [0.02, 0.0, -0.90], // shoved deep below apex!
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [-1.0, 0.5, -12.0],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 1.0,
        is_sleeping: false,
    }];
    let trough_leaves = vec![
        ThinSheetBodyLeaf::from_centered_geom(0, ConvexGeom::Sphere { radius: 0.12 }, 0.005)
            .expect("trough sphere"),
    ];
    let trough_rec = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut trough_motions,
            &trough_leaves,
            &[trough_sheet],
            &[],
            &[],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("60-deg trough recovery")
    });
    assert_eq!(trough_rec.recoveries, 1);

    // Analytic distance from recovered center `(x, z)` to BOTH 60-degree faces:
    //   Right face `z = sqrt(3) * x`, inward normal `n_r = (-sqrt(3)/2, 0, 1/2)`:
    //     h_r = (-sqrt(3)/2) * x + (1/2) * z
    //   Left face `z = -sqrt(3) * x`, inward normal `n_l = (+sqrt(3)/2, 0, 1/2)`:
    //     h_l = (+sqrt(3)/2) * x + (1/2) * z
    //   Both MUST satisfy `h >= r + margin - 1e-6 = 0.125 - 1e-6`!
    let p_rec = trough_motions[0].com_end_m;
    let h_right = -0.5 * slope_60 * p_rec[0] + 0.5 * p_rec[2];
    let h_left = 0.5 * slope_60 * p_rec[0] + 0.5 * p_rec[2];
    let s_req = 0.12 + 0.005;
    assert!(
        h_right >= s_req - 1.0e-6 && h_left >= s_req - 1.0e-6,
        "60-deg concave trough failed clearance: p={p_rec:?}, h_right={h_right:.6}, h_left={h_left:.6}, req={s_req:.6}"
    );
    // And verify the body did NOT explode upward!
    assert!(
        p_rec[2] < 0.60,
        "60-deg trough recovery exploded upward: z={:.4}",
        p_rec[2]
    );
    // And closing velocity along BOTH trough walls is non-negative (`v · n >= -1e-12`)!
    let v_rec = trough_motions[0].linear_velocity_m_s;
    let vn_r = -0.5 * slope_60 * v_rec[0] + 0.5 * v_rec[2];
    let vn_l = 0.5 * slope_60 * v_rec[0] + 0.5 * v_rec[2];
    assert!(vn_r >= -1.0e-11 && vn_l >= -1.0e-11, "v_rec={v_rec:?}, vn_r={vn_r}, vn_l={vn_l}");
    assert!(trough_rec.total_kinetic_delta_j <= 1.0e-12);
}

#[test]
fn g2_1000_high_speed_bodies_on_zero_thickness_v_valley_zero_escapes() {
    let slope = 0.75_f64; // V-valley `z = 0.75 * |x|` (~106 deg interior angle)
    let valley_soup = build_v_valley(12.0, 12.0, slope, 8, 8);
    let valley_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &valley_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("valley bvh")
    });
    let sheet = StaticThinSheet::new(10, &valley_bvh).expect("valley sheet");

    let mut rng = SplitMix64::new(0x1000_B0D1_E500);
    let n_bodies = 1_000usize;
    let dt = 0.04_f64; // coarse substep where 20 m/s moves 0.80 m/step (> 8x radius!)
    let g = [0.0, 0.0, -9.81];

    let mut motions_raw = Vec::with_capacity(n_bodies);
    let mut leaves = Vec::with_capacity(n_bodies);
    let mut radii = Vec::with_capacity(n_bodies);

    for i in 0..n_bodies {
        let x = rng.range(-6.0, 6.0);
        let y = rng.range(-6.0, 6.0);
        let r = rng.range(0.06, 0.12);
        let z_valley = slope * x.abs();
        let z0 = z_valley + rng.range(0.35, 1.40);
        let vx = rng.range(-2.0, 2.0);
        let vy = rng.range(-2.0, 2.0);
        let vz = -20.0; // high-speed 20 m/s drop!
        let rot = rodrigues_rot3(
            [rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)],
            rng.range(0.1, 3.0),
        );
        let geom = match i % 4 {
            0 => ConvexGeom::Sphere { radius: r },
            1 => ConvexGeom::Box {
                half_extents: [r, 0.85 * r, 0.9 * r],
            },
            2 => ConvexGeom::Capsule {
                radius: 0.7 * r,
                half_length: 0.5 * r,
            },
            _ => ConvexGeom::Ellipsoid {
                radii: [r, 0.8 * r, 0.95 * r],
            },
        };
        motions_raw.push(ThinSheetBodyMotion {
            body_idx: i,
            com_start_m: [x, y, z0],
            rot_start: rot,
            com_end_m: [x, y, z0],
            rot_end: rot,
            linear_velocity_m_s: [vx, vy, vz],
            angular_velocity_rad_s: [0.5, -0.3, 0.2],
            mass_kg: 1.5,
            is_sleeping: false,
        });
        leaves.push(ThinSheetBodyLeaf::from_centered_geom(i, geom, 0.002).expect("leaf"));
        radii.push(r);
    }

    // Advance 6 coarse substeps with gravity + simulated SplitImpulse downward shoves.
    let mut motions_no_rec = motions_raw.clone();
    let mut motions_with_rec = motions_raw;
    let cfg = ThinSheetRecoveryConfig {
        gravity_world_m_s2: g,
        ..ThinSheetRecoveryConfig::default()
    };
    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(n_bodies, 2, 0);

    for step in 0..6usize {
        for m in &mut motions_no_rec {
            m.com_start_m = m.com_end_m;
            m.linear_velocity_m_s[2] += g[2] * dt;
            for k in 0..3 {
                m.com_end_m[k] += m.linear_velocity_m_s[k] * dt;
            }
            if step == 2 {
                // Simulated post-solve SplitImpulse shove pushing stacked bodies downward.
                m.com_end_m[2] -= 0.18;
            }
        }
        for m in &mut motions_with_rec {
            m.com_start_m = m.com_end_m;
            m.linear_velocity_m_s[2] += g[2] * dt;
            for k in 0..3 {
                m.com_end_m[k] += m.linear_velocity_m_s[k] * dt;
            }
            if step == 2 {
                m.com_end_m[2] -= 0.18;
            }
        }

        with_cx(|cx| {
            recover_thin_sheet_crossings(
                &mut motions_with_rec,
                &leaves,
                &[sheet],
                &[],
                &[],
                &cfg,
                &mut ws,
                cx,
            )
            .expect("1000-body valley recovery")
        });
    }

    let escapes_no_rec = motions_no_rec
        .iter()
        .filter(|m| m.com_end_m[2] < slope * m.com_end_m[0].abs())
        .count();
    let escapes_with_rec = motions_with_rec
        .iter()
        .filter(|m| m.com_end_m[2] < slope * m.com_end_m[0].abs() - 1.0e-6)
        .count();

    assert!(
        escapes_no_rec > 500,
        "control without recovery should suffer massive tunneling on coarse 20 m/s drop, got {escapes_no_rec}/1000"
    );
    assert_eq!(
        escapes_with_rec, 0,
        "0 of 1000 high-speed bodies may escape below the 0-thickness dual-winding V-valley, got {escapes_with_rec}"
    );
}

#[test]
fn g2_compound_l_shape_outside_com_and_moving_gate_pinch_containment() {
    // 1. Compound L-shape whose COM sits in empty space `(0, 0, 0.3)` while two
    //    arms sit at `[-0.4, 0, -0.2]` and `[+0.4, 0, -0.35]`. Even though the COM
    //    stays strictly above `z = 0`, the lower arm crosses `z = 0`!
    let floor_soup = build_flat_sheet(10.0, 10.0, 0.0, 4, 4);
    let floor_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &floor_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("floor bvh")
    });
    let floor_sheet = StaticThinSheet::new(1, &floor_bvh).expect("floor sheet");

    let mut l_motions = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.0, 0.0, 0.60], // arms at z = +0.40 and +0.25 (both above z = 0)
        rot_start: IDENTITY_ROT,
        com_end_m: [0.0, 0.0, 0.15], // COM STILL above z = 0, but arms at -0.05 and -0.20!
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [0.0, 0.0, -5.0],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 3.0,
        is_sleeping: false,
    }];
    let l_leaves = vec![
        ThinSheetBodyLeaf::new(
            0,
            [-0.4, 0.0, -0.20],
            IDENTITY_ROT,
            ConvexGeom::Box {
                half_extents: [0.1, 0.1, 0.05],
            },
            0.002,
        )
        .expect("arm 1"),
        ThinSheetBodyLeaf::new(
            0,
            [0.4, 0.0, -0.35],
            IDENTITY_ROT,
            ConvexGeom::Box {
                half_extents: [0.1, 0.1, 0.05],
            },
            0.002,
        )
        .expect("arm 2"),
    ];
    let cfg = ThinSheetRecoveryConfig::default();
    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(4, 2, 2);

    let l_rec = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut l_motions,
            &l_leaves,
            &[floor_sheet],
            &[],
            &[],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("compound L-shape recovery")
    });
    assert_eq!(l_rec.recoveries, 1);
    // Lowest arm bottom (`com_z - 0.35 - 0.05 - 0.002`) must now sit cleanly >= 0!
    let arm2_bottom = l_motions[0].com_end_m[2] - 0.35 - 0.05 - 0.002;
    assert!(
        arm2_bottom >= -1.0e-11,
        "compound L-shape lower arm still penetrated floor: bottom={arm2_bottom:.6e}"
    );

    // 2. Moving kinematic thin gate sweeping across a SLEEPING box resting on a static
    //    floor plane, first in open space (smooth wake & push), then pinned against
    //    a static back wall (`x = +0.35`) without pushing through the wall!
    let gate_soup = build_yz_panel_sheet(2.0, 2.0);
    let gate_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &gate_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("gate bvh")
    });

    let panel_open = MovingThinPanel::new(
        77,
        &gate_bvh,
        ColliderPose::from_translation([-0.25, 0.0, 0.5]),
        ColliderPose::from_translation([0.55, 0.0, 0.5]),
        [8.0, 0.0, 0.0],
        [0.0; 3],
        0.1,
    )
    .expect("moving gate");

    // Static floor plane `z = 0` (outward +Z): box sits on floor (`z = 0.10`, half-z = 0.10).
    // Tangential floor slide MUST be ignored so horizontal gate push slides smoothly!
    let floor_obs = StaticObstacle::new(
        1,
        PosedConvexCollider::from_shape(ColliderShape::Plane, ColliderPose::IDENTITY),
    )
    .expect("floor obstacle");

    let box_half = 0.10_f64;
    let mut sleeping_open = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.0, 0.0, box_half],
        rot_start: IDENTITY_ROT,
        com_end_m: [0.0, 0.0, box_half],
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [0.0; 3],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 2.0,
        is_sleeping: true,
    }];
    let box_leaves = vec![
        ThinSheetBodyLeaf::from_centered_geom(
            0,
            ConvexGeom::Box {
                half_extents: [box_half, box_half, box_half],
            },
            0.0,
        )
        .expect("box leaf"),
    ];

    let rec_open = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut sleeping_open,
            &box_leaves,
            &[],
            &[panel_open],
            &[floor_obs],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("gate wake & push")
    });
    assert_eq!(rec_open.recoveries, 1);
    assert_eq!(rec_open.panel_pushes, 1);
    assert_eq!(rec_open.bodies_woken, 1);
    assert_eq!(rec_open.obstacle_clamps, 0);
    assert!(!sleeping_open[0].is_sleeping, "sleeping box must wake up");
    // Box pushed cleanly in front of gate (`x_gate_end + box_half = 0.55 + 0.10 = 0.65`)!
    assert!(
        (sleeping_open[0].com_end_m[0] - (0.55 + box_half)).abs() < 1.0e-11,
        "box x={:.6}, expected {:.6}",
        sleeping_open[0].com_end_m[0],
        0.55 + box_half
    );
    assert!((sleeping_open[0].linear_velocity_m_s[0] - 8.0).abs() < 1.0e-11);

    // Now add a static back wall (`Box` whose inner face lies at `x = +0.35`, i.e., center at `x = 0.85`, half_x = 0.50).
    let back_wall = StaticObstacle::new(
        2,
        PosedConvexCollider::from_shape(
            ColliderShape::Box {
                half_extents: [0.50, 3.0, 3.0],
            },
            ColliderPose::from_translation([0.85, 0.0, 0.5]),
        ),
    )
    .expect("back wall obstacle");

    let mut sleeping_pinched = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.0, 0.0, box_half],
        rot_start: IDENTITY_ROT,
        com_end_m: [0.0, 0.0, box_half],
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [0.0; 3],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 2.0,
        is_sleeping: true,
    }];
    let rec_pinch = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut sleeping_pinched,
            &box_leaves,
            &[],
            &[panel_open],
            &[floor_obs, back_wall],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("gate pinch against back wall")
    });
    assert_eq!(rec_pinch.recoveries, 1);
    assert_eq!(rec_pinch.obstacle_clamps, 1);
    assert!(!sleeping_pinched[0].is_sleeping);
    // Box front face (`com_x + 0.10`) must stop cleanly at static back wall (`x = 0.35`),
    // i.e. `com_x <= 0.25 + 1e-6`, NEVER pushed through the wall!
    let box_front = sleeping_pinched[0].com_end_m[0] + box_half;
    assert!(
        (box_front - 0.35).abs() < 1.0e-6,
        "box must clamp flush against static back wall x=0.35, got front={box_front:.6}"
    );
    assert!(
        sleeping_pinched[0].linear_velocity_m_s[0] <= 1.0e-9,
        "closing velocity into back wall must be stripped, got vx={:.6}",
        sleeping_pinched[0].linear_velocity_m_s[0]
    );

    // 3. Rotating thin paddle (`60 deg` sweep around Z in one substep) catching sleeping sphere.
    let rot_end_60 = rodrigues_rot3([0.0, 0.0, 1.0], PI / 3.0);
    let paddle = MovingThinPanel::new(
        88,
        &gate_bvh,
        ColliderPose {
            position: [0.0; 3],
            rotation: IDENTITY_ROT,
        },
        ColliderPose {
            position: [0.0; 3],
            rotation: rot_end_60,
        },
        [0.0; 3],
        [0.0, 0.0, (PI / 3.0) / 0.1],
        0.1,
    )
    .expect("rotating paddle");
    let mut rot_sleeping = vec![ThinSheetBodyMotion {
        body_idx: 0,
        // Sits at angle +30 deg from +Y (i.e. x = -0.5, y = +0.866) so paddle rotating CCW
        // from X=0 (Y-axis) to +60 deg sweeps straight across it!
        com_start_m: [-0.50, 0.866_025_4, 0.0],
        rot_start: IDENTITY_ROT,
        com_end_m: [-0.50, 0.866_025_4, 0.0],
        rot_end: IDENTITY_ROT,
        linear_velocity_m_s: [0.0; 3],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 1.0,
        is_sleeping: true,
    }];
    let sphere_leaf = vec![
        ThinSheetBodyLeaf::from_centered_geom(0, ConvexGeom::Sphere { radius: 0.08 }, 0.0)
            .expect("sphere leaf"),
    ];
    let rec_rot = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut rot_sleeping,
            &sphere_leaf,
            &[],
            &[paddle],
            &[],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("rotating paddle sweep")
    });
    assert_eq!(rec_rot.recoveries, 1);
    assert_eq!(rec_rot.bodies_woken, 1);
    assert!(!rot_sleeping[0].is_sleeping);
}

#[test]
fn g3_flipped_winding_and_arbitrary_so3_rotation_invariance() {
    let slope = 0.8_f64;
    let valley_front = build_v_valley(6.0, 6.0, slope, 4, 4);
    let valley_back = flip_soup_winding(&valley_front);

    let rot = rodrigues_rot3([0.41, -0.73, 0.55], 1.27);
    let valley_rot = rotate_soup(&valley_front, rot);

    let bvh_front = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &valley_front,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("front")
    });
    let bvh_back = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &valley_back,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("back")
    });
    let bvh_rot = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &valley_rot,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("rot")
    });

    let sheet_front = StaticThinSheet::new(1, &bvh_front).unwrap();
    let sheet_back = StaticThinSheet::new(1, &bvh_back).unwrap();
    let sheet_rot = StaticThinSheet::new(1, &bvh_rot).unwrap();

    let g = [0.0, 0.0, -9.81];
    let mut rng = SplitMix64::new(0x5030_F11B);
    let mut base_motions = Vec::new();
    let mut base_leaves = Vec::new();
    for i in 0..32usize {
        let x = rng.range(-2.5, 2.5);
        let y = rng.range(-2.5, 2.5);
        let z_v = slope * x.abs();
        let body_rot = rodrigues_rot3([0.2, 0.8, -0.5], rng.range(0.1, 2.5));
        base_motions.push(ThinSheetBodyMotion {
            body_idx: i,
            com_start_m: [x, y, z_v + 0.6],
            rot_start: body_rot,
            com_end_m: [x + rng.range(-0.2, 0.2), y + rng.range(-0.2, 0.2), z_v - 0.5],
            rot_end: body_rot,
            linear_velocity_m_s: [rng.range(-2.0, 2.0), rng.range(-2.0, 2.0), -14.0],
            angular_velocity_rad_s: [0.3, -0.4, 0.5],
            mass_kg: 1.2,
            is_sleeping: false,
        });
        base_leaves.push(
            ThinSheetBodyLeaf::from_centered_geom(
                i,
                ConvexGeom::Box {
                    half_extents: [0.09, 0.07, 0.08],
                },
                0.003,
            )
            .unwrap(),
        );
    }

    let mut m_front = base_motions.clone();
    let mut m_back = base_motions.clone();
    let mut m_rot: Vec<ThinSheetBodyMotion> = base_motions
        .iter()
        .map(|m| ThinSheetBodyMotion {
            body_idx: m.body_idx,
            com_start_m: mat3_vec(rot, m.com_start_m),
            rot_start: mat3_mul(rot, m.rot_start),
            com_end_m: mat3_vec(rot, m.com_end_m),
            rot_end: mat3_mul(rot, m.rot_end),
            linear_velocity_m_s: mat3_vec(rot, m.linear_velocity_m_s),
            angular_velocity_rad_s: mat3_vec(rot, m.angular_velocity_rad_s),
            mass_kg: m.mass_kg,
            is_sleeping: m.is_sleeping,
        })
        .collect();

    let cfg = ThinSheetRecoveryConfig {
        gravity_world_m_s2: g,
        ..ThinSheetRecoveryConfig::default()
    };
    let cfg_rot = ThinSheetRecoveryConfig {
        gravity_world_m_s2: mat3_vec(rot, g),
        ..ThinSheetRecoveryConfig::default()
    };

    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(64, 4, 0);
    let r_front = with_cx(|cx| {
        recover_thin_sheet_crossings(&mut m_front, &base_leaves, &[sheet_front], &[], &[], &cfg, &mut ws, cx)
            .unwrap()
    });
    let r_back = with_cx(|cx| {
        recover_thin_sheet_crossings(&mut m_back, &base_leaves, &[sheet_back], &[], &[], &cfg, &mut ws, cx)
            .unwrap()
    });
    let r_rot = with_cx(|cx| {
        recover_thin_sheet_crossings(&mut m_rot, &base_leaves, &[sheet_rot], &[], &[], &cfg_rot, &mut ws, cx)
            .unwrap()
    });

    assert_eq!(r_front.recoveries, 32);
    assert_eq!(r_back.recoveries, 32);
    assert_eq!(r_rot.recoveries, 32);

    // Flipped winding must match front winding to < 1e-11!
    for i in 0..32 {
        for k in 0..3 {
            assert!(
                (m_front[i].com_end_m[k] - m_back[i].com_end_m[k]).abs() < 1.0e-11,
                "winding flip pos drift body {i} axis {k}"
            );
            assert!(
                (m_front[i].linear_velocity_m_s[k] - m_back[i].linear_velocity_m_s[k]).abs()
                    < 1.0e-11,
                "winding flip vel drift body {i} axis {k}"
            );
        }
        // Rotated scene must match `R * p_front` and `R * v_front`!
        let exp_p = mat3_vec(rot, m_front[i].com_end_m);
        let exp_v = mat3_vec(rot, m_front[i].linear_velocity_m_s);
        for k in 0..3 {
            assert!(
                (m_rot[i].com_end_m[k] - exp_p[k]).abs() < 1.0e-10,
                "SO(3) pos drift body {i} axis {k}: {} vs {}",
                m_rot[i].com_end_m[k],
                exp_p[k]
            );
            assert!(
                (m_rot[i].linear_velocity_m_s[k] - exp_v[k]).abs() < 1.0e-10,
                "SO(3) vel drift body {i} axis {k}"
            );
        }
    }
    assert!((r_front.total_kinetic_delta_j - r_rot.total_kinetic_delta_j).abs() < 1.0e-9);
    assert!((r_front.total_potential_delta_j - r_rot.total_potential_delta_j).abs() < 1.0e-9);
}

#[test]
fn g4_g5_zero_warm_allocations_cancellation_rollback_and_bitwise_determinism() {
    let valley_soup = build_v_valley(6.0, 6.0, 1.0, 4, 4);
    let gate_soup = build_yz_panel_sheet(2.0, 2.0);
    let valley_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &valley_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .unwrap()
    });
    let gate_bvh = with_cx(|cx| {
        DualWindingMeshBvh::new(
            &gate_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .unwrap()
    });
    let sheet = StaticThinSheet::new(1, &valley_bvh).unwrap();
    let panel = MovingThinPanel::new(
        2,
        &gate_bvh,
        ColliderPose::from_translation([-0.3, 0.0, 1.0]),
        ColliderPose::from_translation([0.4, 0.0, 1.0]),
        [7.0, 0.0, 0.0],
        [0.0; 3],
        0.1,
    )
    .unwrap();
    let back_wall = StaticObstacle::new(
        3,
        PosedConvexCollider::from_shape(
            ColliderShape::Box {
                half_extents: [0.2, 2.0, 2.0],
            },
            ColliderPose::from_translation([0.55, 0.0, 1.0]),
        ),
    )
    .unwrap();

    let template_motions = vec![
        ThinSheetBodyMotion {
            body_idx: 0,
            com_start_m: [0.5, 0.0, 1.5],
            rot_start: IDENTITY_ROT,
            com_end_m: [0.5, 0.0, -0.4],
            rot_end: IDENTITY_ROT,
            linear_velocity_m_s: [0.0, 0.0, -15.0],
            angular_velocity_rad_s: [0.0; 3],
            mass_kg: 2.0,
            is_sleeping: false,
        },
        ThinSheetBodyMotion {
            body_idx: 1,
            com_start_m: [0.0, 0.0, 1.0],
            rot_start: IDENTITY_ROT,
            com_end_m: [0.0, 0.0, 1.0],
            rot_end: IDENTITY_ROT,
            linear_velocity_m_s: [0.0; 3],
            angular_velocity_rad_s: [0.0; 3],
            mass_kg: 1.5,
            is_sleeping: true,
        },
    ];
    let leaves = vec![
        ThinSheetBodyLeaf::from_centered_geom(0, ConvexGeom::Sphere { radius: 0.1 }, 0.002)
            .unwrap(),
        ThinSheetBodyLeaf::from_centered_geom(
            1,
            ConvexGeom::Box {
                half_extents: [0.1, 0.1, 0.1],
            },
            0.0,
        )
        .unwrap(),
    ];
    let cfg = ThinSheetRecoveryConfig {
        gravity_world_m_s2: [0.0, 0.0, -9.81],
        ..ThinSheetRecoveryConfig::default()
    };

    // 1. Pre-cancelled Cx aborts cleanly leaving `motions` bitwise unmodified!
    let mut cancelled_motions = template_motions.clone();
    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(8, 4, 4);
    let gate = CancelGate::new();
    gate.request();
    with_gate_cx(&gate, |cx| {
        let err = recover_thin_sheet_crossings(
            &mut cancelled_motions,
            &leaves,
            &[sheet],
            &[panel],
            &[back_wall],
            &cfg,
            &mut ws,
            cx,
        )
        .unwrap_err();
        assert_eq!(err, ThinSheetRecoveryError::Cancelled);
    });
    assert_eq!(cancelled_motions, template_motions);

    // 2. Hostile invalid inputs refused atomically.
    let bad_leaf = ThinSheetBodyLeaf {
        body_idx: 99,
        ..leaves[0]
    };
    with_cx(|cx| {
        let err = recover_thin_sheet_crossings(
            &mut cancelled_motions,
            &[bad_leaf],
            &[sheet],
            &[],
            &[],
            &cfg,
            &mut ws,
            cx,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ThinSheetRecoveryError::BodyIndexOutOfRange {
                leaf_index: 0,
                body_idx: 99,
                body_count: 2
            }
        ));
    });

    // 3. Zero warm-step heap allocations + G5 bitwise determinism across runs!
    let mut run_a = template_motions.clone();
    let mut run_b = template_motions;

    // Cold warm-up call.
    let receipt_a = with_cx(|cx| {
        recover_thin_sheet_crossings(
            &mut run_a,
            &leaves,
            &[sheet],
            &[panel],
            &[back_wall],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("cold run succeeds")
    });
    let outcomes_a = ws.outcomes().to_vec();

    // Warm call measured under thread-local counting GlobalAlloc: MUST allocate 0 bytes!
    let (receipt_b, warm_allocs) = with_cx(|cx| {
        measure_allocs(|| {
            recover_thin_sheet_crossings(
                &mut run_b,
                &leaves,
                &[sheet],
                &[panel],
                &[back_wall],
                &cfg,
                &mut ws,
                cx,
            )
            .expect("warm run succeeds")
        })
    });
    assert_eq!(
        warm_allocs, 0,
        "warm thin-sheet recovery step must perform 0 heap allocations, got {warm_allocs}"
    );
    assert_eq!(receipt_a, receipt_b);
    assert_eq!(receipt_a.receipt_digest, receipt_b.receipt_digest);
    assert_eq!(run_a, run_b);
    assert_eq!(outcomes_a.as_slice(), ws.outcomes());
}

} // mod pending_g47_wire
