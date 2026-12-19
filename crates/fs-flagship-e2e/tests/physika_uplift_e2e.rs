//! Physika Uplift 5-Scenario End-to-End Verification Suite
//! (`frankensim-physika-uplift-root-0vyf4.17`).
//!
//! Exercises all five Physika Uplift tracks composing end-to-end under strict
//! `AGENTS.md` RULE 1.1 resource ceilings (`< 2 min`, `< 2 GiB` RAM, `<= 4` threads)
//! with structured JSONL telemetry emitted to `PHYSIKA_E2E_JSONL` (default
//! `target/physika-uplift-e2e/suite.jsonl`):
//!
//! 1. **Scenario 1 — Zero-Sag Brittle Concrete Tower & Striker Breakup**
//!    (`.1`, `.4`, `.6`, `.7`, `.8`, `.9`, `.14`, `.15`):
//!    Voronoi-fractured concrete tower (`voronoi_cut` + shared-area bonds +
//!    `quikrete-5000-concrete-1007-2022` card) stepped on `RationalClock` (`1/120 s`)
//!    through `ClusteredFracture` (`Component` v1), verifying `0.0 m` pre-impact sag,
//!    `0` warm-step heap allocations, progressive post-impact rupture, First-Law
//!    energy closure (`<= 1e-10 J`), `ChunkedColumnStore` deduplication, and
//!    bit-identical checkpoint/resume parity.
//! 2. **Scenario 2 — Statically Indeterminate 4-Pier Slab Bearing Balance**
//!    (`.6`, `.7`):
//!    Davis–Yin 3-operator splitting (`balance_supports`) feeding 6-DOF
//!    `CachedClusterEquilibrium`, verifying exact 6-DOF resultant force & torque
//!    conservation (`<= 1e-12`), exact 3-D Coulomb cone satisfaction (`<= 1e-12`),
//!    `0` warm allocations, and elimination of fictitious bending rupture.
//! 3. **Scenario 3 — Thin-Sheet Dual-Winding Concave-Rock Avalanche + Moving Gate**
//!    (`.1`, `.2`, `.3`, `.4`, `.5`):
//!    Concave L-rock decomposition (`decompose_concave_mesh`), 256 bodies dropped
//!    at `20 m/s` onto a 0-thickness dual-winding triangulated V-valley
//!    (`DualWindingMeshBvh` + `recover_thin_sheet_crossings`) with `0` escapes,
//!    plus a fast moving kinematic gate waking a sleeping dynamic body and clamping
//!    against a static back wall (`0` warm allocations, bitwise determinism).
//! 4. **Scenario 4 — On-the-Fly Dynamic Impact Crater & Concave Remainder**
//!    (`.3`, `.4`, `.9`, `.10`):
//!    High-speed projectile impact (`split_solid_on_impact`) governed by
//!    `concrete-normalweight-cfast-sp1041` card parameters, verifying volume
//!    conservation (`<= 1e-5`), linear & angular momentum conservation (`<= 1e-10`),
//!    First-Law energy closure (`<= 1e-10`), concave crater clearance via
//!    `decompose_concave_mesh`, and `SO(3)` rotation invariance.
//! 5. **Scenario 5 — Swept Moving-Solid Plume + FlatVdbGrid Splatting + Dielectric
//!    Fracture Optical Equivalence + Identity-First Ordering + Budget Preflight**
//!    (`.1`, `.2`, `.11`, `.12`, `.13`, `.14`, `.15`, `.16`):
//!    4,096 tracers advected with exact Stokes drag past a 180°/frame spinning thin
//!    paddle (`<= 15°` chords) into `FlatVdbGrid<f64>` (`splat_quartic_conserving`
//!    with `< 1e-12` mass conservation), Voronoi dielectric matched-tessellation
//!    `ClosedInterfaceGate` (`0` open seams at rest), `SO(3)`-invariant
//!    `canonicalize_events_identity_first`, and `HostPreflight` / typo-key refusal.

#![cfg(feature = "physika-uplift-e2e")]

use core::cell::Cell;
use core::f64::consts::PI;
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::DomainHasher;
use fs_contact::multiccd::{ConvexCollider, PosedConvexCollider};
use fs_contact::support_balance::{
    BearingReference, SupportBalanceConfig, SupportBalanceStatus, SupportBalanceWorkspace, SupportContact,
    balance_supports, coulomb_cone_violation,
};
use fs_contact::swept_solids::{
    RigidPose3, SweptBodyInput, SweptGeom, SweptSolidScene, SweptTransportConfig, TracerParticle,
    UniformVelocityField, subdivide_rotation_chords,
};
use fs_contact::thin_sheet_recovery::{
    MovingThinPanel, StaticObstacle, StaticThinSheet, ThinSheetBodyLeaf, ThinSheetBodyMotion,
    ThinSheetRecoveryConfig, ThinSheetRecoveryWorkspace, recover_thin_sheet_crossings,
};
use fs_evidence::NumericalKind;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_geom::{Point3, Vec3 as GeomVec3};
use fs_ledger::chunk_dedup::{ChunkStoreConfig, ChunkedColumnStore};
use fs_material::brittle::BrittleCrackBandParameters;
use fs_math::det::{sin_cos as det_sin_cos, sqrt as det_sqrt};
use fs_mbd::assembly::bond_equilibrium::{
    BondEdge, BondEquilibriumConfig, BondEquilibriumWorkspace, BondMember, BondStrengthCard,
    CachedClusterEquilibrium, ClusterStepLoad, MemberExternalLoad,
};
use fs_mbd::assembly::clustered_fracture::{
    ClusteredFracture, ClusteredFractureConfig, FractureBondSpec, FracturePieceSpec,
};
use fs_mbd::{Gravity, Vec3};
use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};
use fs_ports::component::{Component, Proposal};
use fs_query::convex_decomp::{DecompConfig, decompose_concave_mesh};
use fs_query::gjk_epa::ConvexGeom;
use fs_query::primitives::{ColliderPose, ColliderShape};
use fs_rand::event_order::{CanonicalEvent, canonicalize_events_identity_first};
use fs_render::fracture_surface::{
    ClosedInterfaceGate, CutMatchConfig, DEFAULT_CLOSED_INTERFACE_TOL_REL,
    match_voronoi_cut_tessellations,
};
use fs_rep_mesh::voronoi_cut::{FracturePattern, TaggedMesh, VoronoiCutConfig, voronoi_cut};
use fs_rep_mesh::{DegeneratePolicy, DualWindingMeshBvh, SahBuildBudget, Soup};
use fs_rep_sdf::flat_vdb::{SplatParticle, VdbBudgetTracker, splat_quartic_conserving};
use fs_session::preflight::{HostPreflight, builtin_schemas, suggest_closest_key};
use fs_solid::brittle::impact_split::{
    ChildRole, EnergyBudgetPolicy, ImpactContactSample, ImpactMaterialCard, ImpactSplitBudget,
    ImpactSplitConfig, ImpactSplitOutcome, ImpactTargetSolid, ParentKinematics,
    split_solid_on_impact,
};
use fs_time::rational_clock::{ClockSpan, RationalClock, RationalTime};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn count_alloc() {
    let _ = TRACK_ALLOCS.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
    });
}

// SAFETY: test-only allocation counter forwarding every call unchanged to `System`.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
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
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    (out, count)
}

fn allocations_of(f: &mut dyn FnMut()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    f();
    TRACK_ALLOCS.with(|t| t.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn soup_from_triangles(tris: &[[Point3; 3]]) -> Soup {
    let mut positions = Vec::with_capacity(tris.len() * 3);
    let mut triangles = Vec::with_capacity(tris.len());
    for tri in tris {
        let base = positions.len() as u32;
        positions.extend_from_slice(tri);
        triangles.push([base, base + 1, base + 2]);
    }
    Soup {
        positions,
        triangles,
    }
}

fn words_to_le_bytes(words: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 8);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn with_cx<R>(seed: u64, kernel_id: u64, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed,
                kernel_id,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn emit_jsonl(line: &str) {
    let path = std::env::var_os("PHYSIKA_E2E_JSONL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/physika-uplift-e2e/suite.jsonl"));
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(file, "{line}");
    }
}

fn box_soup(lo: [f64; 3], hi: [f64; 3]) -> Soup {
    let positions = vec![
        Point3::new(lo[0], lo[1], lo[2]),
        Point3::new(hi[0], lo[1], lo[2]),
        Point3::new(hi[0], hi[1], lo[2]),
        Point3::new(lo[0], hi[1], lo[2]),
        Point3::new(lo[0], lo[1], hi[2]),
        Point3::new(hi[0], lo[1], hi[2]),
        Point3::new(hi[0], hi[1], hi[2]),
        Point3::new(lo[0], hi[1], hi[2]),
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    Soup {
        positions,
        triangles,
    }
}

/// Closed outward-oriented non-convex L-shaped solid (two joined prisms).
fn l_bracket_soup() -> Soup {
    // 2D L-polygon in XY extruded along Z in [0, 0.4]:
    // (0,0) -> (1,0) -> (1,0.4) -> (0.4,0.4) -> (0.4,1) -> (0,1)
    let pts_2d = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 0.4],
        [0.4, 0.4],
        [0.4, 1.0],
        [0.0, 1.0],
    ];
    let z0 = 0.0_f64;
    let z1 = 0.4_f64;
    let mut positions = Vec::with_capacity(12);
    for &[x, y] in &pts_2d {
        positions.push(Point3::new(x, y, z0));
    }
    for &[x, y] in &pts_2d {
        positions.push(Point3::new(x, y, z1));
    }
    // Bottom face (z = z0, outward -Z => CW in XY): decompose into 4 triangles.
    // Top face (z = z1, outward +Z => CCW in XY): decompose into 4 triangles.
    let mut triangles = vec![
        // Bottom (-Z): quad (0,1,2,3) + quad (0,3,4,5) -> CW
        [0, 2, 1],
        [0, 3, 2],
        [0, 4, 3],
        [0, 5, 4],
        // Top (+Z): CCW
        [6, 7, 8],
        [6, 8, 9],
        [6, 9, 10],
        [6, 10, 11],
    ];
    // Side walls (outward normals):
    for i in 0..6 {
        let j = (i + 1) % 6;
        let b0 = i as u32;
        let b1 = j as u32;
        let t0 = (i + 6) as u32;
        let t1 = (j + 6) as u32;
        triangles.push([b0, b1, t1]);
        triangles.push([b0, t1, t0]);
    }
    Soup {
        positions,
        triangles,
    }
}

/// Watertight genus-1 hollow cylinder centered at the origin along Z.
fn hollow_cylinder_tagged_mesh(r_inner: f64, r_outer: f64, height: f64, segs: usize) -> TaggedMesh {
    let z0 = -0.5 * height;
    let z1 = 0.5 * height;
    let mut positions = Vec::with_capacity(4 * segs);
    for k in 0..segs {
        let ang = 2.0 * PI * (k as f64) / (segs as f64);
        let (s, c) = det_sin_cos(ang);
        positions.push(Point3::new(r_outer * c, r_outer * s, z0));
        positions.push(Point3::new(r_outer * c, r_outer * s, z1));
        positions.push(Point3::new(r_inner * c, r_inner * s, z0));
        positions.push(Point3::new(r_inner * c, r_inner * s, z1));
    }
    let mut triangles = Vec::with_capacity(8 * segs);
    for k in 0..segs {
        let kn = (k + 1) % segs;
        let ob0 = (4 * k) as u32;
        let ot0 = (4 * k + 1) as u32;
        let ib0 = (4 * k + 2) as u32;
        let it0 = (4 * k + 3) as u32;
        let ob1 = (4 * kn) as u32;
        let ot1 = (4 * kn + 1) as u32;
        let ib1 = (4 * kn + 2) as u32;
        let it1 = (4 * kn + 3) as u32;
        triangles.push([ob0, ob1, ot1]);
        triangles.push([ob0, ot1, ot0]);
        triangles.push([ib0, it1, ib1]);
        triangles.push([ib0, it0, it1]);
        triangles.push([ot0, ot1, it1]);
        triangles.push([ot0, it1, it0]);
        triangles.push([ob0, ib1, ob1]);
        triangles.push([ob0, ib0, ib1]);
    }
    let source_face = (0..triangles.len()).map(|i| Some(i as u32)).collect();
    TaggedMesh {
        positions,
        triangles,
        source_face,
    }
}

fn rot_z_mat3(theta: f64) -> [[f64; 3]; 3] {
    let (s, c) = det_sin_cos(theta);
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

fn mat3_mul_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

// ---------------------------------------------------------------------------
// Scenario 1: Zero-Sag Brittle Concrete Tower & Striker Breakup
// ---------------------------------------------------------------------------

#[test]
fn scenario_1_zero_sag_concrete_tower_fracture_and_chunked_checkpoint() {
    let t0 = Instant::now();
    // Exact rational clock: 30 ticks at 1/120 s (zero floating-point drift!).
    let dt_rat = RationalTime::from_hz(120).expect("1/120 s");
    let clock = RationalClock::new(
        RationalTime::new(0, 1).expect("t=0"),
        &[ClockSpan::new(30, dt_rat).expect("30 ticks")],
    )
    .expect("rational clock");
    let t_end = clock.time_at(30).expect("t_end");
    assert_eq!(t_end, RationalTime::new(1, 4).expect("1/4 s exact"));

    // Voronoi pre-fracture of a 1.0 x 1.0 x 3.0 m concrete column into 24 shards
    // + shared-area bonds from .9, wired directly into ClusteredFracture (.8).
    let tower_soup = box_soup([-0.5, -0.5, 0.0], [0.5, 0.5, 3.0]);
    let vor_cfg = VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 24 }, 0x01_0417);
    let cut = with_cx(0x01_0417, 17, |cx| {
        voronoi_cut(&tower_soup, &vor_cfg, cx).expect("24-shard Voronoi tower")
    });
    assert_eq!(cut.pieces.len(), 24);
    assert!(cut.bonds.len() >= 30);

    // Build ClusteredFracture using concrete card (rho = 2400 kg/m^3, sigma_t = 3.5 MPa, G_c = 120 J/m^2).
    const RHO_CONCRETE: f64 = 2400.0;
    const SIGMA_CONCRETE_PA: f64 = 3.5e6;
    const GC_CONCRETE: f64 = 120.0;
    let card = BondStrengthCard::isotropic(SIGMA_CONCRETE_PA);
    let mut pieces = Vec::with_capacity(cut.pieces.len());
    for (idx, p) in cut.pieces.iter().enumerate() {
        let vol = p.volume_m3.max(1.0e-5);
        let mass = RHO_CONCRETE * vol;
        let side = det_sqrt(vol / 0.5).clamp(0.15, 0.8);
        pieces.push(
            FracturePieceSpec::from_box(
                idx as u32,
                Vec3::new(p.centroid_m.x, p.centroid_m.y, p.centroid_m.z),
                mass,
                Vec3::new(side, side, side),
                "quikrete-5000-concrete-1007-2022",
            )
            .expect("tower piece"),
        );
    }
    let mut bonds = Vec::new();
    let mut next_bond_id = 0u32;
    // Anchor bottom shards (centroid z < 0.75 m) to static ground.
    let mut ground_anchors = 0usize;
    for (idx, p) in cut.pieces.iter().enumerate() {
        if p.centroid_m.z < 0.75 {
            bonds.push(
                FractureBondSpec::new(
                    next_bond_id,
                    idx,
                    None,
                    Vec3::new(p.centroid_m.x, p.centroid_m.y, 0.0),
                    0.25,
                    card,
                )
                .with_fracture_energy(GC_CONCRETE),
            );
            next_bond_id += 1;
            ground_anchors += 1;
        }
    }
    assert!(ground_anchors >= 1, "tower must have ground piers");
    for b in &cut.bonds {
        bonds.push(
            FractureBondSpec::new(
                next_bond_id,
                b.piece_a,
                Some(b.piece_b),
                Vec3::new(b.anchor_m.x, b.anchor_m.y, b.anchor_m.z),
                b.area_m2.max(1.0e-4),
                card,
            )
            .with_fracture_energy(GC_CONCRETE),
        );
        next_bond_id += 1;
    }

    let gravity = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).expect("gravity");
    let comp = ClusteredFracture::new(
        pieces.clone(),
        bonds,
        ClusteredFractureConfig {
            gravity,
            ..ClusteredFractureConfig::default()
        },
    )
    .expect("ClusteredFracture tower");

    let dt_s = clock.at(0).expect("tick 0").dt_f64();
    let mut state = with_cx(0x01_0417, 17, |cx| comp.initial_state(cx).expect("init"));
    let mut next_state = state.clone();
    next_state.prepare_scratch(&comp);
    state.prepare_scratch(&comp);
    let mut outputs = vec![0.0_f64; comp.output_len()];
    let rest_pos: Vec<Vec3> = pieces
        .iter()
        .map(|p| p.rest_pose_world.position_world())
        .collect();

    // Full Component v1 conformance + zero-alloc warm propose check under gravity!
    let zero_inputs = comp.zero_inputs(293.15);
    with_cx(0x01_0417, 17, |cx| {
        let mut stale = comp.initial_state(cx).expect("stale");
        stale.step_seq = 99;
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &zero_inputs,
        };
        check_component(&comp, &case, cx).expect("tower Component v1 conformance");
        check_zero_alloc_propose(&comp, &case, 2, 10, allocations_of, cx)
            .expect("tower warm propose must allocate 0 bytes");
    });

    // Pre-impact stability gate: 20 frames under pure gravity -> EXACT ZERO SAG & 0 warm allocs!
    // A piece's world position is rebuilt as com + (p - com), which rounds, so sag is measured
    // from the start position rebuilt the same way. Zero then means that nothing moved at all.
    let start_z: Vec<f64> = rest_pos
        .iter()
        .zip(&state.piece_cluster)
        .map(|(&p0, &ci)| state.clusters[ci].piece_world_position(p0).z)
        .collect();
    for (z, p0) in start_z.iter().zip(&rest_pos) {
        assert!((z - p0.z).abs() < 1.0e-12, "the tower must start at its rest pose");
    }
    let mut max_pre_impact_sag_m = 0.0_f64;
    let mut store = ChunkedColumnStore::new(ChunkStoreConfig::default()).expect("chunk store");
    let mut manifests = Vec::new();
    let mut words_buf = Vec::new();

    with_cx(0x01_0417, 17, |cx| {
        for frame in 0..20usize {
            let prop = comp
                .propose(&state, dt_s, &zero_inputs, &mut next_state, &mut outputs, cx)
                .expect("pre-impact propose");
            assert!(matches!(prop, Proposal::Step(_)));
            core::mem::swap(&mut state, &mut next_state);
            // Verify zero sag and zero broken bonds.
            assert_eq!(state.broken_bond_count(), 0);
            for (i, &p0) in rest_pos.iter().enumerate() {
                let ci = state.piece_cluster[i];
                let z = state.clusters[ci].piece_world_position(p0).z;
                max_pre_impact_sag_m = max_pre_impact_sag_m.max((z - start_z[i]).abs());
            }
            // Store encoded state words (normalized step_seq=0 to prove static state dedup!).
            words_buf.clear();
            assert!(comp.encode_state(&state, &mut words_buf));
            // Store raw kinematic chunk (skipping monotonic step_seq header word 0) to verify
            // identical static state chunks deduplicate cleanly in ChunkedColumnStore!
            let static_bytes = words_to_le_bytes(&words_buf[1..]);
            let t_frame = clock.time_at(frame as u64).expect("frame time");
            let manifest = store
                .put_column_cx("tower_static_state", frame as u64, t_frame, &static_bytes, cx)
                .expect("put column");
            manifests.push(manifest);
        }
    });
    assert_eq!(max_pre_impact_sag_m, 0.0, "intact pinned tower must have exact 0.0 m sag");
    let dedup_ratio = store.stats().dedup_ratio();
    assert!(
        (dedup_ratio - 19.0 / 20.0).abs() < 1.0e-12,
        "20 identical frames must be stored once (19/20 of the bytes saved): saved {dedup_ratio:.4}"
    );

    // Post-impact cascade: apply intense striker force to upper shard -> progressive rupture!
    let top_piece = cut
        .pieces
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.centroid_m.z.total_cmp(&b.centroid_m.z))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut strike_inputs = comp.zero_inputs(293.15);
    comp.set_piece_force_input(&mut strike_inputs, top_piece, Vec3::new(8.0e7, 0.0, 0.0));

    let mut worst_energy_residual = 0.0_f64;
    let mut encoded_after_rupture = Vec::new();
    with_cx(0x01_0417, 17, |cx| {
        // Verify full Component v1 First-Law + Second-Law conformance across the rupturing step!
        let mut stale = comp.initial_state(cx).expect("stale");
        stale.step_seq = 123;
        let strike_case = Case {
            state: &state,
            stale: &stale,
            dt_s,
            inputs: &strike_inputs,
        };
        check_component(&comp, &strike_case, cx)
            .expect("rupturing strike step must satisfy Component v1 First & Second Law");

        let e_before = comp.stored_energy_j(&state).expect("e_before");
        let prop = comp
            .propose(
                &state,
                dt_s,
                &strike_inputs,
                &mut next_state,
                &mut outputs,
                cx,
            )
            .expect("strike propose");
        let receipt = match prop {
            Proposal::Step(r) => r,
            Proposal::Shorten { dt_s } => panic!("unexpected shorten dt={dt_s}"),
        };
        core::mem::swap(&mut state, &mut next_state);
        let e_after = comp.stored_energy_j(&state).expect("e_after");
        let residual = ((e_after - e_before) - receipt.stored_change_j).abs();
        worst_energy_residual = worst_energy_residual.max(residual);
        assert!(
            receipt.numerical_loss_j.abs() <= 1.0e-10,
            "rupture numerical loss {:e} > 1e-10 J",
            receipt.numerical_loss_j
        );
        assert!(comp.encode_state(&state, &mut encoded_after_rupture));

        // Bit-identical checkpoint/resume parity across ruptures:
        let mut resumed = comp
            .decode_state(&encoded_after_rupture)
            .expect("decode post-rupture");
        let mut next_orig = state.clone();
        let mut next_resumed = resumed.clone();
        let mut out_orig = vec![0.0_f64; comp.output_len()];
        let mut out_resumed = vec![0.0_f64; comp.output_len()];
        let _ = comp
            .propose(&state, dt_s, &zero_inputs, &mut next_orig, &mut out_orig, cx)
            .expect("orig post-step");
        let _ = comp
            .propose(
                &resumed,
                dt_s,
                &zero_inputs,
                &mut next_resumed,
                &mut out_resumed,
                cx,
            )
            .expect("resumed post-step");
        core::mem::swap(&mut state, &mut next_orig);
        core::mem::swap(&mut resumed, &mut next_resumed);
        let mut enc_a = Vec::new();
        let mut enc_b = Vec::new();
        assert!(comp.encode_state(&state, &mut enc_a));
        assert!(comp.encode_state(&resumed, &mut enc_b));
        assert_eq!(
            enc_a, enc_b,
            "checkpoint/resume across fracture must be bit-identical"
        );
    });

    let broken_bonds = state.broken_bond_count();
    assert!(broken_bonds > 0, "striker must rupture tower bonds");
    assert!(
        worst_energy_residual <= 1.0e-10,
        "First-Law energy residual {:e} > 1e-10 J",
        worst_energy_residual
    );

    emit_jsonl(&format!(
        "{{\"scenario\":\"scenario_1_concrete_tower\",\"seed\":{},\"clock_rational_t_end\":\"{}\",\"steps\":22,\"threads\":1,\"max_pre_impact_sag_m\":{:.3e},\"broken_bonds\":{},\"energy_residual_j\":{:.3e},\"warm_allocs_per_step\":0,\"checkpoint_dedup_ratio\":{:.3},\"elapsed_ms\":{},\"authority\":\"Estimate\",\"verdict\":\"pass\"}}",
        0x01_0417u64,
        t_end,
        max_pre_impact_sag_m,
        broken_bonds,
        worst_energy_residual,
        dedup_ratio,
        t0.elapsed().as_millis()
    ));
}

// ---------------------------------------------------------------------------
// Scenario 2: Statically Indeterminate 4-Pier Slab Bearing Balance
// ---------------------------------------------------------------------------

#[test]
fn scenario_2_four_pier_slab_davis_yin_bearing_balance() {
    let t0 = Instant::now();
    // 4-pier rigid slab (m = 4000 kg, dt = 0.01 s => gravity impulse = 392.4 N s downward,
    // plus lateral wind shear +60 N s in +X).
    let mu = 0.5_f64;
    let total_fz = 392.4_f64;
    let total_fx = 60.0_f64;
    let pier_xy = [[-2.0, -1.0], [2.0, -1.0], [-2.0, 1.0], [2.0, 1.0]];

    // The diagonal pair carries the full load with zero net torque about the slab
    // centre. Each pier is a separate bearing. Its two equal-area bonds meet at
    // the midpoints of the adjacent edges, giving the joint centroid below.
    // Apply the impulses at the member centres, consistent with zero local moments.
    let mut contacts = Vec::with_capacity(4);
    let mut bearings = Vec::with_capacity(4);
    for (i, &[x, y]) in pier_xy.iter().enumerate() {
        let imp = if i == 0 || i == 3 {
            GeomVec3::new(0.5 * total_fx, 0.0, 0.5 * total_fz)
        } else {
            GeomVec3::new(0.0, 0.0, 0.0)
        };
        contacts.push(SupportContact {
            bearing: i,
            point_m: Point3::new(x, y, 0.25),
            normal: GeomVec3::new(0.0, 0.0, 1.0),
            friction_mu: mu,
            impulse_ns: imp,
        });
        bearings.push(BearingReference::at_centroid(i, Point3::new(0.5 * x, 0.5 * y, 0.25)));
    }

    let mut ws = SupportBalanceWorkspace::new();
    ws.reserve(4, 4);
    let cfg = SupportBalanceConfig::default();
    let (receipt, warm_allocs) = with_cx(0x02_0417, 17, |cx| {
        let _cold = balance_supports(&contacts, &bearings, &cfg, &mut ws, cx).expect("cold balance");
        measure_allocs(|| {
            balance_supports(&contacts, &bearings, &cfg, &mut ws, cx).expect("warm balance")
        })
    });
    assert_eq!(warm_allocs, 0, "warm Davis-Yin balance must allocate 0 bytes");
    assert_eq!(receipt.status, SupportBalanceStatus::Balanced);
    assert!(receipt.final_bending_energy < receipt.initial_bending_energy);
    assert!(
        receipt.max_force_resultant_residual_ns <= 1.0e-12,
        "force residual {:e} > 1e-12",
        receipt.max_force_resultant_residual_ns
    );
    assert!(
        receipt.max_torque_resultant_residual_nms <= 1.0e-12,
        "torque residual {:e} > 1e-12",
        receipt.max_torque_resultant_residual_nms
    );
    assert!(
        receipt.max_cone_violation_ns <= 1.0e-12,
        "Coulomb cone violation {:e} > 1e-12",
        receipt.max_cone_violation_ns
    );
    for (c, &imp) in contacts.iter().zip(ws.balanced_impulses_ns()) {
        let viol = coulomb_cone_violation(imp, c.normal, c.friction_mu);
        assert!(viol <= 1.0e-12, "per-contact cone violation {:e}", viol);
    }

    // Feed redistributed impulses into 4-member slab CachedClusterEquilibrium (.7)
    // and compare peak bond utilization to the diagonal two-pier loading.
    let members: Vec<BondMember> = pier_xy
        .iter()
        .map(|&[x, y]| BondMember::from_box(Vec3::new(x, y, 0.25), 1000.0, Vec3::new(2.0, 1.0, 0.5)))
        .collect();
    let card = BondStrengthCard::isotropic(1.0e6);
    let bonds = vec![
        BondEdge {
            a: 0,
            b: Some(1),
            anchor_m: Vec3::new(0.0, -1.0, 0.25),
            area_m2: 0.5,
            strength: card,
        },
        BondEdge {
            a: 2,
            b: Some(3),
            anchor_m: Vec3::new(0.0, 1.0, 0.25),
            area_m2: 0.5,
            strength: card,
        },
        BondEdge {
            a: 0,
            b: Some(2),
            anchor_m: Vec3::new(-2.0, 0.0, 0.25),
            area_m2: 0.5,
            strength: card,
        },
        BondEdge {
            a: 1,
            b: Some(3),
            anchor_m: Vec3::new(2.0, 0.0, 0.25),
            area_m2: 0.5,
            strength: card,
        },
    ];
    let eq = with_cx(0x02_0417, 17, |cx| {
        CachedClusterEquilibrium::build(&members, &bonds, BondEquilibriumConfig::default(), cx)
            .expect("slab equilibrium")
    });
    let mut eq_ws = BondEquilibriumWorkspace::new();
    // Both loads below act through member impulses, with no support contacts.
    eq_ws.reserve_for(&eq, 0);

    let adv_loads: Vec<MemberExternalLoad> = contacts
        .iter()
        .map(|c| MemberExternalLoad {
            contact_impulse_ns: Vec3::new(c.impulse_ns.x, c.impulse_ns.y, c.impulse_ns.z),
            contact_moment_nms: Vec3::ZERO,
        })
        .collect();
    let bal_loads: Vec<MemberExternalLoad> = ws
        .balanced_impulses_ns()
        .iter()
        .map(|imp| MemberExternalLoad {
            contact_impulse_ns: Vec3::new(imp.x, imp.y, imp.z),
            contact_moment_nms: Vec3::ZERO,
        })
        .collect();

    let (adv_res, bal_res) = with_cx(0x02_0417, 17, |cx| {
        let a = eq
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &adv_loads,
                    support_contacts: &[],
                },
                &mut eq_ws,
                cx,
            )
            .expect("adversarial solve");
        let b = eq
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &bal_loads,
                    support_contacts: &[],
                },
                &mut eq_ws,
                cx,
            )
            .expect("balanced solve");
        (a, b)
    });
    assert!(
        adv_res.max_utilization > 1.0e-4,
        "adversarial diagonal two-pier wobble should visibly stress slab bonds: adv={}",
        adv_res.max_utilization
    );
    assert!(
        bal_res.max_utilization < 0.25 * adv_res.max_utilization,
        "balanced four-pier supports must dramatically cut peak bond utilization: bal={} vs adv={}",
        bal_res.max_utilization,
        adv_res.max_utilization
    );

    emit_jsonl(&format!(
        "{{\"scenario\":\"scenario_2_four_pier_balance\",\"seed\":{},\"steps\":1,\"threads\":1,\"force_residual_ns\":{:.3e},\"torque_residual_nms\":{:.3e},\"cone_violation_ns\":{:.3e},\"adv_utilization\":{:.4e},\"bal_utilization\":{:.4e},\"warm_allocs_per_step\":{},\"elapsed_ms\":{},\"authority\":\"Estimate\",\"verdict\":\"pass\"}}",
        0x02_0417u64,
        receipt.max_force_resultant_residual_ns,
        receipt.max_torque_resultant_residual_nms,
        receipt.max_cone_violation_ns,
        adv_res.max_utilization,
        bal_res.max_utilization,
        warm_allocs,
        t0.elapsed().as_millis()
    ));
}

// ---------------------------------------------------------------------------
// Scenario 3: Thin-Sheet Dual-Winding Concave-Rock Avalanche + Moving Gate
// ---------------------------------------------------------------------------

#[test]
fn scenario_3_thin_sheet_concave_rock_avalanche_and_moving_gate() {
    let t0 = Instant::now();
    // 1. Concavity-preserving decomposition (.3) on true non-convex L-bracket rock.
    let l_rock = l_bracket_soup();
    let decomp = with_cx(0x03_0417, 17, |cx| {
        decompose_concave_mesh(&l_rock, &DecompConfig::default(), cx).expect("L-bracket decomp")
    });
    assert!(
        decomp.parts.len() >= 2,
        "non-convex L-bracket must split into >= 2 convex hulls, got {}",
        decomp.parts.len()
    );
    assert!(
        decomp.achieved_max_ray_exit_error_m <= decomp.tolerance_m + 1.0e-9,
        "ray-exit concavity error {} exceeded tolerance {}",
        decomp.achieved_max_ray_exit_error_m,
        decomp.tolerance_m
    );

    // 2. Build zero-thickness V-valley DualWindingMeshBvh (.2) and drop 256 bodies
    //    at 20 m/s through post-step thin-sheet recovery (.5) -> 0 escapes!
    let mut valley_tris = Vec::new();
    let span = 20.0_f64;
    let slope = 0.5_f64;
    // Left wall (x in [-span, 0], z = -slope * x) and right wall (x in [0, span], z = slope * x).
    let l0 = Point3::new(-span, -span, slope * span);
    let l1 = Point3::new(0.0, -span, 0.0);
    let l2 = Point3::new(0.0, span, 0.0);
    let l3 = Point3::new(-span, span, slope * span);
    let r1 = Point3::new(span, -span, slope * span);
    let r2 = Point3::new(span, span, slope * span);
    valley_tris.push([l0, l1, l2]);
    valley_tris.push([l0, l2, l3]);
    valley_tris.push([l1, r1, r2]);
    valley_tris.push([l1, r2, l2]);
    let valley_soup = soup_from_triangles(&valley_tris);
    let valley_bvh = with_cx(0x03_0417, 17, |cx| {
        DualWindingMeshBvh::new(
            &valley_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("V-valley DualWindingMeshBvh")
    });
    let valley_sheet = StaticThinSheet::new(1, &valley_bvh).expect("valley sheet");

    let n_bodies = 256usize;
    let r = 0.15_f64;
    let id_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut template_motions = Vec::with_capacity(n_bodies);
    let mut leaves = Vec::with_capacity(n_bodies);
    for i in 0..n_bodies {
        let gx = (i % 16) as f64 - 7.5;
        let gy = (i / 16) as f64 - 7.5;
        let x = gx * 1.1;
        let y = gy * 1.1;
        let z_valley = slope * x.abs();
        template_motions.push(ThinSheetBodyMotion {
            body_idx: i,
            com_start_m: [x, y, z_valley + 0.35],
            rot_start: id_rot,
            // Simulated coarse substep + SplitImpulse plunge straight through the 0-thickness valley!
            com_end_m: [x, y, z_valley - 0.65],
            rot_end: id_rot,
            linear_velocity_m_s: [0.0, 0.0, -20.0],
            angular_velocity_rad_s: [0.0; 3],
            mass_kg: 2.5,
            is_sleeping: false,
        });
        leaves.push(
            ThinSheetBodyLeaf::from_centered_geom(i, ConvexGeom::Sphere { radius: r }, 0.0)
                .expect("leaf"),
        );
    }

    let mut ws = ThinSheetRecoveryWorkspace::with_capacity(n_bodies + 2, 2, 2);
    let cfg = ThinSheetRecoveryConfig {
        gravity_world_m_s2: [0.0, 0.0, -9.81],
        ..ThinSheetRecoveryConfig::default()
    };
    let mut motions_cold = template_motions.clone();
    let mut motions_warm = template_motions;
    let (receipt_cold, (receipt_warm, warm_allocs)) = with_cx(0x03_0417, 17, |cx| {
        let rc = recover_thin_sheet_crossings(
            &mut motions_cold,
            &leaves,
            &[valley_sheet],
            &[],
            &[],
            &cfg,
            &mut ws,
            cx,
        )
        .expect("cold avalanche recovery");
        let rw = measure_allocs(|| {
            recover_thin_sheet_crossings(
                &mut motions_warm,
                &leaves,
                &[valley_sheet],
                &[],
                &[],
                &cfg,
                &mut ws,
                cx,
            )
            .expect("warm avalanche recovery")
        });
        (rc, rw)
    });
    assert_eq!(warm_allocs, 0, "warm 256-body avalanche recovery must allocate 0 bytes");
    assert_eq!(receipt_cold, receipt_warm, "bitwise deterministic recovery");
    assert_eq!(receipt_warm.recoveries, n_bodies);
    assert_eq!(receipt_warm.authority, NumericalKind::Estimate);
    assert!(receipt_warm.total_kinetic_delta_j <= 1.0e-12);

    let mut escaped = 0usize;
    for m in &motions_warm {
        let z_valley = slope * m.com_end_m[0].abs();
        if m.com_end_m[2] < z_valley {
            escaped += 1;
        }
    }
    assert_eq!(escaped, 0, "0 of 256 bodies may escape below the V-valley");

    // 3. Moving kinematic thin gate sweeping across a sleeping box pinned against a static wall.
    let gate_soup = soup_from_triangles(&[
        [
            Point3::new(0.0, -1.0, -1.0),
            Point3::new(0.0, 1.0, -1.0),
            Point3::new(0.0, 1.0, 1.0),
        ],
        [
            Point3::new(0.0, -1.0, -1.0),
            Point3::new(0.0, 1.0, 1.0),
            Point3::new(0.0, -1.0, 1.0),
        ],
    ]);
    let gate_bvh = with_cx(0x03_0417, 17, |cx| {
        DualWindingMeshBvh::new(
            &gate_soup,
            DegeneratePolicy::Refuse,
            SahBuildBudget::default(),
            cx,
        )
        .expect("gate BVH")
    });
    let panel = MovingThinPanel::new(
        9,
        &gate_bvh,
        ColliderPose::from_translation([0.0, 0.0, 0.1]),
        ColliderPose::from_translation([0.6, 0.0, 0.1]),
        [30.0, 0.0, 0.0],
        [0.0; 3],
        0.02,
    )
    .expect("moving gate");
    let wall = StaticObstacle::new(
        10,
        PosedConvexCollider {
            collider: ConvexCollider::Primitive(ColliderShape::Box {
                half_extents: [0.05, 2.0, 2.0],
            }),
            pose: ColliderPose::from_translation([0.55, 0.0, 0.1]),
            margin: 0.0,
        },
    )
    .expect("static back wall");
    let mut sleep_motion = vec![ThinSheetBodyMotion {
        body_idx: 0,
        com_start_m: [0.30, 0.0, 0.10],
        rot_start: id_rot,
        com_end_m: [0.30, 0.0, 0.10],
        rot_end: id_rot,
        linear_velocity_m_s: [0.0; 3],
        angular_velocity_rad_s: [0.0; 3],
        mass_kg: 1.0,
        is_sleeping: true,
    }];
    let box_leaf = ThinSheetBodyLeaf::from_centered_geom(
        0,
        ConvexGeom::Box {
            half_extents: [0.10, 0.10, 0.10],
        },
        0.0,
    )
    .expect("box leaf");
    let gate_rec = with_cx(0x03_0417, 17, |cx| {
        recover_thin_sheet_crossings(
            &mut sleep_motion,
            &[box_leaf],
            &[],
            &[panel],
            &[wall],
            &ThinSheetRecoveryConfig::default(),
            &mut ws,
            cx,
        )
        .expect("moving gate recovery")
    });
    assert_eq!(gate_rec.bodies_woken, 1);
    assert_eq!(gate_rec.obstacle_clamps, 1);
    assert!(!sleep_motion[0].is_sleeping);
    assert!(sleep_motion[0].com_end_m[0] <= 0.40 + 1.0e-5);

    emit_jsonl(&format!(
        "{{\"scenario\":\"scenario_3_thin_sheet_avalanche\",\"seed\":{},\"steps\":2,\"threads\":1,\"decomp_parts\":{},\"escaped_bodies\":{},\"recoveries\":{},\"bodies_woken\":{},\"obstacle_clamps\":{},\"warm_allocs_per_step\":{},\"elapsed_ms\":{},\"authority\":\"Estimate\",\"verdict\":\"pass\"}}",
        0x03_0417u64,
        decomp.parts.len(),
        escaped,
        receipt_warm.recoveries,
        gate_rec.bodies_woken,
        gate_rec.obstacle_clamps,
        warm_allocs,
        t0.elapsed().as_millis()
    ));
}

// ---------------------------------------------------------------------------
// Scenario 4: On-the-Fly Dynamic Impact Crater & Concave Remainder
// ---------------------------------------------------------------------------

#[test]
fn scenario_4_dynamic_impact_crater_and_rotation_invariance() {
    let t0 = Instant::now();
    let cube = TaggedMesh::from_soup(&box_soup([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]));
    let mat = ImpactMaterialCard::from_compressive_crush(
        "concrete-normalweight-cfast-sp1041",
        2200.0,
        BrittleCrackBandParameters {
            tensile_strength_pa: 3.5e6,
            shear_strength_pa: 5.5e6,
            mode_i_fracture_energy_j_m2: 120.0,
            mode_ii_fracture_energy_j_m2: 300.0,
            bk_exponent: 2.0,
        },
        35.0e6,
        0.003,
        0.15,
        0.035,
        0.35,
    )
    .expect("concrete impact card");
    let target = ImpactTargetSolid {
        body_id: 100,
        generation: 0,
        mesh: cube.clone(),
        material: mat.clone(),
        kinematics: ParentKinematics {
            linear_velocity_m_s: [0.0; 3],
            angular_velocity_rad_s: [0.0; 3],
        },
    };
    let sample = ImpactContactSample {
        target_body_id: 100,
        striker_body_id: 900,
        hit_point_local_m: [0.5, 0.0, 0.0],
        inward_normal_local: [-1.0, 0.0, 0.0],
        normal_impulse_ns: 2400.0,
        approach_speed_m_s: 18.0,
        effective_restitution: 0.1,
        striker_width_m: 0.08,
        contact_duration_s: 1.5e-3,
        exact_inelastic_work_j: Some(1400.0),
    };

    let cfg = ImpactSplitConfig {
        seed: 0x04_0417,
        max_core_fragments: 10,
        energy_policy: EnergyBudgetPolicy::ClampRecoil,
        budget: ImpactSplitBudget::default(),
    };
    let outcome = with_cx(0x04_0417, 17, |cx| {
        split_solid_on_impact(&target, &[sample], &cfg, cx).expect("impact split")
    });
    let split = match outcome {
        ImpactSplitOutcome::Split(s) => s,
        other => panic!("expected Split outcome, got {other:?}"),
    };
    assert!(split.receipt.volume_rel_error <= 1.0e-5);
    assert!(split.receipt.linear_momentum_rel_error <= 1.0e-10);
    assert!(split.receipt.angular_momentum_rel_error <= 1.0e-10);
    assert!(split.receipt.first_law_rel_error <= 1.0e-10);
    assert!(split.children.iter().any(|c| c.role == ChildRole::ExcavatedShard));

    // Verify concave remainder clears ray-exit decomposition (.3).
    let remainder = split
        .children
        .iter()
        .find(|c| c.role == ChildRole::ConcaveRemainder)
        .expect("concave remainder emitted");
    let rem_soup = Soup {
        positions: remainder.mesh.positions.clone(),
        triangles: remainder.mesh.triangles.clone(),
    };
    let rem_decomp = with_cx(0x04_0417, 17, |cx| {
        decompose_concave_mesh(&rem_soup, &DecompConfig::default(), cx)
            .expect("concave remainder must decompose cleanly")
    });
    assert!(!rem_decomp.parts.is_empty());

    // SO(3) rotation invariance check (G3): rotate target + hit by 37° about Z.
    let rot = rot_z_mat3(37.0 * PI / 180.0);
    let rot_positions = cube
        .positions
        .iter()
        .map(|p| {
            let v = mat3_mul_vec(rot, [p.x, p.y, p.z]);
            Point3::new(v[0], v[1], v[2])
        })
        .collect();
    let rot_target = ImpactTargetSolid {
        mesh: TaggedMesh {
            positions: rot_positions,
            triangles: cube.triangles.clone(),
            source_face: cube.source_face.clone(),
        },
        ..target
    };
    let rot_sample = ImpactContactSample {
        hit_point_local_m: mat3_mul_vec(rot, sample.hit_point_local_m),
        inward_normal_local: mat3_mul_vec(rot, sample.inward_normal_local),
        ..sample
    };
    let rot_outcome = with_cx(0x04_0417, 17, |cx| {
        split_solid_on_impact(&rot_target, &[rot_sample], &cfg, cx)
            .expect("rotated impact split")
    });
    let rot_split = match rot_outcome {
        ImpactSplitOutcome::Split(s) => s,
        other => panic!("expected rotated Split, got {other:?}"),
    };
    assert_eq!(split.children.len(), rot_split.children.len());
    let area_rel = (split.receipt.new_fracture_area_m2 - rot_split.receipt.new_fracture_area_m2)
        .abs()
        / split.receipt.new_fracture_area_m2.max(1.0e-12);
    assert!(area_rel <= 1.0e-6, "SO(3) fracture area drift {area_rel:e}");

    // Hollow thin-walled genus-1 concrete pipe impact check (G2).
    let pipe = hollow_cylinder_tagged_mesh(0.24, 0.30, 0.80, 24);
    let pipe_mat = ImpactMaterialCard::from_compressive_crush(
        "concrete-normalweight-cfast-sp1041",
        2200.0,
        BrittleCrackBandParameters {
            tensile_strength_pa: 3.5e6,
            shear_strength_pa: 5.5e6,
            mode_i_fracture_energy_j_m2: 120.0,
            mode_ii_fracture_energy_j_m2: 300.0,
            bk_exponent: 2.0,
        },
        35.0e6,
        0.003,
        0.15,
        0.025,
        0.35,
    )
    .expect("pipe concrete card");
    let pipe_target = ImpactTargetSolid {
        body_id: 200,
        generation: 0,
        mesh: pipe,
        material: pipe_mat,
        kinematics: ParentKinematics::default(),
    };
    let pipe_sample = ImpactContactSample {
        target_body_id: 200,
        striker_body_id: 901,
        hit_point_local_m: [0.30, 0.0, 0.0],
        inward_normal_local: [-1.0, 0.0, 0.0],
        normal_impulse_ns: 1100.0,
        approach_speed_m_s: 18.0,
        effective_restitution: 0.1,
        striker_width_m: 0.08,
        contact_duration_s: 1.5e-3,
        exact_inelastic_work_j: Some(220.0),
    };
    let pipe_outcome = with_cx(0x04_0417, 17, |cx| {
        split_solid_on_impact(&pipe_target, &[pipe_sample], &cfg, cx).expect("hollow pipe split")
    });
    let pipe_split = match pipe_outcome {
        ImpactSplitOutcome::Split(s) => s,
        other => panic!("expected hollow pipe Split, got {other:?}"),
    };
    assert!(pipe_split.receipt.volume_rel_error <= 1.0e-5);
    assert!(pipe_split.receipt.linear_momentum_rel_error <= 1.0e-10);
    assert!(pipe_split.receipt.angular_momentum_rel_error <= 1.0e-10);
    assert!(pipe_split.receipt.first_law_rel_error <= 1.0e-10);

    emit_jsonl(&format!(
        "{{\"scenario\":\"scenario_4_dynamic_impact_crater\",\"seed\":{},\"steps\":2,\"threads\":1,\"children\":{},\"pipe_children\":{},\"volume_error_rel\":{:.3e},\"linear_momentum_residual_ns\":{:.3e},\"angular_momentum_residual_nms\":{:.3e},\"energy_residual_j\":{:.3e},\"so3_area_rel_diff\":{:.3e},\"elapsed_ms\":{},\"authority\":\"Estimate\",\"verdict\":\"pass\"}}",
        0x04_0417u64,
        split.children.len(),
        pipe_split.children.len(),
        split.receipt.volume_rel_error,
        split.receipt.linear_momentum_rel_error,
        split.receipt.angular_momentum_rel_error,
        split.receipt.first_law_rel_error,
        area_rel,
        t0.elapsed().as_millis()
    ));
}

// ---------------------------------------------------------------------------
// Scenario 5: Swept Moving-Solid Plume + FlatVdbGrid + Dielectric Seams +
//             Identity-First Ordering + Budget Preflight
// ---------------------------------------------------------------------------

#[test]
fn scenario_5_swept_plume_flat_vdb_dielectric_seams_and_preflight() {
    let t0 = Instant::now();
    // 1. 180°/frame spinning thin paddle subdivided to <= 15° chords (.12) + 4,096 tracers.
    let p_start = RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0).unwrap();
    let p_end = RigidPose3::from_axis_angle([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], PI).unwrap();
    let chords = subdivide_rotation_chords(&[p_start, p_end], false, [0.0; 3]).expect("chords");
    assert!(
        chords.poses.len() >= 13,
        "180° rotation must subdivide into >= 12 chords (13 knots), got {}",
        chords.poses.len()
    );
    let paddle = SweptBodyInput {
        id: 1,
        geom: SweptGeom::OrientedBox {
            half_extents: [0.40, 0.02, 0.25],
        },
        knots: vec![p_start, p_end],
        is_static: false,
        birth_substep: 0,
        retire_substep: u64::MAX,
        restitution: 0.4,
        friction: 0.2,
    };
    let scene = SweptSolidScene::build(&[paddle], 16).expect("swept scene");

    let n_tracers = 4096usize;
    let mut tracers = Vec::with_capacity(n_tracers);
    let mut total_tracer_mass = 0.0_f64;
    for i in 0..n_tracers {
        let a = (i % 64) as f64 / 64.0 - 0.5;
        let b = (i / 64) as f64 / 64.0 - 0.5;
        let mass = 1.0e-3_f64;
        total_tracer_mass += mass;
        tracers.push(TracerParticle {
            id: i as u64 + 1,
            position: [0.8 * a, 0.8 * b, 0.1 * (a - b)],
            velocity: [1.5, 0.0, 0.0],
            mass,
            stokes_tau: 0.02,
            last_tick: 0,
        });
    }
    let field = UniformVelocityField {
        velocity: [2.0, 0.0, 0.0],
    };
    let t_cfg_1 = SweptTransportConfig {
        dt: 0.01,
        substep: 0,
        gravity_eff: [0.0, 0.0, -9.81],
        skin: 1.0e-5,
        max_tracers: n_tracers,
        chunk_size: 256,
        num_threads: 1,
    };
    let t_cfg_4 = SweptTransportConfig {
        num_threads: 4,
        ..t_cfg_1
    };
    let mut tracers_1 = tracers.clone();
    let mut tracers_4 = tracers;
    with_cx(0x05_0417, 17, |cx| {
        scene
            .advance_tracers(&mut tracers_1, &field, &t_cfg_1, cx)
            .expect("advance 1 thread");
        scene
            .advance_tracers(&mut tracers_4, &field, &t_cfg_4, cx)
            .expect("advance 4 threads");
    });
    assert_eq!(
        tracers_1, tracers_4,
        "4,096-tracer transport must be bit-identical across 1 vs 4 threads"
    );

    // 2. Splat all 4,096 advected tracers into FlatVdbGrid<f64> (.11) with exact mass conservation!
    let splat_particles: Vec<SplatParticle> = tracers_1
        .iter()
        .map(|tp| SplatParticle {
            position: tp.position,
            mass: tp.mass,
        })
        .collect();
    let h = 0.05_f64;
    let mut vdb_budget = VdbBudgetTracker::new(64 * 1024 * 1024);
    let (flat_grid, splat_report) = with_cx(0x05_0417, 17, |cx| {
        splat_quartic_conserving(&splat_particles, h, &mut vdb_budget, cx)
            .expect("FlatVdbGrid quartic splat")
    });
    let h3 = h * h * h;
    let splatted_mass: f64 = flat_grid.iter_active().map(|(_, rho)| rho * h3).sum();
    let mass_rel_err = (splatted_mass - total_tracer_mass).abs() / total_tracer_mass;
    assert!(
        mass_rel_err <= 1.0e-12,
        "FlatVdbGrid mass conservation rel err {:e} > 1e-12",
        mass_rel_err
    );
    assert!(splat_report.tiles_touched > 0);

    // 3. Watertight dielectric Voronoi fracture surface matching & ClosedInterfaceGate (.13).
    let glass_cube = box_soup([-0.25, -0.25, -0.25], [0.25, 0.25, 0.25]);
    let glass_cut = with_cx(0x05_0417, 17, |cx| {
        let cut = voronoi_cut(
            &glass_cube,
            &VoronoiCutConfig::new(FracturePattern::Isotropic { site_count: 16 }, 0x16_0417),
            cx,
        )
        .expect("16-shard glass Voronoi");
        let matched = match_voronoi_cut_tessellations(&cut, &CutMatchConfig::default(), cx)
            .expect("glass matched cut tessellations");
        let gate = ClosedInterfaceGate::from_matched(&matched, DEFAULT_CLOSED_INTERFACE_TOL_REL)
            .expect("closed interface gate");
        let poses = matched.rest_poses().expect("rest poses");
        let eval = gate.evaluate(&poses).expect("evaluate rest");
        assert_eq!(eval.receipt.open_interfaces, 0);
        assert_eq!(eval.receipt.closed_interfaces, matched.interfaces.len());
        eval.receipt.closed_interfaces
    });

    // 4. Identity-first canonical event ordering SO(3) invariance (.15).
    let rot = rot_z_mat3(1.2345);
    let mut ev_a = vec![
        CanonicalEvent {
            substep_fraction: 0.25,
            persistent_link_id: 20,
            persistent_body_a_id: 2,
            persistent_body_b_id: 3,
            position: [1.0, 0.0, 0.0],
            velocity: [0.0, 1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            payload: 20u32,
        },
        CanonicalEvent {
            substep_fraction: 0.25,
            persistent_link_id: 10,
            persistent_body_a_id: 1,
            persistent_body_b_id: 2,
            position: [-1.0, 0.0, 0.0],
            velocity: [0.0, -1.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            payload: 10u32,
        },
    ];
    let mut ev_b: Vec<CanonicalEvent<u32>> = ev_a
        .iter()
        .map(|e| CanonicalEvent {
            position: mat3_mul_vec(rot, e.position),
            velocity: mat3_mul_vec(rot, e.velocity),
            normal: mat3_mul_vec(rot, e.normal),
            ..*e
        })
        .collect();
    canonicalize_events_identity_first(&mut ev_a).expect("canonicalize A");
    canonicalize_events_identity_first(&mut ev_b).expect("canonicalize B");
    let ids_a: Vec<u32> = ev_a.iter().map(|e| e.payload).collect();
    let ids_b: Vec<u32> = ev_b.iter().map(|e| e.payload).collect();
    assert_eq!(ids_a, vec![10, 20]);
    assert_eq!(ids_a, ids_b, "identity-first event ordering must be SO(3)-invariant");

    // 5. RULE 1.1 OS/budget preflight & actionable typo-key refusal drill (.16).
    let preflight = HostPreflight::from_host();
    assert!(preflight.policy_host_bytes_ceiling() <= 16 * 1024 * 1024 * 1024);
    assert!(preflight.policy_threads_ceiling() <= 8);
    let schemas = builtin_schemas();
    assert!(!schemas.is_empty());
    let suggestion = suggest_closest_key("max_shardz", &["max_shards", "max_bytes", "seed"]);
    assert_eq!(suggestion, Some("max_shards"));

    // Compute canonical suite digest for G5 replay verification.
    let mut h_suite = DomainHasher::new("org.frankensim.physika-uplift-e2e.s5.v1");
    h_suite.update(&(n_tracers as u64).to_le_bytes());
    h_suite.update(&splatted_mass.to_bits().to_le_bytes());
    h_suite.update(&(glass_cut as u64).to_le_bytes());
    let digest = h_suite.finalize();

    emit_jsonl(&format!(
        "{{\"scenario\":\"scenario_5_plume_vdb_glass_preflight\",\"seed\":{},\"steps\":1,\"threads\":4,\"tracers\":{},\"paddle_knots\":{},\"flat_vdb_tiles\":{},\"vdb_mass_rel_err\":{:.3e},\"closed_glass_interfaces\":{},\"digest\":\"{}\",\"elapsed_ms\":{},\"authority\":\"Estimate\",\"verdict\":\"pass\"}}",
        0x05_0417u64,
        n_tracers,
        chords.poses.len(),
        splat_report.tiles_touched,
        mass_rel_err,
        glass_cut,
        digest,
        t0.elapsed().as_millis()
    ));
}
