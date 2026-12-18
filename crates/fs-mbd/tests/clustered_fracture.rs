//! Gauntlet G0–G5 conformance, zero-allocation, analytic-oracle, emergence,
//! energy-conservation, and checkpoint/resume tests for
//! [`ClusteredFracture`] (`frankensim-physika-uplift-root-0vyf4.8`).

#![deny(unsafe_code)]

use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System as SysAlloc};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::assembly::bond_equilibrium::BondStrengthCard;
use fs_mbd::assembly::clustered_fracture::{
    ClusteredFracture, ClusteredFractureConfig, ClusteredFractureError, DetachedImpactHit,
    FractureBondSpec, FracturePieceSpec, StrikerBudgetState, StrikerExchange, WorldSupportContact,
    compute_pinned_release_entrainment,
};
use fs_mbd::{Gravity, Pose, UnitQuaternion, Vec3};
use fs_ports::component::conformance::{Case, check_component, check_zero_alloc_propose};
use fs_ports::component::{Component, Proposal};

struct CountingAlloc;

thread_local! {
    static COUNT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    let _ = COUNT_ACTIVE.try_with(|active| {
        if active.get() {
            let _ = ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards every allocator call unchanged to `std::alloc::System`
// while incrementing a thread-local counter that does not allocate.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { SysAlloc.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { SysAlloc.dealloc(ptr, layout) }
    }
}

fn allocations_of(f: &mut dyn FnMut()) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNT_ACTIVE.with(|a| a.set(true));
    f();
    COUNT_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(Cell::get)
}

fn with_cx<T>(seed: u64, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let gate = CancelGate::new();
    with_gate_cx(&gate, seed, f)
}

fn with_gate_cx<T>(gate: &CancelGate, seed: u64, f: impl FnOnce(&Cx<'_>) -> T) -> T {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed,
                kernel_id: 8,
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

/// Build an N-block horizontal cantilever grounded at x = 0 extending along +X.
/// Each block is a cube of side `s` and mass `m_block`.
fn build_horizontal_cantilever(
    n_blocks: usize,
    side_m: f64,
    mass_per_block_kg: f64,
    sigma_pa: f64,
    gc_j_per_m2: f64,
    gravity: Gravity,
) -> ClusteredFracture {
    let dims = Vec3::new(side_m, side_m, side_m);
    let area = side_m * side_m;
    let card = BondStrengthCard::isotropic(sigma_pa);
    let mut pieces = Vec::with_capacity(n_blocks);
    let mut bonds = Vec::with_capacity(n_blocks);
    for i in 0..n_blocks {
        let cx = (i as f64 + 0.5) * side_m;
        pieces.push(
            FracturePieceSpec::from_box(
                i as u32,
                Vec3::new(cx, 0.0, 0.0),
                mass_per_block_kg,
                dims,
                "quikrete-5000-concrete-1007-2022",
            )
            .expect("valid block"),
        );
        if i == 0 {
            bonds.push(
                FractureBondSpec::new(0, 0, None, Vec3::ZERO, area, card)
                    .with_fracture_energy(gc_j_per_m2),
            );
        } else {
            bonds.push(
                FractureBondSpec::new(
                    i as u32,
                    i,
                    Some(i - 1),
                    Vec3::new((i as f64) * side_m, 0.0, 0.0),
                    area,
                    card,
                )
                .with_fracture_energy(gc_j_per_m2),
            );
        }
    }
    ClusteredFracture::new(
        pieces,
        bonds,
        ClusteredFractureConfig {
            gravity,
            ..ClusteredFractureConfig::default()
        },
    )
    .expect("valid cantilever")
}

#[test]
fn g0_component_conformance_zero_alloc_and_pinned_release_conservation() {
    // 1. Pinned cantilever: conformance + zero-alloc warm propose.
    let g = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).expect("gravity");
    let pinned_comp = build_horizontal_cantilever(5, 0.2, 2.0, 2.0e6, 50.0, g);
    with_cx(101, |cx| {
        let state = pinned_comp.initial_state(cx).expect("init");
        let mut stale = pinned_comp.initial_state(cx).expect("stale");
        stale.step_seq = 77;
        stale.last_max_utilization = 0.42;
        let mut inputs = pinned_comp.zero_inputs(293.15);
        pinned_comp.set_piece_force_input(&mut inputs, 4, Vec3::new(0.0, 0.0, -10.0));
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.01,
            inputs: &inputs,
        };
        check_component(&pinned_comp, &case, cx).expect("pinned check_component passes");
        check_zero_alloc_propose(&pinned_comp, &case, 2, 50, allocations_of, cx)
            .expect("pinned warm propose allocates 0 bytes");
    });

    // 2. Free unpinned 2-block rigid bar moving & tumbling: conformance + zero-alloc.
    let pieces = vec![
        FracturePieceSpec::from_box(
            10,
            Vec3::new(-0.25, 0.0, 1.0),
            3.0,
            Vec3::new(0.5, 0.2, 0.2),
            "granite-jining-chen-yin-2024",
        )
        .unwrap(),
        FracturePieceSpec::from_box(
            20,
            Vec3::new(0.25, 0.0, 1.0),
            3.0,
            Vec3::new(0.5, 0.2, 0.2),
            "granite-jining-chen-yin-2024",
        )
        .unwrap(),
    ];
    let bonds = vec![
        FractureBondSpec::new(
            100,
            0,
            Some(1),
            Vec3::new(0.0, 0.0, 1.0),
            0.04,
            BondStrengthCard::isotropic(1.0e6),
        )
        .with_fracture_energy(40.0),
    ];
    let free_comp = ClusteredFracture::new(
        pieces,
        bonds,
        ClusteredFractureConfig {
            gravity: g,
            ..ClusteredFractureConfig::default()
        },
    )
    .expect("free bar");
    with_cx(102, |cx| {
        let state = free_comp
            .initial_state_with_velocity(Vec3::new(1.5, -0.4, 0.8), Vec3::new(0.2, 0.3, -0.5), cx)
            .expect("moving init");
        let stale = free_comp.initial_state(cx).expect("stale");
        let mut inputs = free_comp.zero_inputs(300.0);
        free_comp.set_piece_force_input(&mut inputs, 0, Vec3::new(5.0, 2.0, -3.0));
        free_comp.set_piece_torque_input(&mut inputs, 1, Vec3::new(0.3, -0.2, 0.1));
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.005,
            inputs: &inputs,
        };
        check_component(&free_comp, &case, cx).expect("free moving check_component passes");
        check_zero_alloc_propose(&free_comp, &case, 2, 50, allocations_of, cx)
            .expect("free moving warm propose allocates 0 bytes");

        // 3. Rupturing step with nonzero G_c passes check_component (First Law + Second Law)
        //    and immediately releases intra-cluster collision suppression!
        assert!(state.is_pair_suppressed(10, 20));
        let mut break_inputs = free_comp.zero_inputs(300.0);
        // Strong opposing tensile forces on pieces 0 and 1 to rupture the bond cleanly.
        free_comp.set_piece_force_input(&mut break_inputs, 0, Vec3::new(-60_000.0, 0.0, 0.0));
        free_comp.set_piece_force_input(&mut break_inputs, 1, Vec3::new(60_000.0, 0.0, 0.0));
        let break_case = Case {
            state: &state,
            stale: &stale,
            dt_s: 0.005,
            inputs: &break_inputs,
        };
        let obs = check_component(&free_comp, &break_case, cx)
            .expect("rupturing step with G_c passes check_component");
        match obs {
            fs_ports::component::conformance::Observed::Stepped { receipt, .. } => {
                assert!((receipt.dissipated_j - 40.0 * 0.04).abs() <= 1.0e-12);
                assert!(receipt.entropy_generated_j_per_k > 0.0);
            }
            _ => panic!("expected stepped proposal"),
        }
        let mut after = state.clone();
        let mut out = vec![0.0; free_comp.output_len()];
        free_comp
            .propose(&state, 0.005, &break_inputs, &mut after, &mut out, cx)
            .unwrap();
        assert_eq!(after.broken_bond_count(), 1);
        assert_eq!(after.clusters.len(), 2);
        assert!(
            !after.is_pair_suppressed(10, 20),
            "broken bond must immediately release collision pair suppression"
        );
    });

    // 4. Pinned-release energy & momentum conservation gate across 100 randomized trials.
    let mut rng = SplitMix64::new(0x0808_2026_1218);
    for trial in 0..100usize {
        let n_strikers = 3;
        let mut strikers = Vec::with_capacity(n_strikers);
        for s in 0..n_strikers {
            let m = rng.range(0.5, 25.0);
            let v0 = Vec3::new(rng.range(-15.0, 15.0), rng.range(-10.0, 10.0), rng.range(-10.0, 10.0));
            let retain = rng.range(0.0, 1.0);
            let v1 = v0.scale(retain);
            let inv_i = 1.0 / (0.4 * m * 0.04);
            strikers.push(StrikerBudgetState {
                striker_id: s as u32,
                mass_kg: m,
                inv_inertia_world: [[inv_i, 0.0, 0.0], [0.0, inv_i, 0.0], [0.0, 0.0, inv_i]],
                com_world_m: Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), 0.0),
                pre_momentum_ns: v0.scale(m),
                pre_kinetic_j: 0.5 * m * v0.norm_squared(),
                post_momentum_ns: v1.scale(m),
                post_kinetic_j: 0.5 * m * v1.norm_squared(),
                is_kinematic: false,
            });
        }
        let exchanges = if trial % 2 == 0 {
            vec![StrikerExchange {
                striker_a: 0,
                striker_b: 1,
            }]
        } else {
            Vec::new()
        };
        let n_hits = 4;
        let mut hits = Vec::with_capacity(n_hits);
        for h in 0..n_hits {
            let m_piece = rng.range(0.2, 5.0);
            let m_cluster = m_piece * rng.range(1.0, 3.0);
            let nx = rng.range(-1.0, 1.0);
            let ny = rng.range(-1.0, 1.0);
            let nz = rng.range(-1.0, 1.0);
            let n_raw = Vec3::new(nx, ny, nz);
            let n_len = n_raw.norm_squared().sqrt();
            let n = if n_len > 1e-6 {
                n_raw.scale(1.0 / n_len)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            hits.push(DetachedImpactHit {
                striker_idx: h % n_strikers,
                detached_piece_idx: h % 3,
                detached_cluster_idx: h % 2,
                piece_mass_kg: m_piece,
                cluster_mass_kg: m_cluster,
                contact_point_world_m: Vec3::new(rng.range(-0.5, 0.5), 0.0, 0.0),
                normal_into_detached: n,
                closing_speed_mps: rng.range(0.5, 25.0),
                restitution: rng.range(0.0, 0.9),
            });
        }
        let rec = compute_pinned_release_entrainment(&strikers, &exchanges, &hits, 2)
            .expect("entrainment succeeds");
        assert!(
            rec.dynamic_kinetic_delivered_j <= rec.dynamic_kinetic_budget_j + 1.0e-11,
            "trial {trial}: detached KE {} exceeded striker surrendered KE {}",
            rec.dynamic_kinetic_delivered_j,
            rec.dynamic_kinetic_budget_j
        );
        assert_eq!(rec.kinematic_prescribed_work_j, 0.0);
        for &a in &rec.striker_scale_alpha {
            assert!((0.0..=1.0).contains(&a));
        }
    }

    // Kinematic striker books exact prescribed external mechanical work.
    let kin_striker = StrikerBudgetState {
        striker_id: 99,
        mass_kg: 0.0,
        inv_inertia_world: [[0.0; 3]; 3],
        com_world_m: Vec3::ZERO,
        pre_momentum_ns: Vec3::ZERO,
        pre_kinetic_j: 0.0,
        post_momentum_ns: Vec3::ZERO,
        post_kinetic_j: 0.0,
        is_kinematic: true,
    };
    let kin_hit = DetachedImpactHit {
        striker_idx: 0,
        detached_piece_idx: 0,
        detached_cluster_idx: 0,
        piece_mass_kg: 2.0,
        cluster_mass_kg: 2.0,
        contact_point_world_m: Vec3::ZERO,
        normal_into_detached: Vec3::new(1.0, 0.0, 0.0),
        closing_speed_mps: 4.0,
        restitution: 0.0,
    };
    let kin_rec = compute_pinned_release_entrainment(&[kin_striker], &[], &[kin_hit], 1).unwrap();
    assert!((kin_rec.cluster_delta_v_mps[0].x - 4.0).abs() <= 1.0e-12);
    assert!((kin_rec.kinematic_prescribed_work_j - 16.0).abs() <= 1.0e-12);
}

#[test]
fn g1_independent_analytic_oracles_cantilever_tension_and_centrifugal() {
    // Oracle 1: Tip-loaded brittle cantilever rupture force vs F_crit = sigma * b * h^2 / (6 * L).
    // 5 cubes of side s = 0.2 m; tip block COM is at L = 4.5 * 0.2 = 0.9 m from root anchor at x = 0.
    // Because the root bond carries both bending moment M = F * L and transverse shear V = F,
    // combined utilization is sqrt((6 F L / (sigma s^3))^2 + (F / (sigma s^2))^2) = F * sqrt((6L/s)^2 + 1) / (sigma s^2).
    // Notice 6 L / s = 27 >> 1 so bending dominates (sqrt(730)/27 = 1.00069)!
    let s = 0.2_f64;
    let sigma = 1.0e6_f64;
    let l_arm = 4.5 * s;
    let f_crit_bending = sigma * s * s * s / (6.0 * l_arm);
    let comp = build_horizontal_cantilever(5, s, 1.0, sigma, 0.0, Gravity::ZERO);

    with_cx(201, |cx| {
        let init = comp.initial_state(cx).unwrap();
        let mut after_safe = init.clone();
        let mut out = vec![0.0; comp.output_len()];

        // 0.95 * F_crit: stays completely intact with 0.000 m sag!
        let mut in_safe = comp.zero_inputs(293.15);
        comp.set_piece_force_input(&mut in_safe, 4, Vec3::new(0.0, 0.0, -0.95 * f_crit_bending));
        comp.propose(&init, 0.01, &in_safe, &mut after_safe, &mut out, cx)
            .unwrap();
        assert_eq!(after_safe.broken_bond_count(), 0);
        assert_eq!(after_safe.clusters.len(), 1);
        assert!(after_safe.last_max_utilization > 0.94 && after_safe.last_max_utilization < 0.97);
        assert_eq!(
            after_safe.clusters[0].body_state.pose().position_world(),
            init.clusters[0].body_state.pose().position_world(),
            "intact pinned cantilever must have exact 0.000 m sag"
        );

        // 1.05 * F_crit: ruptures cleanly at root bond (id = 0) and detaches entire 5-block beam!
        let mut after_break = init.clone();
        let mut in_break = comp.zero_inputs(293.15);
        comp.set_piece_force_input(&mut in_break, 4, Vec3::new(0.0, 0.0, -1.05 * f_crit_bending));
        comp.propose(&init, 0.01, &in_break, &mut after_break, &mut out, cx)
            .unwrap();
        assert_eq!(after_break.broken_bond_count(), 1);
        assert!(!after_break.bond_alive[0], "root bond must fail first");
        assert!(!after_break.clusters[0].pinned, "detached cantilever must unpin");
        assert_eq!(after_break.split_log.len(), 1);
        assert_eq!(after_break.split_log[0].failed_bond_ids, vec![0]);
    });

    // Oracle 2: Pure-tension hanging chain rupture under gravity:
    // 4 vertical cubes of mass m = 10 kg hanging below z = 0 under g = 10 m/s^2 -> root tension T = 400 N.
    // Area A = 0.04 m^2 -> critical tensile strength sigma_crit = T / A = 10,000 Pa.
    let g_hang = Gravity::new(Vec3::new(0.0, 0.0, -10.0)).unwrap();
    let area = 0.04;
    let sigma_crit = 400.0 / area;
    for (factor, expect_break) in [(0.95, false), (1.05, true)] {
        let mut pieces = Vec::new();
        let mut bonds = Vec::new();
        let card = BondStrengthCard::isotropic(sigma_crit / factor);
        for i in 0..4usize {
            let z = -(i as f64 + 0.5) * 0.2;
            pieces.push(
                FracturePieceSpec::from_box(
                    i as u32,
                    Vec3::new(0.0, 0.0, z),
                    10.0,
                    Vec3::new(0.2, 0.2, 0.2),
                    "concrete-normalweight-cfast-sp1041",
                )
                .unwrap(),
            );
            bonds.push(FractureBondSpec::new(
                i as u32,
                i,
                if i == 0 { None } else { Some(i - 1) },
                Vec3::new(0.0, 0.0, -(i as f64) * 0.2),
                area,
                card,
            ));
        }
        let chain = ClusteredFracture::new(
            pieces,
            bonds,
            ClusteredFractureConfig {
                gravity: g_hang,
                ..ClusteredFractureConfig::default()
            },
        )
        .unwrap();
        with_cx(202, |cx| {
            let init = chain.initial_state(cx).unwrap();
            let mut next = init.clone();
            let inputs = chain.zero_inputs(293.15);
            let mut out = vec![0.0; chain.output_len()];
            let Proposal::Step(rec) = chain
                .propose(&init, 0.01, &inputs, &mut next, &mut out, cx)
                .unwrap()
            else {
                panic!("expected step");
            };
            assert!(
                (next.last_max_utilization - factor).abs() <= 1.0e-11,
                "hanging chain utilization {} vs analytic {factor}",
                next.last_max_utilization
            );
            assert_eq!(next.broken_bond_count() > 0, expect_break);
            // Unpinning at rest preserves exact potential + kinetic energy (0 jump!).
            assert!(rec.stored_change_j.abs() <= 1.0e-12);
        });
    }

    // Oracle 3: Centrifugal burst speed omega_crit = sqrt(sigma * A / (m * r)) of a free spinning dumbbell.
    let m = 2.0_f64;
    let r = 0.5_f64;
    let a_bond = 0.01_f64;
    let sigma_spin = 1.0e5_f64;
    let omega_crit = (sigma_spin * a_bond / (m * r)).sqrt();
    let spin_pieces = vec![
        FracturePieceSpec::from_box(
            0,
            Vec3::new(-r, 0.0, 0.0),
            m,
            Vec3::new(0.1, 0.1, 0.1),
            "alumina-ad96-coorstek-reference",
        )
        .unwrap(),
        FracturePieceSpec::from_box(
            1,
            Vec3::new(r, 0.0, 0.0),
            m,
            Vec3::new(0.1, 0.1, 0.1),
            "alumina-ad96-coorstek-reference",
        )
        .unwrap(),
    ];
    let spin_bonds = vec![FractureBondSpec::new(
        0,
        0,
        Some(1),
        Vec3::ZERO,
        a_bond,
        BondStrengthCard::isotropic(sigma_spin),
    )];
    let dumbbell = ClusteredFracture::new(
        spin_pieces,
        spin_bonds,
        ClusteredFractureConfig::default(),
    )
    .unwrap();

    with_cx(203, |cx| {
        let safe_state = dumbbell
            .initial_state_with_velocity(Vec3::ZERO, Vec3::new(0.0, 0.0, 0.95 * omega_crit), cx)
            .unwrap();
        let mut safe_next = safe_state.clone();
        let inputs = dumbbell.zero_inputs(293.15);
        let mut out = vec![0.0; dumbbell.output_len()];
        dumbbell
            .propose(&safe_state, 0.001, &inputs, &mut safe_next, &mut out, cx)
            .unwrap();
        assert_eq!(safe_next.broken_bond_count(), 0);
        assert!((safe_next.last_max_utilization - 0.95 * 0.95).abs() <= 1.0e-11);

        let omega_burst = 1.05 * omega_crit;
        let burst_state = dumbbell
            .initial_state_with_velocity(Vec3::ZERO, Vec3::new(0.0, 0.0, omega_burst), cx)
            .unwrap();
        let e_before = dumbbell.stored_energy_j(&burst_state).unwrap();
        let mut burst_next = burst_state.clone();
        dumbbell
            .propose(&burst_state, 0.001, &inputs, &mut burst_next, &mut out, cx)
            .unwrap();
        assert_eq!(burst_next.broken_bond_count(), 1);
        assert_eq!(burst_next.clusters.len(), 2);
        let e_after = dumbbell.stored_energy_j(&burst_next).unwrap();
        assert!(
            (e_after - e_before).abs() <= 1.0e-9 * e_before.max(1.0),
            "centrifugal split must conserve exact kinetic energy: before={e_before}, after={e_after}"
        );
        // Each detached half must inherit exact tangential speed v = omega * r!
        for c in &burst_next.clusters {
            let speed = c.body_state.linear_momentum_world().norm_squared().sqrt()
                / c.properties.mass();
            assert!(
                (speed - omega_burst * r).abs() <= 1.0e-9,
                "detached half speed {speed} != omega*r {}",
                omega_burst * r
            );
        }
    });
}

#[test]
fn g2_portal_frame_emergence_and_multi_bearing_support_balance() {
    // 2-storey masonry portal frame: 2 piers (pieces 0, 1) + 1 top lintel (piece 2)
    // anchored to ground on 2 base bonds (pinned test) AND tested unpinned with 4
    // statically indeterminate bearing contacts via `step_with_supports` (.6 + .7).
    let g = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).unwrap();
    let build_portal = |sigma_pa: f64, pinned: bool| -> ClusteredFracture {
        let card = BondStrengthCard::isotropic(sigma_pa);
        let pieces = vec![
            FracturePieceSpec::from_box(
                0,
                Vec3::new(-0.5, 0.0, 0.5),
                20.0,
                Vec3::new(0.2, 0.2, 1.0),
                "concrete-normalweight-cfast-sp1041",
            )
            .unwrap(),
            FracturePieceSpec::from_box(
                1,
                Vec3::new(0.5, 0.0, 0.5),
                20.0,
                Vec3::new(0.2, 0.2, 1.0),
                "concrete-normalweight-cfast-sp1041",
            )
            .unwrap(),
            FracturePieceSpec::from_box(
                2,
                Vec3::new(0.0, 0.0, 1.1),
                30.0,
                Vec3::new(1.2, 0.2, 0.2),
                "concrete-normalweight-cfast-sp1041",
            )
            .unwrap(),
        ];
        let mut bonds = vec![
            FractureBondSpec::new(10, 0, Some(2), Vec3::new(-0.5, 0.0, 1.0), 0.04, card),
            FractureBondSpec::new(11, 1, Some(2), Vec3::new(0.5, 0.0, 1.0), 0.04, card),
        ];
        if pinned {
            bonds.push(FractureBondSpec::new(
                12,
                0,
                None,
                Vec3::new(-0.5, 0.0, 0.0),
                0.04,
                card,
            ));
            bonds.push(FractureBondSpec::new(
                13,
                1,
                None,
                Vec3::new(0.5, 0.0, 0.0),
                0.04,
                card,
            ));
        }
        ClusteredFracture::new(
            pieces,
            bonds,
            ClusteredFractureConfig {
                gravity: g,
                ..ClusteredFractureConfig::default()
            },
        )
        .unwrap()
    };

    with_cx(301, |cx| {
        // 1. Pinned portal stands with exact 0.000 m sag across 50 substeps under 1g.
        let portal = build_portal(5.0e5, true);
        let mut state = portal.initial_state(cx).unwrap();
        let initial_pos = state.clusters[0].body_state.pose().position_world();
        let mut next = state.clone();
        let inputs = portal.zero_inputs(293.15);
        let mut out = vec![0.0; portal.output_len()];
        for _ in 0..50 {
            portal.propose(&state, 0.01, &inputs, &mut next, &mut out, cx).unwrap();
            state.clone_from(&next);
        }
        assert_eq!(state.broken_bond_count(), 0);
        assert_eq!(
            state.clusters[0].body_state.pose().position_world(),
            initial_pos,
            "portal frame must experience 0.000 m sag before impact"
        );

        // 2. Operating Rule 2 emergence: perturbing card strength by ±20% shifts
        //    critical lateral striker force proportionally by ±20%!
        let measure_util = |sigma_pa: f64, f_lat: f64| -> f64 {
            let p = build_portal(sigma_pa, true);
            let s0 = p.initial_state(cx).unwrap();
            let mut s1 = s0.clone();
            let mut inp = p.zero_inputs(293.15);
            p.set_piece_force_input(&mut inp, 2, Vec3::new(f_lat, 0.0, 0.0));
            let mut o = vec![0.0; p.output_len()];
            p.propose(&s0, 0.01, &inp, &mut s1, &mut o, cx).unwrap();
            s1.last_max_utilization
        };
        let u_base = measure_util(5.0e5, 8_000.0);
        let u_plus20 = measure_util(6.0e5, 8_000.0 * 1.2);
        let u_minus20 = measure_util(4.0e5, 8_000.0 * 0.8);
        assert!(
            (u_plus20 - u_base).abs() <= 0.02 * u_base,
            "card +20% shift failed proportionality: base={u_base}, plus20={u_plus20}"
        );
        assert!(
            (u_minus20 - u_base).abs() <= 0.02 * u_base,
            "card -20% shift failed proportionality: base={u_base}, minus20={u_minus20}"
        );

        // 3. Unpinned portal resting on 4 statically indeterminate ground bearings via
        //    step_with_supports (.6 Davis-Yin support balance + .7 bond equilibrium).
        let unpinned = build_portal(5.0e5, false);
        let u_state = unpinned.initial_state(cx).unwrap();
        let mut u_next = u_state.clone();
        let dt = 0.01;
        let total_w_imp = unpinned.total_mass_kg() * 9.81 * dt;
        // Adversarial uneven initial bearing impulses (all on diagonal legs) ->
        // Davis-Yin redistributes across all 4 bearings!
        let supports = vec![
            WorldSupportContact {
                piece: 0,
                point_world_m: Vec3::new(-0.5, -0.1, 0.0),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_world_ns: Vec3::new(0.0, 0.0, 0.5 * total_w_imp),
            },
            WorldSupportContact {
                piece: 0,
                point_world_m: Vec3::new(-0.5, 0.1, 0.0),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_world_ns: Vec3::ZERO,
            },
            WorldSupportContact {
                piece: 1,
                point_world_m: Vec3::new(0.5, -0.1, 0.0),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_world_ns: Vec3::ZERO,
            },
            WorldSupportContact {
                piece: 1,
                point_world_m: Vec3::new(0.5, 0.1, 0.0),
                normal_world: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_world_ns: Vec3::new(0.0, 0.0, 0.5 * total_w_imp),
            },
        ];
        let outcome = unpinned
            .step_with_supports(
                &u_state,
                dt,
                &[Vec3::ZERO; 3],
                &[Vec3::ZERO; 3],
                &supports,
                293.15,
                &mut u_next,
                cx,
            )
            .expect("multi-bearing support step succeeds");
        assert_eq!(outcome.ruptured_bonds, 0);
        assert!(outcome.max_utilization < 0.25);

        // Heavy lateral strike on pier 0 ruptures the portal frame!
        let strike = unpinned
            .step_with_supports(
                &u_state,
                dt,
                &[Vec3::new(250_000.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO],
                &[Vec3::ZERO; 3],
                &supports,
                293.15,
                &mut u_next,
                cx,
            )
            .expect("impact step succeeds");
        assert!(strike.ruptured_bonds >= 1);
        assert!(strike.active_clusters >= 2);
    });
}

#[test]
fn g3_metamorphic_card_scaling_and_rigid_rotation_invariance() {
    let q_rot = UnitQuaternion::from_axis_angle(Vec3::new(0.3, -0.7, 0.64), 1.15).unwrap();
    let g_base = Vec3::new(0.0, 0.0, -9.81);
    let g_rot = q_rot.rotate_body_to_world(g_base);
    let f_base = Vec3::new(0.0, 150.0, -200.0);
    let f_rot = q_rot.rotate_body_to_world(f_base);

    let build_rotated_cantilever = |q: UnitQuaternion, g_vec: Vec3, sigma: f64| {
        let s = 0.2;
        let card = BondStrengthCard::isotropic(sigma);
        let mut pieces = Vec::new();
        let mut bonds = Vec::new();
        for i in 0..3usize {
            let pos = q.rotate_body_to_world(Vec3::new((i as f64 + 0.5) * s, 0.0, 0.0));
            let base_spec = FracturePieceSpec::from_box(
                i as u32,
                Vec3::ZERO,
                2.0,
                Vec3::new(s, s, s),
                "quikrete-5000-concrete-1007-2022",
            )
            .unwrap();
            pieces.push(FracturePieceSpec {
                id: i as u32,
                properties: base_spec.properties,
                rest_pose_world: Pose::new(pos, q).unwrap(),
                material_card_id: base_spec.material_card_id,
            });
            bonds.push(FractureBondSpec::new(
                i as u32,
                i,
                if i == 0 { None } else { Some(i - 1) },
                q.rotate_body_to_world(Vec3::new((i as f64) * s, 0.0, 0.0)),
                s * s,
                card,
            ));
        }
        ClusteredFracture::new(
            pieces,
            bonds,
            ClusteredFractureConfig {
                gravity: Gravity::new(g_vec).unwrap(),
                ..ClusteredFractureConfig::default()
            },
        )
        .unwrap()
    };

    let c0 = build_rotated_cantilever(UnitQuaternion::IDENTITY, g_base, 5.0e5);
    let c_rot = build_rotated_cantilever(q_rot, g_rot, 5.0e5);
    let c_2x = build_rotated_cantilever(UnitQuaternion::IDENTITY, g_base, 1.0e6);

    with_cx(401, |cx| {
        let s0 = c0.initial_state(cx).unwrap();
        let sr = c_rot.initial_state(cx).unwrap();
        let s2 = c_2x.initial_state(cx).unwrap();

        let mut i0 = c0.zero_inputs(293.15);
        c0.set_piece_force_input(&mut i0, 2, f_base);
        let mut ir = c_rot.zero_inputs(293.15);
        c_rot.set_piece_force_input(&mut ir, 2, f_rot);
        let mut i2 = c_2x.zero_inputs(293.15);
        c_2x.set_piece_force_input(&mut i2, 2, f_base.scale(2.0));

        let (mut n0, mut nr, mut n2) = (s0.clone(), sr.clone(), s2.clone());
        let (mut o0, mut or, mut o2) = (
            vec![0.0; c0.output_len()],
            vec![0.0; c_rot.output_len()],
            vec![0.0; c_2x.output_len()],
        );
        c0.propose(&s0, 0.01, &i0, &mut n0, &mut o0, cx).unwrap();
        c_rot.propose(&sr, 0.01, &ir, &mut nr, &mut or, cx).unwrap();
        c_2x.propose(&s2, 0.01, &i2, &mut n2, &mut o2, cx).unwrap();

        assert!(
            (n0.last_max_utilization - nr.last_max_utilization).abs() <= 1.0e-10,
            "SO(3) rotation changed utilization: {} vs {}",
            n0.last_max_utilization,
            nr.last_max_utilization
        );
        assert_eq!(n0.broken_bond_count(), nr.broken_bond_count());
        // With zero gravity, 2x card strength with 2x force scales utilization identically;
        // under gravity + 2x force, verify card scaling reduces utilization by exact factor 2 at same load.
        let mut i2_same = c_2x.zero_inputs(293.15);
        c_2x.set_piece_force_input(&mut i2_same, 2, f_base);
        c_2x.propose(&s2, 0.01, &i2_same, &mut n2, &mut o2, cx)
            .unwrap();
        assert!(
            (n2.last_max_utilization * 2.0 - n0.last_max_utilization).abs() <= 1.0e-10,
            "2x card strength must halve utilization at identical load"
        );
    });
}

#[test]
fn g4_cancellation_checkpoint_resume_and_identity_mismatch() {
    let g = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).unwrap();
    let comp = build_horizontal_cantilever(4, 0.2, 2.0, 4.0e4, 25.0, g);

    // 1. Pre-cancelled Cx leaves old state untouched and returns Cancelled.
    let gate = CancelGate::new();
    gate.request();
    with_gate_cx(&gate, 501, |cx| {
        assert!(matches!(
            comp.initial_state(cx),
            Err(ClusteredFractureError::Cancelled)
        ));
    });

    with_cx(502, |cx| {
        let s0 = comp.initial_state(cx).unwrap();
        let inputs = comp.zero_inputs(293.15);
        let mut cand = s0.clone();
        let mut out = vec![0.0; comp.output_len()];
        let gate2 = CancelGate::new();
        gate2.request();
        with_gate_cx(&gate2, 503, |cx_cancel| {
            assert!(matches!(
                comp.propose(&s0, 0.01, &inputs, &mut cand, &mut out, cx_cancel),
                Err(ClusteredFractureError::Cancelled)
            ));
        });

        // 2. Multi-step trajectory with rupture + free-fall: straight-through run
        //    vs checkpoint/restore at step 2 (post-rupture) must be BIT-IDENTICAL!
        let mut straight = s0.clone();
        let mut scratch_next = s0.clone();
        let mut resumed_words = Vec::new();
        for step in 0..8usize {
            let mut inp = comp.zero_inputs(293.15);
            if step == 1 {
                // Impulse rupturing the cantilever root.
                comp.set_piece_force_input(&mut inp, 3, Vec3::new(0.0, 0.0, -5_000.0));
            }
            comp.propose(&straight, 0.01, &inp, &mut scratch_next, &mut out, cx)
                .unwrap();
            straight.clone_from(&scratch_next);
            if step == 2 {
                assert!(comp.encode_state(&straight, &mut resumed_words));
            }
        }
        assert!(straight.broken_bond_count() >= 1);
        assert!(!straight.split_log.is_empty());

        let mut resumed = comp.decode_state(&resumed_words).expect("checkpoint decodes");
        let mut res_next = resumed.clone();
        for step in 3..8usize {
            let inp = comp.zero_inputs(293.15);
            let _ = step;
            comp.propose(&resumed, 0.01, &inp, &mut res_next, &mut out, cx)
                .unwrap();
            resumed.clone_from(&res_next);
        }
        assert_eq!(resumed, straight, "checkpoint/resume must match bit-identically");

        // 3. Identity words change when card strength changes (refuses mismatched physics).
        let comp_other = build_horizontal_cantilever(4, 0.2, 2.0, 5.0e4, 25.0, g);
        let mut id_a = Vec::new();
        let mut id_b = Vec::new();
        comp.identity_words(&mut id_a);
        comp_other.identity_words(&mut id_b);
        assert_ne!(id_a, id_b, "card strength change must alter identity_words");
    });
}

#[test]
fn g5_bitwise_determinism_independent_of_support_and_hit_order() {
    // 1. DetachedImpactHit order permutation produces bit-identical PinnedReleaseReceipt.
    let strikers = vec![
        StrikerBudgetState {
            striker_id: 1,
            mass_kg: 5.0,
            inv_inertia_world: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
            com_world_m: Vec3::new(-0.5, 0.0, 0.0),
            pre_momentum_ns: Vec3::new(50.0, 0.0, 0.0),
            pre_kinetic_j: 250.0,
            post_momentum_ns: Vec3::new(20.0, 0.0, 0.0),
            post_kinetic_j: 40.0,
            is_kinematic: false,
        },
        StrikerBudgetState {
            striker_id: 2,
            mass_kg: 3.0,
            inv_inertia_world: [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            com_world_m: Vec3::new(-0.4, 0.3, 0.0),
            pre_momentum_ns: Vec3::new(18.0, -6.0, 0.0),
            pre_kinetic_j: 60.0,
            post_momentum_ns: Vec3::new(9.0, -3.0, 0.0),
            post_kinetic_j: 15.0,
            is_kinematic: false,
        },
    ];
    let hits_a = vec![
        DetachedImpactHit {
            striker_idx: 0,
            detached_piece_idx: 0,
            detached_cluster_idx: 0,
            piece_mass_kg: 1.5,
            cluster_mass_kg: 3.0,
            contact_point_world_m: Vec3::new(0.0, 0.0, 0.0),
            normal_into_detached: Vec3::new(1.0, 0.0, 0.0),
            closing_speed_mps: 10.0,
            restitution: 0.2,
        },
        DetachedImpactHit {
            striker_idx: 1,
            detached_piece_idx: 1,
            detached_cluster_idx: 0,
            piece_mass_kg: 1.5,
            cluster_mass_kg: 3.0,
            contact_point_world_m: Vec3::new(0.0, 0.2, 0.0),
            normal_into_detached: Vec3::new(0.8, -0.6, 0.0),
            closing_speed_mps: 7.0,
            restitution: 0.1,
        },
    ];
    let hits_b = vec![hits_a[1], hits_a[0]];
    let exchanges = vec![StrikerExchange {
        striker_a: 0,
        striker_b: 1,
    }];
    let ra = compute_pinned_release_entrainment(&strikers, &exchanges, &hits_a, 1).unwrap();
    let rb = compute_pinned_release_entrainment(&strikers, &exchanges, &hits_b, 1).unwrap();
    assert_eq!(ra.cluster_delta_v_mps[0].x.to_bits(), rb.cluster_delta_v_mps[0].x.to_bits());
    assert_eq!(ra.cluster_delta_v_mps[0].y.to_bits(), rb.cluster_delta_v_mps[0].y.to_bits());
    assert_eq!(ra.cluster_delta_v_mps[0].z.to_bits(), rb.cluster_delta_v_mps[0].z.to_bits());
    assert_eq!(
        ra.dynamic_kinetic_delivered_j.to_bits(),
        rb.dynamic_kinetic_delivered_j.to_bits()
    );

    // 2. Permuting WorldSupportContact order produces bit-identical ClusteredFractureState.
    let g = Gravity::new(Vec3::new(0.0, 0.0, -9.81)).unwrap();
    let card = BondStrengthCard::isotropic(5.0e5);
    let pieces = vec![
        FracturePieceSpec::from_box(
            0,
            Vec3::new(-0.5, 0.0, 0.5),
            10.0,
            Vec3::new(0.2, 0.2, 1.0),
            "concrete-normalweight-cfast-sp1041",
        )
        .unwrap(),
        FracturePieceSpec::from_box(
            1,
            Vec3::new(0.5, 0.0, 0.5),
            10.0,
            Vec3::new(0.2, 0.2, 1.0),
            "concrete-normalweight-cfast-sp1041",
        )
        .unwrap(),
    ];
    let bonds = vec![FractureBondSpec::new(
        0,
        0,
        Some(1),
        Vec3::new(0.0, 0.0, 0.5),
        0.04,
        card,
    )];
    let comp = ClusteredFracture::new(
        pieces,
        bonds,
        ClusteredFractureConfig {
            gravity: g,
            ..ClusteredFractureConfig::default()
        },
    )
    .unwrap();
    let dt = 0.01;
    let w_imp = comp.total_mass_kg() * 9.81 * dt;
    let sc0 = WorldSupportContact {
        piece: 0,
        point_world_m: Vec3::new(-0.5, 0.0, 0.0),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        friction_mu: 0.4,
        impulse_world_ns: Vec3::new(0.0, 0.0, 0.7 * w_imp),
    };
    let sc1 = WorldSupportContact {
        piece: 1,
        point_world_m: Vec3::new(0.5, 0.0, 0.0),
        normal_world: Vec3::new(0.0, 0.0, 1.0),
        friction_mu: 0.4,
        impulse_world_ns: Vec3::new(0.0, 0.0, 0.3 * w_imp),
    };
    with_cx(601, |cx| {
        let s0 = comp.initial_state(cx).unwrap();
        let (mut sa, mut sb) = (s0.clone(), s0.clone());
        let oa = comp
            .step_with_supports(&s0, dt, &[Vec3::ZERO; 2], &[Vec3::ZERO; 2], &[sc0, sc1], 293.15, &mut sa, cx)
            .unwrap();
        let ob = comp
            .step_with_supports(&s0, dt, &[Vec3::ZERO; 2], &[Vec3::ZERO; 2], &[sc1, sc0], 293.15, &mut sb, cx)
            .unwrap();
        assert_eq!(sa, sb);
        assert_eq!(oa.max_utilization.to_bits(), ob.max_utilization.to_bits());
    });
}
