//! Gauntlet G0--G5 integration tests for virtual 6-DOF bond-graph equilibrium,
//! XOR leaf peeling, stiffness-centroid shifting, cached block LDL^T,
//! D'Alembert / Euler / centrifugal inertial relief, and combined-stress
//! rupture (`frankensim-physika-uplift-root-0vyf4.7`).

use fs_evidence::NumericalKind;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det;
use fs_mbd::Vec3;
use fs_mbd::assembly::bond_equilibrium::{
    Block6, BondEdge, BondEquilibriumConfig, BondEquilibriumError, BondEquilibriumWorkspace,
    BondMember, BondStrengthCard, CachedClusterEquilibrium, ClusterStepLoad,
    ClusterSupportContact, MemberExternalLoad,
};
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
        // SAFETY: Forward valid layout to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        // SAFETY: Forward valid layout to `System`.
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
                seed: 0x07_b04d_e9,
                kernel_id: 7,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn norm(v: Vec3) -> f64 {
    det::sqrt(v.norm_squared())
}

fn rotate_axis_angle(v: Vec3, unit_axis: Vec3, angle_rad: f64) -> Vec3 {
    let (s, c) = det::sin_cos(angle_rad);
    v.scale(c)
        .add(unit_axis.cross(v).scale(s))
        .add(unit_axis.scale(unit_axis.dot(v) * (1.0 - c)))
}

fn rotate_inertia(i_mat: &[[f64; 3]; 3], unit_axis: Vec3, angle_rad: f64) -> [[f64; 3]; 3] {
    // Columns of R are images of e_0, e_1, e_2.
    let cols = [
        rotate_axis_angle(Vec3::new(1.0, 0.0, 0.0), unit_axis, angle_rad),
        rotate_axis_angle(Vec3::new(0.0, 1.0, 0.0), unit_axis, angle_rad),
        rotate_axis_angle(Vec3::new(0.0, 0.0, 1.0), unit_axis, angle_rad),
    ];
    let r = [
        [cols[0].x, cols[1].x, cols[2].x],
        [cols[0].y, cols[1].y, cols[2].y],
        [cols[0].z, cols[1].z, cols[2].z],
    ];
    // Compute R * I * R^T.
    let mut ri = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            ri[row][col] = r[row][0] * i_mat[0][col]
                + r[row][1] * i_mat[1][col]
                + r[row][2] * i_mat[2][col];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] =
                ri[row][0] * r[col][0] + ri[row][1] * r[col][1] + ri[row][2] * r[col][2];
        }
    }
    out
}

#[test]
fn screw_arm_matrix_sign_convention_and_transpose_wrench_transfer() {
    let r = Vec3::new(1.3, -2.7, 0.8);
    let b = Block6::screw_arm(r);

    let dx = Vec3::new(0.2, -0.4, 0.7);
    let dtheta = Vec3::new(-0.5, 0.9, -0.3);
    let u = [dx.x, dx.y, dx.z, dtheta.x, dtheta.y, dtheta.z];
    let bu = b.mul_vec(u);

    let expected_lin = dx.add(dtheta.cross(r));
    assert!(norm(Vec3::new(bu[0], bu[1], bu[2]).sub(expected_lin)) < 1e-14);
    assert!(norm(Vec3::new(bu[3], bu[4], bu[5]).sub(dtheta)) < 1e-14);

    let f = Vec3::new(3.1, -1.9, 4.2);
    let m = Vec3::new(-0.8, 2.2, 1.5);
    let bt_w = b.mul_transpose_vec([f.x, f.y, f.z, m.x, m.y, m.z]);
    let expected_m = m.add(r.cross(f));
    assert!(norm(Vec3::new(bt_w[0], bt_w[1], bt_w[2]).sub(f)) < 1e-14);
    assert!(norm(Vec3::new(bt_w[3], bt_w[4], bt_w[5]).sub(expected_m)) < 1e-14);
}

#[test]
fn cantilever_beam_n1_n10_n100_exact_root_moment_and_shear_zero_cancellation() {
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let card = BondStrengthCard::isotropic(1e7);
    let dt = 0.01;
    let tip_impulse = 12.5; // P * dt [N s]

    with_cx(&gate, |cx| {
        for &n in &[1usize, 10, 100] {
            let block_len = 0.5_f64;
            let mut members = Vec::with_capacity(n);
            let mut bonds = Vec::with_capacity(n);
            for i in 0..n {
                let x = (i as f64 + 0.5) * block_len;
                members.push(BondMember::from_box(
                    Vec3::new(x, 0.0, 0.0),
                    2.0,
                    Vec3::new(block_len, 0.4, 0.4),
                ));
                if i == 0 {
                    // Root bond anchored to ground at x = 0.
                    bonds.push(BondEdge {
                        a: 0,
                        b: None,
                        anchor_m: Vec3::ZERO,
                        area_m2: 0.16,
                        strength: card,
                    });
                } else {
                    bonds.push(BondEdge {
                        a: i,
                        b: Some(i - 1),
                        anchor_m: Vec3::new((i as f64) * block_len, 0.0, 0.0),
                        area_m2: 0.16,
                        strength: card,
                    });
                }
            }

            let cluster =
                CachedClusterEquilibrium::build(&members, &bonds, cfg, cx).expect("build cantilever");
            assert_eq!(cluster.peeled_node_count(), n, "pure cantilever must peel 100%");
            assert_eq!(cluster.cyclic_node_count(), 0);

            let mut loads = vec![MemberExternalLoad::default(); n];
            // Apply downward tip shear impulse at the last block's center `x = (n - 0.5) * L_block`.
            loads[n - 1].contact_impulse_ns = Vec3::new(0.0, 0.0, -tip_impulse);
            let step_load = ClusterStepLoad {
                dt_s: dt,
                gravity_body_mps2: Vec3::ZERO,
                angular_velocity_body_radps: Vec3::ZERO,
                member_loads: &loads,
                support_contacts: &[],
            };

            let mut ws = BondEquilibriumWorkspace::new();
            let rec = cluster.solve(&step_load, &mut ws, cx).expect("solve cantilever");
            assert_eq!(rec.authority, NumericalKind::Estimate);
            assert!(
                rec.max_nodal_force_residual_ns < 1e-12,
                "N={n} force residual {}",
                rec.max_nodal_force_residual_ns
            );
            assert!(
                rec.max_nodal_moment_residual_nms < 1e-11,
                "N={n} moment residual {}",
                rec.max_nodal_moment_residual_nms
            );

            // Exact root shear V = tip_impulse and root bending moment M = tip_impulse * arm_tip.
            let root = ws.bond_wrenches()[0];
            let arm_tip = ((n as f64) - 0.5) * block_len;
            let expected_moment = tip_impulse * arm_tip;
            assert!(
                (root.force_impulse_ns.z + tip_impulse).abs() < 1e-12,
                "N={n} root shear got {:?}",
                root.force_impulse_ns
            );
            assert!(
                (root.moment_impulse_nms.y - expected_moment).abs() / expected_moment < 1e-12,
                "N={n} root moment got {:?} vs expected {expected_moment}",
                root.moment_impulse_nms
            );
        }
    });
}

#[test]
fn cyclic_graphs_nodal_balance_trees_loops_mixed_pinned_free_and_coincident_pin() {
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let card = BondStrengthCard::isotropic(1e6);

    with_cx(&gate, |cx| {
        // 1. Pinned 4-node square frame + 2-node overhanging cantilever branch (mixed tree + loop).
        let members = [
            BondMember::from_box(Vec3::new(0.0, 0.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
            BondMember::from_box(Vec3::new(2.0, 0.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
            BondMember::from_box(Vec3::new(0.0, 0.0, 1.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
            BondMember::from_box(Vec3::new(2.0, 0.0, 1.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
            // Overhanging branch attached to node 3:
            BondMember::from_box(Vec3::new(3.0, 0.0, 1.5), 3.0, Vec3::new(1.0, 0.4, 0.4)),
            BondMember::from_box(Vec3::new(4.0, 0.0, 1.5), 3.0, Vec3::new(1.0, 0.4, 0.4)),
        ];
        let bonds = [
            // Ground anchors on nodes 0 and 1:
            BondEdge { a: 0, b: None, anchor_m: Vec3::new(0.0, 0.0, 0.0), area_m2: 0.16, strength: card },
            BondEdge { a: 1, b: None, anchor_m: Vec3::new(2.0, 0.0, 0.0), area_m2: 0.16, strength: card },
            // Frame columns & top girder forming closed cyclic loop:
            BondEdge { a: 0, b: Some(2), anchor_m: Vec3::new(0.0, 0.0, 1.0), area_m2: 0.16, strength: card },
            BondEdge { a: 1, b: Some(3), anchor_m: Vec3::new(2.0, 0.0, 1.0), area_m2: 0.16, strength: card },
            BondEdge { a: 2, b: Some(3), anchor_m: Vec3::new(1.0, 0.0, 1.5), area_m2: 0.16, strength: card },
            // Overhanging branch:
            BondEdge { a: 3, b: Some(4), anchor_m: Vec3::new(2.5, 0.0, 1.5), area_m2: 0.16, strength: card },
            BondEdge { a: 4, b: Some(5), anchor_m: Vec3::new(3.5, 0.0, 1.5), area_m2: 0.16, strength: card },
        ];

        let cluster = CachedClusterEquilibrium::build(&members, &bonds, cfg, cx).expect("mixed frame");
        assert_eq!(cluster.peeled_node_count(), 2, "two overhang nodes must peel");
        assert_eq!(cluster.cyclic_node_count(), 4, "4 frame nodes form cyclic core");

        let mut loads = vec![MemberExternalLoad::default(); 6];
        loads[5].contact_impulse_ns = Vec3::new(10.0, -4.0, -35.0);
        loads[2].contact_moment_nms = Vec3::new(2.0, 5.0, -1.5);
        let mut ws = BondEquilibriumWorkspace::new();
        let rec = cluster
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &loads,
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("solve mixed frame");
        assert!(rec.max_nodal_force_residual_ns < 1e-11);
        assert!(rec.max_nodal_moment_residual_nms < 1e-11);

        // 2. Free (unpinned) 3D 8-node truss cube with 12 edges under asymmetric impact + spin.
        let mut cube_members = Vec::with_capacity(8);
        for iz in 0..2 {
            for iy in 0..2 {
                for ix in 0..2 {
                    cube_members.push(BondMember::from_box(
                        Vec3::new(ix as f64, iy as f64, iz as f64),
                        2.5 + 0.3 * (ix as f64),
                        Vec3::new(0.3, 0.3, 0.3),
                    ));
                }
            }
        }
        let edge_pairs = [
            (0, 1), (2, 3), (4, 5), (6, 7),
            (0, 2), (1, 3), (4, 6), (5, 7),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        let cube_bonds: Vec<BondEdge> = edge_pairs
            .iter()
            .map(|&(a, b)| BondEdge {
                a,
                b: Some(b),
                anchor_m: cube_members[a]
                    .center_m
                    .add(cube_members[b].center_m)
                    .scale(0.5),
                area_m2: 0.09,
                strength: card,
            })
            .collect();
        let free_cube =
            CachedClusterEquilibrium::build(&cube_members, &cube_bonds, cfg, cx).expect("3D cube");
        assert!(!free_cube.is_pinned());
        assert_eq!(free_cube.cyclic_node_count(), 7);
        let mut cube_loads = vec![MemberExternalLoad::default(); 8];
        cube_loads[0].contact_impulse_ns = Vec3::new(15.0, -7.0, 22.0);
        cube_loads[5].contact_impulse_ns = Vec3::new(-4.0, 9.0, -11.0);
        let rec_cube = free_cube
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::new(1.5, -2.2, 3.1),
                    member_loads: &cube_loads,
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("solve free 3D cube");
        assert!(
            rec_cube.max_nodal_force_residual_ns < 1e-11,
            "free cube force residual {}",
            rec_cube.max_nodal_force_residual_ns
        );
        assert!(
            rec_cube.max_nodal_moment_residual_nms < 1e-11,
            "free cube moment residual {}",
            rec_cube.max_nodal_moment_residual_nms
        );

        // 3. Coincident-anchor point-mass cyclic node (angular rows identically 0 -> cleanly projected!).
        let pin_members = [
            BondMember {
                center_m: Vec3::new(0.0, 0.0, 1.0),
                mass_kg: 1.0,
                inertia_kg_m2: [[0.0; 3]; 3],
            },
            BondMember {
                center_m: Vec3::new(1.0, 0.0, 1.0),
                mass_kg: 1.0,
                inertia_kg_m2: [[0.0; 3]; 3],
            },
        ];
        // Both bonds on node 0 share exact anchor `(0, 0, 1)` (coincident pin!) + `rg^2 == 0`.
        let pin_bonds = [
            BondEdge { a: 0, b: None, anchor_m: Vec3::new(0.0, 0.0, 1.0), area_m2: 0.1, strength: card },
            BondEdge { a: 0, b: Some(1), anchor_m: Vec3::new(0.0, 0.0, 1.0), area_m2: 0.1, strength: card },
            BondEdge { a: 1, b: None, anchor_m: Vec3::new(1.0, 0.0, 1.0), area_m2: 0.1, strength: card },
        ];
        let pin_cluster = CachedClusterEquilibrium::build(&pin_members, &pin_bonds, cfg, cx)
            .expect("coincident-pin zero-angular-row cluster must build");
        let rec_pin = pin_cluster
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &[],
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("solve coincident pin");
        assert!(rec_pin.max_nodal_force_residual_ns < 1e-12);
    });
}

#[test]
fn analytic_oracles_pure_tension_pure_torsion_eccentric_masonry_freefall_and_centrifugal_dumbbell()
{
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let dt = 0.01;
    let mut ws = BondEquilibriumWorkspace::new();

    with_cx(&gate, |cx| {
        // 1. Pure axial tension bar.
        let sigma = 1e5_f64;
        let area = 0.04_f64;
        let f_cap = sigma * area * dt; // 40 N s
        let bar_m = [BondMember::from_box(
            Vec3::new(0.0, 0.0, 0.5),
            2.0,
            Vec3::new(0.2, 0.2, 1.0),
        )];
        let bar_b = [BondEdge {
            a: 0,
            b: None,
            anchor_m: Vec3::ZERO,
            area_m2: area,
            strength: BondStrengthCard::isotropic(sigma),
        }];
        let bar = CachedClusterEquilibrium::build(&bar_m, &bar_b, cfg, cx).expect("bar");
        let pull = [MemberExternalLoad {
            contact_impulse_ns: Vec3::new(0.0, 0.0, 30.0), // Pulling UP away from ground at z=0!
            contact_moment_nms: Vec3::ZERO,
        }];
        bar.solve(
            &ClusterStepLoad {
                dt_s: dt,
                gravity_body_mps2: Vec3::ZERO,
                angular_velocity_body_radps: Vec3::ZERO,
                member_loads: &pull,
                support_contacts: &[],
            },
            &mut ws,
            cx,
        )
        .expect("bar tension");
        let bw = ws.bond_wrenches()[0];
        assert!((bw.axial_compression_ratio - (-30.0 / f_cap)).abs() < 1e-12);
        assert!((bw.utilization - 30.0 / f_cap).abs() < 1e-12);
        assert!(!bw.ruptured);

        // 2. Pure torsion on a circular shaft along Z (`r_g_polar^2 = R^2 / 2`, `beta = 0.6`).
        let r_cyl = 0.2_f64;
        let beta = 0.6_f64;
        let shaft_m = [BondMember::from_cylinder_z(
            Vec3::new(0.0, 0.0, 0.5),
            4.0,
            r_cyl,
            1.0,
        )];
        let shaft_b = [BondEdge {
            a: 0,
            b: None,
            anchor_m: Vec3::ZERO,
            area_m2: area,
            strength: BondStrengthCard {
                tensile_strength_pa: sigma,
                shear_to_tensile_ratio: beta,
            },
        }];
        let shaft = CachedClusterEquilibrium::build(&shaft_m, &shaft_b, cfg, cx).expect("shaft");
        let torque_imp = 5.0_f64;
        let twist = [MemberExternalLoad {
            contact_impulse_ns: Vec3::ZERO,
            contact_moment_nms: Vec3::new(0.0, 0.0, torque_imp),
        }];
        shaft
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::ZERO,
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &twist,
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("shaft torsion");
        let sw = ws.bond_wrenches()[0];
        // Analytic: rg_polar^2 = 0.5 * R^2 -> sqrt(2 * (T/F_cap)^2 / (0.5 * R^2)) / beta = 2 * T / (R * F_cap * beta).
        let expected_eta = (2.0 * torque_imp) / (r_cyl * f_cap * beta);
        assert!(
            (sw.utilization - expected_eta).abs() < 1e-12,
            "torsion eta {} vs expected {expected_eta}",
            sw.utilization
        );

        // 3. Compressed masonry pier with eccentricity: middle-third rule `6*M/h - F_comp`!
        let w_pier = 0.6_f64;
        let pier_m = [BondMember::from_box(
            Vec3::new(0.0, 0.0, 0.5),
            10.0,
            Vec3::new(w_pier, 0.6, 1.0),
        )];
        let pier_b = [BondEdge {
            a: 0,
            b: None,
            anchor_m: Vec3::ZERO,
            area_m2: 0.36,
            strength: BondStrengthCard::isotropic(1e5),
        }];
        let pier = CachedClusterEquilibrium::build(&pier_m, &pier_b, cfg, cx).expect("pier");
        let p_comp = 100.0_f64;
        // Eccentricity e = w/8 < w/6 (inside middle third): compression completely offsets bending tension!
        let e_inside = w_pier / 8.0;
        let load_in = [MemberExternalLoad {
            contact_impulse_ns: Vec3::new(0.0, 0.0, -p_comp),
            contact_moment_nms: Vec3::new(0.0, p_comp * e_inside, 0.0),
        }];
        pier.solve(
            &ClusterStepLoad {
                dt_s: dt,
                gravity_body_mps2: Vec3::ZERO,
                angular_velocity_body_radps: Vec3::ZERO,
                member_loads: &load_in,
                support_contacts: &[],
            },
            &mut ws,
            cx,
        )
        .expect("pier middle third");
        assert_eq!(ws.bond_wrenches()[0].net_tensile_demand, 0.0);

        // Eccentricity e = w/3 > w/6 (outside middle third): exact net tensile demand `(6*e/w - 1) * P / F_cap = P / F_cap`!
        let e_outside = w_pier / 3.0;
        let load_out = [MemberExternalLoad {
            contact_impulse_ns: Vec3::new(0.0, 0.0, -p_comp),
            contact_moment_nms: Vec3::new(0.0, p_comp * e_outside, 0.0),
        }];
        pier.solve(
            &ClusterStepLoad {
                dt_s: dt,
                gravity_body_mps2: Vec3::ZERO,
                angular_velocity_body_radps: Vec3::ZERO,
                member_loads: &load_out,
                support_contacts: &[],
            },
            &mut ws,
            cx,
        )
        .expect("pier eccentric");
        let pier_cap = 1e5 * 0.36 * dt;
        let expected_tens = (p_comp / pier_cap) * (6.0 * e_outside / w_pier - 1.0);
        assert!(
            (ws.bond_wrenches()[0].net_tensile_demand - expected_tens).abs() < 1e-12,
            "masonry tension {} vs expected {expected_tens}",
            ws.bond_wrenches()[0].net_tensile_demand
        );

        // 4. Uniform free-fall cluster under arbitrary gravity: max utilization < 1e-14!
        let m_db = 3.0_f64;
        let r_db = 0.8_f64;
        let db_m = [
            BondMember::from_sphere(Vec3::new(-r_db, 0.0, 0.0), m_db, 0.15),
            BondMember::from_sphere(Vec3::new(r_db, 0.0, 0.0), m_db, 0.15),
        ];
        let db_b = [BondEdge {
            a: 0,
            b: Some(1),
            anchor_m: Vec3::ZERO,
            area_m2: 0.02,
            strength: BondStrengthCard::isotropic(1e5),
        }];
        let dumbbell = CachedClusterEquilibrium::build(&db_m, &db_b, cfg, cx).expect("dumbbell");
        let rec_ff = dumbbell
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::new(4.2, -13.7, -9.81),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &[],
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("free fall");
        assert!(
            rec_ff.max_utilization < 1e-14,
            "uniform free-fall utilization must be < 1e-14, got {}",
            rec_ff.max_utilization
        );

        // 5. Spinning 2-piece symmetric dumbbell at angular rate omega: exact F = m * omega^2 * r * dt!
        let omega = 12.0_f64;
        let rec_spin = dumbbell
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
                    angular_velocity_body_radps: Vec3::new(0.0, 0.0, omega),
                    member_loads: &[],
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("spinning dumbbell");
        assert!(rec_spin.max_nodal_force_residual_ns < 1e-12);
        let expected_centrifugal = m_db * omega * omega * r_db * dt;
        let dw = ws.bond_wrenches()[0];
        let actual_tension = norm(dw.force_impulse_ns);
        assert!(
            (actual_tension - expected_centrifugal).abs() / expected_centrifugal < 1e-12,
            "centrifugal tension {actual_tension} vs exact {expected_centrifugal}"
        );
        assert!(dw.axial_compression_ratio < 0.0, "centrifugal load must be tensile");

        // 6. Collinear point-mass dumbbell (singular group inertia along X axis: I_xx = 0!):
        // must handle pseudoinverse cleanly without NaN or division by zero!
        let pt_m = [
            BondMember {
                center_m: Vec3::new(-r_db, 0.0, 0.0),
                mass_kg: m_db,
                inertia_kg_m2: [[0.0; 3]; 3],
            },
            BondMember {
                center_m: Vec3::new(r_db, 0.0, 0.0),
                mass_kg: m_db,
                inertia_kg_m2: [[0.0; 3]; 3],
            },
        ];
        let pt_db = CachedClusterEquilibrium::build(&pt_m, &db_b, cfg, cx).expect("point dumbbell");
        let rec_pt = pt_db
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::ZERO,
                    angular_velocity_body_radps: Vec3::new(0.0, 0.0, omega),
                    member_loads: &[],
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("solve collinear point dumbbell");
        assert!(rec_pt.max_utilization.is_finite());
        assert!(
            (norm(ws.bond_wrenches()[0].force_impulse_ns) - expected_centrifugal).abs()
                / expected_centrifugal
                < 1e-12
        );
    });
}

#[test]
fn four_leg_indeterminate_slab_paired_with_davis_yin_support_balance() {
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let dt = 0.01;
    let total_mass = 40.0_f64; // 4 legs * 5 kg + 1 deck * 20 kg
    let g = 10.0_f64;
    let weight_imp = total_mass * g * dt; // 4.0 N s

    // 4 outer corner piers (nodes 0..4) bonded inward to central deck slab (node 4).
    let members = [
        BondMember::from_box(Vec3::new(1.0, 1.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(-1.0, 1.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(-1.0, -1.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(1.0, -1.0, 0.5), 5.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(0.0, 0.0, 1.1), 20.0, Vec3::new(2.2, 2.2, 0.2)),
    ];
    let card = BondStrengthCard::isotropic(1e5);
    let bonds = [
        BondEdge { a: 0, b: Some(4), anchor_m: Vec3::new(0.5, 0.5, 1.0), area_m2: 0.16, strength: card },
        BondEdge { a: 1, b: Some(4), anchor_m: Vec3::new(-0.5, 0.5, 1.0), area_m2: 0.16, strength: card },
        BondEdge { a: 2, b: Some(4), anchor_m: Vec3::new(-0.5, -0.5, 1.0), area_m2: 0.16, strength: card },
        BondEdge { a: 3, b: Some(4), anchor_m: Vec3::new(0.5, -0.5, 1.0), area_m2: 0.16, strength: card },
    ];

    let mut ws = BondEquilibriumWorkspace::new();
    with_cx(&gate, |cx| {
        let cluster = CachedClusterEquilibrium::build(&members, &bonds, cfg, cx).expect("slab");

        // Adversarial raw contact reactions: 100% weight on diagonal legs 0 and 2!
        let foot_pts = [
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(-1.0, 1.0, 0.0),
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
        ];
        // Unbalanced raw solve (fed directly as member_loads without support_balance):
        let mut raw_loads = vec![MemberExternalLoad::default(); 5];
        for leg in [0usize, 2] {
            let imp = Vec3::new(0.0, 0.0, 0.5 * weight_imp);
            raw_loads[leg].contact_impulse_ns = imp;
            raw_loads[leg].contact_moment_nms = foot_pts[leg].sub(members[leg].center_m).cross(imp);
        }
        let rec_raw = cluster
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -g),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &raw_loads,
                    support_contacts: &[],
                },
                &mut ws,
                cx,
            )
            .expect("raw unbalanced solve");

        // Balanced solve via Davis--Yin support_contacts:
        let supports = [
            ClusterSupportContact {
                member: 0,
                point_m: foot_pts[0],
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.0,
                impulse_ns: Vec3::new(0.0, 0.0, 0.5 * weight_imp),
            },
            ClusterSupportContact {
                member: 1,
                point_m: foot_pts[1],
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.0,
                impulse_ns: Vec3::ZERO,
            },
            ClusterSupportContact {
                member: 2,
                point_m: foot_pts[2],
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.0,
                impulse_ns: Vec3::new(0.0, 0.0, 0.5 * weight_imp),
            },
            ClusterSupportContact {
                member: 3,
                point_m: foot_pts[3],
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.0,
                impulse_ns: Vec3::ZERO,
            },
        ];
        let rec_bal = cluster
            .solve(
                &ClusterStepLoad {
                    dt_s: dt,
                    gravity_body_mps2: Vec3::new(0.0, 0.0, -g),
                    angular_velocity_body_radps: Vec3::ZERO,
                    member_loads: &[],
                    support_contacts: &supports,
                },
                &mut ws,
                cx,
            )
            .expect("balanced solve");

        assert!(rec_bal.support_balance.is_some());
        assert!(rec_bal.max_nodal_force_residual_ns < 1e-11);
        assert!(rec_bal.max_nodal_moment_residual_nms < 1e-11);
        assert!(
            rec_bal.max_utilization < 0.65 * rec_raw.max_utilization,
            "Davis--Yin support balance must slash peak fictitious bond stress: raw {} -> balanced {}",
            rec_raw.max_utilization,
            rec_bal.max_utilization
        );
    });
}

#[test]
fn node_bond_permutation_and_so3_rotation_invariance() {
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let card = BondStrengthCard {
        tensile_strength_pa: 2e5,
        shear_to_tensile_ratio: 0.75,
    };

    let members = [
        BondMember::from_box(Vec3::new(0.0, 0.0, 0.0), 3.0, Vec3::new(0.5, 0.4, 0.3)),
        BondMember::from_box(Vec3::new(1.0, 0.0, 0.0), 2.5, Vec3::new(0.4, 0.5, 0.3)),
        BondMember::from_box(Vec3::new(1.0, 1.0, 0.0), 4.0, Vec3::new(0.5, 0.5, 0.4)),
        BondMember::from_box(Vec3::new(0.0, 1.0, 0.0), 3.5, Vec3::new(0.3, 0.4, 0.5)),
        BondMember::from_box(Vec3::new(1.0, 1.0, 1.0), 2.0, Vec3::new(0.3, 0.3, 0.6)),
    ];
    let bonds = [
        BondEdge { a: 0, b: Some(1), anchor_m: Vec3::new(0.5, 0.0, 0.0), area_m2: 0.12, strength: card },
        BondEdge { a: 1, b: Some(2), anchor_m: Vec3::new(1.0, 0.5, 0.0), area_m2: 0.15, strength: card },
        BondEdge { a: 2, b: Some(3), anchor_m: Vec3::new(0.5, 1.0, 0.0), area_m2: 0.14, strength: card },
        BondEdge { a: 3, b: Some(0), anchor_m: Vec3::new(0.0, 0.5, 0.0), area_m2: 0.11, strength: card },
        BondEdge { a: 2, b: Some(4), anchor_m: Vec3::new(1.0, 1.0, 0.5), area_m2: 0.10, strength: card },
    ];
    let loads = [
        MemberExternalLoad { contact_impulse_ns: Vec3::new(8.0, -5.0, 12.0), contact_moment_nms: Vec3::new(1.0, -2.0, 0.5) },
        MemberExternalLoad::default(),
        MemberExternalLoad::default(),
        MemberExternalLoad { contact_impulse_ns: Vec3::new(-3.0, 7.0, -4.0), contact_moment_nms: Vec3::ZERO },
        MemberExternalLoad { contact_impulse_ns: Vec3::new(2.0, 4.0, -9.0), contact_moment_nms: Vec3::new(-0.5, 1.2, 0.8) },
    ];
    let omega = Vec3::new(1.1, -0.7, 2.3);
    let grav = Vec3::new(0.0, 0.0, -9.81);

    let mut ws1 = BondEquilibriumWorkspace::new();
    let mut ws2 = BondEquilibriumWorkspace::new();

    with_cx(&gate, |cx| {
        let base_c = CachedClusterEquilibrium::build(&members, &bonds, cfg, cx).expect("base");
        base_c
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: grav,
                    angular_velocity_body_radps: omega,
                    member_loads: &loads,
                    support_contacts: &[],
                },
                &mut ws1,
                cx,
            )
            .expect("solve base");
        let base_etas: Vec<f64> = ws1.bond_wrenches().iter().map(|w| w.utilization).collect();

        // 1. Arbitrary node & bond index permutation + flipped bond endpoints (a <-> b).
        let node_perm = [3usize, 0, 4, 1, 2]; // old_idx -> new_idx
        let mut perm_members = [members[0]; 5];
        let mut perm_loads = [MemberExternalLoad::default(); 5];
        for (old_i, &new_i) in node_perm.iter().enumerate() {
            perm_members[new_i] = members[old_i];
            perm_loads[new_i] = loads[old_i];
        }
        let bond_order = [4usize, 2, 0, 3, 1];
        let perm_bonds: Vec<BondEdge> = bond_order
            .iter()
            .enumerate()
            .map(|(k, &old_e)| {
                let mut e = bonds[old_e];
                let na = node_perm[e.a];
                let nb = e.b.map(|j| node_perm[j]);
                if k % 2 == 1 {
                    e.a = nb.unwrap();
                    e.b = Some(na);
                } else {
                    e.a = na;
                    e.b = nb;
                }
                e
            })
            .collect();
        let perm_c =
            CachedClusterEquilibrium::build(&perm_members, &perm_bonds, cfg, cx).expect("perm");
        perm_c
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: grav,
                    angular_velocity_body_radps: omega,
                    member_loads: &perm_loads,
                    support_contacts: &[],
                },
                &mut ws2,
                cx,
            )
            .expect("solve perm");
        for (slot, &old_e) in bond_order.iter().enumerate() {
            let diff = (ws2.bond_wrenches()[slot].utilization - base_etas[old_e]).abs();
            assert!(
                diff < 1e-11,
                "permutation invariance violated on bond {old_e}: diff {diff}"
            );
        }

        // 2. Global SO(3) rigid rotation invariance.
        let axis_raw = Vec3::new(-0.4, 0.8, 0.45);
        let axis = axis_raw.scale(1.0 / norm(axis_raw));
        let angle = 0.93;
        let rot_members: Vec<BondMember> = members
            .iter()
            .map(|m| BondMember {
                center_m: rotate_axis_angle(m.center_m, axis, angle),
                mass_kg: m.mass_kg,
                inertia_kg_m2: rotate_inertia(&m.inertia_kg_m2, axis, angle),
            })
            .collect();
        let rot_bonds: Vec<BondEdge> = bonds
            .iter()
            .map(|b| BondEdge {
                anchor_m: rotate_axis_angle(b.anchor_m, axis, angle),
                ..*b
            })
            .collect();
        let rot_loads: Vec<MemberExternalLoad> = loads
            .iter()
            .map(|l| MemberExternalLoad {
                contact_impulse_ns: rotate_axis_angle(l.contact_impulse_ns, axis, angle),
                contact_moment_nms: rotate_axis_angle(l.contact_moment_nms, axis, angle),
            })
            .collect();
        let rot_c =
            CachedClusterEquilibrium::build(&rot_members, &rot_bonds, cfg, cx).expect("rot");
        rot_c
            .solve(
                &ClusterStepLoad {
                    dt_s: 0.01,
                    gravity_body_mps2: rotate_axis_angle(grav, axis, angle),
                    angular_velocity_body_radps: rotate_axis_angle(omega, axis, angle),
                    member_loads: &rot_loads,
                    support_contacts: &[],
                },
                &mut ws2,
                cx,
            )
            .expect("solve rot");
        for (e, &base_eta) in base_etas.iter().enumerate() {
            let diff = (ws2.bond_wrenches()[e].utilization - base_eta).abs();
            assert!(
                diff < 1e-11,
                "SO(3) invariance violated on bond {e}: diff {diff}"
            );
        }
    });
}

#[test]
fn zero_warm_step_allocations_zero_strength_bonds_refusals_budgets_and_cancellation() {
    let gate = CancelGate::new();
    let cfg = BondEquilibriumConfig::default();
    let card = BondStrengthCard::isotropic(1e6);

    let members = [
        BondMember::from_box(Vec3::new(0.0, 0.0, 0.5), 4.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(1.0, 0.0, 0.5), 4.0, Vec3::new(0.4, 0.4, 1.0)),
        BondMember::from_box(Vec3::new(0.5, 0.0, 1.5), 4.0, Vec3::new(1.2, 0.4, 0.4)),
    ];
    let bonds = [
        BondEdge { a: 0, b: None, anchor_m: Vec3::new(0.0, 0.0, 0.0), area_m2: 0.16, strength: card },
        BondEdge { a: 1, b: None, anchor_m: Vec3::new(1.0, 0.0, 0.0), area_m2: 0.16, strength: card },
        BondEdge { a: 0, b: Some(2), anchor_m: Vec3::new(0.0, 0.0, 1.0), area_m2: 0.16, strength: card },
        BondEdge { a: 1, b: Some(2), anchor_m: Vec3::new(1.0, 0.0, 1.0), area_m2: 0.16, strength: card },
        // Zero-strength bond (area == 0): must fail immediately without creating a singular row!
        BondEdge { a: 0, b: Some(1), anchor_m: Vec3::new(0.5, 0.0, 0.5), area_m2: 0.0, strength: card },
    ];

    with_cx(&gate, |cx| {
        let cluster = CachedClusterEquilibrium::build(&members, &bonds, cfg, cx).expect("arch");
        let mut ws = BondEquilibriumWorkspace::new();
        ws.reserve_for(&cluster, 4);

        let supports = [
            ClusterSupportContact {
                member: 0,
                point_m: Vec3::new(0.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_ns: Vec3::new(0.0, 0.0, 0.5),
            },
            ClusterSupportContact {
                member: 1,
                point_m: Vec3::new(1.0, 0.0, 0.0),
                normal: Vec3::new(0.0, 0.0, 1.0),
                friction_mu: 0.5,
                impulse_ns: Vec3::new(0.0, 0.0, 0.5),
            },
        ];
        let step_load = ClusterStepLoad {
            dt_s: 0.01,
            gravity_body_mps2: Vec3::new(0.0, 0.0, -9.81),
            angular_velocity_body_radps: Vec3::ZERO,
            member_loads: &[],
            support_contacts: &supports,
        };

        // Warm-up + 10 zero-allocation solves + bitwise determinism check.
        let r0 = cluster.solve(&step_load, &mut ws, cx).expect("warm-up");
        assert!(ws.bond_wrenches()[4].ruptured);
        assert!(ws.bond_wrenches()[4].utilization.is_infinite());
        assert!(ws.failed_bonds().contains(&4));
        let snap = ws.bond_wrenches().to_vec();

        let (r_last, allocs) = count_allocs(|| {
            let mut rec = r0;
            for _ in 0..10 {
                rec = cluster.solve(&step_load, &mut ws, cx).expect("warm solve");
            }
            rec
        });
        assert_eq!(
            allocs, 0,
            "CachedClusterEquilibrium::solve must perform 0 heap allocations on warm substeps"
        );
        assert_eq!(r0, r_last);
        assert_eq!(ws.bond_wrenches(), snap.as_slice());

        // Refusal 1: disconnected network returns IllConditionedNetwork.
        let disc_bonds = [
            BondEdge { a: 0, b: None, anchor_m: Vec3::ZERO, area_m2: 0.16, strength: card },
            BondEdge { a: 1, b: Some(2), anchor_m: Vec3::new(0.75, 0.0, 1.0), area_m2: 0.16, strength: card },
        ];
        assert!(matches!(
            CachedClusterEquilibrium::build(&members, &disc_bonds, cfg, cx),
            Err(BondEquilibriumError::IllConditionedNetwork { .. })
        ));

        // Refusal 2: dense clique exceeding `max_fill_links` budget refuses cleanly.
        let n_clique = 8usize;
        let clique_m: Vec<BondMember> = (0..n_clique)
            .map(|i| {
                BondMember::from_sphere(
                    Vec3::new((i as f64) * 0.5, ((i * i) as f64) * 0.1, 0.0),
                    1.0,
                    0.1,
                )
            })
            .collect();
        let mut clique_b = Vec::new();
        clique_b.push(BondEdge {
            a: 0,
            b: None,
            anchor_m: Vec3::ZERO,
            area_m2: 0.1,
            strength: card,
        });
        for i in 0..n_clique {
            for j in (i + 1)..n_clique {
                clique_b.push(BondEdge {
                    a: i,
                    b: Some(j),
                    anchor_m: clique_m[i].center_m.add(clique_m[j].center_m).scale(0.5),
                    area_m2: 0.1,
                    strength: card,
                });
            }
        }
        let tight_fill = BondEquilibriumConfig {
            max_fill_links: 5,
            ..cfg
        };
        assert!(matches!(
            CachedClusterEquilibrium::build(&clique_m, &clique_b, tight_fill, cx),
            Err(BondEquilibriumError::BudgetExceeded {
                what: "factor_fill_links",
                ..
            })
        ));
    });

    // Refusal 3: pre-cancelled `Cx` returns `Cancelled`.
    gate.request();
    with_cx(&gate, |cancelled_cx| {
        assert_eq!(
            CachedClusterEquilibrium::build(&members, &bonds, cfg, cancelled_cx).unwrap_err(),
            BondEquilibriumError::Cancelled
        );
    });
}
