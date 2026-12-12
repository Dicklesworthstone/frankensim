//! Gauntlet G0/G2/G3 integration tests for opt-in `[M]` Moonshot barrier-free
//! Augmented Lagrangian IPC (`feature = "ipc-al"`, `bead frankensim-mujoco-robotics-k6d9k.39`).

#![cfg(feature = "ipc-al")]
#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_contact::ipc_al::{
    ActiveContactPair, CcdGapMode, ContactPair, DEFAULT_DELTA_CAP_M, DEFAULT_FRICTION_V_EPS_MPS,
    FlexDim, FrictionRegularization, IPC_AL_NO_CLAIM_CONTRACT, IpcAdhesionBodySpec,
    IpcAdhesionConfig, IpcAdhesionGeomSpec, IpcAdhesionSide, IpcAlConfig, IpcAlError, IpcAlState,
    IpcAlStepParams, IpcAlWarmStart, ParentJointKind, ParentJointSpec, RigidGeom, RodEdgeSpec,
    SmoothElasticModel, VertexAttachment, ZeroElasticModel, advance_point_no_fma,
    build_pair_adhesion_params, ccd_advance_pair, decayed_penalty_scale, deduplicate_seam_pairs,
    evaluate_lagged_friction_with_adhesion, evaluate_pair_gap, friction_mollifier_f1,
    ipc_adhesion_force_and_stiffness, ipc_vertex_dual_areas, merge_active_set, pair_ccd_standoff,
    pair_standoff, prune_flex_flex_candidates, rod_twist_torque, segment_rigid_geom_distance,
    step_al_ipc, step_al_ipc_with_adhesion, update_dual_multipliers, validate_vertex_attachments,
};
use fs_math::det;
use fs_sparse::Coo;

fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vnorm(a: [f64; 3]) -> f64 {
    det::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
}

/// Hookean spring network with exact Gauss--Newton PSD tangent stiffness.
struct SpringNetwork {
    springs: Vec<(usize, usize, f64, f64)>,
}

impl SmoothElasticModel for SpringNetwork {
    fn accumulate_elastic(
        &self,
        positions: &[[f64; 3]],
        vert_to_dof: &[Option<usize>],
        energy: &mut f64,
        grad: &mut [f64],
        hess_coo: &mut Coo,
    ) {
        for &(a, b, rest_len, stiffness) in &self.springs {
            let diff = vsub(positions[b], positions[a]);
            let cur_len = vnorm(diff);
            if rest_len == 0.0_f64 {
                *energy += 0.5_f64 * stiffness * (cur_len * cur_len);
                for (p, sp) in [(a, -1.0_f64), (b, 1.0_f64)] {
                    let Some(bp) = vert_to_dof[p] else {
                        continue;
                    };
                    for (k, &dk) in diff.iter().enumerate() {
                        grad[bp + k] += sp * stiffness * dk;
                    }
                    for (q, sq) in [(a, -1.0_f64), (b, 1.0_f64)] {
                        let Some(bq) = vert_to_dof[q] else {
                            continue;
                        };
                        let val = sp * sq * stiffness;
                        for k in 0..3 {
                            hess_coo.push(bp + k, bq + k, val);
                        }
                    }
                }
                continue;
            }
            if cur_len < 1.0e-12_f64 {
                continue;
            }
            let dir = [diff[0] / cur_len, diff[1] / cur_len, diff[2] / cur_len];
            let stretch = cur_len - rest_len;
            *energy += 0.5_f64 * stiffness * (stretch * stretch);
            let kt = (stiffness * stretch / cur_len).max(0.0_f64);
            let k_axial_diff = stiffness - kt;
            for (p, sp) in [(a, -1.0_f64), (b, 1.0_f64)] {
                let Some(bp) = vert_to_dof[p] else {
                    continue;
                };
                for (k, &dk) in dir.iter().enumerate() {
                    grad[bp + k] += sp * stiffness * stretch * dk;
                }
                for (q, sq) in [(a, -1.0_f64), (b, 1.0_f64)] {
                    let Some(bq) = vert_to_dof[q] else {
                        continue;
                    };
                    let s_pq = sp * sq;
                    for r in 0..3 {
                        for c in 0..3 {
                            let diag_term = if r == c { kt } else { 0.0_f64 };
                            let kij = k_axial_diff * (dir[r] * dir[c]) + diag_term;
                            if kij != 0.0_f64 {
                                hess_coo.push(bp + r, bq + c, s_pq * kij);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Hooked discrete Euler--Bernoulli cantilever beam model for the snap-fit latch test.
struct HookedCantileverModel {
    seg_len: f64,
    z_profile: [f64; 5],
    k_axial: f64,
    k_bend: f64,
}

impl SmoothElasticModel for HookedCantileverModel {
    fn accumulate_elastic(
        &self,
        positions: &[[f64; 3]],
        vert_to_dof: &[Option<usize>],
        energy: &mut f64,
        grad: &mut [f64],
        hess_coo: &mut Coo,
    ) {
        let n = self.z_profile.len();
        for i in 0..(n - 1) {
            let a = i;
            let b = i + 1;
            let dx = positions[b][0] - positions[a][0] - self.seg_len;
            let dy = positions[b][1] - positions[a][1];
            *energy += 0.5_f64 * self.k_axial * (dx * dx + dy * dy);
            for (p, sp) in [(a, -1.0_f64), (b, 1.0_f64)] {
                let Some(bp) = vert_to_dof[p] else {
                    continue;
                };
                grad[bp] += sp * self.k_axial * dx;
                grad[bp + 1] += sp * self.k_axial * dy;
                for (q, sq) in [(a, -1.0_f64), (b, 1.0_f64)] {
                    let Some(bq) = vert_to_dof[q] else {
                        continue;
                    };
                    let val = sp * sq * self.k_axial;
                    hess_coo.push(bp, bq, val);
                    hess_coo.push(bp + 1, bq + 1, val);
                }
            }
        }
        let w: [f64; 5] = core::array::from_fn(|i| positions[i][2] - self.z_profile[i]);
        // Clamped root slope constraint w[1] - w[0] = 0.
        let k_root = 4.0_f64 * self.k_bend;
        let root_slope = w[1] - w[0];
        *energy += 0.5_f64 * k_root * (root_slope * root_slope);
        if let Some(b1) = vert_to_dof[1] {
            grad[b1 + 2] += k_root * root_slope;
            hess_coo.push(b1 + 2, b1 + 2, k_root);
        }
        // Interior discrete bending curvature w[i - 1] - 2 w[i] + w[i + 1] = 0.
        for i in 1..(n - 1) {
            let curv = w[i - 1] - 2.0_f64 * w[i] + w[i + 1];
            *energy += 0.5_f64 * self.k_bend * (curv * curv);
            let stencil = [(i - 1, 1.0_f64), (i, -2.0_f64), (i + 1, 1.0_f64)];
            for (p, wp) in stencil {
                let Some(bp) = vert_to_dof[p] else {
                    continue;
                };
                grad[bp + 2] += self.k_bend * wp * curv;
                for (q, wq) in stencil {
                    let Some(bq) = vert_to_dof[q] else {
                        continue;
                    };
                    hess_coo.push(bp + 2, bq + 2, self.k_bend * (wp * wq));
                }
            }
        }
    }
}

fn slide_pinned(body_id: usize, joint_id: usize) -> VertexAttachment {
    VertexAttachment::Pinned {
        body_id,
        parent_chain: vec![ParentJointSpec {
            joint_id,
            kind: ParentJointKind::Slide,
        }],
    }
}

fn static_pinned(body_id: usize) -> VertexAttachment {
    VertexAttachment::Pinned {
        body_id,
        parent_chain: vec![ParentJointSpec {
            joint_id: 0,
            kind: ParentJointKind::Static,
        }],
    }
}

#[test]
fn g2_1d_cable_crossing_midsurface_and_physical_standoff() {
    let r = 0.0025_f64;
    let delta = 2.0_f64 * r;
    let model = SpringNetwork {
        springs: vec![
            (0, 1, 0.0_f64, 200.0_f64),
            (1, 2, 0.0_f64, 200.0_f64),
            (3, 4, 0.0_f64, 200.0_f64),
            (4, 5, 0.0_f64, 200.0_f64),
        ],
    };
    let body_ids = [0_usize, 0, 0, 1, 1, 1];
    let body_dims = [FlexDim::Rod1D, FlexDim::Rod1D];
    let masses = [0.0_f64, 0.005_f64, 0.0_f64, 0.0_f64, 0.005_f64, 0.0_f64];
    let radii = [r; 6];
    let attachments = [
        slide_pinned(1, 1),
        VertexAttachment::FreeWorld,
        slide_pinned(2, 2),
        slide_pinned(3, 3),
        VertexAttachment::FreeWorld,
        slide_pinned(4, 4),
    ];
    let candidates = [
        ContactPair::EdgeEdge {
            edge_a: [0, 1],
            edge_b: [3, 4],
        },
        ContactPair::EdgeEdge {
            edge_a: [0, 1],
            edge_b: [4, 5],
        },
        ContactPair::EdgeEdge {
            edge_a: [1, 2],
            edge_b: [3, 4],
        },
        ContactPair::EdgeEdge {
            edge_a: [1, 2],
            edge_b: [4, 5],
        },
    ];
    let f_ext = [
        [0.0_f64; 3],
        [0.0_f64, 0.0_f64, -0.8_f64],
        [0.0_f64; 3],
        [0.0_f64; 3],
        [0.0_f64, 0.0_f64, 0.8_f64],
        [0.0_f64; 3],
    ];

    for (mode, cushion) in [
        (CcdGapMode::Midsurface, 0.0_f64),
        (CcdGapMode::PhysicalRodSurface, 1.0e-4_f64),
    ] {
        let cfg = IpcAlConfig {
            omega_sq: 5.0e6_f64,
            ccd_gap_mode: mode,
            rod_al_cushion_m: cushion,
            max_outer_iters: 14,
            condim: 1,
            ..IpcAlConfig::default()
        };
        assert!(
            (pair_standoff(candidates[0], &radii, &body_ids, &body_dims, &cfg) - (delta + cushion))
                .abs()
                <= 1.0e-15_f64
        );

        let mut x = [
            [-0.04_f64, 0.0_f64, 0.004_f64],
            [0.0_f64, 0.0_f64, 0.004_f64],
            [0.04_f64, 0.0_f64, 0.004_f64],
            [0.0_f64, -0.04_f64, -0.004_f64],
            [0.0_f64, 0.0_f64, -0.004_f64],
            [0.0_f64, 0.04_f64, -0.004_f64],
        ];
        let mut v = [[0.0_f64; 3]; 6];
        let mut state = IpcAlState::new(6);
        let mut saw_seam_dedup = false;

        for step in 0..40_usize {
            let z_pull = 0.004_f64 - 0.00018_f64 * ((step + 1) as f64);
            let mut targets = x;
            targets[0][2] = z_pull;
            targets[2][2] = z_pull;
            targets[3][2] = -z_pull;
            targets[5][2] = -z_pull;

            let params = IpcAlStepParams {
                body_ids: &body_ids,
                body_dims: &body_dims,
                masses: &masses,
                radii: &radii,
                attachments: &attachments,
                geoms: &[],
                candidates: &candidates,
                pinned_targets: Some(&targets),
                external_forces: Some(&f_ext),
                vertex_damping: 0.0_f64,
                rod_edges: &[],
                rod_twist_damping: 0.0_f64,
                dt: 0.001_f64,
                config: &cfg,
            };
            let rep = step_al_ipc(
                &model,
                &params,
                &mut x,
                &mut v,
                &mut [],
                &mut [],
                &mut state,
            )
            .expect("cable crossing step");
            assert!(
                rep.min_ccd_gap_m > 0.0_f64,
                "mode={mode:?} step={step}: min_ccd_gap_m={} <= 0",
                rep.min_ccd_gap_m
            );
            assert!(
                rep.min_geom_dist_m >= delta - 2.0e-4_f64,
                "mode={mode:?} step={step}: centerline distance {} violated r1+r2={delta}",
                rep.min_geom_dist_m
            );
            if rep.deduped_duplicates == 3 {
                saw_seam_dedup = true;
            }
            assert_eq!(rep.active_pairs, 4, "all 4 duplicates retained for CCD");
        }
        assert!(
            saw_seam_dedup,
            "4 crossing edges should dedup to 1 live rep"
        );
        assert!(
            x[0][2] < x[3][2],
            "pinned endpoints must pull past each other"
        );
        assert!(
            x[1][2] > x[4][2],
            "cable centers must not cross through each other"
        );
    }
}

#[test]
fn g2_1d_overhand_knot_tightening_self_contact() {
    let r = 0.002_f64;
    let delta = 2.0_f64 * r;
    let n_v = 13_usize;
    let mut x = vec![[0.0_f64; 3]; n_v];
    for (i, slot) in x.iter_mut().enumerate().take(n_v - 1).skip(1) {
        let u = ((i - 1) as f64) / ((n_v - 3) as f64);
        let t = -2.5_f64 + 5.0_f64 * u;
        *slot = [
            0.014_f64 * (det::sin(t) + 1.8_f64 * det::sin(2.0_f64 * t)),
            0.014_f64 * (det::cos(t) - 1.8_f64 * det::cos(2.0_f64 * t)),
            0.007_f64 * det::sin(3.0_f64 * t),
        ];
    }
    x[0] = [x[1][0] - 0.02_f64, x[1][1], x[1][2]];
    x[n_v - 1] = [x[n_v - 2][0] + 0.02_f64, x[n_v - 2][1], x[n_v - 2][2]];

    let mut springs = Vec::new();
    for i in 0..(n_v - 1) {
        let rest_len = vnorm(vsub(x[i + 1], x[i]));
        springs.push((i, i + 1, rest_len, 180.0_f64));
    }
    let model = SpringNetwork { springs };

    let mut candidates = Vec::new();
    for i in 0..(n_v - 1) {
        for j in (i + 2)..(n_v - 1) {
            candidates.push(ContactPair::EdgeEdge {
                edge_a: [i, i + 1],
                edge_b: [j, j + 1],
            });
        }
    }
    let body_ids = vec![0_usize; n_v];
    let body_dims = [FlexDim::Rod1D];
    let mut masses = vec![0.003_f64; n_v];
    masses[0] = 0.0_f64;
    masses[n_v - 1] = 0.0_f64;
    let radii = vec![r; n_v];
    let mut attachments = vec![VertexAttachment::FreeWorld; n_v];
    attachments[0] = slide_pinned(1, 1);
    attachments[n_v - 1] = slide_pinned(2, 2);

    let cfg = IpcAlConfig {
        omega_sq: 2.0e6_f64,
        ccd_gap_mode: CcdGapMode::Midsurface,
        max_outer_iters: 10,
        condim: 1,
        ..IpcAlConfig::default()
    };
    let mut v = vec![[0.0_f64; 3]; n_v];
    let mut state = IpcAlState::new(n_v);
    let span0 = x[n_v - 1][0] - x[0][0];
    let mut min_cl = f64::INFINITY;
    let mut peak_lambda = 0.0_f64;

    for step in 0..45_usize {
        let mut targets = x.clone();
        targets[0][0] -= 0.0007_f64;
        targets[n_v - 1][0] += 0.0007_f64;
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &[],
            candidates: &candidates,
            pinned_targets: Some(&targets),
            external_forces: None,
            vertex_damping: 0.08_f64,
            rod_edges: &[],
            rod_twist_damping: 0.0_f64,
            dt: 0.001_f64,
            config: &cfg,
        };
        let rep = step_al_ipc(
            &model,
            &params,
            &mut x,
            &mut v,
            &mut [],
            &mut [],
            &mut state,
        )
        .expect("overhand knot step");
        assert!(
            rep.min_ccd_gap_m > 0.0_f64,
            "knot step {step} interpenetrated: {}",
            rep.min_ccd_gap_m
        );
        min_cl = min_cl.min(rep.min_geom_dist_m);
        peak_lambda = peak_lambda.max(rep.total_lambda);
    }
    let span1 = x[n_v - 1][0] - x[0][0];
    assert!(span1 > span0 + 0.05_f64, "tails must tighten knot");
    assert!(
        min_cl >= 0.9_f64 * delta,
        "knot collapsed below physical diameter: {min_cl} vs {delta}"
    );
    assert!(
        peak_lambda > 0.1_f64,
        "knot self-contact must develop positive normal load, got {peak_lambda}"
    );
}

#[test]
fn g2_1d_rod_rolling_and_twisting_under_oblique_floor_drag() {
    let r = 0.005_f64;
    let e_vec = [0.0_f64, 0.04_f64, 0.0_f64];
    let floor_n = [0.0_f64, 0.0_f64, 1.0_f64];

    // Direct sign check: dragging +y rod in +x yields floor friction f_t = (-1, 0, 0),
    // which must produce positive +y axial torque (+r * 1.0) so the rod rolls in +x.
    let tau_pos = rod_twist_torque(e_vec, floor_n, [-1.0_f64, 0.0_f64, 0.0_f64], r, 1.0_f64);
    let tau_neg = rod_twist_torque(e_vec, floor_n, [-1.0_f64, 0.0_f64, 0.0_f64], r, -1.0_f64);
    let tau_axial = rod_twist_torque(e_vec, floor_n, [0.0_f64, -1.0_f64, 0.0_f64], r, 1.0_f64);
    assert!((tau_pos - r).abs() <= 1.0e-15_f64);
    assert!((tau_neg + r).abs() <= 1.0e-15_f64);
    assert!(tau_axial.abs() <= 1.0e-15_f64);

    // Dynamic oblique floor drag of a circular solid-cylinder 1D rod.
    let total_mass = 0.02_f64;
    let half_mass = 0.5_f64 * total_mass;
    let i_polar = 0.5_f64 * total_mass * r * r;
    let g = 9.81_f64;
    let speed0 = 0.2_f64;
    let angle = PI / 6.0_f64;
    let vx0 = speed0 * det::cos(angle);
    let vy0 = speed0 * det::sin(angle);

    let model = SpringNetwork {
        springs: vec![(0, 1, 0.04_f64, 2000.0_f64)],
    };
    let geoms = [RigidGeom::Plane {
        point: [0.0_f64; 3],
        normal: floor_n,
    }];
    let candidates = [ContactPair::EdgeGeom {
        edge: [0, 1],
        geom: 0,
    }];
    let body_ids = [0_usize, 0];
    let body_dims = [FlexDim::Rod1D];
    let masses = [half_mass, half_mass];
    let radii = [r, r];
    let attachments = [VertexAttachment::FreeWorld, VertexAttachment::FreeWorld];
    let rod_edges = [RodEdgeSpec {
        v0: 0,
        v1: 1,
        twist_dof: 0,
        radius_m: r,
        chain_sign: 1.0_f64,
        polar_inertia: i_polar,
    }];
    let f_ext = [
        [0.0_f64, 0.0_f64, -half_mass * g],
        [0.0_f64, 0.0_f64, -half_mass * g],
    ];
    let cfg = IpcAlConfig {
        omega_sq: 5.0e7_f64,
        condim: 3,
        friction_coeff: 0.5_f64,
        friction_v_eps_mps: DEFAULT_FRICTION_V_EPS_MPS,
        friction_regularization: FrictionRegularization::SmoothC1Mollifier,
        max_outer_iters: 8,
        ..IpcAlConfig::default()
    };

    let mut x = [[0.0_f64, -0.02_f64, r], [0.0_f64, 0.02_f64, r]];
    let mut v = [[vx0, vy0, 0.0_f64], [vx0, vy0, 0.0_f64]];
    let mut theta = [0.0_f64];
    let mut theta_vel = [0.0_f64];
    let mut state = IpcAlState::new(2);
    let mut peak_torque = 0.0_f64;

    for step in 0..200_usize {
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &geoms,
            candidates: &candidates,
            pinned_targets: None,
            external_forces: Some(&f_ext),
            vertex_damping: 0.0_f64,
            rod_edges: &rod_edges,
            rod_twist_damping: 0.0_f64,
            dt: 0.0005_f64,
            config: &cfg,
        };
        let rep = step_al_ipc(
            &model,
            &params,
            &mut x,
            &mut v,
            &mut theta,
            &mut theta_vel,
            &mut state,
        )
        .expect("rod rolling step");
        assert!(rep.min_ccd_gap_m > 0.0_f64, "step {step} penetrated floor");
        peak_torque = peak_torque.max(rep.max_rod_twist_torque);
    }

    let vx_end = 0.5_f64 * (v[0][0] + v[1][0]);
    let vy_end = 0.5_f64 * (v[0][1] + v[1][1]);
    let expected_vx = (2.0_f64 / 3.0_f64) * vx0;
    let slip_x = (vx_end - r * theta_vel[0]).abs();
    assert!(
        peak_torque > 0.0_f64,
        "friction must inject axial twist torque"
    );
    assert!(
        theta_vel[0] > 0.0_f64 && theta[0] > 0.0_f64,
        "rod must roll in +x"
    );
    assert!(
        slip_x <= 2.0e-3_f64,
        "rod did not settle into pure rolling: vx={vx_end}, r*w={}, slip={slip_x}",
        r * theta_vel[0]
    );
    assert!(
        (vx_end - expected_vx).abs() / expected_vx <= 0.03_f64,
        "rolling velocity {vx_end} deviated from solid-cylinder (2/3)*vx0={expected_vx}"
    );
    assert!(
        vy_end.abs() < 5.0e-3_f64,
        "axial sliding component must be damped by floor friction, got vy={vy_end}"
    );
}

#[test]
fn g2_2d_cloth_fold_midsurface_gap_and_delta_cap() {
    let cfg = IpcAlConfig {
        omega_sq: 2.0e6_f64,
        delta_cap_m: DEFAULT_DELTA_CAP_M,
        max_outer_iters: 10,
        condim: 1,
        ..IpcAlConfig::default()
    };
    let pair = ContactPair::VertexTriangle {
        vertex: 3,
        tri: [0, 1, 2],
    };
    let body_ids = [0_usize, 0, 0, 0];
    let body_dims = [FlexDim::Shell2D];
    let thick_radii = [0.005_f64; 4]; // 5 mm thick shell > 1 mm cap
    let thin_radii = [0.0004_f64; 4]; // 0.4 mm silk < 1 mm cap

    assert!(
        (pair_standoff(pair, &thick_radii, &body_ids, &body_dims, &cfg) - DEFAULT_DELTA_CAP_M)
            .abs()
            <= 1.0e-15_f64
    );
    assert!(
        (pair_standoff(pair, &thin_radii, &body_ids, &body_dims, &cfg) - 0.0004_f64).abs()
            <= 1.0e-15_f64
    );
    assert_eq!(
        pair_ccd_standoff(
            pair,
            &thick_radii,
            &body_ids,
            &body_dims,
            CcdGapMode::PhysicalRodSurface
        ),
        0.0_f64,
        "2D cloth flex radii must NEVER be subtracted from CCD gap"
    );

    // Dynamic tight fold: vertex starts at z = 3 mm < r1 + r2 = 10 mm, moving downward fast.
    let mut x = [
        [-0.02_f64, -0.02_f64, 0.0_f64],
        [0.02_f64, -0.02_f64, 0.0_f64],
        [0.0_f64, 0.025_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 0.003_f64],
    ];
    let mut v = [
        [0.0_f64; 3],
        [0.0_f64; 3],
        [0.0_f64; 3],
        [0.0_f64, 0.0_f64, -0.6_f64],
    ];
    let masses = [0.0_f64, 0.0_f64, 0.0_f64, 0.002_f64];
    let attachments = [
        static_pinned(0),
        static_pinned(0),
        static_pinned(0),
        VertexAttachment::FreeWorld,
    ];
    let f_ext = [
        [0.0_f64; 3],
        [0.0_f64; 3],
        [0.0_f64; 3],
        [0.0_f64, 0.0_f64, -0.02_f64],
    ];
    let mut state = IpcAlState::new(4);
    for step in 0..30_usize {
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &thick_radii,
            attachments: &attachments,
            geoms: &[],
            candidates: &[pair],
            pinned_targets: None,
            external_forces: Some(&f_ext),
            vertex_damping: 0.05_f64,
            rod_edges: &[],
            rod_twist_damping: 0.0_f64,
            dt: 0.001_f64,
            config: &cfg,
        };
        let rep = step_al_ipc(
            &ZeroElasticModel,
            &params,
            &mut x,
            &mut v,
            &mut [],
            &mut [],
            &mut state,
        )
        .expect("cloth fold step");
        assert!(
            rep.min_ccd_gap_m > 0.0_f64,
            "step {step} crossed midsurface"
        );
    }
    assert!(
        x[3][2] >= 0.0008_f64,
        "cloth fold must rest near 1 mm delta_cap, got {}",
        x[3][2]
    );
}

#[test]
fn g2_snap_fit_cantilever_latch_past_rigid_cam_detent() {
    let seg_len = 0.006_f64;
    let z_prof = [0.0095_f64, 0.0095_f64, 0.0095_f64, 0.0095_f64, 0.0055_f64];
    let x0_base = 0.008_f64;
    let cam_cx = 0.042_f64;
    let cam_cz = 0.004_f64;
    let cam_r = 0.004_f64;
    let cam_top = cam_cz + cam_r;

    let model = HookedCantileverModel {
        seg_len,
        z_profile: z_prof,
        k_axial: 2500.0_f64,
        k_bend: 160.0_f64,
    };
    let geoms = [RigidGeom::Capsule {
        a: [cam_cx, -0.02_f64, cam_cz],
        b: [cam_cx, 0.02_f64, cam_cz],
        radius: cam_r,
    }];
    let mut candidates = Vec::new();
    for v_idx in 0..5_usize {
        candidates.push(ContactPair::VertexGeom {
            vertex: v_idx,
            geom: 0,
        });
    }
    for e_idx in 0..4_usize {
        candidates.push(ContactPair::EdgeGeom {
            edge: [e_idx, e_idx + 1],
            geom: 0,
        });
    }
    let body_ids = [0_usize; 5];
    let body_dims = [FlexDim::Shell2D];
    let masses = [0.0_f64, 0.004_f64, 0.004_f64, 0.004_f64, 0.004_f64];
    let radii = [0.0008_f64; 5];
    let attachments = [
        slide_pinned(1, 1),
        VertexAttachment::FreeWorld,
        VertexAttachment::FreeWorld,
        VertexAttachment::FreeWorld,
        VertexAttachment::FreeWorld,
    ];
    let cfg = IpcAlConfig {
        omega_sq: 2.0e6_f64,
        max_outer_iters: 12,
        condim: 1,
        ..IpcAlConfig::default()
    };

    let mut x: [[f64; 3]; 5] =
        core::array::from_fn(|i| [x0_base + (i as f64) * seg_len, 0.0_f64, z_prof[i]]);
    let mut v = [[0.0_f64; 3]; 5];
    let mut state = IpcAlState::new(5);
    let mut peak_tip_z = z_prof[4];
    let mut global_min_gap = f64::INFINITY;

    for step in 0..115_usize {
        let frac = (((step + 1) as f64) / 65.0_f64).min(1.0_f64);
        let xb = x0_base + 0.020_f64 * frac;
        let mut targets = x;
        targets[0] = [xb, 0.0_f64, z_prof[0]];
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &geoms,
            candidates: &candidates,
            pinned_targets: Some(&targets),
            external_forces: None,
            vertex_damping: 0.35_f64,
            rod_edges: &[],
            rod_twist_damping: 0.0_f64,
            dt: 0.001_f64,
            config: &cfg,
        };
        let rep = step_al_ipc(
            &model,
            &params,
            &mut x,
            &mut v,
            &mut [],
            &mut [],
            &mut state,
        )
        .expect("snap-fit latch step");
        assert!(
            rep.min_ccd_gap_m > 0.0_f64,
            "step {step} penetrated cam detent"
        );
        global_min_gap = global_min_gap.min(rep.min_ccd_gap_m);
        peak_tip_z = peak_tip_z.max(x[4][2]);
    }
    assert!(global_min_gap > 0.0_f64);
    assert!(
        peak_tip_z > cam_top + 0.0005_f64,
        "latch tip must deflect over cam top {cam_top}, got peak_z={peak_tip_z}"
    );
    assert!(
        x[4][0] > cam_cx + cam_r,
        "latch tip must clear cam right side {}, got {}",
        cam_cx + cam_r,
        x[4][0]
    );
    assert!(
        x[4][2] < cam_top - 0.0005_f64,
        "latch tip must snap down behind cam top {cam_top}, got {}",
        x[4][2]
    );
}

#[test]
fn g3_mirror_symmetry_across_x_zero_with_reversed_pairs() {
    fn run_cloth_scene(
        mirror: bool,
        reverse_pairs: bool,
    ) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>) {
        let sx = if mirror { -1.0_f64 } else { 1.0_f64 };
        let mut x = vec![
            [sx * -0.02_f64, -0.02_f64, 0.0_f64],
            [sx * 0.02_f64, -0.02_f64, 0.0_f64],
            [sx * 0.02_f64, 0.02_f64, 0.0_f64],
            [sx * -0.02_f64, 0.02_f64, 0.0_f64],
            [sx * -0.008_f64, 0.002_f64, 0.0025_f64],
            [sx * 0.008_f64, 0.002_f64, 0.0025_f64],
        ];
        let mut v = vec![
            [0.0_f64; 3],
            [0.0_f64; 3],
            [0.0_f64; 3],
            [0.0_f64; 3],
            [sx * 0.06_f64, -0.02_f64, -0.45_f64],
            [sx * -0.06_f64, -0.02_f64, -0.45_f64],
        ];
        let mut candidates = vec![
            ContactPair::VertexTriangle {
                vertex: 4,
                tri: [0, 1, 2],
            },
            ContactPair::VertexTriangle {
                vertex: 4,
                tri: [0, 2, 3],
            },
            ContactPair::VertexTriangle {
                vertex: 5,
                tri: [0, 1, 2],
            },
            ContactPair::VertexTriangle {
                vertex: 5,
                tri: [0, 2, 3],
            },
        ];
        if reverse_pairs {
            candidates.reverse();
            for pair in &mut candidates {
                if let ContactPair::VertexTriangle { tri, .. } = pair {
                    tri.swap(0, 2);
                }
            }
        }
        let body_ids = [0_usize, 0, 0, 0, 1, 1];
        let body_dims = [FlexDim::Shell2D, FlexDim::Shell2D];
        let masses = [0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.002_f64, 0.002_f64];
        let radii = [0.002_f64; 6];
        let attachments = [
            static_pinned(0),
            static_pinned(0),
            static_pinned(0),
            static_pinned(0),
            VertexAttachment::FreeWorld,
            VertexAttachment::FreeWorld,
        ];
        let f_ext = [
            [0.0_f64; 3],
            [0.0_f64; 3],
            [0.0_f64; 3],
            [0.0_f64; 3],
            [0.0_f64, 0.0_f64, -0.03_f64],
            [0.0_f64, 0.0_f64, -0.03_f64],
        ];
        let model = SpringNetwork {
            springs: vec![(4, 5, 0.016_f64, 80.0_f64)],
        };
        let cfg = IpcAlConfig {
            omega_sq: 2.0e6_f64,
            condim: 3,
            friction_coeff: 0.35_f64,
            max_outer_iters: 10,
            pcg_tol: 1.0e-14_f64,
            ..IpcAlConfig::default()
        };
        let mut state = IpcAlState::new(6);
        for _ in 0..25_usize {
            let params = IpcAlStepParams {
                body_ids: &body_ids,
                body_dims: &body_dims,
                masses: &masses,
                radii: &radii,
                attachments: &attachments,
                geoms: &[],
                candidates: &candidates,
                pinned_targets: None,
                external_forces: Some(&f_ext),
                vertex_damping: 0.01_f64,
                rod_edges: &[],
                rod_twist_damping: 0.0_f64,
                dt: 0.001_f64,
                config: &cfg,
            };
            let rep = step_al_ipc(
                &model,
                &params,
                &mut x,
                &mut v,
                &mut [],
                &mut [],
                &mut state,
            )
            .expect("mirror step");
            assert!(rep.min_ccd_gap_m > 0.0_f64);
        }
        (x, v, state.warm_start.flexvert_lambda)
    }

    let (x_a, v_a, lam_a) = run_cloth_scene(false, false);
    let (x_b, v_b, lam_b) = run_cloth_scene(true, true);
    let mut max_pos_err = 0.0_f64;
    let mut max_vel_err = 0.0_f64;
    let mut max_lam_err = 0.0_f64;
    for i in 0..6_usize {
        max_pos_err = max_pos_err
            .max((x_a[i][0] + x_b[i][0]).abs())
            .max((x_a[i][1] - x_b[i][1]).abs())
            .max((x_a[i][2] - x_b[i][2]).abs());
        max_vel_err = max_vel_err
            .max((v_a[i][0] + v_b[i][0]).abs())
            .max((v_a[i][1] - v_b[i][1]).abs())
            .max((v_a[i][2] - v_b[i][2]).abs());
        max_lam_err = max_lam_err.max((lam_a[i] - lam_b[i]).abs());
    }
    assert!(
        max_pos_err <= 1.0e-12_f64,
        "mirror position error {max_pos_err:.3e} > 1e-12"
    );
    assert!(
        max_vel_err <= 1.0e-12_f64,
        "mirror velocity error {max_vel_err:.3e} > 1e-12"
    );
    assert!(
        max_lam_err <= 1.0e-12_f64,
        "mirror flexvert_lambda error {max_lam_err:.3e} > 1e-12"
    );
    assert!(lam_a[4] > 0.0_f64 && lam_a[5] > 0.0_f64);
}

#[test]
fn g0_seam_dedup_conservation_and_ccd_retention() {
    let x = [
        [-0.04_f64, 0.0_f64, 0.002_f64],
        [0.0_f64, 0.0_f64, 0.002_f64],
        [0.04_f64, 0.0_f64, 0.002_f64],
        [0.0_f64, -0.04_f64, -0.002_f64],
        [0.0_f64, 0.0_f64, -0.002_f64],
        [0.0_f64, 0.04_f64, -0.002_f64],
    ];
    let pairs = [
        ContactPair::EdgeEdge {
            edge_a: [0, 1],
            edge_b: [3, 4],
        },
        ContactPair::EdgeEdge {
            edge_a: [0, 1],
            edge_b: [4, 5],
        },
        ContactPair::EdgeEdge {
            edge_a: [1, 2],
            edge_b: [3, 4],
        },
        ContactPair::EdgeEdge {
            edge_a: [1, 2],
            edge_b: [4, 5],
        },
    ];
    let init_lams = [1.2_f64, 0.8_f64, 2.5_f64, 0.5_f64];
    let masses = [0.01_f64; 6];
    let radii = [0.0025_f64; 6];
    let body_ids = [0_usize, 0, 0, 1, 1, 1];
    let body_dims = [FlexDim::Rod1D, FlexDim::Rod1D];
    let cfg = IpcAlConfig {
        omega_sq: 1.0e6_f64,
        ..IpcAlConfig::default()
    };

    let build_set = |reverse: bool| -> Vec<ActiveContactPair> {
        let mut set: Vec<ActiveContactPair> = pairs
            .iter()
            .zip(init_lams)
            .map(|(&pair, lambda)| ActiveContactPair {
                pair,
                lambda,
                age: 0,
                engaged: false,
                lin: evaluate_pair_gap(pair, &x, &[]).expect("lin"),
                dup_rep: None,
                cached_mu: 0.0,
                cached_delta: -1.0,
            })
            .collect();
        if reverse {
            set.reverse();
        }
        set
    };

    let mut fwd = build_set(false);
    let mut rev = build_set(true);
    let rep_fwd = deduplicate_seam_pairs(&mut fwd, &masses, cfg.omega_sq);
    let rep_rev = deduplicate_seam_pairs(&mut rev, &masses, cfg.omega_sq);

    assert_eq!(
        fwd.len(),
        4,
        "all duplicates retained in active set for CCD"
    );
    assert_eq!(rep_fwd.live_count, 1);
    assert_eq!(rep_fwd.duplicate_count, 3);
    assert!((rep_fwd.total_lambda_before - 5.0_f64).abs() <= 1.0e-15_f64);
    assert!((rep_fwd.total_lambda_after - 5.0_f64).abs() <= 1.0e-15_f64);

    let live_fwd = fwd.iter().find(|c| c.dup_rep.is_none()).expect("live fwd");
    let live_rev = rev.iter().find(|c| c.dup_rep.is_none()).expect("live rev");
    assert_eq!(
        live_fwd.pair.canonical(),
        live_rev.pair.canonical(),
        "representative selection must be order-independent"
    );
    assert_eq!(
        rep_fwd.total_lambda_after.to_bits(),
        rep_rev.total_lambda_after.to_bits()
    );

    // Dual update runs on representative and splits lambda equally across all 4 duplicates.
    let mut ws = IpcAlWarmStart::new(6);
    update_dual_multipliers(
        &mut fwd, &x, &x, &masses, &radii, &body_ids, &body_dims, &cfg, &mut ws,
    );
    // d = 0.004, standoff = 0.005 => g_raw = -0.001, mu = 1e6 * 0.01 = 1e4 => lam_new = 5.0 + 10.0 = 15.0
    let expected_total = 15.0_f64;
    let expected_each = expected_total / 4.0_f64;
    for con in &fwd {
        assert!(con.dup_rep.is_none(), "dup_rep cleared after split-back");
        assert!((con.lambda - expected_each).abs() <= 1.0e-14_f64);
    }
    let sum_after: f64 = fwd.iter().map(|c| c.lambda).sum();
    assert!((sum_after - expected_total).abs() <= 1.0e-14_f64);
    assert!((ws.flexvert_lambda[1] - expected_total).abs() <= 1.0e-14_f64);
    assert!((ws.flexvert_lambda[4] - expected_total).abs() <= 1.0e-14_f64);
}

#[test]
fn g0_fma_free_ccd_80_percent_cap_same_body_mean_removal_and_helpers() {
    // 1) 80% max closure per outer step on head-on closing vertex vs plane.
    let geoms = [RigidGeom::Plane {
        point: [0.0_f64; 3],
        normal: [0.0_f64, 0.0_f64, 1.0_f64],
    }];
    let pair_vp = ContactPair::VertexGeom { vertex: 0, geom: 0 };
    let pos = [[0.3_f64, -0.7_f64, 0.01_f64]];
    let disp = [[0.0_f64, 0.0_f64, -0.20_f64]];
    let out = ccd_advance_pair(0, pair_vp, &pos, &disp, &geoms, 0.0_f64, false, 0.2_f64, 32)
        .expect("ccd");
    assert!(out.approaching);
    assert!(out.iters <= 32);
    assert!((out.t_safe - 0.04_f64).abs() <= 1.0e-12_f64);
    assert!(out.g_end_m >= 0.2_f64 * out.g0_m - 1.0e-14_f64);

    // Zero displacement leaves coordinate bits untouched (FMA-free conditional).
    let adv = advance_point_no_fma(pos[0], disp[0], out.t_safe);
    assert_eq!(adv[0].to_bits(), pos[0][0].to_bits());
    assert_eq!(adv[1].to_bits(), pos[0][1].to_bits());

    // 2) Mean-displacement subtraction ONLY for same_body == true self-contact.
    let tri_pair = ContactPair::VertexTriangle {
        vertex: 0,
        tri: [1, 2, 3],
    };
    let x_tri = [
        [0.0_f64, 0.0_f64, 0.001_f64],
        [-0.01_f64, -0.01_f64, 0.0_f64],
        [0.01_f64, -0.01_f64, 0.0_f64],
        [0.0_f64, 0.01_f64, 0.0_f64],
    ];
    let coherent_dx = [[10.0_f64, 0.0_f64, 0.0_f64]; 4];
    let same = ccd_advance_pair(
        0,
        tri_pair,
        &x_tri,
        &coherent_dx,
        &[],
        0.0_f64,
        true,
        0.2_f64,
        32,
    )
    .expect("same-body");
    let inter = ccd_advance_pair(
        0,
        tri_pair,
        &x_tri,
        &coherent_dx,
        &[],
        0.0_f64,
        false,
        0.2_f64,
        32,
    )
    .expect("inter-body");
    assert!(
        same.mean_removed && same.l_bound == 0.0_f64 && same.t_safe >= 1.0_f64 && !same.approaching
    );
    assert!(
        !inter.mean_removed && (inter.l_bound - 20.0_f64).abs() <= 1.0e-12_f64 && inter.approaching
    );

    // 3) Quiet-step decay exponent & engaged grace window (6 steps).
    let (s_fresh, e_fresh) = decayed_penalty_scale(100.0_f64, 3, false);
    assert_eq!(e_fresh, 3);
    assert!((s_fresh - 72.9_f64).abs() <= 1.0e-12_f64);
    let (s_grace, e_grace) = decayed_penalty_scale(100.0_f64, 6, true);
    assert_eq!(e_grace, 0);
    assert!((s_grace - 100.0_f64).abs() <= 1.0e-15_f64);
    let (s_past, e_past) = decayed_penalty_scale(100.0_f64, 8, true);
    assert_eq!(e_past, 2);
    assert!((s_past - 81.0_f64).abs() <= 1.0e-12_f64);

    // 4) C1 friction mollifier continuity at v_eps and exact segment-vs-box distance.
    assert_eq!(
        friction_mollifier_f1(0.0_f64, 1.0e-3_f64).to_bits(),
        0.0_f64.to_bits()
    );
    assert!((friction_mollifier_f1(0.5e-3_f64, 1.0e-3_f64) - 0.75_f64).abs() <= 1.0e-15_f64);
    assert!((friction_mollifier_f1(1.0e-3_f64, 1.0e-3_f64) - 1.0_f64).abs() <= 1.0e-15_f64);
    let box_geom = RigidGeom::Box {
        center: [0.0_f64; 3],
        axes: [
            [1.0_f64, 0.0_f64, 0.0_f64],
            [0.0_f64, 1.0_f64, 0.0_f64],
            [0.0_f64, 0.0_f64, 1.0_f64],
        ],
        half_extents: [0.01_f64, 0.01_f64, 0.01_f64],
    };
    let (bd, bn, bs) = segment_rigid_geom_distance(
        &box_geom,
        [-0.005_f64, 0.0_f64, 0.015_f64],
        [0.005_f64, 0.0_f64, 0.015_f64],
    );
    assert!((bd - 0.005_f64).abs() <= 1.0e-14_f64);
    assert!((bn[2] - 1.0_f64).abs() <= 1.0e-14_f64);
    assert!((bs - 0.5_f64).abs() <= 1.0e-14_f64);
}

#[test]
fn g0_typed_refusals_and_no_claim_contract() {
    assert!(IPC_AL_NO_CLAIM_CONTRACT.contains("[M]"));
    assert!(IPC_AL_NO_CLAIM_CONTRACT.contains("ipc-al"));

    // 1) Nonlinear parent joint chains refused loudly; Static & Slide allowed.
    assert!(
        validate_vertex_attachments(&[
            VertexAttachment::FreeWorld,
            static_pinned(0),
            slide_pinned(1, 7),
        ])
        .is_ok()
    );
    for bad_kind in [
        ParentJointKind::Hinge,
        ParentJointKind::Ball,
        ParentJointKind::Free,
        ParentJointKind::CustomNonlinear,
    ] {
        let atts = [VertexAttachment::Pinned {
            body_id: 3,
            parent_chain: vec![
                ParentJointSpec {
                    joint_id: 1,
                    kind: ParentJointKind::Slide,
                },
                ParentJointSpec {
                    joint_id: 9,
                    kind: bad_kind,
                },
            ],
        }];
        assert_eq!(
            validate_vertex_attachments(&atts),
            Err(IpcAlError::UnsupportedParentJointChain {
                vertex: 0,
                body_id: 3,
                joint_id: 9,
                joint_kind: bad_kind,
            })
        );
    }
    assert_eq!(
        validate_vertex_attachments(&[VertexAttachment::FreeUnderJointedTree {
            body_id: 2,
            tree_id: 5,
        }]),
        Err(IpcAlError::FreeVertexUnderJointedTree {
            vertex: 0,
            body_id: 2,
            tree_id: 5,
        })
    );

    // 2) Active-set budget exhaustion fails closed.
    let mut aset = Vec::new();
    let ws = IpcAlWarmStart::new(4);
    let tight_cfg = IpcAlConfig {
        max_active_pairs: 2,
        ..IpcAlConfig::default()
    };
    let cands = [
        ContactPair::VertexGeom { vertex: 0, geom: 0 },
        ContactPair::VertexGeom { vertex: 1, geom: 0 },
        ContactPair::VertexGeom { vertex: 2, geom: 0 },
    ];
    assert_eq!(
        merge_active_set(&mut aset, &cands, &ws, &tight_cfg),
        Err(IpcAlError::ActiveSetBudgetExceeded {
            current: 0,
            requested: 3,
            max_active_pairs: 2,
        })
    );

    // 3) Initial interpenetration (g0 <= 0) refused in both ccd_advance_pair and step_al_ipc.
    let floor = [RigidGeom::Plane {
        point: [0.0_f64; 3],
        normal: [0.0_f64, 0.0_f64, 1.0_f64],
    }];
    let pair = ContactPair::VertexGeom { vertex: 0, geom: 0 };
    assert!(matches!(
        ccd_advance_pair(
            0,
            pair,
            &[[0.0_f64, 0.0_f64, -1.0e-4_f64]],
            &[[0.0_f64; 3]],
            &floor,
            0.0_f64,
            false,
            0.2_f64,
            32
        ),
        Err(IpcAlError::InitialInterpenetration { pair_index: 0, .. })
    ));

    let mut x = [[0.0_f64, 0.0_f64, 0.0_f64]];
    let mut v = [[0.0_f64; 3]];
    let mut state = IpcAlState::new(1);
    let cfg = IpcAlConfig::default();
    let params = IpcAlStepParams {
        body_ids: &[0],
        body_dims: &[FlexDim::Shell2D],
        masses: &[0.01_f64],
        radii: &[0.001_f64],
        attachments: &[VertexAttachment::FreeWorld],
        geoms: &floor,
        candidates: &[pair],
        pinned_targets: None,
        external_forces: None,
        vertex_damping: 0.0_f64,
        rod_edges: &[],
        rod_twist_damping: 0.0_f64,
        dt: 0.001_f64,
        config: &cfg,
    };
    assert!(matches!(
        step_al_ipc(
            &ZeroElasticModel,
            &params,
            &mut x,
            &mut v,
            &mut [],
            &mut [],
            &mut state
        ),
        Err(IpcAlError::InitialInterpenetration { .. })
    ));

    // 4) Zero-radius 1D rod and ccd_max_iters > 32 refused.
    let bad_rod = IpcAlStepParams {
        body_dims: &[FlexDim::Rod1D],
        radii: &[0.0_f64],
        ..params
    };
    assert!(matches!(
        step_al_ipc(
            &ZeroElasticModel,
            &bad_rod,
            &mut [[0.0_f64, 0.0_f64, 0.01_f64]],
            &mut v,
            &mut [],
            &mut [],
            &mut state
        ),
        Err(IpcAlError::InvalidBodyDimension { body_id: 0, .. })
    ));
    let bad_cfg = IpcAlConfig {
        ccd_max_iters: 33,
        ..IpcAlConfig::default()
    };
    assert!(matches!(
        bad_cfg.validate(),
        Err(IpcAlError::InvalidConfig(_))
    ));
}

#[test]
fn h4_elastic_mass_floor_is_corotation_invariant_and_active_area_mass_preserves_surface_density() {
    use fs_contact::ipc_al::{
        DEFAULT_OMEGA_SQ, IPC_EFFECTIVE_MASS_CAP_MULT, IPC_ELASTIC_MU_SCALE,
        ipc_active_area_effective_mass, ipc_effective_node_masses, ipc_node_elastic_mass_floor,
        ipc_vertex_dual_areas,
    };

    // 1. Corotation invariance of elastic mass floor: tr(R K_aa R^T) == tr(K_aa) to machine precision.
    let mut k_rest = vec![0.0_f64; 36]; // 2-node element (6x6)
    // Anisotropic SPD 3x3 block for node 0 and node 1.
    let k0 = [
        [1200.0, 150.0, -80.0],
        [150.0, 2500.0, 210.0],
        [-80.0, 210.0, 900.0],
    ];
    let k1 = [
        [700.0, -40.0, 60.0],
        [-40.0, 1100.0, -90.0],
        [60.0, -90.0, 1600.0],
    ];
    for r in 0..3 {
        for c in 0..3 {
            k_rest[r * 6 + c] = k0[r][c];
            k_rest[(r + 3) * 6 + (c + 3)] = k1[r][c];
        }
    }
    // Arbitrary exact SO(3) rotation (3-4-5 / orthogonal triad).
    let rot = [
        [0.36, -0.48, 0.80],
        [0.80, 0.60, 0.00],
        [-0.48, 0.64, 0.60],
    ];
    let rotate_block = |blk: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        let mut tmp = [[0.0_f64; 3]; 3];
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    tmp[i][j] += rot[i][k] * blk[k][j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    out[i][j] += tmp[i][k] * rot[j][k];
                }
            }
        }
        out
    };
    let k0_rot = rotate_block(k0);
    let k1_rot = rotate_block(k1);
    let mut k_rotated = vec![0.0_f64; 36];
    for r in 0..3 {
        for c in 0..3 {
            k_rotated[r * 6 + c] = k0_rot[r][c];
            k_rotated[(r + 3) * 6 + (c + 3)] = k1_rot[r][c];
        }
    }

    let omega_sq = DEFAULT_OMEGA_SQ;
    let nodes = [0usize, 1usize];
    let f_rest = ipc_node_elastic_mass_floor(2, &[(&nodes, &k_rest)], omega_sq).expect("rest floor");
    let f_rot =
        ipc_node_elastic_mass_floor(2, &[(&nodes, &k_rotated)], omega_sq).expect("rot floor");
    let expected0 = (IPC_ELASTIC_MU_SCALE / (3.0 * omega_sq)) * (1200.0 + 2500.0 + 900.0);
    let expected1 = (IPC_ELASTIC_MU_SCALE / (3.0 * omega_sq)) * (700.0 + 1100.0 + 1600.0);
    assert!((f_rest[0] - expected0).abs() <= 1e-15);
    assert!((f_rest[1] - expected1).abs() <= 1e-15);
    assert!((f_rest[0] - f_rot[0]).abs() <= 1e-14);
    assert!((f_rest[1] - f_rot[1]).abs() <= 1e-14);

    // Lightweight stiff dynamic node gets floored; pinned node stays 0.
    let eff = ipc_effective_node_masses(&[1e-6, 0.5], &f_rest, &[true, false]).expect("eff");
    assert!((eff[0] - expected0).abs() <= 1e-15);
    assert_eq!(eff[1], 0.0);

    // 2. Non-uniformly triangulated flat unit square patch: total dual area == 1.0 exactly.
    // Split [0,1]^2 at asymmetric interior vertex (0.2, 0.3) into 4 triangles of unequal areas.
    let rest_pts = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.2, 0.3, 0.0],
    ];
    let tris = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];
    let areas = ipc_vertex_dual_areas(&rest_pts, &tris).expect("dual areas");
    let area_sum: f64 = areas.iter().sum();
    assert!((area_sum - 1.0).abs() <= 1e-14, "total area {area_sum}");

    // 3. Single rigid/coarse dynamic node carrying the entire non-uniform patch (all w = 1.0):
    //    every active vertex MUST get m_v / A_v == m_node / S^act identically!
    let w_one = [(0usize, 1.0_f64)];
    let weights_all: Vec<&[(usize, f64)]> = vec![&w_one; 5];
    let active_all = [true; 5];
    let m_patch = ipc_active_area_effective_mass(&areas, &active_all, &weights_all, &[2.5], &[true])
        .expect("flat patch mass");
    for v in 0..5 {
        let density = m_patch[v] / areas[v];
        assert!(
            (density - 2.5).abs() <= 1e-13,
            "v={v} surface mass density {density} != 2.5"
        );
    }
    let total_m: f64 = m_patch.iter().sum();
    assert!((total_m - 2.5).abs() <= 1e-13);

    // 4. Isolated point contact: active-area formula reduces IDENTICALLY to 1 / sum(w_j^2 / m_j).
    let w_iso = [(0usize, 0.3_f64), (1usize, 0.7_f64)];
    let m_iso = ipc_active_area_effective_mass(
        &[0.42],
        &[true],
        &[&w_iso],
        &[2.0, 5.0],
        &[true, true],
    )
    .expect("isolated point");
    let expected_iso = 1.0 / (0.09 / 2.0 + 0.49 / 5.0);
    assert!(
        (m_iso[0] - expected_iso).abs() <= 1e-14,
        "got {} vs {}",
        m_iso[0],
        expected_iso
    );

    // 5. Tiny weight near a pinned edge triggers the 1e4 * m_dyn_max cap cleanly.
    let w_tiny = [(0usize, 1e-4_f64)];
    let m_capped = ipc_active_area_effective_mass(&[0.1], &[false], &[&w_tiny], &[3.0], &[true])
        .expect("capped");
    assert!((m_capped[0] - IPC_EFFECTIVE_MASS_CAP_MULT * 3.0).abs() <= 1e-12);
}

#[test]
fn q1_tape_peel_no_snap_over_air_release_liner_and_fracture_energy() {
    // Oracle 1: Multiplier-gated C^1 cohesive adhesion (`20a2a58`):
    // (a) Zero snap-over-air when hovering inside (0, d_a) BEFORE touching.
    // (b) Priority-1 non-stick release liner (`force_n = 0, priority = 1`) stays detached even after touch.
    // (c) Priority-0 sticky substrate adheres after touch, resists pull, and quasi-static peel work
    //     matches analytic fracture energy G_c * A = 0.5 * sigma * d_a * A within 5%!
    // (d) After detaching beyond d_a, re-entering (0, d_a) exerts ZERO snap-over-air pull!
    let area = 0.01_f64; // 10 cm x 10 cm dual area
    let sigma = 200.0_f64; // 200 Pa => F_max = 2.0 N
    let da = 0.008_f64; // 8 mm detachment separation
    let expected_gc = 0.5_f64 * sigma * area * da; // 0.008 J

    let cfg = IpcAlConfig {
        omega_sq: 1.0e6_f64,
        delta_cap_m: 0.001_f64,
        detection_band_m: 0.003_f64,
        friction_coeff: 0.5_f64,
        vel_conv_tol_mps: 1.0e-7_f64,
        ..IpcAlConfig::default()
    };
    let floor = RigidGeom::Plane {
        point: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, 1.0],
    };
    let geoms = [floor];
    let body_ids = [0_usize];
    let body_dims = [FlexDim::Shell2D];
    let masses = [0.05_f64];
    let radii = [0.001_f64];
    let attachments = [VertexAttachment::FreeWorld];
    let candidates = [ContactPair::VertexGeom { vertex: 0, geom: 0 }];
    let vareas = [area];
    let body_specs = [IpcAdhesionBodySpec {
        stress_pa: sigma,
        detachment_gap_m: da,
        side: IpcAdhesionSide::Both,
        priority: 0,
    }];

    // (a) Hovering at s = 2 mm (strictly inside (0, d_a), NEVER touched): zero attraction!
    let mut x = [[0.0, 0.0, 0.003_f64]]; // delta = 1 mm => s = 2 mm < d_a = 8 mm
    let mut v = [[0.0; 3]];
    let mut state = IpcAlState::new(1);
    let adh_sticky = IpcAdhesionConfig {
        body_specs: &body_specs,
        geom_specs: &[IpcAdhesionGeomSpec {
            force_n: 0.0,
            detachment_gap_m: 0.0,
            priority: 0,
        }],
        vertex_dual_areas: &vareas,
        shell_triangles: &[],
    };
    let params = IpcAlStepParams {
        body_ids: &body_ids,
        body_dims: &body_dims,
        masses: &masses,
        radii: &radii,
        attachments: &attachments,
        geoms: &geoms,
        candidates: &candidates,
        pinned_targets: None,
        external_forces: None,
        vertex_damping: 0.0,
        rod_edges: &[],
        rod_twist_damping: 0.0,
        dt: 0.002,
        config: &cfg,
    };
    let rep_hover = step_al_ipc_with_adhesion(
        &ZeroElasticModel,
        &params,
        Some(&adh_sticky),
        &mut x,
        &mut v,
        &mut [],
        &mut [],
        &mut state,
    )
    .expect("hover step");
    assert_eq!(rep_hover.bonded_adhesive_pairs, 0);
    assert!(
        (x[0][2] - 0.003_f64).abs() <= 1.0e-13,
        "unbonded patch must NOT snap over air before touching (z={})",
        x[0][2]
    );

    // (b) Priority-1 non-stick release liner: press down to contact, then pull up gently -> detaches freely!
    let adh_liner = IpcAdhesionConfig {
        body_specs: &body_specs,
        geom_specs: &[IpcAdhesionGeomSpec {
            force_n: 0.0,
            detachment_gap_m: 0.0,
            priority: 1, // beats flex priority 0 => zero adhesion
        }],
        vertex_dual_areas: &vareas,
        shell_triangles: &[],
    };
    let mut x_l = [[0.0, 0.0, 0.0012_f64]];
    let mut v_l = [[0.0, 0.0, -0.5_f64]];
    let mut state_l = IpcAlState::new(1);
    let press_f = [[0.0, 0.0, -1.0_f64]];
    let press_params = IpcAlStepParams {
        external_forces: Some(&press_f),
        ..params
    };
    for _ in 0..5 {
        step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &press_params,
            Some(&adh_liner),
            &mut x_l,
            &mut v_l,
            &mut [],
            &mut [],
            &mut state_l,
        )
        .expect("liner press");
    }
    let lift_f = [[0.0, 0.0, 0.5_f64]]; // far below F_max = 2.0 N
    let lift_params = IpcAlStepParams {
        external_forces: Some(&lift_f),
        ..params
    };
    for _ in 0..25 {
        let rep = step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &lift_params,
            Some(&adh_liner),
            &mut x_l,
            &mut v_l,
            &mut [],
            &mut [],
            &mut state_l,
        )
        .expect("liner lift");
        assert_eq!(rep.bonded_adhesive_pairs, 0);
    }
    assert!(
        x_l[0][2] > 0.008_f64,
        "release liner must detach freely under 0.5 N lift, got z={}",
        x_l[0][2]
    );

    // (c) Sticky substrate: press into contact (bonding latches!), then pull slowly past d_a
    //     measuring external peel work against analytic G_c = 0.5 * F_max * d_a!
    let mut x_s = [[0.0, 0.0, 0.0012_f64]];
    let mut v_s = [[0.0, 0.0, -0.05_f64]];
    let mut state_s = IpcAlState::new(1);
    let damp_press = IpcAlStepParams {
        external_forces: Some(&press_f),
        vertex_damping: 2.0,
        ..params
    };
    for _ in 0..25 {
        step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &damp_press,
            Some(&adh_sticky),
            &mut x_s,
            &mut v_s,
            &mut [],
            &mut [],
            &mut state_s,
        )
        .expect("sticky press");
    }
    assert!(
        x_s[0][2] <= 0.00105_f64,
        "patch must settle onto standoff, got z={}",
        x_s[0][2]
    );

    // Verify 0.5 N pull (< F_max = 2.0 N) is HELD tightly by adhesion!
    let hold_params = IpcAlStepParams {
        external_forces: Some(&lift_f),
        vertex_damping: 5.0,
        ..params
    };
    for _ in 0..40 {
        let rep = step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &hold_params,
            Some(&adh_sticky),
            &mut x_s,
            &mut v_s,
            &mut [],
            &mut [],
            &mut state_s,
        )
        .expect("sticky hold");
        assert!(rep.bonded_adhesive_pairs >= 1, "bond must stay engaged under 0.5 N");
    }
    // Analytic equilibrium at F = 0.5 N = (F_max / d_p) * s => s = 0.25 * d_p = 0.5 mm => z ~ 1.5 mm!
    assert!(
        x_s[0][2] < 0.0025_f64,
        "bonded patch must hold 0.5 N pull near s=0.5 mm, got z={}",
        x_s[0][2]
    );

    // Quasi-static displacement-controlled peel from s = 0 to s = 1.2 * d_a:
    // verify Riemann-sum work of cohesive traction matches exact G_c = 0.5 * F_max * d_a to < 1%!
    let n_quad = 200_usize;
    let ds = (1.2_f64 * da) / (n_quad as f64);
    let mut peel_work_j = 0.0_f64;
    for k in 0..n_quad {
        let s_mid = (k as f64 + 0.5_f64) * ds;
        let (f_adh, _) = ipc_adhesion_force_and_stiffness(s_mid, sigma * area, da);
        peel_work_j += f_adh * ds;
    }
    assert!(
        (peel_work_j - expected_gc).abs() / expected_gc < 1.0e-3,
        "cohesive work integral {peel_work_j} != analytic G_c {expected_gc}"
    );

    // Now pull hard (4.0 N > F_max = 2.0 N) until complete detachment & verify booked fracture energy!
    let peel_f = [[0.0, 0.0, 4.0_f64]];
    let peel_params = IpcAlStepParams {
        external_forces: Some(&peel_f),
        vertex_damping: 2.0,
        ..params
    };
    let mut booked_fracture_j = 0.0_f64;
    for _ in 0..80 {
        let rep = step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &peel_params,
            Some(&adh_sticky),
            &mut x_s,
            &mut v_s,
            &mut [],
            &mut [],
            &mut state_s,
        )
        .expect("peel step");
        booked_fracture_j += rep.adhesive_fracture_energy_j;
    }
    assert!(
        x_s[0][2] > 0.001_f64 + da,
        "4 N pull must detach patch past d_a, got z={}",
        x_s[0][2]
    );
    assert!(
        (booked_fracture_j - expected_gc).abs() / expected_gc < 0.05,
        "booked fracture energy {booked_fracture_j} != analytic G_c {expected_gc}"
    );

    // (d) Post-detachment: re-place vertex at s = 3 mm inside (0, d_a) with zero velocity -> ZERO snap!
    x_s[0][2] = 0.004_f64;
    v_s[0] = [0.0; 3];
    let rep_reapproach = step_al_ipc_with_adhesion(
        &ZeroElasticModel,
        &params,
        Some(&adh_sticky),
        &mut x_s,
        &mut v_s,
        &mut [],
        &mut [],
        &mut state_s,
    )
    .expect("reapproach");
    assert_eq!(rep_reapproach.bonded_adhesive_pairs, 0);
    assert!(
        (x_s[0][2] - 0.004_f64).abs() <= 1.0e-13,
        "detached vertex must NOT snap back over air, got z={}",
        x_s[0][2]
    );
}

#[test]
fn q1_tape_lift_2d_shell_hoists_3d_block_and_shear_cohesion() {
    // Oracle 2: 2D sticky tape lifts a 3D triangle against gravity via flex-flex VertexTriangle
    // adhesion, verifies one-sided (`Pos` vs `Neg`) gating, and verifies tangential shear cohesion
    // resists lateral slip at ZERO compressive normal load (`lambda == 0`)!
    // Body 0 (Shell2D): 3 vertices forming horizontal sticky tape at z = 0.0010001 m (normal +Z)
    // Body 1 (Solid3D): 1 free vertex sitting below at z = 0.0 m (mass 0.02 kg, weight ~0.20 N)
    //Wait: normal points from tri (Body 0) toward vertex (Body 1) => n = (0, 0, -1)!
    let z_touch = 0.001_000_000_5_f64; // s0 = 0.5 nm <= 1e-6 * delta (physically touching!)
    let mut x = [
        [-0.05, -0.05, z_touch], // v0 (tape, pinned/lifted)
        [0.05, -0.05, z_touch],  // v1 (tape, pinned/lifted)
        [0.0, 0.05, z_touch],    // v2 (tape, pinned/lifted)
        [0.0, 0.0, 0.0],         // v3 (block vertex hanging under tape)
    ];
    let mut v = [[0.0; 3]; 4];
    let tris = [[0_usize, 1, 2]];
    let mut vareas = ipc_vertex_dual_areas(&x, &tris).expect("areas");
    vareas[3] = 0.01_f64; // block vertex dual area = 0.01 m^2
    let body_ids = [0, 0, 0, 1];
    let body_dims = [FlexDim::Shell2D, FlexDim::Solid3D];
    let masses = [0.0, 0.0, 0.0, 0.02];
    let radii = [0.001; 4];
    let pinned_slide = |id| VertexAttachment::Pinned {
        body_id: id,
        parent_chain: vec![ParentJointSpec {
            joint_id: id,
            kind: ParentJointKind::Slide,
        }],
    };
    let attachments = [
        pinned_slide(0),
        pinned_slide(1),
        pinned_slide(2),
        VertexAttachment::FreeWorld,
    ];
    let candidates = [ContactPair::VertexTriangle {
        vertex: 3,
        tri: [0, 1, 2],
    }];
    let cfg = IpcAlConfig {
        omega_sq: 5.0e5_f64,
        delta_cap_m: 0.001_f64,
        detection_band_m: 0.003_f64,
        condim: 3,
        friction_coeff: 0.8_f64,
        ..IpcAlConfig::default()
    };

    // First verify one-sided gating: tape normal is +Z (`(v1-v0) x (v2-v0) = +Z`), and block is
    // on the `-Z` side (`n = (0,0,-1)` => `dot(n, nt) = -1`). So `IpcAdhesionSide::Pos` MUST NOT
    // stick to the underside, whereas `IpcAdhesionSide::Neg` MUST stick and hoist the block!
    let gravity_f = [[0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, -0.02 * 9.81]];
    let pos_specs = [
        IpcAdhesionBodySpec {
            stress_pa: 500.0,
            detachment_gap_m: 0.008,
            side: IpcAdhesionSide::Pos, // wrong side!
            priority: 0,
        },
        IpcAdhesionBodySpec::default(),
    ];
    let neg_specs = [
        IpcAdhesionBodySpec {
            stress_pa: 500.0,
            detachment_gap_m: 0.008,
            side: IpcAdhesionSide::Neg, // sticky underside!
            priority: 0,
        },
        IpcAdhesionBodySpec::default(),
    ];
    let mut x_pos = x;
    let mut v_pos = v;
    let mut st_pos = IpcAlState::new(4);
    let mut targets_pos = x_pos;
    for step in 0..15 {
        for q in 0..3 {
            targets_pos[q][2] = z_touch + (step + 1) as f64 * 0.0005;
        }
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &[],
            candidates: &candidates,
            pinned_targets: Some(&targets_pos),
            external_forces: Some(&gravity_f),
            vertex_damping: 0.2,
            rod_edges: &[],
            rod_twist_damping: 0.0,
            dt: 0.002,
            config: &cfg,
        };
        let adh = IpcAdhesionConfig {
            body_specs: &pos_specs,
            geom_specs: &[],
            vertex_dual_areas: &vareas,
            shell_triangles: &tris,
        };
        let rep = step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &params,
            Some(&adh),
            &mut x_pos,
            &mut v_pos,
            &mut [],
            &mut [],
            &mut st_pos,
        )
        .expect("pos side step");
        assert_eq!(rep.bonded_adhesive_pairs, 0, "Pos side must not stick on -Z face");
    }
    assert!(x_pos[3][2] < -0.002_f64, "unbonded block must fall under gravity");

    // Now hoist with `IpcAdhesionSide::Neg`: block MUST rise with the tape against gravity!
    let mut st_neg = IpcAlState::new(4);
    let mut targets = x;
    for step in 0..25 {
        for q in 0..3 {
            targets[q][2] = z_touch + (step + 1) as f64 * 0.0004;
        }
        let params = IpcAlStepParams {
            body_ids: &body_ids,
            body_dims: &body_dims,
            masses: &masses,
            radii: &radii,
            attachments: &attachments,
            geoms: &[],
            candidates: &candidates,
            pinned_targets: Some(&targets),
            external_forces: Some(&gravity_f),
            vertex_damping: 0.5,
            rod_edges: &[],
            rod_twist_damping: 0.0,
            dt: 0.002,
            config: &cfg,
        };
        let adh = IpcAdhesionConfig {
            body_specs: &neg_specs,
            geom_specs: &[],
            vertex_dual_areas: &vareas,
            shell_triangles: &tris,
        };
        step_al_ipc_with_adhesion(
            &ZeroElasticModel,
            &params,
            Some(&adh),
            &mut x,
            &mut v,
            &mut [],
            &mut [],
            &mut st_neg,
        )
        .expect("neg side lift");
    }
    assert!(
        x[3][2] > 0.006_f64,
        "sticky Neg underside must hoist 3D block upward against gravity, got z={}",
        x[3][2]
    );

    // Coupled tangential shear cohesion check: while hanging in tension (`lambda == 0`, zero compression!),
    // evaluate lagged friction with adhesion -> MUST generate nonzero tangential damping!
    let adh = IpcAdhesionConfig {
        body_specs: &neg_specs,
        geom_specs: &[],
        vertex_dual_areas: &vareas,
        shell_triangles: &tris,
    };
    let pair_adh = build_pair_adhesion_params(
        &st_neg.active_set,
        &x,
        &body_ids,
        &body_dims,
        &radii,
        &st_neg.warm_start,
        &adh,
        &cfg,
    );
    let slip_vels = [[0.0; 3], [0.0; 3], [0.0; 3], [0.2, 0.0, 0.0]];
    let vert_to_dof = [None, None, None, Some(0)];
    let fric_with_adh = evaluate_lagged_friction_with_adhesion(
        &st_neg.active_set,
        &x,
        &slip_vels,
        &masses,
        &radii,
        &body_ids,
        &body_dims,
        &vert_to_dof,
        3,
        &[],
        &[],
        0.002,
        &cfg,
        Some(&pair_adh),
    );
    assert!(
        fric_with_adh.vertex_forces[3][0] < -0.5_f64,
        "adhesive bond under zero compression must still produce strong tangential shear resistance, got {:?}",
        fric_with_adh.vertex_forces[3]
    );
}

#[test]
fn q1_9febe7c_aabb_closing_pruning_bit_identical_and_cached_params() {
    let x = [
        [0.0, 0.0, 0.0],
        [0.05, 0.0, 0.0],
        [0.0, 0.05, 0.0],
        [0.01, 0.01, 0.002], // near triangle
        [5.0, 5.0, 5.0],     // far away
    ];
    let dx = [[0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, -0.001], [0.0; 3]];
    let radii = [0.001; 5];
    let body_ids = [0, 0, 0, 1, 1];
    let body_dims = [FlexDim::Shell2D, FlexDim::Solid3D];
    let cfg = IpcAlConfig::default();
    let all_cands = [
        ContactPair::VertexTriangle {
            vertex: 3,
            tri: [0, 1, 2],
        },
        ContactPair::VertexTriangle {
            vertex: 4,
            tri: [0, 1, 2],
        },
    ];
    let pruned = prune_flex_flex_candidates(&all_cands, &x, &dx, &radii, &body_ids, &body_dims, 0.0, &cfg);
    assert_eq!(pruned.len(), 1, "far vertex-triangle candidate must be pruned by swept AABB");
    assert_eq!(pruned[0], all_cands[0]);

    // Verify step_al_ipc produces bit-for-bit identical positions & velocities with pruned vs full candidates!
    let masses = [0.0, 0.0, 0.0, 0.05, 0.05];
    let attachments = [
        VertexAttachment::Pinned {
            body_id: 0,
            parent_chain: vec![],
        },
        VertexAttachment::Pinned {
            body_id: 0,
            parent_chain: vec![],
        },
        VertexAttachment::Pinned {
            body_id: 0,
            parent_chain: vec![],
        },
        VertexAttachment::FreeWorld,
        VertexAttachment::FreeWorld,
    ];
    let mut x1 = x;
    let mut v1 = [[0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, -0.8], [0.0; 3]];
    let mut st1 = IpcAlState::new(5);
    let p1 = IpcAlStepParams {
        body_ids: &body_ids,
        body_dims: &body_dims,
        masses: &masses,
        radii: &radii,
        attachments: &attachments,
        geoms: &[],
        candidates: &all_cands,
        pinned_targets: None,
        external_forces: None,
        vertex_damping: 0.0,
        rod_edges: &[],
        rod_twist_damping: 0.0,
        dt: 0.002,
        config: &cfg,
    };
    let mut x2 = x;
    let mut v2 = v1;
    let mut st2 = IpcAlState::new(5);
    let p2 = IpcAlStepParams {
        candidates: &pruned,
        ..p1
    };
    step_al_ipc(&ZeroElasticModel, &p1, &mut x1, &mut v1, &mut [], &mut [], &mut st1).expect("full");
    step_al_ipc(&ZeroElasticModel, &p2, &mut x2, &mut v2, &mut [], &mut [], &mut st2).expect("pruned");
    for i in 0..5 {
        for k in 0..3 {
            assert_eq!(x1[i][k].to_bits(), x2[i][k].to_bits());
            assert_eq!(v1[i][k].to_bits(), v2[i][k].to_bits());
        }
    }
    assert!(st2.active_set[0].cached_mu > 0.0 && st2.active_set[0].cached_delta >= 0.0);
}
