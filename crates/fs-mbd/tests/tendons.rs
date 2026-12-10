//! Gauntlet G0/G1/G5 tests for fixed & spatial articulated tendons,
//! homotopic sphere/cylinder wrapping, parallel-axis multi-idler chains,
//! multi-turn hinged spools, smooth pull-only damped cables, LCA-truncated
//! sparse Jacobians, tendon armature & exact Coriolis bias, energy ledger,
//! elasto-plastic `spring_yield` (`StateMask::PLASTIC`), compile-time refusals,
//! and zero-allocation workspace reuse (bead `frankensim-mujoco-robotics-k6d9k.35`).

#![forbid(unsafe_code)]

use core::f64::consts::{PI, TAU};

use fs_ga::{Mat3, Se3, So3, Vec3};
use fs_math::det;
use fs_mbd::articulated::tendon::{
    CABLE_ZMAX, CompiledTendon, CrossTreeArmaturePolicy, SiteAttachment, SpatialPathItem,
    SpoolAttachment, TENDON_PLASTIC_CODEC_VERSION, TendonError, TendonLimits, TendonPlasticSpec,
    TendonSpec, TendonSpringLaw, TendonWorkspace, WrapGeomAttachment,
    accumulate_armature_coriolis_bias, accumulate_armature_mass_dense,
    accumulate_segment_full_walk_jacobian, build_tendon_energy_receipt, decode_plastic_state,
    encode_plastic_state, eval_pull_only_damped_cable, eval_tendon_force_law,
    eval_tendon_jdot_qvel, evaluate_tendon_into, lowest_common_ancestor, update_plastic_yield,
};
use fs_mbd::articulated::wrap::{
    Mat3x3, WrapGeomKind, winding_angle_2d, wrap_circle_2d, wrap_sphere_or_cylinder,
};
use fs_mbd::articulated::{
    ArticulatedModel, ArticulatedWorkspace, BaseState, JointModel, Link, SpatialInertia,
    forward_kinematics_into,
};
use fs_mbd::state_mask::StateMask;

const FD_H: f64 = 1.0e-6_f64;

fn diag_inertia(ix: f64, iy: f64, iz: f64) -> Mat3 {
    Mat3 {
        m: [
            ix, 0.0_f64, 0.0_f64, 0.0_f64, iy, 0.0_f64, 0.0_f64, 0.0_f64, iz,
        ],
    }
}

fn unit_inertia() -> SpatialInertia {
    // Satisfies rigid-body triangle inequality: 0.20 + 0.25 = 0.45 >= 0.30.
    SpatialInertia::new(
        1.5_f64,
        Vec3::new(0.0_f64, 0.0_f64, 0.0_f64),
        diag_inertia(0.20_f64, 0.25_f64, 0.30_f64),
    )
    .expect("valid rigid-body inertia")
}

fn trans(x: f64, y: f64, z: f64) -> Se3 {
    Se3::from_parts(So3::identity(), Vec3::new(x, y, z)).expect("valid translation SE(3)")
}

fn rot_x_mat3(angle: f64) -> Mat3x3 {
    let c = det::cos(angle);
    let s = det::sin(angle);
    [
        [1.0_f64, 0.0_f64, 0.0_f64],
        [0.0_f64, c, -s],
        [0.0_f64, s, c],
    ]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_step_body(q: [f64; 4], w_body: [f64; 3], dt: f64) -> [f64; 4] {
    let theta =
        dt * det::sqrt(w_body[0] * w_body[0] + w_body[1] * w_body[1] + w_body[2] * w_body[2]);
    let dq = if theta > 1.0e-15_f64 {
        let half = 0.5_f64 * theta;
        let s = det::sin(half) / theta;
        [
            det::cos(half),
            w_body[0] * dt * s,
            w_body[1] * dt * s,
            w_body[2] * dt * s,
        ]
    } else {
        [
            1.0_f64,
            0.5_f64 * w_body[0] * dt,
            0.5_f64 * w_body[1] * dt,
            0.5_f64 * w_body[2] * dt,
        ]
    };
    let raw = quat_mul(q, dq);
    let n = det::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]);
    [raw[0] / n, raw[1] / n, raw[2] / n, raw[3] / n]
}

fn eval_length_only(
    model: &ArticulatedModel,
    tendon: &CompiledTendon,
    qpos: &[f64],
    art_ws: &mut ArticulatedWorkspace,
    ten_ws: &mut TendonWorkspace,
) -> f64 {
    let v0 = vec![0.0_f64; model.dof_count()];
    let base = BaseState::stationary(Se3::identity());
    let kin = forward_kinematics_into(model, base, qpos, &v0, art_ws).expect("fk");
    evaluate_tendon_into(model, base, &kin, qpos, &v0, tendon, 0.0_f64, ten_ws, None)
        .expect("eval tendon")
        .length
}

/// Assert virtual work `tau . qvel == frc_total * Ldot` (and `-tension * Ldot`
/// when `frictionloss == 0`) plus central FD of `L(q)` vs sparse `ten_J` across
/// all scalar DOFs to `<= tol`.
fn assert_fd_and_virtual_work(
    label: &str,
    model: &ArticulatedModel,
    tendon: &CompiledTendon,
    qpos: &[f64],
    qvel: &[f64],
    tol: f64,
) -> fs_mbd::articulated::tendon::TendonEvalResult {
    let nv = model.dof_count();
    let base = BaseState::stationary(Se3::identity());
    let mut art_ws = ArticulatedWorkspace::new(model);
    let mut ten_ws = TendonWorkspace::for_model(model, tendon.receipt().max_chain_idlers);
    let mut tau = vec![0.0_f64; nv];

    let kin = forward_kinematics_into(model, base, qpos, qvel, &mut art_ws).expect("fk");
    let eval = evaluate_tendon_into(
        model,
        base,
        &kin,
        qpos,
        qvel,
        tendon,
        0.0_f64,
        &mut ten_ws,
        Some(&mut tau),
    )
    .expect("eval");

    // Dense copy of sparse row; verify strictly ascending column indices.
    let mut j_dense = vec![0.0_f64; nv];
    let cols = ten_ws.sparse_colind();
    let vals = ten_ws.sparse_values();
    assert_eq!(cols.len(), eval.j_nnz, "{label}: j_nnz mismatch");
    assert_eq!(vals.len(), cols.len(), "{label}: sparse len mismatch");
    for w in cols.windows(2) {
        assert!(w[0] < w[1], "{label}: sparse_colind not strictly ascending");
    }
    for (&c, &v) in cols.iter().zip(vals.iter()) {
        j_dense[c] = v;
    }

    // Virtual work identity: tau . qvel == frc_total * Ldot == -tension * Ldot (if frictionloss == 0).
    let mut tau_dot_v = 0.0_f64;
    for j in 0..nv {
        tau_dot_v += tau[j] * qvel[j];
    }
    let rhs = eval.force.frc_total * eval.velocity;
    let vw_tol = 1.0e-13_f64 * (1.0_f64 + rhs.abs());
    assert!(
        (tau_dot_v - rhs).abs() <= vw_tol,
        "{label}: virtual work err = {:.3e} > {:.3e}",
        (tau_dot_v - rhs).abs(),
        vw_tol
    );
    if tendon.spec().frictionloss == 0.0_f64 {
        let neg_t_ldot = -eval.force.tension * eval.velocity;
        assert!(
            (tau_dot_v - neg_t_ldot).abs() <= vw_tol,
            "{label}: -T*Ldot err = {:.3e}",
            (tau_dot_v - neg_t_ldot).abs()
        );
    }

    // Central FD on every scalar coordinate.
    let mut qp = qpos.to_vec();
    let mut qm = qpos.to_vec();
    let mut max_err = 0.0_f64;
    for j in 0..nv {
        qp[j] = qpos[j] + FD_H;
        qm[j] = qpos[j] - FD_H;
        let lp = eval_length_only(model, tendon, &qp, &mut art_ws, &mut ten_ws);
        let lm = eval_length_only(model, tendon, &qm, &mut art_ws, &mut ten_ws);
        qp[j] = qpos[j];
        qm[j] = qpos[j];
        let fd = (lp - lm) / (2.0_f64 * FD_H);
        let err = (fd - j_dense[j]).abs();
        if err > max_err {
            max_err = err;
        }
        assert!(
            err <= tol,
            "{label}: dof {j} Jacobian FD err {err:.3e} > {tol:.3e} (ana={:.12}, fd={:.12})",
            j_dense[j],
            fd
        );
    }
    assert!(max_err <= tol);
    eval
}

fn build_rpr_model() -> ArticulatedModel {
    let links = vec![
        Link::new(
            "l0_rev_z",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rev z"),
            unit_inertia(),
        ),
        Link::new(
            "l1_pris_x",
            Some(0),
            trans(0.4_f64, 0.1_f64, 0.0_f64),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("pris x"),
            unit_inertia(),
        ),
        Link::new(
            "l2_rev_y",
            Some(1),
            trans(0.3_f64, 0.0_f64, 0.2_f64),
            JointModel::revolute(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64), None).expect("rev y"),
            unit_inertia(),
        ),
    ];
    ArticulatedModel::new(links).expect("rpr model")
}

/// Two independent 2-DoF planar sliders (link 0..1 on x/y for site0, link 2..3 on x/y for site1)
/// plus optional z slider on link 4 for exact 3D endpoint Jacobian testing.
fn build_dual_endpoint_model() -> ArticulatedModel {
    let links = vec![
        Link::new(
            "a_x",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("px"),
            unit_inertia(),
        ),
        Link::new(
            "a_y",
            Some(0),
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64), None).expect("py"),
            unit_inertia(),
        ),
        Link::new(
            "b_x",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("px"),
            unit_inertia(),
        ),
        Link::new(
            "b_y",
            Some(2),
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64), None).expect("py"),
            unit_inertia(),
        ),
        Link::new(
            "b_z",
            Some(3),
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("pz"),
            unit_inertia(),
        ),
    ];
    ArticulatedModel::new(links).expect("dual endpoint model")
}

#[test]
fn g0_virtual_work_and_sparse_jacobian_fd_all_routing_modes() {
    let taut_spring = TendonSpringLaw::TwoSided {
        rest_range: [0.0_f64, 0.05_f64],
        stiffness: 120.0_f64,
        damping: 3.5_f64,
    };

    // 1. Fixed tendon (L = c0*q0 + c1*q1 + c2*q2).
    let rpr = build_rpr_model();
    let mut fixed_spec = TendonSpec::fixed(
        "fixed_rpr",
        vec![(2, 0.4_f64), (0, 1.25_f64), (1, -0.75_f64)],
    );
    fixed_spec.spring = taut_spring;
    let fixed = CompiledTendon::compile(&rpr, fixed_spec).expect("compile fixed");
    let q_rpr = [0.45_f64, 0.28_f64, -0.62_f64];
    let v_rpr = [1.3_f64, -0.85_f64, 2.1_f64];
    let ev_fixed = assert_fd_and_virtual_work("fixed", &rpr, &fixed, &q_rpr, &v_rpr, 1.0e-9_f64);
    let expected_l = 1.25_f64 * q_rpr[0] - 0.75_f64 * q_rpr[1] + 0.4_f64 * q_rpr[2];
    assert!((ev_fixed.length - expected_l).abs() <= 1.0e-14_f64);

    // 2. Sphere wrap (with and without homotopic sidesite).
    let dual = build_dual_endpoint_model();
    let sphere_geom = WrapGeomAttachment::sphere(None, [0.0_f64, 0.0_f64, 0.0_f64], 0.22_f64);
    for (name, side) in [
        ("sphere_noside", None),
        (
            "sphere_sidesite",
            Some(SiteAttachment::world([0.0_f64, 0.4_f64, 0.15_f64])),
        ),
    ] {
        let mut spec = TendonSpec::spatial(
            name,
            vec![
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, -0.1_f64])),
                SpatialPathItem::Geom {
                    geom: sphere_geom,
                    side_site: side,
                },
                SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
            ],
        );
        spec.spring = taut_spring;
        let compiled = CompiledTendon::compile(&dual, spec).expect("compile sphere");
        let q = [-0.55_f64, -0.04_f64, 0.60_f64, 0.05_f64, 0.12_f64];
        let v = [0.7_f64, -0.9_f64, -0.4_f64, 1.1_f64, 0.5_f64];
        let ev = assert_fd_and_virtual_work(name, &dual, &compiled, &q, &v, 1.0e-9_f64);
        assert_eq!(ev.active_wraps, 1, "{name}: sphere should wrap");
    }

    // 3. Cylinder helical wrap (dz != 0).
    let cyl_geom = WrapGeomAttachment::cylinder(
        None,
        [0.0_f64, 0.0_f64, 0.0_f64],
        WrapGeomAttachment::IDENTITY_ROT,
        0.20_f64,
    );
    let mut hel_spec = TendonSpec::spatial(
        "cyl_helical",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, -0.30_f64])),
            SpatialPathItem::Geom {
                geom: cyl_geom,
                side_site: Some(SiteAttachment::world([0.0_f64, 0.40_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    hel_spec.spring = taut_spring;
    let hel = CompiledTendon::compile(&dual, hel_spec).expect("compile helical");
    let q_hel = [-0.45_f64, 0.08_f64, 0.42_f64, -0.05_f64, 0.45_f64];
    let v_hel = [-0.6_f64, 0.8_f64, 0.9_f64, -0.5_f64, 1.2_f64];
    let ev_hel = assert_fd_and_virtual_work("cyl_helical", &dual, &hel, &q_hel, &v_hel, 1.0e-9_f64);
    assert_eq!(ev_hel.active_wraps, 1);

    // 4. > 270 deg homotopic cylinder wrap (~290.12 deg).
    let wr_270 = wrap_sphere_or_cylinder(
        WrapGeomKind::Cylinder,
        [0.23_f64, -0.02_f64, 0.0_f64],
        [0.23_f64, 0.02_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 0.0_f64],
        &WrapGeomAttachment::IDENTITY_ROT,
        0.20_f64,
        Some([-0.35_f64, 0.0_f64, 0.0_f64]),
    )
    .expect("wrap 270");
    assert!(wr_270.wrapped);
    assert!(
        wr_270.arc_length / 0.20_f64 > 1.5_f64 * PI,
        "expected > 270 deg wrap, got {:.2} deg",
        (wr_270.arc_length / 0.20_f64).to_degrees()
    );
    let mut wrap270_spec = TendonSpec::spatial(
        "cyl_gt_270",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Geom {
                geom: cyl_geom,
                side_site: Some(SiteAttachment::world([-0.35_f64, 0.0_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    wrap270_spec.spring = taut_spring;
    let wrap270 = CompiledTendon::compile(&dual, wrap270_spec).expect("compile gt270");
    let q_270 = [0.23_f64, -0.02_f64, 0.23_f64, 0.02_f64, 0.0_f64];
    let v_270 = [0.3_f64, -0.4_f64, 0.5_f64, 0.6_f64, 0.2_f64];
    let ev_270 =
        assert_fd_and_virtual_work("cyl_gt_270", &dual, &wrap270, &q_270, &v_270, 1.0e-9_f64);
    assert_eq!(ev_270.active_wraps, 1);

    // 5. wrap_inside (||side_local|| < radius).
    let cyl_in = WrapGeomAttachment::cylinder(
        None,
        [0.0_f64, 0.0_f64, 0.0_f64],
        WrapGeomAttachment::IDENTITY_ROT,
        0.25_f64,
    );
    let wr_in = wrap_sphere_or_cylinder(
        WrapGeomKind::Cylinder,
        [-0.50_f64, 0.60_f64, 0.0_f64],
        [0.60_f64, 0.55_f64, 0.0_f64],
        [0.0_f64, 0.0_f64, 0.0_f64],
        &WrapGeomAttachment::IDENTITY_ROT,
        0.25_f64,
        Some([0.05_f64, 0.0_f64, 0.0_f64]),
    )
    .expect("wrap inside");
    assert!(wr_in.wrapped && wr_in.used_inside_wrap && wr_in.arc_length == 0.0_f64);
    let mut in_spec = TendonSpec::spatial(
        "cyl_inside",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Geom {
                geom: cyl_in,
                side_site: Some(SiteAttachment::world([0.05_f64, 0.0_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    in_spec.spring = taut_spring;
    let tin = CompiledTendon::compile(&dual, in_spec).expect("compile inside");
    let q_in = [-0.50_f64, 0.60_f64, 0.60_f64, 0.55_f64, 0.0_f64];
    let v_in = [0.4_f64, -0.7_f64, -0.3_f64, 0.8_f64, 0.1_f64];
    let ev_in = assert_fd_and_virtual_work("cyl_inside", &dual, &tin, &q_in, &v_in, 1.0e-9_f64);
    assert_eq!(ev_in.active_wraps, 1);

    // 6. 3-idler parallel-axis chain with smooth lift-off / touchdown (3 -> 2 -> 1 -> 0 active).
    let mk_idler = |cx: f64, cy: f64, sy: f64| SpatialPathItem::Geom {
        geom: WrapGeomAttachment::cylinder(
            None,
            [cx, cy, 0.0_f64],
            WrapGeomAttachment::IDENTITY_ROT,
            0.10_f64,
        ),
        side_site: Some(SiteAttachment::world([cx, sy, 0.0_f64])),
    };
    let mut chain_spec = TendonSpec::spatial(
        "chain_3_idler",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            mk_idler(0.40_f64, 0.12_f64, 0.35_f64),
            mk_idler(0.90_f64, 0.14_f64, 0.38_f64),
            mk_idler(1.40_f64, 0.12_f64, 0.35_f64),
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    chain_spec.spring = taut_spring;
    let chain = CompiledTendon::compile(&dual, chain_spec).expect("compile 3-idler");
    assert_eq!(chain.receipt().max_chain_idlers, 3);
    for (tag, y0, y1, want_active) in [
        ("chain_3active", -0.35_f64, -0.35_f64, 3usize),
        ("chain_2active", -0.35_f64, 0.21_f64, 2usize),
        ("chain_1active", 0.21_f64, 0.21_f64, 1usize),
        ("chain_0active", 0.40_f64, 0.40_f64, 0usize),
    ] {
        let q = [0.0_f64, y0, 1.80_f64, y1, 0.0_f64];
        let v = [0.25_f64, -0.6_f64, 0.35_f64, 0.7_f64, -0.2_f64];
        let ev = assert_fd_and_virtual_work(tag, &dual, &chain, &q, &v, 1.0e-9_f64);
        assert_eq!(ev.active_wraps, want_active, "{tag}: active idler mismatch");
    }
    // Verify smooth length sweep (touchdown -> lift-off) across 120 steps with zero jump.
    let mut art_ws = ArticulatedWorkspace::new(&dual);
    let mut ten_ws = TendonWorkspace::for_model(&dual, 3);
    let mut prev_l: Option<f64> = None;
    let dy = 0.75_f64 / 120.0_f64;
    for k in 0_u32..=120 {
        let y = -0.35_f64 + dy * f64::from(k);
        let q = [0.0_f64, y, 1.80_f64, y, 0.0_f64];
        let l = eval_length_only(&dual, &chain, &q, &mut art_ws, &mut ten_ws);
        if let Some(pl) = prev_l {
            assert!(
                (l - pl).abs() <= 2.0_f64 * dy + 1.0e-12_f64,
                "3-idler lift-off jump at step {k}: dL={:.3e}",
                (l - pl).abs()
            );
        }
        prev_l = Some(l);
    }

    // 7. 2:1 pulley divisor (length and Jacobian halved identically).
    let p_base_spec = TendonSpec::spatial(
        "pulley_1x",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.2_f64, -0.1_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(2, [0.25_f64, -0.1_f64, 0.3_f64])),
        ],
    );
    let mut p_div_spec = TendonSpec::spatial(
        "pulley_2to1",
        vec![
            SpatialPathItem::Pulley { divisor: 2.0_f64 },
            SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.2_f64, -0.1_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(2, [0.25_f64, -0.1_f64, 0.3_f64])),
        ],
    );
    p_div_spec.spring = taut_spring;
    let p_base = CompiledTendon::compile(&rpr, p_base_spec).expect("compile 1x");
    let p_div = CompiledTendon::compile(&rpr, p_div_spec).expect("compile 2:1");
    let ev_1x = assert_fd_and_virtual_work("pulley_1x", &rpr, &p_base, &q_rpr, &v_rpr, 1.0e-9_f64);
    let ev_2x = assert_fd_and_virtual_work("pulley_2to1", &rpr, &p_div, &q_rpr, &v_rpr, 1.0e-9_f64);
    assert!((ev_2x.length - 0.5_f64 * ev_1x.length).abs() <= 1.0e-14_f64);
    assert!((ev_2x.velocity - 0.5_f64 * ev_1x.velocity).abs() <= 1.0e-14_f64);

    // 8. 5-turn hinged spool winching (planar, helical dz != 0, and spool + 1 idler chain).
    let spool_model = ArticulatedModel::new(vec![
        Link::new(
            "spool_drum",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rev z"),
            unit_inertia(),
        ),
        Link::new(
            "payload_x",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("pris x"),
            unit_inertia(),
        ),
    ])
    .expect("spool model");
    let r_sp = 0.15_f64;
    let spool_att = SpoolAttachment {
        link: 0,
        local_pos: [0.0_f64, 0.0_f64, 0.0_f64],
        local_rot: WrapGeomAttachment::IDENTITY_ROT,
        radius: r_sp,
        initial_turns_rad: 5.0_f64 * TAU,
        q0: 0.0_f64,
    };
    for (tag, dz) in [
        ("spool_5turn_planar", 0.0_f64),
        ("spool_5turn_helical", 0.65_f64),
    ] {
        let mut sp_spec = TendonSpec::spatial(
            tag,
            vec![
                SpatialPathItem::Site(SiteAttachment::on_link(0, [r_sp, 0.0_f64, 0.0_f64])),
                SpatialPathItem::Spool(spool_att),
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.15_f64, dz])),
            ],
        );
        sp_spec.spring = taut_spring;
        let sp = CompiledTendon::compile(&spool_model, sp_spec).expect("compile spool");
        let q_sp = [2.7_f64, 1.15_f64];
        let v_sp = [1.8_f64, -0.45_f64];
        let ev_sp = assert_fd_and_virtual_work(tag, &spool_model, &sp, &q_sp, &v_sp, 1.0e-9_f64);
        assert!(ev_sp.spool_wound, "{tag}: expected active spool winding");
        assert!(
            ev_sp.spool_arc_rad.abs() > 4.5_f64 * TAU,
            "{tag}: expected >4.5 turns, got {:.3}",
            ev_sp.spool_arc_rad.abs() / TAU
        );
        // Sweep across >2 full revolutions verifying zero branch-cut jump.
        let mut s_art = ArticulatedWorkspace::new(&spool_model);
        let mut s_ten = TendonWorkspace::for_model(&spool_model, 0);
        let dq = (2.3_f64 * TAU) / 160.0_f64;
        let mut prev_sl: Option<f64> = None;
        for k in 0_u32..=160 {
            let qq = [dq * f64::from(k), 1.15_f64];
            let ll = eval_length_only(&spool_model, &sp, &qq, &mut s_art, &mut s_ten);
            if let Some(pl) = prev_sl {
                assert!(
                    (ll - pl).abs() <= r_sp * dq + 1.0e-12_f64,
                    "{tag}: branch-cut jump at step {k}: dL={:.3e}",
                    (ll - pl).abs()
                );
            }
            prev_sl = Some(ll);
        }
    }
    // Spool + 1 parallel-axis cylinder idler chain.
    let mut sp_idl_spec = TendonSpec::spatial(
        "spool_plus_idler",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(0, [r_sp, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Spool(spool_att),
            SpatialPathItem::Geom {
                geom: WrapGeomAttachment::cylinder(
                    None,
                    [0.65_f64, 0.25_f64, 0.0_f64],
                    WrapGeomAttachment::IDENTITY_ROT,
                    0.10_f64,
                ),
                side_site: Some(SiteAttachment::world([0.65_f64, 0.50_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, -0.10_f64, 0.0_f64])),
        ],
    );
    sp_idl_spec.spring = taut_spring;
    let sp_idl = CompiledTendon::compile(&spool_model, sp_idl_spec).expect("compile spool+idler");
    let ev_si = assert_fd_and_virtual_work(
        "spool_plus_idler",
        &spool_model,
        &sp_idl,
        &[1.1_f64, 1.25_f64],
        &[-0.9_f64, 0.6_f64],
        1.0e-9_f64,
    );
    assert!(ev_si.spool_wound && ev_si.active_wraps == 2);
}

#[test]
fn g0_lca_truncation_omits_shared_ancestors_exact() {
    // 6-link Y-branched tree: trunk 0 -> 1 -> 2, branch A 2 -> 3 -> 4, branch B 2 -> 5.
    let model = ArticulatedModel::new(vec![
        Link::new(
            "trunk0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
            unit_inertia(),
        ),
        Link::new(
            "trunk1",
            Some(0),
            trans(0.35_f64, 0.0_f64, 0.1_f64),
            JointModel::revolute(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64), None).expect("ry"),
            unit_inertia(),
        ),
        Link::new(
            "trunk2",
            Some(1),
            trans(0.25_f64, 0.15_f64, 0.0_f64),
            JointModel::revolute(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("rx"),
            unit_inertia(),
        ),
        Link::new(
            "branch_a0",
            Some(2),
            trans(0.30_f64, 0.25_f64, 0.0_f64),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
            unit_inertia(),
        ),
        Link::new(
            "branch_a1",
            Some(3),
            trans(0.20_f64, 0.0_f64, 0.15_f64),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("px"),
            unit_inertia(),
        ),
        Link::new(
            "branch_b0",
            Some(2),
            trans(0.15_f64, -0.35_f64, 0.10_f64),
            JointModel::revolute(Vec3::new(0.0_f64, 1.0_f64, 0.0_f64), None).expect("ry"),
            unit_inertia(),
        ),
    ])
    .expect("y-tree model");

    assert_eq!(lowest_common_ancestor(&model, Some(4), Some(5)), Some(2));
    assert_eq!(lowest_common_ancestor(&model, Some(4), Some(4)), Some(4));
    assert_eq!(lowest_common_ancestor(&model, Some(4), None), None);

    let s0 = SiteAttachment::on_link(4, [0.18_f64, 0.07_f64, -0.05_f64]);
    let s1 = SiteAttachment::on_link(5, [0.22_f64, -0.11_f64, 0.14_f64]);
    let tendon = CompiledTendon::compile(
        &model,
        TendonSpec::spatial(
            "y_cross_branch",
            vec![SpatialPathItem::Site(s0), SpatialPathItem::Site(s1)],
        ),
    )
    .expect("compile y-tree tendon");

    let q = [0.65_f64, -0.42_f64, 0.88_f64, -0.31_f64, 0.14_f64, 0.57_f64];
    let v = [2.4_f64, -1.9_f64, 3.1_f64, 0.8_f64, -0.5_f64, 1.2_f64];
    let base = BaseState::stationary(Se3::identity());
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ten_ws = TendonWorkspace::for_model(&model, 0);
    let kin = forward_kinematics_into(&model, base, &q, &v, &mut art_ws).expect("fk");
    let eval = evaluate_tendon_into(
        &model,
        base,
        &kin,
        &q,
        &v,
        &tendon,
        0.0_f64,
        &mut ten_ws,
        None,
    )
    .expect("eval");

    // Shared trunk DOFs 0, 1, 2 MUST be structurally absent from sparse_colind!
    assert_eq!(ten_ws.sparse_colind(), &[3, 4, 5]);
    assert_eq!(eval.j_nnz, 3);

    // Compare against full-walk (untruncated) Jacobian across ALL 6 DOFs to <= 1e-15!
    let p0_v = kin.world_from_link[4]
        .rotation()
        .rotate(Vec3::new(s0.local_pos[0], s0.local_pos[1], s0.local_pos[2]))
        .expect("rot");
    let o0 = kin.world_from_link[4].translation();
    let p0 = [o0.x + p0_v.x, o0.y + p0_v.y, o0.z + p0_v.z];
    let p1_v = kin.world_from_link[5]
        .rotation()
        .rotate(Vec3::new(s1.local_pos[0], s1.local_pos[1], s1.local_pos[2]))
        .expect("rot");
    let o1 = kin.world_from_link[5].translation();
    let p1 = [o1.x + p1_v.x, o1.y + p1_v.y, o1.z + p1_v.z];
    let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let dn = det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    let dir = [d[0] / dn, d[1] / dn, d[2] / dn];

    let mut full_j = vec![0.0_f64; 6];
    accumulate_segment_full_walk_jacobian(
        &model,
        &WrapGeomAttachment::IDENTITY_ROT,
        &kin,
        Some(4),
        Some(5),
        p0,
        p1,
        dir,
        1.0_f64,
        &mut full_j,
    )
    .expect("full walk");

    let mut lca_dense = vec![0.0_f64; 6];
    for (&c, &val) in ten_ws
        .sparse_colind()
        .iter()
        .zip(ten_ws.sparse_values().iter())
    {
        lca_dense[c] = val;
    }
    for j in 0..6 {
        let diff = (lca_dense[j] - full_j[j]).abs();
        assert!(
            diff <= 1.0e-15_f64,
            "dof {j}: LCA={:.16} vs full_walk={:.16} (diff={diff:.3e})",
            lca_dense[j],
            full_j[j]
        );
    }

    // Disjoint 2-tree forest returns LCA = None.
    let forest = ArticulatedModel::new(vec![
        Link::new(
            "t0",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
            unit_inertia(),
        ),
        Link::new(
            "t1",
            None,
            trans(1.0_f64, 0.0_f64, 0.0_f64),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
            unit_inertia(),
        ),
    ])
    .expect("forest");
    assert_eq!(lowest_common_ancestor(&forest, Some(0), Some(1)), None);
}

#[test]
fn g0_homotopic_sidesite_sweep_no_length_jump() {
    let r = 0.20_f64;
    let total_len = |p0: [f64; 3], p1: [f64; 3], side: [f64; 3]| -> (f64, bool, f64) {
        let wr = wrap_sphere_or_cylinder(
            WrapGeomKind::Cylinder,
            p0,
            p1,
            [0.0_f64, 0.0_f64, 0.0_f64],
            &WrapGeomAttachment::IDENTITY_ROT,
            r,
            Some(side),
        )
        .expect("wrap");
        if !wr.wrapped {
            let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            return (
                det::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]),
                false,
                0.0_f64,
            );
        }
        let d0 = [
            wr.point0_world[0] - p0[0],
            wr.point0_world[1] - p0[1],
            wr.point0_world[2] - p0[2],
        ];
        let d1 = [
            p1[0] - wr.point1_world[0],
            p1[1] - wr.point1_world[1],
            p1[2] - wr.point1_world[2],
        ];
        let l0 = det::sqrt(d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]);
        let l1 = det::sqrt(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]);
        ((l0 + wr.arc_length) + l1, true, wr.arc_length / r)
    };

    // Sweep A: move chord smoothly across the cylinder from y=-0.45 (forced wrap below the
    // cylinder, |x|=0.40 > r=0.20 so max arc ~135.5 deg < 180 deg) across y=0 and y=+0.20
    // (chord separation on the sidesite side) to y=+0.45 (unwrapped).
    let dy = 0.90_f64 / 240.0_f64;
    let mut prev_l: Option<f64> = None;
    let mut saw_forced_below_chord = false;
    let mut saw_unwrapped = false;
    for k in 0_u32..=240 {
        let y = -0.45_f64 + dy * f64::from(k);
        let (l, wrapped, arc_rad) = total_len(
            [-0.40_f64, y, 0.0_f64],
            [0.40_f64, y, 0.0_f64],
            [0.0_f64, 0.35_f64, 0.0_f64],
        );
        if wrapped && y < -r && arc_rad > 2.0_f64 {
            saw_forced_below_chord = true;
        }
        if !wrapped {
            saw_unwrapped = true;
        }
        if let Some(pl) = prev_l {
            assert!(
                (l - pl).abs() <= 2.0_f64 * dy + 1.0e-12_f64,
                "chord sweep jump at k={k} (y={y:.4}): |dL|={:.3e}",
                (l - pl).abs()
            );
        }
        prev_l = Some(l);
    }
    assert!(saw_forced_below_chord && saw_unwrapped);

    // Sweep B: orbit end1 from 170 deg past 180 deg to >270 deg wrap (~284 deg) with zero jump.
    let th_start = 170.0_f64.to_radians();
    let th_end = 8.0_f64.to_radians();
    let dth = (th_end - th_start) / 240.0_f64;
    let orbit_r = 0.23_f64;
    let mut prev_ob: Option<f64> = None;
    let mut max_arc_rad = 0.0_f64;
    for k in 0_u32..=240 {
        let th = th_start + dth * f64::from(k);
        let p1 = [orbit_r * det::cos(th), orbit_r * det::sin(th), 0.0_f64];
        let (l, _, arc_rad) = total_len(
            [orbit_r, -0.02_f64, 0.0_f64],
            p1,
            [-0.35_f64, 0.0_f64, 0.0_f64],
        );
        if arc_rad > max_arc_rad {
            max_arc_rad = arc_rad;
        }
        if let Some(pl) = prev_ob {
            let step = orbit_r * dth.abs();
            assert!(
                (l - pl).abs() <= step + 1.0e-12_f64,
                "orbit sweep jump at k={k}: |dL|={:.3e} > step={step:.3e}",
                (l - pl).abs()
            );
        }
        prev_ob = Some(l);
    }
    assert!(max_arc_rad > 1.5_f64 * PI, "expected >270 deg peak wrap");
}

#[test]
fn g1_pull_only_smooth_damped_cable_properties() {
    let l_rest = 1.0_f64;
    let k = 250.0_f64;
    let b = 12.5_f64;

    // 1. Exact T == 0.0 (positive zero bit pattern) whenever L <= L_rest, even at |Ldot| = 10..100 m/s.
    for &len in &[0.75_f64, l_rest - 1.0e-9_f64, l_rest] {
        for &vel in &[
            -100.0_f64, -10.0_f64, -1.0_f64, 0.0_f64, 1.0_f64, 10.0_f64, 100.0_f64,
        ] {
            let ev = eval_pull_only_damped_cable(len, vel, l_rest, k, b);
            assert!(ev.is_slack);
            assert_eq!(ev.tension.to_bits(), 0.0_f64.to_bits());
            assert_eq!(ev.frc_total, 0.0_f64);
            assert_eq!(ev.frc_damper, 0.0_f64);
        }
    }

    // 2. When taut (L > L_rest): 0 <= T <= 3*S, monotone in Ldot, strictly dissipative damper,
    //    frc_spring + frc_damper == -T, and exact saturation past CABLE_ZMAX.
    let x = 0.20_f64;
    let s = k * x;
    let huge_v = (CABLE_ZMAX * 4.0_f64) * s / b;
    let vels = [
        -huge_v,
        -1.0e6_f64,
        -100.0_f64,
        -10.0_f64,
        -1.7_f64,
        -1.0e-4_f64,
        0.0_f64,
        1.0e-4_f64,
        1.7_f64,
        10.0_f64,
        100.0_f64,
        1.0e6_f64,
        huge_v,
    ];
    let mut prev_t = -1.0_f64;
    for &v in &vels {
        let ev = eval_pull_only_damped_cable(l_rest + x, v, l_rest, k, b);
        assert!(!ev.is_slack);
        assert!(ev.tension >= 0.0_f64 && ev.tension <= 3.0_f64 * s);
        assert!(ev.tension >= prev_t, "tension not monotone at v={v}");
        assert!(
            ev.frc_damper * v <= 0.0_f64,
            "damper not dissipative at v={v}"
        );
        assert!(
            ((ev.frc_spring + ev.frc_damper) - (-ev.tension)).abs() <= 1.0e-12_f64 * s,
            "spring+damper != -T at v={v}"
        );
        prev_t = ev.tension;
    }
    let s_eff = k * ((l_rest + x) - l_rest);
    assert_eq!(
        eval_pull_only_damped_cable(l_rest + x, huge_v, l_rest, k, b).tension,
        3.0_f64 * s_eff
    );
    assert_eq!(
        eval_pull_only_damped_cable(l_rest + x, -huge_v, l_rest, k, b).tension,
        0.0_f64
    );

    // 3. C^1 smoothness across Ldot = 0 (both left & right slopes match damping `b`).
    let hv = 1.0e-6_f64;
    let t0 = eval_pull_only_damped_cable(l_rest + x, 0.0_f64, l_rest, k, b);
    let tp = eval_pull_only_damped_cable(l_rest + x, hv, l_rest, k, b);
    let tm = eval_pull_only_damped_cable(l_rest + x, -hv, l_rest, k, b);
    assert!((t0.tension - s_eff).abs() <= 1.0e-14_f64);
    assert!((t0.dt_dldot - b).abs() <= 1.0e-14_f64);
    assert!(((tp.tension - t0.tension) / hv - b).abs() <= 1.0e-7_f64);
    assert!(((t0.tension - tm.tension) / hv - b).abs() <= 1.0e-7_f64);

    // Analytical dt_dl and dt_dldot vs central FD on both pulling and slackening branches.
    for &v in &[-1.7_f64, 1.7_f64] {
        let ev = eval_pull_only_damped_cable(l_rest + x, v, l_rest, k, b);
        let fd_l = (eval_pull_only_damped_cable(l_rest + x + FD_H, v, l_rest, k, b).tension
            - eval_pull_only_damped_cable(l_rest + x - FD_H, v, l_rest, k, b).tension)
            / (2.0_f64 * FD_H);
        let fd_v = (eval_pull_only_damped_cable(l_rest + x, v + FD_H, l_rest, k, b).tension
            - eval_pull_only_damped_cable(l_rest + x, v - FD_H, l_rest, k, b).tension)
            / (2.0_f64 * FD_H);
        assert!(
            (ev.dt_dl - fd_l).abs() <= 1.0e-7_f64,
            "v={v}: dt_dl mismatch"
        );
        assert!(
            (ev.dt_dldot - fd_v).abs() <= 1.0e-8_f64,
            "v={v}: dt_dldot mismatch"
        );
    }

    // 4. Compile-time refusal of damped cable with zero stiffness (allowed when damping == 0).
    let rpr = build_rpr_model();
    let mut bad_spec = TendonSpec::fixed("bad_cable", vec![(0, 1.0_f64)]);
    bad_spec.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 0.5_f64,
        stiffness: 0.0_f64,
        damping: 5.0_f64,
    };
    let err = CompiledTendon::compile(&rpr, bad_spec).expect_err("must refuse zero-k damped cable");
    assert!(matches!(err, TendonError::DampedCableZeroStiffness { .. }));

    let mut zero_both = TendonSpec::fixed("inert_cable", vec![(0, 1.0_f64)]);
    zero_both.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 0.5_f64,
        stiffness: 0.0_f64,
        damping: 0.0_f64,
    };
    assert!(CompiledTendon::compile(&rpr, zero_both).is_ok());
}

#[test]
fn g0_armature_coriolis_bias_energy_ledger_and_plastic_yield() {
    // 1. Exact armature M += a J^T J and Coriolis bias J^T a (Jdot * qvel) on 3-link R-P-R arm.
    let rpr = build_rpr_model();
    let arm_val = 0.80_f64;
    let mut arm_spec = TendonSpec::spatial(
        "rpr_armature",
        vec![
            SpatialPathItem::Pulley { divisor: 1.5_f64 },
            SpatialPathItem::Site(SiteAttachment::world([-0.20_f64, 0.30_f64, 0.10_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(2, [0.25_f64, -0.15_f64, 0.35_f64])),
        ],
    );
    arm_spec.armature = arm_val;
    arm_spec.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 0.30_f64,
        stiffness: 150.0_f64,
        damping: 6.0_f64,
    };
    arm_spec.frictionloss = 1.25_f64;
    arm_spec.limits = Some(TendonLimits {
        range: [0.20_f64, 1.50_f64],
    });
    let compiled = CompiledTendon::compile(&rpr, arm_spec).expect("compile armature tendon");

    let q = [0.45_f64, 0.28_f64, -0.62_f64];
    let v = [1.30_f64, -0.85_f64, 2.10_f64];
    let base = BaseState::stationary(Se3::identity());
    let mut art_ws = ArticulatedWorkspace::new(&rpr);
    let mut ten_ws = TendonWorkspace::for_model(&rpr, 0);
    let kin = forward_kinematics_into(&rpr, base, &q, &v, &mut art_ws).expect("fk");
    let eval = evaluate_tendon_into(
        &rpr,
        base,
        &kin,
        &q,
        &v,
        &compiled,
        0.0_f64,
        &mut ten_ws,
        None,
    )
    .expect("eval");
    let cols = ten_ws.sparse_colind().to_vec();
    let vals = ten_ws.sparse_values().to_vec();

    let jdot_standalone = eval_tendon_jdot_qvel(&rpr, base, &kin, &v, &compiled, &mut ten_ws)
        .expect("standalone jdot");
    assert!((eval.jdot_qvel - jdot_standalone).abs() <= 1.0e-15_f64);

    // Central FD of (J(q) * qvel) along q(t) = q + t * qvel.
    let qp = [q[0] + FD_H * v[0], q[1] + FD_H * v[1], q[2] + FD_H * v[2]];
    let qm = [q[0] - FD_H * v[0], q[1] - FD_H * v[1], q[2] - FD_H * v[2]];
    let lp_dot = {
        let kp = forward_kinematics_into(&rpr, base, &qp, &v, &mut art_ws).expect("fk+");
        evaluate_tendon_into(
            &rpr,
            base,
            &kp,
            &qp,
            &v,
            &compiled,
            0.0_f64,
            &mut ten_ws,
            None,
        )
        .expect("ev+")
        .velocity
    };
    let lm_dot = {
        let km = forward_kinematics_into(&rpr, base, &qm, &v, &mut art_ws).expect("fk-");
        evaluate_tendon_into(
            &rpr,
            base,
            &km,
            &qm,
            &v,
            &compiled,
            0.0_f64,
            &mut ten_ws,
            None,
        )
        .expect("ev-")
        .velocity
    };
    let jdot_fd = (lp_dot - lm_dot) / (2.0_f64 * FD_H);
    assert!(
        (eval.jdot_qvel - jdot_fd).abs() <= 1.0e-8_f64,
        "jdot_qvel mismatch: ana={:.12}, fd={:.12}, err={:.3e}",
        eval.jdot_qvel,
        jdot_fd,
        (eval.jdot_qvel - jdot_fd).abs()
    );

    // Symmetric PSD mass matrix accumulation M += a * J^T * J.
    let nv = rpr.dof_count();
    let mut mass = vec![0.0_f64; nv * nv];
    accumulate_armature_mass_dense(nv, arm_val, &cols, &vals, &mut mass).expect("mass");
    for i in 0..nv {
        for j in 0..nv {
            assert!((mass[i * nv + j] - mass[j * nv + i]).abs() <= 1.0e-15_f64);
        }
    }
    let mut vt_m_v = 0.0_f64;
    for i in 0..nv {
        for j in 0..nv {
            vt_m_v += v[i] * mass[i * nv + j] * v[j];
        }
    }
    assert!((vt_m_v - arm_val * eval.velocity * eval.velocity).abs() <= 1.0e-14_f64);

    // Coriolis bias accumulation qfrc_bias += J^T * a * (Jdot * qvel).
    let mut bias = vec![0.0_f64; nv];
    accumulate_armature_coriolis_bias(arm_val, eval.jdot_qvel, &cols, &vals, &mut bias)
        .expect("bias");
    for (&c, &jv) in cols.iter().zip(vals.iter()) {
        assert!((bias[c] - jv * arm_val * eval.jdot_qvel).abs() <= 1.0e-15_f64);
    }

    // Damped cable + dry friction energy receipt & limit margin.
    assert!(eval.limit_margin.expect("margin") > 0.0_f64);
    let receipt =
        build_tendon_energy_receipt(&compiled, &eval, &cols, &vals, &v, 0.0_f64, 0.005_f64)
            .expect("receipt");
    assert!(receipt.damper_power_w <= 0.0_f64);
    assert!(receipt.friction_power_w < 0.0_f64);
    assert!(receipt.dissipated_j > 0.0_f64);
    assert!(receipt.virtual_work_residual_w <= 1.0e-14_f64);

    // 1b. Free-joint floating body Jacobian + Jdot * qvel (dS/dt cancellation check).
    let free_model = ArticulatedModel::new(vec![Link::new(
        "floater",
        None,
        Se3::identity(),
        JointModel::FREE,
        unit_inertia(),
    )])
    .expect("free model");
    let mut free_spec = TendonSpec::spatial(
        "free_tether",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([-0.20_f64, 0.30_f64, 0.10_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(0, [0.25_f64, -0.15_f64, 0.35_f64])),
        ],
    );
    free_spec.armature = 0.5_f64;
    let free_ten = CompiledTendon::compile(&free_model, free_spec).expect("compile free tendon");
    let q_init = quat_step_body(
        [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
        [-0.4_f64, 0.2_f64, 0.9_f64],
        0.9_f64,
    );
    let q_free = [
        0.5_f64, -0.3_f64, 0.7_f64, q_init[0], q_init[1], q_init[2], q_init[3],
    ];
    let v_free = [1.1_f64, -0.7_f64, 0.4_f64, 0.9_f64, -1.4_f64, 0.6_f64];
    let mut f_art = ArticulatedWorkspace::new(&free_model);
    let mut f_ten = TendonWorkspace::for_model(&free_model, 0);
    let f_kin =
        forward_kinematics_into(&free_model, base, &q_free, &v_free, &mut f_art).expect("fk");
    let f_ev = evaluate_tendon_into(
        &free_model,
        base,
        &f_kin,
        &q_free,
        &v_free,
        &free_ten,
        0.0_f64,
        &mut f_ten,
        None,
    )
    .expect("eval free");
    let step_free = |dt: f64| -> [f64; 7] {
        let qs = quat_step_body(q_init, [v_free[3], v_free[4], v_free[5]], dt);
        [
            q_free[0] + dt * v_free[0],
            q_free[1] + dt * v_free[1],
            q_free[2] + dt * v_free[2],
            qs[0],
            qs[1],
            qs[2],
            qs[3],
        ]
    };
    let qfp = step_free(FD_H);
    let qfm = step_free(-FD_H);
    let (flp, fvp) = {
        let k = forward_kinematics_into(&free_model, base, &qfp, &v_free, &mut f_art).expect("fk+");
        let e = evaluate_tendon_into(
            &free_model,
            base,
            &k,
            &qfp,
            &v_free,
            &free_ten,
            0.0_f64,
            &mut f_ten,
            None,
        )
        .expect("ev+");
        (e.length, e.velocity)
    };
    let (flm, fvm) = {
        let k = forward_kinematics_into(&free_model, base, &qfm, &v_free, &mut f_art).expect("fk-");
        let e = evaluate_tendon_into(
            &free_model,
            base,
            &k,
            &qfm,
            &v_free,
            &free_ten,
            0.0_f64,
            &mut f_ten,
            None,
        )
        .expect("ev-");
        (e.length, e.velocity)
    };
    assert!((f_ev.velocity - (flp - flm) / (2.0_f64 * FD_H)).abs() <= 1.0e-9_f64);
    assert!((f_ev.jdot_qvel - (fvp - fvm) / (2.0_f64 * FD_H)).abs() <= 1.0e-8_f64);

    // 2. Euler-Lagrange energy conservation (<= 1e-12 J) for lossless wrapped elastic pendulum.
    let i_zz = 0.5_f64;
    // Triangle inequality: 0.30 + 0.30 = 0.60 >= 0.50.
    let pend_inertia = SpatialInertia::new(
        1.0_f64,
        Vec3::new(0.0_f64, 0.0_f64, 0.0_f64),
        diag_inertia(0.30_f64, 0.30_f64, i_zz),
    )
    .expect("pend inertia");
    let pend_model = ArticulatedModel::new(vec![Link::new(
        "pend",
        None,
        Se3::identity(),
        JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
        pend_inertia,
    )])
    .expect("pend model");
    let mut pend_spec = TendonSpec::spatial(
        "lossless_wrapped",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([-0.60_f64, 0.35_f64, 0.0_f64])),
            SpatialPathItem::Geom {
                geom: WrapGeomAttachment::cylinder(
                    None,
                    [0.0_f64, 0.15_f64, 0.0_f64],
                    WrapGeomAttachment::IDENTITY_ROT,
                    0.18_f64,
                ),
                side_site: Some(SiteAttachment::world([0.0_f64, 0.45_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::on_link(0, [0.55_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    pend_spec.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 0.85_f64,
        stiffness: 180.0_f64,
        damping: 0.0_f64,
    };
    let pend_ten = CompiledTendon::compile(&pend_model, pend_spec).expect("compile pend");
    let mut p_art = ArticulatedWorkspace::new(&pend_model);
    let mut p_ten = TendonWorkspace::for_model(&pend_model, 0);
    let mut pend_tau_pe = |theta: f64| -> (f64, f64) {
        let qq = [theta];
        let vv = [0.0_f64];
        let mut tau = [0.0_f64];
        let kin_p = forward_kinematics_into(&pend_model, base, &qq, &vv, &mut p_art).expect("fk");
        let ev_p = evaluate_tendon_into(
            &pend_model,
            base,
            &kin_p,
            &qq,
            &vv,
            &pend_ten,
            0.0_f64,
            &mut p_ten,
            Some(&mut tau),
        )
        .expect("ev");
        assert_eq!(ev_p.active_wraps, 1);
        assert!(!ev_p.force.is_slack);
        (tau[0], ev_p.force.potential_j)
    };
    let mut th = -0.40_f64;
    let mut w = 0.70_f64;
    let e0 = 0.5_f64 * i_zz * w * w + pend_tau_pe(th).1;
    let dt = 2.0e-4_f64;
    let mut max_de = 0.0_f64;
    for _ in 0..250 {
        let a1 = pend_tau_pe(th).0 / i_zz;
        let k1 = (w, a1);
        let a2 = pend_tau_pe(th + 0.5_f64 * dt * k1.0).0 / i_zz;
        let k2 = (w + 0.5_f64 * dt * k1.1, a2);
        let a3 = pend_tau_pe(th + 0.5_f64 * dt * k2.0).0 / i_zz;
        let k3 = (w + 0.5_f64 * dt * k2.1, a3);
        let a4 = pend_tau_pe(th + dt * k3.0).0 / i_zz;
        let k4 = (w + dt * k3.1, a4);
        th += (dt / 6.0_f64) * ((k1.0 + 2.0_f64 * k2.0) + (2.0_f64 * k3.0 + k4.0));
        w += (dt / 6.0_f64) * ((k1.1 + 2.0_f64 * k2.1) + (2.0_f64 * k3.1 + k4.1));
        let e_now = 0.5_f64 * i_zz * w * w + pend_tau_pe(th).1;
        let de = (e_now - e0).abs();
        if de > max_de {
            max_de = de;
        }
    }
    assert!(
        max_de <= 1.0e-12_f64,
        "lossless wrapped elastic tendon energy drift {max_de:.3e} J > 1e-12 J"
    );

    // 3. Elasto-plastic spring_yield update + StateMask::PLASTIC codec round-trip & corruption refusal.
    let pl_spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 1.0_f64,
        stiffness: 200.0_f64,
        damping: 0.0_f64,
    };
    let pl_spec = TendonPlasticSpec {
        yield_tension: 50.0_f64,
    };
    let mut offset = 0.0_f64;
    // Trial tension = 200 * (1.4 - 1.0) = 80 N > 50 N -> dl = 0.15 m, dissipated = 7.5 J.
    let (dl, diss) = update_plastic_yield(pl_spring, pl_spec, 1.4_f64, &mut offset);
    assert!((dl - 0.15_f64).abs() <= 1.0e-14_f64);
    assert!((offset - 0.15_f64).abs() <= 1.0e-14_f64);
    assert!((diss - 7.5_f64).abs() <= 1.0e-13_f64);
    let post_ev = eval_tendon_force_law(pl_spring, 0.0_f64, 1.4_f64, 0.0_f64, offset);
    assert!((post_ev.tension - 50.0_f64).abs() <= 1.0e-13_f64);

    // Compressive yielding on TwoSided spring.
    let two_sided = TendonSpringLaw::TwoSided {
        rest_range: [0.9_f64, 1.1_f64],
        stiffness: 100.0_f64,
        damping: 0.0_f64,
    };
    let mut off_c = 0.0_f64;
    let (dl_c, diss_c) = update_plastic_yield(two_sided, pl_spec, 0.2_f64, &mut off_c);
    assert!((dl_c - (-0.2_f64)).abs() <= 1.0e-14_f64);
    assert!((diss_c - 10.0_f64).abs() <= 1.0e-13_f64);

    // StateMask::PLASTIC codec round-trip (bit-identical).
    let orig = [offset, -0.025_f64, 0.0_f64];
    let mut words = Vec::new();
    encode_plastic_state(&orig, &mut words);
    assert_eq!(words[0], TENDON_PLASTIC_CODEC_VERSION);
    assert_eq!(words[1], u64::from(StateMask::PLASTIC.bits()));
    assert_eq!(words[2], 3);
    let mut decoded = [0.0_f64; 3];
    decode_plastic_state(&words, &mut decoded).expect("decode");
    for (a, b) in orig.iter().zip(decoded.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Reject corrupted codec buffers.
    assert!(matches!(
        decode_plastic_state(&words[..2], &mut decoded),
        Err(TendonError::InvalidPlasticCodec(_))
    ));
    let mut bad_tag = words.clone();
    bad_tag[1] ^= 1;
    assert!(matches!(
        decode_plastic_state(&bad_tag, &mut decoded),
        Err(TendonError::InvalidPlasticCodec(_))
    ));
    let mut bad_ver = words.clone();
    bad_ver[0] = 99;
    assert!(matches!(
        decode_plastic_state(&bad_ver, &mut decoded),
        Err(TendonError::InvalidPlasticCodec(_))
    ));
    let mut bad_nan = words.clone();
    bad_nan[3] = f64::NAN.to_bits();
    assert!(matches!(
        decode_plastic_state(&bad_nan, &mut decoded),
        Err(TendonError::NonFinite { .. })
    ));
    let mut overflow_len = words.clone();
    overflow_len[2] = u64::MAX;
    assert!(matches!(
        decode_plastic_state(&overflow_len, &mut decoded),
        Err(TendonError::InvalidPlasticCodec(_))
    ));
    let mut short_out = [0.0_f64; 2];
    assert!(matches!(
        decode_plastic_state(&words, &mut short_out),
        Err(TendonError::DimensionMismatch { .. })
    ));
}

#[test]
fn g0_compile_time_refusals() {
    let model = ArticulatedModel::new(vec![
        Link::new(
            "t0_rev_z",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0_f64, 0.0_f64, 1.0_f64), None).expect("rz"),
            unit_inertia(),
        ),
        Link::new(
            "t0_pris_x",
            Some(0),
            trans(0.4_f64, 0.0_f64, 0.0_f64),
            JointModel::prismatic(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("px"),
            unit_inertia(),
        ),
        Link::new(
            "t0_ball",
            Some(1),
            trans(0.2_f64, 0.0_f64, 0.0_f64),
            JointModel::BALL,
            unit_inertia(),
        ),
        Link::new(
            "t0_fixed",
            Some(0),
            trans(0.0_f64, 0.2_f64, 0.0_f64),
            JointModel::FIXED,
            unit_inertia(),
        ),
        Link::new(
            "t1_rev_x",
            None,
            trans(1.5_f64, 0.0_f64, 0.0_f64),
            JointModel::revolute(Vec3::new(1.0_f64, 0.0_f64, 0.0_f64), None).expect("rx"),
            unit_inertia(),
        ),
    ])
    .expect("refusal model");

    // 1. Nonzero armature on sphere wrap, cylinder wrap, 2-idler chain, and hinged spool.
    let cyl = WrapGeomAttachment::cylinder(
        None,
        [0.2_f64, 0.0_f64, 0.0_f64],
        WrapGeomAttachment::IDENTITY_ROT,
        0.1_f64,
    );
    let cyl2 = WrapGeomAttachment::cylinder(
        None,
        [0.6_f64, 0.0_f64, 0.0_f64],
        WrapGeomAttachment::IDENTITY_ROT,
        0.1_f64,
    );
    let wrapping_paths = vec![
        (
            "arm_sphere",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.0_f64, 0.0_f64])),
                SpatialPathItem::Geom {
                    geom: WrapGeomAttachment::sphere(None, [0.2_f64, 0.0_f64, 0.0_f64], 0.1_f64),
                    side_site: None,
                },
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            ],
        ),
        (
            "arm_cyl",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.0_f64, 0.0_f64])),
                SpatialPathItem::Geom {
                    geom: cyl,
                    side_site: None,
                },
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            ],
        ),
        (
            "arm_chain",
            vec![
                SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.0_f64, 0.0_f64])),
                SpatialPathItem::Geom {
                    geom: cyl,
                    side_site: Some(SiteAttachment::world([0.2_f64, 0.3_f64, 0.0_f64])),
                },
                SpatialPathItem::Geom {
                    geom: cyl2,
                    side_site: Some(SiteAttachment::world([0.6_f64, 0.3_f64, 0.0_f64])),
                },
                SpatialPathItem::Site(SiteAttachment::on_link(1, [0.5_f64, 0.0_f64, 0.0_f64])),
            ],
        ),
        (
            "arm_spool",
            vec![
                SpatialPathItem::Site(SiteAttachment::on_link(0, [0.1_f64, 0.0_f64, 0.0_f64])),
                SpatialPathItem::Spool(SpoolAttachment {
                    link: 0,
                    local_pos: [0.0_f64, 0.0_f64, 0.0_f64],
                    local_rot: WrapGeomAttachment::IDENTITY_ROT,
                    radius: 0.1_f64,
                    initial_turns_rad: TAU,
                    q0: 0.0_f64,
                }),
                SpatialPathItem::Site(SiteAttachment::world([1.0_f64, 0.1_f64, 0.0_f64])),
            ],
        ),
    ];
    for (name, path) in wrapping_paths {
        let mut spec = TendonSpec::spatial(name, path.clone());
        spec.armature = 0.25_f64;
        let err = CompiledTendon::compile(&model, spec).expect_err("must refuse wrap armature");
        assert!(
            matches!(err, TendonError::ArmatureOnWrappingTendon { .. }),
            "{name}: unexpected err {err:?}"
        );
        // Same path with armature == 0 compiles, but eval_tendon_jdot_qvel refuses it.
        let compiled_zero =
            CompiledTendon::compile(&model, TendonSpec::spatial(name, path)).expect("zero arm ok");
        let q0 = model.neutral_qpos();
        let v0 = vec![0.0_f64; model.dof_count()];
        let base = BaseState::stationary(Se3::identity());
        let mut a_ws = ArticulatedWorkspace::new(&model);
        let mut t_ws = TendonWorkspace::for_model(&model, 2);
        let kin = forward_kinematics_into(&model, base, &q0, &v0, &mut a_ws).expect("fk");
        assert!(matches!(
            eval_tendon_jdot_qvel(&model, base, &kin, &v0, &compiled_zero, &mut t_ws),
            Err(TendonError::ArmatureOnWrappingTendon { .. })
        ));
    }

    // 2. Non-parallel 2-idler cylinder chain (tilted 15 deg around x).
    let tilted = WrapGeomAttachment::cylinder(
        None,
        [0.6_f64, 0.0_f64, 0.0_f64],
        rot_x_mat3(15.0_f64.to_radians()),
        0.1_f64,
    );
    let np_spec = TendonSpec::spatial(
        "non_parallel_chain",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Geom {
                geom: cyl,
                side_site: Some(SiteAttachment::world([0.2_f64, 0.3_f64, 0.0_f64])),
            },
            SpatialPathItem::Geom {
                geom: tilted,
                side_site: Some(SiteAttachment::world([0.6_f64, 0.3_f64, 0.0_f64])),
            },
            SpatialPathItem::Site(SiteAttachment::world([1.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    assert!(matches!(
        CompiledTendon::compile(&model, np_spec),
        Err(TendonError::NonParallelIdlerChain { idler_index: 1, .. })
    ));

    // 3. Cross-tree armature coupling: Refuse (default) vs AllowAndFlag.
    let mut xt_refuse = TendonSpec::spatial(
        "cross_tree",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    xt_refuse.armature = 0.3_f64;
    assert!(matches!(
        CompiledTendon::compile(&model, xt_refuse.clone()),
        Err(TendonError::CrossTreeArmatureCoupling {
            tree_a: 0,
            tree_b: 1,
            ..
        })
    ));
    xt_refuse.cross_tree_armature_policy = CrossTreeArmaturePolicy::AllowAndFlag;
    let xt_ok = CompiledTendon::compile(&model, xt_refuse).expect("allow and flag");
    assert!(xt_ok.receipt().is_cross_tree);
    assert!(xt_ok.receipt().cross_tree_armature_flagged);
    assert_eq!(xt_ok.receipt().touched_trees, vec![0, 1]);

    // 4. Invalid spool joints (Prismatic link, and Revolute-x misaligned with drum z).
    for bad_link in [1usize, 4usize] {
        let sp = TendonSpec::spatial(
            "bad_spool",
            vec![
                SpatialPathItem::Site(SiteAttachment::on_link(
                    bad_link,
                    [0.1_f64, 0.0_f64, 0.0_f64],
                )),
                SpatialPathItem::Spool(SpoolAttachment {
                    link: bad_link,
                    local_pos: [0.0_f64, 0.0_f64, 0.0_f64],
                    local_rot: WrapGeomAttachment::IDENTITY_ROT,
                    radius: 0.1_f64,
                    initial_turns_rad: TAU,
                    q0: 0.0_f64,
                }),
                SpatialPathItem::Site(SiteAttachment::world([2.0_f64, 0.1_f64, 0.0_f64])),
            ],
        );
        assert!(matches!(
            CompiledTendon::compile(&model, sp),
            Err(TendonError::InvalidSpoolJoint { .. })
        ));
    }

    // 5. Fixed tendon non-scalar / duplicate link & invalid pulley divisor.
    assert!(matches!(
        CompiledTendon::compile(&model, TendonSpec::fixed("f_ball", vec![(2, 1.0_f64)])),
        Err(TendonError::NonScalarFixedJoint { link: 2 })
    ));
    assert!(matches!(
        CompiledTendon::compile(&model, TendonSpec::fixed("f_fixed", vec![(3, 1.0_f64)])),
        Err(TendonError::NonScalarFixedJoint { link: 3 })
    ));
    assert!(matches!(
        CompiledTendon::compile(
            &model,
            TendonSpec::fixed("f_dup", vec![(0, 1.0_f64), (0, 2.0_f64)])
        ),
        Err(TendonError::DuplicateFixedJoint { link: 0 })
    ));
    assert!(matches!(
        CompiledTendon::compile(
            &model,
            TendonSpec::spatial(
                "bad_div",
                vec![
                    SpatialPathItem::Pulley { divisor: 0.0_f64 },
                    SpatialPathItem::Site(SiteAttachment::world([0.0_f64, 0.0_f64, 0.0_f64])),
                    SpatialPathItem::Site(SiteAttachment::on_link(0, [0.1_f64, 0.0_f64, 0.0_f64])),
                ],
            )
        ),
        Err(TendonError::InvalidParameter { .. })
    ));
}

#[test]
fn g5_zero_warm_alloc_fingerprint_and_snapshot_coupling_adapters() {
    let model = build_dual_endpoint_model();
    let mut fixed_spec = TendonSpec::fixed("g5_fixed", vec![(0, 0.5_f64), (3, -1.25_f64)]);
    fixed_spec.spring = TendonSpringLaw::TwoSided {
        rest_range: [0.0_f64, 0.1_f64],
        stiffness: 80.0_f64,
        damping: 2.0_f64,
    };
    fixed_spec.act_force_range = Some([-40.0_f64, 40.0_f64]);
    let t_fixed = CompiledTendon::compile(&model, fixed_spec).expect("fixed");

    let mut straight_spec = TendonSpec::spatial(
        "g5_straight_arm",
        vec![
            SpatialPathItem::Site(SiteAttachment::world([-0.5_f64, 0.0_f64, 0.0_f64])),
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    straight_spec.armature = 0.4_f64;
    straight_spec.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 0.2_f64,
        stiffness: 150.0_f64,
        damping: 5.0_f64,
    };
    straight_spec.act_force_range = Some([-25.0_f64, 25.0_f64]);
    let t_straight = CompiledTendon::compile(&model, straight_spec).expect("straight");

    let mk_idler = |cx: f64, cy: f64, sy: f64| SpatialPathItem::Geom {
        geom: WrapGeomAttachment::cylinder(
            None,
            [cx, cy, 0.0_f64],
            WrapGeomAttachment::IDENTITY_ROT,
            0.10_f64,
        ),
        side_site: Some(SiteAttachment::world([cx, sy, 0.0_f64])),
    };
    let mut chain_spec = TendonSpec::spatial(
        "g5_chain",
        vec![
            SpatialPathItem::Site(SiteAttachment::on_link(1, [0.0_f64, 0.0_f64, 0.0_f64])),
            mk_idler(0.40_f64, 0.12_f64, 0.35_f64),
            mk_idler(0.90_f64, 0.14_f64, 0.38_f64),
            mk_idler(1.40_f64, 0.12_f64, 0.35_f64),
            SpatialPathItem::Site(SiteAttachment::on_link(4, [0.0_f64, 0.0_f64, 0.0_f64])),
        ],
    );
    chain_spec.spring = TendonSpringLaw::PullOnlyDampedCable {
        rest_length: 1.5_f64,
        stiffness: 100.0_f64,
        damping: 4.0_f64,
    };
    let t_chain = CompiledTendon::compile(&model, chain_spec).expect("chain");

    let base = BaseState::stationary(Se3::identity());
    let mut art_ws = ArticulatedWorkspace::new(&model);
    let mut ten_ws = TendonWorkspace::for_model(&model, 3);
    let mut tau = [0.0_f64; 5];

    // Warm up once across all three tendons.
    let q0 = [0.0_f64, -0.35_f64, 1.80_f64, -0.35_f64, 0.0_f64];
    let v0 = [0.2_f64, 0.4_f64, -0.3_f64, 0.5_f64, 0.1_f64];
    let kin0 = forward_kinematics_into(&model, base, &q0, &v0, &mut art_ws).expect("fk");
    let _ = evaluate_tendon_into(
        &model,
        base,
        &kin0,
        &q0,
        &v0,
        &t_fixed,
        0.0_f64,
        &mut ten_ws,
        Some(&mut tau),
    )
    .expect("warm fixed");
    let _ = evaluate_tendon_into(
        &model,
        base,
        &kin0,
        &q0,
        &v0,
        &t_straight,
        0.0_f64,
        &mut ten_ws,
        Some(&mut tau),
    )
    .expect("warm straight");
    let _ = evaluate_tendon_into(
        &model,
        base,
        &kin0,
        &q0,
        &v0,
        &t_chain,
        0.0_f64,
        &mut ten_ws,
        Some(&mut tau),
    )
    .expect("warm chain");

    let fp0 = ten_ws.allocation_fingerprint();

    // 64 warm iterations sweeping lift-off/touchdown across 3 -> 0 active idlers:
    // ZERO internal buffer growth or pointer reallocation!
    for k in 0_u32..64 {
        let y = -0.35_f64 + (0.75_f64 / 63.0_f64) * f64::from(k);
        let q = [0.1_f64, y, 1.80_f64, y, 0.05_f64 * det::sin(f64::from(k))];
        let v = [0.3_f64, -0.2_f64, 0.4_f64, 0.6_f64, -0.1_f64];
        tau = [0.0_f64; 5];
        let kin = forward_kinematics_into(&model, base, &q, &v, &mut art_ws).expect("fk");
        let ev_c = evaluate_tendon_into(
            &model,
            base,
            &kin,
            &q,
            &v,
            &t_chain,
            0.0_f64,
            &mut ten_ws,
            Some(&mut tau),
        )
        .expect("chain");
        let _coupling = ten_ws.as_cross_branch_coupling(&ev_c, false);
        let _snap = ten_ws.materialize_tendon_snapshot(&t_chain, &ev_c);
        let ev_s = evaluate_tendon_into(
            &model,
            base,
            &kin,
            &q,
            &v,
            &t_straight,
            0.0_f64,
            &mut ten_ws,
            Some(&mut tau),
        )
        .expect("straight");
        let _ =
            eval_tendon_jdot_qvel(&model, base, &kin, &v, &t_straight, &mut ten_ws).expect("jdot");
        let _snap_s = ten_ws.materialize_tendon_snapshot(&t_straight, &ev_s);
        let ev_f = evaluate_tendon_into(
            &model,
            base,
            &kin,
            &q,
            &v,
            &t_fixed,
            0.0_f64,
            &mut ten_ws,
            Some(&mut tau),
        )
        .expect("fixed");
        let _snap_f = ten_ws.materialize_tendon_snapshot(&t_fixed, &ev_f);
        assert_eq!(
            ten_ws.allocation_fingerprint(),
            fp0,
            "warm heap reallocation detected at iter {k}"
        );
    }

    // Verify exact field forwarding in TendonSnapshot and CrossBranchCoupling adapters.
    let q_chk = [0.8_f64, 0.2_f64, 1.8_f64, -0.4_f64, 0.0_f64];
    let v_chk = [0.5_f64, -0.3_f64, 0.0_f64, 0.2_f64, 0.0_f64];
    let kin = forward_kinematics_into(&model, base, &q_chk, &v_chk, &mut art_ws).expect("fk");
    let ev_f = evaluate_tendon_into(
        &model,
        base,
        &kin,
        &q_chk,
        &v_chk,
        &t_fixed,
        0.0_f64,
        &mut ten_ws,
        None,
    )
    .expect("fixed chk");
    let coupling = ten_ws.as_cross_branch_coupling(&ev_f, true);
    assert_eq!(coupling.dof_indices, &[0, 3]);
    assert_eq!(coupling.jacobian, &[0.5_f64, -1.25_f64]);
    assert!((coupling.displacement - ev_f.force.displacement).abs() <= 1.0e-15_f64);
    assert_eq!(coupling.stiffness, 80.0_f64);
    assert_eq!(coupling.damping, 2.0_f64);
    assert!(coupling.is_actuation);

    let snap = ten_ws.materialize_tendon_snapshot(&t_fixed, &ev_f);
    assert_eq!(snap.length, ev_f.length);
    assert_eq!(
        snap.jacobian,
        &[0.5_f64, 0.0_f64, 0.0_f64, -1.25_f64, 0.0_f64]
    );
    assert_eq!(snap.act_force_range, Some([-40.0_f64, 40.0_f64]));
    assert_eq!(ten_ws.allocation_fingerprint(), fp0);
}

#[test]
fn h5_octant_wrap_circle_2d_matches_atan2_reference_exhaustively() {
    // Independent 3-atan2 reference decision (pre-H5 formula) over every octant
    // boundary, axis-aligned vector, +/-pi branch cut, and pseudo-random sweep.
    let ref_should_wrap = |end0: [f64; 2], end1: [f64; 2], side: [f64; 2], r: f64| -> Option<f64> {
        let sq0 = end0[0] * end0[0] + end0[1] * end0[1];
        let sq1 = end1[0] * end1[0] + end1[1] * end1[1];
        let sqr = r * r;
        if sq0 < sqr || sq1 < sqr || r < 1.0e-15 {
            return None;
        }
        let dif = [end1[0] - end0[0], end1[1] - end0[1]];
        let dd = dif[0] * dif[0] + dif[1] * dif[1];
        if dd < 1.0e-15 {
            return None;
        }
        let a = (-(dif[0] * end0[0] + dif[1] * end0[1]) / dd).clamp(0.0, 1.0);
        let near = [a * dif[0] + end0[0], a * dif[1] + end0[1]];
        let clear = near[0] * near[0] + near[1] * near[1] > sqr;
        let ws = winding_angle_2d(end0, side) + winding_angle_2d(side, end1);
        if clear && (ws - winding_angle_2d(end0, end1)).abs() < PI {
            return None;
        }
        Some(ws)
    };

    // 1. Exhaustive 24-angle grid covering all 8 octants, 45-degree diagonals,
    //    axes, and +/-pi cuts (24^3 = 13,824 triples).
    let r = 0.25_f64;
    let rad_pt = 0.60_f64;
    let mut angles = Vec::with_capacity(24);
    for k in 0..24 {
        angles.push(-PI + (k as f64) * (TAU / 24.0));
    }
    let mut wrapped_count = 0usize;
    let mut straight_count = 0usize;
    for &a0 in &angles {
        let e0 = [rad_pt * det::cos(a0), rad_pt * det::sin(a0)];
        for &a1 in &angles {
            let e1 = [rad_pt * det::cos(a1), rad_pt * det::sin(a1)];
            for &as_ in &angles {
                let s = [0.8 * det::cos(as_), 0.8 * det::sin(as_)];
                let got = wrap_circle_2d(e0, e1, Some(s), r);
                let ref_w = ref_should_wrap(e0, e1, s, r);
                if ref_w.is_none() {
                    assert!(
                        got.is_none(),
                        "false wrap at angles ({a0:.3}, {a1:.3}, {as_:.3}): got {got:?}"
                    );
                    straight_count += 1;
                } else if got.is_some() {
                    wrapped_count += 1;
                }
            }
        }
    }
    assert!(wrapped_count > 1000 && straight_count > 1000);

    // 2. Deterministic pseudo-random sweep (4,096 triples across varying radii & chords),
    //    verifying exact agreement with the 3-atan2 reference whenever not at an exact
    //    tangent-intersection degeneracy.
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    for _ in 0..4096 {
        let th0 = (next_u() * 2.0 - 1.0) * PI;
        let th1 = (next_u() * 2.0 - 1.0) * PI;
        let ths = (next_u() * 2.0 - 1.0) * PI;
        let r0 = r * (1.05 + 3.0 * next_u());
        let r1 = r * (1.05 + 3.0 * next_u());
        let rs = r * (1.05 + 3.0 * next_u());
        let e0 = [r0 * det::cos(th0), r0 * det::sin(th0)];
        let e1 = [r1 * det::cos(th1), r1 * det::sin(th1)];
        let s = [rs * det::cos(ths), rs * det::sin(ths)];
        let got = wrap_circle_2d(e0, e1, Some(s), r);
        let ref_w = ref_should_wrap(e0, e1, s, r);
        if ref_w.is_none() {
            assert!(got.is_none(), "random false wrap: e0={e0:?} e1={e1:?} s={s:?}");
        } else if let Some((p0, p1, arc_len)) = got {
            let ws = ref_w.unwrap();
            let expected_arc =
                r * (ws - winding_angle_2d(e0, p0) - winding_angle_2d(p1, e1)).abs();
            assert!((arc_len - expected_arc).abs() <= 1.0e-13);
        }
    }
}
