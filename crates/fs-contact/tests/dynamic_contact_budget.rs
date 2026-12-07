//! Gauntlet G0/G2/G3 verification for dynamic per-island contact budgets,
//! reusable solver workspaces, typed `ContactBudgetExceeded` refusals,
//! rank-deficient PSD solves beyond 63 rows, and MuJoCo 4.1.1 `inertiaScale`.

use fs_contact::frictional_multicontact::elliptic::{
    EllipticFrictionalContact, EllipticFrictionalContactError, solve_elliptic_frictional_contacts,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactDeterminacy,
    FrictionalContactError, FrictionalContactWorkspace, IslandInertia, MAX_FRICTIONAL_CONTACTS,
    MAX_RANGE_VARIABLES, MIN_INERTIA_TRACE, NormalVelocityLaw, compute_inertia_scale,
    connected_contact_islands, island_inertia_scale, solve_frictional_contact_islands,
    solve_frictional_contacts, solve_frictional_contacts_in_workspace,
};
use fs_contact::multicontact::{
    MAX_NORMAL_CONTACTS, MultiImpactConfig, MultiImpactDeterminacy, MultiImpactError,
    NormalContactImpact, solve_normal_impacts,
};
use fs_contact::sustained::NaturalMapScales;
use fs_contact::sustained::solve::{
    self as sustained_solve, MAX_CONTACTS as MAX_SUSTAINED_CONTACTS, SolveControls, SolveError,
    SustainedSolveWorkspace,
};
use fs_solver::NewtonKrylovConfig;
use fs_solver::orthant::MAX_GRAM_VARIABLES;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn contact(id: u64, velocity: [f64; 3], mu: f64) -> FrictionalContact {
    FrictionalContact {
        id,
        gap: 0.0,
        activation_tolerance: 0.0,
        relative_velocity: velocity,
        friction_coefficient: mu,
        normal_law: NormalVelocityLaw::NewtonRestitution { coefficient: 0.0 },
    }
}

fn normal_impulse_profile(i: usize, n: usize) -> f64 {
    4.0 * ((i + 1) * (n - i)) as f64 / (n * n) as f64
}

/// Complete Delassus matrix of `n + 1` equal solid spheres of mass `mass` in a
/// straight touching chain (`I = 2/5 m r^2`, normal diag `2/m`, adj `-1/m`,
/// shear diag `7/m`, adj `1.5/m`).
fn sphere_chain_scaled(n: usize, mass: f64) -> Vec<f64> {
    let d = 3 * n;
    let inv_m = 1.0 / mass;
    let mut w = vec![0.0; d * d];
    for i in 0..n {
        for (axis, diagonal, adjacent) in [(0, 2.0, -1.0), (1, 7.0, 1.5), (2, 7.0, 1.5)] {
            let row = 3 * i + axis;
            w[row * d + row] = diagonal * inv_m;
            if i + 1 < n {
                w[row * d + row + 3] = adjacent * inv_m;
                w[(row + 3) * d + row] = adjacent * inv_m;
            }
        }
    }
    w
}

fn chain_response_scaled(p: &[[f64; 3]], mass: f64) -> Vec<[f64; 3]> {
    let inv_m = 1.0 / mass;
    (0..p.len())
        .map(|i| {
            std::array::from_fn(|axis| {
                let (diagonal, adjacent) = if axis == 0 { (2.0, -1.0) } else { (7.0, 1.5) };
                inv_m
                    * (diagonal * p[i][axis]
                        + adjacent * if i > 0 { p[i - 1][axis] } else { 0.0 }
                        + adjacent * if i + 1 < p.len() { p[i + 1][axis] } else { 0.0 })
            })
        })
        .collect()
}

/// Manufactured mixed stick/slide circular Coulomb solution on an `n`-contact
/// connected sphere chain. Under uniform mass scaling `mass -> alpha * mass`,
/// velocities stay invariant and impulses scale by `alpha`.
fn manufactured_chain(
    id_offset: u64,
    n: usize,
    mass: f64,
    restitution: f64,
) -> (Vec<FrictionalContact>, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut impulses = Vec::with_capacity(n);
    let mut after = Vec::with_capacity(n);
    for i in 0..n {
        let pn = mass * normal_impulse_profile(i, n);
        let (tangent, velocity) = match i % 3 {
            0 => ([0.1 * pn, -0.075 * pn], [0.0, 0.0]),
            1 => ([-0.24 * pn, -0.18 * pn], [2.0, 1.5]),
            _ => ([0.18 * pn, -0.24 * pn], [-1.5, 2.0]),
        };
        impulses.push([pn, tangent[0], tangent[1]]);
        after.push([0.0, velocity[0], velocity[1]]);
    }
    let response = chain_response_scaled(&impulses, mass);
    let contacts = (0..n)
        .map(|i| {
            let normal_before = -response[i][0] / (1.0 + restitution);
            after[i][0] = -restitution * normal_before;
            let mut c = contact(
                id_offset + i as u64,
                [
                    normal_before,
                    after[i][1] - response[i][1],
                    after[i][2] - response[i][2],
                ],
                0.3,
            );
            c.normal_law = NormalVelocityLaw::NewtonRestitution {
                coefficient: restitution,
            };
            c
        })
        .collect();
    (contacts, impulses, after)
}

/// Point-contact Delassus Gram matrix `J M^{-1} J^T` for one 6-DOF rigid body
/// of mass `mass` and diagonal inertia `inertia`, with contact frames
/// `[+z normal, +x tangent, +y tangent]`.
fn single_body_gram(arms: &[[f64; 3]], mass: f64, inertia: [f64; 3]) -> Vec<f64> {
    let axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let rows: Vec<[f64; 6]> = arms
        .iter()
        .flat_map(|&r| {
            axes.map(|a| {
                let ang = cross(r, a);
                [a[0], a[1], a[2], ang[0], ang[1], ang[2]]
            })
        })
        .collect();
    let d = rows.len();
    let mut w = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let val: f64 = (0..3)
                .map(|k| {
                    rows[i][k] * rows[j][k] / mass + rows[i][k + 3] * rows[j][k + 3] / inertia[k]
                })
                .sum();
            w[i * d + j] = val;
            w[j * d + i] = val;
        }
    }
    w
}

/// Generate `patches` symmetric 4-corner flat-foot sole patches coplanar at
/// `z = -height` (`4 * patches` contacts total).
fn flat_foot_patches(patches_x: usize, patches_y: usize, height: f64) -> Vec<[f64; 3]> {
    let corners = [[-0.08, -0.05], [0.08, -0.05], [0.08, 0.05], [-0.08, 0.05]];
    let mut arms = Vec::with_capacity(4 * patches_x * patches_y);
    let cx_mid = 0.5 * (patches_x.saturating_sub(1)) as f64;
    let cy_mid = 0.5 * (patches_y.saturating_sub(1)) as f64;
    for px in 0..patches_x {
        for py in 0..patches_y {
            let ox = (px as f64 - cx_mid) * 0.35;
            let oy = (py as f64 - cy_mid) * 0.25;
            for [dx, dy] in corners {
                arms.push([ox + dx, oy + dy, -height]);
            }
        }
    }
    arms
}

/// Assemble the exact rank-deficient 3D Delassus matrix `J M^{-1} J^T` for a
/// vertical stack of `num_boxes` identical rigid boxes resting on a rigid floor,
/// with 4 coplanar flat-face corner contacts at every interface (`4 * num_boxes`
/// contacts total, `12 * num_boxes` rows, exact rank `6 * num_boxes`).
fn vertical_box_stack_delassus(
    num_boxes: usize,
    half_xy: f64,
    half_z: f64,
    mass: f64,
    inertia: [f64; 3],
) -> Vec<f64> {
    let corners = [
        [-half_xy, -half_xy],
        [half_xy, -half_xy],
        [half_xy, half_xy],
        [-half_xy, half_xy],
    ];
    let axes = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let n_contacts = 4 * num_boxes;
    let d = 3 * n_contacts;
    let mut w = vec![0.0; d * d];
    let inv_diag = [
        1.0 / mass,
        1.0 / mass,
        1.0 / mass,
        1.0 / inertia[0],
        1.0 / inertia[1],
        1.0 / inertia[2],
    ];
    // Interface `b` connects box `b` (bottom at -half_z, +J) to either the
    // rigid floor (b == 0) or box `b - 1` (top at +half_z, -J).
    let jacobian_row = |arm: [f64; 3], axis: [f64; 3], sign: f64| -> [f64; 6] {
        let ang = cross(arm, axis);
        [
            sign * axis[0],
            sign * axis[1],
            sign * axis[2],
            sign * ang[0],
            sign * ang[1],
            sign * ang[2],
        ]
    };
    let dot_inv_m = |a: [f64; 6], b: [f64; 6]| -> f64 {
        (0..6).map(|k| a[k] * b[k] * inv_diag[k]).sum()
    };
    for b in 0..num_boxes {
        // Box `b` contributes to interface `b` (bottom face, sign +1) and,
        // if `b + 1 < num_boxes`, interface `b + 1` (top face, sign -1).
        let mut entries: Vec<(usize, [f64; 6])> = Vec::with_capacity(24);
        for (c, &[x, y]) in corners.iter().enumerate() {
            let contact_idx = 4 * b + c;
            let arm_bot = [x, y, -half_z];
            for (axis_idx, &axis) in axes.iter().enumerate() {
                entries.push((3 * contact_idx + axis_idx, jacobian_row(arm_bot, axis, 1.0)));
            }
        }
        if b + 1 < num_boxes {
            for (c, &[x, y]) in corners.iter().enumerate() {
                let contact_idx = 4 * (b + 1) + c;
                let arm_top = [x, y, half_z];
                for (axis_idx, &axis) in axes.iter().enumerate() {
                    entries.push((
                        3 * contact_idx + axis_idx,
                        jacobian_row(arm_top, axis, -1.0),
                    ));
                }
            }
        }
        for &(row_i, ji) in &entries {
            for &(row_j, jj) in &entries {
                w[row_i * d + row_j] += dot_inv_m(ji, jj);
            }
        }
    }
    w
}

/// Normal-only Delassus matrix for a vertical stack of `num_boxes` rigid boxes
/// (`4 * num_boxes` normal contacts, exact rank `3 * num_boxes`).
fn vertical_box_stack_normal_delassus(
    num_boxes: usize,
    half_xy: f64,
    mass: f64,
    inertia_xy: f64,
) -> Vec<f64> {
    let corners = [
        [-half_xy, -half_xy],
        [half_xy, -half_xy],
        [half_xy, half_xy],
        [-half_xy, half_xy],
    ];
    let n = 4 * num_boxes;
    let mut w = vec![0.0; n * n];
    for b in 0..num_boxes {
        let mut rows: Vec<(usize, [f64; 3])> = Vec::with_capacity(8);
        for (c, &[x, y]) in corners.iter().enumerate() {
            rows.push((4 * b + c, [1.0, y, -x]));
        }
        if b + 1 < num_boxes {
            for (c, &[x, y]) in corners.iter().enumerate() {
                rows.push((4 * (b + 1) + c, [-1.0, -y, x]));
            }
        }
        for &(i, ri) in &rows {
            for &(j, rj) in &rows {
                w[i * n + j] +=
                    ri[0] * rj[0] / mass + (ri[1] * rj[1] + ri[2] * rj[2]) / inertia_xy;
            }
        }
    }
    w
}

fn resultant_wrench(arms: &[[f64; 3]], impulses: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for (&r, &p) in arms.iter().zip(impulses) {
        let f = [p[1], p[2], p[0]];
        let t = cross(r, f);
        for a in 0..3 {
            force[a] += f[a];
            torque[a] += t[a];
        }
    }
    (force, torque)
}

fn identity_delassus(n: usize) -> Vec<f64> {
    let d = 3 * n;
    let mut w = vec![0.0; d * d];
    for i in 0..d {
        w[i * d + i] = 1.0;
    }
    w
}

#[test]
fn g0_capacity_constants_workspace_reuse_and_rule_1_1_memory() {
    assert!(MAX_SUSTAINED_CONTACTS >= 256);
    assert!(MAX_FRICTIONAL_CONTACTS >= 256);
    assert!(MAX_RANGE_VARIABLES >= 768);
    assert!(MAX_NORMAL_CONTACTS >= 256);
    assert!(MAX_GRAM_VARIABLES >= 256);

    // Pre-size reusable workspaces for the full 256-contact ceiling and verify
    // peak retained memory is only a few MiB (well below RULE 1.1's 16 GiB cap).
    let mut f_ws = FrictionalContactWorkspace::with_contact_capacity(256).unwrap();
    assert_eq!(f_ws.contact_capacity(), 256);
    assert!(
        f_ws.allocated_bytes() < 6 * 1024 * 1024,
        "256-contact frictional workspace too large: {} bytes",
        f_ws.allocated_bytes()
    );

    let mut s_ws = SustainedSolveWorkspace::with_contact_capacity(256).unwrap();
    assert_eq!(s_ws.contact_capacity(), 256);
    assert!(
        s_ws.allocated_bytes() < 256 * 1024,
        "256-contact sustained workspace too large: {} bytes",
        s_ws.allocated_bytes()
    );

    // Solve a full 256-contact SPD system inside the reusable workspace, then
    // replay it and verify zero workspace capacity growth and exact determinism.
    let n = 256;
    let w = identity_delassus(n);
    let contacts: Vec<_> = (0..n)
        .map(|i| {
            let vt = if i % 2 == 0 { 0.05 } else { 2.0 };
            contact(i as u64, [-1.0, vt, 0.0], 0.25)
        })
        .collect();
    let cfg = FrictionalContactConfig::for_contact_budget(n);
    let first =
        solve_frictional_contacts_in_workspace(&contacts, &w, cfg, &mut f_ws, || false).unwrap();
    let bytes_after_first = f_ws.allocated_bytes();
    assert!(
        bytes_after_first < 8 * 1024 * 1024,
        "256-contact frictional workspace after solve: {bytes_after_first} bytes"
    );
    let second =
        solve_frictional_contacts_in_workspace(&contacts, &w, cfg, &mut f_ws, || false).unwrap();
    assert_eq!(f_ws.allocated_bytes(), bytes_after_first);
    assert_eq!(first, second);
    assert!(first.residuals.max_component() <= 1e-9);
    for (i, p) in first.impulses.iter().enumerate() {
        assert!((p[0] - 1.0).abs() < 1e-10);
        let expected_t = if i % 2 == 0 { -0.05 } else { -0.25 };
        assert!((p[1] - expected_t).abs() < 1e-10);
    }

    // Solve a full 256-contact sustained system inside the reusable workspace.
    let mu = vec![0.25; n];
    let scales = vec![
        NaturalMapScales {
            normal_n_per_m: 25.0,
            tangent_n_per_m: 25.0,
        };
        n
    ];
    let initial = vec![[0.0; 3]; n];
    let s_cfg = SolveControls {
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1e-9,
            relative_tolerance: 0.0,
            ..NewtonKrylovConfig::default()
        },
        difference_step_n: 1e-3,
        force_residual_tolerance_n: 1e-7,
        ..SolveControls::for_contact_budget(n)
    };
    let mut response = |forces: &[[f64; 3]], _: &mut dyn FnMut() -> bool| {
        let mut out = Vec::with_capacity(forces.len());
        for (i, f) in forces.iter().enumerate() {
            let load = if i % 2 == 0 { 4.0 } else { 6.0 };
            out.push([
                0.04 * (f[0] - 20.0),
                0.04 * (load + f[1]),
                0.04 * f[2],
            ]);
        }
        Ok::<_, &'static str>(out)
    };
    let s_first = sustained_solve::solve_in_workspace(
        &mu,
        &scales,
        &initial,
        s_cfg,
        &mut s_ws,
        &mut response,
        &mut || false,
    )
    .unwrap();
    let s_bytes = s_ws.allocated_bytes();
    assert!(s_bytes < 256 * 1024);
    let s_second = sustained_solve::solve_in_workspace(
        &mu,
        &scales,
        &initial,
        s_cfg,
        &mut s_ws,
        &mut response,
        &mut || false,
    )
    .unwrap();
    assert_eq!(s_ws.allocated_bytes(), s_bytes);
    assert_eq!(s_first, s_second);
    assert!(s_first.maximum_residual_n <= 1e-7);
}

#[test]
fn g0_budget_boundary_returns_typed_contact_budget_exceeded() {
    // Frictional multicontact: n = budget succeeds, n = budget + 1 refuses with ContactBudgetExceeded.
    for budget in [1usize, 21, 32, 64] {
        let ok_contacts: Vec<_> = (0..budget)
            .map(|i| contact(i as u64, [-1.0, 0.1, 0.0], 0.3))
            .collect();
        let ok_w = identity_delassus(budget);
        let cfg = FrictionalContactConfig::for_contact_budget(budget);
        let res = solve_frictional_contacts(&ok_contacts, &ok_w, cfg, || false).unwrap();
        assert_eq!(res.impulses.len(), budget);

        let over = budget + 1;
        let over_contacts: Vec<_> = (0..over)
            .map(|i| contact(i as u64, [-1.0, 0.1, 0.0], 0.3))
            .collect();
        let over_w = identity_delassus(over);
        let err = solve_frictional_contacts(&over_contacts, &over_w, cfg, || false).unwrap_err();
        assert!(
            matches!(
                err,
                FrictionalContactError::ContactBudgetExceeded { demand, budget: b }
                    if demand == over && b == budget
            ),
            "expected ContactBudgetExceeded {{ demand: {over}, budget: {budget} }}, got {err:?}"
        );
    }

    // Elliptic frictional multicontact: same typed refusal.
    let e_cfg = FrictionalContactConfig::for_contact_budget(2);
    let e_contacts: Vec<EllipticFrictionalContact> = (0..3)
        .map(|i| contact(i, [-1.0, 0.1, 0.0], 0.3).into())
        .collect();
    let e_err =
        solve_elliptic_frictional_contacts(&e_contacts, &identity_delassus(3), e_cfg, || false)
            .unwrap_err();
    assert!(matches!(
        e_err,
        EllipticFrictionalContactError::ContactBudgetExceeded {
            demand: 3,
            budget: 2
        }
    ));

    // Island solver: two disjoint 20-contact robots fit budget=20 per island,
    // while a single 21-contact connected robot refuses with ContactBudgetExceeded.
    let (c_a, _, _) = manufactured_chain(0, 20, 1.0, 0.0);
    let (c_b, _, _) = manufactured_chain(100, 20, 1.0, 0.0);
    let w_a = sphere_chain_scaled(20, 1.0);
    let w_b = sphere_chain_scaled(20, 1.0);
    let mut scene_contacts = c_a;
    scene_contacts.extend(c_b);
    let mut scene_w = vec![0.0; (3 * 40) * (3 * 40)];
    for i in 0..60 {
        for j in 0..60 {
            scene_w[i * 120 + j] = w_a[i * 60 + j];
            scene_w[(60 + i) * 120 + (60 + j)] = w_b[i * 60 + j];
        }
    }
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(20).unwrap();
    let islands_ok = solve_frictional_contact_islands(
        &scene_contacts,
        &scene_w,
        FrictionalContactConfig::for_contact_budget(20),
        IslandInertia::Unscaled,
        &mut ws,
        || false,
    )
    .unwrap();
    assert_eq!(islands_ok.islands.len(), 2);
    assert_eq!(islands_ok.islands[0].contact_indices.len(), 20);
    assert_eq!(islands_ok.islands[1].contact_indices.len(), 20);

    let (c_over, _, _) = manufactured_chain(0, 21, 1.0, 0.0);
    let w_over = sphere_chain_scaled(21, 1.0);
    let island_err = solve_frictional_contact_islands(
        &c_over,
        &w_over,
        FrictionalContactConfig::for_contact_budget(20),
        IslandInertia::Unscaled,
        &mut ws,
        || false,
    )
    .unwrap_err();
    assert!(matches!(
        island_err,
        FrictionalContactError::ContactBudgetExceeded {
            demand: 21,
            budget: 20
        }
    ));

    // Sustained solve: n = 32 succeeds, n = 33 returns ContactBudgetExceeded before any callback.
    let budget = 32;
    let s_cfg = SolveControls {
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1e-10,
            relative_tolerance: 0.0,
            ..NewtonKrylovConfig::default()
        },
        difference_step_n: 1e-3,
        force_residual_tolerance_n: 1e-8,
        ..SolveControls::for_contact_budget(budget)
    };
    let scales = vec![
        NaturalMapScales {
            normal_n_per_m: 25.0,
            tangent_n_per_m: 25.0,
        };
        budget + 1
    ];
    let mu = vec![0.25; budget + 1];
    let init = vec![[0.0; 3]; budget + 1];
    let ok = sustained_solve::solve(
        &mu[..budget],
        &scales[..budget],
        &init[..budget],
        s_cfg,
        &mut |forces, _| {
            Ok::<_, &'static str>(
                forces
                    .iter()
                    .map(|f| [0.04 * (f[0] - 20.0), 0.04 * f[1], 0.04 * f[2]])
                    .collect(),
            )
        },
        &mut || false,
    )
    .unwrap();
    assert_eq!(ok.forces_n.len(), budget);

    let mut calls = 0usize;
    let s_err = sustained_solve::solve(
        &mu,
        &scales,
        &init,
        s_cfg,
        &mut |_, _| {
            calls += 1;
            Ok::<Vec<[f64; 3]>, &'static str>(vec![])
        },
        &mut || false,
    )
    .unwrap_err();
    assert_eq!(calls, 0);
    assert!(matches!(
        s_err,
        SolveError::ContactBudgetExceeded {
            demand: 33,
            budget: 32
        }
    ));

    // Empty sustained solve keeps ContactCount { supplied: 0, maximum }.
    let empty_err = sustained_solve::solve(
        &[],
        &[],
        &[],
        s_cfg,
        &mut |_, _| Ok::<Vec<[f64; 3]>, &'static str>(vec![]),
        &mut || false,
    )
    .unwrap_err();
    assert!(matches!(
        empty_err,
        SolveError::ContactCount {
            supplied: 0,
            maximum: 32
        }
    ));

    // Normal multicontact: n = 72 succeeds (past old hardcoded 64 ceiling), n = 73 refuses.
    let n_budget = 72;
    let n_contacts = vec![
        NormalContactImpact {
            gap: 0.0,
            activation_tolerance: 0.0,
            relative_normal_speed: -1.0,
            restitution: 0.25,
        };
        n_budget + 1
    ];
    let mut n_w = vec![0.0; n_budget * n_budget];
    for i in 0..n_budget {
        n_w[i * n_budget + i] = 1.0;
    }
    let n_cfg = MultiImpactConfig::for_contact_budget(n_budget);
    let n_ok = solve_normal_impacts(&n_contacts[..n_budget], &n_w, n_cfg, || false).unwrap();
    assert_eq!(n_ok.normal_impulses.len(), n_budget);
    let n_over_w = vec![0.0; (n_budget + 1) * (n_budget + 1)];
    let n_err = solve_normal_impacts(&n_contacts, &n_over_w, n_cfg, || false).unwrap_err();
    assert!(matches!(
        n_err,
        MultiImpactError::ContactBudgetExceeded {
            demand: 73,
            budget: 72
        }
    ));
}

#[test]
fn g2_workload_q_32_contacts_spd_and_rank_deficient_flat_feet() {
    let n = 32;
    let cfg = FrictionalContactConfig::for_contact_budget(n);

    // 1) SPD 32-contact connected chain (Workload Q).
    let w_spd = sphere_chain_scaled(n, 1.0);
    let (contacts_spd, expected_p, expected_v) = manufactured_chain(1, n, 1.0, 0.25);
    let res_spd = solve_frictional_contacts(&contacts_spd, &w_spd, cfg, || false).unwrap();
    assert_eq!(
        res_spd.determinacy,
        FrictionalContactDeterminacy::UniqueImpulses
    );
    assert!(
        res_spd.residuals.max_component() <= 1e-6,
        "SPD 32 residuals: {:?}",
        res_spd.residuals
    );
    for i in 0..n {
        for a in 0..3 {
            assert!((res_spd.impulses[i][a] - expected_p[i][a]).abs() < 1e-8);
            assert!((res_spd.relative_velocities_after[i][a] - expected_v[i][a]).abs() < 1e-8);
        }
    }

    // 2) Rank-deficient PSD 32-contact flat-foot sole (8 four-corner patches,
    //    96 rows > old MAX_RANGE_VARIABLES=63, exact rank 6!).
    let arms = flat_foot_patches(4, 2, 0.3);
    assert_eq!(arms.len(), n);
    let mass = 12.0;
    let inertia = [2.0, 2.5, 3.0];
    let w_psd = single_body_gram(&arms, mass, inertia);
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(n).unwrap();
    for (speed, expected_traction) in [(0.02_f64, 0.02_f64), (2.0_f64, 0.1_f64)] {
        let contacts_psd: Vec<_> = (0..n)
            .map(|i| contact(10 + i as u64, [-1.0, speed * 0.6, speed * 0.8], 0.1))
            .collect();
        let res = solve_frictional_contacts_in_workspace(
            &contacts_psd,
            &w_psd,
            cfg.with_island_inertia(&[mass, mass, mass, inertia[0], inertia[1], inertia[2]])
                .unwrap(),
            &mut ws,
            || false,
        )
        .unwrap();
        let FrictionalContactDeterminacy::UniqueVelocity(witness) = &res.determinacy else {
            panic!("32 coplanar flat-foot contacts must return UniqueVelocity");
        };
        assert_eq!((witness.dimension, witness.rank), (96, 6));
        assert!(
            res.residuals.max_component() <= 1e-6,
            "PSD 32 residuals (speed={speed}): {:?}",
            res.residuals
        );
        let (force, torque) = resultant_wrench(&arms, &res.impulses);
        assert!((force[2] - mass).abs() < 1e-7);
        assert!((force[0] + mass * expected_traction * 0.6).abs() < 1e-7);
        assert!((force[1] + mass * expected_traction * 0.8).abs() < 1e-7);
        for t in torque {
            assert!(t.abs() < 1e-7, "nonzero torque: {torque:?}");
        }
        let after = speed - expected_traction;
        for v in &res.relative_velocities_after {
            assert!(v[0].abs() < 1e-8);
            assert!((v[1] - after * 0.6).abs() < 1e-8);
            assert!((v[2] - after * 0.8).abs() < 1e-8);
        }
        let expected_loss = 0.5 * mass * (1.0 + speed * speed - after * after);
        assert!((res.dissipated_energy - expected_loss).abs() < 1e-6);
    }
}

#[test]
fn g2_workload_h_64_contacts_spd_and_rank_deficient_flat_feet() {
    let n = 64;
    let cfg = FrictionalContactConfig::for_contact_budget(n);
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(n).unwrap();

    // 1) SPD 64-contact connected chain (Workload H, 192 rows).
    let w_spd = sphere_chain_scaled(n, 1.0);
    let (contacts_spd, expected_p, expected_v) = manufactured_chain(1, n, 1.0, 0.3);
    let res_spd =
        solve_frictional_contacts_in_workspace(&contacts_spd, &w_spd, cfg, &mut ws, || false)
            .unwrap();
    assert_eq!(
        res_spd.determinacy,
        FrictionalContactDeterminacy::UniqueImpulses
    );
    assert!(res_spd.residuals.max_component() <= 1e-6);
    for i in 0..n {
        for a in 0..3 {
            assert!((res_spd.impulses[i][a] - expected_p[i][a]).abs() < 1e-7);
            assert!((res_spd.relative_velocities_after[i][a] - expected_v[i][a]).abs() < 1e-7);
        }
    }

    // 2) Rank-deficient PSD 64-contact humanoid flat sole (16 four-corner patches,
    //    192 rows, exact rank 6!).
    let arms = flat_foot_patches(4, 4, 0.25);
    assert_eq!(arms.len(), n);
    let mass = 35.0; // G1 humanoid mass [kg]
    let inertia = [8.0, 9.0, 6.0];
    let w_psd = single_body_gram(&arms, mass, inertia);
    let psd_cfg = cfg
        .with_island_inertia(&[mass, mass, mass, inertia[0], inertia[1], inertia[2]])
        .unwrap();
    for (speed, expected_traction) in [(0.02_f64, 0.02_f64), (1.5_f64, 0.1_f64)] {
        let contacts_psd: Vec<_> = (0..n)
            .map(|i| contact(100 + i as u64, [-1.0, speed, 0.0], 0.1))
            .collect();
        let res =
            solve_frictional_contacts_in_workspace(&contacts_psd, &w_psd, psd_cfg, &mut ws, || {
                false
            })
            .unwrap();
        let FrictionalContactDeterminacy::UniqueVelocity(witness) = &res.determinacy else {
            panic!("64 coplanar flat-foot contacts must return UniqueVelocity");
        };
        assert_eq!((witness.dimension, witness.rank), (192, 6));
        assert!(
            res.residuals.normalized(res.inertia_scale).max_component() <= 1e-6,
            "PSD 64 normalized residuals: {:?}",
            res.residuals.normalized(res.inertia_scale)
        );
        assert!(
            res.residuals.max_component() <= 1e-6,
            "PSD 64 raw residuals: {:?}",
            res.residuals
        );
        let (force, torque) = resultant_wrench(&arms, &res.impulses);
        assert!((force[2] - mass).abs() < 1e-6);
        assert!((force[0] + mass * expected_traction).abs() < 1e-6);
        assert!(force[1].abs() < 1e-6);
        for t in torque {
            assert!(t.abs() < 1e-6);
        }
    }

    // 3) Coupled sustained 64-contact chain solve (> old MAX_CONTACTS=21).
    let mu = vec![0.25; n];
    let scales = vec![
        NaturalMapScales {
            normal_n_per_m: 25.0,
            tangent_n_per_m: 25.0,
        };
        n
    ];
    let initial = vec![[0.0; 3]; n];
    let s_cfg = SolveControls {
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1e-9,
            relative_tolerance: 0.0,
            linear_restart: 64,
            ..NewtonKrylovConfig::default()
        },
        difference_step_n: 1e-3,
        force_residual_tolerance_n: 1e-6,
        ..SolveControls::for_contact_budget(n)
    };
    let mut s_ws = SustainedSolveWorkspace::with_contact_capacity(n).unwrap();
    let s_report = sustained_solve::solve_in_workspace(
        &mu,
        &scales,
        &initial,
        s_cfg,
        &mut s_ws,
        &mut |forces, _| {
            let mut paths = Vec::with_capacity(n);
            for i in 0..n {
                let left = if i > 0 { forces[i - 1][0] } else { 0.0 };
                let right = if i + 1 < n { forces[i + 1][0] } else { 0.0 };
                let fn_eq = 20.0;
                // Strictly diagonally dominant tridiagonal normal coupling.
                let gap = 0.02 * (2.5 * (forces[i][0] - fn_eq)
                    - 0.25 * (left - if i > 0 { fn_eq } else { 0.0 })
                    - 0.25 * (right - if i + 1 < n { fn_eq } else { 0.0 }));
                let slip_x = 0.04 * (if i % 2 == 0 { 3.0 } else { 7.0 } + forces[i][1]);
                let slip_y = 0.04 * forces[i][2];
                paths.push([gap, slip_x, slip_y]);
            }
            Ok::<_, &'static str>(paths)
        },
        &mut || false,
    )
    .unwrap();
    assert!(s_report.maximum_residual_n <= 1e-6);
    for (i, f) in s_report.forces_n.iter().enumerate() {
        assert!((f[0] - 20.0).abs() < 1e-6);
        let want_t = if i % 2 == 0 { -3.0 } else { -5.0 };
        assert!((f[1] - want_t).abs() < 1e-6);
        assert!(s_report.paths_m[i][0] >= 0.0);
    }
}

#[test]
fn g2_100_contact_box_stack_spd_and_rank_deficient_psd() {
    let n = 100;
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(n).unwrap();

    // 1) SPD 100-contact connected sphere chain (300 rows).
    let cfg_spd = FrictionalContactConfig::for_contact_budget(n);
    let w_spd = sphere_chain_scaled(n, 1.0);
    let (contacts_spd, expected_p, _) = manufactured_chain(1, n, 1.0, 0.2);
    let res_spd =
        solve_frictional_contacts_in_workspace(&contacts_spd, &w_spd, cfg_spd, &mut ws, || false)
            .unwrap();
    assert_eq!(
        res_spd.determinacy,
        FrictionalContactDeterminacy::UniqueImpulses
    );
    assert!(
        res_spd.residuals.max_component() <= 1e-6,
        "SPD 100 residuals: {:?}",
        res_spd.residuals
    );
    for i in 0..n {
        for a in 0..3 {
            assert!((res_spd.impulses[i][a] - expected_p[i][a]).abs() < 1e-7);
        }
    }

    // 2) Rank-deficient PSD 100-contact vertical stack of 25 rigid boxes,
    //    4 flat-face corner contacts per interface (300 rows, exact rank 150,
    //    150-dimensional overconstrained pressure/shear nullspace!).
    let num_boxes = 25;
    let mass = 2.0;
    let half_xy = 0.5;
    let half_z = 0.15;
    let inertia = [
        mass * (4.0 * half_xy * half_xy + 4.0 * half_z * half_z) / 12.0,
        mass * (4.0 * half_xy * half_xy + 4.0 * half_z * half_z) / 12.0,
        mass * (8.0 * half_xy * half_xy) / 12.0,
    ];
    let w_stack = vertical_box_stack_delassus(num_boxes, half_xy, half_z, mass, inertia);
    let mut dof_diag = Vec::with_capacity(6 * num_boxes);
    for _ in 0..num_boxes {
        dof_diag.extend_from_slice(&[mass, mass, mass, inertia[0], inertia[1], inertia[2]]);
    }
    let cfg_stack = FrictionalContactConfig::for_contact_budget(n)
        .with_island_inertia(&dof_diag)
        .unwrap();
    // Bottom box hits the rigid floor at -1 m/s; upper boxes move together with
    // it, so interface 0 approaches at -1 m/s and interfaces 1..25 start at 0
    // relative speed (all 100 contacts active and coupled through the stack!).
    let contacts_stack: Vec<_> = (0..n)
        .map(|i| {
            let vn = if i < 4 { -1.0 } else { 0.0 };
            contact(i as u64, [vn, 0.0, 0.0], 0.3)
        })
        .collect();
    let res_stack = solve_frictional_contacts_in_workspace(
        &contacts_stack,
        &w_stack,
        cfg_stack,
        &mut ws,
        || false,
    )
    .unwrap();
    let FrictionalContactDeterminacy::UniqueVelocity(witness) = &res_stack.determinacy else {
        panic!("100-contact 25-box stack must return UniqueVelocity");
    };
    assert_eq!((witness.dimension, witness.rank), (300, 150));
    assert!(
        res_stack.residuals.max_component() <= 1e-6,
        "PSD 100 box-stack raw residuals: {:?}",
        res_stack.residuals
    );
    assert!(
        res_stack
            .residuals
            .normalized(res_stack.inertia_scale)
            .max_component()
            <= 1e-6
    );
    // Exact vertical momentum balance: interface `b` must stop the `(25 - b)`
    // boxes above it, carrying total normal impulse `(25 - b) * mass * 1.0`.
    for b in 0..num_boxes {
        let sum_pn: f64 = (0..4).map(|c| res_stack.impulses[4 * b + c][0]).sum();
        let expected_pn = (num_boxes - b) as f64 * mass;
        assert!(
            (sum_pn - expected_pn).abs() < 1e-6,
            "interface {b}: sum_pn={sum_pn}, expected={expected_pn}"
        );
    }
    for v in &res_stack.relative_velocities_after {
        assert!(v[0].abs() < 1e-7);
        assert!(v[1].abs() < 1e-7);
        assert!(v[2].abs() < 1e-7);
    }
    // Total kinetic energy lost: 25 boxes * 0.5 * m * 1^2 = 25.0 J.
    let expected_ke_loss = 0.5 * (num_boxes as f64) * mass;
    assert!((res_stack.dissipated_energy - expected_ke_loss).abs() < 1e-6);

    // 3) Rank-deficient PSD 100-contact normal impact via multicontact::solve_normal_impacts
    //    (5 adjacent 5-box stacks = 25 boxes = 100 contacts > old 64 cap, rank 75;
    //    verifies both multicontact and fs-solver::orthant::solve_gram_orthant > 64!).
    let sub_boxes = 5;
    let stacks = 5;
    let sub_n = 4 * sub_boxes;
    let w_sub = vertical_box_stack_normal_delassus(sub_boxes, half_xy, mass, inertia[0]);
    let mut w_norm = vec![0.0; n * n];
    for s in 0..stacks {
        let base = s * sub_n;
        for i in 0..sub_n {
            for j in 0..sub_n {
                w_norm[(base + i) * n + (base + j)] = w_sub[i * sub_n + j];
            }
        }
    }
    let norm_contacts: Vec<_> = (0..n)
        .map(|i| NormalContactImpact {
            gap: 0.0,
            activation_tolerance: 0.0,
            relative_normal_speed: if i % sub_n < 4 { -1.0 } else { 0.0 },
            restitution: 0.0,
        })
        .collect();
    let mut norm_cfg = MultiImpactConfig::for_contact_budget(n)
        .with_island_inertia(&dof_diag)
        .unwrap();
    norm_cfg.solver.max_iterations = 2048;
    norm_cfg.solver.gradient_tolerance = 1e-8;
    let norm_res = solve_normal_impacts(&norm_contacts, &w_norm, norm_cfg, || false).unwrap();
    let MultiImpactDeterminacy::UniqueVelocity(nw) = &norm_res.determinacy else {
        panic!("100-contact normal box stack must return UniqueVelocity");
    };
    assert_eq!((nw.dimension, nw.rank), (100, 75));
    assert!((norm_res.dissipated_energy - expected_ke_loss).abs() < 1e-6);

    // 4) Sustained 100-contact solve (mixed stick and slide).
    let mu = vec![0.3; n];
    let scales = vec![
        NaturalMapScales {
            normal_n_per_m: 25.0,
            tangent_n_per_m: 25.0,
        };
        n
    ];
    let init = vec![[0.0; 3]; n];
    let s_cfg = SolveControls {
        newton: NewtonKrylovConfig {
            absolute_tolerance: 1e-9,
            relative_tolerance: 0.0,
            ..NewtonKrylovConfig::default()
        },
        difference_step_n: 1e-3,
        force_residual_tolerance_n: 1e-6,
        ..SolveControls::for_contact_budget(n)
    };
    let mut s_ws = SustainedSolveWorkspace::with_contact_capacity(n).unwrap();
    let s_res = sustained_solve::solve_in_workspace(
        &mu,
        &scales,
        &init,
        s_cfg,
        &mut s_ws,
        &mut |forces, _| {
            Ok::<_, &'static str>(
                forces
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let weight = 10.0 + (i % 5) as f64;
                        let shear = if i % 3 == 0 { 1.5 } else { 6.0 };
                        [0.04 * (f[0] - weight), 0.04 * (shear + f[1]), 0.04 * f[2]]
                    })
                    .collect(),
            )
        },
        &mut || false,
    )
    .unwrap();
    assert!(s_res.maximum_residual_n <= 1e-6);
}

#[test]
fn g0_inertia_scale_invariance_across_six_orders_of_magnitude() {
    // Direct unit check of MuJoCo 4.1.1 inertiaScale formula.
    assert_eq!(compute_inertia_scale(&[]), Some(1.0 / MIN_INERTIA_TRACE));
    assert_eq!(
        compute_inertia_scale(&[1e-20, 1e-21]),
        Some(1.0 / MIN_INERTIA_TRACE)
    );
    assert_eq!(compute_inertia_scale(&[0.25, 0.5, 0.25]), Some(1.0));
    let expected_015 = 1.0 / (0.05_f64 + 0.05_f64 + 0.05_f64);
    let got_015 = compute_inertia_scale(&[0.05, 0.05, 0.05]).unwrap();
    assert_eq!(got_015, expected_015);
    assert!((got_015 - 1.0 / 0.15).abs() <= 2.0 * f64::EPSILON * (1.0 / 0.15));
    assert_eq!(compute_inertia_scale(&[-1.0]), None);
    assert_eq!(compute_inertia_scale(&[f64::NAN]), None);
    assert_eq!(compute_inertia_scale(&[f64::INFINITY]), None);
    assert_eq!(compute_inertia_scale(&[f64::MAX, f64::MAX]), None);

    // 1) SPD 16-contact chain scaled by 1e-3 (50 g), 1.0 (50 kg), 1e+3 (50 t).
    let n = 16;
    let base_mass = 50.0;
    let mut base_iters = None;
    let mut base_impulses: Option<Vec<[f64; 3]>> = None;
    let mut base_velocities: Option<Vec<[f64; 3]>> = None;
    for alpha in [1e-3_f64, 1.0_f64, 1e3_f64] {
        let m = base_mass * alpha;
        let w = sphere_chain_scaled(n, m);
        let (contacts, _, _) = manufactured_chain(1, n, m, 0.25);
        let dof_diag = vec![m; 6 * (n + 1)];
        let scale = island_inertia_scale(&dof_diag).unwrap();
        let mut cfg = FrictionalContactConfig::for_contact_budget(n)
            .with_island_inertia(&dof_diag)
            .unwrap();
        cfg.newton.relative_tolerance = 0.0;
        cfg.newton.absolute_tolerance = 1e-11;
        let res = solve_frictional_contacts(&contacts, &w, cfg, || false).unwrap();
        assert_eq!(res.inertia_scale, scale);
        let iters = res.nonlinear.as_ref().unwrap().iterations;
        let norm_res = res.residuals.normalized(scale);
        assert!(
            norm_res.max_component() <= 1e-9,
            "alpha={alpha}: normalized residuals {norm_res:?}"
        );
        if let Some(expected_iters) = base_iters {
            assert_eq!(
                iters, expected_iters,
                "Newton iteration count drifted at alpha={alpha}"
            );
        } else {
            base_iters = Some(iters);
        }
        let scaled_p: Vec<[f64; 3]> = res
            .impulses
            .iter()
            .map(|p| [p[0] / alpha, p[1] / alpha, p[2] / alpha])
            .collect();
        if let Some(bp) = &base_impulses {
            for (a, b) in scaled_p.iter().zip(bp) {
                for k in 0..3 {
                    assert!(
                        (a[k] - b[k]).abs() <= 1e-9 * (1.0 + b[k].abs()),
                        "alpha={alpha}: impulse mismatch {} vs {}",
                        a[k],
                        b[k]
                    );
                }
            }
        } else {
            base_impulses = Some(scaled_p);
        }
        if let Some(bv) = &base_velocities {
            for (a, b) in res.relative_velocities_after.iter().zip(bv) {
                for k in 0..3 {
                    assert!((a[k] - b[k]).abs() <= 1e-10);
                }
            }
        } else {
            base_velocities = Some(res.relative_velocities_after.clone());
        }
    }

    // 2) Same-scene mixed-scale two-island PSD solve: 50 g light tool (island 0)
    //    alongside 50 t heavy body (island 1), each on a 4-corner flat foot!
    let foot_arms = flat_foot_patches(1, 1, 0.2);
    let m_light = 0.05; // 50 g
    let i_light = [0.002, 0.002, 0.003];
    let m_heavy = 50_000.0; // 50 t (1e6x heavier!)
    let i_heavy = [2_000.0, 2_000.0, 3_000.0];
    let w_light = single_body_gram(&foot_arms, m_light, i_light);
    let w_heavy = single_body_gram(&foot_arms, m_heavy, i_heavy);
    let mut w_scene = vec![0.0; 24 * 24];
    for i in 0..12 {
        for j in 0..12 {
            w_scene[i * 24 + j] = w_light[i * 12 + j];
            w_scene[(12 + i) * 24 + (12 + j)] = w_heavy[i * 12 + j];
        }
    }
    let scene_contacts: Vec<_> = (0..8)
        .map(|i| contact(i as u64, [-1.0, 1.5, 0.0], 0.1))
        .collect();
    let dof_diag = [
        m_light, m_light, m_light, i_light[0], i_light[1], i_light[2], m_heavy, m_heavy, m_heavy,
        i_heavy[0], i_heavy[1], i_heavy[2],
    ];
    let dofs_light = [0usize, 1, 2, 3, 4, 5];
    let dofs_heavy = [6usize, 7, 8, 9, 10, 11];
    let contact_dofs: [&[usize]; 8] = [
        &dofs_light,
        &dofs_light,
        &dofs_light,
        &dofs_light,
        &dofs_heavy,
        &dofs_heavy,
        &dofs_heavy,
        &dofs_heavy,
    ];
    let mut cfg = FrictionalContactConfig::for_contact_budget(4);
    cfg.newton.relative_tolerance = 0.0;
    cfg.newton.absolute_tolerance = 1e-11;
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(4).unwrap();
    let mixed = solve_frictional_contact_islands(
        &scene_contacts,
        &w_scene,
        cfg,
        IslandInertia::FromDofDiagonal {
            dof_inertia_diagonal: &dof_diag,
            contact_dofs: &contact_dofs,
        },
        &mut ws,
        || false,
    )
    .unwrap();
    assert_eq!(mixed.islands.len(), 2);
    let ratio = mixed.islands[0].inertia_scale / mixed.islands[1].inertia_scale;
    assert!((ratio - 1e6).abs() < 1e-6);
    assert_eq!(
        mixed.islands[0].result.nonlinear.as_ref().unwrap().iterations,
        mixed.islands[1].result.nonlinear.as_ref().unwrap().iterations,
    );
    assert!(mixed.normalized_residuals.max_component() <= 1e-9);
    // Light spoon's raw impulse error must be ~1e6x tighter than the 50 t body!
    assert!(mixed.islands[0].result.residuals.normal_impulse_violation <= 1e-10);
    assert!(mixed.islands[0].result.residuals.sliding_impulse_residual <= 1e-10);

    // 3) Sustained contact solver mass-scaling invariance across [1e-3, 1.0, 1e+3].
    let mut s_base_iters = None;
    let mut s_base_norm_res: Option<f64> = None;
    let h = 0.4;
    let g = 10.0;
    for alpha in [1e-3_f64, 1.0_f64, 1e3_f64] {
        let m = 2.0 * alpha;
        let half_mob = h * h / (2.0 * m);
        let s_cfg = SolveControls {
            newton: NewtonKrylovConfig {
                absolute_tolerance: 1e-11,
                relative_tolerance: 0.0,
                ..NewtonKrylovConfig::default()
            },
            difference_step_n: 1e-3,
            force_residual_tolerance_n: 1e-9,
            ..SolveControls::default()
        }
        .with_island_inertia::<&'static str>(&[m, m, m])
        .unwrap();
        let sc = NaturalMapScales {
            normal_n_per_m: 12.5 * m,
            tangent_n_per_m: 12.5 * m,
        };
        let rep = sustained_solve::solve(
            &[0.25],
            &[sc],
            &[[0.0; 3]],
            s_cfg,
            &mut |forces, _| {
                let f = forces[0];
                Ok::<_, &'static str>(vec![[
                    half_mob * (f[0] - m * g),
                    h * 3.0 + half_mob * f[1],
                    half_mob * f[2],
                ]])
            },
            &mut || false,
        )
        .unwrap();
        let iters = rep.nonlinear.iterations;
        if let Some(expected) = s_base_iters {
            assert_eq!(iters, expected, "sustained iters drifted at alpha={alpha}");
        } else {
            s_base_iters = Some(iters);
        }
        assert!((rep.forces_n[0][0] / alpha - 20.0).abs() < 1e-8);
        assert!((rep.forces_n[0][1] / alpha + 5.0).abs() < 1e-8);
        assert!(rep.normalized_residual() <= 1e-9);
        if let Some(base_r) = s_base_norm_res {
            assert!((rep.normalized_residual() - base_r).abs() <= 1e-10);
        } else {
            s_base_norm_res = Some(rep.normalized_residual());
        }
    }
}

#[test]
fn g3_two_disjoint_32_contact_islands_match_64_contact_monolithic() {
    // 1) SPD: two disjoint 32-contact connected sphere chains, interleaved in
    //    caller index order so index remapping is thoroughly exercised.
    let (c_a, _, _) = manufactured_chain(10, 32, 1.0, 0.25);
    let (c_b, _, _) = manufactured_chain(200, 32, 2.5, 0.15);
    let w_a = sphere_chain_scaled(32, 1.0);
    let w_b = sphere_chain_scaled(32, 2.5);
    let n = 64;
    let d = 3 * n;
    let mut contacts = Vec::with_capacity(n);
    let mut origin = Vec::with_capacity(n); // (island_id, local_idx)
    for k in 0..32 {
        contacts.push(c_a[k]);
        origin.push((0usize, k));
        contacts.push(c_b[k]);
        origin.push((1usize, k));
    }
    let mut w_full = vec![0.0; d * d];
    for i in 0..n {
        let (ia, la) = origin[i];
        for j in 0..n {
            let (ib, lb) = origin[j];
            if ia != ib {
                continue;
            }
            let src = if ia == 0 { &w_a } else { &w_b };
            for a in 0..3 {
                for b in 0..3 {
                    w_full[(3 * i + a) * d + (3 * j + b)] = src[(3 * la + a) * 96 + (3 * lb + b)];
                }
            }
        }
    }

    let detected = connected_contact_islands(n, &w_full).unwrap();
    assert_eq!(detected.len(), 2);
    assert_eq!(detected[0].len(), 32);
    assert_eq!(detected[1].len(), 32);

    let mono_cfg = FrictionalContactConfig::for_contact_budget(64);
    let mono = solve_frictional_contacts(&contacts, &w_full, mono_cfg, || false).unwrap();

    let island_cfg = FrictionalContactConfig::for_contact_budget(32);
    let mut ws = FrictionalContactWorkspace::with_contact_capacity(32).unwrap();
    let split = solve_frictional_contact_islands(
        &contacts,
        &w_full,
        island_cfg,
        IslandInertia::Unscaled,
        &mut ws,
        || false,
    )
    .unwrap();

    assert_eq!(split.islands.len(), 2);
    assert_eq!(split.active_indices, mono.active_indices);
    assert!(
        (split.relative_work - mono.relative_work).abs() <= 1e-11,
        "work diff: {}",
        (split.relative_work - mono.relative_work).abs()
    );
    assert!((split.dissipated_energy - mono.dissipated_energy).abs() <= 1e-11);
    for i in 0..n {
        assert!((split.normal_targets[i] - mono.normal_targets[i]).abs() <= 1e-15);
        for a in 0..3 {
            assert!(
                (split.impulses[i][a] - mono.impulses[i][a]).abs() <= 1e-11,
                "impulse[{i}][{a}] diff: {}",
                (split.impulses[i][a] - mono.impulses[i][a]).abs()
            );
            assert!(
                (split.relative_velocities_after[i][a] - mono.relative_velocities_after[i][a])
                    .abs()
                    <= 1e-11,
                "vel[{i}][{a}] diff: {}",
                (split.relative_velocities_after[i][a] - mono.relative_velocities_after[i][a])
                    .abs()
            );
        }
    }

    // 2) PSD: two disjoint 32-contact rank-deficient 4-corner flat-sole bodies
    //    (64 contacts total, 192 rows, rank 6 + 6 = 12).
    let arms_a = flat_foot_patches(4, 2, 0.25);
    let arms_b = flat_foot_patches(2, 4, 0.30);
    let wp_a = single_body_gram(&arms_a, 8.0, [2.0, 2.2, 2.5]);
    let wp_b = single_body_gram(&arms_b, 14.0, [3.0, 3.5, 4.0]);
    let mut wp_full = vec![0.0; d * d];
    for i in 0..96 {
        for j in 0..96 {
            wp_full[i * d + j] = wp_a[i * 96 + j];
            wp_full[(96 + i) * d + (96 + j)] = wp_b[i * 96 + j];
        }
    }
    let mut psd_contacts = Vec::with_capacity(64);
    for i in 0..32 {
        psd_contacts.push(contact(i as u64, [-1.0, 0.02, 0.0], 0.1));
    }
    for i in 0..32 {
        psd_contacts.push(contact(100 + i as u64, [-1.2, 1.8, -0.4], 0.1));
    }
    let mono_psd =
        solve_frictional_contacts(&psd_contacts, &wp_full, mono_cfg, || false).unwrap();
    let split_psd = solve_frictional_contact_islands(
        &psd_contacts,
        &wp_full,
        island_cfg,
        IslandInertia::Unscaled,
        &mut ws,
        || false,
    )
    .unwrap();
    assert_eq!(split_psd.islands.len(), 2);
    assert_eq!(split_psd.active_indices, mono_psd.active_indices);
    assert!((split_psd.relative_work - mono_psd.relative_work).abs() <= 1e-11);
    assert!((split_psd.dissipated_energy - mono_psd.dissipated_energy).abs() <= 1e-11);
    for i in 0..64 {
        for a in 0..3 {
            assert!(
                (split_psd.relative_velocities_after[i][a]
                    - mono_psd.relative_velocities_after[i][a])
                    .abs()
                    <= 1e-11,
                "psd vel[{i}][{a}] diff: {}",
                (split_psd.relative_velocities_after[i][a]
                    - mono_psd.relative_velocities_after[i][a])
                    .abs()
            );
        }
    }
    let (fa_m, ta_m) = resultant_wrench(&arms_a, &mono_psd.impulses[..32]);
    let (fa_s, ta_s) = resultant_wrench(&arms_a, &split_psd.impulses[..32]);
    let (fb_m, tb_m) = resultant_wrench(&arms_b, &mono_psd.impulses[32..]);
    let (fb_s, tb_s) = resultant_wrench(&arms_b, &split_psd.impulses[32..]);
    for a in 0..3 {
        assert!((fa_m[a] - fa_s[a]).abs() <= 1e-11);
        assert!((ta_m[a] - ta_s[a]).abs() <= 1e-11);
        assert!((fb_m[a] - fb_s[a]).abs() <= 1e-11);
        assert!((tb_m[a] - tb_s[a]).abs() <= 1e-11);
    }
}
