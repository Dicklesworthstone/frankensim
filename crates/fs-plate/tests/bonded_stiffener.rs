//! Verification battery for finite-thickness compliant adhesive shear transfer
//! between shells and curved eccentric Timoshenko reinforcements (`frankensim-gok0x`).
//!
//! Covers:
//! 1. Volkersen analytic shear-lag transfer length $\ell_{\text{lag}} = \sqrt{EA t_g / (G_g w_g)}$
//!    on a prescribed fixed substrate (including $\sqrt{2}$ bond-thickness scaling and
//!    exact shear-force equilibrium $\sum F_{f,s,x} = P$).
//! 2. Exact zero strain energy, zero virtual work, and zero viscous dissipation under
//!    all 6 rigid-body modes (including 3-D common rigid rotations!) on a curved
//!    cylindrical shell + curved eccentric Timoshenko stiffener across a finite 2.5 mm
//!    adhesive layer, plus equal-and-opposite adhesive-face wrench equilibrium
//!    $\mathbf{M}_{f,b} + \mathbf{M}_{f,s} + \mathbf{d}_g \times \mathbf{F}_{f,b} = \mathbf{0}$.
//! 3. Convergence to both detached (bare shell) and rigid (`tie_beams_to_shells`) limits.
//! 4. Curved cylindrical panel under an independent off-centerline tap: static/modal
//!    ordering and Newmark-$\beta$ transient ringdown First-Law dissipation closure.
//! 5. Hostile card, geometry, budget, and cancellation refusals.

use fs_math::det;
use fs_plate::shell::bonded_stiffener::{
    AdhesiveBondCard, BondedStiffenerOnShell, StiffenerNodeConstraint, bond_stiffeners_to_shells,
};
use fs_plate::shell::junction::{
    BeamOnShell, BeamSectionClass, RotationCoupling, ShellComponent, TieBudget, TieSide,
    tie_beams_to_shells,
    tie_shells,
};
use fs_plate::shell::stiffened::BeamSection;
use fs_plate::shell::stiffened::timoshenko::{BeamKind, ShearAreas};
use fs_plate::shell::{ShellMesh, ShellSupport, assemble_shell};
use fs_plate::{PlateError, PlateSection};
use fs_sparse::Csr;

fn rect_shell(
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    nx: usize,
    ny: usize,
    z: f64,
) -> ShellMesh {
    let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        let y = y0 + (y1 - y0) * (iy as f64 / ny as f64);
        for ix in 0..=nx {
            let x = x0 + (x1 - x0) * (ix as f64 / nx as f64);
            nodes.push([x, y, z]);
        }
    }
    let mut tris = Vec::with_capacity(2 * nx * ny);
    let stride = nx + 1;
    for iy in 0..ny {
        for ix in 0..nx {
            let v00 = iy * stride + ix;
            let v10 = v00 + 1;
            let v01 = (iy + 1) * stride + ix;
            let v11 = v01 + 1;
            tris.push([v00, v10, v11]);
            tris.push([v00, v11, v01]);
        }
    }
    ShellMesh::new(nodes, tris).expect("valid rectangular shell")
}

/// Cylindrical arch shell of radius `radius`, spanning arc angle `[-half_angle, +half_angle]`
/// around the Y axis (`x = R sin(phi), z = R cos(phi)`) and width `y in [-half_w, +half_w]`.
/// Outward normals point radially outward `(sin(phi), 0, cos(phi))`.
fn cylindrical_arch_shell(
    radius: f64,
    half_angle_rad: f64,
    half_width: f64,
    n_arc: usize,
    n_y: usize,
) -> ShellMesh {
    let mut nodes = Vec::with_capacity((n_arc + 1) * (n_y + 1));
    for iy in 0..=n_y {
        let y = -half_width + 2.0 * half_width * (iy as f64 / n_y as f64);
        for ia in 0..=n_arc {
            let phi = -half_angle_rad + 2.0 * half_angle_rad * (ia as f64 / n_arc as f64);
            let (s, c) = det::sin_cos(phi);
            nodes.push([radius * s, y, radius * c]);
        }
    }
    let mut tris = Vec::with_capacity(2 * n_arc * n_y);
    let stride = n_arc + 1;
    for iy in 0..n_y {
        for ia in 0..n_arc {
            let v00 = iy * stride + ia;
            let v10 = v00 + 1;
            let v01 = (iy + 1) * stride + ia;
            let v11 = v01 + 1;
            // Winding produces outward radial normal `(sin phi, 0, cos phi)`.
            tris.push([v00, v10, v11]);
            tris.push([v00, v11, v01]);
        }
    }
    ShellMesh::new(nodes, tris).expect("valid cylindrical arch shell")
}

fn rectangular_timoshenko_section(
    young_pa: f64,
    poisson: f64,
    density_kg_m3: f64,
    width_m: f64,
    height_m: f64,
) -> (BeamSection, BeamKind) {
    let g_pa = young_pa / (2.0 * (1.0 + poisson));
    let area = width_m * height_m;
    let iy = width_m * height_m * height_m * height_m / 12.0;
    let iz = height_m * width_m * width_m * width_m / 12.0;
    // Rectangular Saint-Venant torsion approximation for moderate aspect ratio.
    let (a, b) = if width_m >= height_m {
        (width_m, height_m)
    } else {
        (height_m, width_m)
    };
    let j = a * b * b * b * (1.0 / 3.0 - 0.21 * (b / a) * (1.0 - (b / a) * (b / a) * (b / a) * (b / a) / 12.0));
    let kappa = 5.0 / 6.0;
    (
        BeamSection {
            young_pa,
            shear_pa: g_pa,
            density_kg_m3,
            area_m2: area,
            iy_m4: iy,
            iz_m4: iz,
            torsion_m4: j,
        },
        BeamKind::Timoshenko(ShearAreas {
            y_m2: kappa * area,
            z_m2: kappa * area,
        }),
    )
}

fn csr_to_dense(mat: &Csr) -> Vec<Vec<f64>> {
    let n = mat.nrows();
    let mut dense = vec![vec![0.0; n]; n];
    for r in 0..n {
        let (cols, vals) = mat.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            dense[r][c] += v;
        }
    }
    dense
}

fn csr_matvec(mat: &Csr, x: &[f64]) -> Vec<f64> {
    let n = mat.nrows();
    let mut out = vec![0.0; n];
    for (r, slot) in out.iter_mut().enumerate() {
        let (cols, vals) = mat.row(r);
        let mut s = 0.0;
        for (&c, &v) in cols.iter().zip(vals) {
            s += v * x[c];
        }
        *slot = s;
    }
    out
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn solve_dense_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_abs = a[k][k].abs();
        for (r, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > piv_abs {
                piv_abs = row[k].abs();
                piv_row = r;
            }
        }
        assert!(piv_abs > 1e-24, "singular system at pivot {k}");
        if piv_row != k {
            a.swap(k, piv_row);
            b.swap(k, piv_row);
        }
        let inv = 1.0 / a[k][k];
        for r in (k + 1)..n {
            let factor = a[r][k] * inv;
            if factor == 0.0 {
                continue;
            }
            a[r][k] = 0.0;
            for c in (k + 1)..n {
                a[r][c] -= factor * a[k][c];
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in (k + 1)..n {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    x
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    det::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

// ---------------------------------------------------------------------------
// 1. Volkersen Analytic Shear-Lag Transfer Length Oracle on Prescribed Substrate
// ---------------------------------------------------------------------------

#[test]
fn g1_volkersen_shear_lag_transfer_length_on_prescribed_substrate() {
    // Prescribed rigid substrate: clamp the entire bonded centerline (`y = 0`) and
    // all substrate nodes except one unbonded corner (`node 0`, leaving 6 valid SPD
    // shell DOFs so `assemble_shell` has a non-empty free space while keeping the
    // dense Volkersen solve fast even at `nx = 80`).
    let length = 0.40_f64;
    let ny = 2usize;
    let shell_h = 0.004_f64;

    // Aluminum reinforcement bar (`E = 70 GPa`, `w = 20 mm`, `h_b = 4 mm`, `e_b = 2 mm`).
    let (beam_sec, beam_kind) = rectangular_timoshenko_section(70e9, 0.33, 2700.0, 0.02, 0.004);
    let ea = beam_sec.young_pa * beam_sec.area_m2;
    let e_b = 0.002_f64;

    let run_volkersen = |nx: usize, t_g: f64| -> (f64, f64, f64, f64) {
        let mesh = rect_shell(0.0, length, -0.02, 0.02, nx, ny, 0.0);
        let sec = PlateSection::isotropic(70e9, 0.33, shell_h, 2700.0).unwrap();
        // Master centerline polyline along `y = 0` (`iy = 1`).
        let master_nodes: Vec<usize> = (0..=nx).map(|ix| (nx + 1) + ix).collect();
        let clamped_substrate: Vec<usize> = (1..mesh.nodes.len()).collect();
        let shell_model =
            assemble_shell(&mesh, &sec, &clamped_substrate, ShellSupport::Clamped).unwrap();
        let h_vec = vec![shell_h; mesh.nodes.len()];
        let comps = [ShellComponent {
            id: 0,
            mesh: &mesh,
            model: &shell_model,
            nodal_thickness_m: &h_vec,
        }];
        let budget = TieBudget {
            max_segments: 256,
            max_slave_dofs: 1024,
            gap_tolerance_m: 1e-6,
            angle_tolerance_rad: 1e-3,
        };
        let tied = tie_shells(&comps, &[], budget, || false).unwrap();

        // Pure Volkersen axial shear-lag mode: fix transverse/rotational DOFs on bar nodes,
        // leaving only axial translation `u_x` free along `0..=nx`.
        let axial_only_constraints: Vec<StiffenerNodeConstraint> = (0..=nx)
            .map(|node| StiffenerNodeConstraint {
                node,
                fixed: [false, true, true, true, true, true],
            })
            .collect();

        let card = AdhesiveBondCard::isotropic(
            t_g,
            0.020,
            100.0e6, // G_g = 100 MPa structural epoxy shear modulus
            280.0e6, // E_g = 280 MPa peel modulus
            0.0,
            0.0,
            "Volkersen-1938-structural-epoxy-benchmark",
        );
        let l_lag = card.volkersen_transfer_length_m(ea);
        let z_centroid = 0.5 * shell_h + t_g + e_b;
        let beam_nodes: Vec<[f64; 3]> = (0..=nx)
            .map(|ix| [length * (ix as f64 / nx as f64), 0.0, z_centroid])
            .collect();
        let st = BondedStiffenerOnShell {
            beam_nodes_m: &beam_nodes,
            section_z: [0.0, 0.0, 1.0],
            section: beam_sec,
            kind: beam_kind,
            master: TieSide {
                component: 0,
                nodes: master_nodes,
            },
            side: 1,
            centroid_height_above_adhesive_m: e_b,
            bond: card,
            rotations: RotationCoupling::Full,
            constraints: &axial_only_constraints,
        };
        let bonded = bond_stiffeners_to_shells(&tied, &comps, &[st], budget, || false)
            .expect("assemble Volkersen bonded bar");

        // Apply axial pull `P = 1000 N` at right end `x = L`.
        let p_pull = 1000.0_f64;
        let shell_load = vec![0.0; 6 * mesh.nodes.len()];
        let mut beam_load = vec![0.0; 6 * beam_nodes.len()];
        beam_load[6 * nx] = p_pull;
        let rhs = bonded
            .project_loads(&tied, &[&shell_load], &[&beam_load])
            .unwrap();
        let q = solve_dense_linear(csr_to_dense(&bonded.model.k), rhs);
        let u_beam = bonded.expand_stiffener(0, &q).unwrap();

        // Exact Volkersen closed-form solution for free left end (`u'(0) = 0`) and
        // pulled right end (`EA u'(L) = P`):
        //   u(x) = (P * l_lag / EA) * cosh(x / l_lag) / sinh(L / l_lag).
        let cosh = |z: f64| 0.5 * (det::exp(z) + det::exp(-z));
        let sinh = |z: f64| 0.5 * (det::exp(z) - det::exp(-z));
        let denom = sinh(length / l_lag);
        let u_tip_exact = (p_pull * l_lag / ea) * cosh(length / l_lag) / denom;
        let mut max_rel_err = 0.0_f64;
        for i in 0..=nx {
            let x = length * (i as f64 / nx as f64);
            let u_exact = (p_pull * l_lag / ea) * cosh(x / l_lag) / denom;
            let err = (u_beam[6 * i] - u_exact).abs() / u_tip_exact;
            if err > max_rel_err {
                max_rel_err = err;
            }
        }

        // Recover adhesive shear transfer and verify exact static equilibrium:
        // sum of shear forces transferred onto the substrate equals `P_pull`!
        let states = bonded.bond_kinematics_and_wrenches(&q, None).unwrap();
        let total_shear_x: f64 = states.iter().map(|s| s.force_on_shell_face_n[0]).sum();
        let force_err = (total_shear_x - p_pull).abs() / p_pull;

        // Recover effective transfer length from near-tip exponential decay between
        // x1 = 0.70 L and x2 = 0.95 L (`u(x2) / u(x1) ~ exp((x2 - x1) / l_lag)` when L >> l_lag).
        let i1 = (nx * 70) / 100;
        let i2 = (nx * 95) / 100;
        let dx = length * ((i2 - i1) as f64 / nx as f64);
        let l_est = dx / det::ln(u_beam[6 * i2] / u_beam[6 * i1]);

        (l_lag, l_est, max_rel_err, force_err)
    };

    // Nodal dual-mortar lumping has exact O(h^2) Volkersen tip error
    // `1 - 1 / sqrt(1 + (h / (2 * l_lag))^2)` (`4.4346e-3` at `nx = 40`,
    // dropping 4x to `1.1142e-3 < 0.2%` at `nx = 80`). Verify both the exact
    // O(h^2) convergence order and the < 0.2% resolved accuracy target.
    let (l1_coarse, _, err1_coarse, ferr1_coarse) = run_volkersen(40, 0.001);
    let (l1, l1_est, err1, ferr1) = run_volkersen(80, 0.001);
    assert!((l1_coarse - l1).abs() < 1e-15);
    assert!(ferr1_coarse < 1.0e-11);
    let h_ratio_err = err1_coarse / err1;
    assert!(
        (h_ratio_err - 4.0).abs() < 0.1,
        "expected O(h^2) 4x Volkersen error reduction from nx=40 to nx=80, got {h_ratio_err:.3}x ({err1_coarse:.4e} -> {err1:.4e})"
    );
    assert!(
        err1 < 2.0e-3,
        "Volkersen displacement profile error {err1:.4e} exceeded 0.2% at nx=80 (l_lag={l1:.4} m)"
    );
    assert!(
        ferr1 < 1.0e-11,
        "total adhesive shear force did not balance applied tension: rel err {ferr1:.3e}"
    );
    assert!(
        ((l1_est - l1) / l1).abs() < 0.02,
        "extracted transfer length {l1_est:.5} m drifted from analytic {l1:.5} m"
    );

    // Doubling adhesive thickness `t_g -> 2 t_g` must scale transfer length by `sqrt(2)`.
    let (l2, l2_est, err2, ferr2) = run_volkersen(80, 0.002);
    assert!(err2 < 2.0e-3);
    assert!(ferr2 < 1.0e-11);
    let ratio = l2_est / l1_est;
    let expected_ratio = l2 / l1; // exact sqrt(2)
    assert!(
        (ratio - expected_ratio).abs() < 0.025,
        "2x thickness transfer-length ratio {ratio:.4} vs analytic sqrt(2) = {expected_ratio:.4}"
    );
}

// ---------------------------------------------------------------------------
// 2. Curved Shell + Curved Eccentric Stiffener: Zero Rigid-Rotation Work,
//    Equal/Opposite Face Wrenches, and Nonnegative Dissipation
// ---------------------------------------------------------------------------

#[test]
fn g0_curved_shell_zero_rigid_rotation_work_face_wrenches_and_nonnegative_dissipation() {
    let radius = 0.60_f64;
    let half_angle = 0.45_f64; // ~51.6 deg curved arch
    let half_w = 0.12_f64;
    let n_arc = 10usize;
    let n_y = 2usize;
    let shell_h = 0.005_f64;

    let mesh = cylindrical_arch_shell(radius, half_angle, half_w, n_arc, n_y);
    let sec = PlateSection::isotropic(70e9, 0.33, shell_h, 2700.0).unwrap();
    // Unconstrained (Free) shell so all 6 rigid-body modes live in the free space!
    let shell_model = assemble_shell(&mesh, &sec, &[], ShellSupport::Free).unwrap();
    let h_vec = vec![shell_h; mesh.nodes.len()];
    let comps = [ShellComponent {
        id: 0,
        mesh: &mesh,
        model: &shell_model,
        nodal_thickness_m: &h_vec,
    }];
    let budget = TieBudget {
        max_segments: 128,
        max_slave_dofs: 512,
        gap_tolerance_m: 0.005,
        angle_tolerance_rad: 0.25,
    };
    let tied = tie_shells(&comps, &[], budget, || false).unwrap();

    // Master curved centerline (`iy = 1`) vs NON-MATCHING 13-node curved Timoshenko stiffener
    // across a finite `2.5 mm` viscoelastic adhesive layer (`e_b = 12 mm`).
    let master_nodes: Vec<usize> = (0..=n_arc).map(|ia| (n_arc + 1) + ia).collect();
    let t_g = 0.0025_f64;
    let e_b = 0.012_f64;
    let r_beam = radius + 0.5 * shell_h + t_g + e_b;
    let n_beam = 13usize;
    let beam_nodes: Vec<[f64; 3]> = (0..n_beam)
        .map(|i| {
            let phi = -half_angle + 2.0 * half_angle * (i as f64 / (n_beam - 1) as f64);
            let (s, c) = det::sin_cos(phi);
            [r_beam * s, 0.0, r_beam * c]
        })
        .collect();

    let (beam_sec, beam_kind) = rectangular_timoshenko_section(110e9, 0.30, 4400.0, 0.018, 0.024);
    let card = AdhesiveBondCard::isotropic(
        t_g,
        0.018,
        850.0e6,
        2.2e9,
        1500.0,
        3500.0,
        "curved-arch-finite-bond-epoxy-viscoelastic-v1",
    );
    let st = BondedStiffenerOnShell {
        beam_nodes_m: &beam_nodes,
        section_z: [0.0, 1.0, 0.0],
        section: beam_sec,
        kind: beam_kind,
        master: TieSide {
            component: 0,
            nodes: master_nodes,
        },
        side: 1,
        centroid_height_above_adhesive_m: e_b,
        bond: card,
        rotations: RotationCoupling::Full,
        constraints: &[],
    };
    let bonded = bond_stiffeners_to_shells(&tied, &comps, &[st], budget, || false)
        .expect("assemble curved arch bonded stiffener");
    let c_bond = bonded.bond_damping.as_ref().expect("damping present");

    // 1. Exact symmetry of K, M, K_bond, C_bond.
    for (name, mat) in [
        ("K", &bonded.model.k),
        ("M", &bonded.model.m),
        ("K_bond", &bonded.bond_stiffness),
        ("C_bond", c_bond),
    ] {
        let d = csr_to_dense(mat);
        let mut max_asym = 0.0_f64;
        let mut scale = 1.0_f64;
        for i in 0..d.len() {
            for j in 0..d.len() {
                scale = scale.max(d[i][j].abs());
                max_asym = max_asym.max((d[i][j] - d[j][i]).abs());
            }
        }
        assert!(
            max_asym <= 1e-12 * scale,
            "{name} asymmetry {max_asym:.3e} vs scale {scale:.3e}"
        );
    }

    // 2. Build all 6 common 3-D rigid-body motion vectors (3 translations + 3 rotations)
    //    over BOTH curved shell nodes AND curved eccentric stiffener nodes!
    let build_rigid_mode = |trans: [f64; 3], omega: [f64; 3]| -> Vec<f64> {
        let mut q = vec![0.0; bonded.model.free];
        for (n, &p) in mesh.nodes.iter().enumerate() {
            let u = cross3(omega, p);
            for d in 0..3 {
                if let Some(idx) = tied.map[0][n][d] {
                    q[idx] = trans[d] + u[d];
                }
                if let Some(idx) = tied.map[0][n][3 + d] {
                    q[idx] = omega[d];
                }
            }
        }
        let smap = bonded.stiffener_dof_map(0).unwrap();
        for (n, &p) in beam_nodes.iter().enumerate() {
            let u = cross3(omega, p);
            for d in 0..3 {
                if let Some(idx) = smap[n][d] {
                    q[idx] = trans[d] + u[d];
                }
                if let Some(idx) = smap[n][3 + d] {
                    q[idx] = omega[d];
                }
            }
        }
        q
    };

    // Deterministic pseudo-random arbitrary deformed vector for virtual-work orthogonality.
    let mut seed = 0x5EED_6000_0001u64;
    let mut next_f = || -> f64 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((seed >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let q_arb: Vec<f64> = (0..bonded.model.free).map(|_| 1e-3 * next_f()).collect();

    let rigid_modes = [
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.2, -0.3, 0.5], [0.7, -0.4, 0.6]),
    ];
    for (m_idx, &(tr, om)) in rigid_modes.iter().enumerate() {
        let q_rig = build_rigid_mode(tr, om);
        let energy = bonded.bond_strain_energy(&q_rig).unwrap();
        let diss = bonded.bond_dissipation_rate(&q_rig).unwrap();
        assert!(
            energy < 1e-20,
            "rigid mode {m_idx} produced nonzero bond strain energy {energy:.3e} J"
        );
        assert!(
            diss < 1e-20,
            "rigid mode {m_idx} produced nonzero bond dissipation {diss:.3e} W"
        );
        let kf = csr_matvec(&bonded.bond_stiffness, &q_arb);
        let virtual_work = dot_slice(&q_rig, &kf);
        let f_scale = det::sqrt(dot_slice(&kf, &kf)).max(1.0);
        assert!(
            virtual_work.abs() < 1e-12 * f_scale,
            "rigid mode {m_idx} did nonzero virtual work {virtual_work:.3e} against arbitrary state"
        );
        let states = bonded.bond_kinematics_and_wrenches(&q_rig, Some(&q_rig)).unwrap();
        for s in &states {
            assert!(
                norm3(s.relative_displacement_local_m) < 1e-14,
                "rigid mode {m_idx} produced nonzero bond slip {:?}",
                s.relative_displacement_local_m
            );
            assert!(
                norm3(s.relative_rotation_local_rad) < 1e-14,
                "rigid mode {m_idx} produced nonzero bond twist {:?}",
                s.relative_rotation_local_rad
            );
        }
    }

    // 3. Across 20 arbitrary deformed/velocity states: verify PSD energy/dissipation
    //    matching matrix forms AND exact equal-and-opposite face wrench balance!
    for _trial in 0..20 {
        let q: Vec<f64> = (0..bonded.model.free).map(|_| 1e-3 * next_f()).collect();
        let v: Vec<f64> = (0..bonded.model.free).map(|_| 1e-2 * next_f()).collect();
        let states = bonded.bond_kinematics_and_wrenches(&q, Some(&v)).unwrap();

        let e_patch: f64 = states.iter().map(|s| s.stored_energy_j).sum();
        let e_mat = 0.5 * dot_slice(&q, &csr_matvec(&bonded.bond_stiffness, &q));
        assert!(e_patch >= 0.0 && e_mat >= 0.0);
        assert!(
            (e_patch - e_mat).abs() <= 1e-11 * e_mat.max(1.0),
            "energy mismatch: patch={e_patch:.6e} vs mat={e_mat:.6e}"
        );

        let d_patch: f64 = states.iter().map(|s| s.dissipation_rate_w).sum();
        let d_mat = dot_slice(&v, &csr_matvec(c_bond, &v));
        assert!(d_patch >= 0.0 && d_mat >= 0.0);
        assert!(
            (d_patch - d_mat).abs() <= 1e-11 * d_mat.max(1.0),
            "dissipation mismatch: patch={d_patch:.6e} vs mat={d_mat:.6e}"
        );

        for s in &states {
            // Equal and opposite forces on the two actual adhesive faces.
            let f_sum = [
                s.force_on_stiffener_face_n[0] + s.force_on_shell_face_n[0],
                s.force_on_stiffener_face_n[1] + s.force_on_shell_face_n[1],
                s.force_on_stiffener_face_n[2] + s.force_on_shell_face_n[2],
            ];
            assert!(norm3(f_sum) < 1e-14 * norm3(s.force_on_stiffener_face_n).max(1.0));

            // Exact finite-thickness static moment balance:
            //   M_fb + M_fs + d_g x F_fb == 0.
            let couple = cross3(s.bond_thickness_vec_m, s.force_on_stiffener_face_n);
            let m_sum = [
                s.moment_on_stiffener_face_nm[0] + s.moment_on_shell_face_nm[0] + couple[0],
                s.moment_on_stiffener_face_nm[1] + s.moment_on_shell_face_nm[1] + couple[1],
                s.moment_on_stiffener_face_nm[2] + s.moment_on_shell_face_nm[2] + couple[2],
            ];
            let m_scale = norm3(s.moment_on_stiffener_face_nm)
                .max(norm3(couple))
                .max(1.0);
            assert!(
                norm3(m_sum) < 1e-13 * m_scale,
                "finite-thickness adhesive wrench moment imbalance: {:.3e}",
                norm3(m_sum)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Convergence to Detached (Bare Shell) and Rigid (`tie_beams_to_shells`) Limits
// ---------------------------------------------------------------------------

#[test]
fn g1_convergence_to_detached_and_rigid_limits() {
    let length = 0.30_f64;
    let width = 0.08_f64;
    let nx = 10usize;
    let ny = 2usize;
    let shell_h = 0.003_f64;
    let mesh = rect_shell(0.0, length, -0.5 * width, 0.5 * width, nx, ny, 0.0);
    let sec = PlateSection::isotropic(70e9, 0.33, shell_h, 2700.0).unwrap();

    // Clamp both ends `x = 0` and `x = L` of the shell strip.
    let clamped_ends: Vec<usize> = (0..mesh.nodes.len())
        .filter(|&i| mesh.nodes[i][0] <= 1e-12 || (mesh.nodes[i][0] - length).abs() <= 1e-12)
        .collect();
    let bare_shell = assemble_shell(&mesh, &sec, &clamped_ends, ShellSupport::Clamped).unwrap();
    let h_vec = vec![shell_h; mesh.nodes.len()];
    let comps = [ShellComponent {
        id: 0,
        mesh: &mesh,
        model: &bare_shell,
        nodal_thickness_m: &h_vec,
    }];
    let budget = TieBudget {
        max_segments: 128,
        max_slave_dofs: 512,
        gap_tolerance_m: 1e-5,
        angle_tolerance_rad: 1e-2,
    };
    let tied = tie_shells(&comps, &[], budget, || false).unwrap();

    // Centerline nodes (`iy = 1`), midspan node at `ix = nx / 2`.
    let master_nodes: Vec<usize> = (0..=nx).map(|ix| (nx + 1) + ix).collect();
    let mid_shell_node = master_nodes[nx / 2];

    let (beam_sec, beam_kind) = rectangular_timoshenko_section(70e9, 0.33, 2700.0, 0.012, 0.010);
    let e_b = 0.005_f64;
    let z_rigid = 0.5 * shell_h + e_b;
    let beam_nodes_rigid: Vec<[f64; 3]> = (0..=nx)
        .map(|ix| [length * (ix as f64 / nx as f64), 0.0, z_rigid])
        .collect();

    // Center transverse point load on the shell midsurface (`F_z = -50 N`).
    let mut shell_load = vec![0.0; 6 * mesh.nodes.len()];
    shell_load[6 * mid_shell_node + 2] = -50.0;

    // Reference 1: Detached (bare unstiffened shell) deflection.
    let rhs_bare = tied.project_loads(&[&shell_load]).unwrap();
    let q_bare = solve_dense_linear(csr_to_dense(&tied.model.k), rhs_bare);
    let w_bare = tied.expand_components(&q_bare).unwrap()[0][6 * mid_shell_node + 2].abs();

    // Reference 2: Rigid-tied (`tie_beams_to_shells`) deflection.
    let rigid_beam = BeamOnShell {
        beam_nodes_m: &beam_nodes_rigid,
        section_z: [0.0, 0.0, 1.0],
        section: beam_sec,
        kind: beam_kind,
        master: TieSide {
            component: 0,
            nodes: master_nodes.clone(),
        },
        side: 1,
        centroid_height_m: e_b,
        section_class: BeamSectionClass::Isotropic,
    };
    let rigid_tied =
        tie_beams_to_shells(&tied, &comps, &[rigid_beam], budget, || false).unwrap();
    let rhs_rigid = tied.project_loads(&[&shell_load]).unwrap();
    let q_rigid = solve_dense_linear(csr_to_dense(&rigid_tied.model.k), rhs_rigid);
    let w_rigid = tied.expand_components(&q_rigid).unwrap()[0][6 * mid_shell_node + 2].abs();

    assert!(
        w_rigid < 0.25 * w_bare,
        "eccentric stiffener should stiffen strip substantially: w_rigid={w_rigid:.4e}, w_bare={w_bare:.4e}"
    );

    // Clamp beam ends for detached limit so floating beam isn't singular when glue -> 0.
    let beam_end_bcs = [
        StiffenerNodeConstraint {
            node: 0,
            fixed: [true; 6],
        },
        StiffenerNodeConstraint {
            node: nx,
            fixed: [true; 6],
        },
    ];
    let beam_load = vec![0.0; 6 * (nx + 1)];

    let eval_bonded_w = |g_pa: f64, e_pa: f64, t_g: f64| -> f64 {
        let z_c = 0.5 * shell_h + t_g + e_b;
        let bnodes: Vec<[f64; 3]> = (0..=nx)
            .map(|ix| [length * (ix as f64 / nx as f64), 0.0, z_c])
            .collect();
        let card = AdhesiveBondCard::isotropic(
            t_g,
            0.012,
            g_pa,
            e_pa,
            0.0,
            0.0,
            "limit-sweep-reference-card",
        );
        let st = BondedStiffenerOnShell {
            beam_nodes_m: &bnodes,
            section_z: [0.0, 0.0, 1.0],
            section: beam_sec,
            kind: beam_kind,
            master: TieSide {
                component: 0,
                nodes: master_nodes.clone(),
            },
            side: 1,
            centroid_height_above_adhesive_m: e_b,
            bond: card,
            rotations: RotationCoupling::Full,
            constraints: &beam_end_bcs,
        };
        let bonded = bond_stiffeners_to_shells(&tied, &comps, &[st], budget, || false).unwrap();
        let rhs = bonded
            .project_loads(&tied, &[&shell_load], &[&beam_load])
            .unwrap();
        let q = solve_dense_linear(csr_to_dense(&bonded.model.k), rhs);
        let comps_u = bonded.expand_shell_components(&tied, &q).unwrap();
        comps_u[0][6 * mid_shell_node + 2].abs()
    };

    // Hold bondline thickness fixed (`t_g = 1 mm`) across the adhesive modulus sweep
    // so geometric eccentricity (`z_c = h/2 + t_g + e_b`) stays invariant and
    // variational stiffness monotonicity is isolated from Steiner parallel-axis shifts.
    let t_sweep = 0.001_f64;
    let w_detached = eval_bonded_w(1.0e-2, 3.0e-2, t_sweep);
    let w_soft = eval_bonded_w(5.0e6, 1.5e7, t_sweep);
    let w_epoxy = eval_bonded_w(1.0e9, 2.8e9, t_sweep);
    let w_stiff_fixed_tg = eval_bonded_w(1.0e14, 3.0e14, t_sweep);
    // Separate zero-thickness rigid limit (`t_g -> 0`, `G/t_g -> inf`) comparing
    // against direct rigid elimination (`tie_beams_to_shells`, where `t_g = 0`).
    let w_rigid_lim = eval_bonded_w(1.0e14, 3.0e14, 1.0e-6);

    assert!(
        ((w_detached - w_bare) / w_bare).abs() < 1.0e-4,
        "detached limit w={w_detached:.6e} did not match bare shell w_bare={w_bare:.6e}"
    );
    assert!(
        w_detached > w_soft && w_soft > w_epoxy && w_epoxy > w_stiff_fixed_tg,
        "deflection must decrease monotonically with bond modulus at fixed bondline thickness: {w_detached:.4e} > {w_soft:.4e} > {w_epoxy:.4e} > {w_stiff_fixed_tg:.4e}"
    );
    assert!(
        w_stiff_fixed_tg < w_rigid_lim,
        "rigid 1 mm bondline should be stiffer than 1 um bondline via larger Steiner lever arm: {w_stiff_fixed_tg:.4e} vs {w_rigid_lim:.4e}"
    );
    assert!(
        ((w_rigid_lim - w_rigid) / w_rigid).abs() < 1.0e-2,
        "rigid bond limit w={w_rigid_lim:.6e} did not converge to tie_beams_to_shells w_rigid={w_rigid:.6e}"
    );
}

// ---------------------------------------------------------------------------
// 4. Curved Cylindrical Panel Under an Independent Off-Centerline Tap
//    (Static Compliance + Adhesive Shear Transfer + Transient Dissipation Closure)
// ---------------------------------------------------------------------------

#[test]
fn g2_curved_panel_with_bonded_stiffener_under_independent_tap() {
    let radius = 0.80_f64;
    let half_angle = 0.25_f64;
    let half_w = 0.14_f64;
    let n_arc = 8usize;
    let n_y = 4usize;
    let shell_h = 0.003_f64;

    let mesh = cylindrical_arch_shell(radius, half_angle, half_w, n_arc, n_y);
    let sec = PlateSection::isotropic(70e9, 0.33, shell_h, 2700.0).unwrap();

    // Clamp the two curved arch ends (`ia == 0` and `ia == n_arc`).
    let stride = n_arc + 1;
    let mut clamped = Vec::new();
    for iy in 0..=n_y {
        clamped.push(iy * stride);
        clamped.push(iy * stride + n_arc);
    }
    let shell_model = assemble_shell(&mesh, &sec, &clamped, ShellSupport::Clamped).unwrap();
    let h_vec = vec![shell_h; mesh.nodes.len()];
    let comps = [ShellComponent {
        id: 0,
        mesh: &mesh,
        model: &shell_model,
        nodal_thickness_m: &h_vec,
    }];
    let budget = TieBudget {
        max_segments: 128,
        max_slave_dofs: 512,
        gap_tolerance_m: 0.004,
        angle_tolerance_rad: 0.20,
    };
    let tied = tie_shells(&comps, &[], budget, || false).unwrap();

    // Curved Timoshenko stringer along centerline `iy = n_y / 2` with realistic aerospace
    // structural epoxy bond card (`t_g = 0.5 mm`, `w_g = 15 mm`, `G_g = 1.1 GPa`, `E_g = 3.0 GPa`,
    // Kelvin-Voigt shear/peel viscosity).
    let master_nodes: Vec<usize> = (0..=n_arc).map(|ia| (n_y / 2) * stride + ia).collect();
    let t_g = 0.0005_f64;
    let e_b = 0.008_f64;
    let (beam_sec, beam_kind) = rectangular_timoshenko_section(70e9, 0.33, 2700.0, 0.015, 0.016);
    let r_bonded = radius + 0.5 * shell_h + t_g + e_b;
    let beam_nodes: Vec<[f64; 3]> = (0..=n_arc)
        .map(|ia| {
            let phi = -half_angle + 2.0 * half_angle * (ia as f64 / n_arc as f64);
            let (s, c) = det::sin_cos(phi);
            [r_bonded * s, 0.0, r_bonded * c]
        })
        .collect();
    let r_rigid = radius + 0.5 * shell_h + e_b;
    let beam_nodes_rigid: Vec<[f64; 3]> = (0..=n_arc)
        .map(|ia| {
            let phi = -half_angle + 2.0 * half_angle * (ia as f64 / n_arc as f64);
            let (s, c) = det::sin_cos(phi);
            [r_rigid * s, 0.0, r_rigid * c]
        })
        .collect();

    let card = AdhesiveBondCard::isotropic(
        t_g,
        0.015,
        1.1e9,
        3.0e9,
        8.0e4,
        2.0e5,
        "aerospace-film-epoxy-EA9394-reference-card",
    );
    let st = BondedStiffenerOnShell {
        beam_nodes_m: &beam_nodes,
        section_z: [0.0, 1.0, 0.0],
        section: beam_sec,
        kind: beam_kind,
        master: TieSide {
            component: 0,
            nodes: master_nodes.clone(),
        },
        side: 1,
        centroid_height_above_adhesive_m: e_b,
        bond: card,
        rotations: RotationCoupling::Full,
        constraints: &[],
    };
    let bonded = bond_stiffeners_to_shells(&tied, &comps, &[st], budget, || false)
        .expect("curved panel bonded stiffener");

    let rigid = tie_beams_to_shells(
        &tied,
        &comps,
        &[BeamOnShell {
            beam_nodes_m: &beam_nodes_rigid,
            section_z: [0.0, 1.0, 0.0],
            section: beam_sec,
            kind: beam_kind,
            master: TieSide {
                component: 0,
                nodes: master_nodes,
            },
            side: 1,
            centroid_height_m: e_b,
            section_class: BeamSectionClass::Isotropic,
        }],
        budget,
        || false,
    )
    .expect("curved panel rigid stiffener");

    // Independent off-centerline radial tap at `iy = 1`, `ia = n_arc / 2` (`phi = 0`, normal `+z`).
    let tap_node = stride + (n_arc / 2);
    let mut shell_tap = vec![0.0; 6 * mesh.nodes.len()];
    shell_tap[6 * tap_node + 2] = -25.0; // 25 N radial inward tap
    let zero_beam = vec![0.0; 6 * beam_nodes.len()];

    let q_bare = solve_dense_linear(
        csr_to_dense(&tied.model.k),
        tied.project_loads(&[&shell_tap]).unwrap(),
    );
    let q_rigid = solve_dense_linear(
        csr_to_dense(&rigid.model.k),
        tied.project_loads(&[&shell_tap]).unwrap(),
    );
    let rhs_bonded = bonded
        .project_loads(&tied, &[&shell_tap], &[&zero_beam])
        .unwrap();
    let q_bonded = solve_dense_linear(csr_to_dense(&bonded.model.k), rhs_bonded);

    let w_bare = tied.expand_components(&q_bare).unwrap()[0][6 * tap_node + 2].abs();
    let w_rigid = tied.expand_components(&q_rigid).unwrap()[0][6 * tap_node + 2].abs();
    let w_bonded = bonded.expand_shell_components(&tied, &q_bonded).unwrap()[0][6 * tap_node + 2].abs();

    assert!(
        w_rigid < w_bonded && w_bonded < w_bare,
        "curved panel tap compliance must satisfy w_rigid < w_bonded < w_bare: rigid={w_rigid:.4e}, bonded={w_bonded:.4e}, bare={w_bare:.4e}"
    );

    // Verify genuine longitudinal adhesive shear transfer along the curved stiffener.
    let bond_states = bonded.bond_kinematics_and_wrenches(&q_bonded, None).unwrap();
    let max_shear_strain = bond_states
        .iter()
        .map(|s| s.shear_strain[0].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_shear_strain > 1e-8,
        "expected nonzero longitudinal shear transfer along curved adhesive bond, got {max_shear_strain:.3e}"
    );

    // Transient free-ringdown First-Law dissipation check via trapezoidal Newmark-beta
    // (average acceleration: beta = 1/4, gamma = 1/2 — unconditionally stable & energy-exact
    // for linear conservative systems, so mechanical energy loss equals trapezoidal
    // integral of Kelvin-Voigt bond dissipation!).
    let n_dof = bonded.model.free;
    let k_mat = csr_to_dense(&bonded.model.k);
    let m_mat = csr_to_dense(&bonded.model.m);
    let c_mat = csr_to_dense(bonded.bond_damping.as_ref().unwrap());

    // Start from the tapped static deflection released from rest (`q0 = q_bonded`, `v0 = 0`).
    let mut q = q_bonded;
    let mut v = vec![0.0; n_dof];
    let dt = 2.0e-5_f64;
    let mut eff = vec![vec![0.0; n_dof]; n_dof];
    for i in 0..n_dof {
        for j in 0..n_dof {
            eff[i][j] = m_mat[i][j] + 0.5 * dt * c_mat[i][j] + 0.25 * dt * dt * k_mat[i][j];
        }
    }

    let mech_energy = |q_s: &[f64], v_s: &[f64]| -> f64 {
        let ke = 0.5 * dot_slice(v_s, &csr_matvec(&bonded.model.m, v_s));
        let pe = 0.5 * dot_slice(q_s, &csr_matvec(&bonded.model.k, q_s));
        ke + pe
    };
    let e0 = mech_energy(&q, &v);
    let mut diss_integral = 0.0_f64;
    let mut prev_e = e0;

    for _step in 0..15 {
        // Trapezoidal midpoint step:
        //   (M + 0.5*dt*C + 0.25*dt^2*K) * dv = -dt * (K * (q + 0.5*dt*v) + C * v)
        let q_pred: Vec<f64> = (0..n_dof).map(|i| q[i] + 0.5 * dt * v[i]).collect();
        let kq = csr_matvec(&bonded.model.k, &q_pred);
        let cv = csr_matvec(bonded.bond_damping.as_ref().unwrap(), &v);
        let rhs: Vec<f64> = (0..n_dof).map(|i| -dt * (kq[i] + cv[i])).collect();
        let dv = solve_dense_linear(eff.clone(), rhs);

        let v_mid: Vec<f64> = (0..n_dof).map(|i| v[i] + 0.5 * dv[i]).collect();
        let p_diss = bonded.bond_dissipation_rate(&v_mid).unwrap();
        assert!(p_diss >= 0.0);
        diss_integral += dt * p_diss;

        for i in 0..n_dof {
            v[i] += dv[i];
            q[i] += dt * v_mid[i];
        }
        let e_now = mech_energy(&q, &v);
        assert!(
            e_now <= prev_e + 1e-12 * e0,
            "mechanical energy increased under passive adhesive damping: {prev_e:.6e} -> {e_now:.6e}"
        );
        prev_e = e_now;
    }

    let e_end = mech_energy(&q, &v);
    assert!(
        diss_integral > 0.0 && e_end < e0,
        "expected measurable passive viscous dissipation during curved panel tap ringdown"
    );
    let energy_loss = e0 - e_end;
    let balance_rel_err = (energy_loss - diss_integral).abs() / energy_loss.max(1e-18);
    assert!(
        balance_rel_err < 1.0e-10,
        "First-Law ringdown energy loss {energy_loss:.6e} J != integrated adhesive dissipation {diss_integral:.6e} J (rel err {balance_rel_err:.3e})"
    );
}

// ---------------------------------------------------------------------------
// 5. Hostile Card Refusals, Budget Enforcement, and Cooperative Cancellation
// ---------------------------------------------------------------------------

#[test]
fn g4_hostile_card_refusals_budget_and_cancellation() {
    let valid = AdhesiveBondCard::isotropic(0.001, 0.015, 1.0e9, 2.5e9, 100.0, 200.0, "cited-v1");
    assert!(valid.validate().is_ok());

    let mut bad_t = valid;
    bad_t.thickness_m = 0.0;
    assert!(matches!(bad_t.validate(), Err(PlateError::BadConstraint { .. })));

    let mut bad_g = valid;
    bad_g.shear_modulus_pa = -1.0;
    assert!(matches!(bad_g.validate(), Err(PlateError::BadConstraint { .. })));

    let mut bad_eta = valid;
    bad_eta.shear_viscosity_pa_s = -0.1;
    assert!(matches!(bad_eta.validate(), Err(PlateError::BadConstraint { .. })));

    let mut bad_cite = valid;
    bad_cite.source_citation = "   ";
    assert!(matches!(bad_cite.validate(), Err(PlateError::BadConstraint { .. })));

    // Budget and cancellation checks on a small flat strip.
    let mesh = rect_shell(0.0, 0.2, -0.02, 0.02, 4, 2, 0.0);
    let sec = PlateSection::isotropic(70e9, 0.33, 0.003, 2700.0).unwrap();
    let model = assemble_shell(&mesh, &sec, &[], ShellSupport::Free).unwrap();
    let h = vec![0.003; mesh.nodes.len()];
    let comps = [ShellComponent {
        id: 0,
        mesh: &mesh,
        model: &model,
        nodal_thickness_m: &h,
    }];
    let ok_budget = TieBudget {
        max_segments: 64,
        max_slave_dofs: 256,
        gap_tolerance_m: 1e-4,
        angle_tolerance_rad: 1e-2,
    };
    let tied = tie_shells(&comps, &[], ok_budget, || false).unwrap();
    let master_nodes: Vec<usize> = (0..=4).map(|ix| 5 + ix).collect();
    let (beam_sec, beam_kind) = rectangular_timoshenko_section(70e9, 0.33, 2700.0, 0.015, 0.010);
    let bnodes: Vec<[f64; 3]> = (0..=4)
        .map(|ix| [0.2 * (ix as f64 / 4.0), 0.0, 0.0015 + 0.001 + 0.005])
        .collect();
    let st = BondedStiffenerOnShell {
        beam_nodes_m: &bnodes,
        section_z: [0.0, 0.0, 1.0],
        section: beam_sec,
        kind: beam_kind,
        master: TieSide {
            component: 0,
            nodes: master_nodes,
        },
        side: 1,
        centroid_height_above_adhesive_m: 0.005,
        bond: valid,
        rotations: RotationCoupling::Full,
        constraints: &[],
    };

    // Pre-cancelled callback refuses immediately.
    let err_cancel = bond_stiffeners_to_shells(&tied, &comps, &[st.clone()], ok_budget, || true)
        .expect_err("cancelled must refuse");
    assert!(matches!(err_cancel, PlateError::Cancelled));

    // Tight DOF budget refuses cleanly.
    let tight_budget = TieBudget {
        max_slave_dofs: 6,
        ..ok_budget
    };
    let err_budget = bond_stiffeners_to_shells(&tied, &comps, &[st.clone()], tight_budget, || false)
        .expect_err("tight DOF budget must refuse");
    assert!(matches!(
        err_budget,
        PlateError::Budget {
            what: "tie_slave_dofs",
            ..
        }
    ));

    // SeamTangent refuses cleanly.
    let mut bad_rot = st;
    bad_rot.rotations = RotationCoupling::SeamTangent;
    let err_rot = bond_stiffeners_to_shells(&tied, &comps, &[bad_rot], ok_budget, || false)
        .expect_err("SeamTangent must refuse for finite bond");
    assert!(matches!(err_rot, PlateError::BadConstraint { .. }));
}
