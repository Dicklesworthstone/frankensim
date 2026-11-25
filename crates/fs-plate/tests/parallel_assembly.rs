//! Bitwise thread-count invariance and bounded release scaling sweep for tiled
//! parallel CST/DKT and MITC3+ shell assembly (`frankensim-rc-1109-root-3gc12.15.2`).

use fs_plate::shell::mitc::{
    ConstraintFrame, MitcBudget, NodalDirectors, ShearShellSection, ShellConstraint, ShellMass,
    assemble_mitc3p,
};
use fs_plate::shell::{
    CstDktMass, DRILLING_ALPHA, ShellMesh, ShellSupport, assemble_shell_with_mass,
    assemble_shell_with_reference_density, generate_cylinder_shell,
};
use fs_plate::{PlateError, PlateSection, assembly_workers, with_assembly_workers};
use fs_sparse::Csr;

fn csr_bits(m: &Csr) -> (usize, usize, Vec<usize>, Vec<u64>) {
    let mut cols_all = Vec::with_capacity(m.nnz());
    let mut vals_bits = Vec::with_capacity(m.nnz());
    for r in 0..m.nrows() {
        let (cs, vs) = m.row(r);
        cols_all.extend_from_slice(cs);
        vals_bits.extend(vs.iter().map(|v| v.to_bits()));
    }
    (m.nrows(), m.ncols(), cols_all, vals_bits)
}

fn cylinder_directors(mesh: &ShellMesh) -> NodalDirectors {
    let mut normals = vec![[0.0; 3]; mesh.node_count()];
    for (e, tri) in mesh.tris.iter().enumerate() {
        let n = mesh.facet(e).expect("valid facet").frame[2];
        for &node in tri {
            normals[node][0] += n[0];
            normals[node][1] += n[1];
            normals[node][2] += n[2];
        }
    }
    for n in &mut normals {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        n[0] /= len;
        n[1] /= len;
        n[2] /= len;
    }
    NodalDirectors::new(mesh, normals, 0.5).expect("cylinder directors")
}

#[test]
fn tiled_cst_dkt_and_mitc3p_shells_are_bitwise_across_workers() {
    // 24 x 16 x 2 = 768 facets (> 3 tiles of 256).
    let mesh = generate_cylinder_shell(0.15, 0.40, 24, 16);
    assert!(mesh.element_count() > fs_plate::SHELL_TILE * 2);
    let boundary: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| p[2] < 1e-12)
        .map(|(i, _)| i)
        .collect();
    let section = PlateSection::isotropic(210.0e9, 0.30, 0.0025, 7850.0).expect("steel section");

    // 1. CST/DKT lumped + consistent + graded reference density.
    for mass in [CstDktMass::Lumped, CstDktMass::Consistent] {
        let serial =
            assemble_shell_with_mass(&mesh, &section, &boundary, ShellSupport::Clamped, mass)
                .expect("serial cst/dkt");
        let k_ref = csr_bits(&serial.k);
        let m_ref = csr_bits(&serial.m);
        for workers in [1usize, 2, 4, 8] {
            let par = with_assembly_workers(workers, || {
                assemble_shell_with_mass(&mesh, &section, &boundary, ShellSupport::Clamped, mass)
            })
            .expect("parallel cst/dkt");
            assert_eq!(csr_bits(&par.k), k_ref, "cst/dkt {mass:?} K w={workers}");
            assert_eq!(csr_bits(&par.m), m_ref, "cst/dkt {mass:?} M w={workers}");
            assert_eq!(par.dof_map, serial.dof_map);
            assert_eq!(par.free, serial.free);
        }
    }

    let facet_density: Vec<[f64; 3]> = mesh
        .tris
        .iter()
        .map(|tri| {
            tri.map(|node| {
                let p = mesh.nodes[node];
                7600.0 + 400.0 * p[2] + 200.0 * p[0]
            })
        })
        .collect();
    let graded_serial = assemble_shell_with_reference_density(
        &mesh,
        &section,
        &facet_density,
        &boundary,
        ShellSupport::Pinned,
    )
    .expect("graded serial");
    let graded_m_ref = csr_bits(&graded_serial.m);
    for workers in [2usize, 4, 8] {
        let graded_par = with_assembly_workers(workers, || {
            assemble_shell_with_reference_density(
                &mesh,
                &section,
                &facet_density,
                &boundary,
                ShellSupport::Pinned,
            )
        })
        .expect("graded parallel");
        assert_eq!(csr_bits(&graded_par.m), graded_m_ref, "graded M w={workers}");
    }

    // 2. MITC3+ curved shell (Lumped + Consistent) bitwise parity + cancellation.
    let directors = cylinder_directors(&mesh);
    let e = 210.0e9;
    let nu = 0.30;
    let g = e / (2.0 * (1.0 + nu));
    let shear_section = ShearShellSection::from_orthotropic_solid(
        e,
        e,
        nu,
        g,
        g,
        g,
        0.0025,
        7850.0,
        0.25,
        5.0 / 6.0,
    )
    .expect("shear section");
    let sections = vec![shear_section; mesh.element_count()];
    let constraints: Vec<ShellConstraint> = boundary
        .iter()
        .map(|&node| ShellConstraint {
            node,
            mask: [true; 6],
            frame: ConstraintFrame::Global,
        })
        .collect();
    let budget = MitcBudget {
        max_nodes: 100_000,
        max_triangles: 200_000,
    };

    for mass in [ShellMass::Lumped, ShellMass::Consistent] {
        let serial = assemble_mitc3p(
            &mesh,
            &directors,
            &sections,
            &constraints,
            mass,
            budget,
            DRILLING_ALPHA,
            || false,
        )
        .expect("serial mitc");
        let k_ref = csr_bits(&serial.pencil().k);
        let m_ref = csr_bits(&serial.pencil().m);

        for workers in [1usize, 2, 4, 8] {
            let par = with_assembly_workers(workers, || {
                assemble_mitc3p(
                    &mesh,
                    &directors,
                    &sections,
                    &constraints,
                    mass,
                    budget,
                    DRILLING_ALPHA,
                    || false,
                )
            })
            .expect("parallel mitc");
            assert_eq!(
                csr_bits(&par.pencil().k),
                k_ref,
                "mitc {mass:?} K w={workers}"
            );
            assert_eq!(
                csr_bits(&par.pencil().m),
                m_ref,
                "mitc {mass:?} M w={workers}"
            );
            assert_eq!(par.pencil().dof_map, serial.pencil().dof_map);
        }
    }

    // Immediate cancellation check on parallel MITC path.
    let cancel_err = with_assembly_workers(4, || {
        assemble_mitc3p(
            &mesh,
            &directors,
            &sections,
            &constraints,
            ShellMass::Consistent,
            budget,
            DRILLING_ALPHA,
            || true,
        )
    })
    .unwrap_err();
    assert_eq!(cancel_err, PlateError::Cancelled);

    // Panic-safe RAII worker-scope restoration.
    assert_eq!(assembly_workers(), 1);
    let _ = std::panic::catch_unwind(|| {
        with_assembly_workers(4, || {
            assert_eq!(assembly_workers(), 4);
            panic!("unwind check");
        });
    });
    assert_eq!(assembly_workers(), 1);
}

/// Bounded release-mode scaling benchmark (strictly <= 8 workers, < 512 MiB RAM)
/// proving measured speed-up with bitwise identity across 1, 2, 4, and 8
/// workers for CST/DKT consistent-mass shell assembly and MITC3+ curved shell
/// assembly (`frankensim-rc-1109-root-3gc12.15.2`).
#[test]
#[ignore = "release scaling benchmark; run with --release -- --ignored --nocapture"]
fn scaling_sweep_shell_cst_dkt_and_mitc3p() {
    use std::time::Instant;

    // 120 x 80 x 2 = 19,200 facets (~58k free DOFs).
    let mesh = generate_cylinder_shell(0.20, 0.60, 120, 80);
    let boundary: Vec<usize> = mesh
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, p)| p[2] < 1e-12)
        .map(|(i, _)| i)
        .collect();
    let section = PlateSection::isotropic(210.0e9, 0.30, 0.0025, 7850.0).expect("steel");
    let directors = cylinder_directors(&mesh);
    let e = 210.0e9;
    let nu = 0.30;
    let g = e / (2.0 * (1.0 + nu));
    let shear_section = ShearShellSection::from_orthotropic_solid(
        e,
        e,
        nu,
        g,
        g,
        g,
        0.0025,
        7850.0,
        0.25,
        5.0 / 6.0,
    )
    .expect("shear section");
    let sections = vec![shear_section; mesh.element_count()];
    let constraints: Vec<ShellConstraint> = boundary
        .iter()
        .map(|&node| ShellConstraint {
            node,
            mask: [true; 6],
            frame: ConstraintFrame::Global,
        })
        .collect();
    let budget = MitcBudget {
        max_nodes: 200_000,
        max_triangles: 400_000,
    };

    // Warmup + serial references
    let ref_cst = assemble_shell_with_mass(
        &mesh,
        &section,
        &boundary,
        ShellSupport::Clamped,
        CstDktMass::Consistent,
    )
    .expect("ref cst");
    let ref_cst_k = csr_bits(&ref_cst.k);
    let ref_cst_m = csr_bits(&ref_cst.m);

    let ref_mitc = assemble_mitc3p(
        &mesh,
        &directors,
        &sections,
        &constraints,
        ShellMass::Consistent,
        budget,
        DRILLING_ALPHA,
        || false,
    )
    .expect("ref mitc");
    let ref_mitc_k = csr_bits(&ref_mitc.pencil().k);
    let ref_mitc_m = csr_bits(&ref_mitc.pencil().m);

    println!(
        "mesh: facets={} free_dofs={} cst_k_nnz={} mitc_k_nnz={}",
        mesh.element_count(),
        ref_cst.free,
        ref_cst.k.nnz(),
        ref_mitc.pencil().k.nnz(),
    );

    let (mut base_cst, mut base_mitc) = (0.0_f64, 0.0_f64);
    for workers in [1usize, 2, 4, 8] {
        let mut best_cst = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_assembly_workers(workers, || {
                assemble_shell_with_mass(
                    &mesh,
                    &section,
                    &boundary,
                    ShellSupport::Clamped,
                    CstDktMass::Consistent,
                )
            })
            .expect("cst");
            best_cst = best_cst.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&asm.k), ref_cst_k);
            assert_eq!(csr_bits(&asm.m), ref_cst_m);
        }

        let mut best_mitc = f64::INFINITY;
        for _ in 0..3 {
            let t0 = Instant::now();
            let asm = with_assembly_workers(workers, || {
                assemble_mitc3p(
                    &mesh,
                    &directors,
                    &sections,
                    &constraints,
                    ShellMass::Consistent,
                    budget,
                    DRILLING_ALPHA,
                    || false,
                )
            })
            .expect("mitc");
            best_mitc = best_mitc.min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(csr_bits(&asm.pencil().k), ref_mitc_k);
            assert_eq!(csr_bits(&asm.pencil().m), ref_mitc_m);
        }

        if workers == 1 {
            base_cst = best_cst;
            base_mitc = best_mitc;
        }
        println!(
            "{{\"workers\":{workers},\"cst_dkt_ms\":{best_cst:.2},\"cst_dkt_speedup\":{:.2},\"mitc3p_ms\":{best_mitc:.2},\"mitc3p_speedup\":{:.2},\"bitwise_equal\":true}}",
            base_cst / best_cst,
            base_mitc / best_mitc,
        );
    }
}
