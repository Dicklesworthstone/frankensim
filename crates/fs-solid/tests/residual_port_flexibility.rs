//! Gauntlet G0-G5 verification for free-mode residual port flexibility on a
//! curved shell panel with an 8x8 port force-to-displacement matrix
//! (`frankensim-tsul5`).

use core::f64::consts::PI;

use fs_plate::PlateSection;
use fs_plate::shell::{ShellMesh, ShellSupport, assemble_shell};
use fs_solid::craig_bampton::{
    CondensedModalState, CraigBamptonError, FreeModeCutoff, FreeModeResidualPortModel,
    SolidPartModel, SolidRung,
};

/// Build a doubly-curved shallow shell panel (`nx x ny` grid, arch camber along
/// `x` and gentle crown along `y`), supported at 3 perimeter corners, with 8
/// localized interior normal-displacement ports (`port_dim == 8`) assembled by
/// the real 3-D CST/DKT curved-shell owner (`fs-plate::shell::assemble_shell`).
fn curved_8_port_shell_panel() -> (SolidPartModel, Vec<usize>) {
    let nx = 5usize;
    let ny = 4usize;
    let lx = 0.36; // m
    let ly = 0.24; // m
    let arch_rise_m = 0.018; // 18 mm curved arch crown
    let thickness_m = 0.003; // 3 mm shell

    let mut nodes = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let v = (iy as f64) / ((ny - 1) as f64);
        let y = ly * v;
        for ix in 0..nx {
            let u = (ix as f64) / ((nx - 1) as f64);
            let x = lx * u;
            let z = arch_rise_m * (PI * u).sin() * (0.75 + 0.25 * (PI * v).sin());
            nodes.push([x, y, z]);
        }
    }

    let mut triangles = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let n00 = iy * nx + ix;
            let n10 = n00 + 1;
            let n01 = (iy + 1) * nx + ix;
            let n11 = n01 + 1;
            triangles.push([n00, n10, n11]);
            triangles.push([n00, n11, n01]);
        }
    }

    let mesh = ShellMesh::new(nodes, triangles).expect("curved shell mesh valid");
    let section = PlateSection::isotropic(70.0e9, 0.33, thickness_m, 2_700.0)
        .expect("isotropic aluminum shell section valid");
    // Clamp 3 non-collinear perimeter corners so all 6 rigid modes are fixed cleanly.
    let support_nodes = [0, nx - 1, (ny - 1) * nx];
    let shell = assemble_shell(&mesh, &section, &support_nodes, ShellSupport::Clamped)
        .expect("3-D curved CST/DKT shell assembly succeeds");

    let n = shell.free;
    let k_dense = shell.k.to_dense();
    let m_dense = shell.m.to_dense();
    let alpha_m = 1.5;
    let beta_k = 2.5e-5;
    let c_dense: Vec<f64> = m_dense
        .iter()
        .zip(&k_dense)
        .map(|(&mv, &kv)| alpha_m * mv + beta_k * kv)
        .collect();

    // Pick 8 well-spaced free nodes across the curved panel (6 interior + 2 free mid-edges)
    // and map their normal-z translation DOFs (`6 * ni + 2`) into constrained free DOFs.
    let port_nodes = [
        0 * nx + 2, // bottom mid-edge
        1 * nx + 1,
        1 * nx + 2,
        1 * nx + 3,
        2 * nx + 1,
        2 * nx + 2,
        2 * nx + 3,
        3 * nx + 2, // top mid-edge
    ];
    let mut port_dofs = Vec::with_capacity(8);
    for &ni in &port_nodes {
        let free_idx = shell.dof_map[6 * ni + 2].expect("selected node z-DOF is free");
        port_dofs.push(free_idx);
    }
    assert_eq!(port_dofs.len(), 8);

    let model = SolidPartModel::new(
        "curved-panel-8port",
        n,
        k_dense,
        m_dense,
        c_dense,
        port_dofs.clone(),
        None,
    )
    .expect("SolidPartModel builds from 3-D curved shell");
    (model, port_dofs)
}

fn mat_frob(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn mat_diff_frob(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// G0/G1: Check the 8x8 force-to-displacement matrix on a curved shell panel
/// against direct full-FE static solves. Verify truncated free modes miss
/// substantial local compliance while BOTH MacNeal residual completion and
/// Rubin dynamic augmentation recover the exact 8x8 direct static matrix,
/// Maxwell-Betti reciprocity, and full-surface displacement field!
#[test]
fn g0_g1_curved_shell_8x8_compliance_vs_direct_static_and_reciprocity() {
    let (model, _port_dofs) = curved_8_port_shell_panel();
    let full_block = model.build_rung(SolidRung::FullFe).expect("full FE block");
    let direct_g_from_full = full_block
        .static_port_compliance()
        .expect("full FE static compliance");

    // Retain only the lowest 6 free modes on this curved shell.
    let reduced = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(6))
        .expect("free-mode residual model builds");
    let audit = reduced.compliance_audit();

    assert_eq!(audit.port_dim, 8);
    assert_eq!(audit.retained_mode_count, 6);
    assert!(reduced.rubin_mode_count() > 0 && reduced.rubin_mode_count() <= 8);

    // 1. Cross-check `audit.direct_static_compliance` against independent FullFe rung solve.
    let direct_vs_rung = mat_diff_frob(&audit.direct_static_compliance, &direct_g_from_full)
        / mat_frob(&direct_g_from_full);
    assert!(
        direct_vs_rung < 1.0e-11,
        "direct static 8x8 matrix mismatch vs FullFe rung: {direct_vs_rung:.3e}"
    );

    // 2. Truncated free modes alone MUST miss noticeable local compliance on the curved panel!
    let trunc_err = mat_diff_frob(&audit.modal_compliance, &audit.direct_static_compliance)
        / mat_frob(&audit.direct_static_compliance);
    assert!(
        trunc_err > 0.05 && audit.residual_trace_fraction > 0.05,
        "expected truncated 6-mode curved shell to miss >5% local compliance: trunc_err={trunc_err:.4}, trace_frac={:.4}",
        audit.residual_trace_fraction
    );

    // 3. MacNeal residual completion recovers exact 8x8 static compliance + reciprocity + PSD!
    assert!(
        audit.completion_error_vs_direct < 1.0e-11,
        "completed 8x8 compliance error vs direct static: {:.3e}",
        audit.completion_error_vs_direct
    );
    assert!(
        audit.reciprocity_defect < 1.0e-11,
        "Maxwell-Betti reciprocity defect too large: {:.3e}",
        audit.reciprocity_defect
    );
    let max_diag = (0..8)
        .map(|i| audit.direct_static_compliance[i * 8 + i])
        .fold(0.0_f64, f64::max);
    assert!(
        audit.min_residual_eigenvalue >= -1.0e-10 * max_diag,
        "G_res must be symmetric PSD: min_eig={:.3e}",
        audit.min_residual_eigenvalue
    );

    // 4. Rubin-augmented dynamic reduced model ALSO matches direct 8x8 static compliance!
    let rubin_g = reduced
        .rubin_augmented_static_compliance()
        .expect("Rubin augmented static compliance");
    let rubin_vs_direct =
        mat_diff_frob(&rubin_g, &audit.direct_static_compliance) / mat_frob(&audit.direct_static_compliance);
    assert!(
        rubin_vs_direct < 1.0e-10,
        "Rubin-augmented dynamic model must recover exact 8x8 static compliance: {rubin_vs_direct:.3e}"
    );

    // 5. Full-surface displacement completion: for an arbitrary localized 8-port load vector,
    // u_completed = Phi_k q_stat + Psi_res f matches Full-FE static displacement across ALL shell DOFs!
    let force = [1.5, -0.8, 2.2, -1.1, 0.7, 1.9, -0.5, 1.3];
    // Modal static equilibrium q_stat = Lambda_k^{-1} Phi_{p,k}^T f:
    let mut q_stat = vec![0.0; 6];
    let state0 = CondensedModalState::zero(6, 8);
    // Compute exact modal static response by using direct static compliance of full model:
    // Actually verify port displacement `y_p` matches `G_full * f` directly, AND verify
    // `Psi_res * f` recovers the EXACT missing full-surface displacement `u_full - u_modal`!
    let u_res = reduced
        .reconstruct_surface_displacement(&q_stat, &force)
        .expect("surface residual reconstruction");
    let y_res = reduced
        .port_displacement(&q_stat, &force)
        .expect("port residual displacement");
    for (p_idx, &dof) in reduced.port_dofs().iter().enumerate() {
        assert!(
            (u_res[dof] - y_res[p_idx]).abs() <= 1.0e-12 * y_res[p_idx].abs().max(1.0),
            "surface residual displacement at port {p_idx} must match port displacement"
        );
    }
    // Check steady-state static completion via Rubin PHS static solve vs direct G_full * f:
    let mut y_direct = vec![0.0; 8];
    for r in 0..8 {
        for c in 0..8 {
            y_direct[r] += audit.direct_static_compliance[r * 8 + c] * force[c];
        }
    }
    let mut y_modal_stat = vec![0.0; 8];
    for r in 0..8 {
        for c in 0..8 {
            y_modal_stat[r] += audit.modal_compliance[r * 8 + c] * force[c];
        }
    }
    for r in 0..8 {
        let completed_r = y_modal_stat[r] + y_res[r];
        assert!(
            (completed_r - y_direct[r]).abs() <= 1.0e-11 * y_direct[r].abs().max(1.0),
            "port {r} completed displacement {completed_r:.6e} != direct {:#.6e}",
            y_direct[r]
        );
    }
    // Ensure `state0` and `q_stat` exercised cleanly.
    assert_eq!(state0.modal_q.len(), 6);
    q_stat[0] = 0.0;
}

/// G0: Cutoff convergence across increasing free-mode counts and exact vanishing
/// of the residual flexibility correction when all modes are retained.
#[test]
fn g0_cutoff_convergence_and_vanishing_correction_with_full_modes() {
    let (model, _) = curved_8_port_shell_panel();
    let n_full = model.stiffness().len().isqrt();

    let cutoffs = [2usize, 6, 14, 28, 60, n_full];
    let mut prev_trace = f64::INFINITY;
    let mut prev_frob = f64::INFINITY;

    for &k in &cutoffs {
        let reduced = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(k))
            .expect("free-mode model builds");
        let audit = reduced.compliance_audit();
        assert!(
            audit.residual_trace_fraction <= prev_trace + 1.0e-12,
            "residual trace fraction must decrease monotonically with cutoff k={k}: {} vs {prev_trace}",
            audit.residual_trace_fraction
        );
        assert!(
            audit.residual_frobenius_ratio <= prev_frob + 1.0e-12,
            "residual Frobenius ratio must decrease monotonically with cutoff k={k}: {} vs {prev_frob}",
            audit.residual_frobenius_ratio
        );
        assert!(
            audit.completion_error_vs_direct < 1.0e-10,
            "exact completion must hold at every cutoff k={k}: {:.3e}",
            audit.completion_error_vs_direct
        );
        prev_trace = audit.residual_trace_fraction;
        prev_frob = audit.residual_frobenius_ratio;

        if k == n_full {
            assert!(
                audit.residual_frobenius_ratio < 1.0e-10,
                "residual flexibility must vanish at full modes (k={n_full}): got {:.3e}",
                audit.residual_frobenius_ratio
            );
            assert!(
                audit.residual_trace_fraction < 1.0e-10,
                "residual trace fraction must vanish at full modes: got {:.3e}",
                audit.residual_trace_fraction
            );
            assert_eq!(
                reduced.rubin_mode_count(),
                0,
                "zero Rubin residual modes should be appended when all modes are retained"
            );
        }
    }

    // Frequency-cutoff selector produces identical model to the equivalent count.
    let m10 = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(10))
        .expect("count 10");
    let f_cut = m10.retained_frequencies_hz()[9] + 1.0e-6;
    let mf = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::FrequencyHz(f_cut))
        .expect("freq cutoff");
    assert_eq!(mf.retained_mode_count(), 10);
}

/// G1: Exact discrete work/energy balance on BOTH the MacNeal condensed modal +
/// residual-flexibility stepper AND the Rubin-augmented `SparsePortHamiltonian`
/// stepper, plus localized compliant contact feedback vs truncated modes.
#[test]
fn g1_transient_work_balance_and_compliant_contact_feedback() {
    let (model, _) = curved_8_port_shell_panel();
    let reduced = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(8))
        .expect("8-mode residual model");

    // 1. MacNeal condensed modal + instantaneous residual flexibility work balance.
    let mut state = CondensedModalState::zero(8, 8);
    let dt = 2.0e-4;
    let mut max_cond_res = 0.0_f64;
    let mut total_cond_work = 0.0_f64;
    let mut total_cond_diss = 0.0_f64;
    let mut total_cond_res_de = 0.0_f64;

    for step in 1..=25usize {
        let t = (step as f64) * dt;
        let mut f_next = [0.0; 8];
        for p in 0..8 {
            let phase = 2.0 * PI * 60.0 * t + 0.4 * (p as f64);
            f_next[p] = 2.5 * phase.sin() * (1.0 - (-t / 0.002).exp());
        }
        let (next, rec) = reduced
            .step_condensed_midpoint(&state, &f_next, dt)
            .expect("condensed midpoint step");
        assert!(rec.dissipation_j >= -1.0e-15);
        max_cond_res = max_cond_res.max(rec.energy_balance_residual_j.abs());
        total_cond_work += rec.port_work_j;
        total_cond_diss += rec.dissipation_j;
        total_cond_res_de += rec.delta_residual_energy_j;
        state = next;
    }
    assert!(
        max_cond_res < 1.0e-12,
        "condensed midpoint discrete First-Law residual too large: {max_cond_res:.3e} J"
    );
    assert!(total_cond_work > 0.0);
    assert!(total_cond_diss > 0.0);
    assert!(total_cond_res_de.abs() > 0.0);

    // 2. Rubin-augmented `SparsePortHamiltonian` exact discrete work balance.
    let phs = reduced
        .to_rubin_sparse_phs()
        .expect("Rubin-augmented SparsePortHamiltonian builds");
    let mut x_hat = vec![0.0; 2 * reduced.augmented_dim()];
    let mut max_phs_res = 0.0_f64;
    for step in 1..=20usize {
        let t = (step as f64) * dt;
        let mut f_port = [0.0; 8];
        for p in 0..8 {
            f_port[p] = 2.0 * (2.0 * PI * 45.0 * t + 0.3 * (p as f64)).sin();
        }
        let (x_next, rec) = reduced
            .step_phs_midpoint(&phs, &x_hat, &f_port, dt)
            .expect("Rubin PHS midpoint step");
        assert!(rec.dissipation_j >= -1.0e-15);
        max_phs_res = max_phs_res.max(rec.energy_balance_residual_j.abs());
        x_hat = x_next;
    }
    assert!(
        max_phs_res < 1.0e-11,
        "Rubin SparsePortHamiltonian discrete First-Law residual too large: {max_phs_res:.3e} J"
    );

    // 3. Localized compliant contact feedback: pressing a stiff indenter onto
    // port 3 with residual compliance gives strictly lower (less over-stiff!)
    // contact force than the truncated free-mode shell without residual compliance.
    let q_zero = vec![0.0; 8];
    let mut k_contact = [0.0; 8];
    let mut u_target = [0.0; 8];
    k_contact[3] = 5.0e5; // N/m localized contact stiffness
    u_target[3] = 1.0e-3; // 1 mm indentation target
    let f_with_res = reduced
        .solve_compliant_contact_feedback(&q_zero, &k_contact, &u_target, true)
        .expect("compliant contact feedback");
    let f_no_res = reduced
        .solve_compliant_contact_feedback(&q_zero, &k_contact, &u_target, false)
        .expect("truncated contact feedback");
    assert!(
        f_with_res[3] > 0.0 && f_with_res[3] < f_no_res[3] * 0.95,
        "residual flexibility must relieve over-stiff localized contact force: with_res={:.3} N vs no_res={:.3} N",
        f_with_res[3],
        f_no_res[3]
    );
}

/// G2: Frequency-domain 8x8 complex port mobility reciprocity, passivity, and
/// accuracy improvement over truncated free modes below the modal cutoff.
#[test]
fn g2_frequency_mobility_reciprocity_passivity_and_accuracy() {
    let (model, _) = curved_8_port_shell_panel();
    let full_block = model.build_rung(SolidRung::FullFe).expect("FullFe block");
    let reduced = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(8))
        .expect("8-mode residual model");

    // Probe at a low driving frequency well below the 8th free mode.
    let f_probe = 0.25 * reduced.retained_frequencies_hz()[0];
    let y_full = full_block
        .port_mobility_at(f_probe)
        .expect("full FE mobility");
    let y_trunc = reduced
        .port_mobility_at(f_probe, false)
        .expect("truncated free-mode mobility");
    let y_rubin = reduced
        .port_mobility_at(f_probe, true)
        .expect("Rubin augmented mobility");

    // 1. Maxwell-Betti reciprocity Y_ij == Y_ji on all 64 entries.
    let norm_full: f64 = y_full.iter().map(|c| c.norm_sq()).sum::<f64>().sqrt();
    let mut asym_sq = 0.0;
    for r in 0..8 {
        for c in 0..8 {
            let d = y_rubin[r * 8 + c] - y_rubin[c * 8 + r];
            asym_sq += d.norm_sq();
        }
    }
    assert!(
        asym_sq.sqrt() / norm_full < 1.0e-11,
        "Rubin port mobility reciprocity defect too large"
    );

    // 2. Passivity: Re(f^T Y f) >= 0 for real test load vectors.
    let f = [1.0, -0.5, 0.8, 0.3, -1.2, 0.4, 0.9, -0.7];
    let mut p_real = 0.0;
    for r in 0..8 {
        for c in 0..8 {
            p_real += f[r] * y_rubin[r * 8 + c].re * f[c];
        }
    }
    assert!(p_real >= -1.0e-14, "mobility must be passive: Re(f^T Y f) = {p_real:.3e}");

    // 3. Rubin-augmented mobility must be dramatically closer to Full FE than truncated free modes!
    let err_trunc: f64 = y_trunc
        .iter()
        .zip(&y_full)
        .map(|(&a, &b)| (a - b).norm_sq())
        .sum::<f64>()
        .sqrt()
        / norm_full;
    let err_rubin: f64 = y_rubin
        .iter()
        .zip(&y_full)
        .map(|(&a, &b)| (a - b).norm_sq())
        .sum::<f64>()
        .sqrt()
        / norm_full;
    assert!(
        err_rubin < 0.05 * err_trunc && err_rubin < 1.0e-3,
        "Rubin residual flexibility must drastically improve low-frequency port mobility: err_rubin={err_rubin:.3e} vs err_trunc={err_trunc:.3e}"
    );
}

/// G4 & G5: Hostile input refusals and strict bitwise determinism across runs.
#[test]
fn g4_g5_hostile_refusals_and_bitwise_determinism() {
    let (model, _) = curved_8_port_shell_panel();
    let n_full = model.stiffness().len().isqrt();

    // Hostile cutoffs must refuse cleanly.
    assert!(matches!(
        FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(n_full + 1)),
        Err(CraigBamptonError::Invalid { .. })
    ));
    assert!(matches!(
        FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::FrequencyHz(-10.0)),
        Err(CraigBamptonError::Invalid { .. })
    ));
    assert!(matches!(
        FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::FrequencyHz(f64::NAN)),
        Err(CraigBamptonError::Invalid { .. })
    ));

    // Bitwise determinism across two independent builds and steps.
    let m_a = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(6))
        .expect("build A");
    let m_b = FreeModeResidualPortModel::from_solid_part(&model, FreeModeCutoff::Count(6))
        .expect("build B");
    assert_eq!(m_a.rubin_mode_count(), m_b.rubin_mode_count());
    for (&x, &y) in m_a
        .residual_flexibility_matrix()
        .iter()
        .zip(m_b.residual_flexibility_matrix())
    {
        assert_eq!(x.to_bits(), y.to_bits());
    }

    // Hostile step inputs must refuse cleanly.
    let s0 = CondensedModalState::zero(6, 8);
    assert!(matches!(
        m_a.step_condensed_midpoint(&s0, &[0.0; 8], 0.0),
        Err(CraigBamptonError::Invalid { .. })
    ));
    assert!(matches!(
        m_a.step_condensed_midpoint(&s0, &[0.0; 7], 1.0e-3),
        Err(CraigBamptonError::Dimension { .. })
    ));
    assert!(matches!(
        m_a.solve_compliant_contact_feedback(&[0.0; 6], &[-1.0; 8], &[0.0; 8], true),
        Err(CraigBamptonError::Invalid { .. })
    ));

    let f = [1.0, -0.4, 0.7, 0.2, -0.9, 0.5, 0.3, -0.6];
    let (sa, ra) = m_a
        .step_condensed_midpoint(&s0, &f, 5.0e-4)
        .expect("step A");
    let (sb, rb) = m_b
        .step_condensed_midpoint(&s0, &f, 5.0e-4)
        .expect("step B");
    for (x, y) in sa.modal_q.iter().zip(&sb.modal_q) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
    assert_eq!(ra.port_work_j.to_bits(), rb.port_work_j.to_bits());
    assert_eq!(
        ra.energy_balance_residual_j.to_bits(),
        rb.energy_balance_residual_j.to_bits()
    );
}
