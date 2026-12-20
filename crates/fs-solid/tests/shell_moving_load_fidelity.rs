//! Independent manufactured, refinement, cross-fidelity (reduced-modal vs
//! full-field), support-variant, checkpoint, cancellation, and hostile-mutation
//! verification for the transient shell and moving-load ladder (bead `frankensim-b8bxd.9.4`).
//!
//! Cross-fidelity agreement is numerical verification only and never confers
//! physical validation; truncated-mode discrepancies are retained explicitly.

use std::path::Path;

use fs_la::eigen::jacobi_eigh;
use fs_solid::moving_load::{
    MovingLoadError, MovingShellModel, ShellLoadPoint, ShellPointWrench,
};
use fs_solid::shell::{
    AssemblyBudget, DampingModel, ShellIdentity, ShellMassFormulation, ShellMaterial, ShellNode,
    ShellPlate, ShellSupport,
};
use fs_solid::shell_time::{
    DynamicState, PreparedNewmark, ShellTimeCheckpoint, ShellTimeConfig, ShellTimeError,
};

/// Build a flat triangularized `[0, L] x [0, L]` plate with `n x n` cell subdivisions
/// and three non-collinear pinned support nodes.
fn square_plate(
    n: usize,
    length_m: f64,
    support_nodes: [usize; 3],
    damping: DampingModel,
) -> ShellPlate {
    let mut nodes = Vec::with_capacity((n + 1) * (n + 1));
    for j in 0..=n {
        for i in 0..=n {
            nodes.push(ShellNode {
                position_m: [
                    length_m * i as f64 / n as f64,
                    length_m * j as f64 / n as f64,
                    0.0,
                ],
            });
        }
    }
    let id = |i: usize, j: usize| i + j * (n + 1);
    let mut triangles = Vec::with_capacity(2 * n * n);
    for j in 0..n {
        for i in 0..n {
            triangles.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            triangles.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    ShellPlate {
        nodes,
        triangles,
        thickness_m: 0.02,
        material: ShellMaterial {
            youngs_modulus_pa: 2.0e7,
            poisson_ratio: 0.3,
            density_kg_m3: 2_500.0,
        },
        identity: ShellIdentity {
            model_id: "fidelity/square-plate-v1".into(),
            source_id: "fixture/synthetic-plate-card".into(),
            state_id: "fidelity-state-0".into(),
        },
        support: Some(ShellSupport {
            node_indices: support_nodes,
            normal: [0.0, 0.0, 1.0],
        }),
        damping,
        budget: AssemblyBudget::default(),
    }
}

/// Independent generalized symmetric eigenproblem solver for `K phi = omega^2 M phi`
/// via `M = Q diag(d) Q^T`, `B = M^{-1/2} K M^{-1/2}`, `jacobi_eigh(B)`.
/// Returns `(omega_sq, mass_orthonormal_modes)` sorted ascending by `omega_sq`,
/// where column `k` is `modes[k]` of length `n` satisfying `phi_j^T M phi_k = delta_jk`
/// and `phi_j^T K phi_k = omega_k^2 delta_jk`.
fn independent_generalized_modes(m_vals: &[f64], k_vals: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (d_m, q_m) = jacobi_eigh(m_vals, n);
    // Compute M^{-1/2} = Q_m diag(d_m^{-1/2}) Q_m^T.
    let mut m_inv_sqrt = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for k in 0..n {
                assert!(d_m[k] > 0.0, "mass matrix must be SPD");
                sum += q_m[i * n + k] * (1.0 / d_m[k].sqrt()) * q_m[j * n + k];
            }
            m_inv_sqrt[i * n + j] = sum;
        }
    }
    // tmp = K * M^{-1/2}
    let mut tmp = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..n {
                sum += k_vals[i * n + p] * m_inv_sqrt[p * n + j];
            }
            tmp[i * n + j] = sum;
        }
    }
    // b = M^{-1/2} * tmp (symmetrized to remove 1e-16 roundoff)
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..n {
                sum += m_inv_sqrt[i * n + p] * tmp[p * n + j];
            }
            b[i * n + j] = sum;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (b[i * n + j] + b[j * n + i]);
            b[i * n + j] = avg;
            b[j * n + i] = avg;
        }
    }
    let (evals, evecs) = jacobi_eigh(&b, n);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b_idx| evals[a].total_cmp(&evals[b_idx]));

    let mut omega_sq = Vec::with_capacity(n);
    let mut modes = Vec::with_capacity(n);
    for &idx in &order {
        omega_sq.push(evals[idx].max(0.0));
        // phi = M^{-1/2} y
        let mut phi = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for p in 0..n {
                sum += m_inv_sqrt[i * n + p] * evecs[p * n + idx];
            }
            phi[i] = sum;
        }
        modes.push(phi);
    }
    (omega_sq, modes)
}

fn vec_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn mass_norm(m_vals: &[f64], v: &[f64]) -> f64 {
    let n = v.len();
    let mut sum = 0.0;
    for i in 0..n {
        let mut mv = 0.0;
        for j in 0..n {
            mv += m_vals[i * n + j] * v[j];
        }
        sum += v[i] * mv;
    }
    sum.max(0.0).sqrt()
}

fn mass_diff_norm(m_vals: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    mass_norm(m_vals, &diff)
}

/// Manufactured transient eigenmode oscillation (both undamped and Rayleigh-damped)
/// compared against exact closed-form harmonic decay with 2nd-order temporal refinement.
#[test]
fn manufactured_eigenmode_transient_and_second_order_temporal_convergence() {
    let alpha = 0.5;
    let beta = 1.0e-5;
    for (label, damping, use_rayleigh) in [
        ("undamped", DampingModel::None, false),
        (
            "rayleigh",
            DampingModel::Rayleigh {
                mass_proportional_per_s: alpha,
                stiffness_proportional_s: beta,
            },
            true,
        ),
    ] {
        // 1x1 square plate (4 nodes: 0=(0,0), 1=(L,0), 2=(0,L), 3=(L,L)); support corners 0,1,2.
        let plate = square_plate(1, 0.5, [0, 1, 2], damping);
        let model = MovingShellModel::new_with_mass_formulation(
            plate,
            ShellMassFormulation::ConsistentReference,
            4,
            || false,
        )
        .expect("shell model");
        let asm = model.assembly();
        let nf = asm.free_dofs.len();
        let (omega_sq, modes) =
            independent_generalized_modes(asm.mass.values(), asm.stiffness.values(), nf);

        // Pick the lowest strictly positive elastic bending mode.
        let mode_idx = omega_sq
            .iter()
            .position(|&w2| w2 > 1.0e-2)
            .expect("positive elastic eigenmode");
        let w2 = omega_sq[mode_idx];
        let omega = w2.sqrt();
        let phi = &modes[mode_idx];

        let amplitude = 1.0e-4;
        let u0: Vec<f64> = phi.iter().map(|&v| amplitude * v).collect();
        let v0 = vec![0.0; nf];

        // Integrate across T = 0.4 * period with dt, dt/2, dt/4 -> prove O(dt^2) convergence.
        let t_end = 0.4 * (2.0 * core::f64::consts::PI / omega);
        let mut errors = Vec::new();
        for &n_steps in &[20usize, 40, 80] {
            let dt = t_end / n_steps as f64;
            let cfg = ShellTimeConfig {
                dt_s: dt,
                duration_s: t_end + dt,
                max_steps: n_steps + 4,
                beta: 0.25,
                gamma: 0.5,
            };
            let mut motion = model.start(&u0, &v0, &[], cfg, || false).expect("start");
            let e0 = motion.state().total_energy_j;
            let mut total_damp_work = 0.0;
            for _ in 1..=n_steps {
                let next_t = motion.state().time_s + dt;
                let step = motion.advance(next_t, &[], || false).expect("advance");
                assert!(
                    step.energy_residual_j.abs() <= 1.0e-11 * e0.max(1.0),
                    "{label} step energy residual {:.3e}",
                    step.energy_residual_j
                );
                total_damp_work += step.damping_work_j;
            }
            if !use_rayleigh {
                assert!(
                    (motion.state().total_energy_j - e0).abs() <= 1.0e-11 * e0,
                    "undamped total energy drift"
                );
            } else {
                assert!(total_damp_work > 0.0);
                assert!(
                    ((motion.state().total_energy_j + total_damp_work) - e0).abs()
                        <= 1.0e-11 * e0,
                    "Rayleigh energy + damping work must close"
                );
            }

            // Closed-form modal coordinate q(t_end).
            let q_exact = if !use_rayleigh {
                amplitude * (omega * t_end).cos()
            } else {
                let c_k = alpha + beta * w2;
                let zeta = c_k / (2.0 * omega);
                assert!(zeta < 1.0, "expected underdamped mode");
                let wd = omega * (1.0 - zeta * zeta).sqrt();
                amplitude
                    * (-zeta * omega * t_end).exp()
                    * ((wd * t_end).cos() + (zeta / (1.0 - zeta * zeta).sqrt()) * (wd * t_end).sin())
            };
            let u_exact: Vec<f64> = phi.iter().map(|&v| q_exact * v).collect();
            let diff: Vec<f64> = motion
                .state()
                .displacement
                .iter()
                .zip(&u_exact)
                .map(|(a, b)| a - b)
                .collect();
            let rel_err = vec_norm(&diff) / vec_norm(&u_exact).max(1.0e-30);
            errors.push(rel_err);
        }

        // Textbook 2nd-order Newmark convergence: halving dt cuts error by ~4x.
        assert!(
            errors[1] < 0.30 * errors[0] && errors[2] < 0.30 * errors[1],
            "{label} expected O(dt^2) convergence: {:?}",
            errors
        );
        assert!(errors[2] < 1.0e-3, "{label} finest error too large: {:.3e}", errors[2]);
    }
}

/// Cross-fidelity reduced-modal vs full-field moving-load adjudication:
/// an independent scalar modal trapezoidal integrator keeping `r = 2, 6, full`
/// modes is compared against full-field `MovingShellModel` under a translating
/// and couple-bearing localized wrench. Truncated discrepancy is preserved and
/// decays monotonically to full-field parity (`< 1e-10`) at `r = full`.
#[test]
fn reduced_modal_vs_full_field_moving_load_overlap_and_discrepancy() {
    let alpha = 0.25;
    let beta = 2.0e-5;
    let plate = square_plate(
        2,
        0.6,
        [0, 2, 6], // Three non-collinear corners of the 3x3 node grid.
        DampingModel::Rayleigh {
            mass_proportional_per_s: alpha,
            stiffness_proportional_s: beta,
        },
    );
    let model = MovingShellModel::new_with_mass_formulation(
        plate,
        ShellMassFormulation::ConsistentReference,
        4,
        || false,
    )
    .expect("2x2 moving shell model");
    let asm = model.assembly();
    let nf = asm.free_dofs.len();
    let (omega_sq, modes) =
        independent_generalized_modes(asm.mass.values(), asm.stiffness.values(), nf);

    let n_steps = 25usize;
    let dt = 2.0e-4;
    let cfg = ShellTimeConfig {
        dt_s: dt,
        duration_s: (n_steps + 2) as f64 * dt,
        max_steps: n_steps + 4,
        beta: 0.25,
        gamma: 0.5,
    };

    // Moving localized wrench translating smoothly across triangles 0 -> 1 -> 4 -> 5.
    let load_at = |step: usize| -> ShellPointWrench {
        let s = step as f64 / n_steps as f64;
        let tri = (step * 4 / (n_steps + 1)).min(model.plate().triangles.len() - 1);
        let b1 = 0.2 + 0.5 * s;
        let b2 = 0.2 + 0.2 * (1.0 - s);
        let b0 = 1.0 - b1 - b2;
        ShellPointWrench {
            point: ShellLoadPoint {
                triangle: tri,
                barycentric: [b0, b1, b2],
                offset_m: [0.01, -0.01, 0.015],
            },
            force_n: [0.2 * (1.0 - s), -0.15 * s, -5.0 * (0.5 + s)],
            couple_nm: [0.05 * s, -0.04, 0.02],
        }
    };

    // Record exact full-field response and projected free-DOF nodal force history.
    let zero = vec![0.0; nf];
    let w0 = load_at(0);
    let mut motion = model.start(&zero, &zero, &[w0], cfg, || false).expect("start");
    let mut f_free_history: Vec<Vec<f64>> = Vec::with_capacity(n_steps + 1);
    let project_free = |w: ShellPointWrench| -> Vec<f64> {
        model.project(&[w], || false).expect("project").reduced
    };
    f_free_history.push(project_free(w0));

    let mut total_applied_work = 0.0;
    let mut total_damping_work = 0.0;
    for step_idx in 1..=n_steps {
        let w = load_at(step_idx);
        let next_t = motion.state().time_s + dt;
        let rep = motion.advance(next_t, &[w], || false).expect("advance");
        assert!(
            rep.energy_residual_j.abs() <= 1.0e-10 * rep.applied_work_j.abs().max(1.0e-6),
            "moving-load step {step_idx} energy residual {:.3e}",
            rep.energy_residual_j
        );
        for axis in 0..3 {
            assert!(
                rep.momentum_residual.linear[axis].abs() <= 1.0e-10,
                "linear momentum residual on axis {axis}: {:.3e}",
                rep.momentum_residual.linear[axis]
            );
        }
        total_applied_work += rep.applied_work_j;
        total_damping_work += rep.damping_work_j;
        f_free_history.push(project_free(w));
    }
    assert!(total_applied_work > 0.0);
    assert!(total_damping_work >= 0.0);
    let full_u_free = motion.state().displacement.clone();
    let full_norm = vec_norm(&full_u_free);
    assert!(full_norm > 0.0);

    // Independent formula-disjoint modal trapezoidal Newmark (beta=1/4, gamma=1/2)
    // for r = 2, 6, and full modes: q'' + c_k q' + w_k^2 q = phi_k^T f_free(t).
    let modal_solve = |num_modes: usize| -> Vec<f64> {
        let mut q = vec![0.0; num_modes];
        let mut qd = vec![0.0; num_modes];
        let mut qdd = vec![0.0; num_modes];
        // Initial modal acceleration from f(0).
        for k in 0..num_modes {
            let f0: f64 = modes[k]
                .iter()
                .zip(&f_free_history[0])
                .map(|(p, f)| p * f)
                .sum();
            qdd[k] = f0;
        }
        let a0 = 4.0 / (dt * dt);
        let a1 = 2.0 / dt;
        for step_idx in 1..=n_steps {
            for k in 0..num_modes {
                let c_k = alpha + beta * omega_sq[k];
                let f_n: f64 = modes[k]
                    .iter()
                    .zip(&f_free_history[step_idx])
                    .map(|(p, f)| p * f)
                    .sum();
                let k_eff = omega_sq[k] + a0 + a1 * c_k;
                let rhs = f_n
                    + (a0 * q[k] + 4.0 / dt * qd[k] + qdd[k])
                    + c_k * (a1 * q[k] + qd[k]);
                let q_next = rhs / k_eff;
                let qdd_next = a0 * (q_next - q[k]) - 4.0 / dt * qd[k] - qdd[k];
                let qd_next = qd[k] + 0.5 * dt * (qdd[k] + qdd_next);
                q[k] = q_next;
                qd[k] = qd_next;
                qdd[k] = qdd_next;
            }
        }
        let mut u_free = vec![0.0; nf];
        for k in 0..num_modes {
            for i in 0..nf {
                u_free[i] += q[k] * modes[k][i];
            }
        }
        u_free
    };

    let full_m_norm = mass_norm(asm.mass.values(), &full_u_free);
    let mid_modes = nf / 2;
    let err_2 = mass_diff_norm(asm.mass.values(), &modal_solve(2), &full_u_free) / full_m_norm;
    let err_mid =
        mass_diff_norm(asm.mass.values(), &modal_solve(mid_modes), &full_u_free) / full_m_norm;
    let u_modal_full = modal_solve(nf);
    let err_full_m = mass_diff_norm(asm.mass.values(), &u_modal_full, &full_u_free) / full_m_norm;
    let diff_euclid: Vec<f64> = u_modal_full
        .iter()
        .zip(&full_u_free)
        .map(|(a, b)| a - b)
        .collect();
    let err_full_l2 = vec_norm(&diff_euclid) / full_norm;

    // Truncated modal rung must expose explicit nonzero truncation discrepancy (never masked).
    assert!(
        err_2 > 1.0e-4,
        "2-mode truncation should have measurable discrepancy: {err_2:.3e}"
    );
    // Increasing modal fidelity monotonically reduces M-norm discrepancy down to exact parity.
    assert!(
        err_mid < err_2 && err_full_m < err_mid,
        "expected monotone cross-fidelity convergence: r=2 ({err_2:.3e}) > r={mid_modes} ({err_mid:.3e}) > full ({err_full_m:.3e})"
    );
    assert!(
        err_full_m < 1.0e-10 && err_full_l2 < 1.0e-10,
        "full-basis modal reconstruction must match full-field Newmark to < 1e-10: M={err_full_m:.3e}, L2={err_full_l2:.3e}"
    );
}

/// Support variants, bitwise checkpoint/replay, cancellation, dependency-direction
/// isolation (`fs-mbd` free of `fs-solid`), and hostile mutations all behave cleanly.
#[test]
fn support_variants_checkpoint_replay_cancellation_and_hostile_mutations() {
    // 1. Dependency-direction guard: fs-mbd must NEVER depend on fs-solid.
    let mbd_manifest = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../fs-mbd/Cargo.toml"),
    )
    .expect("read fs-mbd/Cargo.toml");
    assert!(
        !mbd_manifest.contains("fs-solid"),
        "fs-mbd must not have a reverse dependency on fs-solid"
    );

    // 2. Support variants: wide 3-corner support vs compact triangle support give distinct motion.
    let mut p_wide = square_plate(2, 0.6, [0, 2, 6], DampingModel::None);
    let mut p_compact = square_plate(2, 0.6, [0, 1, 3], DampingModel::None);
    p_wide.material.youngs_modulus_pa = 20.0e9;
    p_compact.material.youngs_modulus_pa = 20.0e9;
    let m_wide = MovingShellModel::new(p_wide, 4, || false).expect("wide");
    let m_compact = MovingShellModel::new(p_compact, 4, || false).expect("compact");
    let nf_wide = m_wide.assembly().free_dofs.len();
    let nf_compact = m_compact.assembly().free_dofs.len();
    let cfg = ShellTimeConfig {
        dt_s: 5.0e-4,
        duration_s: 0.05,
        max_steps: 60,
        beta: 0.25,
        gamma: 0.5,
    };
    let w = ShellPointWrench {
        point: ShellLoadPoint {
            triangle: 6,
            barycentric: [0.3, 0.4, 0.3],
            offset_m: [0.0; 3],
        },
        force_n: [0.0, 0.0, -10.0],
        couple_nm: [0.0; 3],
    };
    let zero_wide = vec![0.0; nf_wide];
    let zero_compact = vec![0.0; nf_compact];
    let mut mot_wide = m_wide
        .start(&zero_wide, &zero_wide, &[w], cfg.clone(), || false)
        .expect("start wide");
    let mut mot_compact = m_compact
        .start(&zero_compact, &zero_compact, &[w], cfg.clone(), || false)
        .expect("start compact");
    for _ in 0..30 {
        let t_w = mot_wide.state().time_s + cfg.dt_s;
        let t_c = mot_compact.state().time_s + cfg.dt_s;
        mot_wide.advance(t_w, &[w], || false).expect("wide step");
        mot_compact
            .advance(t_c, &[w], || false)
            .expect("compact step");
    }
    let obs_wide = mot_wide.observe(w.point).expect("obs wide");
    let obs_compact = mot_compact.observe(w.point).expect("obs compact");
    assert!(
        (obs_wide.displacement_m[2] - obs_compact.displacement_m[2]).abs()
            > 1.0e-2 * obs_compact.displacement_m[2].abs().max(1.0e-12),
        "distinct supports must produce distinct deflections: wide={:.4e} vs compact={:.4e}",
        obs_wide.displacement_m[2],
        obs_compact.displacement_m[2]
    );

    // 3. Bitwise checkpoint & replay through ShellTimeCheckpoint (plus tamper detection)
    // and consistent (u, v) restart through MovingShellModel::start.
    let ckpt = ShellTimeCheckpoint::new(mot_wide.state());
    ckpt.verify().expect("valid checkpoint");
    let mut tampered = ckpt.clone();
    tampered.u[0] += 1.0e-12;
    assert!(matches!(
        tampered.verify(),
        Err(ShellTimeError::CorruptCheckpoint { .. })
    ));

    let asm_wide = m_wide.assembly();
    let f_proj = m_wide.project(&[w], || false).expect("proj").reduced;
    let mut prepared = PreparedNewmark::new(
        nf_wide,
        asm_wide.mass.values(),
        asm_wide.damping.as_ref().map(|d| d.values()),
        asm_wide.stiffness.values(),
        &cfg,
    )
    .expect("prepared newmark");
    let restored_state = DynamicState {
        step: ckpt.step,
        time_s: ckpt.time_s,
        displacement: ckpt.u.clone(),
        velocity: ckpt.v.clone(),
        acceleration: ckpt.a.clone(),
        kinetic_energy_j: mot_wide.state().kinetic_energy_j,
        strain_energy_j: mot_wide.state().strain_energy_j,
        total_energy_j: mot_wide.state().total_energy_j,
    };
    let next_from_live = prepared.step(mot_wide.state(), &f_proj).expect("live step");
    let next_from_ckpt = prepared.step(&restored_state, &f_proj).expect("ckpt step");
    assert_eq!(next_from_live.displacement, next_from_ckpt.displacement);
    assert_eq!(next_from_live.velocity, next_from_ckpt.velocity);
    assert_eq!(next_from_live.acceleration, next_from_ckpt.acceleration);

    let mut replay = m_wide
        .start(&ckpt.u, &ckpt.v, &[w], cfg.clone(), || false)
        .expect("replay start");
    let t_orig = mot_wide.state().time_s + cfg.dt_s;
    let t_rep = replay.state().time_s + cfg.dt_s;
    let step_orig = mot_wide.advance(t_orig, &[w], || false).expect("orig next");
    let step_rep = replay.advance(t_rep, &[w], || false).expect("replay next");
    let disp_diff: Vec<f64> = mot_wide
        .state()
        .displacement
        .iter()
        .zip(&replay.state().displacement)
        .map(|(a, b)| a - b)
        .collect();
    assert!(
        vec_norm(&disp_diff) <= 1.0e-12 * vec_norm(&mot_wide.state().displacement).max(1.0),
        "restarted displacement must agree to < 1e-12"
    );
    assert!(
        (step_orig.applied_work_j - step_rep.applied_work_j).abs()
            <= 1.0e-12 * step_orig.applied_work_j.abs().max(1.0)
    );

    // 4. Cooperative cancellation refuses without mutating accepted motion state.
    let before = mot_wide.state().clone();
    let t_cancel = mot_wide.state().time_s + cfg.dt_s;
    assert!(matches!(
        mot_wide.advance(t_cancel, &[w], || true),
        Err(MovingLoadError::Cancelled)
    ));
    assert_eq!(mot_wide.state(), &before);
    assert!(matches!(
        MovingShellModel::new(m_wide.plate().clone(), 4, || true),
        Err(MovingLoadError::Cancelled)
    ));

    // 5. Hostile mutations: negative damping, collinear support, blank identity,
    // out-of-simplex barycentric point, and tight budget all refuse cleanly.
    let neg_damp = square_plate(
        1,
        0.5,
        [0, 1, 2],
        DampingModel::Rayleigh {
            mass_proportional_per_s: -0.1,
            stiffness_proportional_s: 0.0,
        },
    );
    assert!(MovingShellModel::new(neg_damp, 4, || false).is_err());

    let collinear_support = square_plate(2, 0.6, [0, 1, 2], DampingModel::None);
    assert!(MovingShellModel::new(collinear_support, 4, || false).is_err());

    let mut blank_id = square_plate(1, 0.5, [0, 1, 2], DampingModel::None);
    blank_id.identity.model_id = "  ".into();
    assert!(MovingShellModel::new(blank_id, 4, || false).is_err());

    let bad_point = ShellPointWrench {
        point: ShellLoadPoint {
            triangle: 0,
            barycentric: [1.2, -0.1, -0.1],
            offset_m: [0.0; 3],
        },
        force_n: [0.0, 0.0, -1.0],
        couple_nm: [0.0; 3],
    };
    assert!(m_wide.project(&[bad_point], || false).is_err());

    let mut tight_budget = square_plate(2, 0.6, [0, 2, 6], DampingModel::None);
    tight_budget.budget.max_nodes = 4; // 2x2 plate has 9 nodes -> cap exceeded.
    assert!(MovingShellModel::new(tight_budget, 4, || false).is_err());
}
