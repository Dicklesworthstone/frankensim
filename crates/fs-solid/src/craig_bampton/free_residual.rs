//! Free-mode MacNeal/Rubin residual port flexibility measurement, full-surface
//! static completion, condensed port feedback, and structurally passive
//! `fs-phs` realization (`frankensim-tsul5`).
//!
//! When a flexible shell or solid `(K, M, C)` is reduced to its first `k`
//! free-interface vibration modes `Phi_k`, localized forces applied at contact
//! or attachment ports see artificially high local stiffness because modes
//! `k + 1 .. n` are omitted.
//!
//! For any declared set of `p` ports with selector `B` (`n x p`), the exact
//! full-FE static compliance is `G_full = B^T K^{-1} B`, while the retained
//! free modes supply only `G_modal(k) = Phi_{p,k} Lambda_k^{-1} Phi_{p,k}^T`.
//! Their difference:
//!
//! - Full-surface residual attachment shapes:
//!   `Psi_res = K^{-1} B - Phi_k Lambda_k^{-1} Phi_{p,k}^T` (`n x p`),
//! - Residual port flexibility matrix:
//!   `G_res(k) = B^T Psi_res = G_full - G_modal(k)` (`p x p`, symmetric PSD),
//!
//! satisfies:
//! 1. Exact static completion across the **entire surface**:
//!    `u_surface = Phi_k q_k + Psi_res f` matches `K^{-1} B f` identically at
//!    static equilibrium on every FE degree of freedom.
//! 2. Exact Maxwell--Betti reciprocity (`G_res = G_res^T`) and passivity
//!    (`G_res >= 0`).
//! 3. Monotonic convergence in cutoff `k` and exact vanishing (`G_res -> 0`)
//!    when all `n` modes are retained.
//! 4. Exact discrete First-Law work balance for both:
//!    - MacNeal condensed modal + instantaneous residual port feedback
//!      (`step_condensed_midpoint`), and
//!    - Rubin M-orthonormalized dynamic residual-mode augmentation lowered to a
//!      structurally passive [`SparsePortHamiltonian`] (`to_rubin_sparse_phs` +
//!      `step_phs_midpoint`).

use core::f64::consts::TAU;

use fs_la::factor::lu;
use fs_math::c64::C64;
use fs_modal::eigh_gen_dense;
use fs_phs::sparse::SparsePortHamiltonian;
use fs_sparse::Coo;

use super::{
    CraigBamptonError, RUBIN_ORTH_TOL, SolidPartModel, compute_symplectic_scale,
    congruent_project, dot, invert_spd, m_dot, m_norm, mat_vec, symmetrize_in_place,
};

/// Selection rule for the retained free-interface modal basis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FreeModeCutoff {
    /// Retain exactly `k` lowest-frequency positive free modes (`0 <= k <= n`).
    Count(usize),
    /// Retain all positive free modes with natural frequency `f_j <= max_freq_hz`.
    FrequencyHz(f64),
}

/// Audit of the exact `p x p` port static compliance matrix comparing direct
/// full-FE solves against truncated free modes and residual-completed models.
#[derive(Debug, Clone, PartialEq)]
pub struct PortComplianceAudit {
    /// Number of external ports `p`.
    pub port_dim: usize,
    /// Full FE free-DOF dimension `n`.
    pub full_dim: usize,
    /// Number of retained free modes `k`.
    pub retained_mode_count: usize,
    /// Exact direct-solve full-FE static compliance `G_full = B^T K^{-1} B` (`p x p`, row-major).
    pub direct_static_compliance: Vec<f64>,
    /// Truncated free-mode static compliance `G_modal(k)` (`p x p`, row-major).
    pub modal_compliance: Vec<f64>,
    /// Exact residual port flexibility `G_res(k) = G_full - G_modal(k)` (`p x p`, row-major).
    pub residual_flexibility: Vec<f64>,
    /// Completed static compliance `G_modal(k) + G_res(k)` (`p x p`, row-major).
    pub completed_compliance: Vec<f64>,
    /// Trace fraction `tr(G_res) / tr(G_full)` in `[0, 1]` measuring omitted local compliance.
    pub residual_trace_fraction: f64,
    /// Frobenius ratio `||G_res||_F / ||G_full||_F`.
    pub residual_frobenius_ratio: f64,
    /// Relative Frobenius reciprocity defect `||G_res - G_res^T||_F / ||G_full||_F`.
    pub reciprocity_defect: f64,
    /// Minimum eigenvalue of symmetrized `G_res` (certifying PSD passivity `>= -tol`).
    pub min_residual_eigenvalue: f64,
    /// Relative Frobenius discrepancy `||G_completed - G_full||_F / ||G_full||_F`.
    pub completion_error_vs_direct: f64,
}

/// Dynamic state of the MacNeal condensed free-mode + residual-flexibility model.
#[derive(Debug, Clone, PartialEq)]
pub struct CondensedModalState {
    /// Retained free-mode generalized displacements `q_k` (length `k`).
    pub modal_q: Vec<f64>,
    /// Retained free-mode generalized velocities `v_k` (length `k`).
    pub modal_v: Vec<f64>,
    /// Current applied port force vector `f` (length `p`) held by residual compliance.
    pub port_force_n: Vec<f64>,
}

impl CondensedModalState {
    /// Zero rest state for `k` retained modes and `p` ports.
    #[must_use]
    pub fn zero(retained_modes: usize, port_dim: usize) -> Self {
        Self {
            modal_q: vec![0.0; retained_modes],
            modal_v: vec![0.0; retained_modes],
            port_force_n: vec![0.0; port_dim],
        }
    }
}

/// Step receipt for one implicit midpoint step of the MacNeal condensed model
/// or the Rubin-augmented `SparsePortHamiltonian` model.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualPortStepReceipt {
    /// Step duration `[s]`.
    pub dt_s: f64,
    /// Port displacements at step end `[m]` (length `p`).
    pub port_displacement_m: Vec<f64>,
    /// Midpoint port velocities `[m/s]` (length `p`).
    pub midpoint_port_velocity_mps: Vec<f64>,
    /// Mechanical work supplied through the `p` ports during the step `[J]`.
    pub port_work_j: f64,
    /// Change in stored modal (kinetic + elastic) energy `[J]`.
    pub delta_modal_energy_j: f64,
    /// Change in stored residual flexibility elastic energy `[J]`.
    pub delta_residual_energy_j: f64,
    /// Non-negative viscous damping dissipation during the step `[J]`.
    pub dissipation_j: f64,
    /// Discrete First-Law balance defect
    /// `(delta_modal_energy_j + delta_residual_energy_j + dissipation_j) - port_work_j` `[J]`.
    pub energy_balance_residual_j: f64,
}

/// Reduced free-mode shell/solid model carrying exact MacNeal residual port
/// flexibility (`Psi_res`, `G_res`) for both surface displacement completion and
/// port feedback, plus optional Rubin M-orthonormal dynamic augmentation into
/// `fs-phs::sparse::SparsePortHamiltonian`.
#[derive(Debug, Clone)]
pub struct FreeModeResidualPortModel {
    part_name: String,
    full_dim: usize,
    port_dim: usize,
    port_dofs: Vec<usize>,
    retained_modes: usize,
    /// Retained free-mode frequencies [Hz] (length `k`).
    retained_frequencies_hz: Vec<f64>,
    /// Retained free-mode eigenvalues `lambda_j = omega_j^2` (length `k`).
    retained_lambdas: Vec<f64>,
    /// Full-surface retained mode shapes `Phi_k` (`n x k`, row-major).
    phi_full: Vec<f64>,
    /// Port-projected retained mode shapes `Phi_{p,k} = B^T Phi_k` (`p x k`, row-major).
    phi_port: Vec<f64>,
    /// Reduced modal damping matrix `C_k = Phi_k^T C Phi_k` (`k x k`, row-major).
    c_modal: Vec<f64>,
    /// Full-surface residual attachment shapes `Psi_res` (`n x p`, row-major).
    psi_res_full: Vec<f64>,
    /// Exact compliance audit comparing direct static solves, modal truncation, and residual completion.
    compliance_audit: PortComplianceAudit,
    /// M-orthonormalized Rubin residual attachment modes (`n x m_res`, row-major).
    rubin_basis_full: Vec<f64>,
    /// Number of independent Rubin dynamic residual modes `m_res <= p`.
    rubin_mode_count: usize,
    /// Augmented congruent basis `T_aug = [Phi_k, Phi_rubin]` (`n x r_aug`, row-major).
    aug_basis: Vec<f64>,
    /// Augmented reduced stiffness `K_aug = T_aug^T K T_aug` (`r_aug x r_aug`).
    aug_stiffness: Vec<f64>,
    /// Augmented reduced mass `M_aug = T_aug^T M T_aug` (`r_aug x r_aug`).
    aug_mass: Vec<f64>,
    /// Augmented reduced damping `C_aug = T_aug^T C T_aug` (`r_aug x r_aug`).
    aug_damping: Vec<f64>,
    /// Augmented port input matrix `B_aug = T_aug^T B` (`r_aug x p`, row-major).
    aug_port_map: Vec<f64>,
    /// Symplectic coordinate scales for passive `SparsePortHamiltonian` lowering (`r_aug`).
    aug_symplectic_scale: Vec<f64>,
}

impl FreeModeResidualPortModel {
    /// Measure and construct the exact free-mode + residual port flexibility
    /// reduction from an assembled [`SolidPartModel`] (e.g., curved shell panel
    /// created via [`SolidPartModel::from_shell_assembly`]).
    ///
    /// # Errors
    /// Refuses singular stiffness `K`, invalid cutoff, failed generalized
    /// eigenproblem, or non-finite intermediate values.
    #[allow(clippy::too_many_lines)]
    pub fn from_solid_part(
        model: &SolidPartModel,
        cutoff: FreeModeCutoff,
    ) -> Result<Self, CraigBamptonError> {
        let n = model.stiffness.len().isqrt();
        if n == 0 || n * n != model.stiffness.len() {
            return Err(CraigBamptonError::Dimension {
                what: "invalid stiffness matrix dimensions",
            });
        }
        let nb = model.port_dofs.len();
        if nb == 0 {
            return Err(CraigBamptonError::Invalid {
                what: "at least one port DOF is required",
            });
        }

        // 1. Direct full-FE static solve: U_stat = K^{-1} B (n x nb).
        let k_factor = lu(&model.stiffness, n).map_err(|_| CraigBamptonError::Factor {
            what: "full stiffness K is singular for direct static compliance solve",
        })?;
        let mut u_stat = vec![0.0; n * nb];
        let mut rhs = vec![0.0; n];
        for col in 0..nb {
            rhs.fill(0.0);
            rhs[model.port_dofs[col]] = 1.0;
            k_factor.solve(&mut rhs);
            if rhs.iter().any(|x| !x.is_finite()) {
                return Err(CraigBamptonError::NonFinite {
                    what: "direct static displacement column",
                });
            }
            for row in 0..n {
                u_stat[row * nb + col] = rhs[row];
            }
        }

        // Extract exact direct-solve port compliance G_full = B^T K^{-1} B (nb x nb).
        let mut g_full = vec![0.0; nb * nb];
        for row in 0..nb {
            let dof_r = model.port_dofs[row];
            for col in 0..nb {
                g_full[row * nb + col] = u_stat[dof_r * nb + col];
            }
        }

        // 2. Free-interface generalized eigenproblem K phi = lambda M phi.
        let pairs = eigh_gen_dense(&model.stiffness, &model.mass, n)?;
        let mut sorted: Vec<(f64, Vec<f64>)> = Vec::with_capacity(n);
        for p in pairs {
            if !p.lambda.is_finite() || p.lambda <= 0.0 {
                return Err(CraigBamptonError::Factor {
                    what: "free-mode residual model requires supported SPD stiffness (lambda > 0)",
                });
            }
            let mn = m_norm(&model.mass, n, &p.phi);
            if !(mn.is_finite() && mn > 0.0) {
                return Err(CraigBamptonError::Factor {
                    what: "free eigenmode has non-positive M-norm",
                });
            }
            let unit: Vec<f64> = p.phi.iter().map(|&x| x / mn).collect();
            sorted.push((p.lambda, unit));
        }
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        // 3. Apply cutoff rule.
        let k = match cutoff {
            FreeModeCutoff::Count(count) => {
                if count > n {
                    return Err(CraigBamptonError::Invalid {
                        what: "free mode cutoff count exceeds full FE dimension",
                    });
                }
                count
            }
            FreeModeCutoff::FrequencyHz(f_max) => {
                if !(f_max.is_finite() && f_max >= 0.0) {
                    return Err(CraigBamptonError::Invalid {
                        what: "cutoff frequency must be finite and nonnegative",
                    });
                }
                sorted
                    .iter()
                    .take_while(|(lam, _)| lam.sqrt() / TAU <= f_max)
                    .count()
            }
        };

        let mut retained_lambdas = Vec::with_capacity(k);
        let mut retained_frequencies_hz = Vec::with_capacity(k);
        let mut phi_full = vec![0.0; n * k];
        let mut phi_port = vec![0.0; nb * k];
        for j in 0..k {
            let (lam, ref vec_j) = sorted[j];
            retained_lambdas.push(lam);
            retained_frequencies_hz.push(lam.sqrt() / TAU);
            for row in 0..n {
                phi_full[row * k + j] = vec_j[row];
            }
            for p_idx in 0..nb {
                phi_port[p_idx * k + j] = vec_j[model.port_dofs[p_idx]];
            }
        }

        // Reduced modal damping C_k = Phi_k^T C Phi_k (k x k).
        let c_modal = if k == 0 {
            Vec::new()
        } else {
            congruent_project(&model.damping, n, &phi_full, k)
        };

        // 4. Truncated modal compliance G_modal(k) and full-surface residual
        // attachment shapes Psi_res = U_stat - Phi_k Lambda_k^{-1} Phi_{p,k}^T.
        let mut g_modal = vec![0.0; nb * nb];
        for r in 0..nb {
            for c in 0..nb {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += phi_port[r * k + j] * phi_port[c * k + j] / retained_lambdas[j];
                }
                g_modal[r * nb + c] = acc;
            }
        }

        let mut psi_res_full = vec![0.0; n * nb];
        for row in 0..n {
            for col in 0..nb {
                let mut modal_part = 0.0;
                for j in 0..k {
                    modal_part +=
                        phi_full[row * k + j] * phi_port[col * k + j] / retained_lambdas[j];
                }
                psi_res_full[row * nb + col] = u_stat[row * nb + col] - modal_part;
            }
        }

        // Exact raw residual port flexibility G_res_raw = B^T Psi_res = G_full - G_modal.
        let mut g_res_raw = vec![0.0; nb * nb];
        for r in 0..nb {
            let dof_r = model.port_dofs[r];
            for c in 0..nb {
                g_res_raw[r * nb + c] = psi_res_full[dof_r * nb + c];
            }
        }

        // Measure reciprocity before symmetrization.
        let full_frob = frobenius_norm(&g_full);
        let mut asym_sq = 0.0;
        for r in 0..nb {
            for c in 0..nb {
                let d = g_res_raw[r * nb + c] - g_res_raw[c * nb + r];
                asym_sq += d * d;
            }
        }
        let reciprocity_defect = if full_frob > 0.0 {
            asym_sq.sqrt() / full_frob
        } else {
            0.0
        };

        let mut g_res = g_res_raw;
        symmetrize_in_place(&mut g_res, nb);

        // Compute minimum eigenvalue of symmetrized G_res via eigh_gen_dense(G_res, I).
        let mut eye_nb = vec![0.0; nb * nb];
        for i in 0..nb {
            eye_nb[i * nb + i] = 1.0;
        }
        let min_residual_eigenvalue = eigh_gen_dense(&g_res, &eye_nb, nb)?
            .into_iter()
            .map(|p| p.lambda)
            .fold(f64::INFINITY, f64::min);

        let mut g_completed = vec![0.0; nb * nb];
        let mut comp_err_sq = 0.0;
        for idx in 0..(nb * nb) {
            g_completed[idx] = g_modal[idx] + g_res[idx];
            let d = g_completed[idx] - g_full[idx];
            comp_err_sq += d * d;
        }
        let completion_error_vs_direct = if full_frob > 0.0 {
            comp_err_sq.sqrt() / full_frob
        } else {
            0.0
        };
        let trace_full: f64 = (0..nb).map(|i| g_full[i * nb + i]).sum();
        let trace_res: f64 = (0..nb).map(|i| g_res[i * nb + i].max(0.0)).sum();
        let residual_trace_fraction = if trace_full > 0.0 {
            (trace_res / trace_full).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let residual_frobenius_ratio = if full_frob > 0.0 {
            frobenius_norm(&g_res) / full_frob
        } else {
            0.0
        };

        let compliance_audit = PortComplianceAudit {
            port_dim: nb,
            full_dim: n,
            retained_mode_count: k,
            direct_static_compliance: g_full,
            modal_compliance: g_modal,
            residual_flexibility: g_res,
            completed_compliance: g_completed,
            residual_trace_fraction,
            residual_frobenius_ratio,
            reciprocity_defect,
            min_residual_eigenvalue,
            completion_error_vs_direct,
        };

        // 5. Rubin M-orthonormal dynamic residual modes spanning col(Psi_res) orthogonal to Phi_k.
        let mut rubin_cols: Vec<Vec<f64>> = Vec::new();
        if k < n {
            for col in 0..nb {
                let mut v: Vec<f64> = (0..n).map(|row| psi_res_full[row * nb + col]).collect();
                let orig_norm = m_norm(&model.mass, n, &v);
                if !(orig_norm.is_finite() && orig_norm > 0.0) {
                    continue;
                }
                // Two-pass Modified Gram-Schmidt against Phi_k and accepted Rubin vectors.
                for _pass in 0..2 {
                    for j in 0..k {
                        let phi_j = &sorted[j].1;
                        let proj = m_dot(&model.mass, n, phi_j, &v);
                        for row in 0..n {
                            v[row] -= proj * phi_j[row];
                        }
                    }
                    for prev in &rubin_cols {
                        let proj = m_dot(&model.mass, n, prev, &v);
                        for row in 0..n {
                            v[row] -= proj * prev[row];
                        }
                    }
                }
                let rem_norm = m_norm(&model.mass, n, &v);
                // Scale threshold against original static column M-norm so tiny roundoff
                // residuals at full modes are not promoted to spurious modes.
                let stat_col: Vec<f64> = (0..n).map(|row| u_stat[row * nb + col]).collect();
                let stat_norm = m_norm(&model.mass, n, &stat_col).max(orig_norm);
                if rem_norm.is_finite() && rem_norm > RUBIN_ORTH_TOL * stat_norm {
                    for x in &mut v {
                        *x /= rem_norm;
                    }
                    rubin_cols.push(v);
                }
            }
        }
        let rubin_mode_count = rubin_cols.len();
        let mut rubin_basis_full = vec![0.0; n * rubin_mode_count];
        for (j, col_vec) in rubin_cols.iter().enumerate() {
            for row in 0..n {
                rubin_basis_full[row * rubin_mode_count + j] = col_vec[row];
            }
        }

        // 6. Augmented dynamic basis T_aug = [Phi_k, Phi_rubin] (n x r_aug).
        let r_aug = k + rubin_mode_count;
        let mut aug_basis = vec![0.0; n * r_aug];
        for row in 0..n {
            for j in 0..k {
                aug_basis[row * r_aug + j] = phi_full[row * k + j];
            }
            for j in 0..rubin_mode_count {
                aug_basis[row * r_aug + (k + j)] = rubin_basis_full[row * rubin_mode_count + j];
            }
        }

        let (aug_stiffness, aug_mass, aug_damping, aug_port_map, aug_symplectic_scale) =
            if r_aug == 0 {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            } else {
                let k_aug = congruent_project(&model.stiffness, n, &aug_basis, r_aug);
                let m_aug = congruent_project(&model.mass, n, &aug_basis, r_aug);
                let c_aug = congruent_project(&model.damping, n, &aug_basis, r_aug);
                let mut b_aug = vec![0.0; r_aug * nb];
                for j in 0..r_aug {
                    for p_idx in 0..nb {
                        b_aug[j * nb + p_idx] = aug_basis[model.port_dofs[p_idx] * r_aug + j];
                    }
                }
                let s_aug = compute_symplectic_scale(&k_aug, &m_aug, r_aug)?;
                (k_aug, m_aug, c_aug, b_aug, s_aug)
            };

        Ok(Self {
            part_name: model.name.clone(),
            full_dim: n,
            port_dim: nb,
            port_dofs: model.port_dofs.clone(),
            retained_modes: k,
            retained_frequencies_hz,
            retained_lambdas,
            phi_full,
            phi_port,
            c_modal,
            psi_res_full,
            compliance_audit,
            rubin_basis_full,
            rubin_mode_count,
            aug_basis,
            aug_stiffness,
            aug_mass,
            aug_damping,
            aug_port_map,
            aug_symplectic_scale,
        })
    }

    /// Source part name.
    #[must_use]
    pub fn part_name(&self) -> &str {
        &self.part_name
    }

    /// Full FE DOF dimension `n`.
    #[must_use]
    pub const fn full_dim(&self) -> usize {
        self.full_dim
    }

    /// Port dimension `p`.
    #[must_use]
    pub const fn port_dim(&self) -> usize {
        self.port_dim
    }

    /// Declared full-space port DOF indices.
    #[must_use]
    pub fn port_dofs(&self) -> &[usize] {
        &self.port_dofs
    }

    /// Retained free-mode count `k`.
    #[must_use]
    pub const fn retained_mode_count(&self) -> usize {
        self.retained_modes
    }

    /// Retained free-mode natural frequencies `[Hz]`.
    #[must_use]
    pub fn retained_frequencies_hz(&self) -> &[f64] {
        &self.retained_frequencies_hz
    }

    /// Number of M-orthonormal Rubin residual dynamic modes `m_res`.
    #[must_use]
    pub const fn rubin_mode_count(&self) -> usize {
        self.rubin_mode_count
    }

    /// Augmented dynamic coordinate dimension `k + m_res`.
    #[must_use]
    pub const fn augmented_dim(&self) -> usize {
        self.retained_modes + self.rubin_mode_count
    }

    /// Compliance audit comparing direct static solves, modal truncation, and
    /// residual port flexibility completion.
    #[must_use]
    pub const fn compliance_audit(&self) -> &PortComplianceAudit {
        &self.compliance_audit
    }

    /// Residual port flexibility matrix `G_res(k)` (`p x p`, row-major).
    #[must_use]
    pub fn residual_flexibility_matrix(&self) -> &[f64] {
        &self.compliance_audit.residual_flexibility
    }

    /// Full-surface residual attachment matrix `Psi_res` (`n x p`, row-major).
    #[must_use]
    pub fn residual_surface_shapes(&self) -> &[f64] {
        &self.psi_res_full
    }

    /// Reconstruct full-surface displacement `u = Phi_k q_k + Psi_res f` across
    /// every FE degree of freedom (`n`), carrying the missing local compliance
    /// into full shell surface motion!
    ///
    /// # Errors
    /// Refuses wrong vector lengths or non-finite inputs.
    pub fn reconstruct_surface_displacement(
        &self,
        modal_q: &[f64],
        port_force_n: &[f64],
    ) -> Result<Vec<f64>, CraigBamptonError> {
        if modal_q.len() != self.retained_modes || port_force_n.len() != self.port_dim {
            return Err(CraigBamptonError::Dimension {
                what: "modal_q or port_force_n length mismatch",
            });
        }
        if modal_q.iter().chain(port_force_n).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "modal_q or port_force_n",
            });
        }
        let n = self.full_dim;
        let k = self.retained_modes;
        let p = self.port_dim;
        let mut u = vec![0.0; n];
        for row in 0..n {
            let mut acc = 0.0;
            for j in 0..k {
                acc += self.phi_full[row * k + j] * modal_q[j];
            }
            for col in 0..p {
                acc += self.psi_res_full[row * p + col] * port_force_n[col];
            }
            u[row] = acc;
        }
        Ok(u)
    }

    /// Compute port displacements `y_p = Phi_{p,k} q_k + G_res(k) f` (`p`),
    /// carrying residual port flexibility directly into port feedback.
    ///
    /// # Errors
    /// Refuses wrong lengths or non-finite inputs.
    pub fn port_displacement(
        &self,
        modal_q: &[f64],
        port_force_n: &[f64],
    ) -> Result<Vec<f64>, CraigBamptonError> {
        if modal_q.len() != self.retained_modes || port_force_n.len() != self.port_dim {
            return Err(CraigBamptonError::Dimension {
                what: "modal_q or port_force_n length mismatch",
            });
        }
        if modal_q.iter().chain(port_force_n).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "modal_q or port_force_n",
            });
        }
        let k = self.retained_modes;
        let p = self.port_dim;
        let g_res = &self.compliance_audit.residual_flexibility;
        let mut y = vec![0.0; p];
        for r in 0..p {
            let mut acc = 0.0;
            for j in 0..k {
                acc += self.phi_port[r * k + j] * modal_q[j];
            }
            for c in 0..p {
                acc += g_res[r * p + c] * port_force_n[c];
            }
            y[r] = acc;
        }
        Ok(y)
    }

    /// Solve closed-loop localized spring-contact feedback at the `p` ports:
    /// given external contact stiffness vector `k_contact` (`p`, `>= 0`) and
    /// target indentation displacements `u_target` (`p`), returns the exact
    /// locally compliant reaction force `f` satisfying
    /// `f_i = k_contact[i] * (u_target[i] - (Phi_{p,k} q_k + G_res f)_i)`.
    ///
    /// # Errors
    /// Refuses negative/non-finite contact stiffnesses or singular feedback system.
    pub fn solve_compliant_contact_feedback(
        &self,
        modal_q: &[f64],
        k_contact_n_per_m: &[f64],
        u_target_m: &[f64],
        include_residual_flexibility: bool,
    ) -> Result<Vec<f64>, CraigBamptonError> {
        let p = self.port_dim;
        let k = self.retained_modes;
        if modal_q.len() != k || k_contact_n_per_m.len() != p || u_target_m.len() != p {
            return Err(CraigBamptonError::Dimension {
                what: "contact feedback vector dimension mismatch",
            });
        }
        if modal_q
            .iter()
            .chain(k_contact_n_per_m)
            .chain(u_target_m)
            .any(|x| !x.is_finite())
            || k_contact_n_per_m.iter().any(|&kc| kc < 0.0)
        {
            return Err(CraigBamptonError::Invalid {
                what: "finite inputs and nonnegative contact stiffness required",
            });
        }

        // Modal displacement at ports: y_mod = Phi_{p,k} q_k.
        let mut rhs = vec![0.0; p];
        for r in 0..p {
            let mut y_mod = 0.0;
            for j in 0..k {
                y_mod += self.phi_port[r * k + j] * modal_q[j];
            }
            rhs[r] = k_contact_n_per_m[r] * (u_target_m[r] - y_mod);
        }
        if !include_residual_flexibility {
            return Ok(rhs);
        }

        // Solve (I + diag(k_contact) * G_res) f = rhs.
        let g_res = &self.compliance_audit.residual_flexibility;
        let mut sys = vec![0.0; p * p];
        for r in 0..p {
            for c in 0..p {
                sys[r * p + c] = if r == c { 1.0 } else { 0.0 }
                    + k_contact_n_per_m[r] * g_res[r * p + c];
            }
        }
        let factor = lu(&sys, p).map_err(|_| CraigBamptonError::Factor {
            what: "singular compliant contact feedback operator",
        })?;
        factor.solve(&mut rhs);
        Ok(rhs)
    }

    /// Exact stored modal energy `0.5 * (v_k^T v_k + q_k^T Lambda_k q_k)` `[J]`.
    #[must_use]
    pub fn condensed_modal_energy_j(&self, state: &CondensedModalState) -> f64 {
        let mut e = 0.0;
        for j in 0..self.retained_modes {
            let q = state.modal_q[j];
            let v = state.modal_v[j];
            e += 0.5 * (v * v + self.retained_lambdas[j] * q * q);
        }
        e
    }

    /// Exact stored quasi-static residual flexibility energy `0.5 * f^T G_res(k) f` `[J]`.
    #[must_use]
    pub fn condensed_residual_energy_j(&self, port_force_n: &[f64]) -> f64 {
        let p = self.port_dim;
        let g_res = &self.compliance_audit.residual_flexibility;
        let mut e = 0.0;
        for r in 0..p {
            for c in 0..p {
                e += 0.5 * port_force_n[r] * g_res[r * p + c] * port_force_n[c];
            }
        }
        e
    }

    /// Advance the MacNeal condensed modal + instantaneous residual-flexibility
    /// model by one implicit midpoint step `dt_s` as the applied port force moves
    /// from `state.port_force_n` to `next_port_force_n`.
    ///
    /// Guarantees exact discrete First-Law work balance:
    /// `(Delta E_modal + Delta E_res + D_modal) == f_mid^T (y_1 - y_0)` to machine
    /// precision!
    ///
    /// # Errors
    /// Refuses invalid step size, wrong lengths, non-finite inputs, or singular
    /// midpoint operator.
    #[allow(clippy::too_many_lines)]
    pub fn step_condensed_midpoint(
        &self,
        state: &CondensedModalState,
        next_port_force_n: &[f64],
        dt_s: f64,
    ) -> Result<(CondensedModalState, ResidualPortStepReceipt), CraigBamptonError> {
        let k = self.retained_modes;
        let p = self.port_dim;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(CraigBamptonError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        if state.modal_q.len() != k
            || state.modal_v.len() != k
            || state.port_force_n.len() != p
            || next_port_force_n.len() != p
        {
            return Err(CraigBamptonError::Dimension {
                what: "condensed state or force length mismatch",
            });
        }
        if state
            .modal_q
            .iter()
            .chain(&state.modal_v)
            .chain(&state.port_force_n)
            .chain(next_port_force_n)
            .any(|x| !x.is_finite())
        {
            return Err(CraigBamptonError::NonFinite {
                what: "condensed state or force entry",
            });
        }

        let e_modal_0 = self.condensed_modal_energy_j(state);
        let e_res_0 = self.condensed_residual_energy_j(&state.port_force_n);
        let y_0 = self.port_displacement(&state.modal_q, &state.port_force_n)?;

        let f_mid: Vec<f64> = (0..p)
            .map(|i| 0.5 * (state.port_force_n[i] + next_port_force_n[i]))
            .collect();

        // Implicit midpoint for unit-mass modal system:
        // (q1 - q0)/dt = v_mid = (v0 + v1)/2
        // (v1 - v0)/dt + C_k v_mid + Lambda_k q_mid = Phi_{p,k}^T f_mid
        // Substituting q_mid = q0 + (dt/2) v_mid and v1 = 2 v_mid - v0:
        // ((2/dt) I + C_k + (dt/2) Lambda_k) v_mid = Phi_{p,k}^T f_mid + (2/dt) v0 - Lambda_k q0.
        let mut q1 = Vec::with_capacity(k);
        let mut v1 = Vec::with_capacity(k);
        let mut v_mid = vec![0.0; k];
        if k > 0 {
            let mut lhs = vec![0.0; k * k];
            let mut rhs = vec![0.0; k];
            for i in 0..k {
                let mut f_modal = 0.0;
                for col in 0..p {
                    f_modal += self.phi_port[col * k + i] * f_mid[col];
                }
                rhs[i] = f_modal + (2.0 / dt_s) * state.modal_v[i]
                    - self.retained_lambdas[i] * state.modal_q[i];
                for j in 0..k {
                    let mut val = self.c_modal[i * k + j];
                    if i == j {
                        val += 2.0 / dt_s + 0.5 * dt_s * self.retained_lambdas[i];
                    }
                    lhs[i * k + j] = val;
                }
            }
            let factor = lu(&lhs, k).map_err(|_| CraigBamptonError::Factor {
                what: "singular condensed modal midpoint operator",
            })?;
            factor.solve(&mut rhs);
            v_mid = rhs;
            for i in 0..k {
                q1.push(state.modal_q[i] + dt_s * v_mid[i]);
                v1.push(2.0 * v_mid[i] - state.modal_v[i]);
            }
        }

        let next_state = CondensedModalState {
            modal_q: q1,
            modal_v: v1,
            port_force_n: next_port_force_n.to_vec(),
        };
        let e_modal_1 = self.condensed_modal_energy_j(&next_state);
        let e_res_1 = self.condensed_residual_energy_j(&next_state.port_force_n);
        let y_1 = self.port_displacement(&next_state.modal_q, &next_state.port_force_n)?;

        // Modal dissipation: dt * v_mid^T C_k v_mid.
        let dissipation_j = if k == 0 {
            0.0
        } else {
            let cv = mat_vec(&self.c_modal, k, k, &v_mid);
            dt_s * dot(&v_mid, &cv)
        };

        let midpoint_port_velocity_mps: Vec<f64> =
            (0..p).map(|i| (y_1[i] - y_0[i]) / dt_s).collect();
        let port_work_j: f64 = (0..p).map(|i| f_mid[i] * (y_1[i] - y_0[i])).sum();
        let delta_modal_energy_j = e_modal_1 - e_modal_0;
        let delta_residual_energy_j = e_res_1 - e_res_0;
        let energy_balance_residual_j =
            (delta_modal_energy_j + delta_residual_energy_j + dissipation_j) - port_work_j;

        Ok((
            next_state,
            ResidualPortStepReceipt {
                dt_s,
                port_displacement_m: y_1,
                midpoint_port_velocity_mps,
                port_work_j,
                delta_modal_energy_j,
                delta_residual_energy_j,
                dissipation_j,
                energy_balance_residual_j,
            },
        ))
    }

    /// Exact static port compliance matrix `B_aug^T K_aug^{-1} B_aug` (`p x p`)
    /// of the Rubin-augmented dynamic reduced model `(K_aug, M_aug, C_aug, B_aug)`.
    ///
    /// # Errors
    /// Refuses if `r_aug == 0` or `K_aug` is singular.
    pub fn rubin_augmented_static_compliance(&self) -> Result<Vec<f64>, CraigBamptonError> {
        let r = self.augmented_dim();
        let p = self.port_dim;
        if r == 0 {
            return Ok(vec![0.0; p * p]);
        }
        let factor = lu(&self.aug_stiffness, r).map_err(|_| CraigBamptonError::Factor {
            what: "Rubin-augmented stiffness K_aug is singular",
        })?;
        let mut comp = vec![0.0; p * p];
        let mut rhs = vec![0.0; r];
        for col in 0..p {
            for i in 0..r {
                rhs[i] = self.aug_port_map[i * p + col];
            }
            factor.solve(&mut rhs);
            for row in 0..p {
                let mut acc = 0.0;
                for i in 0..r {
                    acc += self.aug_port_map[i * p + row] * rhs[i];
                }
                comp[row * p + col] = acc;
            }
        }
        Ok(comp)
    }

    /// Exact complex port mobility matrix `Y(omega) = i * omega * B_r^T (K_r - omega^2 M_r + i omega C_r)^{-1} B_r`
    /// (`p x p`, row-major) at `freq_hz`, either for the truncated free modes alone
    /// (`include_rubin = false`) or the Rubin-augmented reduced shell (`include_rubin = true`).
    ///
    /// # Errors
    /// Refuses negative/non-finite frequency or singular dynamic stiffness.
    pub fn port_mobility_at(
        &self,
        freq_hz: f64,
        include_rubin: bool,
    ) -> Result<Vec<C64>, CraigBamptonError> {
        if !(freq_hz.is_finite() && freq_hz >= 0.0) {
            return Err(CraigBamptonError::Invalid {
                what: "nonnegative finite frequency required",
            });
        }
        let p = self.port_dim;
        if freq_hz == 0.0 {
            return Ok(vec![C64::ZERO; p * p]);
        }
        let (r, k_mat, m_mat, c_mat, b_mat): (usize, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) =
            if include_rubin {
                (
                    self.augmented_dim(),
                    self.aug_stiffness.clone(),
                    self.aug_mass.clone(),
                    self.aug_damping.clone(),
                    self.aug_port_map.clone(),
                )
            } else {
                let k = self.retained_modes;
                let mut k_diag = vec![0.0; k * k];
                let mut m_eye = vec![0.0; k * k];
                let mut b_k = vec![0.0; k * p];
                for j in 0..k {
                    k_diag[j * k + j] = self.retained_lambdas[j];
                    m_eye[j * k + j] = 1.0;
                    for col in 0..p {
                        b_k[j * p + col] = self.phi_port[col * k + j];
                    }
                }
                (k, k_diag, m_eye, self.c_modal.clone(), b_k)
            };

        if r == 0 {
            return Ok(vec![C64::ZERO; p * p]);
        }

        let omega = TAU * freq_hz;
        let omega2 = omega * omega;
        let dim2 = 2 * r;
        let mut sys = vec![0.0; dim2 * dim2];
        for i in 0..r {
            for j in 0..r {
                let a = k_mat[i * r + j] - omega2 * m_mat[i * r + j];
                let b = omega * c_mat[i * r + j];
                sys[i * dim2 + j] = a;
                sys[i * dim2 + (r + j)] = -b;
                sys[(r + i) * dim2 + j] = b;
                sys[(r + i) * dim2 + (r + j)] = a;
            }
        }
        let factor = lu(&sys, dim2).map_err(|_| CraigBamptonError::Factor {
            what: "dynamic stiffness matrix is singular at probe frequency",
        })?;
        let mut mob = vec![C64::ZERO; p * p];
        let mut rhs = vec![0.0; dim2];
        for col in 0..p {
            rhs.fill(0.0);
            for i in 0..r {
                rhs[i] = b_mat[i * p + col];
            }
            factor.solve(&mut rhs);
            for row in 0..p {
                let mut re = 0.0;
                let mut im = 0.0;
                for i in 0..r {
                    let bi = b_mat[i * p + row];
                    re += bi * rhs[i];
                    im += bi * rhs[r + i];
                }
                if !re.is_finite() || !im.is_finite() {
                    return Err(CraigBamptonError::NonFinite {
                        what: "port mobility entry",
                    });
                }
                mob[row * p + col] = C64::new(-omega * im, omega * re);
            }
        }
        Ok(mob)
    }

    /// Lower the Rubin-augmented reduced shell `(K_aug, M_aug, C_aug, B_aug)`
    /// into a structurally passive [`SparsePortHamiltonian`] (`state_dim = 2 * r_aug`,
    /// `port_dim = p`) with exact symplectic scaling.
    ///
    /// # Errors
    /// Refuses if `r_aug == 0`, mass inversion fails, or PHS validation fails.
    pub fn to_rubin_sparse_phs(&self) -> Result<SparsePortHamiltonian, CraigBamptonError> {
        let r = self.augmented_dim();
        let p = self.port_dim;
        if r == 0 {
            return Err(CraigBamptonError::Invalid {
                what: "cannot build PHS with zero augmented coordinates",
            });
        }
        let n2 = 2 * r;
        let m_inv = invert_spd(&self.aug_mass, r)?;

        let mut j_coo = Coo::new(n2, n2);
        let mut r_coo = Coo::new(n2, n2);
        let mut q_coo = Coo::new(n2, n2);
        let mut g_coo = Coo::new(n2, p);

        for i in 0..r {
            j_coo.push(i, r + i, 1.0);
            j_coo.push(r + i, i, -1.0);
        }
        for i in 0..r {
            let si = self.aug_symplectic_scale[i];
            for j in 0..r {
                let sj = self.aug_symplectic_scale[j];
                let kh = self.aug_stiffness[i * r + j] / (si * sj);
                if kh != 0.0 {
                    q_coo.push(i, j, kh);
                }
                let mih = m_inv[i * r + j] * (si * sj);
                if mih != 0.0 {
                    q_coo.push(r + i, r + j, mih);
                }
                let ch = self.aug_damping[i * r + j] / (si * sj);
                if ch != 0.0 {
                    r_coo.push(r + i, r + j, ch);
                }
            }
            for col in 0..p {
                let gval = self.aug_port_map[i * p + col] / si;
                if gval != 0.0 {
                    g_coo.push(r + i, col, gval);
                }
            }
        }

        Ok(SparsePortHamiltonian::new(
            j_coo.assemble(),
            r_coo.assemble(),
            q_coo.assemble(),
            g_coo.assemble(),
        )?)
    }

    /// Advance the Rubin-augmented [`SparsePortHamiltonian`] by one exact
    /// implicit midpoint step `dt_s` under port force `port_force_n` (`p`),
    /// returning the updated canonical PHS state and exact Hamiltonian/work audit.
    ///
    /// # Errors
    /// Refuses wrong state/force dimensions, non-positive `dt_s`, or failed PHS solve.
    pub fn step_phs_midpoint(
        &self,
        phs: &SparsePortHamiltonian,
        x_hat: &[f64],
        port_force_n: &[f64],
        dt_s: f64,
    ) -> Result<(Vec<f64>, ResidualPortStepReceipt), CraigBamptonError> {
        let r = self.augmented_dim();
        let n2 = 2 * r;
        let p = self.port_dim;
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(CraigBamptonError::Invalid {
                what: "positive finite dt_s required",
            });
        }
        if x_hat.len() != n2 || port_force_n.len() != p {
            return Err(CraigBamptonError::Dimension {
                what: "PHS state or port_force_n dimension mismatch",
            });
        }
        if x_hat.iter().chain(port_force_n).any(|x| !x.is_finite()) {
            return Err(CraigBamptonError::NonFinite {
                what: "PHS state or port_force_n",
            });
        }

        // Assemble dense midpoint operator A = I - (dt/2) (J - R) Q via PHS action on basis vectors.
        let mut a_dense = vec![0.0; n2 * n2];
        let mut col_in = vec![0.0; n2];
        let mut col_out = vec![0.0; n2];
        for col in 0..n2 {
            col_in.fill(0.0);
            col_in[col] = 1.0;
            phs.apply_midpoint_operator(dt_s, &col_in, &mut col_out, || false)?;
            for row in 0..n2 {
                a_dense[row * n2 + col] = col_out[row];
            }
        }
        let mut rhs = vec![0.0; n2];
        phs.midpoint_rhs(x_hat, dt_s, port_force_n, &mut rhs)?;
        let factor = lu(&a_dense, n2).map_err(|_| CraigBamptonError::Factor {
            what: "singular PHS midpoint operator",
        })?;
        factor.solve(&mut rhs);
        let x_next: Vec<f64> = (0..n2).map(|i| x_hat[i] + rhs[i]).collect();

        // Exact polarized Hamiltonian delta, midpoint effort, port velocity, and dissipation.
        let delta_h = phs.delta_hamiltonian_polarized(x_hat, &x_next)?;
        let x_mid: Vec<f64> = (0..n2).map(|i| 0.5 * (x_hat[i] + x_next[i])).collect();
        let mut effort_mid = vec![0.0; n2];
        phs.effort_into(&x_mid, &mut effort_mid)?;
        let mut y_vel_mid = vec![0.0; p];
        phs.output_from_effort_into(&effort_mid, &mut y_vel_mid)?;
        let diss_rate = phs.dissipation_rate(&effort_mid)?;
        let dissipation_j = dt_s * diss_rate;
        let port_work_j = dt_s * dot(port_force_n, &y_vel_mid);

        // Decode physical port displacements y_p = B_aug^T (S^{-1} x_q_next).
        let mut port_disp = vec![0.0; p];
        for row in 0..p {
            let mut acc = 0.0;
            for j in 0..r {
                let q_j = x_next[j] / self.aug_symplectic_scale[j];
                acc += self.aug_port_map[j * p + row] * q_j;
            }
            port_disp[row] = acc;
        }

        // Split energy change into retained free-mode vs Rubin residual coordinates
        // (exact because the augmented basis is M- and K-orthogonal between Phi_k and Phi_rubin).
        let k = self.retained_modes;
        let mut e0_mod = 0.0;
        let mut e1_mod = 0.0;
        let mut e0_all = phs.hamiltonian(x_hat)?;
        let mut e1_all = phs.hamiltonian(&x_next)?;
        if !e0_all.is_finite() || !e1_all.is_finite() {
            e0_all = 0.0;
            e1_all = 0.0;
        }
        let mut eff0 = vec![0.0; n2];
        let mut eff1 = vec![0.0; n2];
        phs.effort_into(x_hat, &mut eff0)?;
        phs.effort_into(&x_next, &mut eff1)?;
        for j in 0..k {
            e0_mod += 0.5 * (x_hat[j] * eff0[j] + x_hat[r + j] * eff0[r + j]);
            e1_mod += 0.5 * (x_next[j] * eff1[j] + x_next[r + j] * eff1[r + j]);
        }
        let delta_modal_energy_j = e1_mod - e0_mod;
        let delta_residual_energy_j = (e1_all - e0_all) - delta_modal_energy_j;
        let energy_balance_residual_j = (delta_h + dissipation_j) - port_work_j;

        Ok((
            x_next,
            ResidualPortStepReceipt {
                dt_s,
                port_displacement_m: port_disp,
                midpoint_port_velocity_mps: y_vel_mid,
                port_work_j,
                delta_modal_energy_j,
                delta_residual_energy_j,
                dissipation_j,
                energy_balance_residual_j,
            },
        ))
    }
}

fn frobenius_norm(mat: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &v in mat {
        sum += v * v;
    }
    sum.sqrt()
}
