//! Complex-symmetric indefinite time-harmonic Maxwell solver and gradient-deflated
//! empty-PEC cavity eigensolver on `fs-sparse` and `fs-solver`.
//!
//! Solves the 3D time-harmonic vector curl-curl equation
//! `curl(mu_r^-1 curl E) - k_0^2 eps_r_tilde(x) E = -j omega mu_0 J_port`
//! by factoring the interleaved `2N x 2N` real-symmetric indefinite operator
//! via `fs_sparse::direct::SymbolicLdlt` (AMD + 1x1/2x2 pivoting) and refining
//! through `fs_solver::RealEquivalentComplexOp` + `FgmresState::run_cancellable`.

#![forbid(unsafe_code)]

use core::f64::consts::PI;

use fs_exec::Cx;
use fs_math::{c64::C64, det};
use fs_solver::{
    CsrOp, FgmresState, FlexiblePreconditioner, RealEquivalentComplexOp, SolverRunProgress,
};
use fs_sparse::{
    Coo, Csr,
    direct::{DirectLimits, DirectOrdering, LdltError, LdltFactor, LdltOptions, SymbolicLdlt},
    ops,
};

use super::mesh::{
    CavityError, CavityMesh3d, CellDielectric, MICROWAVE_2450_MHZ_HZ, MU_0_H_PER_M,
    SPEED_OF_LIGHT_M_PER_S,
};

/// Solver configuration for 3D time-harmonic waveguide-fed cavity Maxwell solves.
#[derive(Debug, Clone, Copy)]
pub struct CavitySolveConfig {
    /// Operating electromagnetic frequency [Hz] (e.g. `2.45e9`).
    pub frequency_hz: f64,
    /// Relative Euclidean residual target for outer FGMRES refinement.
    pub krylov_tol: f64,
    /// FGMRES restart subspace dimension.
    pub krylov_restart: usize,
    /// Maximum number of FGMRES restart cycles.
    pub krylov_max_cycles: usize,
    /// Maximum sparse LDLT numeric factor + scratch payload [bytes] (RULE 1.1).
    pub max_factor_bytes: usize,
    /// Duff-Reid relative threshold pivoting parameter `u in (0, 0.5]`.
    pub pivot_threshold: f64,
    /// Explicit work/front admission limits for `fs_sparse::direct`.
    pub direct_limits: DirectLimits,
}

impl Default for CavitySolveConfig {
    fn default() -> Self {
        Self::at_frequency(MICROWAVE_2450_MHZ_HZ)
    }
}

impl CavitySolveConfig {
    /// Standard deterministic solver configuration at `frequency_hz` [Hz].
    #[must_use]
    pub const fn at_frequency(frequency_hz: f64) -> Self {
        Self {
            frequency_hz,
            krylov_tol: 1e-11,
            krylov_restart: 16,
            krylov_max_cycles: 8,
            max_factor_bytes: 256 * 1024 * 1024,
            pivot_threshold: 0.01,
            direct_limits: DirectLimits {
                max_symbolic_entries: 4_000_000,
                max_analysis_work: 400_000_000,
                max_numeric_work: 200_000_000_000,
                max_front_dim: 2_048,
            },
        }
    }

    fn validate(&self) -> Result<(), CavityError> {
        if !(self.frequency_hz.is_finite() && self.frequency_hz > 0.0) {
            return Err(CavityError::InvalidFrequency(self.frequency_hz));
        }
        if !(self.krylov_tol.is_finite() && self.krylov_tol > 0.0) {
            return Err(CavityError::InvalidGeometry(
                "krylov_tol must be finite and positive",
            ));
        }
        if self.krylov_restart == 0 || self.krylov_max_cycles == 0 {
            return Err(CavityError::InvalidGeometry(
                "krylov_restart and krylov_max_cycles must be >= 1",
            ));
        }
        if !(self.pivot_threshold.is_finite()
            && self.pivot_threshold > 0.0
            && self.pivot_threshold <= 0.5)
        {
            return Err(CavityError::InvalidGeometry(
                "pivot_threshold must be finite and in (0, 0.5]",
            ));
        }
        if self.max_factor_bytes == 0 {
            return Err(CavityError::InvalidGeometry(
                "max_factor_bytes must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Complete complex E-field, volumetric dissipation, and Poynting energy audit
/// from one 3D time-harmonic cavity solve.
#[derive(Debug, Clone)]
pub struct CavityFieldSolution {
    /// Operating frequency [Hz].
    pub frequency_hz: f64,
    /// TE10 waveguide propagation constant `beta_10` [rad/m].
    pub beta_10_rad_per_m: f64,
    /// Real part of the solved H(curl) 1-form DOF vector `Re(E_h)`.
    pub e_re: Vec<f64>,
    /// Imaginary part of the solved H(curl) 1-form DOF vector `Im(E_h)`.
    pub e_im: Vec<f64>,
    /// Cell-integrated absorbed electromagnetic power `P_e` [W] per cell.
    pub cell_power_w: Vec<f64>,
    /// Cell-averaged volumetric power density `q'''_e = P_e / V_e` [W/m^3].
    pub cell_power_density_w_m3: Vec<f64>,
    /// Incident waveguide power `P_inc` [W].
    pub p_inc_w: f64,
    /// Total volumetric dielectric dissipation `sum_e P_e` [W].
    pub p_abs_w: f64,
    /// Reflected port power `P_ref` [W].
    pub p_ref_w: f64,
    /// Net Poynting power entering the cavity through the feed port `P_inc - P_ref` [W].
    pub p_net_port_w: f64,
    /// Relative Poynting energy-balance defect `|P_net_port - P_abs| / P_inc`.
    pub poynting_defect: f64,
    /// Complex fundamental TE10 reflection coefficient `S_11`.
    pub s11: C64,
    /// Outer FGMRES iteration count.
    pub krylov_iters: usize,
    /// Final true Euclidean relative residual `||b - A x||_2 / ||b||_2`.
    pub krylov_rel_residual: f64,
    /// Stored nonzeros in the sparse LDLT L-factor of the interleaved `2N x 2N` matrix.
    pub ldlt_nnz_l: usize,
    /// Peak numeric payload bytes reported by `fs_sparse::direct`.
    pub peak_factor_bytes: usize,
    /// Number of symmetric 2x2 pivots taken by LDLT.
    pub pivots_2x2: usize,
}

struct InterleavedLdltPrecond<'a> {
    factor: &'a LdltFactor,
    n: usize,
}

impl FlexiblePreconditioner for InterleavedLdltPrecond<'_> {
    fn apply(&self, _logical_iteration: usize, residual: &[f64], output: &mut [f64]) {
        let mut rhs_interleaved = vec![0.0_f64; 2 * self.n];
        let (r_re, r_im) = residual.split_at(self.n);
        for ((&re, &im), chunk) in r_re
            .iter()
            .zip(r_im)
            .zip(rhs_interleaved.chunks_exact_mut(2))
        {
            chunk[0] = re;
            // Second block row was negated to make K_sym strictly symmetric.
            chunk[1] = -im;
        }
        let sol = self.factor.solve(&rhs_interleaved);
        let (o_re, o_im) = output.split_at_mut(self.n);
        for ((dst_re, dst_im), chunk) in o_re
            .iter_mut()
            .zip(o_im.iter_mut())
            .zip(sol.chunks_exact(2))
        {
            *dst_re = chunk[0];
            *dst_im = chunk[1];
        }
    }
}

struct FactoredCavitySystem {
    omega: f64,
    eps_im: Vec<f64>,
    port_asm: super::mesh::PortAssembly,
    a_re: Csr,
    a_im: Csr,
    factor: LdltFactor,
}

fn assemble_and_factor_cavity_system(
    mesh: &CavityMesh3d,
    cells: &[CellDielectric],
    config: &CavitySolveConfig,
    cx: &Cx<'_>,
) -> Result<FactoredCavitySystem, CavityError> {
    let omega = 2.0 * PI * config.frequency_hz;
    let k0 = omega / SPEED_OF_LIGHT_M_PER_S;
    let k0_sq = k0 * k0;

    let mu_r: Vec<f64> = cells.iter().map(|c| c.mu_r).collect();
    let eps_re: Vec<f64> = cells.iter().map(|c| c.eps_prime).collect();
    let eps_im: Vec<f64> = cells
        .iter()
        .map(|c| c.effective_loss_factor(omega))
        .collect();

    let port_asm = mesh.assemble_port_impedance(config.frequency_hz)?;
    cx.checkpoint().map_err(|_| CavityError::Cancelled)?;

    let k_curl = mesh.assemble_curl_curl(&mu_r);
    let m_re = mesh.assemble_mass(&eps_re);
    let m_im = mesh.assemble_mass(&eps_im);
    cx.checkpoint().map_err(|_| CavityError::Cancelled)?;

    let a_re = csr_linear_comb(&k_curl, 1.0, &m_re, -k0_sq);
    let a_im = csr_linear_comb(&m_im, k0_sq, &port_asm.b_port, port_asm.beta_10);
    let k_sym = build_interleaved_symmetric(&a_re, &a_im);

    let cancelled = || cx.is_cancel_requested();
    let sym = SymbolicLdlt::analyze_bounded(
        &k_sym,
        DirectOrdering::Amd,
        &config.direct_limits,
        &cancelled,
    )
    .map_err(map_ldlt_error)?;

    let ldlt_opts = LdltOptions {
        pivot_threshold: config.pivot_threshold,
        allow_2x2: true,
        max_factor_bytes: Some(config.max_factor_bytes),
        ..LdltOptions::default()
    };
    let factor = sym
        .factor_bounded(&k_sym, &ldlt_opts, &config.direct_limits, &cancelled)
        .map_err(map_ldlt_error)?;

    Ok(FactoredCavitySystem {
        omega,
        eps_im,
        port_asm,
        a_re,
        a_im,
        factor,
    })
}

/// Solve the 3D time-harmonic vector curl-curl Maxwell boundary value problem on
/// `mesh` with per-cell dielectric material properties `cells`.
pub fn solve_time_harmonic_cavity(
    mesh: &CavityMesh3d,
    cells: &[CellDielectric],
    config: &CavitySolveConfig,
    cx: &Cx<'_>,
) -> Result<CavityFieldSolution, CavityError> {
    cx.checkpoint().map_err(|_| CavityError::Cancelled)?;
    config.validate()?;
    if cells.len() != mesh.cell_count() {
        return Err(CavityError::InvalidGeometry(
            "cell material slice length does not match mesh cell_count",
        ));
    }
    for (idx, mat) in cells.iter().enumerate() {
        mat.validate(idx)?;
    }

    let sys = assemble_and_factor_cavity_system(mesh, cells, config, cx)?;
    let n = mesh.n_free_hcurl();
    let mut rhs = vec![0.0_f64; 2 * n];
    for (dst, &f_val) in rhs[n..].iter_mut().zip(&sys.port_asm.f_inc) {
        *dst = 2.0 * sys.port_asm.beta_10 * f_val;
    }

    let a_re_op = CsrOp::symmetric(sys.a_re);
    let a_im_op = CsrOp::symmetric(sys.a_im);
    let complex_op = RealEquivalentComplexOp::new(&a_re_op, &a_im_op)
        .map_err(|e| CavityError::DirectFactorization(e.to_string()))?;
    let precond = InterleavedLdltPrecond {
        factor: &sys.factor,
        n,
    };

    let mut fgmres = FgmresState::new(&rhs, config.krylov_restart);
    let run = fgmres.run_cancellable(
        &complex_op,
        &precond,
        &rhs,
        config.krylov_tol,
        config.krylov_max_cycles,
        cx,
    );
    match run.progress {
        SolverRunProgress::Paused => return Err(CavityError::Cancelled),
        SolverRunProgress::Complete => {}
        other => {
            return Err(CavityError::KrylovFailed {
                iters: run.report.iters,
                rel_residual: run.report.rel_residual,
                reason: format!("FGMRES interrupted with progress {other:?}"),
            });
        }
    }
    if !run.report.converged {
        return Err(CavityError::KrylovFailed {
            iters: run.report.iters,
            rel_residual: run.report.rel_residual,
            reason: format!("{:?}", run.report.diagnosis),
        });
    }

    let e_re = fgmres.x[..n].to_vec();
    let e_im = fgmres.x[n..].to_vec();
    let (cell_power_w, cell_power_density_w_m3) =
        mesh.cell_absorbed_powers(&e_re, &e_im, &sys.eps_im, sys.omega);
    let p_abs_w: f64 = cell_power_w.iter().copied().sum();

    let (p_inc_w, p_ref_w, s11) =
        compute_port_poynting_and_s11(&sys.port_asm, &e_re, &e_im, sys.omega);
    let p_net_port_w = p_inc_w - p_ref_w;
    let poynting_defect = (p_net_port_w - p_abs_w).abs() / p_inc_w.max(1e-30);
    let stats = sys.factor.stats();

    Ok(CavityFieldSolution {
        frequency_hz: config.frequency_hz,
        beta_10_rad_per_m: sys.port_asm.beta_10,
        e_re,
        e_im,
        cell_power_w,
        cell_power_density_w_m3,
        p_inc_w,
        p_abs_w,
        p_ref_w,
        p_net_port_w,
        poynting_defect,
        s11,
        krylov_iters: run.report.iters,
        krylov_rel_residual: run.report.rel_residual,
        ldlt_nnz_l: stats.nnz_l,
        peak_factor_bytes: stats.peak_factor_bytes,
        pivots_2x2: stats.pivots_2x2,
    })
}

fn compute_port_poynting_and_s11(
    port_asm: &super::mesh::PortAssembly,
    e_re: &[f64],
    e_im: &[f64],
    omega: f64,
) -> (f64, f64, C64) {
    let n = e_re.len();
    let port_factor = port_asm.beta_10 / (2.0 * omega * MU_0_H_PER_M);
    let p_inc_w = port_factor * port_asm.e_inc_b_norm_sq;

    let diff_re: Vec<f64> = e_re
        .iter()
        .zip(&port_asm.e_inc)
        .map(|(&e, &inc)| e - inc)
        .collect();
    let mut b_diff_re = vec![0.0_f64; n];
    let mut b_diff_im = vec![0.0_f64; n];
    port_asm.b_port.spmv(&diff_re, &mut b_diff_re);
    port_asm.b_port.spmv(e_im, &mut b_diff_im);
    let ref_norm_sq = fs_solver::dot(&diff_re, &b_diff_re) + fs_solver::dot(e_im, &b_diff_im);
    let p_ref_w = port_factor * ref_norm_sq;

    let s11_re = fs_solver::dot(&port_asm.f_inc, &diff_re) / port_asm.e_inc_b_norm_sq;
    let s11_im = fs_solver::dot(&port_asm.f_inc, e_im) / port_asm.e_inc_b_norm_sq;
    (p_inc_w, p_ref_w, C64::new(s11_re, s11_im))
}

/// Configuration for empty PEC cavity modal resonance certification (`G1`).
#[derive(Debug, Clone, Copy)]
pub struct CavityEigenConfig {
    /// Number of lowest physical nonzero cavity eigenmodes to extract.
    pub num_modes: usize,
    /// Subspace iteration dimension (automatically raised if smaller than `num_modes + 8`).
    pub subspace_dim: usize,
    /// Maximum subspace iteration sweeps.
    pub max_iters: usize,
    /// Relative Ritz residual convergence tolerance.
    pub ritz_tol: f64,
    /// Sparse LDLT payload cap [bytes].
    pub max_factor_bytes: usize,
    /// Explicit resource admission limits for `fs_sparse::direct`.
    pub direct_limits: DirectLimits,
}

impl Default for CavityEigenConfig {
    fn default() -> Self {
        Self::lowest_modes(6)
    }
}

impl CavityEigenConfig {
    /// Deterministic configuration extracting the lowest `num_modes` physical cavity modes.
    #[must_use]
    pub const fn lowest_modes(num_modes: usize) -> Self {
        Self {
            num_modes,
            subspace_dim: 24,
            max_iters: 24,
            ritz_tol: 1e-10,
            max_factor_bytes: 256 * 1024 * 1024,
            direct_limits: DirectLimits {
                max_symbolic_entries: 4_000_000,
                max_analysis_work: 400_000_000,
                max_numeric_work: 200_000_000_000,
                max_front_dim: 2_048,
            },
        }
    }
}

/// Analytical rectangular PEC cavity eigenmode descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnalyticalCavityMode {
    /// Integer mode index along X.
    pub m: usize,
    /// Integer mode index along Y.
    pub n: usize,
    /// Integer mode index along Z.
    pub p: usize,
    /// Mode polarization label (`"TE"` or `"TM"`).
    pub polarization: &'static str,
    /// Exact analytical resonant frequency [Hz].
    pub frequency_hz: f64,
}

/// Computed physical eigenmode spectrum of an empty PEC cavity.
#[derive(Debug, Clone)]
pub struct CavityEigenSpectrum {
    /// Sorted lowest physical resonant frequencies [Hz] (curl-free nullspace deflated).
    pub frequencies_hz: Vec<f64>,
    /// Corresponding generalized eigenvalues `k_0^2 = (2 pi f / c_0)^2` [1/m^2].
    pub eigenvalues_k0_sq: Vec<f64>,
    /// Relative residual `||K q - lambda M q||_2 / (lambda ||M q||_2)` for each mode.
    pub mode_residuals: Vec<f64>,
    /// Exact discrete de Rham curl-grad annihilation defect `||K G phi|| / ||G phi||`.
    pub curl_grad_defect: f64,
    /// Dimension of the deflated discrete curl-free gradient nullspace (`dim H^1_0`).
    pub deflated_gradient_dim: usize,
    /// Count of spurious near-zero modes below `0.25 * f_fundamental` (must be `0`).
    pub spurious_zero_mode_count: usize,
    /// Subspace iteration sweeps executed.
    pub subspace_iters: usize,
}

/// Compute the analytical sorted TE/TM resonant modes of an empty rectangular
/// PEC cavity of dimensions `(lx_m, ly_m, lz_m)`.
#[must_use]
pub fn analytical_pec_box_modes(
    lx_m: f64,
    ly_m: f64,
    lz_m: f64,
    count: usize,
) -> Vec<AnalyticalCavityMode> {
    if count == 0
        || !(lx_m.is_finite()
            && lx_m > 0.0
            && ly_m.is_finite()
            && ly_m > 0.0
            && lz_m.is_finite()
            && lz_m > 0.0)
    {
        return Vec::new();
    }
    let mut modes = Vec::new();
    let max_idx = 6usize;
    for m in 0..=max_idx {
        for n in 0..=max_idx {
            for p in 0..=max_idx {
                let term = (m as f64 / lx_m) * (m as f64 / lx_m)
                    + (n as f64 / ly_m) * (n as f64 / ly_m)
                    + (p as f64 / lz_m) * (p as f64 / lz_m);
                let freq = 0.5 * SPEED_OF_LIGHT_M_PER_S * det::sqrt(term);
                // TE_{mnp}: m >= 0, n >= 0, p >= 1, m + n >= 1.
                if p >= 1 && (m + n) >= 1 {
                    modes.push(AnalyticalCavityMode {
                        m,
                        n,
                        p,
                        polarization: "TE",
                        frequency_hz: freq,
                    });
                }
                // TM_{mnp}: m >= 1, n >= 1, p >= 0.
                if m >= 1 && n >= 1 {
                    modes.push(AnalyticalCavityMode {
                        m,
                        n,
                        p,
                        polarization: "TM",
                        frequency_hz: freq,
                    });
                }
            }
        }
    }
    modes.sort_by(|a, b| {
        a.frequency_hz
            .total_cmp(&b.frequency_hz)
            .then(a.polarization.cmp(b.polarization))
            .then((a.m, a.n, a.p).cmp(&(b.m, b.n, b.p)))
    });
    modes.truncate(count);
    modes
}

struct EigenOperators {
    k_curl: Csr,
    m_mat: Csr,
    grad: Csr,
    grad_t: Csr,
    lap_factor: Option<LdltFactor>,
    k_sigma_factor: LdltFactor,
    curl_grad_defect: f64,
}

fn prepare_eigen_operators(
    mesh: &CavityMesh3d,
    config: &CavityEigenConfig,
    cx: &Cx<'_>,
) -> Result<EigenOperators, CavityError> {
    let ones = vec![1.0_f64; mesh.cell_count()];
    let k_curl = mesh.assemble_curl_curl(&ones);
    let m_mat = mesh.assemble_mass(&ones);
    let grad = mesh.assemble_gradient();
    let grad_t = ops::transpose(&grad);
    let curl_grad_defect = mesh.check_discrete_derham_annihilation();
    cx.checkpoint().map_err(|_| CavityError::Cancelled)?;

    let cancelled = || cx.is_cancel_requested();
    // Both G^T M G and K_curl + sigma*M (sigma >= 1) are strictly SPD on the free
    // Dirichlet/PEC subspace, so 1x1 LDL^T pivoting is exact and avoids unnecessary
    // 2x2 Bunch-Kaufman pivot-scan work accounting.
    let ldlt_opts = LdltOptions {
        pivot_threshold: 0.01,
        allow_2x2: false,
        max_factor_bytes: Some(config.max_factor_bytes),
        ..LdltOptions::default()
    };

    let lap_factor = if mesh.n_free_h1() > 0 {
        let mg = ops::spgemm(&m_mat, &grad);
        let gtm_g = ops::symmetrize(&ops::spgemm(&grad_t, &mg));
        let sym_g = SymbolicLdlt::analyze_bounded(
            &gtm_g,
            DirectOrdering::Amd,
            &config.direct_limits,
            &cancelled,
        )
        .map_err(map_ldlt_error)?;
        Some(
            sym_g
                .factor_bounded(&gtm_g, &ldlt_opts, &config.direct_limits, &cancelled)
                .map_err(map_ldlt_error)?,
        )
    } else {
        None
    };

    let bx = mesh.box_spec();
    let l_max = bx.lx_m.max(bx.ly_m).max(bx.lz_m);
    let sigma = (0.25 * (PI / l_max) * (PI / l_max)).max(1.0);
    let k_sigma = csr_linear_comb(&k_curl, 1.0, &m_mat, sigma);
    let sym_k = SymbolicLdlt::analyze_bounded(
        &k_sigma,
        DirectOrdering::Amd,
        &config.direct_limits,
        &cancelled,
    )
    .map_err(map_ldlt_error)?;
    let k_sigma_factor = sym_k
        .factor_bounded(&k_sigma, &ldlt_opts, &config.direct_limits, &cancelled)
        .map_err(map_ldlt_error)?;

    Ok(EigenOperators {
        k_curl,
        m_mat,
        grad,
        grad_t,
        lap_factor,
        k_sigma_factor,
        curl_grad_defect,
    })
}

fn run_subspace_sweep(
    basis: &[Vec<f64>],
    ops_eig: &EigenOperators,
    num_modes: usize,
) -> Result<(Vec<Vec<f64>>, Vec<f64>, Vec<f64>), CavityError> {
    let q_dim = basis.len();
    let n = ops_eig.m_mat.nrows();
    let mut next_basis = Vec::with_capacity(q_dim);
    for v in basis {
        let mut mv = vec![0.0_f64; n];
        ops_eig.m_mat.spmv(v, &mut mv);
        let mut w = ops_eig.k_sigma_factor.solve(&mv);
        project_div_free(
            &mut w,
            &ops_eig.m_mat,
            &ops_eig.grad,
            &ops_eig.grad_t,
            ops_eig.lap_factor.as_ref(),
        );
        next_basis.push(w);
    }
    m_orthonormalize(&mut next_basis, &ops_eig.m_mat)?;

    let h_rayleigh = build_rayleigh_matrix(&next_basis, &ops_eig.k_curl);
    let (evals, evecs) = jacobi_symmetric_eigen(&h_rayleigh, q_dim)?;
    let rotated = rotate_basis(&next_basis, &evecs, q_dim);

    let mut residuals = Vec::with_capacity(num_modes);
    for (vec, &lam) in rotated.iter().zip(&evals).take(num_modes) {
        residuals.push(ritz_mode_residual(
            vec,
            lam,
            &ops_eig.k_curl,
            &ops_eig.m_mat,
        ));
    }
    Ok((rotated, evals, residuals))
}

/// Compute the lowest physical resonant frequencies of an empty all-PEC cavity
/// via exact discrete gradient deflation + M-orthogonal shift-and-invert subspace
/// iteration.
pub fn compute_empty_pec_eigenmodes(
    mesh: &CavityMesh3d,
    config: &CavityEigenConfig,
    cx: &Cx<'_>,
) -> Result<CavityEigenSpectrum, CavityError> {
    cx.checkpoint().map_err(|_| CavityError::Cancelled)?;
    if mesh.port().is_some() {
        return Err(CavityError::EigenSolverFailed(
            "empty PEC eigenmode certification requires a closed all-PEC mesh",
        ));
    }
    if config.num_modes == 0 {
        return Err(CavityError::EigenSolverFailed("num_modes must be >= 1"));
    }
    if config.max_iters == 0 {
        return Err(CavityError::EigenSolverFailed("max_iters must be >= 1"));
    }
    if !(config.ritz_tol.is_finite() && config.ritz_tol > 0.0) {
        return Err(CavityError::EigenSolverFailed(
            "ritz_tol must be finite and positive",
        ));
    }
    let n_phys = mesh.n_free_hcurl().saturating_sub(mesh.n_free_h1());
    if config.num_modes > n_phys {
        return Err(CavityError::EigenSolverFailed(
            "requested mode count exceeds divergence-free H(curl) subspace dimension",
        ));
    }

    let ops_eig = prepare_eigen_operators(mesh, config, cx)?;
    let q_dim = config.subspace_dim.max(config.num_modes + 8).min(n_phys);
    let mut basis = initial_div_free_basis(
        mesh.n_free_hcurl(),
        q_dim,
        &ops_eig.m_mat,
        &ops_eig.grad,
        &ops_eig.grad_t,
        ops_eig.lap_factor.as_ref(),
    )?;

    let mut ritz_vals = vec![0.0_f64; q_dim];
    let mut mode_residuals = vec![1.0_f64; config.num_modes];
    let mut iters_done = 0usize;

    for iter in 0..config.max_iters {
        cx.checkpoint().map_err(|_| CavityError::Cancelled)?;
        iters_done = iter + 1;
        let (next_basis, evals, residuals) =
            run_subspace_sweep(&basis, &ops_eig, config.num_modes)?;
        basis = next_basis;
        ritz_vals = evals;
        mode_residuals = residuals;
        let max_res = mode_residuals.iter().copied().fold(0.0_f64, f64::max);
        if max_res <= config.ritz_tol {
            break;
        }
    }

    let bx = mesh.box_spec();
    let eigenvalues_k0_sq: Vec<f64> = ritz_vals[..config.num_modes].to_vec();
    let frequencies_hz: Vec<f64> = eigenvalues_k0_sq
        .iter()
        .map(|&lam| {
            if lam > 0.0 {
                (SPEED_OF_LIGHT_M_PER_S / (2.0 * PI)) * det::sqrt(lam)
            } else {
                0.0
            }
        })
        .collect();
    let analytical = analytical_pec_box_modes(bx.lx_m, bx.ly_m, bx.lz_m, 1);
    let f_fund_floor = analytical
        .first()
        .map_or(0.0, |mode| 0.25 * mode.frequency_hz);
    let spurious_zero_mode_count = frequencies_hz.iter().filter(|&&f| f < f_fund_floor).count();

    Ok(CavityEigenSpectrum {
        frequencies_hz,
        eigenvalues_k0_sq,
        mode_residuals,
        curl_grad_defect: ops_eig.curl_grad_defect,
        deflated_gradient_dim: mesh.n_free_h1(),
        spurious_zero_mode_count,
        subspace_iters: iters_done,
    })
}

fn project_div_free(
    v: &mut [f64],
    m_mat: &Csr,
    grad: &Csr,
    grad_t: &Csr,
    lap_factor: Option<&LdltFactor>,
) {
    let Some(factor) = lap_factor else { return };
    let n = v.len();
    let mut mv = vec![0.0_f64; n];
    m_mat.spmv(v, &mut mv);
    let mut rhs = vec![0.0_f64; grad_t.nrows()];
    grad_t.spmv(&mv, &mut rhs);
    let phi = factor.solve(&rhs);
    let mut g_phi = vec![0.0_f64; n];
    grad.spmv(&phi, &mut g_phi);
    for (vi, &gi) in v.iter_mut().zip(&g_phi) {
        *vi -= gi;
    }
}

fn initial_div_free_basis(
    n: usize,
    q_dim: usize,
    m_mat: &Csr,
    grad: &Csr,
    grad_t: &Csr,
    lap_factor: Option<&LdltFactor>,
) -> Result<Vec<Vec<f64>>, CavityError> {
    let mut basis = Vec::with_capacity(q_dim);
    let nf = n as f64;
    for j in 0..q_dim {
        let freq_a = (j as f64 + 1.0) * 1.137;
        let freq_b = (j as f64 + 1.5) * 2.719;
        let mut v: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 + 0.5) / nf;
                det::sin(PI * freq_a * t + 0.37 * (j as f64))
                    + 0.45 * det::cos(PI * freq_b * t + 0.19 * (i as f64))
            })
            .collect();
        project_div_free(&mut v, m_mat, grad, grad_t, lap_factor);
        basis.push(v);
    }
    m_orthonormalize(&mut basis, m_mat)?;
    Ok(basis)
}

fn m_orthonormalize(basis: &mut [Vec<f64>], m_mat: &Csr) -> Result<(), CavityError> {
    let n = m_mat.nrows();
    let mut m_prev: Vec<Vec<f64>> = Vec::with_capacity(basis.len());
    for idx in 0..basis.len() {
        let (prev_basis, rest) = basis.split_at_mut(idx);
        let cur = &mut rest[0];
        // Two-pass modified Gram-Schmidt in the M inner product.
        for _ in 0..2 {
            for (prev, m_p) in prev_basis.iter().zip(&m_prev) {
                let coeff = fs_solver::dot(cur, m_p);
                for (dst, &src) in cur.iter_mut().zip(prev) {
                    *dst -= coeff * src;
                }
            }
        }
        let mut mv = vec![0.0_f64; n];
        m_mat.spmv(cur, &mut mv);
        let norm_sq = fs_solver::dot(cur, &mv);
        if !(norm_sq.is_finite() && norm_sq > 1e-28) {
            return Err(CavityError::EigenSolverFailed(
                "M-orthogonalization lost linear independence in subspace",
            ));
        }
        let inv_norm = 1.0 / det::sqrt(norm_sq);
        for val in cur.iter_mut() {
            *val *= inv_norm;
        }
        for val in &mut mv {
            *val *= inv_norm;
        }
        m_prev.push(mv);
    }
    Ok(())
}

fn build_rayleigh_matrix(basis: &[Vec<f64>], k_curl: &Csr) -> Vec<f64> {
    let q = basis.len();
    let n = k_curl.nrows();
    let mut k_basis = Vec::with_capacity(q);
    for v in basis {
        let mut kv = vec![0.0_f64; n];
        k_curl.spmv(v, &mut kv);
        k_basis.push(kv);
    }
    let mut h = vec![0.0_f64; q * q];
    for i in 0..q {
        for j in i..q {
            let hij = 0.5
                * (fs_solver::dot(&basis[i], &k_basis[j]) + fs_solver::dot(&basis[j], &k_basis[i]));
            h[i * q + j] = hij;
            h[j * q + i] = hij;
        }
    }
    h
}

fn rotate_basis(basis: &[Vec<f64>], evecs: &[f64], q: usize) -> Vec<Vec<f64>> {
    let n = basis[0].len();
    let mut rotated = vec![vec![0.0_f64; n]; q];
    for col in 0..q {
        for row in 0..q {
            let weight = evecs[row * q + col];
            if weight == 0.0 {
                continue;
            }
            for (dst, &src) in rotated[col].iter_mut().zip(&basis[row]) {
                *dst += weight * src;
            }
        }
    }
    rotated
}

fn ritz_mode_residual(q_vec: &[f64], lambda: f64, k_curl: &Csr, m_mat: &Csr) -> f64 {
    let n = q_vec.len();
    let mut kq = vec![0.0_f64; n];
    let mut mq = vec![0.0_f64; n];
    k_curl.spmv(q_vec, &mut kq);
    m_mat.spmv(q_vec, &mut mq);
    let diff: Vec<f64> = kq
        .iter()
        .zip(&mq)
        .map(|(&k_val, &m_val)| k_val - lambda * m_val)
        .collect();
    let denom = lambda.abs() * fs_solver::norm2(&mq);
    if denom == 0.0 {
        fs_solver::norm2(&diff)
    } else {
        fs_solver::norm2(&diff) / denom
    }
}

/// Deterministic cyclic Jacobi symmetric eigensolver for small dense Rayleigh
/// matrices (`q <= 64`), returning sorted `(eigenvalues, column-major eigenvectors)`.
fn jacobi_symmetric_eigen(matrix: &[f64], q: usize) -> Result<(Vec<f64>, Vec<f64>), CavityError> {
    let mut a = matrix.to_vec();
    let mut v = vec![0.0_f64; q * q];
    for i in 0..q {
        v[i * q + i] = 1.0;
    }
    for _sweep in 0..80 {
        let mut max_off = 0.0_f64;
        let mut max_diag = 0.0_f64;
        for p in 0..q {
            max_diag = max_diag.max(a[p * q + p].abs());
            for r in (p + 1)..q {
                max_off = max_off.max(a[p * q + r].abs());
            }
        }
        if max_off <= 1e-14 * max_diag.max(1.0) {
            break;
        }
        for p in 0..q {
            for r in (p + 1)..q {
                let apr = a[p * q + r];
                if apr.abs() <= 1e-15 * max_off {
                    continue;
                }
                let app = a[p * q + p];
                let arr = a[r * q + r];
                let tau = (arr - app) / (2.0 * apr);
                let t = if tau >= 0.0 {
                    1.0 / (tau + det::hypot(1.0, tau))
                } else {
                    -1.0 / (-tau + det::hypot(1.0, tau))
                };
                let c = 1.0 / det::hypot(1.0, t);
                let s = t * c;
                a[p * q + p] = app - t * apr;
                a[r * q + r] = arr + t * apr;
                a[p * q + r] = 0.0;
                a[r * q + p] = 0.0;
                for k in 0..q {
                    if k != p && k != r {
                        let akp = a[k * q + p];
                        let akr = a[k * q + r];
                        let np = c * akp - s * akr;
                        let nr = s * akp + c * akr;
                        a[k * q + p] = np;
                        a[p * q + k] = np;
                        a[k * q + r] = nr;
                        a[r * q + k] = nr;
                    }
                    let vkp = v[k * q + p];
                    let vkr = v[k * q + r];
                    v[k * q + p] = c * vkp - s * vkr;
                    v[k * q + r] = s * vkp + c * vkr;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&i, &j| a[i * q + i].total_cmp(&a[j * q + j]).then(i.cmp(&j)));
    let mut evals = Vec::with_capacity(q);
    let mut evecs = vec![0.0_f64; q * q];
    for (new_col, &old_col) in order.iter().enumerate() {
        let lam = a[old_col * q + old_col];
        if !lam.is_finite() {
            return Err(CavityError::EigenSolverFailed(
                "non-finite Rayleigh eigenvalue encountered",
            ));
        }
        evals.push(lam);
        for row in 0..q {
            evecs[row * q + new_col] = v[row * q + old_col];
        }
    }
    Ok((evals, evecs))
}

fn csr_linear_comb(a: &Csr, alpha: f64, b: &Csr, beta: f64) -> Csr {
    let n = a.nrows();
    let mut coo = Coo::new(n, a.ncols());
    for r in 0..n {
        let (cols, vals) = a.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            let scaled = alpha * v;
            if scaled != 0.0 {
                coo.push(r, c, scaled);
            }
        }
        let (cols_b, vals_b) = b.row(r);
        for (&c, &v) in cols_b.iter().zip(vals_b) {
            let scaled = beta * v;
            if scaled != 0.0 {
                coo.push(r, c, scaled);
            }
        }
    }
    ops::symmetrize(&coo.assemble())
}

fn build_interleaved_symmetric(a_re: &Csr, a_im: &Csr) -> Csr {
    let n = a_re.nrows();
    let mut coo = Coo::new(2 * n, 2 * n);
    // Guarantee every diagonal slot exists in the sparsity pattern for AMD.
    for i in 0..(2 * n) {
        coo.push(i, i, 0.0);
    }
    for r in 0..n {
        let (cols, vals) = a_re.row(r);
        for (&c, &v) in cols.iter().zip(vals) {
            if v != 0.0 {
                coo.push(2 * r, 2 * c, v);
                coo.push(2 * r + 1, 2 * c + 1, -v);
            }
        }
        let (cols_i, vals_i) = a_im.row(r);
        for (&c, &v) in cols_i.iter().zip(vals_i) {
            if v != 0.0 {
                coo.push(2 * r, 2 * c + 1, -v);
                coo.push(2 * r + 1, 2 * c, -v);
            }
        }
    }
    ops::symmetrize(&coo.assemble())
}

fn map_ldlt_error(err: LdltError) -> CavityError {
    match err {
        LdltError::Cancelled => CavityError::Cancelled,
        other => CavityError::DirectFactorization(other.to_string()),
    }
}
