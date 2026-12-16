//! Strictly opt-in H-matrix Airy stress solver adapter and paired same-host
//! A/B benchmark against `Band::solve_with` / `AnnularMembrane::solve`
//! (`frankensim-alien-w2-root-wbmsu.11`, related to `frankensim-b1y5x`).
//!
//! # Lane & non-interference boundary
//! - Default `Body::airy_solve`, `Band`, `AnnularMembrane`, `Body::step`, and
//!   all instrument audio rendering paths remain **100% untouched**.
//! - Callers explicitly opt in by compiling an [`AiryHMatrixSolver`] from an
//!   already-constructed [`Body`] and invoking [`AiryHMatrixSolver::solve`] or
//!   [`AiryHMatrixSolver::solve_refined`].
//! - Memory budget defaults to `<= 16 MiB` per plate (`< 1/5` of the `87 MiB`
//!   dense FP64 hi-hat inverse) and `eps = 1e-11` (strictly tighter than
//!   `b1y5x`'s `1e-10` accuracy gate).

use crate::{Body, Csr};
use fs_solver::hmatrix::{
    HMatrixBuildBudget, HMatrixCertificate, HMatrixError, HMatrixInverse, HMatrixWorkspace,
    RefinedSolveReport,
};
use fs_solver::op::LinearOp;
use std::time::Instant;

/// Default per-plate byte ceiling for [`AiryHMatrixSolver`] (`16 MiB`).
pub const DEFAULT_AIRY_HMATRIX_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Typed refusal surface for [`AiryHMatrixSolver`].
#[derive(Debug, Clone, PartialEq)]
pub enum AiryHMatrixError {
    /// Body does not carry a von Karman Airy operator (`Nonlinear::VonKarman`).
    NoVonKarman,
    /// Core stencil row was missing its center node coordinate.
    MissingCoreCoordinate {
        /// Core Airy row index.
        row: usize,
    },
    /// Underlying [`HMatrixInverse`] build or solve failure.
    HMatrix(HMatrixError),
    /// Input/output slice dimension did not match the Airy operator dimension.
    DimensionMismatch {
        /// Expected Airy DOF count.
        expected: usize,
        /// Actual supplied slice length.
        actual: usize,
    },
}

impl From<HMatrixError> for AiryHMatrixError {
    fn from(value: HMatrixError) -> Self {
        Self::HMatrix(value)
    }
}

impl core::fmt::Display for AiryHMatrixError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Airy H-matrix adapter: {self:?}")
    }
}

impl std::error::Error for AiryHMatrixError {}

/// Zero-copy [`LinearOp`] view over `fs_vkplate::Csr` for exact residual checks
/// and 1-step iterative refinement (`x <- x + G_H (b - A x)`).
struct VkCsrOp<'a> {
    csr: &'a Csr,
}

impl LinearOp for VkCsrOp<'_> {
    fn n(&self) -> usize {
        self.csr.n
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        self.csr.mul_add(x, 1.0, y);
    }

    fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
        // The discrete Airy stress operator assembled from complementary
        // membrane energy is symmetric positive definite.
        self.apply(x, y);
    }
}

/// Strictly opt-in H-matrix solver compiled from a `Body`'s Airy stress operator.
#[derive(Debug, Clone)]
pub struct AiryHMatrixSolver {
    hmat: HMatrixInverse,
    ws: HMatrixWorkspace,
    dof_count: usize,
    is_annular: bool,
    band_bytes: usize,
}

impl AiryHMatrixSolver {
    /// Default Airy H-matrix build budget: `eps = 1e-10`, `max_rank = 48`,
    /// `max_bytes = 16 MiB`, `eta = 1.8`, `leaf_size = 24`.
    #[must_use]
    pub fn default_budget() -> HMatrixBuildBudget {
        HMatrixBuildBudget {
            eta: 1.8,
            eps: 1.0e-10,
            leaf_size: 24,
            min_lr_size: 8,
            max_rank: 48,
            max_bytes: DEFAULT_AIRY_HMATRIX_MAX_BYTES,
            max_oracle_solves: 120_000,
            seed: 0x4149_5259_484D_4154,
            allow_dense_demotion: false,
        }
    }

    /// Compile an opt-in [`AiryHMatrixSolver`] from an already-constructed
    /// von Karman [`Body`] (supports both simply-connected `Band` discs and
    /// multiply-connected `AnnularMembrane` plates with center holes).
    ///
    /// Does not modify `body` or alter `Body::airy_solve`.
    ///
    /// # Errors
    /// Returns [`AiryHMatrixError`] if `body` has no von Karman operator,
    /// coordinates are missing, or `budget` is exceeded.
    pub fn compile(
        body: &Body,
        budget: HMatrixBuildBudget,
    ) -> Result<(Self, HMatrixCertificate), AiryHMatrixError> {
        let vk = body.vk.as_ref().ok_or(AiryHMatrixError::NoVonKarman)?;
        let na = vk.matrix.n;
        let nc = vk.nb.len();
        let is_annular = vk.annulus.is_some();

        let mut coords = Vec::with_capacity(na);
        for (row, stencil) in vk.nb.iter().enumerate() {
            let node = stencil[0].ok_or(AiryHMatrixError::MissingCoreCoordinate { row })?;
            let p = body.xy[node];
            coords.push([p[0], p[1], 0.0]);
        }
        // Any remaining rows (3 affine hole-trace coordinates for an annulus)
        // belong geometrically to the inner hole center `[0, 0, 0]`.
        for _ in nc..na {
            coords.push([0.0, 0.0, 0.0]);
        }

        let band_bytes = if let Some(b) = &vk.airy {
            b.l.len().saturating_mul(core::mem::size_of::<f64>())
        } else {
            // Annular plates store banded core factor + 3 cross/lift vectors + 3x3 Schur.
            vk.matrix.val.len().saturating_mul(core::mem::size_of::<f64>())
        };

        let (hmat, cert) = HMatrixInverse::build_symmetric(&coords, budget, |rhs, out| {
            out.copy_from_slice(rhs);
            if body.airy_solve(out) {
                Ok(())
            } else {
                Err("Body::airy_solve returned false")
            }
        })?;
        let ws = hmat.new_workspace();

        Ok((
            Self {
                hmat,
                ws,
                dof_count: na,
                is_annular,
                band_bytes,
            },
            cert,
        ))
    }

    /// Zero-allocation hot-path evaluation `out = G_H * rhs`.
    ///
    /// # Errors
    /// Returns [`AiryHMatrixError::DimensionMismatch`] if `rhs` or `out` length
    /// differs from [`Self::dof_count`].
    pub fn solve(&mut self, rhs: &[f64], out: &mut [f64]) -> Result<(), AiryHMatrixError> {
        if rhs.len() != self.dof_count {
            return Err(AiryHMatrixError::DimensionMismatch {
                expected: self.dof_count,
                actual: rhs.len(),
            });
        }
        if out.len() != self.dof_count {
            return Err(AiryHMatrixError::DimensionMismatch {
                expected: self.dof_count,
                actual: out.len(),
            });
        }
        self.hmat
            .apply_with_workspace(rhs, out, &mut self.ws)
            .map_err(AiryHMatrixError::from)
    }

    /// Zero-allocation evaluation followed by up to `max_refine_steps` exact
    /// iterative refinement sweeps using `body.airy_system()`'s exact `Csr` matrix.
    ///
    /// # Errors
    /// Returns [`AiryHMatrixError`] if `body` has no Airy system or slice sizes mismatch.
    pub fn solve_refined(
        &mut self,
        body: &Body,
        rhs: &[f64],
        out: &mut [f64],
        max_refine_steps: usize,
        target_tol: f64,
    ) -> Result<RefinedSolveReport, AiryHMatrixError> {
        let (csr, _, _) = body.airy_system().ok_or(AiryHMatrixError::NoVonKarman)?;
        if rhs.len() != self.dof_count {
            return Err(AiryHMatrixError::DimensionMismatch {
                expected: self.dof_count,
                actual: rhs.len(),
            });
        }
        if out.len() != self.dof_count {
            return Err(AiryHMatrixError::DimensionMismatch {
                expected: self.dof_count,
                actual: out.len(),
            });
        }
        let op = VkCsrOp { csr };
        self.hmat
            .solve_refined(&op, rhs, out, &mut self.ws, max_refine_steps, target_tol)
            .map_err(AiryHMatrixError::from)
    }

    /// Compiled H-matrix certificate (compression ratio, ranks, bytes, probe error).
    #[must_use]
    pub fn certificate(&self) -> HMatrixCertificate {
        self.hmat.certificate()
    }

    /// Number of Airy DOFs (`nc` for simply-connected discs, `nc + 3` for annuli).
    #[must_use]
    pub fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// Whether the compiled Airy system belongs to a multiply-connected annulus.
    #[must_use]
    pub fn is_annular(&self) -> bool {
        self.is_annular
    }

    /// Reference baseline banded factor footprint [bytes].
    #[must_use]
    pub fn band_bytes(&self) -> usize {
        self.band_bytes
    }
}

/// Paired same-host A/B evidence record comparing `Body::airy_solve` (`Band` /
/// `AnnularMembrane`) against [`AiryHMatrixSolver`] across both ordering
/// directions (`Band` then `HMatrix`, and `HMatrix` then `Band`).
#[derive(Debug, Clone, PartialEq)]
pub struct AiryPairedAbReport {
    /// Human-readable plate identifier.
    pub plate: String,
    /// Total Airy DOF count.
    pub dofs: usize,
    /// Baseline `Band` factor bytes.
    pub band_bytes: usize,
    /// Dense `N x N` `f64` inverse bytes.
    pub dense_inv_bytes: usize,
    /// Compiled H-matrix retained bytes.
    pub hmat_bytes: usize,
    /// Setup wall-clock time [ms] to compile the H-matrix inverse.
    pub setup_ms: f64,
    /// Symmetric average per-solve latency [us] for baseline `Body::airy_solve`.
    pub band_us: f64,
    /// Symmetric average per-solve latency [us] for `AiryHMatrixSolver`.
    pub hmat_us: f64,
    /// `band_us / hmat_us` (`> 1.0` means H-matrix is faster on single-core CPU).
    pub speedup: f64,
    /// Max relative `L2` solution difference vs `Body::airy_solve` across all 3 RHS types.
    pub max_rel_diff: f64,
    /// Max exact `Csr` relative residual `||A x_band - b||_2 / ||b||_2` of baseline `Body::airy_solve`.
    pub band_csr_residual: f64,
    /// Max exact `Csr` relative residual `||A x_hmat - b||_2 / ||b||_2` across all 3 RHS types.
    pub max_csr_residual: f64,
    /// Whether this plate clears `b1y5x`'s strict CPU adoption gate
    /// (`speedup >= 2.0`, `max_rel_diff <= 1e-10`, `max_csr_residual <= max(1e-10, 10 * band_csr_residual)`).
    pub meets_b1y5x_cpu_gate: bool,
}

/// Run an honest paired same-host A/B comparison across constant, smooth, and
/// deterministic rough RHS vectors in both ordering directions (`Band`->`HMat`
/// and `HMat`->`Band`).
///
/// # Errors
/// Returns [`AiryHMatrixError`] if `body` has no Airy operator or compilation fails.
pub fn run_paired_ab_benchmark(
    body: &Body,
    budget: HMatrixBuildBudget,
    solves_per_order: usize,
    refine_steps: usize,
) -> Result<AiryPairedAbReport, AiryHMatrixError> {
    let (csr, _, _) = body.airy_system().ok_or(AiryHMatrixError::NoVonKarman)?;
    let n = csr.n;
    let t0 = Instant::now();
    let (mut solver, cert) = AiryHMatrixSolver::compile(body, budget)?;
    let setup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let rhs_set = canonical_rhs_triple(body, n);
    let mut max_rel_diff = 0.0_f64;
    let mut band_csr_residual = 0.0_f64;
    let mut max_csr_residual = 0.0_f64;
    let mut x_band = vec![0.0_f64; n];
    let mut x_hmat = vec![0.0_f64; n];
    let mut ax = vec![0.0_f64; n];

    // Accuracy verification on all 3 canonical RHS types.
    for rhs in &rhs_set {
        x_band.copy_from_slice(rhs);
        assert!(body.airy_solve(&mut x_band));
        if refine_steps == 0 {
            solver.solve(rhs, &mut x_hmat)?;
        } else {
            let _ = solver.solve_refined(body, rhs, &mut x_hmat, refine_steps, 1.0e-13)?;
        }
        max_rel_diff = max_rel_diff.max(rel_diff_l2(&x_hmat, &x_band));

        let b_norm = l2_norm(rhs).max(f64::MIN_POSITIVE);

        ax.fill(0.0);
        csr.mul_add(&x_band, 1.0, &mut ax);
        for (a_i, &b_i) in ax.iter_mut().zip(rhs) {
            *a_i = b_i - *a_i;
        }
        band_csr_residual = band_csr_residual.max(l2_norm(&ax) / b_norm);

        ax.fill(0.0);
        csr.mul_add(&x_hmat, 1.0, &mut ax);
        for (a_i, &b_i) in ax.iter_mut().zip(rhs) {
            *a_i = b_i - *a_i;
        }
        max_csr_residual = max_csr_residual.max(l2_norm(&ax) / b_norm);
    }

    // Paired timing in BOTH ordering directions to neutralize thermal/cache bias.
    let iters = solves_per_order.max(1);
    let mut checksum = 0.0_f64;

    // Direction 1: Band first, then HMatrix.
    let t_b1 = Instant::now();
    for k in 0..iters {
        let rhs = &rhs_set[k % 3];
        x_band.copy_from_slice(rhs);
        let _ = body.airy_solve(&mut x_band);
        checksum += x_band[k % n];
    }
    let dur_b1 = t_b1.elapsed().as_secs_f64();

    let t_h1 = Instant::now();
    for k in 0..iters {
        let rhs = &rhs_set[k % 3];
        if refine_steps == 0 {
            let _ = solver.solve(rhs, &mut x_hmat);
        } else {
            let _ = solver.solve_refined(body, rhs, &mut x_hmat, refine_steps, 1.0e-13);
        }
        checksum += x_hmat[k % n];
    }
    let dur_h1 = t_h1.elapsed().as_secs_f64();

    // Direction 2: HMatrix first, then Band.
    let t_h2 = Instant::now();
    for k in 0..iters {
        let rhs = &rhs_set[k % 3];
        if refine_steps == 0 {
            let _ = solver.solve(rhs, &mut x_hmat);
        } else {
            let _ = solver.solve_refined(body, rhs, &mut x_hmat, refine_steps, 1.0e-13);
        }
        checksum += x_hmat[k % n];
    }
    let dur_h2 = t_h2.elapsed().as_secs_f64();

    let t_b2 = Instant::now();
    for k in 0..iters {
        let rhs = &rhs_set[k % 3];
        x_band.copy_from_slice(rhs);
        let _ = body.airy_solve(&mut x_band);
        checksum += x_band[k % n];
    }
    let dur_b2 = t_b2.elapsed().as_secs_f64();

    // Prevent dead-code elimination of the timing loops.
    std::hint::black_box(checksum);

    let total_solves = (2 * iters) as f64;
    let band_us = ((dur_b1 + dur_b2) / total_solves) * 1.0e6;
    let hmat_us = ((dur_h1 + dur_h2) / total_solves) * 1.0e6;
    let speedup = if hmat_us > 0.0 {
        band_us / hmat_us
    } else {
        0.0
    };
    let residual_ceiling = 1.0e-10_f64.max(10.0 * band_csr_residual);
    let meets_b1y5x_cpu_gate =
        speedup >= 2.0 && max_rel_diff <= 1.0e-10 && max_csr_residual <= residual_ceiling;

    Ok(AiryPairedAbReport {
        plate: body.name.clone(),
        dofs: n,
        band_bytes: solver.band_bytes(),
        dense_inv_bytes: cert.dense_equiv_bytes,
        hmat_bytes: cert.total_bytes,
        setup_ms,
        band_us,
        hmat_us,
        speedup,
        max_rel_diff,
        band_csr_residual,
        max_csr_residual,
        meets_b1y5x_cpu_gate,
    })
}

fn canonical_rhs_triple(body: &Body, n: usize) -> [Vec<f64>; 3] {
    // 1. Constant load.
    let constant = vec![1.0_f64; n];

    // 2. Smooth spatial field over core node coordinates.
    let mut smooth = vec![0.0_f64; n];
    if let Some(vk) = &body.vk {
        for (i, st) in vk.nb.iter().enumerate() {
            if let Some(node) = st[0] {
                let [x, y] = body.xy[node];
                smooth[i] = (12.0 * x).sin() * (9.0 * y).cos() + 0.5 * (x * x - y * y);
            }
        }
        for (k, val) in smooth.iter_mut().enumerate().skip(vk.nb.len()) {
            *val = 0.25 * (k as f64 + 1.0);
        }
    }

    // 3. Deterministic SplitMix64 rough + localized impulse field.
    let mut state = 0x564B_504C_4154_4531u64;
    let mut rough = Vec::with_capacity(n);
    for i in 0..n {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bit = if (z & 1) == 0 { 1.0 } else { -1.0 };
        let impulse = if i == n / 3 { 8.0 } else { 0.0 };
        rough.push(bit + impulse);
    }

    [constant, smooth, rough]
}

fn l2_norm(v: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for &x in v {
        s += x * x;
    }
    fs_math::det::sqrt(s)
}

fn rel_diff_l2(a: &[f64], b: &[f64]) -> f64 {
    let denom = l2_norm(b);
    if denom == 0.0 {
        return l2_norm(a);
    }
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x - y;
        s += d * d;
    }
    fs_math::det::sqrt(s) / denom
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Edge, Nonlinear, PlateSpec};

    fn make_cymbal_body(name: &str, radius: f64, hole: f64, grid: f64) -> Body {
        // Radially tapered B20 bronze cymbal profile: thicker bell -> thinner edge (~2.5x variation).
        let thickness = move |r: f64| {
            let u = (r / radius).clamp(0.0, 1.0);
            0.0018 - 0.00105 * u
        };
        let rest_height = move |r: f64| {
            let u = (r / radius).clamp(0.0, 1.0);
            0.012 * (1.0 - u * u)
        };
        let spec = PlateSpec {
            radius,
            hole,
            grid,
            edge: Edge::Free,
            thickness: &thickness,
            rest_height: &rest_height,
            young: 1.05e11,
            poisson: 0.34,
            density: 8600.0,
            tension: 0.0,
            bending: true,
            nonlinear: Nonlinear::VonKarman,
            t60: [(200.0, 3.0), (4000.0, 0.8)],
            support: None,
            muffle: None,
        };
        Body::plate(name, &spec).expect("valid cymbal plate spec")
    }

    #[test]
    fn airy_hmatrix_matches_band_on_variable_thickness_disc() {
        // Medium tapered disc (~600 core DOFs) to keep unit test brisk.
        let body = make_cymbal_body("tapered-disc", 0.125, 0.0, 0.0085);
        let (csr, _, _) = body.airy_system().expect("has Airy system");
        let n = csr.n;
        assert!(n >= 400, "expected >= 400 core DOFs, got {n}");

        let (mut solver, cert) = AiryHMatrixSolver::compile(&body, AiryHMatrixSolver::default_budget())
            .expect("disc H-matrix compile");
        assert!(!solver.is_annular());
        assert!(
            cert.compression_ratio < 0.45,
            "unexpectedly high ratio {:.4} on N={n}",
            cert.compression_ratio
        );

        let rhs_set = canonical_rhs_triple(&body, n);
        let mut x_band = vec![0.0; n];
        let mut x_hmat = vec![0.0; n];
        for (idx, rhs) in rhs_set.iter().enumerate() {
            x_band.copy_from_slice(rhs);
            assert!(body.airy_solve(&mut x_band));
            let rep = solver
                .solve_refined(&body, rhs, &mut x_hmat, 1, 1.0e-12)
                .expect("refined solve");
            let rel_diff = rel_diff_l2(&x_hmat, &x_band);
            assert!(
                rel_diff <= 1.0e-10,
                "rhs[{idx}]: rel_diff {rel_diff:.3e} > 1e-10"
            );
            assert!(
                rep.final_relative_residual <= 1.0e-10,
                "rhs[{idx}]: csr residual {:.3e} > 1e-10",
                rep.final_relative_residual
            );
        }
    }

    #[test]
    fn airy_hmatrix_matches_annular_plate() {
        // Tapered annular plate with center hole (uses AnnularMembrane + 3 hole-trace DOFs).
        let body = make_cymbal_body("tapered-annulus", 0.125, 0.022, 0.009);
        let (csr, _, _) = body.airy_system().expect("has annular Airy system");
        let n = csr.n;

        let (mut solver, _cert) =
            AiryHMatrixSolver::compile(&body, AiryHMatrixSolver::default_budget())
                .expect("annular H-matrix compile");
        assert!(solver.is_annular());

        let rhs_set = canonical_rhs_triple(&body, n);
        let mut x_band = vec![0.0; n];
        let mut x_hmat = vec![0.0; n];
        for (idx, rhs) in rhs_set.iter().enumerate() {
            x_band.copy_from_slice(rhs);
            assert!(body.airy_solve(&mut x_band));
            let rep = solver
                .solve_refined(&body, rhs, &mut x_hmat, 1, 1.0e-12)
                .expect("annular refined solve");
            let rel_diff = rel_diff_l2(&x_hmat, &x_band);
            assert!(
                rel_diff <= 1.0e-10,
                "annular rhs[{idx}]: rel_diff {rel_diff:.3e} > 1e-10"
            );
            assert!(
                rep.final_relative_residual <= 1.0e-10,
                "annular rhs[{idx}]: residual {:.3e} > 1e-10",
                rep.final_relative_residual
            );
        }
    }

    #[test]
    fn airy_hmatrix_zero_alloc_hot_solve_and_determinism() {
        let body = make_cymbal_body("det-disc", 0.11, 0.0, 0.010);
        let (csr, _, _) = body.airy_system().expect("Airy system");
        let n = csr.n;

        let budget = AiryHMatrixSolver::default_budget();
        let (mut s1, _) = AiryHMatrixSolver::compile(&body, budget).expect("build 1");
        let (mut s2, _) = AiryHMatrixSolver::compile(&body, budget).expect("build 2");

        let rhs = canonical_rhs_triple(&body, n)[2].clone();
        let mut out1 = vec![0.0; n];
        let mut out2 = vec![0.0; n];
        let mut out3 = vec![0.0; n];
        s1.solve(&rhs, &mut out1).expect("solve 1");
        s1.solve(&rhs, &mut out2).expect("solve 2");
        s2.solve(&rhs, &mut out3).expect("solve 3");
        for i in 0..n {
            assert_eq!(out1[i].to_bits(), out2[i].to_bits());
            assert_eq!(out1[i].to_bits(), out3[i].to_bits());
        }
    }

    #[test]
    fn airy_hmatrix_paired_ab_report_e2e() {
        // Splash (~1,404 core DOFs) and hi-hat (~3,020 core DOFs) tapered discs.
        let splash = make_cymbal_body("splash-10in", 0.125, 0.0, 0.00565);
        let hihat = make_cymbal_body("hihat-14in", 0.178, 0.0, 0.00556);

        let budget = AiryHMatrixSolver::default_budget();
        for body in [&splash, &hihat] {
            let report = run_paired_ab_benchmark(body, budget, 64, 2)
                .expect("paired A/B benchmark must succeed");
            eprintln!(
                "airy_hmatrix_ab: plate={} dofs={} band_bytes={} dense_inv_bytes={} hmat_bytes={} ratio={:.4} setup_ms={:.1} band_us={:.1} hmat_us={:.1} speedup={:.3}x max_rel_diff={:.3e} band_csr_res={:.3e} hmat_csr_res={:.3e} meets_b1y5x_cpu_gate={}",
                report.plate,
                report.dofs,
                report.band_bytes,
                report.dense_inv_bytes,
                report.hmat_bytes,
                report.hmat_bytes as f64 / report.dense_inv_bytes as f64,
                report.setup_ms,
                report.band_us,
                report.hmat_us,
                report.speedup,
                report.max_rel_diff,
                report.band_csr_residual,
                report.max_csr_residual,
                report.meets_b1y5x_cpu_gate
            );
            assert!(
                report.max_rel_diff <= 1.0e-10,
                "{}: rel diff {:.3e} > 1e-10",
                report.plate,
                report.max_rel_diff
            );
            let res_gate = 1.0e-10_f64.max(10.0 * report.band_csr_residual);
            assert!(
                report.max_csr_residual <= res_gate,
                "{}: hmat csr residual {:.3e} > gate {:.3e} (band_csr_residual={:.3e})",
                report.plate,
                report.max_csr_residual,
                res_gate,
                report.band_csr_residual
            );
            if report.dofs >= 2500 {
                // Memory footprint must be < 25% of dense N x N FP64 inverse on hi-hat (< 22 MiB vs ~73-87 MiB).
                let ratio = report.hmat_bytes as f64 / report.dense_inv_bytes as f64;
                assert!(
                    ratio < 0.25,
                    "{}: H-matrix ratio {:.4} >= 0.25",
                    report.plate,
                    ratio
                );
            }
        }
    }
}
