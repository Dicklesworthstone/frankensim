//! fs-solver — the solver stack (plan §8.9). Layer: L3 FLUX.
//!
//! Matrix-free Krylov methods (CG, MINRES, GMRES(m)) bound by the four
//! workspace contract obligations from day one:
//!
//! - RESUMABLE: solver state is plain data — `clone()` is a
//!   checkpoint, and split runs are bitwise-equal to straight runs
//!   (the fs-time `AdaptiveState` pattern, tested the same way).
//! - CANCELLABLE: iteration granularity — every state is complete
//!   between iterations. FGMRES and Newton additionally accept a Cx,
//!   poll numerical callbacks, and discard interrupted staged work. FGMRES
//!   also forwards cancellation into cooperative operators; CsrOp polls
//!   within sparse rows while preserving all-or-nothing output.
//! - DETERMINISTIC: all inner products go through the fixed-shape
//!   chunked reduction (fs-tilelang's combiner — shape depends on
//!   length only, never on threads or tiers).
//! - ADJOINT-EQUIPPED: the operator trait carries `apply_transpose`,
//!   and transposed solves run through the same machinery (tested to
//!   converge comparably to primal — the IFT contract's enabler).
//!
//! Error transparency: every solve returns a residual HISTORY and a
//! structured stall diagnosis instead of a timeout mystery.

pub mod block;
/// Projected-Newton SPD box-constrained QP solver with incremental Cholesky updates (`mju_boxQP`).
pub mod box_qp;
/// Opt-in Nesterov-accelerated shuffled dual PGS with O'Donoghue–Candès gradient restart (`mj_solPGS`).
pub mod pgs_nesterov;
pub mod checked_cg;
/// Bounded parameter stepping through existing source-owned nonlinear correctors.
pub mod continuation;
/// Fallible matrix-free linear operator and restarted GMRES carrying `Result` and `Cx`.
pub mod fallible_linear;
/// Fallible matrix-free Newton--Krylov carrying `Result` without `NaN` refusal encoding.
pub mod fallible_nonlinear;
/// Source-refusing numerical Jacobian actions for the existing nonlinear owner.
pub mod finite_difference;
/// Recycled GMRES with smallest-mode / harmonic-Ritz-class deflation (`GCRO-DR`).
pub mod gcro_dr;
/// Outward residual evaluation and checked discrete algebraic goal bounds.
pub mod goal;
/// Generic quadtree Hierarchical Matrix (H-matrix) elliptic inverse compressor.
pub mod hmatrix;
/// Hiptmair–Xu / AMS auxiliary-space preconditioner for 3-D `H(curl)` SPD systems.
pub mod hx;
pub mod krylov;
pub mod least_squares;
pub mod lsqr;
pub mod mixed;
pub mod nonlinear;
/// Deterministic Randomized Nystrom SPD preconditioner (`Precond`).
pub mod nystrom;
pub mod op;
/// Bounded PSD nonnegative quadratic baseline; no adjoint/uniqueness claim.
pub mod orthant;
#[cfg(feature = "feec")]
pub mod pmg;
/// Zero-extra-memory sparse preconditioners.
pub mod precond;
pub mod qp;
#[cfg(feature = "feec")]
pub mod stokes;

pub use block::{
    BlockError, BlockOperator, BlockOperator2, BlockOperator3, BlockSchur2,
    RealEquivalentComplexOp, RectLinearOp, SchurSolveSign, SquareBlock, ZeroBlock,
};
pub use checked_cg::{CheckedCgConfig, CheckedCgError, CheckedCgSolution, checked_cg};
pub use fallible_linear::{
    FallibleGmresError, FallibleGmresSolution, FallibleLinearOp, InfallibleLinearOp,
    solve_fallible_gmres,
};
pub use fallible_nonlinear::{
    FallibleNewtonError, FallibleNewtonSolution, FallibleNewtonWorkspace, FallibleNonlinearProblem,
    InfallibleNonlinear, solve_fallible_newton_krylov, solve_fallible_newton_krylov_recycled,
    solve_fallible_newton_krylov_recycled_reuse, solve_fallible_newton_krylov_reuse,
};
pub use finite_difference::{FiniteDifferenceError, FiniteDifferenceProblem};
pub use gcro_dr::{
    DEFAULT_GCRODR_MAX_BYTES, GcroDrConfig, GcroDrError, GcroDrFallibleError, GcroDrState,
    MAX_GCRODR_RECYCLE, MAX_GCRODR_RESTART, RecycledSubspace,
};
pub use hmatrix::{
    DEFAULT_HMATRIX_MAX_BYTES, DEFAULT_HMATRIX_MAX_ORACLE_SOLVES, HMatrixBuildBudget,
    HMatrixCertificate, HMatrixError, HMatrixInverse, HMatrixWorkspace, MAX_HMATRIX_BLOCK_RANK,
    RefinedSolveReport,
};
pub use hx::{
    HiptmairXuPreconditioner, HxAssumptions, HxBoundaryClass, HxBudgets, HxComponentStats,
    HxConfig, HxCycle, HxError, HxSmootherKind, HxSolveReport, HxTopologyClass, solve_hx_spd,
};
pub use krylov::{
    CgState, GmresState, MinresState, PminresState, ResidualClaim, SolveReport, StallDiagnosis,
};
pub use mixed::{CsrF32, MixedReport, mixed_cg_refine};
pub use nonlinear::{
    AdmittedLinearSolver, CancellableSolveReport, DefinitenessEvidence, FgmresState,
    FlexiblePreconditioner, Globalization, GlobalizationDecision, LineSearchConfig,
    LinearSolverKind, LinearSystemFinding, LinearSystemVerifier, LinearVerificationError,
    NewtonError, NewtonIteration, NewtonKrylovConfig, NewtonKrylovState, NewtonReport,
    NewtonStallDiagnosis, NonlinearProblem, NullspaceEvidence, PreconditionerClass,
    SolverAdmissionError, SolverCallback, SolverCallbackCounts, SolverRunProgress,
    SourceCompatibility, SymmetryEvidence, TrustRegionConfig, VerifiedLinearSystem,
    admit_linear_solver, verify_linear_system,
};
pub use nystrom::{
    DEFAULT_NYSTROM_MAX_BYTES, MAX_NYSTROM_RANK, NystromConfig, NystromError, NystromPrecond,
    NystromSetupReport,
};
pub use op::{CsrOp, LinearOp, OperatorApplyError};
#[cfg(feature = "feec")]
pub use pmg::{MaskedTensorOp, PMultigrid};
#[cfg(feature = "feec")]
pub use stokes::{StokesBlockDiag, StokesOp, StokesSystem};

/// The single L1 spectral service consumed by solver clients. This re-export
/// prevents a second eigensolver/health namespace from growing in fs-solver.
pub use fs_spectral as spectral_service;

/// Deterministic inner product: elementwise products folded through
/// the fixed-shape chunked combiner (shape = f(length) only, never on threads).
///
/// The products are summed in [`fs_tilelang::deterministic_sum`]'s order
/// (sequential partials over fixed `REDUCTION_CHUNK` chunks, combined in
/// chunk order) as they are formed, so no workspace is allocated and the
/// bits equal that sum over the collected products. Each product is rounded
/// before it is added: Rust never contracts `x * y + p` into a fused
/// multiply-add.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot length mismatch");
    let mut total = 0.0;
    for (chunk_a, chunk_b) in a
        .chunks(fs_tilelang::REDUCTION_CHUNK)
        .zip(b.chunks(fs_tilelang::REDUCTION_CHUNK))
    {
        let mut partial = 0.0;
        for (x, y) in chunk_a.iter().zip(chunk_b) {
            partial += x * y;
        }
        total += partial;
    }
    total
}

/// Deterministic 2-norm, with amplitude scaling before the squared reduction.
///
/// Power-of-two scaling retains the fixed 64-entry reduction order and needs
/// no allocated workspace. Squared accumulation cannot overflow; final
/// rescaling still reports an unrepresentable norm as infinity. A nonzero
/// finite vector cannot acquire a zero norm just because its squares underflow.
#[must_use]
pub fn norm2(a: &[f64]) -> f64 {
    let mut maximum = 0.0_f64;
    for &value in a {
        // f64::max ignores NaNs. A callback's invalid output must propagate
        // to solver admission instead of disappearing from its residual norm.
        if value.is_nan() {
            return f64::NAN;
        }
        maximum = maximum.max(value.abs());
    }
    if maximum == 0.0 || maximum.is_infinite() {
        return maximum;
    }
    // Remove the significand to obtain a normal power of two. Subnormal
    // vectors use MIN_POSITIVE: even the smallest entry then scales to 2^-52,
    // whose square is representable. The reciprocal is exact and finite.
    let scale = f64::from_bits(maximum.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let inverse_scale = scale.recip();
    let mut total = 0.0;
    for chunk in a.chunks(fs_tilelang::REDUCTION_CHUNK) {
        let mut partial = 0.0;
        for &value in chunk {
            let normalized = value * inverse_scale;
            partial += normalized * normalized;
        }
        total += partial;
    }
    scale * fs_math::det::sqrt(total)
}

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod norm_tests {
    use super::*;

    #[test]
    fn norm_preserves_nonzero_amplitudes_without_overflowing_their_squares() {
        for amplitude in [1e-300, 1e-200, 1e-9, 1.0, 1e200, 1e300] {
            let actual = norm2(&[3.0 * amplitude, -4.0 * amplitude]);
            assert!((actual / amplitude - 5.0).abs() < 2e-15);
        }
        let quantum = f64::from_bits(1);
        assert_eq!(
            norm2(&[3.0 * quantum, 4.0 * quantum]).to_bits(),
            (5.0 * quantum).to_bits()
        );
        assert_eq!(norm2(&[f64::MAX]), f64::MAX);
    }

    #[test]
    fn norm_preserves_zero_and_distinguishes_invalid_and_unrepresentable_values() {
        assert_eq!(norm2(&[]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(norm2(&[0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(norm2(&[f64::INFINITY, 1.0]), f64::INFINITY);
        assert_eq!(norm2(&[f64::MAX, f64::MAX]), f64::INFINITY);
        for values in [[f64::NAN, 0.0], [f64::INFINITY, f64::NAN]] {
            assert!(norm2(&values).is_nan());
        }
    }

    #[test]
    fn norm_retains_the_original_chunk_order_at_ordinary_scales() {
        for count in [1, 63, 64, 65, 129, 1025] {
            let values: Vec<_> = (0..count)
                .map(|i| ((i * 17 % 41) as f64 - 20.0) / 13.0)
                .collect();
            assert_eq!(
                norm2(&values).to_bits(),
                fs_math::det::sqrt(dot(&values, &values)).to_bits()
            );
        }
    }

    #[test]
    fn dot_equals_the_deterministic_sum_of_the_collected_products_bit_for_bit() {
        let collected = |a: &[f64], b: &[f64]| {
            let products: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
            fs_tilelang::deterministic_sum(&products)
        };
        for count in [0, 1, 2, 63, 64, 65, 128, 129, 1000, 4097] {
            let a: Vec<_> = (0..count)
                .map(|i| (f64::from(i * 37 % 101) - 50.0) * 10f64.powi(i % 7 - 3))
                .collect();
            let b: Vec<_> = (0..count)
                .map(|i| (f64::from(i * 53 % 89) - 44.5) * 10f64.powi(i % 5 - 2))
                .collect();
            assert_eq!(
                dot(&a, &b).to_bits(),
                collected(&a, &b).to_bits(),
                "length {count}"
            );
        }
        for (a, b) in [
            ([-0.0, 0.0], [1.0, -1.0]),
            ([f64::MAX, f64::MAX], [2.0, 1.0]),
            ([f64::MIN_POSITIVE, 1e-300], [0.5, 1e-300]),
        ] {
            assert_eq!(dot(&a, &b).to_bits(), collected(&a, &b).to_bits());
        }
        assert!(dot(&[f64::INFINITY, 1.0], &[0.0, 1.0]).is_nan());
        assert!(dot(&[f64::NAN], &[1.0]).is_nan());
    }
}
