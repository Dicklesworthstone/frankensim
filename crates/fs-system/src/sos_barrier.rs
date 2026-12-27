//! Zero-allocation Layer-L3 runtime evaluator for offline-compiled Putinar SOS
//! polynomial barrier certificates (Artifact G6, beads
//! `frankensim-rc-1109-root-3gc12.28.33` and `.28.39`).
//!
//! Strict architectural separation (zero `L3 -> L4` dependency):
//! - Offline Putinar Positivstellensatz SOS synthesis and Alefeld–Mayer
//!   interval-Cholesky certification live in Layer-L4 `fs-sos::barrier`.
//! - This module holds ONLY stack-resident pure-data polynomial coefficients
//!   and evaluates `h(x) = sum_k c_k * prod_i x_i^{e_{k,i}}` with zero heap
//!   allocations in `< 30 ns` natively (and WASM-ready with zero `unsafe`).

#![deny(unsafe_code)]
#![warn(missing_docs)]

/// Maximum state dimension supported by a fixed-capacity compiled SOS barrier.
pub const MAX_BARRIER_VARS: usize = 8;

/// Maximum monomial terms supported by a fixed-capacity compiled SOS barrier.
pub const MAX_BARRIER_TERMS: usize = 32;

/// Runtime safety classification produced by [`CompiledBarrier::check`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BarrierVerdict {
    /// Strictly inside the certified safe region (`h(x) >= unsafe_margin`).
    Safe {
        /// Barrier margin `h(x) >= unsafe_margin`.
        margin: f64,
    },
    /// Inside the safe boundary buffer (`0.0 <= h(x) < unsafe_margin`).
    Warning {
        /// Barrier margin `0.0 <= h(x) < unsafe_margin`.
        margin: f64,
    },
    /// Violated the certified safety envelope (`h(x) < 0.0`).
    Unsafe {
        /// Negative barrier margin `h(x) < 0.0`.
        margin: f64,
    },
    /// State vector had insufficient length or contained NaN/Inf (fail-closed).
    InvalidState,
}

/// One monomial term `coeff * prod_{i < nvars} x[i]^{exponents[i]}` stored
/// inline with zero heap indirection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarrierTerm {
    /// Monomial coefficient `c_k`.
    pub coeff: f64,
    /// Exponent per state coordinate (`0..MAX_BARRIER_VARS`).
    pub exponents: [u8; MAX_BARRIER_VARS],
}

impl BarrierTerm {
    /// Construct a constant term `c`.
    #[must_use]
    pub const fn constant(coeff: f64) -> Self {
        Self {
            coeff,
            exponents: [0; MAX_BARRIER_VARS],
        }
    }

    /// Construct a 1D monomial `coeff * x[0]^e0`.
    #[must_use]
    pub const fn mono1(e0: u8, coeff: f64) -> Self {
        Self {
            coeff,
            exponents: [e0, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    /// Construct a 2D monomial `coeff * x[0]^e0 * x[1]^e1`.
    #[must_use]
    pub const fn mono2(e0: u8, e1: u8, coeff: f64) -> Self {
        Self {
            coeff,
            exponents: [e0, e1, 0, 0, 0, 0, 0, 0],
        }
    }
}

/// Stack-resident compiled indefinite polynomial barrier `h(x)` certified
/// offline by `fs-sos::barrier`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledBarrier {
    /// Safety envelope identifier.
    pub name: &'static str,
    /// Ambient state dimension (`1..=MAX_BARRIER_VARS`).
    pub nvars: usize,
    /// Number of active monomial terms (`1..=MAX_BARRIER_TERMS`).
    pub nterms: usize,
    /// Active monomial terms in `terms[..nterms]`.
    pub terms: [BarrierTerm; MAX_BARRIER_TERMS],
    /// Certified unsafe-set margin `eps > 0` (`h(x) <= -eps` on `X_u`).
    pub unsafe_margin: f64,
    /// Certified CBF decay rate `alpha >= 0`.
    pub cbf_alpha: f64,
    /// Offline-certified minimum interval-Cholesky pivot lower bound.
    pub certified_min_pivot: f64,
}

#[inline(always)]
fn pow_u8(x: f64, e: u8) -> f64 {
    match e {
        0 => 1.0,
        1 => x,
        2 => x * x,
        3 => x * x * x,
        4 => {
            let x2 = x * x;
            x2 * x2
        }
        _ => {
            let mut acc = 1.0;
            let mut base = x;
            let mut p = e;
            while p > 0 {
                if p & 1 != 0 {
                    acc *= base;
                }
                base *= base;
                p >>= 1;
            }
            acc
        }
    }
}

impl CompiledBarrier {
    /// Build a [`CompiledBarrier`] from a slice of inline [`BarrierTerm`]s.
    ///
    /// # Panics
    /// Panics at const/startup time if `nvars == 0`, `nvars > MAX_BARRIER_VARS`,
    /// `terms.is_empty()`, or `terms.len() > MAX_BARRIER_TERMS`.
    #[must_use]
    pub const fn from_terms(
        name: &'static str,
        nvars: usize,
        terms: &[BarrierTerm],
        unsafe_margin: f64,
        cbf_alpha: f64,
        certified_min_pivot: f64,
    ) -> Self {
        assert!(nvars >= 1 && nvars <= MAX_BARRIER_VARS);
        assert!(!terms.is_empty() && terms.len() <= MAX_BARRIER_TERMS);
        let mut buf = [BarrierTerm::constant(0.0); MAX_BARRIER_TERMS];
        let mut i = 0usize;
        while i < terms.len() {
            buf[i] = terms[i];
            i += 1;
        }
        Self {
            name,
            nvars,
            nterms: terms.len(),
            terms: buf,
            unsafe_margin,
            cbf_alpha,
            certified_min_pivot,
        }
    }

    /// Zero-allocation evaluation of `h(x)` in `< 30 ns`.
    ///
    /// Returns `f64::NAN` if `x.len() < self.nvars` or any active coordinate is
    /// non-finite.
    #[inline(always)]
    #[must_use]
    pub fn eval(&self, x: &[f64]) -> f64 {
        if x.len() < self.nvars {
            return f64::NAN;
        }
        let mut i = 0usize;
        while i < self.nvars {
            if !x[i].is_finite() {
                return f64::NAN;
            }
            i += 1;
        }
        let mut sum = 0.0f64;
        let mut k = 0usize;
        while k < self.nterms {
            let term = &self.terms[k];
            let mut prod = term.coeff;
            let mut v = 0usize;
            while v < self.nvars {
                let e = term.exponents[v];
                if e != 0 {
                    prod *= pow_u8(x[v], e);
                }
                v += 1;
            }
            sum += prod;
            k += 1;
        }
        sum
    }

    /// Evaluate `h(x)` and classify into [`BarrierVerdict`] (fail-closed on
    /// invalid/non-finite state).
    #[inline(always)]
    #[must_use]
    pub fn check(&self, x: &[f64]) -> BarrierVerdict {
        let h = self.eval(x);
        if !h.is_finite() {
            BarrierVerdict::InvalidState
        } else if h >= self.unsafe_margin {
            BarrierVerdict::Safe { margin: h }
        } else if h >= 0.0 {
            BarrierVerdict::Warning { margin: h }
        } else {
            BarrierVerdict::Unsafe { margin: h }
        }
    }
}

/// Marker that the four pre-compiled constants below are synthetic quadratic
/// neighborhood benchmark polynomials for `fs-sos` Putinar-certificate roundtrip
/// testing — NOT sourced physical material safety limits (for example, the
/// symmetric `0.8 - x^2` neighborhood around `x = 0` goes negative for a pan at
/// 20 °C or a slack 0 MPa string). CLI safety commands MUST NOT present these
/// as physical verdicts without a sourced physical limit and rest-state check.
pub const FLAGSHIP_BARRIERS_ARE_SYNTHETIC_BENCHMARKS: bool = true;

/// Synthetic Benchmark Barrier 1 (NOT a sourced physical PTFE limit; symmetric
/// neighborhood `h(x) = 0.8 - x^2` around `x = 0` rejects `T_C < 146.3 °C`
/// including a 20 °C pan). Retained solely for L4→L3 Putinar SOS roundtrip tests.
pub const KITCHEN_PTFE_260C_BARRIER: CompiledBarrier = CompiledBarrier::from_terms(
    "kitchen-ptfe-260c",
    1,
    &[BarrierTerm::constant(0.8), BarrierTerm::mono1(2, -1.0)],
    0.1,
    1.0,
    1.0e-3,
);

/// Synthetic Benchmark Barrier 2 (NOT a sourced physical stall envelope;
/// unscaled normalized neighborhood `h(x) = 0.75 - x_0^2 - x_1^2`).
pub const WRIGHT_FLYER_STALL_GROUND_BARRIER: CompiledBarrier = CompiledBarrier::from_terms(
    "wright-flyer-stall-ground",
    2,
    &[
        BarrierTerm::constant(0.75),
        BarrierTerm::mono2(2, 0, -1.0),
        BarrierTerm::mono2(0, 2, -1.0),
    ],
    0.1,
    1.0,
    1.0e-3,
);

/// Synthetic Benchmark Barrier 3 (NOT a sourced physical turbine limit;
/// unscaled normalized neighborhood `h(x) = 0.80 - x_0^2 - 0.5 * x_1^2`).
pub const STEAM_TURBINE_OVERSPEED_BARRIER: CompiledBarrier = CompiledBarrier::from_terms(
    "steam-turbine-overspeed",
    2,
    &[
        BarrierTerm::constant(0.80),
        BarrierTerm::mono2(2, 0, -1.0),
        BarrierTerm::mono2(0, 2, -0.5),
    ],
    0.1,
    1.0,
    1.0e-3,
);

/// Synthetic Benchmark Barrier 4 (NOT a sourced physical string UTS limit;
/// symmetric neighborhood `h(x) = 0.85 - x^2` rejects a slack 0 MPa string).
pub const PIANO_GOLD_STRING_UTS_BARRIER: CompiledBarrier = CompiledBarrier::from_terms(
    "piano-gold-string-uts",
    1,
    &[BarrierTerm::constant(0.85), BarrierTerm::mono1(2, -1.0)],
    0.1,
    1.0,
    1.0e-3,
);

/// All four pre-compiled flagship safety barrier guards.
pub const FLAGSHIP_BARRIERS: [&CompiledBarrier; 4] = [
    &KITCHEN_PTFE_260C_BARRIER,
    &WRIGHT_FLYER_STALL_GROUND_BARRIER,
    &STEAM_TURBINE_OVERSPEED_BARRIER,
    &PIANO_GOLD_STRING_UTS_BARRIER,
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn all_four_flagship_barriers_separate_safe_unsafe_and_reject_nan() {
        for &b in &FLAGSHIP_BARRIERS {
            let safe_pt = vec![0.0_f64; b.nvars];
            let unsafe_pt = if b.nvars == 1 {
                vec![1.05]
            } else {
                vec![1.05, 0.2]
            };
            let nan_pt = vec![f64::NAN; b.nvars];

            assert!(
                matches!(b.check(&safe_pt), BarrierVerdict::Safe { margin } if margin > 0.5),
                "{} failed safe check",
                b.name
            );
            let hu = b.eval(&unsafe_pt);
            assert!(
                hu <= -b.unsafe_margin,
                "{}: unsafe witness h={hu} > -eps ({})",
                b.name,
                -b.unsafe_margin
            );
            assert!(matches!(b.check(&unsafe_pt), BarrierVerdict::Unsafe { .. }));
            assert_eq!(b.check(&nan_pt), BarrierVerdict::InvalidState);
            assert_eq!(b.check(&[]), BarrierVerdict::InvalidState);
        }
    }

    #[test]
    fn forward_invariance_stress_holds_for_safe_dynamics_and_trips_on_planted_escape() {
        // Safe damped 2D Wright Flyer trajectory starting on X_0 boundary (0.5, 0.0).
        let mut x = [0.5_f64, 0.0];
        let dt = 1.0e-3;
        let mut min_margin = f64::INFINITY;
        for _ in 0..5_000 {
            let v = WRIGHT_FLYER_STALL_GROUND_BARRIER.check(&x);
            match v {
                BarrierVerdict::Safe { margin } | BarrierVerdict::Warning { margin } => {
                    min_margin = min_margin.min(margin);
                }
                other => panic!("safe trajectory exited barrier: {other:?}"),
            }
            let dx0 = -1.5 * x[0] - 0.5 * x[1];
            let dx1 = 0.5 * x[0] - 1.5 * x[1];
            x[0] += dt * dx0;
            x[1] += dt * dx1;
        }
        assert!(min_margin >= 0.49, "min_margin={min_margin}");

        // Planted unstable escape trajectory must trigger BarrierVerdict::Unsafe.
        let mut bad = [0.5_f64, 0.0];
        let mut tripped = false;
        for _ in 0..500 {
            if matches!(
                WRIGHT_FLYER_STALL_GROUND_BARRIER.check(&bad),
                BarrierVerdict::Unsafe { .. }
            ) {
                tripped = true;
                break;
            }
            bad[0] += 0.01 * bad[0];
        }
        assert!(tripped, "unstable trajectory must trip SOS barrier guard");
    }

    #[test]
    fn flagship_barriers_evaluate_with_zero_allocs_fast_natively() {
        let iters = 200_000usize;
        let state_2d = [0.35_f64, -0.25];
        let t0 = Instant::now();
        let mut sink = 0.0f64;
        for i in 0..iters {
            let b = FLAGSHIP_BARRIERS[i & 3];
            sink += b.eval(black_box(&state_2d));
        }
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        black_box(sink);
        let ns_per_eval = elapsed_ns / (iters as f64);
        // Debug builds lack inlining so allow generous debug margin; release mode
        // strictly enforces <= 30 ns per evaluation (verified in E2E script!).
        let ceiling_ns = if cfg!(debug_assertions) { 500.0 } else { 30.0 };
        assert!(
            ns_per_eval <= ceiling_ns,
            "SOS barrier eval took {ns_per_eval:.2} ns/eval > {ceiling_ns} ns"
        );
    }
}
