//! fs-orbit — Periodic-orbit service: harmonic balance, shooting,
//! continuation (music bead `frankensim-music-v8-root-3ez8g.11.1`;
//! the first implementation of the fs-vmanifest I09 slot).
//!
//! Layer: L2. See CONTRACT.md for invariants, error model, determinism
//! class, cancellation behavior, and no-claim boundaries.
//!
//! THE PROBLEM SHAPE is island-plus-linear-port, never
//! instrument-shaped: a state vector whose dynamics carry a nonlinear
//! part evaluated pointwise in TIME (the island — a reed law, a device
//! card, a cubic spring) and a linear part specified per HARMONIC in
//! the FREQUENCY domain (the port — `s I` for a plain ODE, a TMM
//! impedance `Z(n omega)` for an acoustic load). Harmonic balance
//! closes the loop by alternating-frequency/time (AFT) evaluation at a
//! fixed truncation `N` (the truncation is DISCLOSED structure,
//! X-Struct). Shooting is the independent second method — the
//! artifact detector, exactly like VF-vs-Loewner — and its monodromy
//! matrix yields Floquet multipliers through the fs-la complex
//! eigensolver. Pseudo-arclength continuation traverses folds;
//! thresholds and slot maps ARE fold structures, so continuation is
//! the product, not a luxury.
//!
//! Determinism: bounded deterministic sample-grid refinement, fixed
//! iteration caps, prepared trigonometric AFT sums through `fs_math::det`,
//! no RNG, canonical
//! unknown ordering (DC, then per-harmonic Re/Im pairs, state-major).
//! The original shooting entry names suspected quasi-periodic drift as a
//! refusal. The variational entry reports its discrete multipliers without
//! inferring a torus or global stability from them.

use fs_la::eigen_complex::{EigFailure, eig};
use fs_la::factor::lu;
use fs_math::c64::C64;
use fs_math::det;

/// Full-state autonomous pseudo-arclength continuation.
pub mod autonomous;

/// Driven sideband response about a complete periodic operating waveform.
pub mod sideband;

/// Exact derivatives of complete forced harmonic-balance waveforms.
pub mod sensitivity;

mod adaptive;
pub use adaptive::{
    AdaptiveHbOrbit, HbRefinementBudget, HbRefinementCheck, solve_hb_adaptive,
    solve_hb_adaptive_scaled_seeded, solve_hb_adaptive_seeded,
    solve_hb_autonomous_adaptive_scaled_seeded,
};

mod scaling;
pub use scaling::{
    HbScales, ScaledHbOrbit, solve_hb_fallible_scaled_seeded, solve_hb_scaled_seeded,
};

mod backbone;
pub use backbone::{
    AdaptiveBackboneOrbit, BackboneBranch, BackboneContinuationBudget, BackboneContinuationError,
    BackboneContinuationPoint, BackboneRefinementControls, continue_backbone_branch,
    solve_backbone_adaptive, solve_hb_backbone_coordinate_adaptive_scaled_seeded,
    solve_hb_backbone_coordinate_scaled_seeded,
};

mod phase;
pub use phase::solve_hb_autonomous_scaled_seeded;

mod forced;
pub use forced::{ContinuationScales, ScaledContinuationPoint, continue_branch_scaled_seeded};

mod basis;
mod events;
pub use events::IslandPhaseEvent;
mod tangent;
mod transform;
use basis::PhaseBasis;

/// Consistent discrete shooting tangents, physical scaling and Floquet maps.
pub mod shooting;
pub use shooting::{
    VariationalShootControls, VariationalShootError, VariationalShootOrbit,
    solve_shooting_variational,
};

const TAU: f64 = core::f64::consts::TAU;

// Four successively finer quadratures bound sampling work independently of
// Newton's iteration cap. The last grid is a verification grid, not an
// unchecked fallback.
const MAX_AFT_REFINEMENTS: usize = 4;

/// Typed refusals.
#[derive(Debug, Clone, PartialEq)]
pub enum OrbitError {
    /// A parameter is non-finite or out of range.
    BadParameter {
        /// Which parameter refused.
        what: &'static str,
    },
    /// A declared exact island state Jacobian refused or left nonfinite entries.
    /// The solver never silently replaces an authored tangent with probes.
    TangentRefused {
        /// Zero-based sample in the current AFT grid.
        sample: usize,
    },
    /// A declared complete forced-parameter derivative refused or left
    /// nonfinite entries. It is never silently replaced by a residual probe.
    ParameterTangentRefused,
    /// Newton exhausted its iteration budget without meeting the
    /// tolerance. The residual trace is disclosed for diagnosis.
    NewtonStalled {
        /// Final residual norm.
        residual: f64,
        /// Iterations spent.
        iterations: usize,
        /// Per-iteration residual norms.
        trace: Vec<f64>,
    },
    /// The nonlinear Fourier balance or adaptive full-equation RMS remains
    /// sampling-dependent after the bounded AFT refinement ladder.
    SamplingUnresolved {
        /// Samples on the finest evaluated grid.
        samples: usize,
        /// Residual norm on that grid.
        residual: f64,
        /// Norm of the change in balance coefficients, or the larger sampled
        /// RMS change when assessing adaptive harmonic order.
        defect: f64,
    },
    /// Declared island threshold events could not be isolated in the bounded
    /// phase search. The solver does not silently omit them from the quadrature.
    PhaseEventsUnresolved,
    /// Measured harmonic resolution failed: either the physical retained-row
    /// tolerances were unmet, or the largest order did not resolve the omitted
    /// band and successive-solution change. This is not an infinite-tail bound.
    HarmonicsUnresolved {
        /// Last independently measured finite-band check.
        check: HbRefinementCheck,
    },
    /// The HB/shooting Jacobian became singular.
    SingularJacobian,
    /// Continuation exhausted its step budget or its minimum step.
    ContinuationExhausted {
        /// Steps completed before exhaustion.
        steps: usize,
    },
    /// A non-trivial Floquet multiplier pair sits on the unit circle
    /// with nonzero angle: a torus (quasi-periodic drift) is suspected.
    /// v1 NAMES this and refuses — no quasi-periodic claim exists.
    TorusSuspected {
        /// The offending multiplier.
        multiplier: (f64, f64),
    },
    /// Newton converged onto the trivial equilibrium instead of an
    /// orbit — refused by name (a zero solution satisfies every
    /// autonomous balance; claiming it as a cycle would be silent
    /// garbage).
    TrivialCollapse,
    /// Shooting requires an explicitly supplied time-domain realization
    /// of the harmonic-domain problem. A frequency-only port cannot be
    /// replaced by the nonlinear island alone.
    TimeDomainUnavailable,
    /// Eigensolver refusal from fs-la, forwarded.
    Eigen(EigFailure),
}

impl core::fmt::Display for OrbitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            OrbitError::BadParameter { what } => write!(f, "FS-ORBIT-PARAM: {what}"),
            OrbitError::TangentRefused { sample } => {
                write!(
                    f,
                    "FS-ORBIT-TANGENT: exact island Jacobian refused at sample {sample}"
                )
            }
            OrbitError::PhaseEventsUnresolved => {
                write!(f, "FS-ORBIT-PHASE-EVENTS: threshold isolation exceeded its numerical or work limit")
            }
            OrbitError::ParameterTangentRefused => {
                write!(
                    f,
                    "FS-ORBIT-PARAMETER-TANGENT: exact forced parameter Jacobian refused"
                )
            }
            OrbitError::NewtonStalled {
                residual,
                iterations,
                ..
            } => write!(
                f,
                "FS-ORBIT-STALL: residual {residual:.3e} after {iterations} iterations"
            ),
            OrbitError::SamplingUnresolved {
                samples,
                residual,
                defect,
            } => write!(
                f,
                "FS-ORBIT-SAMPLING: {samples} samples, residual {residual:.3e}, defect {defect:.3e}"
            ),
            OrbitError::HarmonicsUnresolved { check } => write!(
                f,
                "FS-ORBIT-HARMONICS: order {}, checked through {}, total ratio {:.3e}, retained ratio {:.3e}, omitted ratio {:.3e}, state change {:?}, relative frequency change {:?}",
                check.harmonics,
                check.checked_harmonics,
                check.total_residual_ratio,
                check.retained_residual_ratio,
                check.omitted_residual_ratio,
                check.state_change_ratio,
                check.relative_frequency_change
            ),
            OrbitError::SingularJacobian => write!(f, "FS-ORBIT-SINGULAR: Jacobian factorization"),
            OrbitError::ContinuationExhausted { steps } => {
                write!(f, "FS-ORBIT-CONTINUATION: exhausted after {steps} steps")
            }
            OrbitError::TorusSuspected { multiplier } => write!(
                f,
                "FS-ORBIT-TORUS: non-trivial unit-circle multiplier ({}, {}) — \
                 quasi-periodic drift is a named no-claim in v1",
                multiplier.0, multiplier.1
            ),
            OrbitError::TrivialCollapse => {
                write!(
                    f,
                    "FS-ORBIT-TRIVIAL: converged to the equilibrium, not an orbit"
                )
            }
            OrbitError::TimeDomainUnavailable => write!(
                f,
                "FS-ORBIT-TIME-DOMAIN: shooting requires an explicit time derivative \
                 equivalent to the island-plus-port problem"
            ),
            OrbitError::Eigen(e) => write!(f, "FS-ORBIT-EIG: {e:?}"),
        }
    }
}

impl std::error::Error for OrbitError {}

/// An explicitly supplied time derivative `x' = f(t, x)` for shooting.
/// The callback writes all `problem.dim()` components in the same state
/// coordinates and physical-time convention as the harmonic-domain problem.
/// Its equivalence to that problem is the model implementer's obligation.
pub type TimeDomainRhs<P> = fn(&P, f64, &[f64], &mut [f64]);

/// Exact complete state Jacobian of the supplied explicit time realization.
/// Fill every row-major entry of df/dx and return true. This is distinct from
/// the island Jacobian: a mass operator or a realized port changes the flow.
pub type TimeDomainStateJacobian<P> = fn(&P, f64, &[f64], &mut [f64]) -> bool;

/// Exact state Jacobian of the original nonlinear island at one physical sample.
///
/// Fill the complete row-major `dim() * dim()` matrix `d island_i / d x_j`
/// in the original physical row/state units. Return false when the derivative
/// is unavailable at this sample. Nonfinite or unwritten entries also refuse.
/// Availability is declared separately by [`OrbitProblem::island_state_jacobian`].
pub type IslandStateJacobian<P> = fn(&P, f64, &[f64], &mut [f64]) -> bool;

/// The island-plus-linear-port problem shape.
pub trait OrbitProblem {
    /// State dimension `d`.
    fn dim(&self) -> usize;

    /// The NONLINEAR island: the full right-hand side `g(t, x)` of
    /// `M x' = g` evaluated pointwise in time (AFT samples this).
    /// For a plain ODE this is the whole vector field.
    fn island(&self, t: f64, x: &[f64], out: &mut [f64]);

    /// State thresholds where the time-domain island changes branch.
    ///
    /// The ordinary unscaled [`solve_hb`] and [`solve_hb_seeded`] solvers
    /// split their phase quadrature at these events and check a finer rule
    /// on the same physical iterate. An empty list selects uniform AFT.
    /// The split route uses finite-difference Jacobians and is independent
    /// of the uniform-grid tangent, sensitivity, and adaptive-order APIs.
    fn island_phase_events(&self) -> Vec<IslandPhaseEvent> {
        Vec::new()
    }

    /// Optional exact state derivative of this island, not of its linear port.
    ///
    /// When declared, HB samples it once per quadrature point and assembles all
    /// coefficient columns from its Fourier coefficients through order `2N`.
    /// Physical scales, phase/backbone rows and the deflation product rule are
    /// retained. An unknown frequency still uses the original residual probe.
    /// `None` preserves finite differences; a declared callback's refusal is
    /// [`OrbitError::TangentRefused`], never an implicit finite-difference fallback.
    /// Callbacks must be deterministic and must not change the physical source.
    fn island_state_jacobian(&self) -> Option<IslandStateJacobian<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// The LINEAR port at Laplace argument `s = i n omega`, row-major
    /// `d x d`: the harmonic-domain operator applied to `X_n` on the
    /// left of the balance `P(s) X_n = G_n`. Default `s I` (a plain
    /// first-order ODE). A TMM impedance load overrides this.
    fn port(&self, s: C64) -> Vec<C64> {
        let d = self.dim();
        let mut m = vec![C64::new(0.0, 0.0); d * d];
        for i in 0..d {
            m[i * d + i] = s;
        }
        m
    }

    /// An equivalent explicit time-domain realization for shooting.
    ///
    /// The default is unavailable: in general `port(s) X = G` does
    /// not mean `x' = island(t, x)`. Plain ODE implementations with
    /// `port(s) = s I` may explicitly return `Some(Self::island)`.
    /// For `port(s) = s M`, supply `M^-1 g`; a general frequency
    /// response needs an actual realization, including its state.
    /// No realization is inferred or numerically certified here.
    fn time_domain_rhs(&self) -> Option<TimeDomainRhs<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Exact derivative of [`Self::time_domain_rhs`] in the same full state.
    /// Required by the variational shooting entry. A declared callback's refusal
    /// is returned; it never silently becomes a trajectory finite difference.
    /// An island tangent is not automatically a tangent of a general port.
    fn time_domain_state_jacobian(&self) -> Option<TimeDomainStateJacobian<Self>>
    where
        Self: Sized,
    {
        None
    }

    /// Whether the problem is autonomous (the period is then an
    /// unknown and a phase anchor closes the system).
    fn autonomous(&self) -> bool;
}

/// Fallible island-plus-linear-port problem shape carrying concrete owner
/// refusals and cooperative cancellation without `NaN` encoding or `RefCell`
/// side latches.
pub trait FallibleOrbitProblem {
    /// Concrete owner refusal or cancellation error type.
    type Error;

    /// State dimension `d`.
    fn dim(&self) -> usize;

    /// Evaluate the nonlinear island `g(t, x)` into `out`.
    ///
    /// # Errors
    /// Propagates any owner refusal or cancellation directly.
    fn try_island(&mut self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), Self::Error>;

    /// The linear port at Laplace argument `s = i n omega`, row-major `d x d`.
    /// Defaults to `s I`.
    fn port(&self, s: C64) -> Vec<C64> {
        let d = self.dim();
        let mut m = vec![C64::new(0.0, 0.0); d * d];
        for i in 0..d {
            m[i * d + i] = s;
        }
        m
    }

    /// Whether the problem is autonomous.
    fn autonomous(&self) -> bool;
}

/// Failure returned by [`solve_hb_fallible_scaled_seeded`].
#[derive(Debug)]
pub enum FallibleOrbitError<E> {
    /// Numerical or parameter refusal from harmonic balance itself.
    Orbit(OrbitError),
    /// Concrete owner refusal or cancellation returned by `try_island`.
    Problem(E),
}

impl<E: core::fmt::Display> core::fmt::Display for FallibleOrbitError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Orbit(err) => write!(f, "{err}"),
            Self::Problem(err) => write!(f, "orbit problem refused: {err}"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for FallibleOrbitError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Orbit(err) => Some(err),
            Self::Problem(err) => Some(err),
        }
    }
}

impl<E> From<OrbitError> for FallibleOrbitError<E> {
    fn from(err: OrbitError) -> Self {
        Self::Orbit(err)
    }
}

struct InfallibleOrbitAdapter<'a, P: OrbitProblem>(&'a P);

impl<P: OrbitProblem> FallibleOrbitProblem for InfallibleOrbitAdapter<'_, P> {
    type Error = core::convert::Infallible;

    fn dim(&self) -> usize {
        self.0.dim()
    }

    fn try_island(&mut self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), Self::Error> {
        self.0.island(t, x, out);
        Ok(())
    }

    fn port(&self, s: C64) -> Vec<C64> {
        self.0.port(s)
    }

    fn autonomous(&self) -> bool {
        self.0.autonomous()
    }
}

/// How the phase/frequency degrees of freedom are closed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HbAnchor {
    /// Forced problem at a known angular frequency.
    Forced {
        /// The forcing angular frequency [rad/s].
        omega: f64,
    },
    /// Autonomous orbit: `omega` is an unknown; the phase is anchored
    /// by `Im X_1[0] = 0`.
    Autonomous {
        /// Initial guess for the angular frequency.
        omega_guess: f64,
    },
    /// Conservative BACKBONE point: the first-harmonic peak amplitude of
    /// state 0 is pinned by `2 |X_1[0]| = amplitude`. Every dynamical balance
    /// stays enforced, `omega` is unknown, and phase remains free.
    Backbone {
        /// Pinned first-harmonic amplitude of state 0.
        amplitude: f64,
        /// Initial guess for the angular frequency.
        omega_guess: f64,
    },
}

/// Fixed solver budgets (deterministic; exhaustion is a typed refusal).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HbBudget {
    /// Harmonic truncation `N` (DC + N complex harmonics). Sampling starts
    /// at `(4N+4).next_power_of_two()` and checks successively finer
    /// `2m+1` grids, with at most four refinements. Harmonic truncation
    /// stays fixed; unresolved quadrature returns `SamplingUnresolved`.
    pub harmonics: usize,
    /// Newton iteration cap.
    pub max_newton: usize,
    /// Relative residual tolerance. For backbone solves this also bounds the
    /// relative error in the requested first-harmonic peak amplitude,
    /// independently of the other state coordinates, and must be finite and
    /// strictly between zero and one.
    pub tolerance: f64,
    /// Deflate the equilibrium manifold for autonomous/backbone solves:
    /// multiply the residual used for STEPS by `1 + (s0/|X_ac|)^2`,
    /// where `X_ac` contains all non-DC coefficients and s0 is a tenth
    /// of the seed's non-DC norm. Forced responses may legitimately be
    /// constant or arbitrarily small, so this option does not deflate
    /// them. Convergence is judged on the PLAIN residual.
    pub deflate_equilibrium: bool,
}

impl Default for HbBudget {
    fn default() -> Self {
        HbBudget {
            harmonics: 9,
            max_newton: 40,
            tolerance: 1.0e-10,
            deflate_equilibrium: false,
        }
    }
}

/// A converged harmonic-balance orbit.
#[derive(Debug, Clone)]
pub struct HbOrbit {
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Coefficients: `coeffs[k][n]` is `X_n` of state `k` (`n = 0` is
    /// DC, real part only meaningful there).
    pub coeffs: Vec<Vec<C64>>,
    /// Per-iteration residual norms; the accepted final entry is measured
    /// on the finer verification grid.
    pub residual_trace: Vec<f64>,
    /// Final residual norm on the finer verification grid, including the
    /// anchor/corrector equation when present.
    pub residual: f64,
    /// Number of island evaluations in the final quadrature check.
    pub aft_samples: usize,
    /// Measured norm of the retained balance's change between the solving
    /// and verification grids. This is not a rigorous aliasing bound.
    pub sampling_defect: f64,
}

impl HbOrbit {
    /// Synthesize the state at phase `theta` in `[0, tau)`.
    #[must_use]
    pub fn sample(&self, k: usize, theta: f64) -> f64 {
        let mut ac = AftSum::new(0.0);
        for (n, c) in self.coeffs[k].iter().enumerate().skip(1) {
            let a = n as f64 * theta;
            let (s, co) = det::sin_cos(a);
            ac.add(2.0 * (c.re * co - c.im * s));
        }
        self.coeffs[k][0].re + ac.total()
    }

    /// First-harmonic amplitude of state `k` (`2 |X_1|`).
    #[must_use]
    pub fn first_harmonic_amplitude(&self, k: usize) -> f64 {
        2.0 * self.coeffs[k][1].abs()
    }

    /// Peak of state `k` over a fine phase grid (256 points).
    #[must_use]
    pub fn peak(&self, k: usize) -> f64 {
        let mut peak = f64::NEG_INFINITY;
        for j in 0..256i32 {
            peak = peak.max(self.sample(k, TAU * f64::from(j) / 256.0));
        }
        peak
    }
}

/// Internal: canonical packing of unknowns.
///
/// `u = [X_0[0..d] (Re), {Re X_n[0..d], Im X_n[0..d]}_{n=1..N}, omega?]`
struct Packing {
    d: usize,
    n_harm: usize,
    omega_slot: Option<usize>,
}

impl Packing {
    fn coeff_len(&self) -> usize {
        self.d * (2 * self.n_harm + 1)
    }
    fn len(&self) -> usize {
        self.coeff_len() + usize::from(self.omega_slot.is_some())
    }
    fn re_index(&self, n: usize, k: usize) -> usize {
        if n == 0 {
            k
        } else {
            self.d + (n - 1) * 2 * self.d + k
        }
    }
    fn im_index(&self, n: usize, k: usize) -> usize {
        debug_assert!(n >= 1);
        self.d + (n - 1) * 2 * self.d + self.d + k
    }
    fn unpack(&self, u: &[f64]) -> (Vec<Vec<C64>>, f64) {
        let mut coeffs = vec![vec![C64::new(0.0, 0.0); self.n_harm + 1]; self.d];
        for k in 0..self.d {
            coeffs[k][0] = C64::new(u[self.re_index(0, k)], 0.0);
            for n in 1..=self.n_harm {
                coeffs[k][n] = C64::new(u[self.re_index(n, k)], u[self.im_index(n, k)]);
            }
        }
        let omega = self.omega_slot.map_or(f64::NAN, |s| u[s]);
        (coeffs, omega)
    }
}

/// Fixed-order compensated accumulation. Starting the DC sum at its reference
/// keeps partial means inside the sample range even near the finite-f64 limit.
#[derive(Clone, Copy)]
struct AftSum {
    sum: f64,
    correction: f64,
}

impl AftSum {
    fn new(initial: f64) -> Self {
        Self {
            sum: initial,
            correction: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    fn total(&self) -> f64 {
        self.sum + self.correction
    }
}

fn normalized_difference(value: f64, reference: f64, samples: usize) -> f64 {
    let difference = value - reference;
    if difference.is_finite() {
        difference / samples as f64
    } else {
        // Opposite finite extremes can overflow their difference even though
        // its normalized contribution is representable. Nonfinite sources
        // still propagate to the original residual admission checks.
        value / samples as f64 - reference / samples as f64
    }
}

/// Prepared quadrature and reusable state/RHS storage for AFT. The basis
/// depends only on phase, so even an unknown omega does not invalidate it.
struct AftWorkspace {
    samples: usize,
    refinement: usize,
    basis: PhaseBasis,
    transform: Option<transform::Transform>,
    xs: Vec<f64>,
    gs: Vec<f64>,
    island: Vec<f64>,
    phase_quadrature: Option<events::PhaseQuadrature>,
}

impl AftWorkspace {
    fn new(pack: &Packing) -> Result<Self, OrbitError> {
        let samples = pack
            .n_harm
            .checked_mul(4)
            .and_then(|n| n.checked_add(4))
            .and_then(usize::checked_next_power_of_two)
            .ok_or(OrbitError::BadParameter {
                what: "AFT sample count overflows",
            })?;
        Self::with_samples(pack, samples, 0)
    }

    fn with_samples(pack: &Packing, samples: usize, refinement: usize) -> Result<Self, OrbitError> {
        if samples == 0 || pack.n_harm > (samples - 1) / 2 {
            return Err(OrbitError::BadParameter {
                what: "AFT sample grid must resolve the retained harmonics",
            });
        }
        let state_len = samples
            .checked_mul(pack.d)
            .ok_or(OrbitError::BadParameter {
                what: "AFT state size overflows",
            })?;
        let basis = PhaseBasis::new(samples)?;
        let transform = if transform::enabled(samples, pack.n_harm) {
            Some(transform::Transform::new(samples, pack.n_harm, pack.d)?)
        } else {
            None
        };
        Ok(Self {
            samples,
            refinement,
            basis,
            transform,
            xs: vec![0.0; state_len],
            gs: vec![0.0; state_len],
            island: vec![0.0; pack.d],
            phase_quadrature: None,
        })
    }

    fn finer(&self, pack: &Packing) -> Result<Self, OrbitError> {
        // An odd grid avoids sharing every alias of the power-of-two grid.
        // Agreement of finite grids is still only a measured convergence check.
        let samples = self
            .samples
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .ok_or(OrbitError::BadParameter {
                what: "AFT refinement size overflows",
            })?;
        let mut finer = Self::with_samples(pack, samples, self.refinement + 1)?;
        if let Some(quadrature) = &self.phase_quadrature {
            finer.phase_quadrature = Some(quadrature.finer(pack)?);
        }
        Ok(finer)
    }

    /// Keep the first sample as a reference and normalize the remaining
    /// deviations in place. This preserves a constant source exactly without
    /// relying on floating-point trigonometric tables summing to zero.
    fn center_island(&mut self, d: usize) {
        if let Some(transform) = self.transform.as_mut() {
            transform.projected = false;
        }
        for sample in 1..self.samples {
            for k in 0..d {
                self.gs[sample * d + k] =
                    normalized_difference(self.gs[sample * d + k], self.gs[k], self.samples);
            }
        }
    }

    fn project_island(&mut self, pack: &Packing) {
        if let Some(transform) = self.transform.as_mut() {
            transform.project(&self.gs, pack.d, pack.n_harm);
        }
    }

    /// Fourier projection of the centered samples, shared by the solved and
    /// independently assessed harmonic bands. DC restores the reference once;
    /// AC projects only deviations. No additional sample buffer is needed.
    fn island_coefficient(&self, pack: &Packing, n: usize, k: usize) -> C64 {
        if let Some(quadrature) = &self.phase_quadrature {
            return quadrature.coefficients[n * pack.d + k];
        }
        if let Some(transform) = self.transform.as_ref().filter(|t| t.projected) {
            return transform.coefficients[n * pack.d + k];
        }
        let mut re = AftSum::new(if n == 0 { self.gs[k] } else { 0.0 });
        let mut im = AftSum::new(0.0);
        for (sample, phase) in (1..self.samples).zip(self.basis.cycle(n).skip(1)) {
            let value = self.gs[sample * pack.d + k];
            if n == 0 {
                re.add(value);
            } else {
                re.add(value * phase.re);
                im.add(-value * phase.im);
            }
        }
        C64::new(re.total(), im.total())
    }

    fn sample_count(&self) -> usize {
        self.phase_quadrature.as_ref().map_or(self.samples, |q| q.evaluations)
    }
}

/// Fallible HB residual: for each harmonic n, P(i n omega) X_n - G_n.
/// Propagates `try_island` refusals immediately without `NaN` smuggling.
fn try_hb_residual<P: FallibleOrbitProblem>(
    problem: &mut P,
    pack: &Packing,
    u: &[f64],
    omega_fixed: f64,
    aft: &mut AftWorkspace,
    out: &mut [f64],
) -> Result<(), FallibleOrbitError<P::Error>> {
    let d = pack.d;
    let n_harm = pack.n_harm;
    let omega = pack.omega_slot.map_or(omega_fixed, |s| u[s]);
    if let Some(quadrature) = &mut aft.phase_quadrature {
        quadrature.project(problem, pack, u, omega)?;
    } else {
        let m = aft.samples;
        transform::reconstruct(
            &aft.basis,
            aft.transform.as_mut(),
            m,
            d,
            n_harm,
            |k, n| C64::new(u[pack.re_index(n, k)], u[pack.im_index(n, k)]),
            |j, k, ac| aft.xs[j * d + k] = u[pack.re_index(0, k)] + ac,
        );
        let period = if omega > 0.0 { TAU / omega } else { f64::NAN };
        aft.island.fill(0.0);
        for j in 0..m {
            let t = period * j as f64 / m as f64;
            problem.try_island(t, &aft.xs[j * d..(j + 1) * d], &mut aft.island)
                .map_err(FallibleOrbitError::Problem)?;
            aft.gs[j * d..(j + 1) * d].copy_from_slice(&aft.island);
        }
        aft.center_island(d);
        aft.project_island(pack);
    }
    // P(0) is shared by all state rows. Rebuild once per residual because
    // continuation is allowed to change the problem's physical parameter.
    let p0 = problem.port(C64::new(0.0, 0.0));
    for k in 0..d {
        let g0 = aft.island_coefficient(pack, 0, k).re;
        let mut px = C64::new(0.0, 0.0);
        for kk in 0..d {
            px = px + p0[k * d + kk].scale(u[pack.re_index(0, kk)]);
        }
        out[pack.re_index(0, k)] = px.re - g0;
    }
    for n in 1..=n_harm {
        let p = problem.port(C64::new(0.0, n as f64 * omega));
        for k in 0..d {
            let gn = aft.island_coefficient(pack, n, k);
            let mut px = C64::new(0.0, 0.0);
            for kk in 0..d {
                let xkk = C64::new(u[pack.re_index(n, kk)], u[pack.im_index(n, kk)]);
                px = px + p[k * d + kk] * xkk;
            }
            out[pack.re_index(n, k)] = px.re - gn.re;
            out[pack.im_index(n, k)] = px.im - gn.im;
        }
    }
    Ok(())
}

/// The HB residual: for each harmonic n, P(i n omega) X_n - G_n.
/// Basis tables and sample buffers are reused across Newton/Jacobian calls.
fn hb_residual<P: OrbitProblem>(
    problem: &P,
    pack: &Packing,
    u: &[f64],
    omega_fixed: f64,
    aft: &mut AftWorkspace,
    out: &mut [f64],
) {
    let mut adapter = InfallibleOrbitAdapter(problem);
    try_hb_residual(&mut adapter, pack, u, omega_fixed, aft, out)
        .expect("uniform quadrature for an infallible island");
}

/// Compare the retained balance with a separately sampled, finer quadrature.
fn try_check_sampling<P: FallibleOrbitProblem>(
    problem: &mut P,
    pack: &Packing,
    u: &[f64],
    omega_fixed: f64,
    aft: &AftWorkspace,
    residual: &[f64],
) -> Result<(AftWorkspace, Vec<f64>, f64), FallibleOrbitError<P::Error>> {
    let mut finer = aft.finer(pack)?;
    let mut checked = vec![0.0; pack.coeff_len()];
    try_hb_residual(problem, pack, u, omega_fixed, &mut finer, &mut checked)?;
    let defect = det::sqrt(
        checked
            .iter()
            .zip(residual)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>(),
    );
    Ok((finer, checked, defect))
}

fn check_sampling<P: OrbitProblem>(
    problem: &P,
    pack: &Packing,
    u: &[f64],
    omega_fixed: f64,
    aft: &AftWorkspace,
    residual: &[f64],
) -> Result<(AftWorkspace, Vec<f64>, f64), OrbitError> {
    let mut adapter = InfallibleOrbitAdapter(problem);
    match try_check_sampling(&mut adapter, pack, u, omega_fixed, aft, residual) {
        Ok(res) => Ok(res),
        Err(FallibleOrbitError::Orbit(err)) => Err(err),
        Err(FallibleOrbitError::Problem(never)) => match never {},
    }
}

fn norm(v: &[f64]) -> f64 {
    det::sqrt(v.iter().map(|x| x * x).sum::<f64>())
}

fn admitted_backbone_amplitude(
    anchor: HbAnchor,
    tolerance: f64,
) -> Result<Option<f64>, OrbitError> {
    match anchor {
        HbAnchor::Backbone { amplitude, .. } => {
            if !tolerance.is_finite() || !(0.0 < tolerance && tolerance < 1.0) {
                return Err(OrbitError::BadParameter {
                    what: "backbone relative tolerance must be finite and strictly between zero and one",
                });
            }
            if !amplitude.is_finite() || amplitude <= 0.0 || 0.5 * amplitude == 0.0 {
                return Err(OrbitError::BadParameter {
                    what: "backbone peak amplitude must be finite and positive with a representable Fourier coefficient",
                });
            }
            Ok(Some(amplitude))
        }
        _ => Ok(None),
    }
}

/// Solve a harmonic-balance orbit.
///
/// `guess_amplitude` seeds the first-harmonic peak amplitude of state 0
/// (`Re X_1[0] = guess_amplitude/2`); richer
/// seeding goes through [`solve_hb_seeded`].
///
/// # Errors
/// Typed [`OrbitError`] (budgets, singular Jacobian, bad parameters).
pub fn solve_hb<P: OrbitProblem>(
    problem: &P,
    anchor: HbAnchor,
    guess_amplitude: f64,
    budget: &HbBudget,
) -> Result<HbOrbit, OrbitError> {
    let backbone_amplitude = admitted_backbone_amplitude(anchor, budget.tolerance)?;
    let d = problem.dim();
    // Admission BEFORE any packed writes: `re_index(1,0)` for `n_harm = 0`
    // aliases past the coefficient block, and a zero state dimension makes
    // every seed slot out of bounds — both must refuse as typed parameters,
    // never panic (fresh-eyes review 2026-08-26).
    if budget.harmonics == 0 {
        return Err(OrbitError::BadParameter {
            what: "harmonic count must be positive",
        });
    }
    if d == 0 {
        return Err(OrbitError::BadParameter {
            what: "state dimension must be positive",
        });
    }
    let pack = Packing {
        d,
        n_harm: budget.harmonics,
        omega_slot: match anchor {
            HbAnchor::Forced { .. } => None,
            _ => Some(d * (2 * budget.harmonics + 1)),
        },
    };
    let mut u = vec![0.0f64; pack.len()];
    u[pack.re_index(1, 0)] = 0.5 * guess_amplitude;
    // Kinematically consistent seed for first-order forms of
    // second-order problems: state 1 as the derivative of state 0
    // (`x = a cos -> v = -a w sin`). Harmless for other shapes (it is
    // only a seed).
    if d >= 2 {
        let w0 = match anchor {
            HbAnchor::Forced { omega } => omega,
            HbAnchor::Autonomous { omega_guess } | HbAnchor::Backbone { omega_guess, .. } => {
                omega_guess
            }
        };
        if w0.is_finite() && w0 > 0.0 {
            u[pack.im_index(1, 1)] = 0.5 * guess_amplitude * w0;
        }
    }
    match anchor {
        HbAnchor::Forced { omega } => {
            if !(omega > 0.0 && omega.is_finite()) {
                return Err(OrbitError::BadParameter {
                    what: "forcing frequency must be positive and finite",
                });
            }
        }
        HbAnchor::Autonomous { omega_guess } | HbAnchor::Backbone { omega_guess, .. } => {
            if !(omega_guess > 0.0 && omega_guess.is_finite()) {
                return Err(OrbitError::BadParameter {
                    what: "frequency guess must be positive and finite",
                });
            }
            u[pack.omega_slot.expect("slot")] = omega_guess;
        }
    }
    if let Some(amplitude) = backbone_amplitude {
        u[pack.re_index(1, 0)] = 0.5 * amplitude;
    }
    solve_hb_seeded(problem, anchor, u, budget)
}

/// [`solve_hb`] from a full packed seed (continuation uses this).
///
/// # Errors
/// Typed [`OrbitError`].
#[allow(clippy::too_many_lines)] // one coherent masked-Newton stage
pub fn solve_hb_seeded<P: OrbitProblem>(
    problem: &P,
    anchor: HbAnchor,
    u: Vec<f64>,
    budget: &HbBudget,
) -> Result<HbOrbit, OrbitError> {
    solve_hb_seeded_impl(problem, anchor, u, budget, None, None).map(|result| result.orbit)
}

fn solve_hb_seeded_impl<P: OrbitProblem>(
    problem: &P,
    anchor: HbAnchor,
    u: Vec<f64>,
    budget: &HbBudget,
    scales: Option<&scaling::AdmittedScales>,
    phase: Option<&phase::PhaseCondition>,
) -> Result<ScaledHbOrbit, OrbitError> {
    let state_jacobian = problem.island_state_jacobian();
    let phase_events = if scales.is_none() && phase.is_none() {
        problem.island_phase_events()
    } else {
        Vec::new()
    };
    let mut adapter = InfallibleOrbitAdapter(problem);
    let mut prepare = |workspace: &mut tangent::Workspace,
                       pack: &Packing,
                       omega: f64,
                       aft: &AftWorkspace|
     -> Result<(), OrbitError> {
        if let Some(callback) = state_jacobian {
            workspace.prepare(problem, callback, pack, omega, aft)?;
        }
        Ok(())
    };
    match solve_hb_seeded_core(
        &mut adapter,
        anchor,
        u,
        budget,
        scales,
        phase,
        state_jacobian.is_some(),
        &mut prepare,
        &phase_events,
    ) {
        Ok(sol) => Ok(sol),
        Err(FallibleOrbitError::Orbit(err)) => Err(err),
        Err(FallibleOrbitError::Problem(never)) => match never {},
    }
}

fn solve_hb_seeded_fallible_impl<P: FallibleOrbitProblem>(
    problem: &mut P,
    anchor: HbAnchor,
    u: Vec<f64>,
    budget: &HbBudget,
    scales: Option<&scaling::AdmittedScales>,
    phase: Option<&phase::PhaseCondition>,
) -> Result<ScaledHbOrbit, FallibleOrbitError<P::Error>> {
    let mut no_tangent = |_: &mut tangent::Workspace, _: &Packing, _: f64, _: &AftWorkspace| Ok(());
    solve_hb_seeded_core(
        problem,
        anchor,
        u,
        budget,
        scales,
        phase,
        false,
        &mut no_tangent,
        &[],
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)] // the same Newton owner serves infallible & fallible charts
fn solve_hb_seeded_core<P, F>(
    problem: &mut P,
    anchor: HbAnchor,
    mut u: Vec<f64>,
    budget: &HbBudget,
    scales: Option<&scaling::AdmittedScales>,
    phase: Option<&phase::PhaseCondition>,
    has_state_jacobian: bool,
    prepare_tangent: &mut F,
    phase_events: &[IslandPhaseEvent],
) -> Result<ScaledHbOrbit, FallibleOrbitError<P::Error>>
where
    P: FallibleOrbitProblem,
    F: FnMut(&mut tangent::Workspace, &Packing, f64, &AftWorkspace) -> Result<(), OrbitError>,
{
    let amplitude_row = admitted_backbone_amplitude(anchor, budget.tolerance)?;
    let d = problem.dim();
    if d == 0 {
        return Err(OrbitError::BadParameter {
            what: "state dimension must be positive",
        }
        .into());
    }
    if budget.harmonics == 0 {
        return Err(OrbitError::BadParameter {
            what: "harmonic count must be positive",
        }
        .into());
    }
    let pack = Packing {
        d,
        n_harm: budget.harmonics,
        omega_slot: match anchor {
            HbAnchor::Forced { .. } => None,
            _ => Some(d * (2 * budget.harmonics + 1)),
        },
    };
    if u.len() != pack.len() {
        return Err(OrbitError::BadParameter {
            what: "seed length does not match the packing",
        }
        .into());
    }
    let omega_fixed = match anchor {
        HbAnchor::Forced { omega } => omega,
        _ => f64::NAN,
    };
    // Masks: fixed unknown indices + dropped equation indices.
    // Backbone closes with an APPENDED amplitude-norm equation
    // (|X_1[0]| = a/2) rather than pinned components: every balance
    // row stays enforced and the phase stays free (the conservative
    // family's phase nullspace is handled by the regularized step; a
    // converged point satisfies ALL equations at the pinned
    // amplitude, so omega is phase-independent).
    let (fixed, dropped): (Vec<usize>, Vec<usize>) = match anchor {
        HbAnchor::Forced { .. } | HbAnchor::Backbone { .. } => (vec![], vec![]),
        HbAnchor::Autonomous { .. } if phase.is_none() => (vec![pack.im_index(1, 0)], vec![]),
        HbAnchor::Autonomous { .. } => (vec![], vec![]),
    };
    if matches!(anchor, HbAnchor::Autonomous { .. }) && phase.is_none() {
        u[pack.im_index(1, 0)] = 0.0;
    }
    let free: Vec<usize> = (0..pack.len()).filter(|i| !fixed.contains(i)).collect();
    let kept: Vec<usize> = (0..pack.coeff_len())
        .filter(|i| !dropped.contains(i))
        .collect();
    let extra = usize::from(amplitude_row.is_some() || phase.is_some());
    if free.len() != kept.len() + extra {
        return Err(OrbitError::BadParameter {
            what: "anchor produced a non-square system",
        }
        .into());
    }
    let nn = free.len();
    let mut aft = AftWorkspace::new(&pack)?;
    if !phase_events.is_empty() {
        if has_state_jacobian {
            return Err(OrbitError::BadParameter {
                what: "phase-event quadrature requires the residual-probe Jacobian",
            }
            .into());
        }
        aft.phase_quadrature = Some(events::PhaseQuadrature::new(&pack, phase_events, 16)?);
    }
    let mut tangent_workspace = if has_state_jacobian {
        Some(tangent::Workspace::new(&pack)?)
    } else {
        None
    };
    let mut res = vec![0.0f64; pack.coeff_len()];
    let mut trace = Vec::new();
    let oscillatory_norm = |u: &[f64]| {
        scales.map_or_else(
            || norm(&u[d..pack.coeff_len()]),
            |scales| scales.oscillatory_norm(u, &pack),
        )
    };
    let row_norm = |r: &[f64]| scales.map_or_else(|| norm(r), |scales| scales.row_norm(r));
    let autonomous_anchor = !matches!(anchor, HbAnchor::Forced { .. });
    let deflation_s0 = if budget.deflate_equilibrium && autonomous_anchor {
        0.1 * oscillatory_norm(&u).max(1.0e-12)
    } else {
        0.0
    };
    let deflate = |u: &[f64]| -> f64 {
        if deflation_s0 > 0.0 {
            let ac = oscillatory_norm(u).max(1.0e-15);
            1.0 + (deflation_s0 / ac) * (deflation_s0 / ac)
        } else {
            1.0
        }
    };
    let constraint_residual = |u: &[f64]| -> f64 {
        phase.map_or_else(
            || {
                amplitude_row.map_or(0.0, |a| {
                    let re = u[pack.re_index(1, 0)];
                    let im = u[pack.im_index(1, 0)];
                    det::hypot(re, im) - 0.5 * a
                })
            },
            |phase| phase.value(u),
        )
    };
    for iter in 0..budget.max_newton {
        try_hb_residual(problem, &pack, &u, omega_fixed, &mut aft, &mut res)?;
        let mut r: Vec<f64> = kept.iter().map(|&i| res[i]).collect();
        if extra != 0 {
            r.push(constraint_residual(&u));
        }
        let physical_rows = if phase.is_some() { &res } else { &r };
        let rn = scales.map_or_else(
            || norm(physical_rows),
            |_| scaling::length(physical_rows.iter().copied()),
        );
        let measured = row_norm(&r);
        if scales.is_some() && !measured.is_finite() {
            return Err(OrbitError::BadParameter {
                what: "scaled harmonic residual must be finite",
            }
            .into());
        }
        trace.push(rn);
        // Scale over the COEFFICIENTS only: the omega slot is in
        // rad/s and would inflate the relative gate (measured: a
        // sub-threshold reed "converged" at 7.7e-7 because omega
        // ~1600 stretched the scale).
        // A prescribed physical displacement can be far below one SI unit.
        // Its target supplies the floor; a unit floor would accept incorrect
        // frequencies and amplitudes simply because the whole motion is small.
        // Static preloads must not relax the dynamical accuracy of that motion.
        let scale = if scales.is_some() {
            1.0
        } else {
            amplitude_row.map_or_else(
                || norm(&u[..pack.coeff_len()]).max(1.0),
                |a| oscillatory_norm(&u).max(a),
            )
        };
        let relative_amplitude_error =
            amplitude_row.map_or(0.0, |a| 2.0 * (constraint_residual(&u) / a).abs());
        if measured < budget.tolerance * scale && relative_amplitude_error < budget.tolerance {
            let (finer, checked, sampling_defect) =
                try_check_sampling(problem, &pack, &u, omega_fixed, &aft, &res)?;
            let sampling_defect = scales.map_or(sampling_defect, |_| {
                scaling::length(checked.iter().zip(&res).map(|(a, b)| a - b))
            });
            let mut checked_sq: f64 = kept.iter().map(|&i| checked[i] * checked[i]).sum();
            if amplitude_row.is_some() {
                let ar = constraint_residual(&u);
                checked_sq += ar * ar;
            }
            let checked_norm = scales.map_or_else(
                || det::sqrt(checked_sq),
                |_| {
                    det::hypot(
                        scaling::length(checked.iter().copied()),
                        if amplitude_row.is_some() {
                            constraint_residual(&u)
                        } else {
                            0.0
                        },
                    )
                },
            );
            let checked_metric = scales.map_or(checked_norm, |scales| {
                scales.balance_norm(&checked, constraint_residual(&u))
            });
            let sampling_metric = scales.map_or(sampling_defect, |scales| {
                scales.difference_norm(&checked, &res)
            });
            if !(checked_metric < budget.tolerance * scale
                && sampling_metric < budget.tolerance * scale)
            {
                if finer.refinement >= MAX_AFT_REFINEMENTS {
                    return Err(OrbitError::SamplingUnresolved {
                        samples: finer.sample_count(),
                        residual: checked_norm,
                        defect: sampling_defect,
                    }
                    .into());
                }
                aft = finer;
                continue;
            }
            // Only an unknown-period solve must exclude equilibrium:
            // a forced response can be DC, small, or contain no fundamental.
            // Count every non-DC harmonic when detecting autonomous collapse.
            // A backbone's independently resolved positive amplitude already
            // excludes equilibrium. An absolute state-unit floor would reject
            // correctly resolved nanometre-scale conservative motion.
            if matches!(anchor, HbAnchor::Autonomous { .. }) && oscillatory_norm(&u) < 1.0e-9 {
                return Err(OrbitError::TrivialCollapse.into());
            }
            let (coeffs, omega_u) = pack.unpack(&u);
            let omega = if pack.omega_slot.is_some() {
                omega_u
            } else {
                omega_fixed
            };
            *trace.last_mut().expect("current iteration") = checked_norm;
            return Ok(ScaledHbOrbit {
                orbit: HbOrbit {
                    omega,
                    coeffs,
                    residual_trace: trace,
                    residual: checked_norm,
                    aft_samples: finer.sample_count(),
                    sampling_defect,
                },
                scaled_residual: checked_metric,
                scaled_sampling_defect: sampling_metric,
            });
        }
        // Exact AFT coefficient columns when the source declares its tangent;
        // otherwise retain residual probes. Frequency remains a residual probe.
        let mut jac = vec![0.0f64; nn * nn];
        let mut res2 = vec![0.0f64; pack.coeff_len()];
        let constraint0 = constraint_residual(&u);
        let amplitude_gradient = amplitude_row.map(|_| {
            let re = u[pack.re_index(1, 0)];
            let im = u[pack.im_index(1, 0)];
            let magnitude = det::hypot(re, im);
            if magnitude > 0.0 {
                [re / magnitude, im / magnitude]
            } else {
                // The norm is nonsmooth at zero. Positive-real is a valid
                // deterministic departure direction for the free phase.
                [1.0, 0.0]
            }
        });
        let backbone_coordinate_scales = amplitude_row.map(|a| {
            let mut scales = vec![0.0f64; d];
            for n in 1..=pack.n_harm {
                for (k, scale) in scales.iter_mut().enumerate() {
                    *scale = scale
                        .max(u[pack.re_index(n, k)].abs())
                        .max(u[pack.im_index(n, k)].abs());
                }
            }
            for scale in &mut scales {
                if *scale == 0.0 {
                    *scale = 0.5 * a;
                }
            }
            scales
        });
        let m0 = deflate(&u);
        if let Some(workspace) = tangent_workspace.as_mut() {
            let omega = pack.omega_slot.map_or(omega_fixed, |slot| u[slot]);
            prepare_tangent(workspace, &pack, omega, &aft)?;
        }
        let ac_norm = oscillatory_norm(&u);
        for (col, &ui) in free.iter().enumerate() {
            if let Some(phase) = phase {
                jac[kept.len() * nn + col] =
                    phase.scaled_derivative(ui, scales.map_or(1.0, |scales| scales.columns[ui]));
            }
            if let Some(gradient) = amplitude_gradient {
                // Keep the physical amplitude equation separate from dynamical
                // deflation, including when the source supplies its exact tangent.
                jac[kept.len() * nn + col] = if ui == pack.re_index(1, 0) {
                    gradient[0]
                } else if ui == pack.im_index(1, 0) {
                    gradient[1]
                } else {
                    0.0
                };
                if let Some(scales) = scales {
                    jac[kept.len() * nn + col] *= scales.columns[ui] / scales.rows[kept.len()];
                }
            }
            if let Some(workspace) = tangent_workspace.as_ref().filter(|_| ui < pack.coeff_len()) {
                let column_scale = scales.map_or(1.0, |scales| scales.columns[ui]);
                // Derivative of 1+(s0/||X_ac||)^2 in this column's chart.
                // The seed-derived s0 is constant, DC/frequency do not enter,
                // and the original clamped norm has zero derivative at its floor.
                let dm = if deflation_s0 > 0.0 && ui >= d && ac_norm > 1.0e-15 {
                    -2.0 * (deflation_s0 / ac_norm).powi(2) * ((u[ui] / column_scale) / ac_norm)
                        / ac_norm
                } else {
                    0.0
                };
                for (row, &ri) in kept.iter().enumerate() {
                    let derivative = workspace.coefficient_entry(ri, ui, &pack);
                    jac[row * nn + col] = scales.map_or_else(
                        || m0 * derivative + res[ri] * dm,
                        |scales| {
                            m0 * (derivative / scales.rows[row]) * column_scale
                                + (res[ri] / scales.rows[row]) * dm
                        },
                    );
                }
                continue;
            }
            // A unit-size perturbation probes a different nonlinear regime
            // when the physical orbit is measured in micrometres. Keep each
            // backbone state column on its own retained oscillation scale;
            // zero coordinates use the admitted amplitude as a seed scale.
            // Frequency and non-backbone solves retain their original rule.
            let floor = scales.map_or_else(
                || {
                    backbone_coordinate_scales
                        .as_ref()
                        .filter(|_| ui < pack.coeff_len())
                        .map_or(1.0, |scales| scales[ui % d])
                },
                |scales| scales.columns[ui],
            );
            let h = 1.0e-7 * u[ui].abs().max(floor);
            let saved = u[ui];
            u[ui] = saved + h;
            let h = if scales.is_some() {
                let actual = u[ui] - saved;
                if !u[ui].is_finite() || !actual.is_finite() || actual <= 0.0 {
                    return Err(OrbitError::BadParameter {
                        what: "scaled harmonic perturbation must be representable",
                    }
                    .into());
                }
                actual
            } else {
                h
            };
            try_hb_residual(problem, &pack, &u, omega_fixed, &mut aft, &mut res2)?;
            let m1 = deflate(&u);
            u[ui] = saved;
            for (row, &ri) in kept.iter().enumerate() {
                jac[row * nn + col] = scales.map_or_else(
                    || (m1 * res2[ri] - m0 * res[ri]) / h,
                    |scales| {
                        (m1 * (res2[ri] / scales.rows[row]) - m0 * (res[ri] / scales.rows[row]))
                            * (scales.columns[ui] / h)
                    },
                );
            }
        }
        if (scales.is_some() || has_state_jacobian) && jac.iter().any(|v| !v.is_finite()) {
            return Err(OrbitError::BadParameter {
                what: "scaled or exact harmonic Jacobian must be finite",
            }
            .into());
        }
        // Conservative families carry a parity nullspace; a fixed
        // Tikhonov jitter keeps the step deterministic and the
        // converged residual is still the only accepted evidence.
        let factorized = if let Ok(f) = lu(&jac, nn) {
            f
        } else {
            let scale_j = jac.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let delta = 1.0e-10 * scale_j.max(1.0);
            for i in 0..nn {
                jac[i * nn + i] += delta;
            }
            match lu(&jac, nn) {
                Ok(f) => f,
                Err(_) => return Err(OrbitError::SingularJacobian.into()),
            }
        };
        let m_now = deflate(&u);
        let mut step: Vec<f64> = r.iter().map(|v| v * m_now).collect();
        if extra != 0 {
            // Deflation applies only to the dynamical balance; the exact
            // amplitude/phase equation retains its original constraint.
            step[kept.len()] = constraint0;
        }
        if let Some(scales) = scales {
            for (value, unit) in step.iter_mut().zip(&scales.rows) {
                *value /= unit;
            }
        }
        let merit = if extra != 0 {
            scales.map_or_else(|| norm(&step), |_| scaling::length(step.iter().copied()))
        } else {
            measured * m_now
        };
        factorized.solve(&mut step);
        if let Some(scales) = scales {
            for (delta, &ui) in step.iter_mut().zip(&free) {
                *delta *= scales.columns[ui];
            }
        }
        // Deterministic backtracking: halve the step (up to 8 times)
        // until the residual does not grow — the undamped Newton
        // overshoots island problems into the equilibrium basin
        // (measured on the reed gate).
        let mut best_alpha = 1.0f64;
        let mut best_norm = f64::INFINITY;
        let mut trial = vec![0.0f64; pack.coeff_len()];
        let mut alpha = 1.0f64;
        for _ in 0..8 {
            let mut u_try = u.clone();
            for (col, &ui) in free.iter().enumerate() {
                u_try[ui] -= alpha * step[col];
            }
            if (scales.is_some() || !phase_events.is_empty())
                && (u_try.iter().any(|v| !v.is_finite())
                    || pack.omega_slot.is_some_and(|slot| u_try[slot] <= 0.0))
            {
                alpha *= 0.5;
                continue;
            }
            match try_hb_residual(problem, &pack, &u_try, omega_fixed, &mut aft, &mut trial) {
                Err(FallibleOrbitError::Orbit(OrbitError::PhaseEventsUnresolved)) => {
                    alpha *= 0.5;
                    continue;
                }
                outcome => outcome?,
            }
            let physical_sq: f64 = kept.iter().map(|&i| trial[i] * trial[i]).sum();
            let physical_norm = det::sqrt(physical_sq) * deflate(&u_try);
            let tn = if let Some(scales) = scales {
                let physical = scales.row_norm(&trial) * deflate(&u_try);
                if extra != 0 {
                    det::hypot(
                        physical,
                        constraint_residual(&u_try) / scales.rows[kept.len()],
                    )
                } else {
                    physical
                }
            } else if extra != 0 {
                det::hypot(physical_norm, constraint_residual(&u_try))
            } else {
                physical_norm
            };
            if tn < best_norm {
                best_norm = tn;
                best_alpha = alpha;
            }
            if tn < merit {
                break;
            }
            alpha *= 0.5;
        }
        if (scales.is_some() || !phase_events.is_empty()) && !best_norm.is_finite() {
            return Err(OrbitError::NewtonStalled {
                residual: rn,
                iterations: trace.len(),
                trace,
            }
            .into());
        }
        for (col, &ui) in free.iter().enumerate() {
            u[ui] -= best_alpha * step[col];
        }
        let _ = iter;
    }
    Err(OrbitError::NewtonStalled {
        residual: *trace.last().unwrap_or(&f64::NAN),
        iterations: budget.max_newton,
        trace,
    }
    .into())
}

// ---------------------------------------------------------------------
// Shooting + Floquet.

/// Shooting budgets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShootBudget {
    /// RK4 steps per period (fixed, deterministic).
    pub steps_per_period: usize,
    /// Newton iteration cap.
    pub max_newton: usize,
    /// Relative residual tolerance for the original shooting entry. The
    /// variational entry uses absolute scaled closure and phase tolerances.
    pub tolerance: f64,
}

impl Default for ShootBudget {
    fn default() -> Self {
        ShootBudget {
            steps_per_period: 4096,
            max_newton: 30,
            tolerance: 1.0e-10,
        }
    }
}

/// A converged shooting orbit.
#[derive(Debug, Clone)]
pub struct ShootOrbit {
    /// Period [s].
    pub period: f64,
    /// A point on the orbit.
    pub x0: Vec<f64>,
    /// Floquet multipliers of the monodromy matrix.
    pub multipliers: Vec<(f64, f64)>,
    /// Per-iteration residual norms.
    pub residual_trace: Vec<f64>,
}

/// Fixed-step RK4 flow over `[0, t_end]`.
fn flow<P: OrbitProblem>(
    problem: &P,
    rhs: TimeDomainRhs<P>,
    x0: &[f64],
    t_end: f64,
    steps: usize,
) -> Result<Vec<f64>, OrbitError> {
    shooting::legacy_flow(problem, rhs, x0, t_end, steps)
}

/// Shooting: Newton on the explicitly supplied time-domain period map.
/// Requires [`OrbitProblem::time_domain_rhs`]; the island alone is never
/// assumed to include the dynamics of a frequency-dependent port.
/// Autonomous problems anchor
/// `x0[0]` at the seed value and treat the period as an unknown. On
/// convergence the monodromy matrix is differenced and its Floquet
/// multipliers extracted; a non-trivial unit-circle pair with nonzero
/// angle refuses as [`OrbitError::TorusSuspected`].
///
/// # Errors
/// Typed [`OrbitError`].
#[allow(clippy::too_many_lines)] // one coherent shooting stage
pub fn solve_shooting<P: OrbitProblem>(
    problem: &P,
    seed: &[f64],
    period_guess: f64,
    budget: &ShootBudget,
) -> Result<ShootOrbit, OrbitError> {
    let d = problem.dim();
    if seed.len() != d {
        return Err(OrbitError::BadParameter {
            what: "seed length must equal the state dimension",
        });
    }
    if !(period_guess > 0.0 && period_guess.is_finite()) {
        return Err(OrbitError::BadParameter {
            what: "period guess must be positive and finite",
        });
    }
    // A zero-step period map is the IDENTITY: the residual would be exactly
    // zero and monodromy differences all trivially unit — indistinguishable
    // from a converged orbit. Refuse instead of fabricating one (fresh-eyes
    // review 2026-08-26).
    if budget.steps_per_period == 0 {
        return Err(OrbitError::BadParameter {
            what: "steps per period must be positive",
        });
    }
    let rhs = problem
        .time_domain_rhs()
        .ok_or(OrbitError::TimeDomainUnavailable)?;
    let auto = problem.autonomous();
    // Unknowns: forced -> x0 (period fixed); autonomous -> x0 with
    // x0[0] frozen at the seed, plus the period.
    let nn = d;
    let mut x0 = seed.to_vec();
    let mut period = period_guess;
    let mut trace = Vec::new();
    for _ in 0..budget.max_newton {
        let xt = flow(problem, rhs, &x0, period, budget.steps_per_period)?;
        let r: Vec<f64> = (0..d).map(|i| xt[i] - x0[i]).collect();
        let rn = norm(&r);
        trace.push(rn);
        let scale = norm(&x0).max(1.0);
        if rn < budget.tolerance * scale {
            // An autonomous equilibrium satisfies the map for EVERY
            // period. In a forced problem a zero derivative can instead
            // be an ordinary turning point on a nonconstant response.
            if auto {
                let mut fx = vec![0.0f64; d];
                rhs(problem, 0.0, &x0, &mut fx);
                if norm(&fx) < 1.0e-9 * scale {
                    return Err(OrbitError::TrivialCollapse);
                }
            }
            // Monodromy by forward differences.
            let mut mono = vec![0.0f64; d * d];
            for col in 0..d {
                let h = 1.0e-7 * x0[col].abs().max(1.0e-3);
                let mut xp = x0.clone();
                xp[col] += h;
                let xph = flow(problem, rhs, &xp, period, budget.steps_per_period)?;
                for row in 0..d {
                    mono[row * d + col] = (xph[row] - xt[row]) / h;
                }
            }
            let mc: Vec<C64> = mono.iter().map(|&v| C64::new(v, 0.0)).collect();
            let eigs = eig(&mc, d).map_err(OrbitError::Eigen)?;
            let multipliers: Vec<(f64, f64)> = eigs.iter().map(|e| (e.re, e.im)).collect();
            // Torus detection: a NON-trivial multiplier on the unit
            // circle away from the real axis.
            for &(re, im) in &multipliers {
                let mag = det::sqrt(re * re + im * im);
                let trivial = auto && (re - 1.0).abs() < 1.0e-3 && im.abs() < 1.0e-3;
                if !trivial && (mag - 1.0).abs() < 1.0e-4 && im.abs() > 1.0e-3 {
                    return Err(OrbitError::TorusSuspected {
                        multiplier: (re, im),
                    });
                }
            }
            return Ok(ShootOrbit {
                period,
                x0,
                multipliers,
                residual_trace: trace,
            });
        }
        // Jacobian of the period-map residual.
        let mut jac = vec![0.0f64; nn * nn];
        for col in 0..nn {
            let (mut xp, mut pp) = (x0.clone(), period);
            let h;
            if auto && col == 0 {
                // Column 0 differentiates the PERIOD (x0[0] anchored).
                h = 1.0e-7 * period.abs().max(1.0e-3);
                pp += h;
            } else {
                h = 1.0e-7 * x0[col].abs().max(1.0e-3);
                xp[col] += h;
            }
            let xph = flow(problem, rhs, &xp, pp, budget.steps_per_period)?;
            let xt0 = flow(problem, rhs, &x0, period, budget.steps_per_period)?;
            for row in 0..d {
                let base = xt0[row] - x0[row];
                let pert = xph[row] - xp[row];
                jac[row * nn + col] = (pert - base) / h;
            }
        }
        let Ok(factorized) = lu(&jac, nn) else {
            return Err(OrbitError::SingularJacobian);
        };
        let mut step: Vec<f64> = r.clone();
        factorized.solve(&mut step);
        let mut best = (1.0f64, f64::INFINITY);
        let mut alpha = 1.0f64;
        for _ in 0..6 {
            let (mut xp, mut pp) = (x0.clone(), period);
            for col in 0..nn {
                if auto && col == 0 {
                    pp -= alpha * step[col];
                } else {
                    xp[col] -= alpha * step[col];
                }
            }
            if pp > 0.0 && pp.is_finite() {
                let xt_try = flow(problem, rhs, &xp, pp, budget.steps_per_period)?;
                let tn = det::sqrt(
                    (0..d)
                        .map(|i| (xt_try[i] - xp[i]) * (xt_try[i] - xp[i]))
                        .sum::<f64>(),
                );
                if tn < best.1 {
                    best = (alpha, tn);
                }
                if tn < rn {
                    break;
                }
            }
            alpha *= 0.5;
        }
        for col in 0..nn {
            if auto && col == 0 {
                period -= best.0 * step[col];
            } else {
                x0[col] -= best.0 * step[col];
            }
        }
        if !(period > 0.0 && period.is_finite()) {
            return Err(OrbitError::BadParameter {
                what: "period left the positive reals during Newton",
            });
        }
    }
    Err(OrbitError::NewtonStalled {
        residual: *trace.last().unwrap_or(&f64::NAN),
        iterations: budget.max_newton,
        trace,
    })
}

// ---------------------------------------------------------------------
// Pseudo-arclength continuation.

/// The original physical point at which a forced parameter column is requested.
/// No arclength row or normalization is included in this chart.
#[derive(Debug, Clone, Copy)]
pub struct ForcedParameterPoint<'a> {
    /// Current family parameter in its original physical units.
    pub parameter: f64,
    /// The clock supplied by the continuation caller's `omega_of(parameter)`.
    pub angular_frequency: f64,
    /// Number of retained positive harmonics; DC is also present.
    pub harmonics: usize,
    /// Current original AFT quadrature size, including any refinement.
    pub aft_samples: usize,
    /// Canonical real packing: DC for every state, then real and imaginary
    /// parts for every state at each positive harmonic. No frequency slot.
    pub coefficients: &'a [f64],
}

/// Complete derivative of the original forced HB residual per physical
/// continuation parameter, with all Fourier coefficients held fixed.
///
/// The callback writes every residual row in the SAME packing as
/// `point.coefficients`, in original residual units per declared parameter
/// unit. These units need not equal the state-coefficient units. It includes
/// parameter-dependent ports, source coefficients, and the changing physical
/// time sampling chart induced by the caller's `omega_of`; it is not a
/// fixed-frequency partial.
/// Equivalence to that declared family and clock map is the implementer's
/// obligation, just as for the original island and its state Jacobian.
/// `point.aft_samples` identifies the original quadrature to differentiate.
/// Return false when unavailable at this point; unwritten/nonfinite entries
/// also refuse. Source parameters must not be changed by this callback.
pub type ForcedParameterJacobian<P> = fn(&P, ForcedParameterPoint<'_>, &mut [f64]) -> bool;

/// A problem family over one physical parameter.
pub trait ContinuableProblem: OrbitProblem {
    /// Set the continuation parameter (blowing pressure, forcing
    /// frequency, lip tension, ...).
    fn set_parameter(&mut self, lambda: f64);

    /// Optional complete original residual-parameter column for FORCED
    /// continuation, including the caller's clock law. The family is already
    /// at `point.parameter`. The shared corrector applies its own equation and
    /// parameter scales and exact arclength row after this physical derivative.
    ///
    /// `None` retains the original finite-difference parameter column. Once
    /// declared, refusal is [`OrbitError::ParameterTangentRefused`], without a
    /// fallback probe. Autonomous continuation does not consume this callback.
    fn forced_parameter_jacobian(&self) -> Option<ForcedParameterJacobian<Self>>
    where
        Self: Sized,
    {
        None
    }
}

/// Continuation budgets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuationBudget {
    /// Maximum accepted steps.
    pub max_steps: usize,
    /// Initial parameter step.
    pub initial_step: f64,
    /// Minimum step before exhaustion refuses.
    pub min_step: f64,
    /// HB budget per corrector solve.
    pub hb: HbBudget,
}

/// One accepted continuation point.
#[derive(Debug, Clone)]
pub struct ContinuationPoint {
    /// Parameter value.
    pub lambda: f64,
    /// The orbit at this parameter.
    pub orbit: HbOrbit,
    /// Arclength step size that reached this point.
    pub step: f64,
}

/// TRUE pseudo-arclength continuation of a FORCED orbit branch in one
/// parameter: the corrector solves the bordered system (HB residuals
/// plus the arclength row `t . (z - z_pred) = 0`) for
/// `z = (coefficients, lambda)` JOINTLY, so folds in `lambda` are
/// TRAVERSED, not stalled at. Secant-tangent predictor, deterministic
/// step halving/growth, fixed budgets. v1 scope (disclosed): forced
/// anchors only — the parameter enters through
/// [`ContinuableProblem::set_parameter`] and doubles as the forcing
/// frequency when `omega_is_lambda` is set (the response-curve shape).
///
/// # Errors
/// Typed [`OrbitError`].
#[allow(clippy::too_many_lines)] // one coherent bordered-Newton stage
pub fn continue_branch<P: ContinuableProblem>(
    problem: &mut P,
    omega_of: impl Fn(f64) -> f64,
    lambda0: f64,
    lambda1: f64,
    guess_amplitude: f64,
    budget: &ContinuationBudget,
) -> Result<Vec<ContinuationPoint>, OrbitError> {
    forced::legacy(problem, omega_of, lambda0, lambda1, guess_amplitude, budget)
}

impl HbOrbit {
    /// Repack this orbit as a `solve_hb_seeded` seed for the given
    /// anchor — the warm-restart primitive sweeps and continuations
    /// build on.
    #[must_use]
    pub fn packed_seed(&self, anchor: &HbAnchor) -> Vec<f64> {
        pack_orbit(self, anchor)
    }
}

/// Build a `solve_hb_seeded` seed from per-state FIRST-harmonic
/// coefficients (a physics-consistent seed reaches orbit basins the
/// generic amplitude seed cannot — e.g. the mouth-pressure harmonic
/// of a valve problem, computable from the port at the guess
/// frequency). DC and higher harmonics start at zero.
#[must_use]
pub fn seed_from_first_harmonics(first: &[C64], n_harm: usize, anchor: &HbAnchor) -> Vec<f64> {
    let d = first.len();
    let pack = Packing {
        d,
        n_harm,
        omega_slot: match anchor {
            HbAnchor::Forced { .. } => None,
            _ => Some(d * (2 * n_harm + 1)),
        },
    };
    let mut u = vec![0.0f64; pack.len()];
    for (k, c) in first.iter().enumerate() {
        u[pack.re_index(1, k)] = c.re;
        u[pack.im_index(1, k)] = c.im;
    }
    if let Some(slot) = pack.omega_slot {
        u[slot] = match anchor {
            HbAnchor::Autonomous { omega_guess } | HbAnchor::Backbone { omega_guess, .. } => {
                *omega_guess
            }
            HbAnchor::Forced { .. } => unreachable!(),
        };
    }
    u
}

/// Repack an orbit as a seed vector for the given anchor.
fn pack_orbit(orbit: &HbOrbit, anchor: &HbAnchor) -> Vec<f64> {
    let d = orbit.coeffs.len();
    let n_harm = orbit.coeffs[0].len() - 1;
    let pack = Packing {
        d,
        n_harm,
        omega_slot: match anchor {
            HbAnchor::Forced { .. } => None,
            _ => Some(d * (2 * n_harm + 1)),
        },
    };
    let mut u = vec![0.0f64; pack.len()];
    for k in 0..d {
        u[pack.re_index(0, k)] = orbit.coeffs[k][0].re;
        for n in 1..=n_harm {
            u[pack.re_index(n, k)] = orbit.coeffs[k][n].re;
            u[pack.im_index(n, k)] = orbit.coeffs[k][n].im;
        }
    }
    if let Some(slot) = pack.omega_slot {
        u[slot] = orbit.omega;
    }
    u
}

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod fallible_hb_tests {
    use super::*;

    struct LinearForcedOscillator {
        fail_on: Option<usize>,
        calls: usize,
    }

    impl FallibleOrbitProblem for LinearForcedOscillator {
        type Error = &'static str;

        fn dim(&self) -> usize {
            2
        }

        fn try_island(&mut self, t: f64, x: &[f64], out: &mut [f64]) -> Result<(), Self::Error> {
            let call = self.calls;
            self.calls += 1;
            if self.fail_on == Some(call) {
                return Err("island refused mid-HB");
            }
            // x' = v, v' = -4 x - 0.5 v + cos(1.5 t)
            out[0] = x[1];
            out[1] = -4.0 * x[0] - 0.5 * x[1] + det::cos(1.5 * t);
            Ok(())
        }

        fn autonomous(&self) -> bool {
            false
        }
    }

    #[test]
    fn fallible_hb_converges_and_propagates_owner_refusal_without_nan() {
        let anchor = HbAnchor::Forced { omega: 1.5 };
        let budget = HbBudget {
            harmonics: 2,
            max_newton: 10,
            tolerance: 1.0e-10,
            deflate_equilibrium: false,
        };
        let scales = HbScales {
            states: vec![1.0, 1.0],
            equations: vec![1.0, 1.0],
            angular_frequency: 1.5,
        };
        let seed = vec![0.0; 2 * (2 * 2 + 1)];

        let mut ok_prob = LinearForcedOscillator {
            fail_on: None,
            calls: 0,
        };
        let sol =
            solve_hb_fallible_scaled_seeded(&mut ok_prob, anchor, seed.clone(), &budget, &scales)
                .expect("fallible HB converges");
        assert!(sol.scaled_residual < 1.0e-10);

        let mut fail_prob = LinearForcedOscillator {
            fail_on: Some(5),
            calls: 0,
        };
        let err = solve_hb_fallible_scaled_seeded(&mut fail_prob, anchor, seed, &budget, &scales)
            .expect_err("mid-HB owner refusal must propagate verbatim");
        assert!(matches!(
            err,
            FallibleOrbitError::Problem("island refused mid-HB")
        ));
    }
}
