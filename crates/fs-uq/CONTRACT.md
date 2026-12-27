# fs-uq CONTRACT

## Purpose and layer

Layer: **L4 ASCENT** (deps: fs-bo/fs-robust L4, fs-la/fs-rand/fs-modal L1, fs-math L0).
Uncertainty quantification (plan §8.8): random-field inputs,
spectral and sampling propagation, and multilevel Monte Carlo.
Layered at L4 deliberately: propagation WRAPS solvers the way
ASCENT optimizers do, its risk outputs feed ASCENT's robust
formulations, and the placement reuses fs-bo's deterministic Φ⁻¹
for QMC Gaussian germs instead of duplicating the polynomial.

## Public types and semantics

- `KlExpansion` — Karhunen–Loève by dense Jacobi eigendecomposition
  of the covariance at a point set (exponential and
  squared-exponential families), truncated at a captured-variance
  target with the fraction ACTUALLY captured reported (the evidence
  the bead requires); `realize` (germ → field), `qmc_germs`
  (scrambled Sobol through Φ⁻¹ on the leading ≤ 10 variance-dominant
  modes — the embedded Joe–Kuo table's cap, larger tables being
  fs-rand's recorded follow-up — with Philox normal tails),
  `covariance_reconstruction_error` (the truncation-quality audit).
- `pce::{fit_pce, PceModel, hermite_orthonormal}` — polynomial chaos
  by regression: orthonormalized probabilists' Hermite basis,
  graded-lex total-degree truncation, least squares via Cholesky
  normal equations (ridge 1e−12) with an oversampling assertion
  (n ≥ 2·basis); mean/variance drop out of coefficients.
- `product_pce::{PceConfig, PceExecution, PceReport, PceSummary}` — fixed
  Hermite/shifted-Legendre product regression from physical-model callbacks,
  with disjoint held-out physical validation. `ProductPceModel` retains each
  independent germ law alongside its coefficients, sharing Hermite and ANOVA
  algebra with the unchanged standalone `PceModel`. Execution retains
  product admission and bounded, scaled `fs-la` QR least squares. Numerical
  rank/conditioning are screened before the first physical solve; no ridge
  changes the declared least-squares problem.
- `mlmc::mlmc_estimate` — multilevel Monte Carlo with pilot variance
  estimation and the Giles allocation N_ℓ ∝ √(V_ℓ/C_ℓ); the sampler
  contract makes COUPLING explicit (level ℓ returns the correction
  Y_ℓ driven by one germ — that coupling is what makes variance
  decay); per-level statistics ledgered in the report.
- `mlmc::coupled_mlmc_summary` summarizes an already-observed cohort of raw
  physical values at every resolution level. Rows retain the same member,
  excitation and physical horizon. Original level solves are counted once;
  no sampler or allocation top-up runs. Correction moments describe refinement,
  while the mean and variance of the finest original values retain cross-level
  covariance and small results that cancellation of large level means would lose.
  The single-pass iterator uses O(rows × levels) work and O(levels) state.
  `CoupledMlmcError` refuses empty data, invalid costs, nonfinite observations,
  unrepresentable corrections/moments and unrepresentable total work. Moments
  remain descriptive under adaptive stopping: they provide no anytime interval,
  continuum-error bound or population qualification. The three inline G0/G1/G3
  regressions cover covariance, cancellation, single-pass consumption and refusals.
- `product_lhs::LhsExecution` executes independent replicated Latin hypercubes.
  Its `freeze_linear_control_variate` and `assess_linear_control_variate`
  methods share the existing physical marginal means and centered-control
  arithmetic. The complete LHS plan and layout bind the frozen coefficients.
  Assessment replays only sampler coordinates, uses complete hypercubes as the
  independent statistical units, and leaves raw observations, compliance and
  checkpoint bytes unchanged. Partial replicates are retained work, excluded
  from both means. Errors are descriptive between-replicate estimates, not
  confidence intervals, optional-stopping guarantees or model-error bounds;
  variance reduction is measured rather than guaranteed. Assessment polls
  cancellation during permutation replay, centering and reductions.

- Slice 2 (bead o5kc): `seismic` — `KanaiTajimi` PSD + spectral-
  representation synthesis with counter-based phases (bit-replayable
  per seed), `sdof_peak` (Newmark average-acceleration response
  ordinates), `cqc` (Der Kiureghian coefficients; recovers `srss`
  for uncorrelated modes and retains signed close-mode interference),
  `bilinear_peak_ductility` + `ida_fragility` (the nonlinear IDA
  workhorse). Both oscillator paths use implicit Newmark average acceleration
  from initial rest; the first acceleration sample initializes equilibrium,
  so N samples span N−1 intervals and empty/single-sample records return zero.
  The bilinear path solves its monotone piecewise-linear equilibrium in at
  most two scalar solves per interval, without allocating or iterating Newton;
  plastic history changes only after the accepted branch is solved. It uses
  a parallel elastic and elastic-perfectly-plastic spring with post-yield
  stiffness ratio in `[0,1]`. CQC preserves signed modal contributions and
  exact unit diagonal correlation; distinct undamped frequencies are
  uncorrelated, while identical undamped frequencies combine coherently.
  Pair symmetry halves coefficient work and ordered frequency ratios avoid
  overflow across wide bands. Well-conditioned combinations retain the
  allocation-free O(n²) path. Severe signed cancellation uses O(n) scratch to
  combine exactly equal frequency/damping pairs before squaring; nearby modes
  remain distinct. The shared double-double owner reevaluates the correlation
  and its independently factored complement, choosing between the direct
  quadratic form and the coherent-total-minus-deficits form. Regrouped
  amplitudes are rescaled before their variance can underflow. This numerical
  refinement is not a covariance enclosure or forward-error certificate.
  `anytime` —
  `estimate_probability_anytime` and resumable/interruptible
  `AnytimeProbabilityState` (`advance_interruptible`, `from_observations`,
  `AnytimeAdvanceStatus`, `AnytimeAdvanceOutcome`, `AnytimeStepError`):
  a sub-Gaussian (σ = 1/2) mixture
  confidence sequence stops the moment its RADIUS meets the decision's
  half-width — valid AT the stopping time by construction (fs-eproc's
  `interval()` returns (center, radius); mis-reading it as (lo, hi)
  produced 58% miss rates in development — the semantics are
  load-bearing). `AnytimeProbabilityState` polls cancellation before every
  draw, refuses invalid observations without mutating state, never synthesizes
  `0.0` observations on cancellation or callback failure, and returns `None`
  from `estimate()` when zero observations have completed. `cvar` and `empirical_cvar` are direct re-exports of
  `fs-robust`, the canonical ASCENT risk algebra; the report includes CVaR,
  lower empirical VaR/Rockafellar–Uryasev minimizer, boundary rank, and
  fractional boundary weight. `adaptive` — `adaptive_mlmc`: levels added while
  the extrapolated bias `|mean_L|/(2^α − 1)` exceeds tol/2, with weak/
  strong rates FITTED from level statistics.

- `chance` module (bead qlvf, lane b): `chance_constrained_min` —
  `P(g(x,ξ) ≤ 0) ≥ 1−α` enforced through probability estimates that are
  ANYTIME-STOPPED (each query ends the
  moment the CS is decision-grade). The complete bounded query family is
  predeclared and receives a Bonferroni allocation of the familywise budget;
  adaptive selection may return only a candidate whose simultaneous CS lower
  bound is feasible. If none is admitted, the API returns
  `NoFeasibleChanceCandidate` rather than a penalized but uncertified design.

## Gaussian-copula propagation

`GaussianCopulaExecution` uses Philox Monte Carlo with 1 to 256 physical
parameters. `GaussianCopulaQmcExecution` uses independently Owen-scrambled
Sobol replicates with 1 to 10 parameters and an explicit `QmcConfig`. Both
require an `Independent` marginal plan, distinct parameter names, physical
units, and a separately declared correlation matrix in parameter order.
The matrix specifies dependence between **latent standard normals**. Both
executors validate it with the existing numerical PSD factorization, which
admits consistent singular matrices. Neither estimates dependence from
observations. The ordinary product executor continues to refuse a generic
`Correlated` matrix as a joint law.

Each coordinate first maps a correlated normal `z` to
`u = 0.5 * erfc(-z / sqrt(2))`. A bounded uniform marginal uses its existing
endpoint interpolation. An `AleatoryEmpirical` marginal returns the sample's
order statistic at one-based rank `max(1, ceil(n * u))`. Thus an exact `k/n`
selects observation `k`, and a probability just above it selects the next
observation. Zero and one select the observed endpoints. Repeated values
retain their multiplicity, and a one-observation distribution is constant.
The empirical law puts all its mass on the observed values. It supplies no
interpolation or tail estimates beyond the observed range.

For example, a lead-time sample of 2, 2, 4 and 11 days assigns probability
one half to 2 days. It can share a copula with a uniform quantity.

```rust
use fs_uq::{CorrelationModel, EmpiricalMarginal, GaussianCopulaExecution,
    INVERSE_ECDF_RULE_ID, ParameterUncertainty, PropagationMethod, UqPlan};

let lead_times = EmpiricalMarginal::new(vec![2.0, 2.0, 4.0, 11.0], INVERSE_ECDF_RULE_ID)?;
let plan = UqPlan::new("delay", PropagationMethod::MonteCarlo, 4096)
    .with_parameter(ParameterUncertainty::empirical("lead_time", lead_times, "days"))
    .with_parameter(ParameterUncertainty::uniform("demand", 4.0, 10.0, "units/day"))
    .with_correlation(CorrelationModel::Independent);
let run = GaussianCopulaExecution::new(&plan, &[vec![1.0, 0.6], vec![0.6, 1.0]])?;
let (_, history) = run.empirical_marginals().next().unwrap();
assert_eq!(history.sample_count(), 4);
assert_eq!(history.observed_support(), [2.0, 11.0]);
```

`EmpiricalMarginal::new` requires 1 through `MAX_EMPIRICAL_SAMPLES`
(1,048,576) finite binary64 observations in ascending total order, including
negative zero before positive zero. V1 admits only `inverse-ecdf-step-v1`.
The sample identity hashes the concatenated little-endian observation bytes
under `org.frankensim.uq.empirical-sample.v1`. Both executors expose empirical
declarations through `empirical_marginals()`. For each marginal,
`sample_count()` reports the number of source observations, while
`observed_support()` reports the observed minimum and maximum. These describe
the input data independently of the number or range of simulated outputs.
Physical rank dependence can differ from latent correlation. For continuous
marginals the Gaussian copula gives Spearman correlation
`(6/π) asin(ρ/2)`. Ties induced by empirical steps can attenuate it.

Plans containing empirical coordinates assign latent coordinates in parameter
name order, permuting both matrix axes together. The evaluator receives
physical coordinates in declaration order. Reordering parameters and the
corresponding matrix rows and columns therefore permutes the same-seed draws.
The `org.frankensim.uq.empirical-gaussian-copula.v1` checkpoint binding
covers the declaration order, units, law for each
coordinate, and each sample's rule ID, length and content hash, in addition
to the latent plan, sampler configuration and caller's model identity.
Reordering declarations requires a new checkpoint even when their joint law
is equivalent. All-uniform plans retain their established coordinate order,
transform and `org.frankensim.uq.uniform-gaussian-copula.v1` checkpoint
binding.

Both executors retain accepted observations across cancellation and replay an
interrupted draw with the same physical parameters. QMC estimates and
descriptive errors use complete independent replicates. The physical
mean-control API refuses plans containing empirical marginals.

## Exact linear seismic response

`seismic::linear_sdof_response` is an additive response path for
`u'' + 2*zeta*omega*u' + omega²*u = -a_ground`, from initial rest. The
original `sdof_peak`, bilinear response and recorded IDA retain their Newmark
semantics. This path calls `fs-modal::time::LinearForceTransition`: input
samples are endpoints of piecewise-linear acceleration, and one prepared
full-interval transition is reused throughout the record. N samples cover
N-1 intervals; no free-decay tail, resampling, filter or ground-motion
frequency content is invented. Empty/single-sample records have zero motion.

`linear_sdof_response_from_state` and
`GroundMotionRecord::linear_response_from_state` use this same owner with
an explicit `LinearSdofState`: relative displacement in metres and velocity
in metres per second. All three peaks include that initial state at time zero.
Empty/single-sample segments retain and report the supplied motion without
advancing time. `LinearSdofResponse::final_state()` carries physical endpoint
motion into a later segment without resetting the oscillator; splitting a
single history shares its boundary acceleration sample between segments.
Times and peak statistics remain local to each call, as do the work limits.
A caller combines segment peaks with the explicit time offset when needed.
Free decay requires explicitly supplied zero-acceleration samples; no gap or
tail is inferred. The rest APIs delegate with the default zero state.

The reported displacement, relative-velocity and absolute-acceleration peaks
include intersample extrema, each with its own sign and physical time. Under linear
forcing, oscillator acceleration satisfies the homogeneous second-order
equation. Its analytic zeros locate velocity extrema and partition velocity into monotone pieces in
underdamped, critical and overdamped regimes. Velocity-zero brackets on those
pieces are bisected using the same exact transition owner. This can recover
a full-period held-load overshoot even when both sampled displacements vanish.
Inertial acceleration is `y = -2*zeta*omega*v - omega²*u`, not the relative
acceleration `u''` and not pseudo-spectral acceleration. Its first derivative
is `y' = -2*zeta*omega*u'' - omega²*v`; its second derivative equals `u''''`
under affine forcing and is homogeneous. Analytic zeros of that second
derivative partition monotone `y'` pieces for the same bounded bisection.
Without damping, `y = -omega²*u`, so the displacement search and scaled
localization allowance are reused without extra transition evaluations.
No oversampling grid is used to infer that a peak was resolved.

`LinearSdofControls` declares the sample cap, analytic-zero cap per input
interval, total transition-evaluation cap, bisection cap and time tolerance.
The zero cap applies independently to either derivative partition; both
searches share the total transition budget. `LinearSdofResponse` returns all
three peak magnitudes/signs/times, endpoint motion, original duration, actual
evaluation count and separate remaining brackets/allowances for displacement
and absolute acceleration. Each localization allowance is half its bracket
width times the largest endpoint derivative magnitude, maximized across the
searched extrema. Velocity's analytic-zero times have no bisection allowance.
These allowances bound only numerical
root localization under the monotonicity model, excluding floating-point
transition/root errors, record bandwidth and physical model error; this is
not an interval-certified peak enclosure. The implementation retains constant
scalar storage and polls cancellation during admission, intervals and root
search, including immediately before returning the complete result. Typed
refusals expose invalid/unrepresentable inputs, work exhaustion and original
transition errors without publishing a partial peak.

Focused tests cover analytic underdamped overshoot hidden by endpoints,
critical/overdamped held-load limits and independently located velocity and
absolute-acceleration peaks, an analytic ramp without an appended
tail, invariance under exact linear-record subdivision (including both sides
of critical damping), independent physical-equation RK4 references with
separate refinement, deterministic replay, and malformed/budget/cancellation
refusals. Initial-state tests independently check free-vibration peaks,
critical/overdamped eigenmode decay, equilibrium and initial-time maxima,
zero-duration preservation, finite-state admission, and joined recorded
segments against one uninterrupted history. This API makes a same-ISA/toolchain
repeatability claim, not a new
cross-ISA or experimental seismic-accuracy claim.

## Invariants

- The KL truncation reports its captured-variance fraction; the
  reconstruction error audit bounds what was dropped.
- PCE bases are orthonormal (mean = c₀, variance = Σc²_{≥1} are
  exact identities, not approximations).
- Independent-level MLMC sums the level means (telescoping bookkeeping is
  tested to 1e−14). Coupled observed-level summaries use the original finest
  values directly, preserving that physical quantity even when floating-point
  subtraction destroys a small remainder between large correction means.
- Everything is deterministic per seed.

## Error model

Structured panics on dimension mismatches, under-sampled PCE
regressions, and non-SPD normal equations. Statistical quality is
REPORTED (captured variance, reconstruction error, per-level
variances), never assumed. The canonical CVaR re-exports instead return
structured `RobustError` values for empty samples, invalid tail levels, and
non-finite losses; they do not panic.
The scalar seismic response/CQC fronts also assert their finite physical
parameters, array dimensions and representable arithmetic; NaNs must not
silently disappear into a seemingly valid peak response.

## Determinism class

Bit-deterministic per seed; golden FNV-64 over KL spectra/fields and
PCE coefficients: `0x0ed2_4974_dc37_bbc6`, recorded on Apple M4 Pro,
verified on Threadripper (x86_64). CROSS-ISA by construction: every
transcendental routes through `fs_math::det` (bead frankensim-lyms;
the golden's KL/PCE flow was already libm-free, and the adaptive-MLMC
rate fit and seismic paths now route det:: too, so no path depends on
platform libm). Registered in the `check-libm` doctrine lint. log2 is
computed as `det::ln(x) / LN_2` (det has no log2); `sqrt`/`powi(±3)`
stay primitive (IEEE correct rounding / pinned lowering).

## Cancellation behavior

Sampling loops are bounded (pilot + allocation); MLMC state is the
per-level running sums — iteration-granular by construction. Cx
wiring is driver scope.

## Unsafe boundary

None. `unsafe_code = "deny"`.

## Feature flags

None.

## Conformance tests

`tests/uq_battery.rs` (5 cases): KL on a 49-point grid — captured
variance ≥ 0.99 with hard truncation (< half the points for the
smooth family), covariance reconstruction ≤ 5% Frobenius, and
QMC-sampled field variance at a probe matching the retained-diagonal
target within 5%; PCE known-answer — Y = exp(a·ξ) coefficients match
the closed form e^{a²/2}aᵏ/√k! (six coefficients), mean/variance to
1%/5%, surrogate max error < 0.02 on fresh points; QMC-vs-MC
MEASURED — scrambled Sobol beats plain MC by > 3× RMSE at n = 2048,
d = 5 over 20 replicates (the workhorse claim, ledgered); MLMC on a
synthetic ladder with classic decay rates — telescoping identity to
1e−14, estimate within 5% of the closed-form target, allocation
favoring coarse levels > 10×, and cost win > 3× vs single-level MC
at MATCHED estimator variance; cross-ISA golden hash.

`tests/slice2.rs`: UQ-side CVaR re-exports match the canonical `fs-robust`
report for fractional and tied integer boundaries, mixed-sign extremes,
constant `f64::MAX`, and input permutations; invalid risk inputs return
structured errors rather than panicking.

`seismic` unit tests: implicit bilinear dynamics match the linear limit for
undamped, critical and overdamped oscillators; a short-period oscillator stays
within its analytic constant-load amplitude bound at `omega*dt = 5`; a yielded
step solves its accepted restoring force; cyclic plastic peaks converge to an
independent 600,000-step explicit reference. CQC checks zero damping, signed
degeneracy, unequal damping, frequency-unit changes and extreme peak scales.
Three additional G1 regressions cover coherent residues down to 1e-200,
large cancelling physical contributions, permutations, near-coincident
frequencies under unit changes, and distinct almost-equal damping laws.

### Ground-motion bandwidth and sample clock

`GroundMotionSampling` fixes the physical cutoff in rad/s, midpoint frequency
count, sample interval and record length. `synthesize_with_sampling` realizes
the one-sided angular-frequency density: each line carries variance
`S(omega_k)*delta_omega`, so its random-phase cosine amplitude is
`sqrt(2*S(omega_k)*delta_omega)`. A per-Hz density is `2*pi*S(2*pi*f)`.
Every line is strictly below the sampling Nyquist frequency. An explicit band
that exceeds Nyquist is refused; high-frequency power is neither folded into
lower structural modes nor renormalized into the retained band.

The legacy `synthesize` convenience call uses the visible `default_sampling`
choice `omega_max=min(8*wg,pi/dt)`. This is a finite-band approximation, not
the full untruncated Kanai-Tajimi variance. The former dimensional `wg.max(1)`
floor is absent. Keeping the explicit bandwidth, frequency count and seed fixed
preserves common samples under clock refinement and preserves prefixes when
extending a record. Frequency resolution remains a quadrature choice: narrow
soil resonances require sufficient lines. The model requires positive finite
ground frequency/damping and finite nonnegative intensity.

`ida_fragility_with_sampling` routes this exact record clock and bandwidth into
the existing bilinear time-history consumer, preparing spectral amplitudes once
for the suite and reusing records across intensity levels. The original IDA
entry point remains the 0.01-s, 1500-sample, 96-line convenience fixture.
Regression tests independently reconstruct Fourier-line powers, finite-period
variance/covariance and rad/s-to-Hz normalization; check fixed-band clock and
record refinement, physical unit/intensity scaling, and the actual IDA route.

## No-claim boundaries

- Newmark's linear stability does not remove temporal accuracy requirements:
  callers must resolve ground-motion bandwidth, structural periods and yield
  reversals. `ida_fragility` retains its explicit fixture clock of 0.01 s;
  `ida_fragility_with_sampling` accepts a caller-refined clock and fixed physical
  bandwidth. Observed monotonicity is not a theorem for every nonlinear suite.
  The zero-damping CQC convention is the coherent/uncorrelated modal limit,
  not a finite stationary variance for undamped white-noise excitation.

- `product_plan::UqPropagator` currently executes only fixed-count Philox Monte
  Carlo with 1..=256 parameters and 2..=1,000,000 samples. Independent Gaussian
  and uniform marginals require explicit independence when more than one input
  has nonzero uncertainty; the default dependence is Unknown. Deterministic
  inputs do not create a dependence requirement. `JointGaussian` explicitly
  declares the joint law; Gaussian marginals plus a generic `Correlated` matrix
  do not suffice and refuse. The joint law is sampled through a numerical PSD
  Cholesky factor, including consistent singular
  pivots (roundoff tolerance `64*EPSILON*dimension`). Finite symmetry, unit
  diagonal and correlation range are checked before sampling. This numerical
  factorization is not a certified PSD proof or authority for a general copula.
  Parameters follow declaration order; each logical sample uses Philox kernel
  `0x0517`, tile equal to the sample index. This replaces the earlier single
  sequential stream, so old product-plan sample sequences are not preserved.
  Result hashes use the `org.frankensim.uq.result.v2` domain and include every
  result field without the former six-decimal truncation of observed ranges.
- The single-level product-plan driver refuses QMC/PCE/MLMC/epistemic bounding,
  confidence-band sampling, unstated inputs and non-Gaussian correlated models
  before model calls.
  A confidence half-width is not a probability measure. Units are required
  labels; dimensional compatibility and physical applicability remain caller
  obligations. Non-finite model values stop with an explicit refusal and the
  actual evaluation count. Empirical ranges, percentiles, compliance frequency
  and mean standard error are always Estimated; none is a guaranteed interval,
  anytime confidence sequence, PDE error bound or model validation. There is
  no cancellation/resume or Cooling project driver in this API yet.
  `tests/product_plan.rs` checks analytic correlated-Gaussian variance,
  singular dependence, pre-callback refusals, finite statistics, and authority.
- `product_mlmc::MlmcExecution` is the method-specific MLMC producer for
  1..=64 caller-declared resolution levels with at least two corrections per
  level. It reuses the existing Gaussian/uniform probability-law admission,
  numerical joint-Gaussian factor and physical Philox sampler. The immutable
  plan budget equals `N0 + 2*sum(Nl, l>0)` physical model calls and remains
  capped at one million. Level-major corrections have disjoint sample ordinals;
  every fine/coarse pair receives the identical physical parameter vector.
  A completed fine half-pair survives chunk boundaries, cancellation and clone
  resumption without another fine solve. An interrupted unfinished call retries
  its same level and parameters; its internal cost belongs to the solver.
  Errors and nonfinite physical values/corrections are terminal, with no sample
  skipping or replacement. Completed corrections and call counts remain visible.
  The global estimate appears only after the entire fixed allocation and is
  `sum(mean(Yl))`, with descriptive sampling variance `sum(s_l^2/Nl)`.
  Scaled moment arithmetic is shared with the independent-replicate QMC owner.
  A singleton partial level has undefined dispersion; unrepresentable variance
  remains absent even when its standard error is representable. Optional
  compliance applies the indicator to each physical level before differencing.
  Its finite-sample telescoping probability estimate can leave `[0,1]` and is
  not clipped. Correction samples are not a physical-QoI distribution and
  produce no pooled quantiles or CVaR. All reports remain Estimated. There is
  no automatic level/allocation adaptation, bias/continuum/model-error bound,
  anytime stopping rule, hidden-randomness coupling or durable checkpoint format.
  `tests/product_mlmc.rs` covers a backward-Euler cooling ladder with an exact
  finest-level expectation, independent reconstruction of correction statistics,
  one-level MC equivalence, correlated inputs, paired-call continuation,
  compliance, admission failures and terminal numerical/model refusals.
- `product_pce::PceExecution` admits independent finite Gaussian/uniform
  mixtures or an admitted joint Gaussian law, preserving unknown dependence
  and non-Gaussian correlated-law refusals. Standard-normal and U(0,1) germs
  use the existing Philox seed/kernel/ordinal sampler in declaration order.
  The callback receives the declared physical transformation, also exposed by
  `physical_parameters`; singular covariance and constant marginals require no
  inverse. Uniform values use bounded convex endpoint interpolation, not a
  potentially overflowing interval width. Germs outside [0,1] refuse.
  The envelope is 1..=16 declared parameters, degree 0..=8, <=128 total-degree
  terms, <=65,536 physical calls, and <=16,777,216 training row/term/term
  products. At least twice the basis count is reserved for training; at least
  two disjoint later ordinals remain for held-out validation. Numerical pivot
  checks and the existing `fs-la` R-factor 1-norm condition estimate screen the
  scaled design before callbacks. This floating-point screen is not a certified
  condition-number bound. Uniform inputs do not silently become Gaussian.
  Every paid finite observation survives chunks, cancellation and clone resume.
  Interrupted unfinished callbacks retry identical inputs without consuming an
  ordinal. Model/sampling/fit failures are terminal; no data is replaced.
  Only the full allocation exposes the fitted `ProductPceModel` and summary.
  Its mean, variance and gradients belong to the product surrogate; coefficient variance
  is response variance, not an estimator standard error or confidence interval.
  Unrepresentable variance is absent. Training and held-out RMS residuals and
  held-out mean error are descriptive checks against physics, not error bounds.
  Optional compliance uses held-out physical indicators only, with an empirical
  frequency and descriptive standard error; it does not evaluate the surrogate
  at the threshold or reuse the fitting data. Germ Sobol indices cannot be
  relabeled physical-coordinate indices under correlated inputs. Evidence stays
  Estimated with infinite dispersion because no total error bound is supplied.
  Cancellation polls bracket physical calls and final fitting; bounded design
  construction, QR and diagnostics remain synchronous. No durable checkpoint,
  degree adaptation, automatic method selection or anytime stopping is claimed.
  `tests/product_pce.rs` covers analytical thermal-product and cooling-ODE
  moments, usable surrogate derivatives, joint/singular Gaussian MC sample
  identity, held-out separation, zero uncertainty, chunk/interruption/fit-boundary
  continuation, design admission and terminal physical/numerical refusals.
  `tests/product_pce_model.rs` adds shifted-Legendre orthogonality, endpoint
  derivatives, mixed-law coefficient sensitivity and Gaussian arithmetic
  identity. `tests/product_pce_mixed.rs` adds uniform/mixed physical moments,
  ordinary-MC draw identity, held-out separation and paid-work continuation.
  `MIXED_PCE.md` documents use and the return-type/accessor migration. These
  new tests require native execution; their presence is not a runtime pass.
- Slice-1 scope. The bead's split lanes: seismic machinery
  (Kanai–Tajimi spectra via fs-scenario, response-spectrum CQC fast
  path, IDA fragility curves — needs fs-solid-advanced), e-process
  anytime-valid stopping (fs-eproc integration — every estimate
  under confidence sequences), CVaR/quantile risk functionals
  feeding ASCENT robust formulations, and adaptive MLMC (level
  addition on bias estimates; the ladder here is caller-fixed).
- KL is dense-eigen (fine to ~10³ points); Nyström/randomized
  scaling rides fs-la-randomized when a consumer needs it.
- PCE is regression-only (no sparse grids/projection quadrature);
  sparse-grid construction joins with its consumer.
- `PceModel::sobol_indices` exposes algebraic independent-germ sensitivity
  indices of the supplied surrogate, with no physical-model accuracy guarantee.

## No-claim boundaries (slice 2)

- Direct-model `SobolExecution` evaluates fixed Philox A/B/hybrid designs under
  explicitly independent Gaussian/uniform physical inputs. Main and total
  effects are Jansen variance-ratio estimates and include no confidence interval
  or optional-stopping guarantee. Only a complete predeclared design exposes
  estimates; finite-sample indices are not clipped, and zero sampled variance
  remains undefined rather than implying zero sensitivity.
- `product_shapley::ShapleyExecution` attributes physical QoI variance to
  1..=8 nonconstant Gaussian inputs under explicit Independent or JointGaussian
  dependence. The original Monte Carlo plan budget must equal
  `N*2*(2^d-1)`, with N>=2 and at most one million physical calls. Every proper
  coalition S receives a permuted copy of the original law, admitted under the
  existing numerical PSD and singular-pivot policy before physical work. The
  conditioned coordinates come first in that factor; sharing their normal
  prefix between two otherwise independent draws freezes the physical X_S
  exactly. Callback inputs return to original parameter order and physical
  units. No covariance inversion, physical-coordinate swap, jitter or hidden
  independence assumption substitutes for conditional sampling. Constant
  physical parameters remain in the caller's fixed model so conditioning on
  them cannot reveal an unobserved latent variable.
  Half the mean squared conditional-pair difference estimates
  `c(S)=E[Var(Y|X_S)]`; the empty subset estimates output variance and the full
  subset has zero conditional variance under the fixed deterministic-model
  contract. Each physical effect sums `c(S)-c(S union {i})` with weights
  `1/(d*choose(d-1,|S|))`, normalized by c(empty). These Shapley effects share
  both dependence and interaction contributions; they are not causal effects
  or independent-input Sobol indices. Conditional variance fractions and
  finite-sample effects remain unclipped even when sample noise violates
  monotonicity or [0,1]. The effect sum is an algebraic identity up to rounding,
  not evidence of estimator accuracy. Zero/unrepresentable sampled variance
  leaves effects unavailable after completion, never a false zero sensitivity.
  Shared Sobol compensated reductions and scaled/centered normalization retain
  small changes on large offsets and handle opposite finite extremes.
  Paid calls, including one half of a pair, survive chunks, cancellation and
  clone resumption. Unfinished callbacks retry identical inputs; model/sampling
  failures are terminal and never skip a draw. Only the full allocation exposes
  effects. Evidence stays Estimated with infinite dispersion; no confidence
  interval, optional-stopping rule, durable checkpoint or adaptive subset search
  is claimed. `tests/product_shapley.rs` checks analytical correlated and
  interaction effects, physical conditioning and base-MC identity, independently
  reconstructed variance costs, permutation/affine behavior, paid-call replay,
  admission, undefined variance, unclipped effects and terminal failures.
- `product_importance::ImportanceExecution` executes physical rare-event
  failure probabilities under explicit Independent/JointGaussian Gaussian laws,
  including singular covariance. A fixed, prechosen independent-germ shift mu
  defines q(z)=epsilon*phi(z)+(1-epsilon)*phi(z-mu), with 0<epsilon<=1 and finite
  reciprocal. The separate Philox component stream preserves original normal
  addressing. Zero shift or epsilon=1 retains ordinary-MC input bits and unit
  weights. Physical units, admitted factor and the fixed QoI ceiling are retained.
  Failure means QoI>ceiling. Log-sum-exp yields target/proposal weights; invalid
  configurations and unrepresentable draw weights refuse before model calls.
  Ordinary weighted means are neither self-normalized nor clipped to [0,1].
  Scaled reductions expose descriptive standard error, weighted-failure ESS and
  mean likelihood weight; these diagnostics are not confidence guarantees.
  `assess_failure_probability` sends epsilon*weight*failure in [0,1] to the
  existing sigma=1/2 Gaussian-mixture confidence sequence and rescales by
  epsilon; proposals equal to the target retain the ordinary unit-indicator CS.
  This range-based anytime bound can be much broader than empirical
  rare-event error. Clipping probability bounds never creates convergence.
  Fix proposal/model/threshold/alpha independently of these outcomes; population
  transfer, finite-grid/rounding and solver/model error are not covered. No
  outward certificate, adaptive proposal fitting or durable checkpoint is minted.
  Budgeted chunks, cancellation and cloning retain paid observations; unfinished
  calls retry identical inputs/weights. Numerical/model failures are terminal
  and cannot expose a selected-prefix estimate or confidence. Evidence remains
  Estimated. `tests/product_importance.rs` covers analytic five-sigma events,
  physical correlations/singularity, independently reconstructed likelihood
  moments and CS, MC identity, paid-call resumption and terminal refusals.
- `SobolExecution::checkpoint` / `restore` retain exact ordered observations,
  including partial rows, in bounded `FSSOB001` bytes. Identity binds every
  `UqPlan` field, original evaluation cap, Philox addressing, A/B/hybrid pairing
  and caller-supplied evaluator/model identity. Restore regenerates only sampler
  inputs, never re-evaluates completed physical calls, and reconstructs all
  statistics from retained observation bits. Errors/nonfinite observations are
  terminal and cannot yield resumable prefixes. Completed checkpoints remain
  terminal even when sensitivity normalization is undefined. Checksums detect
  corruption but do not authenticate or validate the producing model; callers
  must bind all fixed inputs and evaluator semantics and trust the source.

- The IDA workhorse is a bilinear SDOF: the fiber-frame nonlinear
  time-history path arrives with fs-solid-advanced (tfz.14, in
  flight) — the fragility MACHINERY is what this slice ships.
- Recorded-motion ingestion preserves supplied acceleration and its clock;
  it does not perform instrument/baseline correction, filtering, resampling,
  multi-component rotation, or automatic free-decay extension. Recorded and
  synthetic responses share the same temporal-resolution limits.
- The CS applies to BOUNDED [0,1] outcomes via Hoeffding
  sub-Gaussianity; release and debug builds both refuse non-finite or
  out-of-range samples before updating the process. The target half-width must
  be finite and non-negative. Unbounded losses need a declared sigma.
- `cvar` is the standard finite-sample empirical CVaR (Acerbi–Tasche): the mean
  over the worst `n·(1−β)` fraction of losses, with a FRACTIONAL weight on the
  boundary order statistic when `n·β` is not an integer. A plain top-`⌈n(1−β)⌉`
  mean under-reports the shortfall (anti-conservative — the wrong direction for a
  risk measure); the fractional weight makes the estimator honest. The
  canonical `fs-robust` implementation uses bounded convex combinations so
  finite constant and mixed-sign extreme samples do not overflow intermediate
  sums. Empty samples, non-finite samples, or a tail level outside `(0,1)`
  return `RobustError`; returning zero risk for an empty loss set would be a
  false certificate.
- Adaptive-MLMC rate fits assume geometric level decay; oscillatory
  correction means defeat the extrapolation (documented, as in the
  classical literature).
- `docs/CERTIFICATE_REGIMES.md` routes long-horizon means, broadband
  observables, and duty-cycle reliability to statistical evidence with the
  exact sampling/dependence/stopping and model-form context. Current UQ
  machinery is thin or staged for those complete routes; neither one simulated
  trajectory nor an empirical estimator alone validates the model, regime,
  population transfer, or rare-event tail.

## Recorded earthquake suites and physical IDA ordinates

`GroundMotionRecord` admits uniformly sampled acceleration with explicit
SI, centimetre/second-squared, or standard-gravity units. Samples are converted
to SI once; signs, the native time step, and N-1 integration intervals remain.
`from_peer_at2` reads supplied PEER/Pacific Engineering four-header-line
acceleration text in g, retaining the event/station/component description.
It accepts labelled NPTS/DT in seconds and E/D exponents, checks the declared
sample budget before allocating, and refuses unsupported units, nonfinite
samples, and count mismatches. Format reference:
<https://opensees.berkeley.edu/OpenSees/manuals/usermanual/761.htm>.

`ida_fragility_from_records` routes each record through the original implicit
bilinear SDOF at that record's own clock. `BilinearIdaModel` supplies the
initial frequency/damping, yield displacement, hardening ratio and strict
ductility-exceedance threshold. `IdaIntensity` selects a dimensionless
multiplier, target PGA, or target pseudo-spectral acceleration (PSA).
PGA/PSA targets are in m/s²; PSA is omega² times peak relative displacement
at the explicitly declared reference period/damping, not peak absolute
oscillator acceleration. Each original intensity is prepared once, and each
physical target scales its record by target/original intensity without
allocating a scaled history. Zero-intensity records refuse normalization.

`RecordedIda` retains the original intensities, intensity-by-record scales
and nonlinear demands, and empirical exceedance fractions. Caller ordering
is preserved; no monotonic response is imposed. The result does not establish
a population sampling law, a confidence sequence, or fiber-frame fragility.
Response starts at rest and covers the supplied duration; a desired decay
tail must be supplied explicitly, and clock refinement remains necessary.

`tests/recorded_seismic.rs` checks format/unit admission, distinct clocks
against independent one-interval equilibria, nonlinear PGA/polarity
equivalence, physical PSA-normalized elastic demands, exact compatibility
with supplied synthetic suites, and an AT2-to-yielded-response SI calculation.

## Continuous-peak spectra from recorded motion

`GroundMotionRecord::linear_response` consumes the SI samples through the
shared exact first-order-hold oscillator and bounded intersample-extremum
search. `linear_response_spectrum` applies that owner to a caller's period
list, preserving order and duplicates. The period-count cap precedes output
allocation, and `maximum_transition_evaluations` is one total budget across
all oscillators and their extremum searches. Cancellation, exhausted limits
and unrepresentable results return no partial spectrum.

Each `LinearSpectrumPoint` retains signed displacement, relative-velocity and
absolute-acceleration peaks, their physical times, final motion and localization
allowances through its embedded `response`. Pseudo-spectral
velocity is omega times peak displacement; pseudo-spectral acceleration is
omega squared times peak displacement. Their localization allowances are
scaled by the same factors. These pseudo-spectral values generally differ
from the true velocity/absolute-acceleration peaks; a critical-damping held-load
test exercises that distinction. All allowances exclude transition/root roundoff and
input/model error. The original record clock and duration are retained;
no resampling or implicit decay tail is added. Existing Newmark PSA and IDA
normalization retain their original semantics.

The recorded-motion tests cover a whole-period interval whose endpoints
hide the true peak, period ordering, SI-unit equivalence, subdivision of
the same forcing interpolant, explicit tail duration, total work limits,
admission and cancellation without changing the record.

### Phase E7 UQ & Reliability Gate (`e7.uq_reliability`, `frankensim-ext-uq-reliability-upgrades-pwui`)

`crates/fs-uq/tests/uq_reliability_e7.rs` and
`tests/e2e/new_domains/contributions/pwui/e7.toml` register the
`e7.uq_reliability` release gate over the landed `fs-uq` owners:
- 5-sigma rare-event `ImportanceExecution` (1-D and correlated 2-D joint
  Gaussian, `< 15%` vs exact `2.8665e-7`, `ESS > 500`, `Color::Estimated`);
- `GaussianCopulaExecution` + `EmpiricalMarginal` separating correlated
  (`rho = 0.85`, `var_ratio > 1.65`) from naive independence (`rho = 0`);
- anytime-valid `assess_bernoulli_compliance` matching
  `fs_eproc::bernoulli::BernoulliMixtureCs`, zero-failure nonzero lower
  uncertainty, bit-exact checkpoint/restore, and `RefusedExecution` on NaN;
- `SobolExecution` additive (`[0.2, 0.8, 0.0]`) and pure-interaction
  (`[0, 0]` / `[1, 1]`) global variance shares (`< 0.05`);
- audited `MlmcExecution` backward-Euler cooling ladder telescoping;
- bitwise BLAKE3 replay and 5/5 hostile typed refusals.



### Certified Submodular OED (`submodular_oed`)

- `select_experiments_certified` accelerates block D-optimal design
  `f(S) = log det(I + sum_{g in S} J_g^T J_g / ridge)` via Minoux (1978) Lazy
  Greedy (`CELF`) + Matrix Determinant Lemma rank-`r` Cholesky marginal gains
  (`O(r n^2 + r^3)`, scalar `ln(1 + ||v||^2)` when `r == 1`, automatic dense
  fallback when `r >= n`).
- Preserves exact selection-order isomorphism with legacy
  `experimental_design::select_experiments`, including lower-index tie-breaking
  inside `gain_screen`, and enforces a fail-closed ULP monotonicity guard that
  triggers deterministic full-round Gram refreshes on any numerical violation.
- Emits `SubmodularOptimalityCertificate` carrying both the Nemhauser–Wolsey–Fisher
  `(1 - 1/e)` floor and the sound data-dependent online modular upper bound
  `OPT <= min_t (f(S_t) + sum of top-K unselected upper bounds)`.
- `select_experiments_budgeted` adds Leskovec–Krause two-pass knapsack lazy
  greedy (`0.5 * (1 - 1/e)` floor + fractional-knapsack online OPT bound).


### Tail-Risk, 1-Wasserstein DRO Dual, Sinkhorn OT, POT-GPD & `fs-opt` Stochastic Bridge (`tail_risk`, `opt_stochastic`)

- `tail_risk::weighted_cvar_with_adjoints` extends canonical Rockafellar–Uryasev
  CVaR to arbitrary normalized weights and emits exact Clarke adjoint weights
  `w_i` (`sum w_i == 1`, `sum w_i * z_i == CVaR`), cross-checked to `< 1e-13`
  against `fs_robust::empirical_cvar` on uniform weights.
- `tail_risk::wasserstein_dro_cvar` implements the Mohajerin Esfahani–Kuhn
  1-Wasserstein DRO dual `CVaR_alpha(P_hat) + (eps * L_Z) / (1 - alpha)` with
  `fs_robust::weakest_color` headline authority propagation (refusing uncolored
  inputs).
- `tail_risk::wasserstein_1d_exact` and `tail_risk::sinkhorn_entropic_ot`
  compute exact 1D `W_1`/`W_2` and log-domain stabilized Sinkhorn–Knopp plans
  under explicit `SinkhornBudget` caps without `exp(-C/eps)` underflow.
- `tail_risk::gpd_tail_certificate` fits Peaks-Over-Threshold GPD via PWM,
  always tagged `Color::Estimated`, failing closed to
  `EmpiricalMaxPlusWasserstein` whenever `N_u < 20` or `xi >= 0.5`.
- `opt_stochastic::StochasticOptRunner` executes `fs-opt` `Expr::Expectation`,
  `Expr::Cvar`, and `Expr::Quantile` nodes via `ReverseProgram` while keeping
  `fs-opt`'s deterministic IR evaluator untouched, aggregating exact adjoint
  gradients on `Expectation`/`Cvar`/`DroCvar` and honestly refusing smooth
  gradients on `Quantile`. `StochasticOptRunner::minimize` drives projected
  Armijo backtracking descent over explicit `design_vars` (disjoint from
  `uncertain_vars`) with optional box bounds, `Cx` cancellation, and
  `StochasticOptError::GradientUnavailable` refusal on `Quantile`. At
  nonsmooth `Cvar`/`DroCvar` tail-switching kinks where backtracking stalls
  within `1e-6 * (1 + ||x||_2)`, deterministic Away-Step Frank-Wolfe projection
  over the local Clarke subgradient bundle computes the minimum-norm tangent
  direction to slide along multi-dimensional creases or certify box-constrained
  Clarke KKT stationarity (`Converged`); smooth `Expectation` stays pure
  projected Armijo.


### Rare-Event Structural Reliability, Failure Attribution & RUL Maintenance Policy (`reliability`)

- `reliability::ReliabilitySpace` binds named physical random variables
  (`Normal`, `Lognormal`, `Uniform`, `GumbelMax`, `WeibullMin`), optional
  Cholesky-validated Gaussian-copula/Nataf correlation matrices (`fs-la`), and
  an explicit PO-24 [`PopulationEvidence`] record (`MeasuredPopulation` with
  `sample_count >= 20` vs `AssumedPrior`, refusing silent population claims).
- `reliability::run_form` (Zhang–Der Kiureghian iHLRF with Armijo merit search)
  and `reliability::run_sorm` (Householder tangent Hessian + `fs-la::eigen::jacobi_eigh`
  Breitung 1984 and Hohenbichler–Rackwitz 1988 curvature corrections) provide
  explicitly `Color::Estimated` single-MPP baselines, refusing curvature
  breakdown (`1 + factor * kappa <= 0`).
- `reliability::run_subset_simulation` implements Au & Beck (2001) adaptive
  subset simulation with component-wise Modified Metropolis–Hastings in
  standard-normal space, reporting exact lag-autocorrelation variance-inflation
  factors `gamma_k`, uncorrelated/upper CoV envelopes, `Series`/`Parallel`
  multi-mode [`FailureModeAttribution`], and BLAKE3 content-addressed receipts.
- `reliability::evaluate_rul_and_maintenance_policy` outputs the complete
  empirical RUL quantile distribution (`min/p05/p10/p25/p50/p75/p90/max`),
  Wilson 95% horizon failure bounds, and a risk-constrained sequential
  `Continue / Inspect / Repair / Retire` [`DecisionErrorReceipt`] with explicit
  false-alarm cost, missed-failure risk, value of inspection, and PO-24 flag.


### Recorded Ground-Motion Data Packs & Refusal-Aware Sequential Fragility (`seismic::recorded_pack`, `frankensim-rc-1109-root-3gc12.29.14`)

- `seismic::recorded_pack::AdmittedMotionPack` admits JSON ground-motion pack
  manifests (`schema = "frankensim.seismic.ground-motion-pack.v1"`) with
  mandatory `pack_id`, `source`, and non-empty `license` fields — refusing any
  pack missing a licence (`RecordedPackError::MissingLicense`) before reading
  payload files.
- Each motion entry requires `id`, `station`, `event`, `component`, explicit
  `units` (`g`, `m/s^2`, `cm/s^2`), `format` (`peer-at2`, `opensees-at2`, or
  `inline`), and explicit `scaling` (`factor`, `pga_g`, or `psa_g` via
  `GroundMotionRecord::linear_response_spectrum`). Declared `blake3` checksums
  are verified fail-closed via `fs-blake3`.
- `AdmittedGroundMotion::scaled_acceleration_m_s2(dt_substeps)` supports exact
  piecewise-linear timestep subdivision (`dt / k`) for temporal convergence
  studies without altering the underlying recorded waveform.
- `SequentialExceedanceTracker` wraps `fs_eproc::GaussianMixtureCs` and tracks
  solver-refused motions (`refused`) openly rather than dropping them, counting
  refusals conservatively in the sequential exceedance upper bound.
