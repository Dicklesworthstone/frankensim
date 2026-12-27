# CONTRACT: fs-assimilate

Data assimilation as a living belief (plan addendum, Proposal 11): checked
sensor readings produce a content-addressed posterior candidate for a proposed
regime. Assimilation itself does not claim experimental validation.

## Purpose and layer

Layer L4 (inference/UQ). Depends on `fs-evidence` (`Color` and
`ValidityDomain`), `fs-exec` (explicit `Cx`, mode, stream identity, and
budgets), `fs-ivl` (outward-rounded PSD admission certificates), and the
in-tree `fs-blake3` identity primitive. This is the checked, deterministic
linear-Gaussian core of weak-constraint assimilation.

## Public types and semantics

- `Belief` — a Gaussian state belief with private state. `new(..., &Cx)`,
  `scalar`, `diagonal(..., &Cx)`, and `validate(&Cx)` return `Result`;
  admission requires a non-empty finite mean and a finite, square, symmetric,
  positive-semidefinite covariance within the `MAX_DENSE_STATE_DIM` v0
  envelope. `mean` and
  `covariance` expose read-only slices; `component_mean` and `variance` are
  bounds-checked.
- `diagonal_belief_invocation_resources(dimension)` returns the checked typed
  work, poll, cost, evaluation, conservative live-memory, and retained-output
  grant for diagonal construction. `Belief::diagonal_budgeted(..., &Cx,
  &mut ChildBudget)` consumes only that affine parent-issued grant.
- `Observation` — a private, checked scalar reading
  `value = operator·state + noise`. `Observation::new` rejects empty, all-zero,
  and non-finite operators; non-finite readings; non-positive noise; and
  malformed instrument leaf identities.
- `point_sensor(component, dim, value, instrument_noise, instrument) -> Result`
  — the REGISTRATION-FREE observation (`operator = e_component`), rejecting
  zero dimensions and out-of-range components.
- `scan_observation(..., registration_var, ...) -> Result` — adds a finite,
  non-negative registration variance to strictly positive instrument noise and
  rejects overflow of the total (R8).
- `misfit(&Belief, &[Observation], &Cx) -> Result<f64, AssimError>` —
  `Σ (h·mean − y)² / r`; empty sets and non-finite arithmetic are refused.
- `assimilate(&Belief, &Observation, &Cx)` / `assimilate_all(&Belief,
  &[Observation], &Cx)` — scalar Kalman fusion. Aggregate fusion uses canonical
  observation-content order, not caller order. Aggregate admission enforces
  `MAX_DENSE_OBSERVATIONS` and the multiplicative
  `MAX_DENSE_UPDATE_CUBIC_WORK` envelope before sorting or updating.
- `RobustObservation` — a private-state record constructed as available,
  missing, censored, saturated, or delayed. Pathology constructors validate
  instrument identity through the checked `Observation`, finite thresholds and
  ranges, saturation-at-endpoint, and positive sensor time constants.
- `ObservationBatch::new(records, covariance, &Cx)` — a checked robust batch.
  Covariance rows belong, in declaration order, only to available records;
  instrument identities must be unique; each diagonal must exactly equal the
  corresponding checked scalar observation variance; and the matrix must be
  finite, exactly symmetric, interval-certified PSD, and then strictly
  Cholesky-positive. The dense correlated dimension is capped at
  `MAX_CORRELATED_OBSERVATIONS = 256`.
- `ObservationBatch::independent(records, &Cx)` — explicitly declares mutually
  independent Gaussian measurement noise for present ordinary, censored, and
  saturated records. Each record retains its checked scalar noise variance.
  Ordinary readings are assimilated first; threshold events follow in
  canonical operator/threshold/noise/instrument order. Known shared calibration
  or correlated censoring requires a different model and must not be erased by
  this declaration.
- `assimilate_observation_batch(&Belief, &ObservationBatch, &Cx) ->
  RobustAssimilation` — excludes missing readings, returns a no-posterior audit
  for unsupported pathologies, delegates an exactly diagonal ordinary usable
  batch to `assimilate_all` without changing its observations, and
  Cholesky-whitens a correlated batch before updating its retained UD factor.
  `ObservationAudit` retains every instrument disposition, the
  effective observation degrees of freedom, terminal `BatchOutcome`, and a
  domain-separated receipt. A refused result cannot expose a partial posterior.
- Independent threshold updates use Gaussian-prior conditional mean and
  covariance formulas. The returned `Belief` represents those moments of a
  generally non-Gaussian conditional distribution. A single event is labeled
  `AcceptedCensoredMoments` or `AcceptedSaturatedMoments`; multiple events use
  sequential Gaussian moment closure and the corresponding
  `Accepted*MomentApproximation` dispositions.
  `ObservationAudit::uses_sequential_moment_approximation()` exposes that
  distinction. A clipped lower endpoint means `y <= lower`, an upper endpoint
  means `y >= upper`, and equal endpoints refuse because direction is ambiguous.
- `FiniteDifferenceSettings::new(relative_step,
  max_standardized_innovation)` — checked positive finite policy for
  scale-aware central differencing and the local innovation gate.
  `NonlinearObservationSpec::new(...)` binds a checked scalar reading, noise,
  instrument, caller-declared nonlinear model identity, and those settings.
- `linearize_nonlinear_fd(&Belief, &NonlinearObservationSpec, predict, &Cx)` —
  on success evaluates the supplied scalar model exactly
  `1 + 2 * state_dimension` times, retains the actual representable plus/minus
  states and model values in `FiniteDifferenceProbe` records, and constructs a
  local affine `Observation` only when
  `|reading - h(mean)| / sqrt(H P H^T + R)` is within the declared gate.
  `NonlinearLinearization` retains the prediction, innovation, local variance,
  standardized innovation, Jacobian row, probes, disposition, and
  domain-separated receipt.
- `assimilate_nonlinear_fd(...) -> NonlinearAssimilation` — routes an admitted
  affine observation through the established scalar `assimilate` updater.
  `DemotedLargeInnovation` exposes neither an affine observation nor a
  posterior; demotion is an audited no-publication result, not a failed
  Gaussian update.
- `nonlinear_assimilation_invocation_resources(...)` and
  `assimilate_nonlinear_fd_budgeted(...)` — the typed composition boundary for
  one nonlinear FD update. The parent seals conservative probe, receipt,
  Joseph-workspace, poll, output, and one-evaluation capacity before execution;
  the borrowed child owns deadline and cancellation polling through final
  publication. Demotion uses the admitted envelope but publishes no posterior.
- `nonlinear::iterated::IndependentMeasurements` — one fixed batch of up to
  256 readings with explicitly independent positive squared residual scales,
  unique instruments, and a caller-declared model identity. A model callback
  returns the predictions and physical-coordinate Jacobian together, or an
  explicit `OutsideDomain` trial refusal. Analytic, AD, and adjoint Jacobians
  are accepted through the same callback; their correctness remains the
  model owner's responsibility. Gaussian assimilation interprets the scales
  as observation-noise variances; Huber fitting uses nominal residual scales.
- `nonlinear::iterated::CorrelatedMeasurements` — the same bounded, uniquely
  identified nonlinear rows with a fixed full Gaussian observation covariance.
  Construction reuses robust linear assimilation's exact-symmetry,
  interval-PSD, and strict-Cholesky admission. The noise factor is prepared
  once; singular or unresolved covariance refuses without diagonalization or
  jitter. A model row may have zero local sensitivity.
- `nonlinear::iterated::assimilate_iterated` — prior-whitened, damped
  Gauss–Newton estimation using the existing UD observation and square-root
  prediction kernels. Every proposal starts from the original prior, so
  iteration does not repeatedly count the same data. `IteratedSettings` bounds
  accepted steps, all model evaluations, and line-search halvings. Only
  `IteratedOutcome::Stationary` publishes a local Gaussian approximation;
  iteration/evaluation limits and stalled searches retain the last accepted
  state, objective trace, and content receipt, with no posterior.
- `nonlinear::iterated::assimilate_correlated_iterated` — the same damped
  estimator with joint correlated likelihood. Both the residual vector and
  every Jacobian column are solved through the retained noise factor on every
  model evaluation. Shared calibration covariance therefore participates in
  the proposal, actual objective, gradient, and final local covariance.
- `nonlinear::iterated::HuberLoss::new(transition)` — an explicit finite,
  positive transition in standardized residual units. The loss is quadratic
  inside that threshold and linear beyond it; the caller owns the transition
  and residual scales.
- `nonlinear::iterated::fit_huber_iterated` — a robust regularized fit of
  `IndependentMeasurements` using the original Gaussian prior. Root-weighted
  IRLS proposals use the existing factor solver; actual Huber loss and score
  control line search and stationarity. `IteratedAssimilation::huber_loss()`
  retains the declared loss, and `downweighted_rows()` identifies original
  measurement indices outside the quadratic region at the last accepted state.
  These are influence diagnostics, not sensor-failure certificates. Every
  outcome, including `Stationary`, has `posterior() == None` because the IRLS
  proposal curvature is not a calibrated posterior covariance.
- `assimilate_colored(&Belief, &[Observation], regime_param, lo, hi, &Cx) ->
  AssimilatedPosterior { belief, color, misfit_before, misfit_after }` — a
  read-only, regime-tagged **estimated candidate**. Access is through getters.
- `colored_assimilation_invocation_resources(...)` returns the checked typed
  grant and conservative payload envelope for a colored update.
  `colored_assimilation_invocation_resources_for_shape(...)` derives the same
  envelope from state dimension, observation shapes, and `ExecMode`, allowing a
  parent to seal admission before constructing a validated belief.
  `assimilate_colored_budgeted(..., &Cx, &mut ChildBudget)` reserves that
  envelope before temporary allocation, accounts the whole update through the
  same non-cloneable child, and publishes retained output only on success.
- `assimilate_colored_with_shared_poll_quota(..., &Cx, &mut u32)` is the
  compositional seam for a parent workflow that owns one monotonically
  decreasing poll slice. It rejects a supplied slice above the ambient quota;
  a raw counter does not authenticate provenance or prevent caller reissue.
- `AssimError` — structured invalid-state, dimension, bounds, identity,
  empty-input, noise, covariance, innovation, and non-finite-computation
  refusals. It implements `Display` and `Error`.
- `factor::FactorBelief` — a Gaussian belief carried in `U D U^T` factor
  form (unit upper `U` packed by rows, exactly non-negative `D`), built by
  `diagonal` or by `from_belief`'s backward-recurrence factorization with
  exact zero-pivot handling. `variance` reconstructs one component in
  `O(n)`; `to_dense_covariance` is the `O(n^3)` oracle-lane reconstruction.
- `factor::assimilate_scalar(&FactorBelief, &Observation, &Cx) ->
  FactorAssimilation` — the production scalar substrate (bead sj31i.37):
  the Thornton-Bierman UD measurement update, `O(n^2)` per scalar
  observation with `4n` flat fallible scratch, PSD by construction, no
  square roots. The dense Joseph updater is not consulted on this path.
- `factor::ContractionReceipt` — the executable per-update evidence:
  `ContractionState::{Certified, Refuted, Unresolved}`, computed and
  interval-enclosed innovation variance, maximum pivot ratio, first
  expanding pivot, prior/posterior measurement-direction variances with
  the identity enclosure, the checked `MisfitVerdict`, and a
  `scalar-contraction:v1:<64 lowercase hex>` identity binding the prior
  factor, the observation, and the verdict.
- `factor::verify_factor_assimilation(&Belief, &Observation,
  &FactorAssimilation, &Cx) -> IndependentCheck` — the independent
  checker: dense Joseph oracle comparison, independent innovation-variance
  and measurement-identity recomputation, `CheckVerdict::{Verified,
  Discrepancy}`.
- `factor::assimilate_belief_scalar_checked` — the composed no-mock lane:
  factor, stable update, independent check.
- `factor::emit_checked_assimilation_log` — one bounded `fs-obs`
  conformance event per checked assimilation carrying dimension, method
  identity, conditioning indicators, contraction/misfit/checker
  dispositions, planned work, the receipt root, and the no-claim reason;
  the emitted line is validated against the wire schema.
- `factor::scalar_factor_work_estimate(dim)` — checked construction,
  update-with-receipt, and checker work totals for parent admission
  sealing.
- `factor::forecast::LinearDynamics` — checked finite discrete transition,
  affine offset and independent zero-mean process noise in UD form. `predict`
  performs a Gaussian time update through right Givens rotations of square-root
  columns, without dense covariance formation or subtraction. The factor state
  dimension remains bounded by 256; work is cubic and scratch is quadratic,
  fallible, and polled through one cumulative work accountant. Exact zero
  directions require no jitter; unrepresentable nonzero pivots refuse.
- `groups::stream::SharedNoiseStream::forecast_physical` — evolves the physical
  state while retaining the static nuisance posterior and learned cross terms.
  The posterior, increasing time frontier, and source/result-bound history
  publish atomically. Observation replay protection survives; existing sensor
  plans become stale. New observations are assumed current, not backdated.
  The process-noise independence and discrete dynamics are model assumptions,
  not inferred truths or certified continuous-flow bounds. See
  `SHARED_NOISE_STREAM.md` and `tests/factor_forecast.rs`.
- `factor::forecast::NonlinearDynamics` and
  `SharedNoiseStream::forecast_physical_nonlinear` — extended-Kalman prediction
  through an actual vector-valued discrete model. Caller-provided absolute
  component steps define central differences; exactly `1+2*n` model calls occur
  on success. The directly evaluated `f(mean)` is retained without subtracting
  and restoring a large affine offset. The existing square-root kernel
  propagates `J P J^T + Q`, including learned physical/nuisance cross terms.
  The nuisance posterior remains static. Numerical/hash work and model-call
  checkpoints share one cumulative forecast accountant; model-internal work
  remains the callback's responsibility under its supplied `Cx`. Stream
  history preparation retains its existing separate scope. Invalid shapes,
  unrepresentable probes, callback-domain errors, non-finite outputs and
  cancellation publish no state, time, history, or replay changes. The history
  binds the model/noise/step declaration and actual probe values. This local
  Gaussian approximation does not compute exact nonlinear moments, certify
  smoothness or derivative accuracy, select steps, or authenticate callback
  code. Units, process-noise independence and model truth remain caller
  assumptions. See `examples/nonlinear_cooling.rs` and
  `tests/factor_forecast.rs`.
- `dimensioned::DimensionedBelief` / `dimensioned::DimensionedObservation`
  — the dimensionally typed front door (bead sj31i.7.3) binding
  `fs_qty::inference` schemas to the checked belief/observation carriers:
  covariance and information entry dimensions are derived mechanically
  from the state schema, operator columns carry `reading - state(i)`,
  noise variance carries the squared reading, innovations and residuals
  inherit the reading, gains carry `state(i) - reading`, and affine
  absolute-temperature state slots are refused through linear operators
  until explicitly converted to differences.
- `dimensioned::assimilate_dimensioned` — runs the production scalar
  updater under the bound schema, verifies the weighted misfit
  dimensionless by schema algebra, and returns the posterior with a
  `dimensioned-assimilation:v2:<64 lowercase hex>` receipt identity.
  The v2 domain binds the ordered state schema, the reading's canonical
  `QuantitySpec` (including kind and value form), PSD admission policy
  version, length-framed execution mode, canonical observation record and
  exact prior and posterior means and covariances. V1 omitted the reading
  schema and prior bits. Reproducing v2 requires the original inputs.
- `groups::GroupedBatch` — shared calibration/registration covariance
  modeling (bead sj31i.16): every record carries a bounded `RowId` (a
  repeated row refuses at admission; a repeated record is never a new
  experiment), `SharedSource` declarations name latent common-mode errors
  with finite non-negative variances, and the batch covariance is derived
  mechanically — diagonal entries carry each record's total variance
  (independent noise plus every shared source it belongs to, matching the
  robust batch's noise-authority rule) and off-diagonal entries carry the
  shared terms. Per-record instrument identities namespace to
  `instrument@row` so replicate readings keep unambiguous row ownership.
- `groups::assimilate_grouped` — delegates to the checked whitening batch
  path and returns the grouped posterior, the naive independent-update
  posterior (the comparison that exposes spurious N-fold information), the
  derived covariance, and a `grouped-assimilation:v1:<64 lowercase hex>`
  receipt. `GroupedBatch::common_mode_floor` computes the exact grouped
  posterior variance of a shared direction under an identical-operator
  cluster — the floor repeated readings cannot beat.

## Invariants

- Checked `Belief` and `Observation` values cannot be mutated into malformed
  states through the public API.
- At the external belief-admission boundary, covariance validation is an
  `O(n^3)` diagonal-pivoted Schur-complement certificate after dimensionless
  correlation scaling, with exact zero-variance-row handling. Every 2-by-2
  principal minor is first checked by an exact comparison of the input `f64`
  values as binary-rational products, so a sub-ULP negative determinant cannot
  be rounded onto the correlation boundary. One- and two-dimensional PSD
  inputs, including exact rank-one singular matrices, are thereby decided
  exactly. For active dimension three or greater, every scaled entry and Schur
  update also carries an outward-rounded `fs-ivl::Interval`; admission requires
  every pivot enclosure to be finite and wholly positive. A rounded positive
  point pivot is never authority. Singular PSD boundaries, sufficiently
  ill-conditioned strictly SPD matrices, and unresolved indefinite cases are
  refused with
  `CovarianceCertificationUnresolved`, distinct from a certified indefinite
  principal minor, rather than tolerance-clamped into a PSD claim or falsely
  described as indefinite.
- The scalar Kalman covariance update uses Joseph form
  `(I-KH)P(I-KH)^T + KRK^T`, computes one triangle and mirrors it for bit-exact
  symmetry, then passes the result through the same full validator as an
  externally supplied `Belief`. It does not silently clip eigenvalues or
  correlations. The checked dense implementation is `O(n^3)`.
- The factor scalar update (`factor::assimilate_scalar`) is the
  Thornton-Bierman UD measurement update: `f = U^T h`, `g = D f`,
  `a_j = a_{j-1} + f_j g_j` with `a_0 = R`, `d'_j = d_j a_{j-1}/a_j`, and
  an in-place column update of `U` derived from the inner rank-one
  downdate `D - g g^T / a_n = U~ D' U~^T` (symbolically verified for
  n = 2, 3 against the direct expansion and differentially tested against
  the dense Joseph oracle across deterministic priors). It is `O(n^2)`
  per scalar observation and PSD by construction (`d'_j >= 0` exactly, or
  the update refuses).
- In exact arithmetic, `d'_j = d_j a_{j-1}/a_j <= d_j` per pivot and
  `P_prior - P_posterior = (P h^T)(P h^T)^T / a_n` is rank-one PSD. The
  receipt enforces the point pivot law on computed values, requires the
  outward-rounded interval alpha chain to be finite and wholly positive,
  and requires the interval enclosure of the exact identity
  `h P' h^T = (h P h^T) R / a_n` to contain the computed posterior
  measurement variance. `Certified` needs all three; a decisive breach is
  `Refuted`; indecisive enclosures are `Unresolved`, which advertises no
  contraction. Outward-rounded interval pivot ratios are never used to
  certify: a one-ULP outward nudge would make even exact-zero steps
  straddle 1.
- The misfit monotonicity law is a checked diagnostic (`MisfitVerdict`)
  with a computed arithmetic error envelope, not a prose assertion.
- Factor-path allocation is fallible (`try_reserve_exact` ->
  `AllocationRefused`), the work plan is checked before work begins, and
  polling follows the same scalar strides as the dense path.
- Dimensioned observations require representable noise variance, operator
  column and gain dimensions at construction. Before arithmetic the operator
  must match the prior's complete ordered state schema. A length mismatch
  returns `AssimError::DimMismatch`. An equal-length schema substitution
  returns `AssimError::Dimensional` with both schema identities. Pressure
  and stress, for example, share dimensions and have distinct meanings.
  The posterior retains the prior schema exactly. Both misfit passes, the
  update and receipt hashing share one admitted work and poll budget.
  Receipt hashing charges the header and canonical observation bytes plus
  `16(n+n²)` bytes for both beliefs and polls at the identity-hash stride.
- Grouped batches make correlation structure explicit data: row identities
  are unique per batch, shared-source memberships are declared and used
  exactly, the covariance diagonal is the per-record total variance, and
  the common-mode floor is the exact grouped posterior variance of the
  shared direction under an identical-operator cluster
  (`v_post = (1/v0 + S1/(1 + sigma_c^2 S1))^-1`, `S1 = sum_i
  1/sigma_i^2`). Zero common variance recovers the independent limit;
  dominating common variance leaves the prior nearly intact.
- In exact arithmetic, fusing valid observations cannot increase component
  variances and the batch posterior cannot increase the weighted measurement
  misfit. Floating results are checked for finiteness, not interval-certified.
- `assimilate_all` and `misfit` canonicalize the complete observation records,
  making results bit-stable across input permutations while retaining duplicate
  readings and therefore their multiplicity.
- Scan noise is instrument noise plus non-negative registration variance; point
  sensors carry no registration term.
- Aggregate APIs reject empty or oversized observation sets. Dense update APIs
  additionally reject `observation_count * state_dimension^3` above the public
  work envelope before canonical sorting, identity materialization, or Joseph
  updates. Instrument and regime-axis identities use `fs-evidence`'s bounded
  leaf grammar; regime bounds must be finite and ordered.
- State and observation dimensions are capped at `MAX_DENSE_STATE_DIM` before a
  linear-size input can trigger quadratic dense allocation. The cap is 256 for
  this synchronous `O(n^3)` v0 core.
- A robust batch has one observation-noise authority. Its covariance diagonal
  and the available scalar observations' `noise_var` values must be bit-equal
  after signed-zero canonicalization. Unique instrument identities make
  covariance-row ownership unambiguous. The PSD certificate is the same
  interval-backed admission used by `Belief`; the additional strict Cholesky
  gate refuses singular PSD and unresolved positive-definite cases because
  whitening requires an invertible factor.
- Missing records contribute no synthetic value and reduce effective degrees
  of freedom. Censored and saturated records require an explicitly independent
  batch. Delayed records, ambiguous clipping, and threshold records in a
  general covariance batch refuse the complete publication boundary:
  otherwise-available records are reported as withheld, and no partially
  assimilated belief escapes. Unobserved placeholder values do not enter the
  threshold update or its canonical ordering.
- Robust audit receipts use
  `robust-observation-audit:v1:<64 lowercase hex>` and bind the prior, ordered
  records and pathology metadata, complete observation covariance,
  dispositions, terminal outcome, and published posterior if present.
  Explicitly independent batches use `robust-observation-audit:v2` and bind
  their noise, ordering, and moment policy; the general covariance constructor
  retains the v1 identity. Threshold covariance is formed as the existing
  Joseph conditional covariance plus a nonnegative rank-one residual term,
  then revalidated through the existing PSD gate. A differentiated Laplace
  continued fraction retains rare-tail conditional standard deviation until
  physical scaling, avoiding both subtraction of nearly equal moments and
  premature variance underflow. This numerical tail evaluation is not
  interval-certified.
- A nonlinear central-difference probe for component `i` requests
  `relative_step * max(1, |mean_i|)` and refuses unless binary64 addition and
  subtraction produce two distinct finite states, each distinct from the
  linearization point, whose difference is also finite and positive. The
  derivative denominator is the difference between those actual retained
  states, not twice the nominal step. Non-finite base or probe predictions and
  non-finite derivatives are typed refusals.
- Nonlinear admission is fail-closed. An admitted local model publishes
  `H = finite_difference_jacobian` and affine value
  `reading - h(mean) + H·mean`, so applying that observation at the
  linearization point preserves the original innovation. A disposition outside
  the declared standardized-innovation gate publishes no `Observation`; the
  wrapper consequently cannot publish a posterior. A linear scalar model with
  exactly representable probes reduces exactly to the existing linear updater.
- Nonlinear receipts use
  `nonlinear-fd-linearization:v1:<64 lowercase hex>` and bind the complete
  prior, reading, noise, instrument, caller-declared model identity, finite-
  difference and gate settings, prediction, innovation and variance, Jacobian,
  every actual probe value, and disposition. The arbitrary callback itself
  cannot be authenticated by this crate.
- Iterated Gaussian updates minimize
  `0.5 z^T z + 0.5 sum_i ((y_i-h_i(m+Lz))/sigma_i)^2`
  with the original prior factor `P=L L^T`. Exact null directions stay fixed;
  no jitter is introduced. Accepted trials satisfy Armijo sufficient decrease
  against this original objective. Stationarity means the infinity norm of
  its whitened gradient meets the caller's threshold; a small step alone does
  not qualify. The returned covariance is the Gauss–Newton curvature
  approximation at the accepted Jacobian, transported through `L` and admitted
  through the existing PSD gate. It is computed once from the original prior.
  `iterated-nonlinear:v1:<64 lowercase hex>` binds the prior, ordered batch,
  numerical settings, every evaluated state and returned model/Jacobian
  (including rejected trials), stopping outcome, accepted trace, and posterior.
  For correlated batches, `R=C C^T` replaces the scalar division by a triangular
  solve: the measurement objective is `0.5 ||C^-1(y-h(m+Lz))||^2`, and the
  transformed Jacobian is `C^-1 H L`. The same original `R` and prior are used
  throughout. `iterated-correlated:v1:<64 lowercase hex>` additionally binds
  the full declared covariance and whitening policy in a separate domain.
- Huber fitting minimizes `0.5 z^T z + sum_i rho_delta(r_i)` for independently
  standardized residuals `r_i=(y_i-h_i(m+Lz))/sigma_i`, where
  `rho_delta(r)=r^2/2` inside `|r|<=delta` and
  `delta*(|r|-delta/2)` outside. The actual gradient is
  `z - J^T psi_delta(r)`, with `J=H L / sigma` and
  `psi_delta(r)=clamp(r,-delta,delta)`. Each proposal scales residuals and
  Jacobian rows by `sqrt(min(1,delta/|r|))`, with weight one at zero, before
  solving against the original standard prior. The root weight is formed
  before physical scaling so its square need not be representable. The
  surrogate quadratic is not used as the accepted objective, stationarity
  criterion, or covariance authority. `iterated-huber:v1:<64 lowercase hex>`
  binds the transition, explicit independent/no-posterior policy, inputs,
  model evaluation trace, stopping outcome, accepted state/trace, and final
  downweighted indices in a separate receipt domain.
- The candidate's `Color::Estimated.estimator` is
  `assimilation-candidate:v4:<64 lowercase hex>`. Its BLAKE3 input uses typed
  length framing and binds the full prior, canonical observation multiset
  (including operator, reading, noise, instrument, and multiplicity), and
  proposed regime. The identity is deterministic, collision-resistant, bounded,
  delimiter-unambiguous, and changes with every bound semantic field.
- Candidate identity v4 additionally binds PSD admission policy
  `exact-2x2-interval-schur:v1` and its numeric policy version, execution mode, logical stream
  identity (all four `StreamKey` fields), every ambient budget field (deadline
  presence/value, poll quota, cost-quota presence/value, and priority), the
  effective poll-quota slice, every component of the checked work plan, and
  poll policy `fixed-stride:v3` with scalar stride 256, record stride 16,
  canonical-comparison byte stride 1,024,
  and identity-hash byte stride 1,024. The work plan itself has no separately
  claimed public “v4” version.
- For state dimension `n`, observation count `m`, canonical record sizes `b_i`,
  `b_max = max(b_i)`, and `L = ceil(log2(m))`, preflight accounts exactly for
  observation validation `m(n+4)`, record materialization `sum(b_i)`, canonical
  merge ordering `2m + mL + mL*b_max`, and each misfit pass
  `m(2n+4)`. An updating call also accounts for the prior clone `n+n^2`, each
  Joseph update `n^3+6n^2+8n+2+(n(n+1)/2)(n+1)`, and each PSD revalidation
  `n^3+6n^2+2`; colored calls add the exact bounded canonical-identity byte
  count. All sums/products are checked before work begins.
- Dense belief validation separately declares `6n+8n^2+n^3` scalar units.
  `misfit` enables one misfit pass without update/hash; plain assimilation
  enables update without misfit/hash; colored assimilation enables two misfit
  passes, update, and hashing. Successful data-dependent paths may consume less
  than the declared fail-closed bound.
- Typed planners retain logical work and abstract cost in distinct dimensions
  with equal numeric values, declare one scientific evaluation, and compute
  poll and byte envelopes before an affine child can spend. Diagonal memory
  covers the retained belief plus active-index, row-descriptor, scaled-cell,
  and pivot-column PSD workspace. Colored assimilation memory covers retained
  output and regime-row payload; canonical records, record descriptors, order
  and merge-scratch indices; old/new belief overlap; Joseph vectors/matrices;
  and PSD revalidation workspace. Output is a separate retained capacity.
- Budgeted entry points charge work, cost, evaluation, every poll, memory, and
  output to one borrowed `ChildBudget`. Scientific failures are latched into
  the parent invocation receipt. Unused capacity returns only when the child
  is consumed by `finish`; this crate cannot clone, increase, or reissue the
  parent authority.
- Candidate dispersion is `+infinity`, the shared explicit no-spread-claim
  sentinel. No API in this crate directly constructs `Color::Validated`.

## Error model

Structured `AssimError`; valid public calls return refusals rather than indexing
panics. Empty/ragged/indefinite/unresolved/non-finite beliefs, malformed observations,
invalid identities and regimes, non-positive or non-finite noise, dimension
mismatches, oversized aggregate count/work requests, degenerate innovations,
and finite-input arithmetic overflow are refused. `WorkPlanOverflow`,
`WorkPlanExceeded`, `PollQuotaExceedsAmbient`, `InvocationBudget`,
`BudgetRefused`, `AllocationRefused`, and `Cancelled` distinguish planning, accounting,
compositional-quota, typed invocation, ambient-budget, checked-allocation,
and observed-cancellation failures; no partial belief/candidate is returned.
Ambient-path entry points (bead sj31i.6) admit `cx.budget()` plus the
preflighted work plan through `fs_exec::AdmittedBudget` before any work:
an already-expired deadline (`Budget::ZERO` included), a deadline on a
context without an ambient time source, or a plan exceeding the cost quota
refuses at admission; deadline and poll quota are enforced at every
checkpoint (cancellation takes precedence) and each advanced work unit
charges one cost unit. Poll exhaustion is a typed
`BudgetRefused(PollsExhausted)`, no longer conflated with `Cancelled`. Scientific preflight and domain refusals are latched fail-closed into
the invocation. Allocation failure remains
Rust's process-level behavior inside the admitted public resource envelope.
Preflight checks both retained covariance and temporary interval-certificate
matrix byte shapes before the initial checkpoint.
Robust-batch errors additionally distinguish covariance row/shape/finite/
symmetry/noise-authority failures, certified non-PSD input, unresolved PSD
certification, strict Cholesky failure, duplicate instrument identity, and
invalid pathology metadata. Robust covariance certification and the delegated
posterior update use the existing admitted core paths. The bounded Cholesky,
whitening, and audit-framing wrapper has cancellation checkpoints but does not
yet expose a separate typed invocation resource planner.
Nonlinear errors additionally distinguish invalid finite-difference/gate
settings, an unrepresentable perturbation, a non-finite model evaluation, and a
non-finite Jacobian coefficient. A large but finite standardized innovation is
a successful typed demotion rather than an error. The budgeted nonlinear wrapper
charges its parent-issued child before allocation and latches scientific
refusals into that child; a refusal, deadline, or cancellation publishes no
partial linearization or posterior.

## Determinism class

Deterministic for a fixed execution manifest: fusion, misfit, candidate
identity, and posterior are pure functions of semantic inputs. Observation
permutation is canonicalized, so it does not change result bits or identity.
Duplicate observations are retained.
Changing the canonical schema or numerical algorithm requires a candidate
identity version/domain bump.
For robust batches, declaration order is semantic because it owns covariance
rows. Reordering records requires the matching row/column permutation; v1 does
not claim bit-identical Cholesky rounding or receipt identity across such
equivalent permutations. Replay of the same ordered batch is deterministic.
For nonlinear finite differences, state-component order fixes probe evaluation
and Jacobian order. Replay is deterministic only when the supplied callback is
a pure deterministic implementation of the declared `model_id` under the same
binary64 implementation/toolchain manifest. The crate cannot enforce callback
purity or prove that two callbacks sharing an identity are equivalent.
Iterated batches likewise retain declaration order for model and Jacobian rows.
Their replay guarantee requires the same deterministic callback and execution
manifest; there is no cross-toolchain or measurement-permutation bit guarantee.
For correlated batches, permuting readings requires the same covariance
row/column and model-output/Jacobian-row permutation. This preserves the
statistical problem, without a bitwise Cholesky or receipt equivalence claim.

## Cancellation behavior

Synchronous and cancellation-aware. Long-running public APIs perform bounded
shape/work-plan admission before taking an explicit `Cx` checkpoint, then poll
before numerical work and before publication and within bounded scalar, record,
comparison-byte, and hash-byte tiles. Poll-quota exhaustion and
`Cx::checkpoint` cancellation return exact completed/planned logical work and
publish no partial result. The shared-quota seam supports a parent-owned
invocation ledger but cannot authenticate the raw counter it receives.
The budgeted forms instead poll their child authority, which checks an absolute
clock and the originating cancellation gate before consuming each poll. They
do not publish typed output after a deadline, cancellation, resource, or
scientific refusal.
Robust construction polls before admission, at each Cholesky row, and through
the reused PSD validator. Correlated whitening polls at each observation row;
audit hashing polls at each record and matrix row and once before finalizing.
Assimilation polls again before returning a result, so no posterior or audit is
published after an observed cancellation.
Nonlinear linearization polls before the base evaluation, before each
component's two probes, and before receipt publication. The wrapper polls again
after the scalar update and before publishing its result. The budgeted form uses
the same boundaries through the child invocation authority, so its deadline and
cancellation cannot be bypassed by the inner scalar update. A model callback is
one bounded synchronous evaluation and cannot be interrupted from inside this
crate; callers needing finer cancellation must implement it inside their
callback.
The iterated driver checks cancellation before and after each model evaluation,
within its linear algebra and hashing, and before final publication. One
cumulative driver accountant precharges conservative allowances for reused
factor kernels. The callback owns its internal numerical work, memory, and
intra-evaluation polling; the driver caps calls, including rejected trials.
The iterated API does not yet expose a typed child-resource composition seam.

## Unsafe boundary

None. `#![deny(unsafe_code)]` via the workspace lint.

## Feature flags

None.

## Conformance tests

`tests/assimilate.rs` (Proposal 11, G0/G3/G4/G5): mean shift and variance
reduction;
misfit reduction; point-versus-scan noise; exact permutation stability; honest
estimated color and bounded identity; empty/ragged/non-finite/indefinite belief
refusals; checked indexing and point-sensor bounds; malformed observation and
instrument refusals; scan-noise failures; empty aggregates; regime failures;
delimiter-collision and multiplicity identity probes; finite-input overflow;
strict rejection of near-boundary negative curvature; Joseph-form replay of a
cancellation-induced invalid-posterior counterexample; seeded randomized
post-update validation; dense-state, observation-count, and multiplicative-work
resource admission; deterministic replay; pre-cancel/final-publication
cancellation; exact quota sweeps through validation, ordering, update, PSD,
hash, and commit; hostile maximum-work cancellation; shared-quota depletion;
typed planner shapes, equality of validated-belief and pure shape preflights,
affine budgeted diagonal/colored execution, and receipt integrity; and
execution-mode, every budget field, every stream field, work, and poll identity
binding.

`tests/robust.rs` (bead `f85xj.12.4`, G0/G3/G4): exact replay of the existing
diagonal update; missing-record exclusion and effective-DOF accounting;
audited no-posterior refusals for censored, saturated, delayed, and all-missing
batches; correlated-noise posterior difference from a naive diagonal update;
posterior invariant revalidation; covariance PSD/noise-authority/identity
refusals; pathology metadata validation; and pre-cancellation.

`tests/censored.rs`: independent Gaussian integral references for both tails
and multivariate cross covariance; central/continued-fraction switch and rare
events through a standardized threshold of `1e8`; clipping/event equivalence;
placeholder exclusion; ordinary-before-event ordering; explicit sequential
approximation labels; deterministic permutation behavior; unchanged general
covariance refusal; delay/ambiguous-clip refusal; unit rescaling; and
cancellation, cost, and poll-budget refusal.

`tests/nonlinear.rs` (bead `f85xj.12.4`, G0/G3/G4): exact reduction of a
dyadically probed linear model to the established scalar updater; actual
finite-difference probe retention; deterministic replay and model-identity
receipt sensitivity; nonlinear polynomial Jacobian recovery; large-innovation
demotion with no affine observation or posterior; malformed policy and identity
refusals; non-finite model/Jacobian and unrepresentable-step refusals; exact
callback count; and pre-cancellation.

`tests/iterated.rs`: reduction to the established affine Gaussian update;
independent nonlinear objective solution; line-search domain handling;
correlated and singular prior behavior; explicit numerical-limit outcomes;
model-shape/Jacobian refusals; deterministic replay; and cancellation before
and after model evaluation. `examples/nonlinear_calibration.rs` fits a cooling
rate and shared thermometer bias from a synthetic observation batch, then
marginalizes that same uncertain bias into a correlated observation model.

`tests/iterated_correlated.rs`: correlated affine reduction to the established
linear update; diagonal-noise agreement; common-mode uncertainty retention;
measurement/covariance permutation; nonlinear estimation; constant-reference
channels; covariance refusal; and atomic cancellation/stopping boundaries.

`tests/iterated_huber.rs`: contaminated affine-location fit against an analytic
optimum; nonlinear fit against an independently solved score equation; actual
objective descent; downweighted-row diagnostics; quadratic-region agreement
with Gaussian fitted states; loss-bound replay identity; no-posterior behavior
at stationarity and numerical limits; and atomic cancellation. Private Huber
unit tests cover the piecewise loss/score, both transition signs, non-finite
refusals, representable losses despite overflowing intermediate squares, and
root weights whose squared values underflow.

`tests/factor.rs` (bead `sj31i.37`, G0/G1/G2/G3/G4/G5): hand-computed one- and
two-component goldens; dense-Joseph oracle differential across deterministic
priors up to dimension 17 with independent-checker verification; exact
pointwise variance non-expansion; rank-singular prior handling with exact zero
retention; ill-conditioned and deep-subnormal adversarial cases that must not
falsely refute; factor round-trip reconstruction; deterministic receipt
identity and input sensitivity; analytic repeated-low-noise variance recursion;
a high-dynamic-range metrology battery across ten decades of variance; state
permutation metamorphism; zero-quota cancellation without partial output;
checked work-plan estimates; and bounded schema-valid structured log emission.

`tests/assimilate.rs` dimensioned battery (bead `sj31i.7.3`): bit-exact match
with the production update under a bound schema; shape/operator-length
refusals; mechanical H/R, gain, covariance, and information dimensions;
affine-temperature traps and the difference-conversion route. G0/G3/G4/G5
also cover derived-unit overflow, equal-dimension state substitution,
reading-kind changes, distinct priors rounded to the same posterior,
deterministic replay and quota exhaustion at entry or during receipt hashing
(bead `sj31i.36`). `tests/robust.rs` adds the two-channel batch
covariance-dimension algebra case and the sj31i.16 shared-calibration battery: exact common-mode
floor bounds on replicated readings with the naive update exposed diving
below the floor, exact independent and dominating-correlation limits, typed
duplicate-row and source-declaration refusals, symmetric PSD derived
covariance with permutation-stable posteriors, idempotent replay identity,
and clean pre-cancellation.

## No-claim boundaries

- v1 is the LINEAR-GAUSSIAN assimilation with linear observation operators;
  full weak-constraint 4D-Var over a nonlinear forward model uses Proposal 1's
  CERTIFIED adjoints (adjoint-certs) and is the fuller deliverable — this crate
  is the Kalman/Gauss-Newton core.
- The robust covariance constructor does not implement correlated censored or
  clipped likelihoods. The explicitly independent path implements conditional
  moment formulas for one Gaussian-prior threshold event, and labeled
  sequential Gaussian approximations for multiple events. Neither path claims
  an exact non-Gaussian posterior distribution. Temporal augmentation for
  delayed sensors and sparse/shared-factor covariance
  beyond the dense cap remain separate work. A time constant is retained as
  metadata but is not a delay correction.
- The independent Huber fitter does not estimate residual scale or contamination
  probability, authenticate outlier labels, or publish a Gaussian posterior.
  Its IRLS matrix is a proposal device, not the true Huber Hessian or a
  calibrated covariance. Correlated robust likelihoods, scale estimation,
  and calibrated uncertainty for robust fits remain separate work. Applying
  a componentwise Huber loss after arbitrary correlated whitening would make
  the model depend on the whitening basis, so the Huber entry point accepts
  only explicitly independent measurements.
- The finite-difference observation v1 seam is one local linearization,
  not `fs-ad` automatic differentiation, a derivative
  certificate, or a nonlinear-posterior accuracy guarantee. It does not select
  or adapt the step, compare multiple steps for truncation/roundoff stability,
  prove model smoothness, retain an AD authority, or authenticate callback code.
  Its standardized-innovation threshold is caller policy for local demotion,
  not a validity certificate, calibrated hypothesis test, outlier likelihood,
  convergence criterion, or `Color::Validated` promotion. The separate iterated
  API checks local stationarity and objective decrease, without certifying a
  local/global minimum, nonlinear posterior accuracy, or derivative validity.
  Its callback may supply an analytic, AD, or adjoint Jacobian, but this crate
  does not construct or authenticate one. Automatic Jacobians, typed child
  planning for iteration, temporal augmentation, and calibrated full-rig replay
  remain separate work.
- The observation covariance gate certifies PSD using the crate's existing
  bounded interval policy, then requires a successful binary64 Cholesky factor
  for whitening. This is not a condition-number certificate, an exact
  correlated-posterior proof, or authority for covariance/calibration
  provenance. Singular PSD covariance is refused rather than pseudoinverted.
- `effective_dof` counts scalar readings and threshold events incorporated;
  it is not a statistical rank, residual degrees-of-freedom estimate, or
  likelihood-complexity certificate.
- The robust audit receipt is content-addressed replay evidence, not an
  authenticated calibration, ledger admission, or experimental-validation
  receipt. The wrapper's Cholesky/whitening/hash work has no typed child-budget
  planner yet.
- `Color::Estimated` is deliberate. Consuming calibrated measurements does not
  by itself prove model-form validity in a regime. Promotion to
  `Color::Validated` requires an external admission boundary that verifies
  calibrated dataset provenance, retained validation evidence, and an
  authenticated authority. No generic authenticated validation capability is
  currently owned by this crate, so it exposes no promotion API.
- The semidefinite admission check uses outward-rounded intervals to certify
  the signs of the particular scaled-elimination pivots it admits. This is not
  a complete PSD decision procedure, an eigenvalue enclosure, or a theorem
  about conditioning, and it can return `CovarianceCertificationUnresolved`
  for a mathematically singular PSD matrix, a sufficiently ill-conditioned
  strictly SPD matrix, or an indefinite matrix whose sign it cannot resolve.
  Public admission requires a successful certificate, not merely mathematical
  positive semidefiniteness. The
  Joseph update and other Kalman arithmetic remain floating-point and are not
  interval-certified. No ambiguous or negative pivot is tolerance-clamped into
  an admitted zero pivot.
- The dense v0 state cap is a resource contract, not a scientific limit. Larger
  states require a future sparse or matrix-free implementation with explicit
  memory budgets and tile-boundary cancellation rather than raising this cap.
- The observation operators are SUPPLIED restriction-map rows; deriving them
  from the sheaf's trace maps is fs-geom's. The registration variance accepted
  by scan observations is likewise a caller-supplied, separately calibrated
  variance. The current fs-asbuilt residual RMS is a global fit diagnostic,
  not transform covariance, and MUST NOT be passed as that variance. A typed
  fs-asbuilt covariance or spatial-uncertainty handoff remains future work.
- Ledgering the update onto the per-regime model-form posterior (Proposal 3's
  maps), authenticating calibration receipts, and admitting a validated claim
  are fs-ledger/fs-package integration work; this crate produces the estimated
  candidate and proposed validity domain.
- The factor substrate (bead sj31i.37) is the independent SCALAR lane:
  correlated batches, whitening, joint calibration/registration covariance,
  and block QR are bead sj31i.64 scope, not claimed here. The dense Joseph
  path remains the production path of `assimilate`/`assimilate_all`; the
  factor path is a separate public API and does not reroute existing callers.
- A `Certified` receipt certifies the computed update's contraction evidence
  — point pivot law, decisive positive interval innovation chain, and the
  interval-enclosed measurement-direction identity — not a theorem about an
  arbitrary producer, conditioning guarantees, or `Color::Validated`. An
  `Unresolved` verdict is an honest no-claim, not a failure.
- The independent checker's dense-oracle agreement tolerance is a computed
  scale heuristic (fixed multiple of epsilon times magnitude and dimension);
  a `Verified` verdict means agreement within that stated tolerance, not a
  proof of bitwise equivalence.
- The dimensioned receipt binds the declared schemas and numeric update.
  It cannot authenticate the instrument, identify a sample or calibration
  split, or establish that the schema describes the physical system. A lower
  in-sample misfit provides no independent validation. Contraction claims
  require the factor lane's executable receipts.
- Logical-work totals and fixed poll strides are accounting/cancellation
  semantics, not claims about instructions, wall-clock time, allocation peaks,
  pause/resume state, deadline/cost enforcement, drain latency, or a
  200-microsecond cancellation bound. G5 is same-process replay for a fixed
  implementation/toolchain manifest, not cross-ISA bit stability.
- Typed planner byte counts are conservative semantic payload envelopes, not
  allocator-overhead or process-RSS measurements. `CostUnits` is abstract and
  is not a wall-time, currency, or energy certificate. A planner describes a
  grant but does not itself admit an invocation; the parent `fs-exec` issuer
  owns admission, deadline/capability/accuracy identities, and the terminal
  receipt.


## KM7.2 Commercial-Kitchen Closed-Loop Nightly Assimilation (`kitchen`)

Module `fs_assimilate::kitchen` adds deterministic closed-loop nightly equipment
assimilation and hierarchical dish-family conformal pooling on top of the core
Joseph Kalman updater (`assimilate`) with zero additional crate dependencies:

- **Hard Input Quarantine (`TrustTier::Authoritative` ONLY):** Admits only primary
  physical commercial-kitchen measurements (`WalkInTempProbe`, `DoorReedSwitch`,
  `CompressorCtClamp`, `CarrierTempRhLogger`, `UsbPassScaleWeighReceipt`,
  `KdsTimestamp`, `AirlockedTextureTempFlag`). Any `TrustTier::Derived` or
  `TrustTier::Simulated` record is hard-refused with
  `AssimilationError::DerivedInputForbidden`. Records timestamped after
  `calibration_end_epoch_s` are hard-refused with
  `AssimilationError::HoldoutBoundaryViolated`.
- **Mandatory Positive Process-Noise Floor (`Q > 0`):** Every sequential parameter
  update injects strictly positive `Q_k * dt_hours` prior to Huber-weighted Joseph
  Kalman assimilation across the 9 kitchen equipment parameters
  (`EquipmentParameterKind::ALL`), preventing covariance collapse.
- **Hierarchical Studentized Dish-Family Conformal Pooling (`P3-C05`):** Pools
  studentized residuals `|r_i| / sigma_hat_family` over a 28-day rolling window,
  returning valid finite bands when `ceil((1 - alpha) * (N + 1)) <= N` (solving
  cold-start starvation across `4 dishes x 3 obs = 12 >= 9` at 90% coverage) and
  honestly returning unbounded `+inf` bands below the finite-sample threshold.
- **Drift Detection & Automatic Demotion (`M3 -> M2`):** Emits structured alerts
  and demotes site maturity (`M3 -> M2`) when 14-day rolling coverage falls below
  `(1 - alpha - 0.05)` or rolling innovation residuals shift `> 2.5 sigma`, while
  flagging `recompile_surrogate_pack_required` when a posterior mean lies further
  than the threshold from the value the surrogate in use was compiled with
  (`surrogate_mean`, by `surrogate_shift`; the baseline when the caller states no
  other, and no alert for a parameter the surrogate does not take, `None`).
- **Age of a calibration:** `calibration_expiry_utc` is `None` when the operator
  stated none; no date is assumed. A run asked for a time (`as_of_utc`) after the
  stated expiry carries a `CalibrationExpired` alert and is demoted `M3 -> M2`.
  `ProcessNoiseFloor::std_after` gives a parameter's standard deviation some hours
  after its last reading (`sqrt(std^2 + Q_k * hours)`).
- **No-Claim & Non-Promotion Boundaries:** All outputs carry `Color::Estimated`,
  explicit `calibration_window_utc` and the stated expiry, Law V-L16 OEM
  screening, and `PreOperationalDesignScreen / NoRegulatoryCertification`.

## Identifiability-Gated Joint Parameter/State/Discrepancy Inference (`joint_inference`, `f85xj.12.6`)

- **Claim**: `run_identifiability_gated_joint_update` (`#![forbid(unsafe_code)]`,
  zero `.powi`) solves the augmented linear-Gaussian MAP update over
  `z = [theta_params, x_state, delta_discrepancy]` and adjudicates update
  admission across three fail-closed gates: (1) noise-weighted parameter vs
  discrepancy collinearity identifiability (`Allowed`, `Constrained`,
  `RefusedConfounded`); (2) strictly disjoint held-out validation RMSE +
  `error_absorption_detected` refusal (when calibration improves while held-out
  worsens); and (3) `fs_evidence::coverage::verify_empirical_coverage` on
  posterior predictive bands plus physical `param_bounds` enforcement. Emits a
  permutation-invariant BLAKE3 `JointUpdateReceipt`.
- **No-claim**: Even an admitted, identifiable joint update caps at
  `Some(ColorRank::Estimated)` (`None` / `NoClaim` when refused or confounded);
  improved calibration misfit never overrides confounding or held-out degradation.
