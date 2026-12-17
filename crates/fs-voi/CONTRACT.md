# CONTRACT: fs-voi

Value-of-information and active validation: the strategic layer deciding what
information to acquire next — spend where it can CHANGE A DECISION.

## Purpose and layer

Layer L4 (decision/optimization). The Gaussian decision algebra uses an
in-house normal CDF (`erf`) backed by `fs-math::det::exp`, rather than platform
libm; the requirement-resolution adapter depends on the lower-layer
`fs-evidence` verdict and action-taxonomy types. Pure, deterministic.

## Public types and semantics

- `Uncertainty { numerical, statistical, model }` — `total_std` (quadrature),
  `dominant` component.
- `DesignEstimate { name, mean, uncertainty }` — an Evidence-carrying objective
  estimate (minimizing).
- `ranking_flip_probability(chosen, other)` — `P(other actually better)` (Φ).
- `decision_posture(&[DesignEstimate])` — best, runner-up, flip probability.
- `expected_opportunity_loss(&[DesignEstimate])` — full-menu estimated
  opportunity loss used for the global robustness gate.
- `top_two_evpi_surrogate` + `top_two_evpi_surrogate_by` — closed-form top-two
  action-ranking surrogate and its allocation-free accessor form. Non-finite
  means are skipped and equal-mean ties break toward the lower index; this
  surrogate must not make a full-menu robustness claim.
- `ActionKind` (Surrogate / Simulate / Refine → numerical; Sample → statistical;
  Test → model) + `Action { name, kind, target_design, reduction, cost }`.
- `action_value(&[DesignEstimate], &Action) -> ActionValue` — the EVPI reduction
  per cost; ~0 for a decision-irrelevant target. A zero-cost action with
  positive decision value has infinite value-per-cost; negative or non-finite
  costs are not recommended.
- `UnknownResolutionCandidate` +
  `recommend_unknown_resolutions(&ComplianceVerdict, &[…])` — binds supplied
  `ActionValue` records to the exact engineering source they can resolve and
  ranks them independently for every `FlippingUnknown`. The output retains the
  source, named gap, required flip magnitude, and either the highest
  decision-value-per-cost action or an explicit `RecommendedEvidence::Unpriced`
  fallback carrying the lower-layer taxonomy suggestion. Ineligible action
  values are ignored; deterministic ties prefer lower cost and then the
  lexicographically smaller action id.
- `recommend(&[…], &[Action], stop_threshold) -> Recommendation` — the best
  decision-value-per-cost action, or STOP when EVPI ≤ threshold.
- `heuristic_choice(&[…], &[Action])` — the uncertainty-proportional baseline
  ([M]) VOI must beat.

## Invariants

- ESTIMATOR-vs-DECISION: an action on a design outside the decision boundary
  buys ~0 EVPI reduction, however uncertain that design is.
- STOP is returned exactly when the current EVPI ≤ the stop threshold (a robust
  decision), never prematurely below it.
- When the decision-boundary uncertainty is MODEL-dominated, a model-reducing
  action (Test) beats a statistical one (Sample) — decision-aware escalation.
- Ranking-flip probability is the Gaussian `Φ` of the standardized mean gap.
- Non-finite means are excluded from top-two boundary selection so malformed
  estimates cannot displace finite decisions; if fewer than two finite means
  remain, no decision boundary is reported.
- Requirement recommendations exist only for verdict-flipping unknowns. A
  binary verdict produces no acquisition actions, candidates for unrelated
  sources cannot cross-attach, and absence of a positive comparable cost model
  stays visibly unpriced.

## Error model

Total functions; no panics (degenerate zero-σ cases handled explicitly).

## Determinism class

Fully deterministic: every quantity is a pure function of the estimates +
actions.

## Cancellation behavior

None (synchronous pure functions).

## Unsafe boundary

None. `#![deny(unsafe_code)]` via the workspace lint.

## Feature flags

None.

## Conformance tests

`tests/voi.rs` (23 cases): ranking-flip probability vs separation; full
opportunity loss zero when robust / positive when close + posture; the
high-variance third-alternative falsifier (surrogate ~0, full material, no
robust STOP); two-design full-vs-closed-form agreement to quadrature
resolution; full dominates the surrogate on every menu (incl. the three-way
exact tie against the order-statistic constant); permutation invariance;
dominated alternatives contribute nothing; a seeded deterministic Monte Carlo
oracle within its confidence bound; near-√MAX uncertainty composition stays
finite end to end; bitwise power-of-two scale equivariance across ~120 orders
of magnitude; subnormal menus; information on a decision-irrelevant design is
worthless; STOP for a robust decision; VOI beats the uncertainty-proportional
baseline; model-fidelity escalation; zero-cost per-cost ranking; invalid-cost
refusals; non-finite mean exclusion; determinism; semantics-version lock.
The requirement seam additionally covers a named contact-resistance unknown
selecting the better-priced sensor campaign, unrelated-source exclusion,
unpriced fallback, the empty recommendation set for a binary verdict, and the
lower-cost/action-id tie law.

## No-claim boundaries

- v2 (bead sj31i.5): [`expected_opportunity_loss`] includes EVERY alternative
  via a survival-product quadrature (`E[min] = L + ∫ Π S_j`) at a fixed
  [`EOL_QUADRATURE_PANELS`]-panel Simpson rule with `12σ` tail truncation. It
  is an ESTIMATED value: quadrature resolution is `(U−L)/panels`-scale
  curvature error, NOT a certified enclosure, and menus mixing deviation
  scales wider than ~2 orders of magnitude inside one window are resolved at
  the coarsest scale. The renamed [`top_two_evpi_surrogate`] survives only as
  an action-ranking baseline and must never gate a global robustness claim.
- Uncertainty composition and pairwise deviation sums are overflow-safe scaled
  norms; power-of-two rescaling of a menu is bitwise-exact through the full
  evaluator.
- Objectives are treated as Gaussian; heavy-tailed / correlated estimates are a
  refinement.
- Action cost models are SUPPLIED (fs-plan-models); this crate arbitrates value
  per cost. Sequential-decision validity (fs-eproc) and the HELM planner
  consuming the rankings are downstream integrations.
- `recommend_unknown_resolutions` does not derive a compliance-decision value
  from the flip magnitude. Its `ActionValue` inputs must already come from a
  decision model appropriate to the requirement and candidate action. It
  performs deterministic arbitration only; it neither certifies the supplied
  values/costs nor claims that the winner is physically sufficient to resolve
  the unknown. Missing comparable models remain `Unpriced`.
- `reduction` is the fractional uncertainty cut an action achieves; calibrating
  it from real action outcomes is later work.


## KM7.2 Commercial-Kitchen Decision-Directed Active Sensing Planner (`kitchen_sensing`)

Module `fs_voi::kitchen_sensing` combines full multi-alternative
`expected_opportunity_loss` EVPI over per-family `unknowns.tsv` uncertainty bounds
with `fs-tropical` critical-path schedule slack to schedule weekly T-1 station
crew measurements:

- **Hard Crew-Burden Ceiling (`V-L9`):** Never emits more than
  `MAX_WEEKLY_PROMPTS = 3` prompts per week (`InvalidConfig` if caller requests
  `> 3`).
- **Global `STOP` Gate:** Uses full-menu `expected_opportunity_loss` (never the
  top-two surrogate) to emit `SensingPlanDecision::Stop` (`0` prompts) whenever
  total weekly `EOL < $25/wk` (configurable threshold).
- **Schedule-Slack Gating & Positive-Net-Value Ranking:** Defers candidates whose
  station lacks sufficient tropical schedule slack (`schedule_slack_minutes <
  required_measurement_minutes`) or whose EVPI reduction does not exceed crew
  measurement labor cost, ranking remaining candidates deterministically by
  slack-weighted EVPI per dollar.
- **No-Claim Boundaries:** All outputs carry `Color::Estimated`,
  `PreOperationalDesignScreen / NoRegulatoryCertification`, and Law V-L16 OEM
  brand screening.
## Discrete model selection and measurement value

`finite::value_now` maximizes the supplied expected utility over all actions.
`finite::evsi` enumerates all possible outcomes of one declared measurement.
For each outcome it returns its marginal probability and the action to take
after observing it. Ties select the lowest action index. An impossible outcome
has probability zero and no posterior action. Utilities may be negative.
Measurement cost is supplied in utility units and is subtracted once to form
the net value. EVSI and EVPI are gross gains.

Finite semantics v1 accepts 1–256 hypotheses, actions and outcomes per axis.
Every prior and conditional likelihood row must have finite entries in [0,1]
and total mass within 1e-12 of one. Admitted rows are normalized. A missing
row, nonfinite utility, negative or nonfinite cost, or numerical range
failure returns a typed refusal. This synchronous evaluator uses bounded
scratch space linear in the number of hypotheses and outcomes.

The calculation compares actions by their weighted utility differences.
Summing gains over the current action avoids subtracting large common utility
levels. An unchanged decision gains exactly zero. A policy that achieves the
best payoff in every possible underlying state receives the perfect-information
value. The finite sum uses floating-point arithmetic; the returned gross gain
is bounded by EVPI. This version has its own semantics number and leaves the
Gaussian estimators and their stopping policy intact.

## Decision-priced sensor placement and experiment-design optimization (`sensor_design`)

Module `fs_voi::sensor_design` (bead `frankensim-extreal-program-f85xj.12.7`,
semantics v1) prices candidate sensor placements, material characterizations,
mesh refinements, and bench tests directly by expected decision value (EVSI)
minus installation and operating cost:

- **Correlated twin assimilation:** Exact Gaussian Kalman Schur updates over
  linearized observation operators `H_c` and SPD noise covariances `R_c`,
  supporting optional cross-candidate correlations `R_SS` so redundant or
  correlated sensors cannot be double-counted (non-SPD combinations refuse).
- **Exact decision value:** Routes every rank-1 update or two-alternative
  decision through exact Frazier–Powell–Dayanik Knowledge Gradient
  (`crate::knowledge_gradient`) and compresses higher-rank `M >= 3` menus onto
  their active orthonormal difference subspace using deterministic antithetic
  normal integration built exclusively on `fs_math::det` (zero `libm`).
- **Constraints, honest STOP, & governance:** Enforces accessibility,
  total/wiring/power budgets, mutually exclusive mounting slots, evaluation
  caps, cooperative cancellation (retaining evaluated incumbents), and bounded
  inline JSONL logs with untruncated domain-separated BLAKE3 trace/receipt
  digests. Reports indistinguishable runner-up designs within
  `indistinguishability_tol` and emits honest `Stop` verdicts when the decision
  is already robust, no feasible candidates exist, or cost dominates EVSI.
- **Calibration hook:** `evaluate_calibration_outcome` compares realized
  boundary-uncertainty reduction and standardized innovation z-scores against
  planner predictions (`WellCalibrated` / `Overconfident` / `Conservative`).
- **No-claim boundaries:** Every receipt carries `Color::Estimated`; a selected
  design is a budgeted recommendation under linearized Gaussian assumptions,
  NOT a certified global optimum or guaranteed physical observability.
- **Conformance tests:** `tests/sensor_design_oed.rs` (8 cases covering
  thermocouple A-vs-B estimator-vs-decision separation, unified menus, null
  STOP gates, correlated double-counting refusal, non-SPD 3-way refusal,
  slot/wiring/power constraints, indistinguishable ties, zero-cost handling,
  exhaustive-vs-greedy multi-rank comparison, permutation/unit-scaling/dominated
  metamorphic checks, budget/cancellation/log-pressure incumbent retention, and
  realized-vs-predicted calibration + hostile refusals).

