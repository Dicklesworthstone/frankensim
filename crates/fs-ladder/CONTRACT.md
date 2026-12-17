# CONTRACT: fs-ladder

The fidelity-graph and legacy-ladder registry: the shared substrate that the
speculation proposer, query planner, Goodhart guard, discrepancy probes, and
tolerance allocation walk.

## Purpose and layer

Layer L3 (FLUX-adjacent). Pure abstraction with one lower utility dependency:
the safe-Rust, dependency-free `fs-blake3` identity owner. It does not depend
on L6 `fs-plan` or on concrete physics solvers. Those producers are represented
by typed artifact references and resolved through a consumer-supplied trait.

The native v2 model is a graph. Nodes identify model implementations and their
governing model cards. Directed edges are contextual evidence that a target is
more informative than a source for a declared QoI/regime. Cost is orthogonal:
the target may be cheaper, and expense never creates authority. The original
ordered ladder remains supported exactly as a path-graph specialization.

## Public types and semantics

- `axis::{RefinableAxis, ErrorModel, Coordinate, RungRecord}` declare algebraic,
  spectral/tail, operator, residual and statistical axes with actual module
  dimensions, units, QoIs, regimes, residuals and elapsed seconds. `Unknown`
  refuses; there are no authored solver-residual or timing defaults here.
- `axis::evaluate_axis` retains all measurements, records duplicate realized
  resolutions as DEAD, and requires three distinct valid resolutions plus an
  independently named sensitivity fixture. A regime change or malformed rung
  refuses the axis instead of silently dropping it. A flat main-study QoI is
  legal (`Unresolved` order) if the separate sensitivity fixture is informative.
- `convergence::fit_power_law` fits `f0 + C h^p` by deterministic variable
  projection using **all** rungs and their actual, potentially nonuniform
  resolution coordinates. The explicit `AnalysisPolicy` sets the bounded power
  search, fit tolerance, formal-order agreement, adjacent coefficient spread
  and minimum refinement ratio. GCI uses Fs=1.25 and the actual finest-pair
  ratio only when monotonicity and every asymptotic check pass. Zero fine QoIs,
  unresolved, scattered and oscillatory sequences carry no relative GCI.
- Non-algebraic `bound_targets` bind declared bounds to named QoIs with matching
  units on every rung. Other measured QoIs are `ObservedOnly`: a flow residual
  or IR tail cannot silently become an error bound on pitch or spectral level.
- `axis::{CoupledGroup, LadderReport}` require simultaneous joint refinement,
  declared product invariants (such as time step times FFT length), explicit
  deterministic/seed-ensemble declarations, matched single/joint resolutions,
  and signed finest-reference interaction terms. `complete()` means complete
  measurements and interpretation, not that a Q2 accuracy band passed.
  The report retains inputs/outputs in declaration order and hashes its framed
  internal representation with domain-separated fs-blake3. Timings are retained
  and therefore different measured timings intentionally change its identity.
- `axis::compare_equivalence` (IRP M5.5-W2, plan §1.4) compares a detailed and
  a simplified frozen description on raw complex output over a predeclared
  `EquivalenceDomain`. The domain's `Coverage` is either `Sampled` (nested
  sampling rungs, at least three, and lines along one refined coordinate) or
  `Enumerated` (a discrete set listed in full, such as every resonance in a
  band, with no sampling term). The domain also carries an ensemble
  declaration (a seed ensemble refuses pointwise comparison) and model-form
  limitations. It knows no physics.
  - Each side is a `BoundedSolution`. `from_ladder` takes values from the
    finest joint rung of that side's own `LadderReport`, and per-observable
    bounds from `qoi_bound`, which sums the per-axis bounds and the largest
    joint interaction.
  - Bound sources (`BoundSource`):
    - `Gci`: GCI times |finest|, for `Asymptotic` verdicts.
    - `Roundoff`: the flatness threshold `ROUNDOFF_ULPS eps max|y|`, for
      `Unresolved` verdicts.
    - `Declared`: for `Bounded` verdicts.
    - `Spread`: the spread of all admitted rungs, for verdicts with no GCI
      (pre-asymptotic, scattered, oscillatory).
    - `ObservedOnly`, `InsufficientRungs` and `Refused` give no bound, and
      the comparison refuses.
  - Point bounds: `Absolute` uses `|a - b| +- (b_a + b_b)`. `LevelDb` uses
    `|20 log10(|a|/|b|)|` over the moduli intervals, and `Cents` uses
    `|1200 log2(|a|/|b|)|` the same way (for resonance frequencies).
  - Sampling term: at each sampled local maximum of a line, the curvature of
    the nearest three-point stencil gives at most `|u''| H^2/8` above the
    samples. The reported term is the finest rung's, and it is infinite
    unless the last three rungs' terms do not grow.
  - Verdict: `NotEquivalent` when a sampled lower bound exceeds the
    tolerance, `Equivalent` when sampled maximum plus term is within it,
    else `Inconclusive`. `authorizes_omission()` requires `Equivalent` and no
    limitation.
  - The report retains every point bound, the per-rung terms, the per-side
    count of spread-bounded points and the description and ladder hashes,
    and is content-hashed.
- Legacy `ConvergenceEvaluator` delegates to the same power-law arithmetic,
  retains all valid rungs, and preserves its API. Its preexisting color contract
  is retained; new axis reports do not mint Verified authority from a GCI.
- `ModelId`, `ModelCardRef`, `CostModelRef`, `DiscrepancyModelRef`,
  `TransferRef`, `QueryEvidenceRef`, `EdgeId`, and `FidelityGraphId` are
  non-confusable wrappers over exact 32-byte roots.
- `QoiId` and `RegimeAxis` are bounded visible-ASCII semantic names.
- `ClosedInterval`, `QoiSelector`, `ContextClause`, and
  `ContextPredicateSet` encode deterministic QoI/regime predicates. Axes
  inside a clause are conjunctive; clauses are disjunctive. Declaration order
  and exact duplicate clauses are nonsemantic. An empty set is explicit
  unknown, never universal.
- `ValidityDomain` says where an edge comparison has evidence.
  `Informativeness` says where the target is evidenced as more informative.
- `FidelityNode` binds an exact model identity to an exact model-card identity.
- `FidelityEdge` binds source/target, an `fs-plan` cost-model reference, an
  `fs-evidence` discrepancy-model reference, a transfer reference, validity,
  and informativeness. Native self-loops refuse. Legacy embeddings retain the
  old advisory scalar and state discrepancy evidence as `UnknownLegacy`
  instead of inventing an artifact.
- `FidelityGraph` validates card-node closure, owns canonical sorted nodes and
  edges, emits/decodes bounded canonical transport, and exposes a
  domain-separated BLAKE3 identity. Decode refuses unknown schema versions,
  malformed/trailing bytes, noncanonical encodings, and body/identity
  mismatches.
- `QueryContext` binds QoI, exact finite regime coordinates, problem size, a
  seconds budget, and the maximum admitted relative discrepancy.
  `EdgeEvidenceResolver` is the adapter boundary where a higher layer resolves
  the exact referenced cost/discrepancy artifacts. The resolver supplies a
  numeric assessed relative discrepancy (or explicit unknown); the graph
  derives `Adequate`/`Inadequate` against the query tolerance. Resolutions with
  mismatched references are treated as unresolved.
- `best_model_for(start, context, resolver)` selects a reachable contextual
  graph maximum inside budget. A unique maximum is named directly. Multiple
  incomparable maxima remain named as incomparable; cost then model identity
  is an operational replay tie-break only.
- `cheapest_adequate(start, context, resolver)` selects the cheapest reachable
  source only when every applicable pairwise comparison is resolved and
  within the exact query tolerance. Unknown, contradictory, and inadequate
  assessments do not widen into adequacy; multiple cost estimates compose by
  conservative maximum.
- `ModelRecommendation` carries the selected model, predicted cost, exact
  start/QoI/regime/problem-size/budget/tolerance context, edge path, graph
  identity, matched specificity, every considered/resolved edge, unresolved
  edge identities, incomparable maxima, and selection basis.
- `GraphTransfers` generalizes prolongation/restriction to exact graph edges.
- `LadderDescriptor` and `EmbeddedLadderGraph` retain every legacy rung field
  and move each runtime transfer to the corresponding path edge.
- `Rung { index, name, relative_cost, note }` remains the legacy fidelity
  declaration; index 0 is the coarsest rung and the scalar cost is advisory.
- `Transfer` (trait) — `prolongate(coarse) -> fine` (rung k→k+1) and
  `restrict(fine) -> coarse` (rung k+1→k). Consumers supply the operator
  (fs-feec transfer, a correlation model, …).
- `Ladder` — builder `Ladder::new(kernel, base_name, base_cost, base_note)`
  then `.then(transfer, name, cost, note)` per finer rung (keeps
  `transfers.len() == rungs.len()-1` by construction). Query: `rung(k)`,
  `top()`, `bottom()`, `adjacent_rungs(k) -> AdjacentRungs { coarser, finer }`
  (empty in the correct direction at the ends), `prolongate(from, coarse)`,
  `restrict(from, fine)`.
- `LadderRegistry` — `register(ladder)`, `ladder(kernel)`, `kernels()`;
  `cht()` seeds the Proposal-7 conjugate-heat-transfer ladder
  (`correlation-Nu` → `RANS` → `LES`); `cht_graph()` migrates the same
  declaration and transfers into the graph model.
- `Refine1d` — a concrete 1D coarsen/refine-by-2 demonstrator: prolongation is
  linear interpolation (`n → 2n-1`), restriction is injection (`2n-1 → n`), so
  `restrict ∘ prolongate = identity` and `prolongate ∘ restrict` is an
  idempotent projection.
- `LadderError` — `NoSuchRung` / `AtTop` (prolongate at the finest rung) /
  `AtBottom` (restrict at the coarsest rung) / `NoKernel`, each with a teaching
  `Display`.

## Invariants

- Graph node/card identities are exact and unique; every edge endpoint
  resolves before insertion.
- Native edges carry separate cost, discrepancy, transfer, validity, and
  informativeness axes. None implies another.
- Empty validity or informativeness matches no query. Missing, mismatched, or
  nonfinite resolved evidence fails closed.
- Query traversal is bounded by 4,096 nodes and 32,768 edges. Context-specific
  reverse edges may coexist for different QoIs/regimes; the finite
  best-candidate update reaches a deterministic fixed point.
- Canonical graph identity binds schema version, graph/legacy identity,
  model/card identities and labels, exact legacy metadata, every edge
  reference, QoI selectors, interval endpoints by IEEE bits, and canonical
  clause order.
- Rung indices are `0..len`, strictly increasing in a legacy embedding;
  `transfers[k]` bridges rung `k` and `k+1`.
- `adjacent_rungs` returns `coarser = None` at the bottom and `finer = None`
  at the top; out-of-range indices are structured errors, never panics.
- For a consistent transfer, `restrict(prolongate(x)) == x` (bit-exact for
  `Refine1d`).

## Error model

`GraphError` refuses invalid names/numbers/intervals, duplicate axes/nodes/
edges/transfers, missing endpoints/edges/transfers, self-loops, bounded-limit
violations, schema drift, malformed/noncanonical transport, and identity
mismatch. `QueryRefusal` names unknown starts, absent applicable evidence, and
absent adequate evidence. Legacy `LadderError` retains the existing teaching
refusals for out-of-range rungs, boundary transfers, and unknown kernels.

## Determinism class

Fully deterministic for identical graph, context, and resolver outputs. Maps
and clauses canonicalize through `BTreeMap` and canonical byte ordering;
semantically equivalent signed zero normalizes to positive zero. Graph/edge
identities are domain-separated BLAKE3 roots. Query path selection uses total
float order, then exact edge/model identity; every non-epistemic tie-break is
recorded. Rung resolution and `Refine1d` transfers remain pure and
bit-identical on replay (G5).

## Cancellation behavior

None — operations are bounded, synchronous pure functions with explicit
node/edge/clause/axis/transport limits (no `Cx`). The crate does not run
physics solves or fit cost/discrepancy models.

## Unsafe boundary

None. `#![deny(unsafe_code)]` via the workspace lint.

## Feature flags

None.

## Conformance tests

`tests/axis_ladder.rs` (IRP M5.5-W1): G1 manufactured powers 1/2/4 on
uniform and nonuniform ladders (order tolerance 0.02); ASME fine-grid GCI
hand values (relative tolerance 1e-12); oscillatory, scattered, wrong-order,
zero/flat, two-rung, unknown-model, missing-bound and changed-regime refusals;
G3 capped-axis liveness and coupled physical-duration invariants; all-rung
legacy regression; G5 content identity and measured-input binding.
M5.5-W2 additions:
- `equivalence_verdict_three_way`: all three verdicts on a sampled parabola,
  whose curvature terms 0.04, 0.01 and 0.0025 are exact. A spike only the
  finest rung sees gives an infinite term. Also the level-metric bounds.
- `equivalence_requires_both_bounds`: mismatched, negative, non-finite,
  unsourced or mis-united bounds refuse; oscillating rungs are spread-bounded;
  an `ObservedOnly` observable refuses.
- `domain_sampling_cap_three_rungs`: three rungs pass and two refuse, along
  with non-nested rungs, uncovered points, bad lines or coordinates, seed
  ensembles and invalid tolerances.
- `ladder_bounds_follow_axis_verdicts`: the GCI bound is 1.25 times the
  manufactured error, plus the roundoff and declared sources.
- `equivalence_cents_on_an_enumerated_domain`: cents intervals recomputed
  independently, no sampling term, and both verdicts at 1 c and 2.5 c.
- `equivalence_report_identity_and_limitations`.

`tests/ladder.rs` (Proposal 3, 12 cases): total rung ordering; out-of-range
rung structured error; adjacency empty in the correct direction at the ends;
the G0 approximation property (`restrict∘prolongate = identity`,
`prolongate∘restrict` idempotent); prolongate-at-top / restrict-at-bottom
structured errors; registry register/resolve + unknown-kernel error; the CHT
ladder (`correlation-Nu`→`RANS`→`LES`); `Refine1d` degenerate lengths; G5
determinism.

`tests/fidelity_graph.rs` (f85xj.10.1, 16 cases):

- G0 construction refusal for self-loops, missing card nodes, and duplicates;
- G3 identity invariance under node/axis/clause order and duplicate clauses;
- G3 signed-zero canonicalization in interval and query contexts;
- identity movement for QoI, regime-domain, cost, and discrepancy mutations;
- canonical encode/decode, schema/trailing-byte refusal, and edge-root binding;
- a four-node cooling graph selecting different models for mean and maximum
  temperature, including a calibrated cheaper target that outranks RANS only
  in its evidenced context;
- cheapest-adequate pairwise discrepancy selection;
- conjunctive adequacy across every applicable pairwise comparison, with
  contradictory or unresolved evidence refusing;
- explicit unknown informativeness and out-of-domain refusal;
- exact resolver-reference binding;
- refusal to traverse from an over-budget source even when its target is cheap;
- deterministic, visibly operational tie-breaking for incomparable maxima;
- evidence-specificity monotonicity and edge-removal path-depth monotonicity;
- lossless ladder descriptor and transfer embedding; and
- migration of the CHT instance while the original registry keeps working.

## No-claim boundaries

- A finite-rung power-law/GCI study estimates discretization error; it does not
  certify a continuum solution or validate physical realism. The leading-power
  least-squares classification follows the Eça--Hoekstra (JCP 262, 2014)
  approach, not the full multi-power model-selection/uncertainty procedure.
  Missing stability/conditioning maps from an operator or residual norm into
  an acoustic QoI remain explicit `ObservedOnly` measurements. Joint interaction
  terms use the finest available rung as reference, not an exact solution.
  See also NASA/NPARC's grid-convergence tutorial for the constant `E/h^p`
  asymptotic requirement and the Fs=1.25 three-or-more-grid GCI convention:
  <https://www.grc.nasa.gov/www/wind/valid/tutorial/spatconv.html>.
- An equivalence verdict is not a rigorous enclosure.
  - GCI bounds carry Fs = 1.25.
  - Spread bounds assume the rungs contract or vary by roundoff.
  - The sampling term assumes the upper bound is C2 between samples and that
    the finest rungs resolve its narrowest feature. A feature narrower than
    the grid can be missed; a growing term is the only signal of it.
- Typed roots assert exact binding, not truth, provenance, or promotion. In
  particular, current `fs-evidence::DiscrepancyModel` does not yet expose a
  durable native artifact identity; the empirical edge-population successor
  must produce retained canonical discrepancy artifacts before native
  production edges can claim that binding.
- `EdgeEvidenceResolver` output is query evidence supplied by a higher layer.
  This crate verifies exact reference equality and finite costs; it does not
  verify the scientific correctness, freshness, signature, or authority of
  those artifacts.
- A graph edge is contextual comparison evidence, not a theorem that the
  target is globally superior. Multiple maxima remain scientifically
  incomparable even when an operational tie-break selects one.
- The legacy total-order predicate preserves old behavior but carries
  `UnknownLegacy` discrepancy evidence. Its scalar `relative_cost` remains an
  advisory hint, not an `fs-plan` fit and not epistemic rank.
- The graph does not run solves, populate empirical edges, establish cooling
  validation, or integrate `certify_or_escalate`; those remain f85xj.10.2,
  f85xj.10.3, and f85xj.10.4.
- `Refine1d` is a 1D demonstrator, not a production multigrid transfer. Real
  per-kernel operators are injected.
- `LadderRegistry::cht` injects `Refine1d` on BOTH edges. It makes the CHT
  ladder's SHAPE real -- three named rungs, cost hints, working adjacency --
  and establishes nothing about a coupled solve, a RANS rung, or a physically
  meaningful transfer. A maturity or readiness score must not be read off its
  existence; that inference was a live overstatement in `fs-wedge`'s
  `kernel-maturity` rationale until bead f85xj.5.7 corrected it.
  `LadderRegistry::cht_with` and `cht_ladder_with` are the injection points a
  real consumer uses. `fs_airflow::conjugate::SegmentRefinementTransfer` is the
  one this workspace ships: it moves per-segment wall temperatures over a
  retained air path and preserves the air-side outlet and heat rate exactly
  under refinement, a statement `Refine1d` cannot make about the anonymous
  scalars it interpolates.
- The `RANS` and `LES` rungs remain declarations. Their `relative_cost` hints
  (40x and 2000x) are unmeasured, and cannot be measured, because no solver
  implements those rungs. The bottom rung's cost is likewise a hint: a
  conjugate correlation-rung solve costs one inner conduction solve per outer
  iteration, which the consumer measures, not this crate.

## Phase E6 `ModelCrosswalk`, `FidelitySheaf`, and `ProofCarryingMachineTwin` (`e6.crosswalk_router`, bead `frankensim-ext-fidelity-crosswalk-t2td`)

- `crosswalk_sheaf::evaluate_model_crosswalk` measures exact naturality defects on
  declared conserved quantities and QoIs between two model representations with
  explicit lifting/projection artifact references and unit-match admission; it
  carries `CROSSWALK_LOCAL_NO_CLAIM` and never claims global equivalence.
- `crosswalk_sheaf::solve_fidelity_sheaf` assigns locally admissible models over
  operating-regime/spacetime cells via `FidelityGraph`, detects overlap glueing
  `SheafObstruction`s when adjacent models fail crosswalk budgets, escalates
  obstructed cells deterministically along admitted graph edges (or refuses
  fail-closed), and strictly enforces evidence monotonicity (`ColorRank` of any
  routed output or glued overlap may never exceed its weakest input rank).
- `crosswalk_sheaf::audit_router_trajectory` and `compare_router_vs_fixed_fidelity`
  enforce minimum-dwell / switch-rate anti-thrashing guards and adjudicate
  compute-cost savings at bounded decision error against a fixed-fidelity replay.
- `crosswalk_sheaf::ProofCarryingMachineTwin` retains content-addressed geometry,
  material posterior, controller, model graph, sensor history, crosswalks,
  unresolved discrepancies, acyclic claim provenance with downstream-only
  invalidation on `ingest_measurement`, and value-per-cost OED experiment ranking.
- Canonical Phase E6 release gate: `crates/fs-ladder/tests/fidelity_crosswalk_e6.rs`
  (`e6_crosswalk_router_end_to_end_gate`, manifest `tests/e2e/new_domains/contributions/t2td/e6.toml`).
