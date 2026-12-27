# CONTRACT: fs-govern

The addendum's governance as machine-readable data: the design principles
(P1–P8), the governance rules, the nineteen proposals (with kill metrics +
owning beads), the original Part V runtime risks (R1–R10), the distinct
expansion-program risks (PR-001–PR-012) — each with a CI-gateable completeness
surface — plus the EXECUTABLE one-bet-per-lane admission state machine
(`lanes` module, bead rjoq.6) and the generated requirement-to-evidence
registry (`traceability` module, bead
`frankensim-ext-traceability-ledger-ziso`).

## Purpose and layer

Layer UTIL. Pure data + audit, with `fs-blake3` for canonical content
identities, `fs-evidence` for the shared E09 claim/evidence taxonomy, and
`fs-wedge` for the ratified wedge audit. Encodes the doctrine, proposals,
original ten runtime risks, and twelve expansion-program risks, audits that nothing
survives unmeasured (design principle P8 / Governance Rule 2), and enforces
the one-active-unproven-mechanism-per-independently-falsifiable-proof-lane
rule as an atomic, replayable admission ledger. It also owns the pure typed
source registry and fail-closed generator for the extension charter's B1–B14
and RQ-* requirement-to-evidence catalog, plus the Phase 0B-C descriptive
support/threat graph and deterministic allocation-candidate planner.

## Phase 0B-A evidence-contract algebra (`evidence_contract` module)

`AUTHORITY_ALGEBRA_VERSION = 2` is the pure common contract consumed by later
schema, graph, checker, ledger, and runtime layers. It owns canonical semantic
identity and authority composition; it performs no filesystem/network I/O,
signature verification, durable persistence, or graph traversal. Constructors,
canonical sets, JSON rendering, and diagnostics use bounded heap allocation.
Those adapters must preserve this algebra rather than reconstructing it from
booleans or prose. Every public evidence, state, edge, adjudication, tombstone,
and checker-decision constructor creates descriptive candidate data only. The
opaque grant, authenticated decision, current-head, and runtime-admission types
have no public minting path in Phase 0B-A; Phase 0B-B must authenticate durable
receipts before it can use their private boundary.

### Exact objects and identity bindings

The code-owned `AUTHORITY_CATALOG_ROWS` table is the source of
`authority_catalog_json()`. The contract drift suite requires every row below
and its domain to remain represented here. The catalog serialization schema,
the authority algebra used to interpret a row, and the row's own identity
schema are independent version axes. Catalog serialization v3 is an intentional
pre-freeze source-format correction: the row-level identity-schema field was
added while the outer marker accidentally remained v2, leaving that label
ambiguous across incompatible row shapes. The
`validate_authority_catalog_schema_version` gate accepts exactly v3; it refuses
retired catalog v2 and unknown/future versions instead of silently
reinterpreting them. In particular, the validated proof-lane identity remains
v1 while it participates in the v2 authority algebra; neither the table nor its
JSON/Markdown renderers may mislabel that identity as v2.

| Object kind | Authority algebra version | Identity schema version | Identity domain | Identity sources | Binding | No claim |
| --- | --- | --- | --- | --- | --- | --- |
| `claim-statement` | `2` | `2` | `frankensim.fs-govern.claim-statement.v2` | canonical conjunction clauses | clause-order invariant; clause mutation moves identity | does not prove statement truth |
| `quantified-domain` | `2` | `2` | `frankensim.fs-govern.quantified-domain.v2` | ordered quantifier blocks, explicit block commutativity, domain predicates | block order is semantic; only declared-commutative intra-block variables sort | does not prove satisfiability or nonvacuity |
| `assumption-set` | `2` | `2` | `frankensim.fs-govern.assumption-set.v2` | canonical assumption conjunction | assumption-order invariant; semantic mutation moves identity | does not discharge assumptions |
| `semantic-claim` | `2` | `2` | `frankensim.fs-govern.semantic-claim.v2` | statement, domain, assumptions, exact units, no-claim | semantic root excludes execution budget/seed/version/capability context | semantic identity is not an exact execution instance |
| `claim-lane-binding` | `2` | `2` | `frankensim.fs-govern.claim-lane-binding.v2` | statement/domain/assumption roots, validated lane, binder, artifact | claim instances reject a binding minted for another structured claim | binding data does not authenticate a dishonest binder |
| `claim-instance` | `2` | `2` | `frankensim.fs-govern.claim-instance.v2` | semantic claim, claim-lane binding, Five Explicits | semantic and exact-instance roots are distinct | content identity is not admission |
| `proof-lane` | `2` | `1` | `frankensim.fs-govern.proof-lane.v1` | validated LaneCharter | reuses non-forgeable lanes::ProofLaneId | lane identity is not proof |
| `evidence-ref` | `2` | `2` | `frankensim.fs-govern.evidence-ref.v2` | kind, exact claim, artifact, checker, schema | conclusion polarity is encoded before typed wrapper construction | reference is not authenticated authority |
| `satisfiable-evidence` | `2` | `2` | `frankensim.fs-govern.satisfiable-evidence.v2` | satisfiable evidence reference | type and identity both bind positive satisfiability polarity | candidate evidence is not authenticated satisfiability authority |
| `unsatisfiable-evidence` | `2` | `2` | `frankensim.fs-govern.unsatisfiable-evidence.v2` | unsatisfiable evidence reference | type and identity both bind negative satisfiability polarity | candidate evidence is not authenticated unsatisfiability authority |
| `nonvacuous-evidence` | `2` | `2` | `frankensim.fs-govern.nonvacuous-evidence.v2` | nonvacuous evidence reference, strength kind, context, fibre | positive polarity and exact strength are type- and identity-bound | one strength class cannot widen without an inference rule |
| `vacuous-evidence` | `2` | `2` | `frankensim.fs-govern.vacuous-evidence.v2` | vacuous evidence reference, strength kind, context, fibre | negative polarity and exact strength are type- and identity-bound | one strength class cannot widen without an inference rule |
| `reproduction-failed-evidence` | `2` | `2` | `frankensim.fs-govern.reproduction-failed-evidence.v2` | reproduction-failed evidence reference | type and identity both bind failed-reproduction polarity | failure evidence is not authenticated adjudication |
| `reproduced-evidence` | `2` | `2` | `frankensim.fs-govern.reproduced-evidence.v2` | reproduced evidence reference | type and identity both bind successful-reproduction polarity | reproduction is distinct from proof and admission |
| `evidence-state` | `2` | `2` | `frankensim.fs-govern.evidence-state.v2` | exact evidence reference, predecessor, lifecycle/cancellation fields | failure binds the exact evidence; exclusive transitions replace the token; terminal states cannot revive | lifecycle completion does not establish statement truth |
| `authority-state` | `2` | `2` | `frankensim.fs-govern.authority-state.v2` | exact claim and all orthogonal authority axes | split scientific/exact refinement, clear runtime substitution, deny-biased meet | descriptive classifications are not authenticated authority |
| `exact-instance-decision` | `2` | `2` | `frankensim.fs-govern.exact-instance-decision.v2` | claim, policy, checker, verdict, artifact, schema | runtime validation requires admitted polarity and exact field agreement | decision candidate is not an authenticated admission receipt |
| `invalidation-binding` | `2` | `2` | `frankensim.fs-govern.invalidation-binding.v2` | target claim/state/head/generation and verified tombstone | private constructor binds the exact live predecessor atomically | binding is not cryptographic receipt authentication |
| `inference-rule` | `2` | `2` | `frankensim.fs-govern.inference-rule.v2` | name, version, definition artifact | default rule set is empty | registered rule is not assumed sound |
| `support-edge` | `2` | `2` | `frankensim.fs-govern.support-edge.v2` | source state, target claim/lane, rule, evidence | exact endpoint and rule identities | candidate edge is neither authenticated nor proof of graph acyclicity |
| `attack-edge` | `2` | `2` | `frankensim.fs-govern.attack-edge.v2` | candidate, target claim/lane, evidence | candidate target/domain must match | attack is not adjudication |
| `counterexample-candidate` | `2` | `2` | `frankensim.fs-govern.counterexample.v2` | target claim/domain and counterexample evidence | exact candidate-to-domain identity | candidate is not a refutation |
| `counterexample-adjudication` | `2` | `2` | `frankensim.fs-govern.counterexample-adjudication.v2` | candidate, target, verdict, adjudication evidence | only genuine verdict can derive a tombstone candidate | candidate adjudication cannot advance an authoritative head |
| `revocation-tombstone` | `2` | `2` | `frankensim.fs-govern.revocation-tombstone.v2` | target state, genuine adjudication, reason, evidence | permanent exact-state invalidation | descriptive tombstone is not an authenticated revocation receipt |
| `verified-revocation-tombstone` | `2` | `2` | `frankensim.fs-govern.verified-revocation-tombstone.v2` | authenticated tombstone candidate, target head and generation | opaque wrapper has no public minting constructor | wrapper alone makes no cryptographic-authority claim |
| `capability-policy` | `2` | `2` | `frankensim.fs-govern.capability-policy.v2` | axis/strength requirements, capabilities, accepted assumptions/no-claims | every guard changes policy identity | policy data is neither capability possession nor checker authority |
| `checker-decision` | `2` | `2` | `frankensim.fs-govern.checker-decision.v2` | claim, authority, policy, checker, verdict, artifact, cancellation | public candidate is exact data; opaque decision has no public Phase 0B-A mint | candidate verdict is neither authentication nor statement truth |
| `authority-head` | `2` | `2` | `frankensim.fs-govern.authority-head.v2` | claim, exact state, invalidation, generation, predecessor head | atomic advancement preserves permanent invalidation and replaces the head token | durable single-head authentication is Phase 0B-B scope |
| `runtime-admission` | `2` | `2` | `frankensim.fs-govern.runtime-admission.v2` | claim, authority, policy, checker decision, current head identity/generation | positive typestate plus exact product-policy and live-head validation | does not widen claim scope or survive revocation |
| `authority-migration` | `2` | `2` | `frankensim.fs-govern.authority-migration.v2` | legacy schema/record/rank/booleans and explicit demotions | v0 ambiguity demotes to v2 Unknown axes; persisted v1 is refused | migration never restores legacy positive authority |

All canonical encodings are typed, tagged and length-prefixed before
domain-separated BLAKE3. Text sets canonicalize whitespace, order and duplicate
spellings. `QuantifiedDomain` stores an ordered sequence of `QuantifierBlock`s.
Block order is semantic (`forall/exists` is not `exists/forall`), adjacent
same-kind blocks are not merged, and only a block explicitly constructed as
commutative sorts its variables. Ordered blocks retain variable order; names
must be globally unique across all blocks. Predicates remain a canonical
commutative conjunction. Unit equivalence is exact and
structural: rational scales reduce by GCD and like factor exponents combine;
there is no heuristic alias conversion. Reordering equivalent clauses,
assumptions, declared-commutative block variables, predicates, factors, versions or capabilities
preserves identity. Changing a quantifier, assumption, unit exponent, seed,
budget, version, capability, lane or no-claim boundary moves the appropriate
semantic/exact root.

### Orthogonal authority product

`AuthorityState` keeps these descriptive candidate axes distinct and private:

- truth: `Unknown | ConditionalProof | Proved | Refuted`;
- statement satisfiability: `Unknown | Satisfiable | Unsatisfiable`, carrying
  polarity-distinct `SatisfiableEvidence` or `UnsatisfiableEvidence`;
- nonvacuity: `Unknown | Nonvacuous | Vacuous`, carrying polarity-distinct
  `NonvacuousEvidence` or `VacuousEvidence`, each bound to an exact
  point/open-family/positive-measure/scale-family/custom strength, context and
  fibre, with no cross-polarity or satisfiability conversion;
- exact-instance admission: `NotEvaluated | Refused | Admitted`, bound to the
  typed `ExactInstanceDecisionCandidate` identity over exact claim, policy,
  checker, verdict, artifact and schema;
- proof-kernel checking: `NotChecked | KernelChecked`;
- empirical scale qualification: `NotQualified | ScaleQualified`;
- reproduction: `NotAttempted | Failed | Reproduced`, carrying distinct
  `ReproductionFailedEvidence` or `ReproducedEvidence`;
- invalidation: a private-representation `Clear` or exact
  `InvalidationBinding` state that public fields cannot construct.

The truth partial order is `Unknown <= ConditionalProof <= Proved`, with
`Refuted` on a separate branch sharing the `Unknown` bottom. Other positive and
negative branches likewise share their explicit unknown/not-evaluated bottom
and require exact evidence identity when satisfying a stronger requirement.
`scientific_evidence_refines` compares only clear descriptive scientific axes;
`exact_decision_refines` compares the exact-decision axis;
`is_safe_runtime_substitute_for` requires both relations and two clear states.
`deny_biased_meet` never drops invalidation, but is explicitly not a
substitutability greatest lower bound. Lattice-law claims apply only to the
clear descriptive evidence product. Different exact claims refuse composition;
distinct invalidation histories return a structured conflict. Invalidated
candidate data cannot pass public runtime-candidate assessment or form a
support edge.

Invalid combinations refuse during construction. In particular, an explicit
assumption-bearing proof is `ConditionalProof`, not unqualified `Proved`;
`Unsatisfiable + Nonvacuous`, `Refuted + Admitted`, `Unsatisfiable + Admitted`,
`Vacuous + Admitted`, and `Invalidated + Admitted` cannot exist as an
`AuthorityState`. Every evidence axis rechecks evidence kind and exact claim
identity.

`AuthorityGrant<S>` is a sealed typestate view, but positive and refuted grant
constructors are module-private. `CheckerDecision` likewise wraps a candidate
only after private receipt authentication. `AuthorityHead` is non-`Clone`,
non-`Copy`, invalidation-, generation- and predecessor-bound. Public
`AuthorityState::new` constructs only clear states. A descriptive tombstone
cannot invalidate a state: only an opaque `VerifiedRevocationTombstone` at the
private receipt boundary can atomically bind and advance the exact current
head. Wrong target, stale/replayed tombstones, invalidated-head transitions and
generation overflow fail before mutation. This algebra makes no cryptographic
authority claim. `RuntimeAdmission` is
non-`Clone`/non-`Copy`, binds the exact
head identity and generation, and must validate against the authoritative
current head on every private consumption. Phase 0B-A exposes these object
shapes and internal tests, not a public issuer or persistent single-head store.
An authenticated checker decision is state/policy-bound rather than
head-generation-bound, so an idempotent same-state head refresh may reuse that
decision while minting a distinct generation-bound admission.

`assess_runtime_candidate()` is the public, explicitly non-authoritative policy
surface. It validates exact claim/state/policy binding, an accepting candidate
verdict, an admitted exact-instance decision with exact policy/checker/artifact
agreement, current descriptive admission/invalidation, truth, accepted
conditional assumptions, satisfiability, exact nonvacuity strength,
kernel/scale/reproduction guards, declared Five-Explicits capabilities and
accepted no-claim boundaries. Its `RuntimeAssessment` result means only
`eligible candidate` and has no conversion to a grant, authenticated decision,
head, receipt or admission. Capability declarations are not possession;
Phase 0B-B's authenticated checker receipt must verify actual possession.

### Evidence lifecycle, adjudication, migration and extension rules

`EvidenceLifecycle` binds an exact evidence reference to `EvidenceState` under
`frankensim.fs-govern.evidence-state.v2`. The state advances only
`Proposed -> Checked -> Adjudicated`, or to a terminal `Failed`/`Cancelled`
state. A `Failed` payload is the exact identity of the evidence object owned by
that lifecycle; same-claim siblings and evidence from another claim refuse
before token replacement. Cancellation requires nonzero identities for
request, drain and finalize; terminal states cannot transition or revive.
Lifecycle tokens are non-`Clone`/non-`Copy`; validated transitions atomically
replace the exclusive token, and successor identity binds the predecessor.
Recreating a descriptive Proposed root remains possible, so durable
single-writer/CAS enforcement is explicitly Phase 0B-B.

A `CounterexampleCandidate` and `AttackEdge` bind the exact target and domain
but grant no refutation authority. Only a descriptive `GenuineCounterexample`
`CounterexampleAdjudication` can derive a `RevocationTombstone` candidate.
Out-of-domain, artifact-defect and indeterminate verdicts cannot derive one.
The candidate itself cannot create an invalidated successor. Private receipt
authentication produces the opaque verified wrapper consumed by the atomic
current-head transition; no public path turns raw hashes into revocation.

V0 historical records mixed rank/admission/reproduction booleans without exact
evidence bindings. `migrate_legacy_v0` accepts only schema 0, binds the retained
source record and every legacy field, and demotes all positive axes to
`Unknown`/`NotEvaluated`/`NotAttempted`. Persisted v1 is explicitly refused
because its flattened mixed quantifiers and polarity-ambiguous evidence cannot
be reinterpreted soundly; source evidence must be regenerated under v2.
Unknown or future schema versions refuse. Future migrations must be explicit
versioned functions and may never widen historical authority.

New inference machinery enters only through a positive-version
`InferenceRule` bound to its exact definition artifact. `DEFAULT_INFERENCE_RULES`
is empty: merely landing a theorem or rule does not add it to default
composition semantics.

`authority_log_json` is a non-authoritative diagnostic over state/policy/checker
candidate context. It validates that supplied context binds the exact state and
policy, names object/source/state/policy/checker identities, algebra/policy
versions, every axis, no-claim boundaries and a stable ranked remedy code. It
refuses rather than returning a record over `MAX_AUTHORITY_LOG_BYTES`; that cap
bounds the returned record, not transient `String` allocation during rendering.

### Evidence and no-claim boundary

G0/G3 coverage owns canonical identity equivalence/sensitivity, partial-order
and deny-biased clear-product laws, invalid product states, exact binding
including lifecycle failure identity, schema refusal, migration demotion, typed
satisfiability/nonvacuity separation, terminal failure/cancellation,
adjudication/revocation, policy guards, exact text/set cap boundaries, missing
identity refusal, and bounded log shape. Compile-fail documentation prevents
descriptive state/assessment values from widening into opaque
grants/admissions. The central batch must still execute those suites and
catalog drift checks; this module alone does not implement Phase 0B-B wire
decoding, durable admission receipts/current-head storage,
package/checker/ledger adapters, signatures, or production runtime
consumption. The separate `evidence_graph` module below supplies descriptive
Phase 0B-C graph/planning candidates without widening this authority boundary.

## Phase 0B-C support/threat planning (`evidence_graph` module)

`evidence_graph` is a pure, bounded planning layer over the exact descriptive
identities established by `evidence_contract`. It builds one immutable,
content-addressed graph snapshot before scoring any work. The snapshot keeps
claim instances, authority-state candidates, assumptions, evidence references,
checker/falsifier declarations, consumers, support edges, and attack edges
distinct. Each evidence node retains the exact evidence kind, artifact,
checker, schema version, claim, and content identity; standalone checker and
falsifier nodes are descriptive declarations, not authenticated executions.
Registration binds every authority state to its exact claim and every
counterexample to its exact target. Every counterexample and support/attack edge
must also name its exact in-snapshot evidence node bound to the target claim.
Unknown or mismatched endpoints, duplicate identities, self-support, and support
cycles refuse before a snapshot can exist. Attack edges may express mutual
constraints because an attack is not support and is not an adjudicated
refutation.

`EVIDENCE_GRAPH_VERSION = 2` is an identity-schema boundary. Every graph-node
preimage begins with tagged graph version field `0`, tagged authority-algebra
version field `250`, then the node-kind tag and its exact payload. The literal
node-kind tags are `Claim=1`, `AuthorityState=2`, `AssumptionSet=3`,
`Evidence=4`, `Checker=5`, `Falsifier=6`, `Consumer=7`, and
`Counterexample=8`; each preimage binds the exact payload fields documented by
its public variant. Snapshot preimages begin with the same two version fields,
then canonically sorted node identities under repeated field tag `1`, support
edge identities under tag `2`, and attack edge identities under tag `3`. The
production domains are
`frankensim.fs-govern.evidence-graph-node.v2` and
`frankensim.fs-govern.evidence-graph-snapshot.v2`. The separate test-fixture
namespace is `frankensim.fs-govern.test-evidence-graph.v2`; it creates fixture
inputs only and is never a production identity domain. Changing any node or
snapshot tag/payload contract requires a new graph identity schema.

Support reachability is evaluated only over the validated support DAG.
Consequence is the checked sum of explicitly declared downstream authority and
consumer weights reachable from a claim. Authority history cannot multiply a
claim: at most the maximum declared authority consequence is counted per exact
claim, while each consumer content identity is counted once. Consequence is not
inferred from graph degree or issue priority. An attack on an upstream claim
propagates once per attack edge to
every support-dependent claim. Doubt remains a product of named, bounded
components: calibrated uncertainty, uncovered attack surface, independence
shortfall, and unresolved assumptions. Because this layer has no authenticated
adjudication state, any graph-visible unadjudicated attack conservatively raises
the affected score's doubt to one. No favorable independence, correlation, or
attack-coverage value is inferred automatically: caller declarations are
content-bound and selected candidates sharing a declared independence or
correlation class are excluded, but their scientific adequacy remains
unauthenticated. Exact duplicate nodes/edges refuse. All arithmetic is checked
integer/fixed-point arithmetic, so overflow is a structured refusal rather than
a ranking change.

Allocation candidates bind the exact snapshot, claim, proof lane,
independence class, work kind, cost, priors/correlations, and a descriptive
anytime-accounting artifact with a nonzero observation count. Under optional
stopping, a policy may require that artifact; this crate does not manufacture or
validate an e-process. The deterministic planner ranks consequence-times-doubt
while enforcing an explicit no-action reserve, holdout/diversity/independence/
exploration floors, one selected bet per proof lane and declared independence
and correlation class, a selection cap, and a bounded work-unit budget.
Canonical identity ordering is the final tie-break. A bounded exact feasibility
search prevents greedy lane/correlation choices from falsely declaring a
feasible floor set impossible; exhausting its explicit search-state cap refuses
without claiming infeasibility. A successful decision candidate exposes the
graph/policy roots, utility model, sensitivity artifact, complete ranked rows
with the four doubt inputs, priors, correlations, and full descriptive anytime
state, selected reservations, used budget, no-action reserve, unused allocatable
budget, total unallocated budget, and whether no positive/floor-required action
was selected. The no-action model in this version is that explicit reserve plus
an empty-selection result; it is not a separately utility-ranked candidate.

The planner is transactional and synchronous: it validates and computes into
local candidate data, polls the supplied cancellation boundary at bounded
passes, and publishes nothing on refusal or cancellation. It does not mutate
`lanes::PortfolioLedger`; its scalar cost is only the work-unit projection of a
future reservation. A downstream authenticated adapter must separately admit
the selected work under the ledger's four-axis `ResourceEnvelope`, mechanism
cap, and comparison rules, then persist the graph/decision receipts.

Authority boundary: every public graph, anytime-accounting, score, allocation,
and decision object in Phase 0B-C is descriptive candidate data. BLAKE3 roots
provide deterministic content identity, not signatures, authorized review,
statistical validity, scientific truth, calibrated probabilities, durable
budget reservation, or runtime admission. Phase 0B-B and later checker/ledger
adapters must authenticate the exact referenced artifacts before any favorable
authority or capability can be consumed. Cohomological/tropical summaries and
automatic e-process execution remain future versioned inference-rule work;
they are not implied by this solid graph core.

### Phase 0B-C v3 Semantic Repairs and Exact Branch-and-Bound Allocator (`EVIDENCE_GRAPH_VERSION = 3`, bead `rjoq.7.3`)

- **Schema boundary (`v3`):** All `evidence_graph` identity domains bump to
  `.v3` (`evidence-graph-node.v3`, `evidence-constraint-edge.v3`,
  `evidence-graph-snapshot.v3`, `doubt-dependence-theorem.v3`,
  `allocation-work-scope.v3`, `anytime-accounting-candidate.v3`,
  `evidence-allocation-candidate.v3`, `evidence-allocation-policy.v3`,
  `evidence-allocation-decision.v3`), with `EVIDENCE_GRAPH_VERSION = 3` and
  `ALLOCATION_SOLVER_VERSION = 1`.
- **Dependence-robust `DoubtEnvelope`:** Without an authenticated dependence
  theorem receipt, `DoubtProfile::envelope()` computes the universal
  Fréchet-Boole bounds `lower = max(r_i)`, `upper = min(1, sum r_i)` in exact
  fixed-point integer arithmetic, and `DoubtProfile::combined()` plus
  `AllocationScore::doubt()` rank by `upper` (never by the anti-conservative
  independent product `1 - prod(1 - r_i)`). Tightening via
  `MutuallyIndependent` (exact `u128` 1-ULP outward enclosure),
  `ComonotoneNested`, or `CertifiedCopulaEnvelope` (validated within
  Fréchet-Boole) requires a profile-bound `DependenceTheoremReceipt`; profile
  mismatch refuses fail-closed (`DependenceTheoremProfileMismatch`).
- **Exact work-scope binding & anti-replay (`AllocationWorkScopeId`):**
  Every `AnytimeAccountingCandidate` binds either `AnytimeScopeBinding::ExactScope(AllocationWorkScopeId)`
  over `(graph, claim, lane, independence_class, kind, work_artifact)` or a
  validated `AnytimeScopeBinding::JointSpendingLedger { ledger_id, authorized_scopes }`
  (at least two distinct scopes). Cross-scope replay refuses at candidate
  construction (`AnytimeScopeMismatch`), and duplicate non-joint `state_root` or
  conflicting joint-ledger reuse refuses in `plan_allocations`
  (`AnytimeStateReplay`).
- **Shared downstream consumer semantics:** `GraphSnapshot` admits repeated
  bindings of the same semantic `consumer` hash across distinct claims with
  identical consequence weight, refuses conflicting weights
  (`ConflictingConsumerConsequence`) and duplicate `(claim, consumer)` bindings,
  and deduplicates `consequence()` by semantic `consumer: ContentHash` across
  diamond/sibling support paths.
- **Typed non-support `ConstraintEdge`:** `GraphSnapshot::new_with_constraints`
  binds `ConstraintEdge` (`MutualCompatibility`, `ConservationCoupling`,
  `Obstruction`) under snapshot preimage tag `4`. Constraint edges may form
  mutual cycles, never enter `support_adjacency` or inflate `consequence()`,
  enforce disjoint non-support `EvidenceKind` admission, and propagate
  `Obstruction` threats to conservatively raise affected safety doubt upper
  bounds to `FixedRate::ONE`.
- **Exact branch-and-bound optimality certificates:** Default
  `AllocationPolicy` uses `AllocationSolverMode::ExactBranchAndBound` with
  overflow-free fractional-knapsack, cardinality, and per-class admissible dual
  upper bounds maximizing `(total_value, -used_budget, -selected_count, canonical_ids)`.
  Decisions retain `OptimalityCertificate { solver_version, status, primal_value,
  dual_upper_bound, optimality_gap_abs, optimality_gap_ppm, nodes_explored,
  nodes_pruned }`. Exhausting `max_nodes` without meeting `max_optimality_gap_ppm`
  fails closed (`OptimalityGapExceeded` or `FeasibilitySearchLimit`). Legacy
  greedy fill remains available only behind the explicit, distinctly-hashed
  `AllocationSolverMode::HeuristicNoOptimalityClaim` policy.

## Proof-lane admission (`lanes` module, bead rjoq.6)

- `LaneCharter::new(statement, admissible_domain, assumptions,
  target_authority, baseline, falsifier_family, independence_class)`
  canonicalizes (whitespace collapse; assumptions sorted + deduped; every
  field non-empty and bounded before canonicalization allocates) and `lane_id()` mints the validated
  `ProofLaneId` (tagged, length-prefixed fields under BLAKE3 domain
  `frankensim.fs-govern.proof-lane.v1`). There is NO public id constructor
  from a raw hash — an id always corresponds to a validated charter
  (anti-spoofing), and cosmetic re-spellings collapse to one lane (the
  split-gaming canonicalization). `mechanism_id(name, version)` mints a
  `MechanismId` that retains both its originating `ProofLaneId` and its
  content identity; admission, comparisons, and supersession refuse a
  mechanism presented under another lane.
- `PortfolioLedger::new(PortfolioPolicy { global, max_active_mechanisms })`
  is the admission state machine (`LANE_POLICY_VERSION = 2`). Semantics:
  multiple active unproven mechanisms across independently falsifiable
  lanes; a second active mechanism in the SAME lane refuses atomically;
  lanes DECLARING the same independence class share one bet (the ledger
  retains the complete active set, so finalizing one comparison candidate
  cannot hide a surviving candidate); a comparison on another lane cannot
  evade that backstop; the four-axis global
  envelope (work / memory / reviewer slots / falsification capacity) and
  the mechanism cap bind across all lanes.
- `HeadToHeadCharter::new(&lane_charter, candidates, shared, preregistration)` is
  the ONLY carve-out: a preregistered comparison (declared BEFORE any
  admission in the lane, 2..=8 distinct candidates, non-zero
  preregistration artifact) admits exactly its declared candidates under
  its own bounded shared envelope.
- `FinalizationReceipt::new(mechanism, kind, superseded_by, ledger_artifact)`
  (kinds: refuted / tombstoned / withdrawn / superseded-with-successor) is
  the ONLY release path: `finalize` releases the slot and its reservation
  EXACTLY ONCE against an identity-consistent receipt; Unknown or stalled
  work never releases (there is deliberately no timeout path); terminal is
  permanent (no re-admission).
- Every request carries an `IdempotencyKey`: a byte-identical retry
  replays the recorded decision without double-charging or re-recording; a
  different request under a used key records one conflict row naming the
  original sequence; an exact retry of that conflicting request replays the
  same refusal without another row. Every method validates completely BEFORE
  governed state mutates; refusals may append their explicit audit decision but
  never partially charge lane/resource state. `PortfolioLedger` is deliberately
  non-`Clone`; exclusive `&mut self` access to that authority value is the
  in-process concurrency contract.
- The retained record is fail-closed and hard-bounded by
  `MAX_RETAINED_DECISIONS` and `MAX_RETAINED_DECISION_BYTES`; the primary and
  conflict-idempotency maps share the decision cap. Records are never silently
  evicted because eviction would permit an old retry to execute again. Instead,
  `RetentionCapacityExceeded` refuses before cloning variable-size request data.
  One row/key and a conservative byte allowance remain reserved for every
  active mechanism's future finalization.
- Every `AdmissionDecision` retains the complete policy and canonical replay
  preimage: statement/domain/assumptions/authority/baseline/falsifier/class,
  comparison candidates/artifact/shared envelope or admission reservation,
  terminal kind/successor/artifact/receipt identity/released envelope, plus
  lane/mechanism ids, idempotency key, request digest, verdict, and ranked
  remedy. `decisions_json(limit)` adds explicit skipped and retained-cap
  metadata; the stored request, rather than an opaque digest alone, is
  sufficient for deterministic replay.

## Moonshot portfolio (`moonshots` module, bead f85xj.16.3)

- `MoonshotDeclaration` is the typed policy record for one `[M]` lane. Its
  constructor requires a Bead id, independently falsifiable lane, named owner,
  `NamedFalsifier` observation and decision rule, positive effort cap, real
  calendar deadline, next review no later than that deadline, required review
  evidence, a boring fallback derived from the falsifier's decision rule, and
  a non-empty critical-path-disjointness boundary.
  Text inputs are bounded by `MAX_MOONSHOT_FIELD_BYTES` before the underlying
  `LaneCharter` and `MechanismId` are minted.
- `MoonshotPortfolio::new` projects those declarations into the existing
  four-axis `PortfolioLedger`. The v1 status-quo ceiling is the immutable six
  active lanes captured by `MOONSHOT_V1_INITIAL_CAP`; the supplied cap must
  equal the complete declaration count and may shrink but never exceed six.
  The sum of admitted effort caps becomes the portfolio work envelope, while
  each lane charges one reviewer and one falsification-capacity slot.
- New work has no independent admission method. `ReplacementAdmission` names
  exactly one active `DisplacementRecord` with the exact `completed`,
  `falsified`, or `shelved-with-state` disposition, retained state/evidence
  locator, and reason. `assess_replacement` consumes the portfolio, finalizes
  the predecessor through `PortfolioLedger`, admits the successor, verifies
  the active count stayed fixed, retains the exact domain disposition, and
  permanently refuses revival of a terminal Bead. Consuming `self` prevents a
  failed successor admission from exposing a partially released authority
  value to the caller. `liquidate` uses the same consumed-value transaction
  without a successor and decrements the wrapper cap permanently; later work
  can still enter only by replacing another currently active lane, so the
  released slot cannot be refilled.
- `MOONSHOT_DISPOSITION_IDENTITY_DOMAIN` binds the exact domain disposition,
  retained-state locator, reason, and displaced Bead into the finalization
  evidence root. This preserves the completed-versus-shelved distinction even
  though both conservatively map to the generic ledger's `Withdrawn` terminal
  kind; falsification maps to `Refuted`.
- The module is pure synchronous policy with no ambient clock, filesystem,
  tracker, or dependency-graph access. `xtask check-moonshots` is the explicit
  world adapter: it binds the immutable six-Bead baseline and disposition
  history to live Beads labels/status/assignment and checks direct/transitive
  reachability into `vertical-capability-graph.json`.
- No-claim boundary: constructing or admitting a declaration proves only that
  the governance fields are complete and resource-bounded. It does not prove
  the disjointness prose, authenticate a Bead owner or artifact, evaluate the
  falsifier, validate the science, or promote `[M]` work. Those remain live
  graph, evidence, checker, and review responsibilities.
- `tests/moonshots.rs` provides G0 construction/date/cap refusals, one-for-one
  disposition retention, terminal anti-revival, effort-envelope refusal, and
  cap-shrinking liquidation followed by replacement at the smaller cap.

## Accelerator pilot doctrine (`accelerators` module, bead f85xj.15.1)

- `ACCELERATOR_DOCTRINE` is the closed v1 go/no-go policy for the conditional
  accelerator program. It binds the profiling, pilot, production-dependency
  ruling, and moonshot-displacement Beads; fixes the pilot at `[M]`; requires a
  permanent CPU reference; and names the cancellation boundary as one kernel
  batch followed by request, drain, and finalize evidence.
- The falsifier is quantitative and end-to-end. The top three profiled kernels
  must jointly account for at least 50% of workflow wall time and, where
  credible platform energy data is available, at least 50% of measured energy.
  The single selected candidate must account for at least 15% of workflow wall
  time and remain suitable after transfer and synchronization costs. Otherwise
  the pilot closes as refused-with-evidence and no accelerator dependency is
  admitted.
- `BACKEND_EVIDENCE_FIELDS` is a closed twelve-row backend evidence class. Each
  row states the required field, record owner, record type, maturity, source
  locator, requirement, and local no-claim boundary. `Existing` rows must name
  live repository source. `ExplicitlyNew` rows must omit a locator, preventing
  proposed device, driver/compiler, reduction-policy, phase-attribution, and
  go/no-go receipts from masquerading as implemented types.
- Existing ingredients map narrowly to `fs_blake3::ContentHash`,
  `fs_roofline::{KernelSpec, MachineAxes, RecordedProductionRun,
  FreshProductionEvidence}`, and `fs_exec::DrainFinalizeReport`. The numerical
  comparison instead maps to an explicitly new
  `fs-evidence::AcceleratorEquivalenceReceipt`; the existing
  observation-versus-prediction `ValidationMetric` is not silently repurposed.
  These are authority ingredients and staged owners, not a claim that current
  CPU-oriented APIs already constitute an accelerator evidence record.
- `ACCELERATOR_CANDIDATES` registers five profiling candidates without ranking
  them: D3Q19 LBM, sparse matrix-vector multiplication, FFT/batched transforms,
  batched constitutive evaluation, and spectral path tracing. Each row binds a
  live CPU source plus both the suitability hypothesis and its known falsifier
  pressure. Only the f85xj.15.2 end-to-end profile can rank them.
- `validate_accelerator_doctrine` refuses schema/count/id drift, empty record
  metadata, non-workspace owners, invalid locators, dishonest
  existing-versus-new maturity, invalid thresholds, a non-`[M]` pilot, or a
  removable CPU reference. `accelerator_doctrine_json` and
  `accelerator_doctrine_markdown` are deterministic projections.
- G0 mutation tests live beside the module so adding the test suite does not
  perturb the generated integration-test inventory. They check policy
  completeness, identity/count drift, maturity/locator honesty, live source
  presence, and byte-exact correspondence with
  `docs/ACCELERATOR_DOCTRINE.md`; the JSON fixed point is a G5 replay check.
- No-claim boundary: this module is governance data. It does not implement a
  GPU or other accelerator backend, admit a runtime dependency, execute a
  device kernel, authenticate caller-supplied evidence, evaluate a live
  profile, reserve a moonshot slot, or establish speedup, energy savings,
  equivalence, cancellation completion, or production fitness.

## External-adapter ruling (`adapter_policy` module, bead f85xj.11.1)

- `adapter_policy()` is the fail-closed accessor for the ratified
  `ADPT-2026-07` decision record: OFFICIAL QUARANTINED ADAPTERS. FrankenSim
  may ship optional adapter binaries wrapping foreign tools as separate
  out-of-process executables with separate distribution; adapters are never
  build-time or link-time dependencies of any workspace crate; adapter output
  enters only through the fs-io quarantine boundary with Estimate-only
  authority and the adapter identity plus version recorded in receipts;
  in-process foreign kernels remain forbidden in production paths.
- The record retains all three considered options with rejection reasons for
  the two refused ones (pure-core-only, FFI plugins), the non-negotiable
  trust invariants that hold under every option, four mechanically-evaluable
  falsifiers with review thresholds, the quarterly review date, and the
  downstream beads gated on the ruling. The authority field records the
  bead's human-sign-off flag and the owner's explicit 2026-07-23 delegation
  verbatim.
- `tests/adapter_policy.rs` is a three-way drift gate: the record's amendment
  clauses must appear (whitespace-normalized) in AGENTS.md, and the ruling id
  plus the out-of-process boundary language must appear in xtask's check-deps
  policy text, so record, mission text, and enforcement prose cannot drift
  apart silently. `adapter_policy_json()` is the deterministic projection.
- No-claim boundary: this module is governance data. It does not implement,
  distribute, or sandbox any adapter, does not change check-deps enforcement
  semantics (the ruling legalizes a distribution channel, never a dependency
  edge), and confers no authority on any adapter output.

## Crate registry (`crates` module)

- `addendum_crates() -> &[AddendumCrate]` — the seven net-new crates the
  addendum introduced, each `{ name, purpose, owning_proposal, layer, no_claim
  }`. `crate_audit() -> CrateAudit` confirms each declares a purpose, an owner,
  and a no-claim boundary (the AGENTS.md contract discipline made
  governance-legible); `crates_json()` emits the deterministic record. Actual
  `CONTRACT.md` file presence is enforced separately by `xtask check-contracts`.

## Requirement-to-evidence traceability (`traceability` module)

- `requirements()` is the closed canonical B1–B14 and sixteen-RQ source
  registry derived from the extension charter seed. Every row carries the
  exact generated-ledger columns: stable requirement id, capability/property,
  concrete blocker, owner/artifact, prerequisite phase, milestone, forcing
  flagship, benchmark/data evidence route, proof-obligation links, honest
  claim boundary, and declarative status. Status is governance declaration,
  not scientific proof and not a mirror of whether an owning Bead is closed;
  tracker `closed` is deliberately not an accepted scientific lifecycle value.
- `proof_obligations()` is the complete ordered PO-1 through PO-25 index. Each
  entry links its executable summary to the full owner Bead ids. A row may
  cite only entries in this closed index.
- `audit_traceability(rows, obligations)` accumulates structured
  `TraceabilityDiagnostic { requirement_id, field, reason }` refusals. An empty
  scope, any missing or oversized field, missing owner, missing milestone gate,
  missing benchmark/data evidence route, missing claim boundary, missing or
  dangling PO link, duplicate requirement, noncanonical PO alias, incomplete
  PO index, or duplicate PO owner is non-green. Diagnostics are sorted by
  requirement, field, and reason, so source enumeration order cannot alter the
  refusal artifact.
- `generate_traceability_ledger(rows, obligations)` validates first and emits
  no partial output on failure. Successful rows use the closed charter order,
  PO links numerically, PO definitions numerically, and owner ids lexically;
  `traceability_ledger_json()` applies it to the canonical code registry under
  schema `frankensim-requirement-traceability-v1`. Every artifact explicitly
  emits `authority: "declaration-only"` and `source_snapshot: null`; this API
  refuses `verified` and `validated` because only a future source-bound
  admission receipt may mint scientific promotion status.
- `TraceabilitySourceSnapshot::new(sources)` is the pure adapter boundary for
  live Beads/contracts/registry extraction. It requires at least one immutable
  artifact from each of those three classes, rejects blank/oversized or
  duplicate locators and the all-zero missing-content sentinel, canonicalizes
  source order, and derives a domain-separated BLAKE3 snapshot identity from
  source kind, locator, and exact content identity. It reads no filesystem and
  trusts no tracker status implicitly; the caller owns bounded parsing of the
  named bytes.
- `load_traceability_source_snapshot(root, specs, limits)` is the concrete,
  synchronous filesystem boundary. It accepts only strict root-relative
  locators, canonicalizes every regular file beneath the configured root,
  refuses final symlinks, bounds both individual and aggregate reads, rejects
  metadata/read length races, and hashes the exact admitted bytes. Its receipt
  records the adapter version, effective limits, canonical locator/class,
  byte count, exact BLAKE3 identity, Beads record count and canonical id index
  where applicable, and the resulting source-snapshot identity. Contract and
  registry sources must be nonempty NUL-free UTF-8. Beads sources additionally
  receive a bounded lexical JSON-object-envelope audit and a unique canonical
  top-level string `id` audit before snapshot admission; the same id appearing
  in two bound Beads sources refuses as an ambiguous index.
- `audit_traceability_owner_join(obligations, loaded)` checks that every Bead id
  named by the complete PO index is lexically present in those exact loaded
  Beads bytes. Its sorted diagnostics name the missing PO and owner id.
  `generate_traceability_ledger_from_loaded_sources(rows, obligations, loaded)`
  validates declarations first, performs that presence join, and returns no
  partial ledger on either failure. A green `TraceabilityOwnerJoinReceipt`
  binds the join version, owner-reference/distinct-owner/source/index counts,
  and exact source-snapshot identity. It does not inspect or grant meaning to
  tracker status, assignment, dependencies, closure, or evidence fields.
- `generate_traceability_ledger_from_snapshot(rows, obligations, snapshot)`
  retains `authority: "declaration-only"` while adding three explicit roots:
  the admitted source-snapshot identity, the canonical unbound declaration
  identity, and a binding identity over that pair. A source-byte mutation moves
  the snapshot/binding roots; a row/PO mutation moves the
  declaration/binding roots. None of these roots proves adapter correctness,
  scientific adequacy, authorized review, or that Bead closure discharges a
  proof obligation.
- Inputs are hard-bounded before rendering: at most 256 requirements, exactly
  the closed 25-PO definition space, 25 PO links per requirement, 16 owners per
  PO, 16 KiB per scalar field, 512 source artifacts, and 4 KiB per source
  locator. The core `traceability` module remains pure. `traceability_fs` owns
  bounded standard-filesystem reads only; it does not open the Beads database,
  perform network I/O, or persist immutable artifacts. `traceability_join`
  owns only canonical owner-id presence. Higher tooling owns lifecycle,
  dependency, contract-clause, evidence, and persistence semantics and must use
  these validators instead of hand-maintaining a dashboard.

## Vertical ratification (`ratification` module, bead f85xj.1.4)

- `VERTICAL_RATIFICATION_V1` is the program's one ratified vertical decision
  record: chosen vertical (`thermal-design-assurance`), runner-up and retained
  minority report, the recorded scoring totals, descriptor-declared inventory
  revision, separately frozen complete-model and retained-evidence-descriptor
  BLAKE3 identities, retained-TAR admission policy version 2, and required
  embedded-default trust origin they rest on, the kill criterion bound to the
  measured cycle-time baseline, three named
  mechanically-evaluable `Falsifier`s, the next review date, honored
  principles, and the downstream beads gated on the record id.
- The record is fail-closed. `ratified_vertical()` re-validates before
  handing the record out: required fields non-empty, falsifiers present and
  complete, kill parameters equal to `fs_wedge::CHT_BASELINE`'s
  (`RatificationError::KillCriterionUnbound` otherwise), the baseline's
  provenance non-placeholder and its record complete
  (`BaselineNotMeasured`), and the scoring table recomputed via
  `fs_wedge::default_recommendation()` with any disagreement refused as
  `ScoringDrift` (recommendation, runner-up, totals, declared inventory
  revision on every comparison candidate, complete-model identity,
  retained-evidence-descriptor identity, TAR admission policy version, and
  embedded-default trust origin). The replay
  receipt must continue to state
  `current_decision_authority=false` and `human_review_authority=false`; the
  commercial ratification record, not historical self-consistency, owns the
  decision boundary. The ratification record and `ratification_json()` carry
  both facts as the namespaced machine fields
  `scoring_evidence_current_decision_authority=false` and
  `scoring_evidence_human_review_authority=false`. `ratification_json()` renders
  the separately pinned descriptor root as
  `scoring_evidence_descriptor_identity_blake3` and every record in
  `decision_records()` fail-closed and deterministically.
- The stable v1 public/JSON field name `scoring_inventory_revision` is
  preserved for compatibility. Its semantics are the descriptor-declared
  consistency label only; the name does not assert live Git provenance.
- The conclusion is mirrored in `fs-wedge` (`RATIFIED_VERTICAL`,
  `RATIFICATION_RECORD_ID`) and cross-checked by this crate's battery so the
  two crates cannot fork the story. `fs-govern` therefore carries a
  UTIL-to-UTIL path dependency on the dependency-free `fs-wedge`.
- No-claim boundary: ratification is a COMMERCIAL decision record over the
  measured comparison. It confers no technical maturity, does not upgrade any
  capability level, and does not validate the thermal market thesis — the
  customer-pain factor remains a declared assumption until interviews or
  workflow traces exist. A failed quarterly falsifier forces re-selection of
  the wedge, not a change to the platform architecture. The declared revision
  and embedded-default origin are consistency metadata, not Git-attestation or
  authorized-human-review proof. The pinned descriptor root authenticates
  protocol path labels, not filesystem existence or origin; a path rename or
  TAR reserialization invalidates this ratification until an explicit record
  migration, without changing the independent comparison-model identity.

## Measured wedge decision audit (`wedge_audit` module, bead f85xj.1.5)

- `WedgeDecisionAuditRequest::new` requires a positive finite measured
  FrankenSim cycle time and a non-empty bounded evidence locator. The locator
  is retained exactly; no default measurement or anonymous scalar can enter
  the audit.
- `build_wedge_decision_audit` fails closed across the complete current
  decision surface: `fs_wedge::audit`, the measured comparison and exhaustive
  one-factor sensitivity render, the sourced cycle-time baseline and
  conservative kill verdict, and `ratified_vertical` / `ratification_json`.
  Success emits one JSON artifact under schema
  `frankensim-wedge-decision-audit-v1`, with a domain-separated BLAKE3 identity
  over the exact payload and a 1 MiB publication cap.
- Ordered `WedgeAuditLog` JSON-lines rows retain the validated request, every
  fs-wedge self-check, the complete measured-input/baseline manifest, scoring
  report and sensitivities, ratification record, kill derivation, and final
  artifact. Warning rows carry a stable refusal code and an actionable fix.
  The `wedge-audit` binary writes the artifact to stdout and logs to stderr;
  argument refusals exit 2 and decision-boundary refusals exit 3 without
  publishing a partial artifact. Its explicit
  `--seed-fault missing-cycle-time-evidence` drill proves that removing the
  measurement provenance fails the lane.
- The artifact is a reproducible commercial-decision audit, not an authority
  upgrade. The caller-supplied evidence locator is not opened, authenticated,
  content-hashed, or proven to name a production timing run. A successful
  render does not prove market demand, technical maturity, scientific
  validity, or that a production run met the kill criterion.

## Certificate-regime doctrine (`certificate_regimes` module)

- `CERTIFICATE_REGIMES` is the closed, ordered schema-v1 table that maps eight
  claim families to the evidence object that can honestly support them:
  finite-domain roots/events, finite-horizon reachability, discrete balances,
  local stability, long-horizon means, broadband spectra, duty-cycle
  reliability, and exact long chaotic trajectories.
- `ClaimClass::required_evidence` and `certificate_regime` make the mapping
  total and typed. `validate_certificate_regimes` refuses schema drift, row
  reorder/duplication, claim/evidence mismatch, empty boundaries, invalid
  workspace crate names, staged capabilities that cite implementation
  evidence, live/thin capabilities without evidence locators, and repository
  path escape.
- `CapabilityStatus::{Available, Thin, Staged}` is maturity metadata, not
  authority. `Available` means only that the narrow named source surface
  exists. `Thin` records an incomplete route. `Staged` has no source locator
  and may not be inferred from adjacent primitives.
- `certificate_regime_json` is deterministic machine-readable data consumed by
  the claim router. `certificate_regime_markdown_table` is checked byte-for-byte
  against the marked table in `docs/CERTIFICATE_REGIMES.md`. Every named live
  locator and workspace crate is checked by the G0 integration battery.
- `INTERVAL_ROLES` preserves the positive bounded uses of interval/Taylor
  evidence in chaotic systems. `THERMAL_EXAMPLES` distinguishes a steady
  temperature bound from a duty-cycle reliability claim. The former cannot
  mint the latter.
- `EvidenceRegime::NoUsefulBound` remains doctrine metadata. The shared
  `ClaimClass` / `EvidenceRegime` definitions live in low-layer `fs-evidence`
  so its first-class `BoundOutcome::NoUsefulBound` can carry the exact E09
  reformulation without depending upward; this module re-exports those types
  at its existing public paths.
- No-claim boundary: table lookup does not create or authenticate evidence,
  prove a statement, validate a model, implement a staged reachability tube,
  or admit a runtime claim. A wide honest interval stays a valid result but
  must be reported as inconclusive or `NoUsefulBound` for a decision it cannot
  support.

## Claim router (`claim_router` module)

- `ClaimRequest` retains the named quantity, `ClaimExtent`, caller-declared
  `DecisionNeed`, non-exclusive `DynamicsProfile`, chaos declaration/probe
  basis, and a sorted/deduplicated bounded assumption set.
- `route_claim` is total over the eight `ClaimClass` values and consults the
  exact closed doctrine row. A successful `RoutedClaim` names the required
  evidence regime and retains the request as provenance; it does not execute
  any named capability.
- Claim/extent mismatches refuse before compute. Temporal root/reachability
  requests on a chaotic system refuse when they exceed the declared
  predictability horizon; a finite parameter-domain root remains independent
  of that time horizon. Exact long chaotic trajectories always refuse:
  missing chaos classification, incompatible horizon units, still-inside-
  horizon misclassification, and beyond-horizon `NoUsefulBound` routing are
  distinct typed causes with doctrine-supported reformulations.
- Decision tolerance is contextual and does not change claim/evidence
  compatibility. Relaxing it cannot turn a route into a refusal.
- `ClaimRouteDecision::render_record` is deterministic line-oriented
  provenance containing the request, assumptions, doctrine row, capability
  maturity, outcome/cause, reformulation, and all no-claim boundaries. Schema
  v1 deliberately defines no durable identity or transport; any future
  content-addressed encoding requires explicit registry governance. Nested
  extents and chaos bases are revalidated by `ClaimRequest::try_new`, so direct
  enum construction cannot bypass finite/positive/unit invariants.
- `fs-thrust-e2e` is the first L6 adopter. Its long-horizon drift claim records
  route `CR-05` and the required statistical/model evidence while its current
  unchecked-RK4 outputs remain `Estimated`.
- `tests/chaotic_doctrine_demonstrator.rs` is the paired E09 proof fixture. The
  same fixed-step Lorenz-63 discretization produces (a) an outward-rounded
  interval-width trajectory classified as `NoUsefulBound` for `CR-08` and
  (b) a bounded odd long-run observable routed through `CR-05` and inspected
  with `GaussianMixtureCs`. The continuous model's origin linearization adds
  a positive dominant-eigenvalue enclosure for `CR-04` and a closed-form
  interval bracket for the unstable mode's tenfold-amplitude event under
  `CR-01`. A symmetry-randomized synthetic population gives the represented
  RK4 map an independently checkable zero-mean truth.
- The demonstrator names G0/G3/G5 obligations directly: typed route separation,
  time-unit rescaling and parameter perturbation, synthetic-truth coverage at
  every retained confidence-sequence checkpoint, and bit-identical same-ISA
  replay of the curve, observations, routes, report, and report identity. The
  retained curve is replay data, not yet a policy-frozen cross-ISA golden.
- The interval path encloses only the stated discrete RK4 map; it is not a
  validated continuous-time reachability tube. The confidence sequence is
  conditional on the declared bounded symmetric sampling law and does not
  validate the Lorenz model or pseudorandom independence. The two local
  `Verified` colors cover only the retained interval numerics for the stated
  continuous-model linearization and do not transfer to the nonlinear long
  trajectory. The dissipative model asserts no conserved quantity, and the
  final claims table records that route as not applicable rather than forging
  a balance certificate.
- No-claim boundary: routing is a governance plan. It does not prove that a
  capability ran, that a model or assumption is valid, that a required evidence
  object exists, or that a claim is scientifically true or runtime-admitted.

## Doctrine and proposals (`doctrine`, `proposals` modules)

- `principles() -> &[Principle]` — the eight design principles P1–P8 (id, name,
  statement); `rules() -> &[GovernanceRule]` — the four governance rules
  (number, name, statement).
- `proposals() -> &[Proposal]` — the nineteen proposals in composite (Mean)
  order, each `{ id, name, phase, mean, kill_metric, owning_bead, receipt }`.
  `governance_audit() -> GovernanceAudit` enforces that every proposal
  DECLARES a kill metric AND an owning bead (Governance Rule 2), counting how
  many are instrumented; `proposals_json()` emits the deterministic
  machine-readable record.

## Expansion-program register (`program_risks` module)

- `ProgramRiskId` is the namespace `PR-001` through `PR-012`; it is deliberately
  disjoint from the original `RiskId::R1` through `R10` runtime register.
- Every `ProgramRisk` row carries a named workstream and owning Bead, likelihood
  and impact, a leading indicator, a numeric comparator/threshold/unit/typed
  domain/minimum-sample trigger, mitigation, contingency (kill/refuse/escalate),
  residual likelihood and impact, and one E0–E7 review gate.
- `program_risks()` returns the twelve rows in canonical id order;
  `program_risk(id)` performs total typed lookup; and
  `program_risk_register_json()` emits the deterministic ledger artifact.
- `assess_program_risks(observations)` always emits twelve ordered rows. Missing,
  duplicate, non-finite, unit-mismatched, out-of-domain, and under-sampled
  evidence is non-green. Only one finite, correctly unit-tagged, in-domain,
  sufficiently sampled observation below its declared trip condition is
  `Clear`. Caller units are retained only as a 64-byte UTF-8-safe preview plus
  their exact original byte length.

## Public types and semantics

- `GraphNode` has typed constructors for exact claims, authority-state
  candidates, assumption sets, evidence, checkers, falsifiers, consumers, and
  counterexamples. `GraphSnapshot::new` canonicalizes those nodes plus the
  Phase 0B-A support/attack edges and publishes one root only after endpoint,
  exact counterexample/edge-evidence, duplicate, and support-DAG validation.
- `FixedRate` and `DoubtProfile` retain the exact calibrated-uncertainty,
  attack-coverage, independent-support, and assumption-resolution inputs.
  `DoubtProfile::combined` conservatively rounds the union of named doubt
  sources outward on a one-million-part fixed-point lattice.
- `AnytimeAccountingCandidate` binds a named method/version, observation
  count (nonzero), state root, and evidence artifact without claiming the method
  or artifact is valid. `AllocationCandidate::new` additionally requires the
  exact graph, claim, and validated `LaneCharter`; it refuses a charter that
  does not mint the claim's proof lane and derives the independence class from
  that charter rather than a caller-supplied bare class hash.
- `plan_allocations` and `plan_allocations_with_cancel` return an immutable
  `AllocationDecisionCandidate` containing the complete deterministic ranking,
  selected reservation candidates, exact used/reserved/unused/unallocated
  budget decomposition, explicit no-action result, inspectable
  doubt/prior/correlation/full-anytime state, policy/model/sensitivity roots,
  and content identity.
- `RiskId` (`R1`..`R10`) with `RiskId::ALL` and `code()`.
- `InstrumentationReceipt::new(subject, dashboard, verifier,
  evidence_artifact, verified_day)` validates mandatory provenance and returns
  an opaque receipt. Its private fields prevent accidental identity drift;
  accessors expose the dashboard, verifier, evidence-artifact content hash,
  verification day, and receipt identity. `receipt_identity()` is the replay
  oracle.
- `Risk { id, name, description, mitigation, early_warning, threshold, owner,
  receipt }` — `early_warning` is the metric that makes the risk visible before
  it is fatal; `owner` is the bead that owns the mitigation; `receipt` is the
  optional evidence-bearing instrumentation assertion (`None` is the honest
  baseline).
- `register() -> &'static [Risk]` — the canonical R1–R10 in order;
  `risk(id) -> &'static Risk` for lookup.
- `audit(today_day) -> RiskAudit` / `audit_slice(&[Risk], today_day) ->
  RiskAudit` — checks every
  risk has a non-empty early-warning metric AND an owner, counts how many are
  instrumented, and separately lists schema gaps and operational receipt gaps.
  `declared_schema_ok()` and `operationally_managed()` deliberately expose the
  two different verdicts. Empty audit scopes and duplicate risk ids fail closed;
  success requires the declared/verified counts to equal the nonzero total.
- `to_json(today_day) -> String` — a deterministic machine-readable JSON array
  with JSON-escaped strings for dashboards / CI gates. Every row carries the
  unambiguous instrumentation status and either `receipt:null` or the complete
  receipt provenance (dashboard, day, verifier, evidence artifact, identity).

## Trust boundary: declaration vs live operation (bead xpck.9)

The audits report TWO verdicts, never one: `declared_schema_ok()`
(every entry names a metric and an owner — pure schema) and
`operationally_managed()` (every metric VERIFIED live). The former
single `ok()` collapsed these and rendered the zero-instrumented
registry as green — the false-green this bead removed. Instrumentation
is EVIDENCE, not a flag: an entry counts as verified only through an
`InstrumentationReceipt` that binds the subject id, dashboard locator,
verifier identity, supporting evidence-artifact content hash, and verification
day. The canonical encoding uses tagged, `u64`-length-prefixed fields under
BLAKE3 derive-key domain
`frankensim.fs-govern.instrumentation-receipt.v1`; all receipt fields are
private. Subject replay, a future verification date, missing provenance, stale
evidence, or an inconsistent identity fails closed (`BadReceipt`/`Stale`).
Audits and JSON take `today_day` (days since 2026-01-01) explicitly, so verdicts
are deterministic and replayable.

The BLAKE3 root is an **unkeyed content identity, not an authentication tag or
signature**. It provides collision-resistant identity and accidental-tamper
detection; it does not prove that the dashboard was live, that `verifier` was
authorized, or that the evidence artifact is scientifically adequate. The
canonical registry remains code-reviewed governance data, and issuer trust /
artifact checking are deployment policy. Calling a public hash an
"authentication fingerprint" would overstate this crate's security contract.

## Invariants

- The register declares all ten risks while honestly remaining operationally
  red until receipts are installed.
- `register()` and `RiskId::ALL` share the same order.
- `to_json()` and `audit()` are deterministic.
- Receipt identities change when any semantic field changes, are bound to one
  governed subject, and cannot be mutated through the safe public API.
- The program register has exactly twelve unique rows in `ProgramRiskId::ALL`
  order, and every trigger contains a finite number, explicit unit, typed
  numeric domain, and positive sampling floor.
- Program assessment is input-order independent and cannot become all-clear by
  omission, duplication, malformed units, invalid numeric domains, or NaN.
- Graph snapshot identity is input-order invariant and moves when any node or
  support/attack edge identity moves. Edge evidence must be present and bound to
  the exact target. Consequence counts at most the maximum authority weight per
  reachable exact claim and each consumer identity once; support decomposition
  or authority history cannot multiply it.
- Attacks propagate through downstream support reachability exactly once per
  attack edge and cannot reduce the affected consequence-times-doubt score.
- Allocation rankings are input-order invariant. Selected work contains at
  most one candidate per exact proof lane, validated independence class, and
  declared correlation class; selected cost never enters the no-action reserve
  or exceeds the bounded work-unit budget. The full four-axis portfolio cap is
  a separate `PortfolioLedger` admission and is not asserted by this planner.
- Refusal or cancellation returns no partial allocation decision. Fixed-point
  doubt and consequence/score/budget arithmetic either remain representable or
  fail with a structured overflow.
- Every mechanism is admitted only under the lane that minted it; every
  surviving member of a comparison independently keeps its declared
  independence class occupied.
- Retained decisions, primary/conflict idempotency bindings, and their
  variable-size canonical payloads remain within fixed caps. Capacity reserved
  for active terminal transitions is unavailable to unrelated traffic.
- The traceability registry contains exactly the thirty charter requirement
  ids and the complete canonical PO-1..PO-25 index. Generation is deterministic
  and cannot emit a partial ledger when any owner, gate, evidence route, proof
  link, boundary, or status is absent.

## Error model

`InstrumentationReceipt::new` returns `ReceiptError` for an empty subject,
dashboard, verifier, or an all-zero missing-evidence artifact sentinel. Audits
report missing, stale, future-dated, subject-mismatched, and otherwise
inconsistent receipts as data and fail closed; they do not panic or silently
promote coverage.

The expansion-program evaluator is total over its bounded slice input: evidence
defects are represented by `AssessmentStatus`, not panics. The caller remains
responsible for bounding the number of supplied aggregate observations; output
and retained unit text remain bounded by the fixed twelve-row register and unit
preview limit.

Proof-lane APIs return `LaneError` for empty/oversized preflighted inputs,
lane/mechanism mismatches, occupied lanes/classes, envelope/cap failures,
invalid terminal receipts, idempotency conflicts, and exhausted retained-log
capacity. Capacity exhaustion never evicts replay authority and never mutates
governed admission state.

Evidence-graph constructors and planners return `GraphError` for missing or
oversized inputs, invalid rates/policies, duplicate semantic identities,
unknown or mismatched endpoints, self/circular support, arithmetic overflow,
snapshot/lane mismatch, duplicated work, absent required anytime-accounting
data, infeasible floors, and cancellation. Errors never fall back to an empty
graph, zero consequence, or partially published decision. A bounded feasibility
search that reaches its state cap returns an explicit search-limit error rather
than a false infeasibility verdict.

Traceability generation returns a `TraceabilityAudit` rather than output when
the source is empty, oversized, duplicated, incomplete, or contains a dangling
reference. Diagnostics name the exact requirement and field; no missing-field
case is collapsed into an unstructured string or silently defaulted.

## Determinism class

Fully deterministic — pure functions over `const` data, no RNG or I/O.

## Cancellation behavior

Most modules are synchronous pure functions with no cancellation surface.
`plan_allocations_with_cancel` is the bounded exception: it polls the supplied
pure cancellation predicate during input validation, every active floor pass,
each feasibility-search state, ranking, and both before and after receipt
construction. Cancellation returns
`GraphError::Cancelled` and no decision candidate. This is a planning-boundary
protocol, not an asupersync execution scope or durable request-drain-finalize
receipt.

## Unsafe boundary

None. `#![deny(unsafe_code)]` via the workspace lint.

## Feature flags

None.

## Conformance tests

`tests/claim_router.rs` (E09 G0/G3): every doctrine row, the claim-by-system
request matrix, typed extent/horizon/chaos/unit refusals, canonical assumption
ordering, tolerance monotonicity, malformed constructor refusal, deterministic
provenance, and explicit no-authority boundaries.

`tests/evidence_graph.rs` (Phase 0B-C G0/G2/G3/G4): canonical snapshot and
decision permutation invariance; exact identity mutation; duplicate/unknown/
mismatched endpoint and circular-support refusals; consequence reachability,
diamond deduplication and support decomposition; attack accounting; checked
overflow; fixed-rate doubt laws; score/tie determinism; budget conservation,
floors, no-action, one-lane/independence/correlation backstops and anytime
accounting; seeded consequence-times-doubt priority without starvation; prior,
utility and correlation sensitivity; and cancellation with no partial result.

`tests/register.rs` (Part V, 10 cases): all ten risks present + ordered;
every risk has a metric/owner/mitigation; owners are real bead ids; lookup;
the canonical audit is complete with an honest zero-instrumented baseline;
`audit_slice` detects missing metric AND owner on an incomplete entry, rejects
empty scopes and duplicate ids (the audit is not vacuous), and fails closed on
subject-replay/future/stale receipts;
missing provenance is rejected; changing subject, dashboard, verifier,
evidence artifact, or day changes the identity; JSON includes explicit receipt
provenance; determinism.

`tests/governance.rs` (8 cases): eight principles P1–P8; four rules numbered
1–4 (Rule 2 = kill-criteria enforcement); all nineteen proposals present with
unique ids and in descending composite order; every proposal declares a kill
metric + bead-id owner; the governance audit is complete with a zero
instrumented baseline; owner mapping spot-checks; `proposals_json` is
well-formed + deterministic.

`tests/program_risks.rs` (G0): exactly twelve ordered unique rows; an exact
twelve-row owner/trigger/review-gate mapping lock; complete quantitative
schemas and review gates; exact comparator boundaries; fail-closed
missing/duplicate/non-finite/unit/domain/sample handling; integer/fraction
domain checks; input-order-independent assessment JSON; and deterministic
numeric-threshold register serialization.

`tests/traceability.rs` (G0): exact thirty-requirement and PO-1..PO-25 closed
inventories; canonical completeness and link coverage; one named diagnostic
for every required row field; deliberately orphaned owner detail; duplicate
requirement and dangling/repeated PO refusals; missing/noncanonical/duplicate-
owner PO index failures; success and complete failure-audit permutation
invariance; empty-scope and exact/plus-one row, PO-link, owner, scalar, id,
summary, and reference caps; declaration-only authority enforcement; and exact
generated JSON column/index coverage.

`tests/traceability_fs.rs` (G0/G3): exact byte/hash receipts, canonical source
order, source-mutation identity sensitivity, declaration-only ledger binding,
bounded Beads record/line/nesting envelope and unique-id refusals, individual
and aggregate byte caps, strict relative paths, regular-file metadata, complete
source-class coverage, limit validation, duplicate-locator/cross-source-id
refusal, complete PO-owner presence, exact missing-PO/owner diagnostics,
declaration-before-join failure order, and proof that tracker status changes
move the bound source identity without changing lexical owner admission.

`tests/lanes_e2e.rs` (bead rjoq.6 slice 2): the cross-crate no-mock
composition — fs-govern admission persisted into a FrankenSQLite-backed
fs-ledger (events + content-addressed preregistration/refutation/
decision-log artifacts), fs-package claims re-checked solver-free by
fs-checker incl. a mismatched-root refusal, fresh-ledger byte-for-byte
replay, and an idempotent full-retry pass.

`tests/wedge_audit.rs` (bead f85xj.1.5, G0/G3/e2e): byte-identical artifact
and log replay, complete measured-input/scoring/sensitivity/baseline/kill/
ratification composition, typed missing-evidence refusal, deterministic binary
stdout/stderr, a seeded missing-evidence warning with an actionable repair, and
stable duplicate-argument refusal with no partial artifact.

`tests/lanes.rs` (bead rjoq.6, cases lane-001..lane-009): G0 identity and
state-machine laws (canonical collapse, per-field mutation sensitivity,
lane-bound mechanism/comparison/successor authority, same-lane refusal with
unchanged state, terminal exactly-once release, receipt validation incl. zero
evidence and self-supersession); G3
split/merge adversaries (independence-class backstop, comparison-evasion
refusal, undeclared-candidate refusal, surviving-candidate class retention);
G4 crash/retry idempotency (replay without double-charge, one-row stable
key-conflict refusal, refusal replay); G0 global mechanism-cap and independent
work/memory/reviewer/falsification-capacity boundaries for both global and
comparison envelopes; G5 whole-ledger and acceptance-complete JSON replay with
explicit truncation/cap metadata; bounded-retention refusal with a terminal
slot held for active work. Each same-lane, global-cap, terminal-release, and
identity guard has a test that fails if the guard is removed.

## No-claim boundaries

- Evidence-graph nodes, edges, anytime-accounting records, doubt inputs,
  correlation classes, scores, and allocation decisions are descriptive
  candidates. Their public constructors and BLAKE3 identities do not prove
  endpoint evidence is authentic, uncertainty is calibrated, correlations are
  honestly declared, optional-stopping validity holds, a selected reservation
  is durable, or a claim is true. The planner does not execute `fs-eproc`,
  mutate `PortfolioLedger`, or widen into the Phase 0B-A private authority
  types. Those are explicit downstream checker/ledger responsibilities.
- This crate encodes the risk register as governance DATA; it does not itself
  measure an early-warning metric, fetch an evidence artifact, authenticate a
  verifier, or prove dashboard liveness. A dashboard/CI supplies that evidence
  and deployment policy establishes issuer authority. The audit enforces that
  each risk declares a metric + owner and fails closed when receipt evidence is
  absent or malformed; it cannot establish the truth of an issuer's assertion.
- The original R1–R10 register and the PR-001–PR-012 expansion-program register
  are separate authorities. Neither namespace silently substitutes for the
  other, and neither measures its own leading indicators.
- Program-risk thresholds are governance trip points over caller-supplied
  aggregates. They do not establish scientific validity, automatically execute
  a contingency, or prove that the named Bead owner has reviewed the result.
- Bead-id owners in governance declarations remain string references. The
  filesystem adapter may read exact caller-selected Beads JSONL bytes, but it
  validates only a conservative lexical object envelope and unique canonical
  top-level ids. The owner join additionally confirms that every declared PO
  owner id is present. Neither path opens the Beads database nor interprets
  status, dependencies, closure, assignment, ownership truth, or scientific
  evidence semantics.
- The canonical traceability rows are governance declarations. They do not
  attest that an owner exists in the current tracker snapshot, that a benchmark
  ran, that a milestone closed, or that a scientific claim is verified. A
  filesystem receipt binds exact Beads/contracts/registry bytes and the owner
  join proves lexical owner-id presence only. Higher tooling must join admitted
  lifecycle, dependency, contract-clause, and V&V evidence semantics before
  persisting an immutable generated artifact; a closed Bead must never be
  translated directly into scientific proof status.
- Filesystem loading uses bounded synchronous `std` I/O and has no `Cx`; it
  makes no cancellation-latency, hostile-directory race resistance, sandbox,
  signature, authorization, or durable-persistence claim. Deployments that
  admit adversarially mutable roots need a stronger capability-scoped adapter.
- The lane ledger is the admission STATE MACHINE, not durable storage: the
  `FinalizationReceipt`'s `ledger_artifact` and the comparison's
  preregistration artifact are content references whose durable
  finalization, issuer authority, and scientific adequacy are established
  by fs-ledger/fs-package/fs-checker integration and deployment policy.
  The cross-crate no-mock E2E lives in `tests/lanes_e2e.rs` (dev-deps
  only): two independent theorem lanes plus one preregistered in-lane
  comparison drive fs-govern admission with every decision row persisted
  as a real fs-ledger event, the preregistration and refutation
  artifacts content-addressed in the ledger (the finalization receipt
  seals a hash that actually exists there), the outcome packaged as
  fs-package claims and re-checked solver-free by fs-checker (with a
  mismatched-root refusal probe), and the whole request sequence
  replayed byte-for-byte on a fresh portfolio ledger plus an idempotent
  full-retry pass. The G4 persistence-fault drill (same file) crashes
  the process mid-sequence — in-memory portfolio dropped, design-ledger
  handle closed — reopens the same path, proves pre-fault decision
  artifacts survive byte-for-byte, re-persists the recovered prefix as
  a DEDUPE (no double write), and converges the full re-execution to
  the never-crashed control bytes with idempotent retries absorbed.
  In-crate retention exhaustion (the governed store's own fault
  surface) is pinned by lane-009. NOT claimed: kernel-level I/O fault
  injection, torn/partial-write simulation, and media corruption —
  those live with fs-ledger's own crash-recovery battery and
  deployment policy.
- Independence classes are DECLARED. Canonicalization defeats cosmetic
  splits and the class backstop defeats partition gaming among honestly
  labeled lanes, but the crate cannot algorithmically prove that two
  falsifier families are genuinely independent — adversarial mislabeling
  is a governance-review matter, bounded in damage by the global caps.
- Non-`Clone` `&mut self` atomicity covers one in-process authority value and
  its retries; a
  multi-process admission service needs an external serialization or the
  ledger-backed successor.

## Program metrics dashboard (`program_metrics` module, bead f85xj.16.4)

This module lives in `fs-govern` rather than `fs-report` for a load-bearing
reason: `xtask` consumes it, and `xtask` must remain buildable when a pinned
sibling is broken. `fs-report` transitively reaches `fs-exec`/asupersync and
`fs-ledger`/FrankenSQLite, so hosting it there made the policy-gate tool
unbuildable during exactly the sibling outages `check-constellation` exists to
report. `fs-govern`'s cone (`fs-blake3`, `fs-evidence`, `fs-vvreg`, `fs-wedge`)
is sibling-free.

- `program_metrics` — the program-level dashboard, one altitude above the
  per-study notebook. `MetricCell` is the load-bearing type: `NoData { reason,
  unblocked_by }` for a metric with no measurement machinery, and
  `Measured(MetricObservation)` for a real value including a real zero.
  `MetricObservation::Ratio` carries a `NonZeroU64` denominator, so an empty
  population is unrepresentable as `0%`. `MetricRow::try_new` requires a
  non-blank honesty statement on EVERY row and at least one source reference on
  every measured row. `MetricHistory` is an append-only, strictly increasing
  generation list used solely as a trend basis; `build_dashboard(rows, history)`
  projects both into a `ProgramDashboard` whose `render_markdown`,
  `render_json`, and `render_history_line` are pure. `ProgramSources` and
  `frankensim_rows` hold this program's concrete metric set; they take typed
  registry values and perform no I/O, so the projection cannot reach past what
  the caller already loaded.

`program_metrics::DashboardError` is the module's fail-closed refusal:
`ResourceLimit`, `InvalidMetricField`, `DuplicateMetric`,
`MissingSourceCitation`, `NonMonotonicHistory`, `EmptySourceRegistry`,
`UninterpretableSource`, and `UnseededCorpus`. Refusal is total: no partial
dashboard is produced. Two refusals are load-bearing rather than defensive.
`EmptySourceRegistry` treats an empty registry as a READ FAILURE instead of a
program containing nothing, because the upstream `capability_levels` extractor
skips rows it cannot parse and would otherwise yield the most flattering
possible answer. `UnseededCorpus` refuses a caller-built corpus so a synthetic
registry can never masquerade as public program state.

`program_metrics` renders byte-identically from identical inputs. Rows are
keyed by `(family index, id)` in a `BTreeMap`, so caller order cannot move the
artifact; source references are a sorted, deduplicated set. The module performs
NO floating-point arithmetic — ratios are exact integers and percentages are
rendered from `u128` integer basis points — so no render can drift with
rounding mode or build mode, and ratio comparison is exact cross-multiplication
rather than division. Both identities are domain-separated BLAKE3 over
length-framed typed fields, never over rendered bytes: `source_identity` binds
the metric VALUES alone, and `identity()` binds the whole projection including
computed trends. Because `source_identity` excludes trends, two generations
sharing it were provably computed from identical values, which is what makes an
`unchanged` trend a statement rather than a coincidence of equal renders.

Conformance: `tests/program_metrics.rs` a measured
zero rendering as a real zero while an unmeasured row renders `NO-DATA`, with
NEGATIVE assertions in both directions so neither can be laundered into the
other; exact integer ratios, `NonZeroU64` denominators, and shape-mismatched
comparison claiming no movement; trend arithmetic across two recorded
generations in both declared directions plus `NewlyMeasured`, `LostData`,
`NotComparable`, and `NoPrior`; the seeded regression visibly flipping a cell
to `WORSENED` in both renders; `sources_identical_to_prior` distinguishing a
provably static program from two renders that merely agree; history lines
recording values and source identity but never derived trends; G5 byte-identity
of both renders and the identity across independent builds; caller-order
independence; fail-closed admission compared against exact error values
(including the mandatory honesty statement and the uncited measurement); and
the real seeded registries projecting the live metric set, with the
caller-built-corpus and empty/uninterpretable maturity-registry refusals.

No-claim boundaries:

- `program_metrics` reports COVERAGE AND MOVEMENT, never correctness. A metric
  trending in its better direction is not evidence that any underlying claim is
  true; `externally-anchored-claim-cells` counts references ATTACHED to a cell,
  not agreement with them; and `adversarial-suite-execution` counts challenges
  RUN, not challenges survived. Supplying rows or a history grants no authority.
- The dashboard's `unchanged` trend is a statement about recorded values only.
  It cannot detect a change that occurred and reverted between two recordings,
  and the history is a caller-recorded artifact, not an authenticated ledger:
  the module verifies that generations strictly increase, not that anyone
  actually recorded them honestly.
- The metric set is deliberately incomplete and ships that way. Rows whose
  machinery does not exist render `NO-DATA` with the tracked work that would
  make them live; that visible gap list is the artifact's purpose, not a defect
  to be filled with proxies.

## Cross-repository compatibility suite (`compatibility` module, bead f85xj.13.4)

Makes a sibling pin change a tested, recorded event. `SURFACES` registers, per
sibling, the load-bearing claims FrankenSim depends on and the FrankenSim tests
that exercise them; `SiblingSurface::selector` renders the exact `cargo test`
invocation, and returns `None` for an uncovered surface so no runnable command
can be shown for a sibling with no coverage. `pin_delta` compares a recorded
pin set against a live or candidate one and returns the movement of EVERY
sibling — including unchanged, added, and removed — so a disappearing sibling
cannot be silently ignored; `PinDelta::describe` names the sibling and both
endpoints, which the aggregate lock hash structurally cannot.

`evaluate_bump` adjudicates fail-closed. Refusal is total, and every failing
condition is reported at once. `SuiteOutcome::NotRun` is never green, and
`Executed { passed: 0, .. }` is refused as well: a selector that matched
nothing is not evidence. Coverage is required for every moved sibling and for
every `P1`/`P2` surface regardless of movement, because one sibling's move can
break another's surface. A moved sibling that is unregistered, or registered
but uncovered, is refused rather than admitted by default. `EmergencyClass` is
a closed set, so convenience, upstream features, and version freshness are
unrepresentable as emergency justification.

`coupled_golden_surfaces` makes the pin-versus-golden discipline enforceable
instead of advisory. Golden ids are `crate:surface`, so a golden is coupled to
a sibling exactly when its owning crate consumes that sibling at runtime;
`SiblingSurface::runtime_consumers` carries that measured mapping. Ownership is
matched on the whole segment before the colon, so `fs-ad` (frankentorch's
consumer) does not capture `fs-adjoint`. The golden set is supplied by the
caller rather than read here, keeping the module free of I/O; a non-empty
coupled set with a `NoGoldenSurface` disposition is a refusal that names the
surfaces.

This module is hosted here rather than in a higher-layer crate for a
load-bearing reason: `fs-govern`'s cone is sibling-free, so the machinery that
adjudicates a sibling bump keeps building while a sibling is broken.

Conformance: `tests/compatibility.rs` pins registry integrity (every registered
test cites a claim its own surface declares; every uncovered surface records
why; covered surfaces render a selector and uncovered ones do not), the real
2026-07-24 seven-sibling drift as the delta fixture, added/removed reporting,
and five negative bump cases — unrun, failing, zero-test execution, missing
result, and a moved-but-uncovered sibling — plus the admitted path, render
determinism, and the 2026-07-25 exact-head release-train record. That record
binds the reported whole-target results to the candidate heads, derives the
complete 24-surface golden implication from runtime-consumer ownership, and
records the release owner's explicit `Unaffected` disposition.

No-claim boundaries:

- The module RECORDS and ADJUDICATES. It runs no tests, reads no lock file, and
  observes no checkout; callers supply pin rows and executed outcomes. An
  admitted verdict means the declared suite passed AS REPORTED, never that the
  sibling is correct or that the reporter was honest.
- Registered coverage is not proof of adequacy. A surface can be green and
  still miss the behaviour a bump actually changed; the claim list states what
  is exercised, not what is sufficient.
- The 2026-07-25 fixture records exact candidate heads and outcomes from suites
  executed outside this module after release-owner authorization. It does not
  execute those commands or inspect the checkouts, so the fixture cannot prove
  its own report. A green record is also not a published pin:
  `constellation.lock` publication remains an external, fail-closed step.

## Instrument selector and bake-off receipt governance (`frankensim-rc-1109-root-3gc12.10.3`)

- **`selector` (`src/selector.rs`):** Moved from `fs-couple` into
  `fs-govern` (`layer = "UTIL"`). Parses `instrument-claims.json` snapshots
  (`REGISTRY_SCHEMA_V1`), enforces D19/D25 admission and pre-gated CPU-panic
  fallback rules, and emits deterministic `fs-blake3` content-addressed
  `SelectionReceipt` (`SELECTION_RECEIPT_SCHEMA`) records with zero physics.
  Live audio requires a green, explicitly assigned claim, a measured release
  row and sufficient tier headroom. `MeasuredBudget::parse` binds the reviewed
  quantity to the v1 measurement bytes because the file names only the filling
  and image. `Selector::select_measured` checks that exact reference, fixture,
  state count, audio block size, sample rate and host. The caller supplies
  those operating conditions. A path alone grants no playback rights.
  Switching a running voice into a hold mid-note requires both a state
  lift and a settled gesture, even when only the hold fits the budget.
  A deferred receipt names the target but sets `render_audio` to false.
  The next control point can select it once settled or at a phrase boundary.
  `Selector::select` supplies no measurements. Declared experiments and
  non-audio peak queries remain available. Refused rows never qualify.
- **`bakeoff` (`src/bakeoff.rs`, 697 lines):** Moved verbatim from `fs-couple`
  into `fs-govern` (`layer = "UTIL"`). Encodes D21 menu-preserving bake-off
  verdicts (`BakeoffOutcome::{KeepBoth, KeepSubset, RefuseNewcomer}`) and
  canonical `fs-blake3` content-addressed `BakeoffReceipt` (`BAKEOFF_SCHEMA_LINE`)
  artifacts with zero physics and zero external runtime dependencies beyond
  `fs-blake3`.
- Editing either governance module now rebuilds only `fs-govern` (`UTIL`,
  sibling-free cone) rather than 1M-line `fs-couple`.


## Horizon Trigger C — Proposal C VoI Readiness (`horizon_voi` module, bead `frankensim-epic-addendum-xpck.5.2`)

- **Three-way production join:** `evaluate_trigger_c` / `mint_trigger_c_receipt`
  (and cooperative cancellation twins `*_with_cancel`) join retained Proposal-3
  `UncertaintyInventoryEntry` records, Proposal-9/2 `CheapSweepCapabilityReceipt`
  records, and governed `OperatorModeReceipt` records for `primary_vertical`
  at `observed_epoch_secs`.
- **Governance Rule 4 circularity discount:** `OperatorMode::HumanDriven`
  always emits `TriggerCVerdict::Rule4HumanDrivenDefer` (`VoiTriggerDisposition::Defer`,
  `circularity_discount_applied = true`). `OperatorMode::AgentOperator` requires
  `governed_transition_recorded == true`; ungoverned claims refuse fail-closed
  (`UngovernedOperatorTransition`), and conflicting modes refuse (`MixedOperatorModes`).
- **Live-capability and freshness enforcement:** `CapabilityLiveness::ClosedCodeOnly`
  and `Retired`, incomplete inventory entries, zero sweep capacity, unverified
  replay, or expired timestamps (`observed_epoch_secs > valid_until_epoch_secs`)
  defer (`DeferPrerequisiteUnmet`). Corrupt zero roots, synthetic evidence,
  duplicates, vertical mismatches, non-finite wall times, cap breaches, and
  cancellation fail closed (`NoData`).
- **Canonical receipt & no-claim:** Receipts hash canonically sorted inputs under
  `TRIGGER_C_RECEIPT_DOMAIN` (order-invariant), retain `voi_scientific_authority_claimed = false`,
  and carry `TRIGGER_C_VOI_NO_CLAIM` ("VoI recommendations remain estimated decision
  support and never create scientific authority.").
- **Conformance:** `tests/horizon_voi.rs` covers happy activation, Rule-4
  deferral, missing prerequisites, exact expiry and one-past expiry, closed-code /
  zero-capacity / unverified-replay / incomplete mutants, mixed/ungoverned/corrupt/synthetic
  refusals, receipt-order invariance, monotonicity under evidence removal, and
  caps/cancellation.

## Horizon Trigger A — Proposal A Certified-RB 20% Query-Coverage Gate (`horizon_rb_coverage` module, bead `frankensim-epic-addendum-xpck.5.3`)

- **Exact integer 20% gate:** `evaluate_trigger_a` / `mint_trigger_a_receipt`
  (and cooperative cancellation twins `*_with_cancel`) freeze
  `FrozenWedgeDenominator` and test `served_certified * 5 >= declared_denominator`
  in overflow-free `u128` arithmetic (no floating-point rounding across 20%) with
  `leak_alarm_count == 0`.
- **Eligibility & honesty boundaries:** Only `QueryServiceKind::CertifiedRb`
  queries within the frozen time window, inside `[param_range_min, param_range_max]`,
  served by a fresh (`observed_epoch_secs <= valid_until_epoch_secs`),
  independently checked (`certified_bounds_verified == true`) RB model with
  `leak_alarm_triggered == false` enter the certified numerator. Out-of-range
  RB service refuses (`OutOfRangeRbService`); denominator tampering refuses
  (`DenominatorMismatch`); `EstimatedCoarseView`, expired models, unverified
  bounds, and all-level leak alarms never count toward activation.
- **Park-without-erasure:** Below 20% (or with any leak alarm), emits
  `TriggerAVerdict::ParkCertification` while setting
  `estimated_coarse_views_preserved = true`, `closed_beachhead_history_preserved = true`,
  and `validates_non_rb_or_out_of_range_queries = false` (`TRIGGER_A_NO_CLAIM`).
- **Order/chunking invariance, caps, and prefix retention:** Canonical sorting
  and `ProposalAPremises::from_query_chunks` guarantee identical `receipt_hash`
  across query orderings and chunkings, refuse over-cap inputs before allocation,
  and retain exact `processed_prefix` with `NoData` on cancellation.
- **Conformance:** `tests/horizon_rb_coverage.rs` covers 0, one-below (`1999/10000`),
  exact (`2000/10000`), and one-above (`2001/10000`) boundaries, expired/unverified/coarse/leak
  cases, out-of-range/denominator/empty/corrupt refusals, chunking/order invariance,
  exact cancellation prefix retention, and caps.

## Quarterly Horizon Trigger Adjudication (`horizon_quarterly` module, bead `frankensim-epic-addendum-xpck.5.8`)

- **Exact seven-child join:** `adjudicate_quarterly_horizon` /
  `adjudicate_quarterly_horizon_with_controls` independently joins the exact
  seven Horizon trigger receipts (`.5.1`..`.5.7`: Proposals `11`, `C`, `A`, `4`,
  `13b`, `B`, `D`) at one frozen `QuarterlySnapshot`, verifying each entry's
  child Bead binding, source population, validity interval, threshold, budget
  ceiling, falsifier, fallback, non-zero replay root, operator-mode consistency,
  and per-trigger payload invariants.
- **Closed inert dispositions & no-claim:** Emits one inert decision per
  proposal from `{Activate, Defer, InstrumentOnly, DetectionOnly,
  ParkCertification, ReturnBudget, Kill, NoData}` with exact terminal
  cardinality `7`, `broad_horizon_activated = false`,
  `scientific_authority_minted = false`, `budget_moved = false`,
  `closed_beads_provenance_only = true`, order-invariant BLAKE3
  `adjudication_hash`, and `QUARTERLY_HORIZON_NO_CLAIM`.
- **Fail-closed controls & artifact-only replay:** Missing, duplicate, stale,
  conflicting, forged, cancelled, deadline-expired, or over-cap inputs drain
  cleanly and publish zero partial authority. `to_bounded_jsonl` and
  `verify_quarterly_jsonl_artifact` enforce bounded JSONL output and
  artifact-only replay verification.
- **Conformance:** `tests/horizon_quarterly.rs` covers the honest baseline,
  all eight dispositions, order invariance, missing/duplicate/stale/conflicting/forged
  refusals, 11 mutation guard kills, cancellation/deadline/caps, and parser
  faults; `scripts/ci/e2e_addendum_horizon_activation.sh` runs all eight
  Horizon trigger batteries with bounded JSONL, artifact-only replay, negative
  cases, terminal cardinality, and DSR command provenance.

