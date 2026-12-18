# CONTRACT: fs-rand

## Purpose and layer
Counter-based Philox streams keyed by LOGICAL work identity + deterministic
distributions (plan §6.7; P2's seed pillar). Layer: L1.

## Public types and semantics
- `philox::philox4x32_10(ctr, key)` — the Random123 block function, KAT-pinned.
- `StreamKey { seed: u64, kernel: u32, tile: u32 }` — the Cx-carried logical
  identity; field widths are contract (2⁶⁴ draws per stream, 2³² kernels/tiles).
- `Stream` — sequential view with RANDOM ACCESS (`Stream::at(key, index)`),
  `Copy` (forks diverge by IDENTITY, not state). Persisted replay uses
  `StreamCheckpoint { checkpoint_version, stream_semantics_version, key,
  index }`; `Stream::resume` accepts only both exact current versions.
- Canonical retained checkpoints are exactly 83 bytes from
  `StreamCheckpoint::to_canonical_le_bytes`: the 8-byte `FSRCKPT\0` magic,
  the exact 43-byte `org.frankensim.fs-rand.stream-checkpoint.v1` domain, and
  little-endian checkpoint version, stream-semantics version, seed, kernel,
  tile, and next index. `StreamCheckpoint::from_canonical_le_bytes` and
  `Stream::resume_retained` refuse truncation, trailing bytes, foreign magic or
  domain, and past or future versions before replay.
- Draws: `next_u64`, `next_f64` (53-bit, [0,1)), `next_below` (Lemire,
  deterministic rejection consumption), `next_normal` (Box–Muller on
  fs-math strict fns — cross-ISA deterministic SAMPLES), `next_normal_ziggurat`
  (bead 1za9: the ZIGGURAT perf path — deterministic `det`-generated table +
  deterministic rejection consumption; FAST-MODE-ONLY until a cross-ISA bitwise
  proof admits it to strict mode), `next_exponential` (inversion). BULK
  generation (bead 1za9): `fill_f64` / `fill_u64` fill via 8-lane batched
  `philox4x32_10_batch` (structure-of-arrays, auto-vectorizable) and are
  BITWISE-IDENTICAL to the sequential draws (index advances by `len`).
- `cbc::{CbcProblem, CbcBudget, CbcExecutionMode, CbcEstimate, CbcAdmission}` —
  allocation-free schema-v4 admission for exact component-by-component lattice
  construction. It stores one checked schedule in the sealed receipt, counts
  scored visits exactly through `phi(n)` while retaining every GCD/control
  attempt, binds the current executor/certificate schemas and actual Rust owner
  layouts, and models requested product/score/certificate payload plus phase
  overlap. Construction and certified receipts are distinct capabilities.
- `cbc_exec::{CbcExecutor, CbcTileShape, CbcPoll, CbcControl, CbcBoundary,
  CbcRunStatus, CbcRunReceipt, CbcExecutionContribution, CbcExecError}` —
  schema-v3 tiled transactional execution of the exact construction over an
  admission receipt (beads `6ys.20.3` / `.20.6` / `.20.7`). It is the
  construction authority consumed by both `Lattice::try_cbc` and `Lattice::cbc`;
  the pinned n=257 KAT and independent exact-score fixtures guard the generator
  semantics. Tile shape (candidate/point/limb blocks) and pause/resume splits
  never change the chosen vector or the debit total, and a resumed candidate
  finishing mid-tile strictly respects the remaining `point_block` and
  `limb_block` bounds before polling. Every atomic transition preflights BOTH
  remaining run allowance and admitted schedule headroom before any mutation or
  fallible reservation so `AllowanceShort` (`NeedAllowance`), `ScheduleOverrun`,
  and `Storage` refusals leave state bit-identically replayable. Entry and
  drain `CbcPoll` calls plus tile execution are panic-contained and transition
  into irreversible terminal `Poisoned` state (`into_lattice() == None`).
  Cancellation is observed at entry (even with zero or repeated allowance=1)
  and precedes exhaustion at every shared boundary (`Entry`/`PointBlock`/
  `CandidateBlock`/`Prefix`/`LimbBlock`), with `CbcRunReceipt` reporting
  exact `allowance_used + allowance_remaining == allowance_requested` and
  `max_poll_spacing`. `CbcExecutor::execution_contribution()` publishes an
  immutable `.20.10` execution contribution carrying explicit no-claim policy
  (no final certificate or E2E/DSR authority). `CbcExecutor::new` revalidates
  the sealed schema, schedule, layout, and budget before allocation; exact
  arithmetic refuses before mutation when its logical limb length would exceed
  the requested ceiling.
- `cbc_state::{CbcState, CbcContinuationAuthority, CbcDecodeLimits,
  CbcTargetCompatibilityClass, CbcCrossIsaPolicy, CbcLineageReceipt,
  CbcStateContribution, CbcStateAudit, CbcStateDiagnostic, CbcStateError,
  verify_cbc_state, verify_cbc_state_deep}` — canonical versioned little-endian
  state serialization, collision-resistant domain-separated SHA-256 identity,
  bounded iterative decode (every count/length checked against `CbcDecodeLimits`
  before fallible reservation), independent structural and deep exact-product
  checking without advancing the solver, non-reissuable continuation tokens and
  budget-partitioning forks, atomic idempotent slot publication, panic/cancel
  containment, and structured explain diagnostics with ranked fixes (bead
  `frankensim-epic-bedrock-6ys.20.8`). NO-CLAIM: `CbcAdmission::logical_state_bytes`
  and owner layout sizes remain host-ABI-specific (no cross-ISA memory-estimate
  equality claimed); cross-ISA migration requires explicit
  `CbcCrossIsaPolicy::ExactIntegerPortable` plus destination re-admission;
  parallel candidate scoring remains a later tranche.
- `qmc::{Lattice::try_cbc, Lattice::try_cbc_with_contribution, Lattice::cbc,
  CbcLatticeError, CbcFacadeContribution, CBC_FACADE_NO_CLAIM_POLICY,
  DEFAULT_CBC_BUDGET}` — the fallible synchronous facade admits caller-supplied
  work and requested-capacity state ceilings through schema v4, then drains the
  same exact executor with fixed 64×64 tiles and the admitted construction-work
  allowance without duplicating CBC logic or performing infallible facade
  allocations (executor storage failures surface as
  `CbcLatticeError::Execution(CbcExecError::Storage(..))`).
  `try_cbc_with_contribution` additionally emits an immutable `.20.10`
  `CbcFacadeContribution` carrying problem, explicit budget, schema versions,
  schedule/admission/generator SHA-256 digests, exact debited work, modeled
  logical-state bytes, and `CBC_FACADE_NO_CLAIM_POLICY`. The compatibility
  wrapper uses a fixed finite default of 1,000,000,000 work units and 64 MiB;
  it panics on refusal instead of bypassing admission. Schema/layout changes do
  not silently widen those policy values.
- `cbc_cert::{CbcPrefixCertificate, CbcCertError, verify_consistency,
  audit_minimality, verify_consistency_admitted, audit_minimality_admitted}` —
  schema-v2 per-prefix selection evidence produced by
  the executor when `enable_certificates` is called before any work: each
  scanned component binds the exact reduction root (the committed prefix
  itself — products are a pure function of `(n, prefix)`, no hash
  indirection), the exact winning numerator limbs, the winning equality
  class (mirror symmetry `c ↔ n−c` makes real ties structural; the chosen
  candidate is always the class minimum), the exact runner-up or its
  absence, the `(6n²)^e` denominator derivation, and the tie/admissible
  rule tokens. The checker is independent of executor STATE and recomputes
  from declared inputs, but shares the crate exact-integer/kernel/residue/GCD
  primitives and is not an independent arithmetic oracle. It has two honestly
  named modes: `verify_consistency` (cheap
  `O(n·|claims|)`: the declared candidates score as claimed) and
  `audit_minimality` (full `O(n²)` rescan: minimality by exhaustion);
  tampering with any bound field refuses in a named error class. The admitted
  variants additionally require a current schema-v4 `Certified` receipt for
  the same point count and a dimension covering the declared prefix; they
  reject hostile prefix/score/tie vector lengths against that receipt before
  checker allocation or exact arithmetic. This bounds the checker invocation's
  problem and input shape; it does not assert that checker work debits equal
  the executor schedule. Both checker modes reject non-canonical exact-score
  encodings before normalization: zero has no limbs, and a nonzero score has
  no high zero limb.
  Certificate production requires a schema-v4 `Certified` admission; its
  retained owner/prefix/score/tie payloads, third live score, and deterministic
  emission debits are included from admission.
- `cbc_cert::{CbcCertificateBudget, CbcCertifiedEstimate,
  CbcCertifiedAdmission, CbcCertifiedExecutor, CbcFirstComponentTheoremReceipt,
  verify_first_component_theorem, CbcCertificateReceiptHeader,
  CbcCertificateReceipt, CbcCertificateContribution, CbcChainAuthority,
  CbcChainVerificationReport, verify_certificate_chain_admitted,
  audit_certificate_chain_admitted, CbcCheckerMode, CbcCheckerBudget,
  CbcCheckerEstimate, CbcCheckerAdmission, CbcCheckerRunner, CbcCheckerReceipt,
  CbcCheckerOutcome, CbcCheckerUnknownReason, CBC_CERTIFICATE_NO_CLAIM_POLICY}` —
  separately admitted certified execution, atomic receipt publication,
  first-component theorem verification (`sum_{r=0}^{n-1} (7n²+6r²-6rn) = 6n³+n`
  for every unit `c` mod `n`, proving `z[0] = 1` uniquely under
  `lowest-candidate-wins`), linked prefix-chain auditing, and metered
  zero-allocation-during-run resumable/cancellable/forkable certificate
  checking (bead `frankensim-epic-bedrock-6ys.20.9`). Separate certificate-only
  and total work/memory ceilings are enforced before allocation; `finish_scan`
  preflights BOTH inner certificate units and receipt publication units before
  allocating or mutating `best`, sealing pre-reserved `CbcCertificateReceiptHeader`s
  atomically in lockstep with `CbcPrefixCertificate` emission. Chain audit
  requires inductive prefix continuity from `z[0] = 1` and matching parent
  digests, refusing disconnected or reordered prefix histories. Metered checker
  runs emit self-authenticating `CbcCheckerReceipt`s preserving explicit typed
  `Unknown` on cancellation/exhaustion/allowance shortfall and disclosing
  `shares_crate_arithmetic_primitives = true`. NO-CLAIM: no compact
  sub-quadratic minimality proof (the [M] ratchet); `Consistency` mode proves
  only declared-candidate score equality, not global minimality; an isolated
  later certificate proves selection only relative to its declared prefix
  unless verified via a linked chain; the checker shares crate arithmetic
  primitives and is not an independent arithmetic oracle; legacy unbudgeted
  checker entry points remain available for compatibility; allocator rounding,
  OS RSS, elapsed wall time, cross-ISA memory-estimate equality, and terminal
  `.20.10` E2E/DSR signoff remain explicit no-claims.

### Extended distributions (bead 6ys.19, module `dist`)
- `Stream::{next_gamma, next_beta, next_dirichlet, next_truncated_normal,
  next_truncated_exponential, next_vmf3}` + `dist::AliasTable`.
- CONSUMPTION CONTRACTS: rejection samplers (gamma via Marsaglia–Tsang,
  truncated normal via Robert) advance the index on every proposal —
  consumed count is a pure function of stream content (replay-tested,
  including mid-stream interleaving). Fixed-consumption samplers are
  documented and TESTED as such: truncated exponential 1 draw, vMF 2
  draws (Ulrich inversion — no rejection), alias sampling 1 draw.
- AliasTable construction is DETERMINISTIC (index-order worklists,
  P2 on setup): same weights, same table, bitwise.
- All arithmetic routes through fs-math strict kernels (incl. the wf9.14
  pow for the α < 1 gamma boost) — sampled VALUES are cross-ISA
  bit-deterministic, golden-hashed (`0x4224_6e28_56de_673c`, verified on
  both reference ISAs).
- Beta and Dirichlet use direct gamma normalization when its total is finite
  and positive. If valid extreme shapes underflow every gamma to zero (or make
  the direct total overflow), they replay the same checkpointed samples as
  scaled log weights. The replay advances no caller-visible stream state, uses
  only strict arithmetic, and guarantees finite normalized outputs without
  changing ordinary-shape bits.
- vMF mean-resultant lengths match the analytic coth(κ) − 1/κ at
  κ ∈ {1, 10, 100} (tested); truncated-normal mean matches the analytic
  hazard ratio via erfc (tested).

## Invariants
- A draw is a pure function of (seed, kernel, tile, index) — never of
  thread/worker/order (shuffle-invariance is a test).
- Stream counters advance modulo 2⁶⁴, matching the Philox counter width, so
  debug and release builds agree even at the end of the counter space. Callers
  needing more than 2⁶⁴ draws must change `StreamKey` identity rather than
  relying on a longer single stream.
- Random access ≡ sequential access (tested bitwise).
- Rejection sampling advances the index deterministically (replay-safe;
  consumed-count is content-determined — tested).
- A retained checkpoint cannot bypass version admission: stale/future
  checkpoint transports and stale/future stream semantics return structured
  `StreamReplayError` before any draw.
- Canonical transport binds every replay field at one documented little-endian
  offset. Independent mutations prove that checkpoint version, stream version,
  seed, kernel, tile, and index move only their own fixed-width byte range;
  magic/domain mutations are refused as cross-type/cross-domain input.
- Integer core is trivially cross-ISA; float distributions inherit fs-math's
  proven cross-ISA determinism.
- A CBC admission receipt binds the current target pointer width, problem,
  execution mode, explicit budgets, executor/certificate schema identities,
  actual owner layouts, and the complete schema-v4 estimate. Its arithmetic
  and target-capacity refusals precede work/memory budget refusals and allocate
  nothing. Executor construction independently rederives that authority;
  changing any bound field requires a schema bump.
- CBC executor storage is a fallible authority: every construction and
  growth reservation is checked (`try_reserve_exact` paths) and refused as
  the allocation-free, `Copy` `CbcExecError::Storage(CbcStorageRefusal)`
  carrying class, phase, cursor, requested/admitted/observed counts, and
  ranked static remediations — never an allocation panic. Product
  multiplication computes through an executor-owned admitted scratch buffer,
  so arithmetic transitions perform no allocation and cannot move or replace
  a product allocation; on any refusal the source bytes are untouched.
  Requested logical capacity remains the admitted bound; observed
  allocator capacity is evidence only.
- CBC exact arithmetic is a resumable microprogram (`cbc_limb`): every
  mutation cell carries a versioned [`LimbCursor`] persisting source,
  factor, destination, and carry state, so tile shapes admit a limb block
  and poll spacing is bounded by admitted cells rather than operand width.
  Cell sequences are partition-invariant: any candidate/point/limb
  slicing yields identical arithmetic bytes, work totals, and
  certificates. A paused cursor refuses tampered or out-of-bounds state
  without mutating its destination.

## Error model
Invalid distribution parameters panic as programmer errors (`next_below(0)`,
non-positive/non-finite gamma-family shapes, empty or length-mismatched
Dirichlet outputs, and invalid truncation/vMF parameters). Within those
documented domains, operations are total; in particular, every valid beta is
finite in `[0,1]` and every valid Dirichlet result is a finite non-negative
simplex point even at `f64::MIN_POSITIVE` shapes.
Untrusted retained replay state returns `StreamReplayError` for a non-canonical
length (including trailing data), foreign magic/domain, or an unknown past or
future checkpoint/stream-semantics version; it is never interpreted under the
current Philox mapping by guesswork.
CBC structural, arithmetic, target-capacity, and budget failures are returned
as the allocation-free, non-exhaustive `CbcAdmissionError`; they do not panic.

## Determinism class
The Philox integer core and fs-math-strict distributions are deterministic
CROSS-ISA. CBC's checked integer accounting and declared logical debit formulas
are deterministic; candidate/visit/limb-width/work quantities remain documented
conservative bounds rather than exact executed-operation counts. A complete
`CbcEstimate`/`CbcAdmission` is deterministic only for the same target
ABI/layout: it deliberately retains pointer width, `usize`/`isize` capacity
refusals, and live `Vec`/`Option` owner sizes. No equality of the complete CBC
receipt is claimed across pointer widths, Rust layout changes, or target ABIs.

## Cancellation behavior
Pure computation, O(1) per draw; no poll points needed.

## Unsafe boundary
None.

## Feature flags
None.

## Conformance tests
`tests/conformance.rs` is the shared `fs-casebook` adoption slice for BEDROCK:
it emits registration-ordered, fixed-schema JSON lines for the three exact
load-bearing laws (the 3-vector Random123 KAT, random-access/sequential
equivalence, and canonical checkpoint/resume tail equivalence). Each record
pins canonical input bytes through the casebook FNV-1a digest, the exact
tolerance, deterministic measurement detail, and an evidence pointer. The
disclosed corruption seed `0xF5_AA_0001` flips one derived bit of a KAT
reference and proves both the typed report and `assert_green` merge gate turn
red with the seed, word, bit, computed block, and corrupted reference retained
in the failure record.

`tests/qmc_replay_casebook.rs` extends that structured boundary over the QMC
surface named by the BEDROCK parent. Its exact Sobol case binds an eight-point
Gray-code KAT, independent random-access/materialized replay, all returned bits
for a finite five-dimensional 64-point frame, and exact per-dimension `m=6`
stratification, with exact frame shapes refused before comparison. Its Owen case
binds both logical seeds, the nested-prefix Philox
kernel and stream-semantics domain, exact replay of both output frames, a
domain-separated digest over both frames, distinct-seed separation, and exact
four-dimensional `m=7` stratification, again with exact frame-shape refusal. Its
CBC case binds the public lattice size and complete generator, exact error bits,
all 257×5 public point bits against the modular construction, residue
permutations, and a five-value Baker-transform KAT. Canonical input frames name
the fs-rand version, stream semantics, dimensions, counts, seeds, and algorithm
regimes, while output digests make passing rows comparable. A disclosed
corruption seed independently rebuilds the same one-bit finite Sobol reference
mutation twice, proves byte-identical red Casebook records, and proves
`assert_green` refuses the actionable point/bit/frame diagnostic. These are
finite G0/G5 replay fixtures, not claims over all dimensions, seeds, Owen trees,
lattice sizes/weights, integrands, both-ISA execution, discrepancy bounds, or
performance.

Random123 KATs (3 vectors), avalanche battery, random-access≡sequential,
16-tile×3-order shuffle invariance, adjacent-identity decorrelation,
chi-square/moment gates (uniform/normal/exponential), Lemire bias +
rejection-replay, versioned checkpoint-resume equality, stale-version refusal,
the exact 83-byte canonical checkpoint KAT, truncation/trailing refusal,
independent transport-field mutations, the nonzero Random123 `Stream::at`
mapping KAT, and independent low/high seed/index plus kernel/tile draw-identity
mutations. Bead 1za9: `tests/ziggurat.rs`
(ziggurat moments + bit-determinism + two-sample KS vs Box–Muller) and
`tests/stream_battery.rs` (DEV-ONLY: uniform χ², lag-1 serial correlation,
monobit balance, the fixed 8-stream × 100,000 inter-stream correlation
matrix, and bead 4nh8's 128-case shrink-armed logical-identity battery).
The generated battery checks distinct blocks at counters 0, 1, and 2⁶⁴−1
plus a 4,096-sample `|correlation| < 0.10` smoke band; seed
`0xF5_AA_0001` is the replay root.

`tests/cbc_admission.rs` is the G0 admission battery. It pins small and
multi-limb hand calculations (including independent two- and 64-bit-lane
three-limb kernel-factor KATs), a bounded point/dimension monotonicity grid,
exact budget boundaries and refusal precedence, individual `Vec` limits, the
valid distinction between aggregate state and one
`isize`-bounded allocation, and separately cfg-gated 32-bit and 64-bit aggregate
address-space refusal fixtures. A fixture's presence is not execution evidence:
the central 64-bit lane exercises the 64-bit case; the 32-bit case remains
pending an actual 32-bit test lane.

## QMC (qmc module)
- `Sobol::new(dim)` / `Sobol::scrambled(dim, seed)` — base-2 Sobol,
  embedded Joe-Kuo head (dims 1..=10, preconditions asserted at load),
  Gray-code + RANDOM ACCESS `point(n)`; TRUE Owen nested-uniform scrambling
  via Philox-derived lazy random tree (zero storage, seed-replayable,
  net-preserving — all tested). Verified: exact per-dim stratification
  (m 1..=8) and 2D elementary intervals; scrambled-Sobol RMSE 3.17e-6 vs MC
  1.53e-3 at n=4096/dim=5 on Genz product-peak (~480x).
- `Lattice::try_cbc(n, dim, budget)` / `Lattice::cbc(n, dim)` — admitted
  rank-1 CBC in the gamma=1 Korobov space (B2 kernel), with the latter using
  the finite default envelope above; `korobov_error_sq` diagnostic (verified
  decay 4.46e-4@257 -> 5.26e-5@1031, beats naive vectors), `baker`
  periodization.

## No-claim boundaries
- The canonical checkpoint frame is deterministic type/domain separation, not
  a cryptographic authenticator. Retained storage must provide its own content
  digest or authenticated envelope when corruption or hostile modification is
  in scope; a changed but well-formed seed/kernel/tile/index is a different
  valid replay identity.
- The `fs-casebook` records are deterministic conformance diagnostics, not
  authenticated ledger rows. One local green record does not itself establish
  the cross-ISA G5 claim; the central lane must compare the same input digests
  and exact verdict records on both reference ISA families.
- Sobol dims > 10 (full Joe-Kuo table import = recorded follow-up).
- Owen scrambling performance (correct lazy-tree v1 is 32 Philox calls per
  point-dim; hash-based fast path = recorded follow-up).
- Gamma/beta/Dirichlet/categorical-alias/von-Mises–Fisher/truncated
  distributions: follow-up bead (consumer-driven: UQ/BO/rendering).
- Ziggurat normal STRICT-MODE admission (bead 1za9): `next_normal_ziggurat`
  ships FAST-MODE-ONLY — deterministic table + rejection consumption and
  accuracy-gated (moments + two-sample KS vs Box–Muller), but not admitted to
  strict mode until a cross-ISA bitwise-equal run on both reference machines
  lands (the `trj` pipeline); Box–Muller stays the strict default.
- SIMD bulk generation (bead 1za9): the batched SoA primitive
  `philox4x32_10_batch` + `fill_f64`/`fill_u64` ship and are gated
  bitwise-equivalent to the scalar stream (`tests/bulk.rs`); a HAND-WRITTEN
  NEON/AVX u32 kernel and its throughput gate remain a follow-up — `fs-simd`
  exposes only float ops and the workspace is stable-Rust (no `portable_simd`),
  so the vectorized capsule is a separate hardware-gated effort.
- A FULL PractRand/TestU01 port: `tests/stream_battery.rs` ships a
  representative dev-only subset (χ²/serial/monobit/inter-stream); the complete
  suite + CI wiring remain a follow-up. Finite sampled correlation bands are
  defect detectors, not proofs of statistical independence.
- CBC schema v4 memory is a conservative requested-logical-capacity envelope,
  not an upper bound on allocator-reported `Vec::capacity`, allocator usable
  size, metadata, stacks, or process RSS. Runtime observations prove logical
  product lengths stay below the requested ceiling and report allocator
  capacity separately. Every resident product and the moved old allocation
  retained during replacement are modeled at the same final requested product
  capacity from executor construction onward. Both synchronous lattice
  facades are receipt-gated and metered by the construction schedule; only
  the fallible facade lets the caller choose the envelope.
  Legacy certificate checker entry points (`verify_consistency`,
  `audit_minimality`) remain unbudgeted, and shape-admitted compatibility
  wrappers (`verify_consistency_admitted`, `audit_minimality_admitted`) gate
  problem/vector shapes without debiting the certified execution receipt;
  metered, resumable, zero-allocation-during-run checking uses
  `CbcCheckerAdmission` and `CbcCheckerRunner`. Compact sub-quadratic
  minimality proofs, cross-ISA memory-estimate equality, parallel candidate
  scoring, allocator rounding/RSS, elapsed wall time, energy, and committed
  DSR E2E signoff remain explicit no-claims.
  Both 64-bit and 32-bit fixtures are retained, but neither is execution
  evidence until its cfg-specific lane is actually green; passing either
  necessary impossibility filter is not a claim that an OS can map the admitted
  logical state.

## Exec key bridge (bead wf9.7.1, v1)

`StreamKey::from_exec_parts(seed, kernel_id, tile, iteration)` is the
CHECKED bridge from fs-exec's four-u64 logical key: seed is lossless,
kernel and tile must fit their u32 slots, and iteration must be 0.
The full-width bridge below supports generation-diverging streams.
REFUSAL, never truncation: a lossy mapping would alias distinct
logical streams (collision-tested at every boundary). Field widths and
rules are versioned (`EXEC_KEY_BRIDGE_VERSION`); bump only with
recorded justification, since ledgered replay depends on them.

## Full-width executor streams (bridge v2)

A tile kernel can open its stream directly from the executor context:

```rust
let k = cx.stream_key();
let mut rng = fs_rand::StreamKeyV2::from_exec_parts_v2(
    k.seed, k.kernel_id, k.tile, k.iteration,
).stream();
let first = rng.next_u64();
```

`StreamV2::at(key, index)` evaluates Philox4x64-10 with counter
`[index, tile, iteration, kernel]` and key `[seed, 2]`. Each position
therefore encodes the four executor fields and the draw index in separate
64-bit words. This preserves the numeric kernel id supplied by the executor;
kernel names sharing an upstream hash still share that id. A 64-bit draw
may repeat across distinct identities.

`next_u64` returns lane zero and advances the index by one modulo 2⁶⁴.
`next_f64` consumes one such draw and scales its high 53 bits by 2⁻⁵³.
For the frozen wide-key fixture, FNV-1a over the little-endian bytes of
100,000 sequential draws is `17b77422223d6ca0`.

`StreamV2::checkpoint().to_canonical_le_bytes()` writes exactly 107 bytes:
the eight-byte `FSRCKPT\0` magic, the ASCII domain
`org.frankensim.fs-rand.stream-checkpoint.v2`, transport and stream versions
(both 2, u32), seed, kernel, tile, iteration, next index (each u64), and the
FNV-1a-64 checksum of all preceding bytes. Every integer is little-endian.
`StreamV2::resume_retained` checks the length, magic, domain, both versions
and checksum before restoring the cursor. The checksum detects accidental
corruption. For existing v1 replay records use `Stream::resume_retained`.

## Perf-lane evidence (bead 1za9, measured)

- Release, macos-aarch64 (Mac16,11): ziggurat 84.2M normals/s vs
  Box–Muller 29.4M/s — 2.86× — the perf path justified by measurement.
- Bulk SoA fill measured ~0.9× the scalar loop: bitwise-equivalent but
  NOT yet faster — the speedup claim awaits the hand-written NEON/AVX
  Philox capsule (the recorded resource-gated no-claim); the perf-lane
  gate trips only on pathological regression.
- The cross-ISA GOLDEN HASH (995960fe709f00bc over 100k draws) is the
  ready-to-run strict-mode admission instrument: it reproduces across
  independent aarch64 environments; the x86-64 run completes the trj
  proof the moment an x86 reference machine is available (the rch
  fleet is currently ARM-only, verified by census).

## Identity-first canonical event ordering & lineage streams (bead 0vyf4.15, module `event_order`)

- `EntityStreamId(u64)` packs `(stream: u16 << 48) | (seq: u48)` with strictly
  nonzero `stream` (`1..=u16::MAX`, refusing `stream == 0`) and explicit
  sequence overflow refusal at `2^48` (`ENTITY_SEQ_LIMIT`). `new`, `from_raw`,
  `stream`, `seq`, `raw`, and `checked_add_seq` preserve exact round-trip
  bijection with zero sentinel ambiguity.
- `BirthCause`, `LineageSpan { first, count, cause, parent, root, tick }`, and
  `LineageLedger` maintain compact contiguous birth spans per stream using
  deterministic `BTreeMap`/`BTreeSet` storage (zero `HashMap`). `lookup`
  answers queries in `O(1)` direct array indexing across each stream's
  contiguous singleton prefix (`LineageLookupPath::SingletonFastPath`) and in
  `O(log n)` binary search over sorted non-overlapping spans
  (`LineageLookupPath::SpanBinarySearch`), with both paths verified identical.
- `LineageLedger::commit_batch` validates every span in a multi-stream batch
  before mutating any stream: nonzero count, `< 2^48` bounds, per-stream
  sequence non-overlap and tick monotonicity, root invariants, parent existence
  (committed or intra-batch), parent-to-child tick causality
  (`parent.tick <= child.tick`), full acyclicity (self-cycles and multi-hop
  intra-batch cycles), and root consistency. Any refusal rolls back ALL
  streams atomically with zero partial state mutation.
- `CanonicalEvent<T>` and `canonicalize_events_identity_first` validate
  finiteness of `substep_fraction`, `position`, `velocity`, and `normal`
  fail-closed (leaving the input slice unmodified on any `NaN`/`±Inf`), then
  sort strictly by `(substep_fraction, persistent_link_id,
  persistent_body_a_id, persistent_body_b_id)` (with `-0.0` canonicalized to
  `+0.0`) BEFORE falling back to canonical `total_cmp` on
  `(position, velocity, normal)`. `CanonicalOrderReport` reports
  permutation-invariant `spatial_tie_break_count` and `used_spatial_tie_break`.
- `derive_event_stream_key` / `EventStreamIdentity::derive_stream_key` derive
  full-width `fs_rand::StreamKey` values strictly through
  `StreamKey::from_exec_parts` and `Stream::at` from
  `(scene_seed ^ emitter_domain_hash, stream_id, tick,
  canonical_event_ordinal, particle_index)`, keeping downstream Philox draws
  bitwise invariant under arbitrary rigid `SE(3)` rotations/translations and
  input permutations (verified across 100 events × 10 `SO(3)` rotations).
- **No-claim boundary:** when two events collide on the entire primary identity
  tuple `(substep_fraction, persistent_link_id, persistent_body_a_id,
  persistent_body_b_id)`, the deterministic fallback sorts by world-space
  `(position, velocity, normal)`, which is NOT rotation-invariant; callers
  requiring strict `SE(3)` invariance must assign distinct primary identity
  tuples and treat `CanonicalOrderReport::used_spatial_tie_break == true` as a
  diagnostic signal. `emitter_domain_hash` provides deterministic domain
  separation, not cryptographic authentication.
