# fs-solver CONTRACT

## Purpose and layer

Layer: **currently L3 FLUX** because the historical p-MG and Stokes
fixtures import `fs-feec` (L3); the other dependencies are `fs-la`,
`fs-sparse`, and `fs-spectral` (L1) plus `fs-exec`, `fs-tilelang`, and `fs-math`
(L0). The generic nonlinear, block-operator, verification/admission,
and flexible-Krylov modules deliberately contain no `fs-feec` types
and form the lower-layer solver spine. Moving the package metadata to
L1 requires extracting the FEEC-specific adapters into an L3 crate;
this contract does not claim that extraction is complete. The solver
stack (plan §8.9) binds matrix-free methods to resumability,
cancellation boundaries, deterministic execution, adjoint support,
and error transparency (residual histories and structured stall
diagnoses, never timeout mysteries).

## Public types and semantics

- `LinearOp` — matrix-free operator trait: `n`, `apply`, and
  `apply_transpose` (defaulting to `apply` — correct ONLY for
  symmetric operators). `CsrOp::symmetric/general` adapts assembled
  matrices (general materializes the transpose once,
  deterministically). Object-safe `apply_controlled` and
  `apply_transpose_controlled` accept a borrowed cancellation predicate. Their
  defaults check around the existing action; `CsrOp` polls during sparse work
  through the checked fs-sparse kernel and publishes output atomically.
  `OperatorApplyError` distinguishes cancellation, shape overflow/mismatch and
  temporary-allocation refusal. Callers must discard output on any refusal from
  an arbitrary operator; only adapters documenting staging promise unchanged
  output. Ordinary `apply` remains allocation-free for CSR.
  `apply_abs(x, y) -> Option<usize>` (provided; default `None`) writes the
  entrywise sum of the absolute terms `apply` adds, `y >= |A||x|`, and returns
  the longest rounding chain `m` counted from `apply`'s own loops, so that
  `|fl(apply(x)) - apply(x)| <= gamma_m y` (Higham 2nd ed. §3.1, §3.5). `None`
  means the operator makes no such claim and its callers keep their plain
  residual gate bit for bit; `CsrOp` returns its longest stored row.
  **NO-CLAIM: the crate does not verify operator symmetry.** There is
  no symmetry probe anywhere in fs-solver, so nothing detects a client
  `LinearOp` that inherits the default `apply_transpose` on a
  nonsymmetric operator. The transposed-solve battery pins the crate's
  OWN adapters — `CsrOp::general` and one nonsymmetric fs-opdsl
  convection–diffusion fixture that does override the method — and it
  cannot cover operators it never sees. An implementor who inherits the
  default on a nonsymmetric operator gets `GmresState::run(.., transposed
  = true)` solving `A·λ = rhs` instead of `Aᵀ·λ = rhs`; it converges
  normally and reports a small residual, but that residual is measured
  against the operator supplied, not against its transpose, so it is no
  evidence that the adjoint system was solved. Callers who need the
  guarantee must run their own `⟨Av, w⟩ = ⟨v, Aᵀw⟩` probe.
- `RectLinearOp` and `BlockOperator<N>` (`BlockOperator2` and
  `BlockOperator3` aliases) — dimension-checked rectangular block
  algebra with fixed-order primal and transpose application.
  `SquareBlock` explicitly adapts a `LinearOp` without a blanket
  implementation that makes method names ambiguous; `ZeroBlock`
  represents structural zeros, but an aggregate zero-dimensional
  block partition is refused as `BlockError::Empty` rather than
  becoming a vacuous solver operator. `RealEquivalentComplexOp`
  maps `A + iB` to the real block form `[[A,-B],[B,A]]`.
  `BlockSchur2` is an injected block-LDU preconditioner whose caller
  supplies the two diagonal solves and chooses the Schur sign.
- `CgState` — resumable preconditioned CG (SPD; fs-sparse `Precond`
  slot). `MinresState` — resumable MINRES (symmetric indefinite;
  Paige–Saunders with explicit two-level Givens memory in the state).
  `PminresState` — resumable preconditioned MINRES for symmetric
  indefinite systems with an SPD split preconditioner; the Stokes
  block-preconditioner battery is its first consumer. `GmresState` —
  resumable restarted GMRES(m) (general operators;
  `transposed = true` runs Aᵀ through the SAME machinery and
  preconditioner slot). Resume granularity: CG/MINRES per ITERATION,
  P-MINRES per ITERATION, GMRES per RESTART CYCLE (the Arnoldi basis
  is deliberately not checkpointed mid-cycle) — split runs at those
  boundaries are BITWISE-equal to straight runs, `clone()` is the
  checkpoint.
- `FgmresState` — resumable restarted flexible GMRES. The
  preconditioner is selected by logical iteration, so varying
  preconditioners are explicit and checkpoint/replay at restart
  boundaries remains bitwise deterministic.
- `FgmresState::run_cancellable` and
  `NewtonKrylovState::run_cancellable` — Cx-aware entry points returning
  `CancellableSolveReport<R>`. `SolverRunProgress` distinguishes completed
  work from a cancellation pause, numerical callback panic, changed
  dimension, or typed `OperatorFailed` refusal. The ordinary numerical report describes only the last
  committed checkpoint; callers must inspect progress before treating it as
  the outcome of new work. `SolverCallbackCounts` reports every numerical
  callback actually invoked, including discarded work. These per-invocation
  counts are not a work budget or a cumulative checkpoint counter.
  Their `run_controlled` counterparts accept a borrowed `FnMut() -> bool`
  cancellation predicate. Cx methods delegate to that same implementation;
  a `true` predicate result stays latched for the entire invocation.
- `LinearSystemVerifier` → `VerifiedLinearSystem` →
  `admit_linear_solver` — injected verification grammar and local
  decision receipt. CG requires symmetric positive-definite evidence
  and compatible/trivial nullspace evidence; MINRES requires verified
  symmetric-indefinite evidence plus no or fixed-SPD preconditioning;
  plain GMRES rejects variable preconditioners; FGMRES admits them.
  Every method refuses unresolved nullspace or unverified source
  compatibility. Refusals are structured and never silently widened.
- `NonlinearProblem`, `NewtonKrylovConfig`, and `NewtonKrylovState` —
  resumable inexact Newton-Krylov with Eisenstat-Walker forcing,
  FGMRES inner solves, Armijo line search or trust-region
  actual/predicted acceptance, and per-iteration telemetry. Outer
  checkpoints are `clone()` boundaries; construction failures and
  stalls are typed in `NewtonError`/`NewtonStallDiagnosis`. The problem's
  optional `preconditioner_apply` supplies a right inverse-preconditioner
  action at the fixed current Newton point. Its default is identity;
  variable actions receive outer-attempt and inner-column indices, with
  inner indices continuing across FGMRES restart cycles. An incomplete or
  nonfinite output refuses the linear solve before accepting a new point.
  Residual, Jacobian and FGMRES operator output buffers are also poisoned
  before callbacks, so unwritten entries cannot stand in for zero.
  Convergence remains checked against the original Jacobian and residual.
- `FallibleNonlinearProblem` and `solve_fallible_newton_krylov` carry an
  owner's typed residual/Jacobian refusal directly through Newton--Krylov.
  `FallibleNewtonWorkspace` and `solve_fallible_newton_krylov_reuse` retain
  the state, residual, trial, report-history and complete restarted FGMRES
  buffers across solves. A successful preparation reserves the full dimension,
  restart and iteration budget even for an initially converged state. Later
  solves within those sizes reuse storage; callbacks keep their own allocation
  contract. A refused solve leaves reusable scratch, not an accepted solution.
  The owned and borrowed entry points execute the same arithmetic and report
  history; the reuse regression exercises both globalization policies and
  recovery after an owner refusal.
- `spectral_service` — re-export of the one workspace `fs-spectral`
  authority. This is an ownership seam, not a claim that the generic
  eigensolver service is already implemented.
- `SolveReport { iters, rel_residual, converged, history, diagnosis }`
  with `StallDiagnosis::{Plateau, BudgetExhausted, Breakdown}`:
  Plateau = < 5% relative progress over the last 50-iteration window
  (calibrated: CG's recursive residual on inconsistent singular
  systems DIVERGES rather than plateauing — see `diag_probe.rs`).
  **`rel_residual` is not one quantity, and `converged` is not a
  Euclidean claim.** The field carries whatever the producing solver
  measures, and `converged` means only "that measure met `tol`":
  GMRES(m) and FGMRES recompute the true `‖b − Ax‖₂/‖b‖₂`; CG reports
  the RECURSIVELY propagated residual (never recomputed as `b − Ax`,
  so it drifts, and it drifts low); MINRES reports the Givens `|η|/‖b‖₂`
  estimate; and P-MINRES reports `|η|/‖b‖_M` — an estimate in the
  PRECONDITIONER's M-norm, which for an ill-conditioned SPD `M` is
  unrelated in magnitude to the Euclidean residual (with
  `M = diag(1, 1e-12)`, `r = (0,1)` against `b = (1,0)` gives
  `‖r‖_M/‖b‖_M = 1e-6` while `‖r‖₂/‖b‖₂ = 1`). `ResidualClaim::
  {TrueEuclidean, RecursiveEstimate, MNormEstimate}` names the three.
  THE REPORT CARRIES ITS OWN PROVENANCE: `SolveReport::residual_claim()`
  says which quantity `rel_residual` is, so a driver holding nothing but
  a report can tell; `euclidean_rel_residual() -> Option<f64>` and
  `converged_euclidean() -> bool` are the Euclidean readings and REFUSE
  (`None`/`false`) on a recursive or M-norm claim rather than hand back
  a number that is not `‖b − Ax‖₂/‖b‖₂`. A driver that needs a Euclidean
  statement from CG/MINRES/P-MINRES must still recompute `b − Ax`
  itself; what it can no longer do is mistake the estimate for it.
  The claim field is PRIVATE and the struct is `#[non_exhaustive]`, so
  `SolveReport::from_claim` / `from_claim_with_diagnosis` are the only
  constructors in any crate: `rel_residual` and `converged` are DERIVED
  from the claim, no producer can publish a magnitude without its
  provenance (fs-bem's zero-flow exterior report was a bare struct
  literal before), and `from_claim_with_diagnosis` records the
  producer's diagnosis only when the claim missed `tol`. The bare
  `rel_residual`/`converged` fields stay public and untyped for the
  existing readers (fs-adjoint `ift`, fs-cutfem `elastic`, fs-time
  `stiff`); reading them yields the CLAIM's magnitude in the CLAIM's
  measure, which is why the typed accessors exist. Bead
  `frankensim-extreal-program-f85xj.2.24`.
- `PMultigrid` — matrix-free p-MG V-cycle as a `Precond`: order
  hierarchy r → r/2 → … → 1 over fs-feec `TensorSpace`s; prolongation
  is EXACT INJECTION (the hierarchical Lobatto basis nests, so the
  Galerkin coarse operator IS the coarse-order operator — nothing
  assembled except r = 1); the r = 1 coarse level is assembled
  (interior Kronecker CSR) and solved by SA-AMG-preconditioned CG at a
  REQUESTED 1e-13 within a 2000-iteration cap (a loosely-solved coarse
  level makes the V-cycle a VARYING preconditioner and demonstrably
  breaks plain CG). "Near-exact" is the request, not a proven property:
  the receipt is retained on the preconditioner and readable through
  `coarse_solves_converged()` / `worst_coarse_rel_residual()` /
  `coarse_solves()`, and `reset_coarse_evidence()` scopes it to one
  outer solve.
  SMOOTHING (bead x08j): Chebyshev (band [λmax/16, λmax], power-method
  λmax of the PRECONDITIONED operator) accelerating PU-symmetrized
  vertex-patch additive Schwarz (all dofs of the ≤ 8 elements around
  each interior vertex; exact patch inverses by FAST DIAGONALIZATION —
  the patch operator is exactly the Kronecker sum of 1D windows, so
  per-axis generalized eigenproblems of size ≤ 2r+1 replace any
  (2r+1)³ dense factorization, eigendata shared across the ≤ 3 trim
  signatures) PLUS the exact r = 1 coarse term (Pavarino combination).
  Requires m ≥ 2 (asserted). MEASURED design ledger: PU weighting is
  load-bearing (without it counts jump 8 → 13 when the per-axis window
  multiplicity first hits 3 at m = 4); eigendata may be shared across
  same-signature vertices but window OFFSETS may not (sharing the
  representative's indices left cells uncovered at m ≥ 5: 29 iters at
  m = 5, outright failure at m = 6 — caught by the beyond-acceptance
  spot-checks, fixed, gated).
- `MaskedTensorOp` — the homogeneous-Dirichlet high-order Poisson
  apply as a `LinearOp`.
- `PminresState` (bead avuw) — resumable PRECONDITIONED MINRES with an
  SPD preconditioner (Lanczos in the M-inner product); `rel_residual`
  estimates the M-norm residual (cross-checked against TRUE residuals
  in the battery); resume is bitwise like the other Krylov states.
- `stokes::{StokesSystem, StokesOp, StokesBlockDiag}` (bead avuw) —
  the tensor Stokes saddle fixture Q_r³/P_{r−1}^disc with the
  Silvester–Wathen block-diagonal preconditioner (p-MG per velocity
  component + DIAGONAL pressure-mass inverse); constant-pressure null
  handled by projection. MEASURED rejection on record: the full-tensor
  Q_{r−1}^disc pressure (the bead's literal reading) is not uniformly
  inf-sup stable — counts grew 44 → 101 → 137 across m = 2..4 at
  r = 2 (the Q1/Q0 checkerboard family); the total-degree subset
  flattens them to 26..61.
- `StokesSystem`, `StokesOp`, `StokesBlockDiag` — unit-cube FEEC
  tensor Stokes fixture over Q_r^3/P_{r-1}^disc with projected
  constant-pressure null mode, block operator [[A, B^T], [B, 0]], and
  SPD block-diagonal inverse preconditioner (p-MG per velocity
  component plus diagonal pressure-mass inverse).
- `mixed::{CsrF32, mixed_cg_refine, MixedReport}` — f32 INNER CG
  (storage AND arithmetic: half the memory traffic per iteration)
  under f64 iterative refinement with TRUE f64 residuals and scaled
  corrections; f64-grade accuracy whenever κ(A) ≪ 1/ε_f32; stalls set
  `escalate` in the report (drivers fall back to the f64 path —
  reported, never silently absorbed). Deterministic (bitwise repeat
  tested).
- `dot`/`norm2` — deterministic fixed-shape reductions (fs-tilelang
  combiner; shape depends on length only).

### Residual-verified inverse proposals (`q61wp.73`)

`goal::inverse::enclose_goal_error_with_inverse` extends the existing stored
linear-system residual evaluator with independently checked inverse columns.
The supplied column-major matrix `R` is a numerical proposal. Outward FMA
arithmetic encloses `delta = ||I - A R||_infinity` and `||R||_infinity`; only
`delta < 1` admits `||A^-1||_infinity <= ||R||_infinity / (1 - delta)`.
The resulting goal interval retains the original weighted residual and adds
the full dual-residual remainder. This check assumes neither symmetry nor
positive definiteness and verifies the declared column orientation.
Existing finite inverse evidence is preserved after validating proposal inputs.
Inaccurate or singular proposals remain unbounded; nonfinite inputs, malformed
columns, structural limits and cancellation have typed refusals.
The dimension is at most 256. Both `n*n` proposal entries and `n*(n+nnz)`
verification visits must fit `GoalResidualLimits.max_nonzeros`, in addition to
the original row and sparse-entry caps. Verification allocates no dense scratch
and polls within 512 entry visits and immediately before publication.
`tests/goal_inverse.rs` covers an independent rational inverse and true goal,
nonzero dual error, nonsymmetric orientation, bad/singular proposals, existing
bound retention, range/structural limits and cancellation. The bound concerns
the stored floating-point system, excluding assembly and physical uncertainty.

## Invariants

- Checkpoint = `clone()`; split runs bitwise-equal at the stated
  granularity (tested at multiple cut points per method). Newton
  checkpoints are completed outer attempts; FGMRES checkpoints are
  restart boundaries.
- All inner products flow through the fixed-shape reduction — no
  thread- or tier-dependent bit patterns anywhere.
- The V-cycle preconditioner is symmetric by construction (identical
  pre/post smoothing, Galerkin-consistent transfers). Its FIXITY —
  the property plain CG actually needs — additionally requires the
  r = 1 coarse solve to be near-exact, and that is REQUESTED (1e-13
  within a 2000-iteration cap), not established: an application that
  exits on the cap makes the V-cycle an inexact, application-dependent
  operator. `PMultigrid::coarse_solves_converged()` (with
  `worst_coarse_rel_residual()` and `coarse_solves()`) is the retained
  receipt; a driver that does not consult it is asserting fixity
  without evidence. No seeded fault currently makes the cap fire.
- Transposed solves share every piece of primal infrastructure.
- The G3 bounded-integer nonsymmetric fixture satisfies the exact linear
  adjoint/finite-difference identity through `CsrOp::apply` and
  `CsrOp::apply_transpose`. This is not a claim about arbitrary nonlinear
  objectives or floating-roundoff regimes.
- Block row/column partitions and their nonzero aggregate dimension
  are validated once, then traversed in stable index order for both
  primal and transpose applications.
- A solver admission decision can only be constructed from a coherent
  local verifier finding; the decision function cannot silently
  upgrade missing or contradictory evidence into a stronger solver
  class. Execution authorization remains a higher-layer concern.

## Error model

Structured panics on dimension mismatches (programmer errors).
Non-finite legacy Krylov iteration quantities surface as
`StallDiagnosis::Breakdown`; Newton construction uses `NewtonError`
and in-flight attempts use `NewtonStallDiagnosis::NonFinite`, never UB
or silent NaN propagation.
Un-converged solves return reports with history + diagnosis.
Block construction returns `BlockError` for inconsistent partitions.
Linear verification/admission returns structured findings naming the
failed evidence rule. Nonlinear solves return typed dimension,
non-finite, inner-solve, line-search, trust-region, and budget stalls.

The shared Euclidean norm scales amplitudes by an exact power of two before
squaring, using the original fixed 64-entry reduction order without allocating
workspace. Nonzero finite residuals cannot vanish merely because their squares
underflow; large representable norms do not overflow during accumulation.
FGMRES retains a nonzero subnormal RHS norm instead of flooring its relative
residual denominator. Zero sources, invalid data and final norm overflow remain
distinct. This fixes residual measurement, not every dot product or operator's
dynamic range, and does not change caller-authored absolute stopping tolerances.

## Determinism class

Bit-deterministic across runs and (single-threaded v1) trivially
across thread counts; cross-ISA golden FNV-64 over CG/MINRES/GMRES
solutions and a pMG-preconditioned solve:
`0xbc00_5985_1f9c_4a8a`, recorded on Apple M4 Pro, verified on
Threadripper (x86_64).
Block traversal, verifier findings, FGMRES logical preconditioner
selection, and Newton globalization decisions use fixed iteration
orders. The new battery checks bitwise split/replay for FGMRES and
Newton at their documented checkpoint boundaries.

## Cancellation behavior

Iteration-granular: every state is complete between `run` calls, so
drivers interrupt by not continuing — request → drain (finish the
current iteration) → finalize (state is the checkpoint).

The explicit `run_cancellable`/`run_controlled` entry points for FGMRES and
Newton poll the supplied `fs-exec::Cx` or cancellation predicate before and
after each numerical callback, at
Arnoldi columns/orthogonalization rows, and between line-search trials.
They stage one restart cycle or outer Newton attempt, publishing only
after a final cancellation check. Cancellation or an unwinding callback
discards that attempt's point, radius, residual, history, and committed
iteration counters; earlier completed work survives. Resume under a fresh
context and identical pure inputs repeats only the interrupted unit and
preserves the numerical trajectory. Counts of spent callbacks are returned
even when their outputs were discarded.
Predicates may retain mutable state; once one returns `true`, no further
predicate or numerical callback is invoked during that solve. Predicates
must be bounded and nonpanicking; their failures are not numerical callback
faults and are not caught.

FGMRES passes its latched predicate into `LinearOp::apply_controlled`.
`CsrOp` polls within sparse rows, including very wide rows; allocation and the
final transactional output copy remain non-preemptible. An operator's typed
shape/allocation refusal discards the unfinished cycle and remains visible as
`OperatorFailed`, rather than being mislabeled as cancellation or convergence.
Other individual callbacks and vector reductions are not preemptible. The
constructor's initial residual evaluation remains outside the Cx entry
point. Callback panic containment requires `panic=unwind`, does not suppress
the caller's panic hook, and does not undo external side effects. These
APIs enforce no evaluation, wall-time, or memory budget; callback counts
must be accumulated by a caller that budgets retries. Checkpoint staging
clones the retained vectors and history; no performance claim is made.

`op::multilevel::SymmetricGalerkin::finish` carries its existing
`MultilevelControl` checkpoint into canonical COO-to-CSR construction. Sorting,
duplicate reduction and row construction poll within the sparse builder's
256-unit local work bound, including long empty-row stretches. Interruption
returns `MultilevelError::Cancelled` without a partial matrix; unrepresentable
canonical storage/work and failed reservations return `DimensionOverflow` and
`Allocation`. Canonicalization adds neither Galerkin summands nor retained
hierarchy entries to `MultilevelWork`. Successful construction preserves the
original mirrored value bits and contribution-order sums. The structural
`MultilevelBudget` is not a byte grant, and allocation latency, existing triplet
staging, unrelated hierarchy work and executor-root publication are outside
this canonicalization guarantee. `tests/multilevel.rs` covers cancellation
after triplet staging, exact retry, work accounting and size-overflow refusal.

## Unsafe boundary

None. `unsafe_code = "deny"`.

## Feature flags

The default `feec` feature provides high-order finite-element multigrid
(`pmg`) and the block Stokes preconditioners (`stokes`). Clients that only
use the general solver stack can disable default features and avoid the
`fs-feec` dependency.

## Conformance tests

`tests/solver_battery.rs` (11 cases): CG vs dense-LU reference on the
FEEC Poisson system + bitwise resume at 3 cut points + G5 repeat;
MINRES on a genuinely indefinite shifted Poisson vs LU, with the |η|
residual estimate cross-checked against the TRUE residual, + bitwise
resume; GMRES on nonsymmetric convection–diffusion (fs-opdsl fixture)
vs LU + TRANSPOSED solve verified (Aᵀy = c residual ≤ 1e−10,
convergence within 2× of primal — adjoint readiness) + cycle-boundary
bitwise resume; structured diagnoses (BudgetExhausted on a
short-budget solve; Plateau on the classic restarted-GMRES stagnation
fixture — a cyclic shift matrix where every cycle reproduces x = 0);
mixed precision: f32-inner refinement reaching 5e−15 true relative
residual, matching plain f64 CG to 1e−9 and bitwise-repeatable;
p-MG ladder gates: converges everywhere with iteration counts inside
a fixed envelope (≤ 80) while identity-preconditioned counts blow up
(hard corner m = 4, r = 4: 9 vs 1192 — a 132× advantage), solutions
matching identity-CG to 1e−7; deterministic dot; golden hash (bumped
at x08j with justification: the smoother change is semantic).
`tests/metamorphic.rs`: relation `general-csr-linear-adjoint-difference`
exercises both production actions of `fs-solver::CsrOp::general` through the
shared, jointly shrinkable adjoint/finite-difference harness (seed
`0x2ACE_0004`, 384 cases, exact finite-bit tolerance). The fixture is one fixed
nonsymmetric 3x3 integer-valued CSR matrix with objective `[1, -2, 3]`; base
coordinates and a nonzero direction lie in `[-8, 8]`, and the jointly
shrinkable integer step lies in `[-3, 3]`. It checks that the primal finite
difference equals the `apply_transpose` directional derivative and that the
adjoint action is stable across the transform. This code-first declaration is
proof-pending until the owning-crate batch suite passes. The broader GMRES
transpose/LU pin above remains independent.
`tests/stokes_battery.rs` (5 cases): FEEC tensor Stokes fixture with
P-MINRES + blockdiag(p-MG, pressure mass) agrees with a dense
constant-pressure-pinned LU reference on m = 2, r = 2; velocity is
divergence-free to solver tolerance; mesh/order ladder iteration
envelope maxes at 61 iterations in the current battery; P-MINRES
resume is bitwise at cuts 1/7/23; Stokes golden hash
`0x5754_3908_cb41_7281`. The dense reference pins an actual
cell-constant pressure coefficient; pinning an arbitrary high-order
pressure mode leaves the nullspace intact and was rejected by the
fresh-eyes audit.
`tests/ladder_probe.rs` (bead x08j acceptance): FIXED smoothing degree
3 across both ladders — order ladder m = 3, r = 2..6 iters
[8, 8, 8, 9, 11] (max/min ≤ 1.5), mesh ladder r = 3, m = 2..5 iters
[2, 8, 8, 9] (max/min ≤ 1.5 over the nontrivial m ≥ 3; the m = 2
single-patch case is an EXACT solve and is gated as not-slower rather
than rewarding the trivial minimum), plus the m = 6 window-sharing
spot-check. `tests/diag_probe.rs`: the diagnosis-calibration
regression (singular-system CG diverges — must never read Plateau).
`tests/nonlinear_block_battery.rs` (G0/G1/G3/G4/G5): 2x2 and 3x3 block
primal/transpose equivalence, real-equivalent complex algebra, an
exact manufactured Schur saddle solve, verifier/admission refusals,
non-collinear iteration-varying diagonal FGMRES preconditioners that
exercise stored `z_j` directions plus split replay, and Newton solves with
line-search/trust-region globalization, an explicit rejected-search
receipt, and outer split replay. Model preconditioning additionally covers
a nonsymmetric nonlinear problem with six orders of Jacobian scaling,
both globalizations under a one-column inner budget, variable logical keys
across restart and outer clone/resume, identity-default equality, and
incomplete/nonfinite callback refusal preserving the accepted state.
The Cx cases cancel or panic at every callback of two FGMRES cycles and
representative Newton attempts (backtracking, accepted trust steps, and
rejected trust steps), require no following callback or partial publication,
and compare resumed numerical results and histories with uninterrupted
runs. Pre-cancelled entry, dimension refusal, callback accounting, and an
unwritten-residual false-zero regression are covered.
One-shot mutable predicates additionally prove cancellation remains latched
through staging rollback in both public predicate-driven entry points.

## No-claim boundaries

- p-growth of iteration counts: RESOLVED (bead x08j) — the
  vertex-patch Schwarz smoother holds counts flat across r = 2..6 and
  m = 3..6 (gated in `ladder_probe.rs`). Historical dead ends stay on
  record: element-matrix (EBE) and single-element Dirichlet-block
  Schwarz were measured WEAKER than Jacobi-Chebyshev (50 and 41 iters
  vs 8); the working design needed vertex-centered tensor windows +
  fast diagonalization + PU symmetrization + the Pavarino coarse term.
  Anisotropic/stretched meshes and non-tensor patches remain
  out-of-scope (the fast-diagonalization patch inverse requires the
  Kronecker structure).
- FGMRES now supports varying preconditioners at restart-boundary
  checkpoint granularity. It does not serialize an in-flight Arnoldi
  basis. Plain CG with a varying preconditioner remains known-broken
  (observed), and plain GMRES admission refuses that configuration.
- Saddle-point block preconditioners are implemented only for the
  unit-cube tensor Stokes fixture over Q_r^3/P_{r-1}^disc with
  pressure-mass Schur approximation. General fs-feec simplicial
  vector families, non-tensor mixed spaces, Navier-Stokes convection,
  pressure-robust production discretizations, and broader Schur
  approximations remain follow-up scope. The mixed-precision path
  measures its bandwidth SPEEDUP on the perf lane (fz2.4
  release-profile), not here; no ladder policy engine yet (fs-la's
  `Ladder` decides for factorizations; a Krylov-side policy joins when
  consumers exist).
- No dense output of Krylov bases, no eigenvalue estimation service,
  no threading (fs-exec drivers own parallelism), no G4 cancellation
  storms yet (needs the Cx wiring).
- The G3 CSR adopter proves only an exact relation on one fixed 3x3 matrix and
  bounded integer-valued vectors/steps whose binary64 arithmetic is exact. It
  does not establish adjoint accuracy under general floating-point roundoff,
  arbitrary sparse operators or dimensions, nonlinear finite differences,
  Krylov convergence, or derivative correctness for solver clients. Its
  declaration is not evidence of a passing batch run.
- The verifier is an injected evidence grammar, not an automatic
  symmetry/definiteness/nullspace certifier. Its receipt retains only
  dimension, verifier identity, and findings: it does not content-bind
  an opaque operator/RHS, and raw Krylov states remain callable. A
  ledgered caller must bind and consume the decision if it needs an
  authorization capability. Newton convergence is empirical residual
  evidence, not an interval enclosure or a proof of uniqueness. The
  generic `fs-spectral` eigensolver service remains pending even though
  its authority namespace is re-exported here.
- FGMRES checkpoints assume the exact same operator, RHS, and logical
  preconditioner policy on resume; Newton checkpoints assume the exact
  same problem implementation, parameters, and model-preconditioner policy.
  Preconditioner callbacks must be bounded and pure functions of that
  fixed problem, the Newton point, input vector, and logical iteration keys.
  These opaque input
  identities are caller/ledger invariants and are not authenticated by
  the lower-layer state itself.
- This package remains labeled L3 until its FEEC-specific p-MG/Stokes
  adapters are extracted; the dependency-light modules alone do not
  establish a completed architectural layer move.
- The p-MG is specialized to the unit-cube tensor Poisson fixtures;
  general-operator p-MG arrives with the fs-opdsl matrix-free atom
  integration.

## Positive-definite nonnegative quadratic candidate

`orthant::active_set::solve_spd_orthant` minimizes a supplied dense quadratic
over nonnegative coordinates with a deterministic primal active-set method.
It reuses `fs-la::factor::cholesky_cancellable` and equilibrates by the positive
diagonal. The default dimension cap remains 64; explicit budgets may admit
up to `MAX_SPD_VARIABLES = 768` variables and 4096 principal subproblem solves. The most negative scaled inactive gradient enters, with input-index
ties; a bound-crossing principal solution takes a feasible step and releases
its blocking coordinate. It does not silently clip an unconstrained answer
into a purported constrained solution.

Full normalized Cholesky admission and the declared pivot floor reject
singular, indefinite, and insufficiently resolved Hessians. These refusals do
not establish constrained infeasibility or choose an arbitrary null-space
solution. The existing Gram/coordinate PSD baseline remains a separate route.
Small admitted asymmetry is averaged for factorization; acceptance still uses
a freshly reconstructed gradient and KKT residual from the original matrix.
The result reports primal, dual, complementarity and stationarity residuals,
objective, principal-solve count and minimum normalized pivot. Diagonal scaling
changes variables without regularizing the supplied objective. The effective
normalized pivot floor is the larger of the declared threshold and n*EPSILON.

`admit_spd_matrix` exposes the same bounded normalized matrix admission to
nonlinear owners without performing orthant iterations or inventing an
optimization result. Its receipt contains the dimension and minimum squared
normalized pivot. It does not certify a contact law or its determinacy: those
remain separate obligations of the consuming nonlinear/physical owner.

`prepare_spd_matrix` retains the factor produced by that same admission as a
`PreparedSpdMatrix`. Repeated `solve` calls transform the right-hand side and
solution through the original diagonal scales and use cancellable triangular
solves. They neither refactor the mobility nor construct a matrix inverse.
The factor and borrowed source remain unchanged on failure; only a complete
finite private solution is returned. Consumers still check residuals against
the original supplied operator, including any admitted small asymmetry.

Cancellation polls inside factorization panels and trailing-update row tiles,
at triangular solve rows, at original-system row operations, and before final
publication. Private triangular-solve scratch and candidate states ensure
failure returns no accepted partial solution.
The candidate provides no adjoint, interval enclosure, general cone solve, or
PSD nonuniqueness classification. Its principal consumer here is the active
normal-contact Delassus problem, while contact geometry, restitution and global
energy admission remain owned by `fs-contact` and `fs-mbd`.


## Refined source-owned central directional actions

`finite_difference::central` supplies a bounded numerical directional
Jacobian action about a caller-owned immutable reference. The source receives
coordinate offsets and retains all physical-domain, chart and cancellation
admission. Both signs are queried at successive halved steps; publication
requires componentwise absolute-plus-relative agreement. The returned
successive-stencil disagreement is an estimate, not a derivative-error bound
or proof that a source is smooth.

Direction normalization uses component division rather than an overflowing
reciprocal. Compensated subtraction and scaling retain small resolved actions;
nonfinite values, erased nonzero offsets or unrepresentable nonzero actions
refuse. Exact zero directions validate controls and cancellation without
querying the source. Source errors, malformed outputs and work exhaustion
return without a partial action. Every attempted source call consumes the
explicit evaluation budget, and cancellation is checked after convergence.
No one-sided fallback, clipping, extrapolation or replacement source exists.

Six source-level regressions exercise nonlinear analytic actions and actual
refinement, direction amplitudes from 1e-300 to 1e300, exact-zero behavior,
original-source refusals and budgets, final cancellation, and invalid or
erased numerical data. The six native cases passed against the real fs-math
owner before the execution workspace disconnected. The final explicit
nonzero-action-underflow assertion and guard were added during source review
after that outage and remain unexecuted. These are numerical conformance
checks, not empirical or interval validation.

## Parameter continuation through original correctors

`continuation::follow` schedules a caller-owned, independently admitted nonlinear corrector from an accepted parameter-zero state to exactly parameter one. Accepted states alone seed later trials; numerical `Retry` refusals halve the increment, successful steps grow within the caller's bound, and terminal source errors propagate unchanged. Increment and attempt exhaustion return no partial target state. Bounded checkpoints include the final acceptance. This scheduler introduces no residual, tangent, nonlinear root solver, physical time/work, stability selection or pseudo-arclength equation; original correctors retain their source, residual and per-attempt work limits. Six focused native tests cover a nonlinear branch with a bounded corrector basin, original-source refusal, a missing branch beyond a fold, final cancellation/retry, exact final-parameter/remainder behavior and attempt/control boundaries. All six passed on the exact production module.

## Planned parallel SpMV, SELL/compact adapters, and deterministic Krylov inner products

`op::parallel` (`SolverExecPlan`, `with_solver_workers`, `with_solver_exec`,
`CompactCsrOp`, `SellOp`, `dot`, `norm2`) binds thread-scoped parallel SpMV and
inner-product execution to the Krylov stack (`CgState`, `MinresState`,
`PminresState`, `GmresState`, `FgmresState`, `checked_cg`, `LsqrState`,
`mixed_cg_refine`). The default plan is single-worker `ExecMode::Deterministic`,
using zero-allocation 64-element fixed-chunk reductions and serial SpMV. Under
multi-worker `ExecMode::Deterministic`, `CsrOp`, `CompactCsrOp`, and `SellOp`
dispatch `Csr::spmv_sharded`, `CsrCompact::spmv_sharded`, and
`Sell::spmv_chunked_sharded` above `spmv_min_nnz`, while `dot` and `norm2`
compute fixed 64-element chunk partials in parallel and fold in ascending chunk
index order; every operator apply, inner product, and Krylov iterate is
bit-identical across worker counts and across all three matrix formats on the
same ISA. Opting into `ExecMode::Fast` is explicitly recorded on
`SolverExecPlan` and permits per-worker partial reassociation in `dot`/`norm2`.

## Fallible nonlinear/linear solver traits and blanket adapters (3gc12.10.4)

`FallibleNonlinearProblem` (`fallible_nonlinear`) and `FallibleLinearOp`
(`fallible_linear`) propagate owner refusals via `Result` and poll cooperative
cancellation via `fs_exec::Cx` directly, with no `NaN` refusal encoding and no
`RefCell`/`Cell` side latches. `InfallibleNonlinear<P>` and
`InfallibleLinearOp<A>` adapt any infallible `NonlinearProblem` or `LinearOp`
into the fallible traits with `Error = Infallible`. `FallibleLinearOp`
requires `apply_transpose` with no silent default (`compile_fail` doctest).
`FiniteDifferenceProblem` provides a latch-free numerical Jacobian action over
`FallibleNonlinearProblem`; legacy `FallibleFiniteDifference` stays intact for
unmigrated crates. No claim: migrating legacy `fs-couple` callers or adding
preconditioning/adaptive restart heuristics to `solve_fallible_gmres`.

## Zero-extra-memory Eisenstat SGS preconditioner (`precond::eisenstat_sgs`)

- **Claim**: Validates symmetric CSR inputs (`FullSymmetric` and `LowerTriangle`, borrowed `&fs_sparse::Csr` or `RawCsrView`) with strictly positive diagonal and `omega in (0, 2)` and evaluates `A_hat y = E^{-1} A E^{-T} y` (`E = D/omega + L`) plus standalone SSOR/SGS (`Precond`) and `D_omega`-scaled split-preconditioned CG (`pcg_eisenstat_sgs`) with zero extra matrix bytes (`extra_matrix_bytes() == 0`) and only caller-owned `O(n)` vector scratch (`6 * n` `f64`s). Inner products reuse fixed-shape chunked `dot`/`norm2`; arithmetic is FMA-free safe Rust (`#![forbid(unsafe_code)]`). Convergence reports certify the explicitly recomputed Euclidean relative residual `||b - A x||_2 / ||b||_2`.
- **Refusals**: Typed `EisenstatError` for invalid `omega`/tolerances, non-square or malformed CSR (`row_ptr`, unsorted/duplicate/out-of-bounds columns, upper entries in `LowerTriangle`), non-finite entries, missing or non-positive diagonal, asymmetry beyond `sym_tol`, vector dimension/finiteness violations, and non-positive CG curvature (`NotPositiveDefinite`).
- **No-claim**: Does not certify SPD positive definiteness upfront at construction (only symmetry + strictly positive diagonal; indefiniteness fails closed during CG when `p^T A_hat p <= 0`). Sequential triangular sweeps (no level-scheduled parallelism claim).

## Hiptmair–Xu / AMS auxiliary-space preconditioner (`hx`, `frankensim-ext-solver-hx-preconditioner-12l2`)

- **Claim**: `HiptmairXuPreconditioner` implements the textbook Hiptmair–Xu / AMS regular decomposition for 3-D `H(curl)` SPD edge systems (`A = d1^T M_2(nu) d1 + M_1(beta)`): symmetric edge smoother (`SymmetricGaussSeidel { omega in (0, 2) }` or `Chebyshev`), discrete scalar-gradient auxiliary space `G` (automatically pinning one gauge vertex per pure-Neumann connected component so `A_G = G^T A G` is strictly SPD without altering `range(G)`), Whitney/Nédélec decoupled vector-nodal auxiliary spaces `Pi_x, Pi_y, Pi_z` solved via exact dense Cholesky (`n <= 48`) or nodal `SaAmg`, optional exact dense-Cholesky harmonic/cohomology coarse space `H (H^T A H)^{-1} H^T` for multiply-connected domains (`beta_1 > 0`), and general transfer construction (`from_transfers`) for high-order spaces. Both `HxCycle::Additive` and `HxCycle::SymmetricMultiplicative` (palindrome subspace sweep) are unconditionally SPD and implement `Precond` and `FlexiblePreconditioner`. `solve_hx_spd` enforces `verify_linear_system` + `admit_linear_solver(LinearSolverKind::Cg, ...)` + `checked_cg`. Safe Rust (`#![forbid(unsafe_code)]`), deterministic inner products via `dot`, cooperative cancellation, and explicit `HxBudgets` + `HxAssumptions` + `HxComponentStats` telemetry.
- **Refusals**: Typed `HxError` for invalid config (`omega` outside `(0, 2)`, invalid AMG strength/degree), dimension mismatches, malformed/asymmetric/non-positive-diagonal/non-finite matrices, budget exceedances (`max_edges`, `max_vertices`, `max_harmonics`, `max_nnz`), duplicate/unsorted/out-of-bounds `free_edges`, linearly dependent or non-SPD harmonic bases, admission refusals, and cancellation without partial publication.
- **No-claim**: Robustness across arbitrary meshes, anisotropy, and coefficient jumps is measured and logged per solve rather than guaranteed uniformly from the preconditioner family name; indefinite or non-SPD time-harmonic curl-curl operators are outside CG admission and must use an admitted general/indefinite solver.
- **Release no-mock E4 gate**: `crates/fs-solver/tests/hx_auxiliary_e4.rs` and `tests/e2e/new_domains/contributions/12l2/e4.toml` (`case_id = e4.auxiliary_preconditioner`).

## Randomized Nystrom SPD preconditioner (`nystrom`) and GCRO-DR recycled GMRES (`gcro_dr`)

- **Claim (`nystrom`)**: `NystromPrecond::build` and `NystromPrecond::build_controlled` construct a deterministic, unconditionally SPD low-rank spectral preconditioner (`Precond`) from an orthonormalized SplitMix64 Rademacher sketch (`sketch_rank <= 32`, explicit `max_bytes` ceiling checked before allocation, fixed-shape chunked `dot`/`norm2`, `#![forbid(unsafe_code)]`, zero `.powi`). Setup uses `sketch_rank` matrix-free applies, collapses dominant outlier eigenvalues while keeping every eigenvalue of `P^{-1}` strictly in `(0, 1]`, and (`build_controlled`) polls a caller callback after each sketch matvec for live work accounting and cooperative cancellation (`NystromError::Cancelled`).
- **Claim (`gcro_dr`)**: `GcroDrState` implements restarted recycled GMRES (`restart <= 40`, `recycle_dim <= 16`, explicit `max_bytes` ceiling) for general (primal or transposed) `LinearOp` and `FallibleLinearOp` sequences (`run`, `run_fallible`, `run_fallible_fn`), refreshing `C_k = A U_k` via twice-orthogonalized MGS, solving the augmented least-squares problem exactly over `span(U_k, V_p)`, extracting the smallest `||A z||_2 / ||z||_2` modes for subsequent cycles/solves, certifying every cycle with `ResidualClaim::TrueEuclidean`, polling `Cx` cancellation and propagating owner errors verbatim in fallible mode (`GcroDrFallibleError`), and automatically discarding stale recycled subspaces on stall (`rel > stall_discard_ratio * prev_rel`). `solve_fallible_newton_krylov_recycled` and `solve_fallible_newton_krylov_recycled_reuse` wire `GcroDrState` + `RecycledSubspace` directly into matrix-free fallible Newton–Krylov across outer Newton and continuation steps.
- **Refusals**: Typed `NystromError`, `GcroDrError`, and `GcroDrFallibleError` for empty/mismatched dimensions, out-of-range rank/restart/recycle/ridge/tolerance, `MemoryBudgetExceeded`, cooperative cancellation, owner operator refusals, and non-finite operator actions.
- **No-claim**: `NystromPrecond` targets SPD operators with clustered or fast-decaying large spectral outliers (it does not certify operator SPD-ness); `GcroDrState` benefits sequences with smoothly shifting subspaces and falls back to unrecycled Arnoldi after abrupt operator jumps.

## Generic quadtree H-matrix elliptic inverse compressor (`hmatrix`, `frankensim-alien-w2-root-wbmsu.10`)

- **Claim**: `HMatrixInverse::build_symmetric` and `HMatrixInverse::build_general` build a deterministic quadtree Hierarchical Matrix approximation `G_H ≈ A^{-1}` via longest-axis spatial bisection, standard admissibility `min(diam(X), diam(Y)) <= eta * dist(X, Y)`, pivoted ACA+ with deterministic SplitMix64 reference-row/column probes (immune to zero first-row/column blind spots), and thin MGS2 QR + one-sided Hestenes–Jacobi SVD recompression (no `S^T S` squaring, preserving full `f64` singular-value accuracy down to `1e-14`). Symmetric builds store only upper-triangle blocks and exploit `G_{YX} = G_{XY}^T` during contiguous unit-stride matvecs. `apply_with_workspace` and `solve_refined` (`x <- x + G_H (b - A x)`) execute with zero heap allocations per solve using caller-owned `HMatrixWorkspace`, and `HMatrixInverse` implements `fs_sparse::precond::Precond` for direct CG / GMRES / `GcroDrState` composition. `#![forbid(unsafe_code)]`, zero `.powi`, zero external deps.
- **Refusals**: Typed `HMatrixError` for empty/nonfinite coordinates, invalid budgets, `BudgetExceeded` (`max_bytes`), `OracleSolveBudgetExceeded` (`max_oracle_solves`), `RankCapExceeded` (honest refusal on oscillatory or full-rank non-compressible kernels unless `allow_dense_demotion` fits within `max_bytes`), oracle failures, and dimension mismatches.
- **No-claim**: Targets uniformly elliptic / biharmonic inverse Green's functions with decaying off-diagonal singular values; high-frequency oscillatory Helmholtz operators or unstructured random matrices are not low-rank compressible and fail closed with `RankCapExceeded` or `BudgetExceeded`.
