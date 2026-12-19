# CONTRACT: fs-la

> Status: PARTIAL — the GEMM, FACTORIZATION, MIXED-PRECISION,
> EIGENSOLVER, and BATCHED SMALL-DENSE sections below are in force.

## Purpose and layer
Dense linear algebra: GEMM, batched small dense, factorizations, eigensolvers. Layer: L1.

## Public types and semantics
- `eigen::symmetric_eigenvalues3` computes ascending eigenvalues of one finite
  symmetric 3x3 matrix using fixed storage, at most 16 cyclic Jacobi sweeps,
  and fs-math strict square roots. It scales each rotation locally, retaining
  dimensional entries and corrections so a large compression cannot erase a
  small tensile block. Diagonal inputs remain exact. Pairwise convergence uses
  4*EPSILON*sqrt(|a_pp|)*sqrt(|a_qq|), with no global stress cutoff. Nonfinite or
  asymmetric input, unrepresentable required rotations/eigenvalues, and
  nonconvergence refuse. G0/G3 tests cover pure shear, repeated roots, extreme
  scaling and small tensile eigenvalues alongside large compression. Values are
  floating-point estimates, not interval enclosures or relative-accuracy
  guarantees for nearly zero eigenvalues; this bounded leaf has no allocation
  or cancellation boundary and leaves the existing batched bit contract intact.
- `gemm::{gemm_f64, gemm_f32, gemm_mixed}` — C = α·A·B + β·C on row-major
  contiguous slices (BLAS-shape signatures). β = 0 OVERWRITES C (NaN and
  garbage in C are ignored — the uninitialized-output convention).
  `gemm_mixed` is f32 STORAGE with f64 ACCUMULATION (exact widening; the
  bandwidth-vs-accuracy mode the plan uses throughout).
- `gemm::{GemmScalar, gemm_scalar_checked, GemmShapeError}` — the fixed-order
  scalar-generic reference seam. `GemmScalar` is owned by fs-la so a dependent
  crate can implement it for its own structured scalar without a reverse
  dependency. `gemm_scalar_checked` traverses each row-major output in fixed
  `i,j,k` order, preflights every checked extent and slice length before
  mutation, and returns `ExtentOverflow` / `LengthMismatch` as typed data.
  `is_exact_zero` covers the complete scalar: zero-primal values with nonzero
  derivative or auxiliary lanes execute normally. Exact-zero α does not read
  A/B; exact-zero β does not read old C. The public bit/policy identity is
  `GEMM_SCALAR_SEMANTICS_VERSION = 1`.
- `gemm_f64_op(..., lda, Trans, ..., ldb, Trans, ..., ldc)` — the live f64
  transposed/strided view entry point. `Trans::{N,T}` and each leading
  dimension describe the stored operand without copying; packing absorbs the
  view mapping, so all four operand orientations are bitwise equal to
  `gemm_f64` on materialized operands and rows of C outside the declared view
  remain untouched (tested).
- f64 path: BLIS-style NC→KC→MC blocking with A/B panel packing and an
  MR×NR register-tiled microkernel (safe Rust, fused mul_add). f32/mixed
  paths share the loop order and KC chunking, unpacked in v1.
- `gemm_f64_parallel_with_pool(..., pool, gate)` is the production
  cancellation-aware MC/NC engine. It retains shared-B NC/KC orchestration and
  dispatches disjoint M bands as `TileKernel` work through the caller-owned,
  reusable `TilePool`; every band receives the pool's real `Cx` (gate, budget,
  stream identity, scoped arena, and mode). It returns `GemmRunReport` with one
  fs-exec `RunReport` per NC/KC panel on a full transactional commit, or
  `GemmRunError` after draining all scoped workers; an error leaves
  caller-visible C bitwise unchanged. `gemm_f64_parallel_with_cancel` is the
  convenience wrapper that constructs an unpinned host pool and preserves the
  same structured cancellation/executor error surface.
  `gemm_f64_parallel_with_pool_budgeted` additionally requires a
  `GemmMemoryEnvelope`. Its checked plan covers transactional C staging, shared
  B packing, the reusable M-band table, fs-la's ordered panel-receipt vector,
  and one exact `ArenaPool::reservation_bytes_for_slice` A-panel reservation
  per active `min(pool.workers(), m_bands)` worker. No-product calls plan only
  C staging. Root capacities are fallibly pre-reserved before dispatch; every
  tile receives a finite cost quota equal to one arena reservation; typed arena
  resource refusal drains siblings and returns `MemoryRefused` rather than a
  panic. A reclaim-poison integrity failure is not memory pressure: it retains
  the fs-alloc receipt inside the structured `GemmRunError::Executor` path.
  `GemmMemoryReport` records the requested plan, conservative logical
  reservation high-water (arena attempts count when entered), and refused
  component bytes. Arithmetic uses checked u128 accounting; unrepresentable
  layouts or totals fail closed. Legacy wrappers explicitly use the unbounded
  envelope while retaining the same finite per-tile arena quota.
  `gemm_tuning_is_effective` is the producer-owned routing query used to
  avoid publishing tune evidence for single-thread, small-M, and no-op
  calls. `gemm_execution_tier`, `GEMM_IMPLEMENTATION_VERSION`, the executing
  `TilePool::placement_identity()`, and `GEMM_BUILD_FINGERPRINT` are tune/replay
  identity material. The execution tier is operation-specific: AVX-512 host
  capability maps to the current AVX2/FMA GEMM capsule only when both AVX2 and
  FMA are available; otherwise the scalar fallback is reported. The build fingerprint
  is BLAKE3 over compiler version plus the watched/resolved compiler and active
  wrapper executable bytes, Cargo profile/codegen inputs, target, explicit Rust
  flags, workspace manifests, and a sorted content snapshot of
  the fs-la/fs-simd/fs-exec/fs-alloc/fs-substrate/fs-blake3/fs-obs Rust source
  closure, the constellation lock, and the actual asupersync, proc-macro, and
  Franken evidence/decision/kernel source closure plus its unconditional
  non-source compiler inputs,
  plus an optional explicit `FRANKENSIM_GEMM_CODEGEN_ID` salt; rows from another
  generated-code identity cannot be adopted. Build systems that inject codegen
  settings or code generators outside that bounded closure must supply the
  salt; a missing required environment, source, or workspace identity input is
  a build error rather than a generic fallback. Repository Git metadata is not
  read or encoded: it is provenance, not a code-generation input. Ambient `PATH`
  text is likewise excluded from both the payload (outer version 3, payload
  schema v4) and Cargo `rerun-if-env-changed` directives; bare tool names (such
  as Cargo's `RUSTC=rustc`) are resolved via `PATH`, watched via
  `rerun-if-changed` on the resolved candidate and canonical binary, and bound
  by resolved canonical path, executable bytes, and `rustc -vV`, so sessions
  with different `PATH` prefixes sharing `target/` leave `fs-la` fresh and
  produce identical build fingerprints. Relevant
  dirty or metadata-free asupersync source is content-addressed directly, so
  the repository-material component is identical in a clone, verified export,
  or RCH materialization with the same named source and lock bytes, without
  pretending that a Git HEAD describes the working tree. Other declared build
  inputs, such as the compiler executable, may still distinguish those builds.
  This does not claim that source bytes correspond to the declared
  constellation pin; constellation cleanliness is a separate admission gate.
  Nor does it claim to hash arbitrary external tools or other path-dependency
  sources outside the named closure.
- Dependency-graph evidence (bead fz2.6, codegen schema v3): source bytes do
  not pin dependency CODEGEN. Receipt v1 accepts exactly one explicit
  production root package plus graph-relevant target and root-feature flags;
  workspace, test/dev/all-target, target-kind, and profile selections fail with
  an explicit no-claim diagnosis. Both `cargo metadata` and `cargo tree` run
  with `--locked` through one resolved Cargo executable. The receipt binds that
  executable's bytes and verbose version identity. Stdout and stderr are drained
  concurrently into finite buffers (32 MiB tree, 8 MiB metadata, 1 MiB stderr),
  and the final shared parser/emitter refuses receipts above 1 MiB before print
  or verification.
- Cargo tree supplies distinct normal/build unit feature sets; every human tree
  row must map unambiguously to its structured Cargo-metadata package/source ID.
  A name/version collision without a unique metadata mapping fails closed.
  External rows retain exact metadata IDs. Every local path package in the
  fs-la closure, plus the selected root, receives a clone-stable
  `path+blake3:<digest>#name@version` identity. The digest covers every regular
  file under that package root (including build scripts and non-Rust inputs),
  except `.git` and Cargo `target` output trees; file count, byte count, and
  digest-manifest size are bounded before vectors are allocated. Contained
  regular-file symlinks bind their normalized target; escapes, directory links,
  sockets, devices, unreadable files, and changing/bound-exceeding trees refuse
  a receipt. Exact repeat unit visits deduplicate, while different host/build
  feature sets remain separate sorted rows.
- `build.rs` and xtask compile the same dependency-free canonical format module.
  The build parser binds BOTH the full receipt and its domain-separated BLAKE3
  digest into `GEMM_BUILD_FINGERPRINT`. The full receipt is written under
  `OUT_DIR` and compiled with `include_str!`; only the fixed class/digest markers
  cross `cargo:rustc-env`, avoiding command/environment transport of the JSON.
- The receipt is explicitly **operator-observed**, not verified correspondence
  to the invoking Cargo process: stable Cargo exposes neither an exact unit
  graph nor the build root/selection to a dependency build script. The API
  exposes `GemmGraphEvidenceClass`, `gemm_graph_evidence()`, the class identity,
  and the optional exact `GEMM_DEPGRAPH_RECEIPT` + digest so a root can require
  and retain the artifact. `GEMM_DEPGRAPH_RECEIPT_DOMAIN` is the public hash
  domain consumers must use to rehash those retained bytes.
  `receipt:<digest>` means structurally validated
  operator-observed evidence. `salt:<value>` from `.cargo/config.toml` means an
  explicit **development equivalence class**, never verified graph evidence.
  Neither present fails the build. Durable tune rows cannot cross evidence
  classes because the complete material is fingerprint input. See
  `perf-baselines/README.md` for the supported production workflow.
- `factor::{cholesky, lu, qr, tsqr_r, svd_jacobi}` + `FactorError` —
  dense factorizations. Failure is DATA: `NotSpd{index}` /
  `Singular{index}` typed diagnostics, never panics for data conditions.
  Every entry point checks the complete row-major entry count with
  `usize::checked_mul` before it accepts a slice length, reads matrix storage,
  or allocates factor state. The 0×0 Cholesky/LU and every m×0 QR/TSQR/SVD
  shape have zero entries and return empty factor data; TSQR also admits
  `row_block = 0` exactly when `n = 0`, because that path schedules no leaves.
  Nonempty storage for any zero-entry shape is a programmer error and is
  refused rather than ignored.
  `factor::cholesky_cancellable` polls inside panel work and trailing-update
  row tiles. Complete dot-product reduction dimensions and KC order are
  retained, so completed factors agree bitwise with the original owner.
  `Cholesky::solve_cancellable` polls each triangular row and stages its
  O(n) right-hand side privately; cancellation leaves the caller's buffer
  unchanged. `FactorRunError` distinguishes cancellation from the original
  numerical factor refusal. Uncontrolled entry points keep their original
  packing and arithmetic paths; callers own dimension/storage budgets.
  `Cholesky::solve`, `Lu::{solve, solve_transpose, condition_1}` (Hager
  1-norm estimate), `Qr::{apply_q, apply_qt, solve_ls}` are the
  refinement/consumer hooks. LU pivot tie-break: LOWEST index under equal
  magnitude (P2). `tsqr_r` flips rows whose computed diagonal is strictly
  negative over a binary combine tree whose shape is a pure function of
  (m, row_block, n). For finite full-column-rank matrices, the exact-arithmetic
  QR theorem makes the positive-diagonal R unique; the current finite
  full-rank battery verifies covered tree-shape agreement within tolerance.
  The rank-deficient target is frozen as explicit theorem tiers
  (bead frankensim-epic-bedrock-6ys.5.1.1), each carried by a fixture in
  `tests/tsqr_rank_deficient.rs`: T0 exact-arithmetic reconstruction
  (`RᵀR = AᵀA`, `rank(R) = rank(A)`) at every rank and every admissible
  `(m, row_block, n)` schedule; T1 same-ISA bitwise rerun stability for a
  fixed tree at any rank; T2 cross-schedule agreement plus
  positive-diagonal uniqueness restricted to finite full-column-rank
  inputs; T3 an explicit NO-CLAIM on cross-schedule factor equality and on
  absolute-threshold rank classification for rank-deficient inputs.
  Canonical gauge construction is 6ys.5.1.3 scope. The typed policy and
  result vocabulary for that work is delivered as `canonical_qr` (bead
  6ys.5.1.2): `CanonicalQrPolicy`/`RankTolerance` carry scale-RELATIVE
  thresholds only (absolute cutoffs are unrepresentable — private field,
  no absolute constructor); `ClaimTier`/`OutcomeAuthority`/`NoClaimReason`
  bind claims to the frozen tiers with T3 deliberately unnameable as a
  claim; `CanonicalQrOutcome::checked` enforces shape/triangularity/flip-
  law/finiteness and the non-forgeability law (certified tiers require a
  checker receipt reference, so producers cannot mint authority);
  `ReplayIdentity` binds input/policy/tree/mode/version/result/certificate
  digests under one blake3 domain; codecs fail closed on unknown schema
  versions, truncation, and revalidation failures. The module defines no
  algorithm and no checker.
  The producer half of that surface lands as `canonical_tree`
  (bead 6ys.5.1.3): a fixed logical TSQR tree over public `factor::qr`
  primitives whose schedule is the same pure function of
  `(m, row_block, n)` as `tsqr_r`; bitwise-identical output on identical
  schedules is a tested T1 fact. Stages poll a [`CancelScope`] between
  leaf/combine boundaries with drain-to-completion semantics — a cancelled
  run returns only a digest-sealed resumable checkpoint and never
  publishes a partial factor. Checkpoints fail closed on body/seal
  mismatch, foreign trees, and stale cursors. Producer outcomes carry
  honest `NoClaim` authority until the independent checker receipt
  (6ys.5.1.4) exists; the non-forgeability law forbids any other state.
  Single-threaded v1 execution is unchanged; fs-exec tile-parallel
  drivers remain recorded follow-up scope.
  `svd_jacobi` is one-sided cyclic Jacobi (thin
  U·Σ·Vᵀ, σ descending, deterministic order and tie-breaks).
- `mixed::{solve_adaptive, ResidualTarget, Ladder, RefineReport}` —
  precision-ladder solves with iterative refinement AS POLICY:
  f32-factor/f64-refine → f64-direct → f64-factor/dd-refine. `backward`
  targets the normwise backward error; `forward` (optional) targets the
  relative forward error — the distinction is load-bearing: any stable
  f64 solve is backward-accurate to ~eps, but beating κ·eps FORWARD
  requires the dd (extended-residual) rung, and that is exactly when it
  engages. Every solve returns a `RefineReport` (rung, steps, achieved,
  escalations, condition estimate, correction-ratio forward estimate,
  full residual trajectory) — a precision decision is EVIDENCE, never a
  silent downgrade. Run-dry is reported honestly (converged = false,
  best-achieved recorded), never panicked.
- `eigen::{admit_jacobi_eigh, JacobiEighAdmission,
  JacobiEighAdmissionError, jacobi_eigh, lanczos_run/LanczosState,
  lobpcg_run/LobpcgState, EigenPair}` — symmetric eigensolvers.
  `admit_jacobi_eigh(n)` is the public, allocation-free and callback-free
  authority for the dense Jacobi shape/work proposition. It deterministically
  checks `n*n`, then the exact aggregate envelope `4*n*n + 3*n`, then the
  practical `MAX_EIGEN_WORK_ELEMENTS = 64*1024*1024 = 67,108,864`-element cap;
  shape overflow, aggregate overflow, and representable cap exceedance are
  distinct `JacobiEighAdmissionError` variants. A successful sealed
  schema-v1 (`JACOBI_EIGH_ADMISSION_SCHEMA_VERSION = 1`)
  `JacobiEighAdmission` records the schema version, dimension, square entry
  count, exact aggregate element count, and governing cap.
  For a fixed target width and `n`, admission is a pure checked-integer
  decision with no allocator, matrix read, mutable state, callback, RNG, or
  scheduling dependence. `jacobi_eigh` calls this SAME authority before its
  input-length assertion or any allocation and uses the receipt's square
  count; its established infallible surface remains a legacy panic projection
  of typed refusal. The live dense cyclic Jacobi kernel returns ascending
  eigenvalues and orthonormal columns with the lowest-index tie-break.
  Lanczos (full reorthogonalization)
  and LOBPCG (X−X_prev conjugate direction, optional preconditioner) are
  MATRIX-FREE (operator = `Fn(&[f64], &mut [f64])` closure — fs-sparse
  SpMV or stencils plug in without format coupling) and RESUMABLE
  (checkpoint = state clone; split runs are BITWISE equal to straight
  runs, tested). Every `EigenPair` carries the TRUE operator residual
  ‖A·v − λ·v‖₂ (recomputed, not the internal estimate). Start vectors
  use fs-math STRICT sin — platform libm here caused a real cross-ISA
  golden-hash divergence, caught by the trj pipeline and fixed; this is
  now a contract rule: NO platform libm in any path that feeds solver
  state. The structured BEDROCK replay Casebook additionally binds every
  public `EigenPair` bit plus end-of-run progress from one matrix-free 1D
  Laplacian fixture. It requires genuine clone-checkpoint cuts and exact
  split-vs-straight plus same-run replay for both Lanczos and LOBPCG, and
  carries a disclosed seeded eigenvalue-reference corruption that turns the
  suite red.
- `nonlinear_eig::{newton_pole_with_cancel,rayleigh_newton_pole}` — one
  residual-gated bordered Newton owner for an isolated finite pole of a
  general analytic `T(s)v=0`, including nonsymmetric regular descriptor
  pencils. The Jacobian `[T,T'v;e_p^T,0]` retains the normalization row;
  largest-component normalization and row/column equilibration use fixed
  traversal. Both the original-equation backward residual and scaled pole
  correction must pass. A stationary Rayleigh quotient is not convergence.
  `PoleEvaluation` supplies the analytic derivative and a positive physical
  coefficient envelope; normalizing only by `||T(s)||` is invalid for scalar
  roots. `PoleOptions` declares spectral scale (including zero poles), both
  tolerances, dimension/byte/work caps and iterations. Dimension is capped
  at 1024 before the border. Budgets precede callback/matrix allocation;
  cancellation reaches assembly callbacks, LU and substitution. The legacy
  tuple API delegates to this owner with a fixed initial coefficient scale.
  Results report unit-norm original vectors, residual, scale, correction and
  iterations. Singular borders, nonfinite evaluations, exhausted budgets and
  nonconvergence refuse; no completeness, interval enclosure, repeated-root
  resolution or global convergence is claimed. Native regressions cover the
  stationary false-root defect, zero poles, `1e+-250` coefficient/vector
  scaling, a nonsymmetric singular-mass descriptor, cancellation/replay,
  admission and degenerate roots, beside the original quadratic/square-root
  fixtures. Method: Guettel and Tisseur (2017), section 4.2,
  doi:10.1017/S0962492917000034.
- `eigen_complex::{eig, det_complex, EigFailure}` — general complex
  nonsymmetric eigenvalues: Givens Hessenberg reduction + explicitly
  shifted QR (Wilkinson shifts with total_cmp tie-breaks, exceptional
  shifts every 12 iterations, standard deflation, closed-form 2×2
  blocks). Canonical (re, im)-sorted output. Convergence exhaustion is
  a typed `EigFailure`, never a wrong answer. Tested: companion roots
  of unity, rotation conjugate pairs, agreement with `jacobi_eigh` on
  embedded symmetric matrices (1e-10), trace/determinant identities
  against an independent Gaussian-elimination `det_complex` oracle,
  Hermitian spectral reality, T6 colleague-matrix roots.
- `eigen_complex::{lu_complex, lu_complex_with_cancel,
  lu_complex_blocked_with_cancel, with_lu_workers}` — complex LU with
  magnitude pivots (lowest index on ties) and atomic publication.
  - `lu_complex_with_cancel` is the unblocked elimination, with its
    documented poll points. Inside `with_lu_workers` with more than one
    worker, it runs the blocked path on those workers instead.
  - `lu_complex_blocked_with_cancel` is the blocked, thread-parallel
    elimination. Each element keeps its ascending-pivot sequence of fused
    updates, so factors, permutations and singular indices are bit-identical
    for every block size and worker count.
  - `lu_complex` runs the blocked path on the workers that a scoped
    `with_lu_workers` declares, one by default.
  - `eigen_complex::declared_workers()` returns this thread's declared count,
    one when undeclared. fs-phs's dense matrix products read it.
  - `LuComplex::solve_adjoint(b, cancelled)` solves Aᴴ·x = b with the same
    factor (forward with Uᴴ, back with the unit Lᴴ, then the inverse
    permutation), with `solve_with_cancel`'s polling and atomic
    publication. `LuComplex::condition_1(a, cancelled)` is Higham's 1-norm
    condition estimate κ₁ = ‖A‖₁·‖A⁻¹‖₁ (Hager's method in its complex
    form, ACM TOMS 14 (1988) Algorithm 4.1, as LAPACK ZLACON): at most
    five rounds of a solve and an adjoint solve, then the alternating-sign
    vector, keeping the largest candidate. It is a lower bound on κ₁. Tests:
    the adjoint residual on dominant, random and Helmholtz-like matrices of
    1 to 40 unknowns, with `b` unchanged at every cancelled checkpoint; and
    the estimate against κ₁ from the explicit inverse on six matrices
    (diagonal, where it is exact; dominant; random of 12 and 30 unknowns;
    Helmholtz-like; nearly dependent rows), never above it and never below
    a third of it. fs-acnet's rank-loss refusal reads it.
  - `eigen_complex::solve_tridiagonal_complex(lower, diag, upper, rhs,
    columns)` solves a complex TRIDIAGONAL system for several right-hand
    sides with the same operation graph as `lu_complex` plus `solve`, minus
    the structural zeros (updates by a zero are `x - (+-0)`, exactly `x`):
    magnitude pivots, lowest index on ties, whole-row swaps, the same
    singular step. Every nonzero result is bit-identical to a dense
    factorization of the matrix; only the sign of a zero may differ. O(n)
    work and no n x n storage. Tested bitwise against `lu_complex` on
    diagonally dominant, swap-heavy, mixed-scale, near-singular and
    integer (tie, exact-zero and singular) matrices of 1 to 140 unknowns.
  - x86-64 FMA codegen lives in a registered capsule.
  - Tested bitwise against a frozen copy of the original operation graph:
    block sizes 1 to 1000, 1 to 8 workers, pivot ties, a singular pivot
    inside a panel, and cancellation at every checkpoint. The ignored
    `blocked_lu_timing_probe` measures speed.
- `rand_nla::{range_finder, rsvd, nystrom_psd, sketch_ls, hutchinson,
  hutch_pp, RangeReport, TraceReport}` — randomized NLA [F].
  REPLAYABILITY BY CONSTRUCTION: all randomness flows from keyed Philox
  streams (stable kernel-id registry in-module), so every "stochastic"
  estimate is a pure function of its seed — bitwise reproducible and
  cross-ISA (fs-rand's distributions are themselves bit-deterministic).
  Results carry evidence (probe counts, posterior error estimates,
  variance estimates — the Evidence<T> integration point). Tested:
  rank-r errors within budgeted tails on fast/slow/gap spectra with
  estimate coverage; RSVD leading singular values to 1e-6; Nyström PSD
  reconstruction to 1e-6; sketch-and-precondition LS matches direct QR
  to 1e-8 with fast CG convergence; Hutch++ MSE decisively below
  Hutchinson at matched probe budgets (measured, not cited). The structured
  BEDROCK replay Casebook additionally records a digest over every returned
  field from `range_finder`, `rsvd`, `hutchinson`, and `hutch_pp` on one
  disclosed positive-definite fixture. It requires exact same-seed replay and
  per-API distinct-seed separation, replay-stable input generation under nine
  logical partition plans, and a disclosed seeded reference corruption that
  turns the suite red.
- `VERSION` for provenance stamping.

- `batched::{BatchMat, BatchVec}` — batches of n dense k×k matrices /
  k-vectors in entry-plane SoA layout (one 128-byte-aligned plane per
  entry across the batch; `fs_soa::FieldBuf` storage, plane stride
  padded to 16 f64). Gather/scatter to row-major AoS; plane accessors
  are the SIMD surface (lanes run across ELEMENTS, never within one
  small matrix).
- `batched::batch_gemm` — per matrix C = α·A·B + β·C (β = 0 overwrites,
  the house convention); α = 0 scales/overwrites C without reading A or B,
  matching the core GEMM contract; size classes {4, 6, 8, 12, 16, 24, 32, 48}
  dispatch to monomorphized kernels, other k run the same code
  generically.
- The batched-f64 bit surface is `fs-la:batched-f64-bits=1`; its
  `0x0377_a8c9_5992_aee9` golden is registered in
  `golden-couplings.json` and covers reduction order and batch-membership
  invariance. Alpha-zero no-read behavior is locked by a poisoned-operand
  regression because the frozen nonzero-alpha fixture intentionally does
  not move.
- `batched::{batch_det, batch_inv}` — closed forms for k ≤ 4 (Jacobian
  hot path); exactly-zero determinants flagged `Singular`, batch
  continues (flagged outputs unspecified).
- `batched::{batch_cholesky, batch_solve_lower, batch_solve_upper,
  batch_cholesky_solve}` — non-positive pivots flagged
  `NotSpd { index: diagonal step }` per member with the pivot replaced
  by 1.0 (finite continuation, no NaN storm); flag list authoritative.
- `batched::{batch_lu, BatchLu}` — partial pivoting per matrix
  (strictly-greater comparison = lowest row among maximal |pivot|,
  `factor::lu`'s tie-break); compact LU + per-step permutations +
  `Singular` flags; `BatchLu::solve` applies P, L, U in place.
- `batched::{batch_eigh3_values, batch_eigh}` — symmetric 3×3
  eigenvalues in closed form (deterministic trigonometric method
  through strict kernels, ascending); general small k (the 6×6 path)
  per-matrix through `eigen::jacobi_eigh` (values + orthogonal
  vectors).
- Per-element failures reuse `factor::FactorError` as
  `Vec<(matrix_index, FactorError)>` — empty means every member
  succeeded.

## Invariants
1. Packing is ARITHMETIC-NEUTRAL: the packed/blocked f64 path is bitwise
   identical to a same-order naive loop (tested across a 9-shape sweep
   including k=0, m=1, tails in every dimension, tall-skinny, wide).
2. Row (m) and column (n) tiling are bit-neutral; KC chunking is PART OF
   THE BIT CONTRACT (per-chunk register partials fold into C in chunk
   order — changing KC legitimately changes bits and requires a golden
   bump with justification). Submatrix consistency tested.
3. `gemm_mixed` output is bitwise equal to the f64 computation on
   exactly-widened inputs (tested).
4. Cancellation is transactional: a cancelled parallel GEMM may have
   completed private microtiles, but C remains bitwise unchanged after the
   request is observed and every scoped worker drains. A successful call
   crosses one documented non-cancellable final commit boundary.
5. (A·B)ᵀ = Bᵀ·Aᵀ within 1e-13 relative (order differs; not bitwise). The
   transpose action also satisfies the G0 adjoint identity
   `⟨Av,w⟩ = ⟨v,Aᵀw⟩` to `1e−12·(1+|lhs|+|rhs|)` on the generated small-dense
   battery; both dot products must be finite.
6. Factorization residuals (tested): ‖A−LLᵀ‖/‖A‖ ≤ n·1e-14 on SPD;
   LU solve round-trips at 1e-9 on random; A = QR reconstruction at
   1e-12 with Q orthogonal to 1e-13; on the covered finite full-column-rank
   fixtures, TSQR R equals direct QR's sign-normalized R (1e-10) across the
   tested tree shapes and satisfies the Gram
   identity; SVD reconstructs to 1e-13 with U, V orthogonal to 1e-13
   (Hilbert-8 spectral condition lands in the known ~1.5e10 band).
7. Factorizations are bit-deterministic given the blocking constants
   (fixed loop orders; GEMM's KC contract inherited; TSQR tree fixed).
8. The mixed-precision LADDER DECISION is deterministic: fixed thresholds
   (κ·eps32·16 < 1 admits the f32 rung; κ·eps64·16 < forward-target
   admits working-precision rungs), fixed stall rule (two consecutive
   steps without halving), deterministic condition estimator — same
   input, same ladder, same trajectory bits (tested). f32 singularity
   escalates automatically (tested with an f32-collapsing matrix).
9. dd-refinement demonstrably converges to the exact solution of the
   STORED problem: at κ = 1e10 it beats the direct solve's forward error
   by ≥100× against a past-convergence reference (tested). Note the
   no-claim: it cannot recover accuracy already lost when b was rounded
   to f64 — ground truth is A⁻¹·fl(b), not the user's pre-rounding
   intent.
10. The scalar-generic GEMM validates all A/B/C extents before mutation. Its
    α/β fast paths consult full-scalar structural zero, so derivative-bearing
    zero primals cannot lose sensitivities and β = exact zero overwrites
    poisoned output without observing it.

## Error model
Legacy specialized slice-length/shape mismatches panic with structured
messages (programmer errors). `gemm_scalar_checked` instead returns
`GemmShapeError` and leaves C unchanged after any extent/length refusal.
Dense factorization storage admission computes `rows*cols` with checked
integer arithmetic before comparing slice length; an unrepresentable entry
count panics deterministically before any matrix read or factor allocation,
including in release builds. Zero-column rectangular matrices have exactly
zero entries, so empty storage is accepted and nonempty storage is refused.
The dense Jacobi exception to the legacy-only shape surface is the explicit
preflight `admit_jacobi_eigh`: its non-exhaustive structured error distinguishes
matrix-shape arithmetic overflow, aggregate-work arithmetic overflow, and a
representable aggregate above the practical cap without allocating or
inspecting a matrix. `jacobi_eigh` deliberately preserves compatibility by
projecting that same error as a panic, then separately panics on disagreement
between `a.len()` and the receipt's `n*n` entries.
DATA conditions in factorizations return `FactorError` with the
offending index: non-SPD pivots, exactly-singular columns. LU `growth`
exposes the pivot-growth statistic for ledgering. Pool GEMM returns
`GemmRunError::MemoryRefused` when its checked plan exceeds the caller envelope
or a fallible reservation is declined, retaining drained progress and memory
accounting; `MemoryPlanOverflow` refuses before allocation when the plan cannot
be represented. Reclaimed-chunk poison corruption remains an executor
integrity failure rather than being mislabeled as a memory refusal.
Cancellation and executor failures likewise retain the full
`GemmRunReport`, and caller-visible `C` is unchanged on every error path. The
failure-only reports are boxed so the hot `Result` representation remains
small; successful runs still return their report directly.

## Determinism class
GEMM: bit-deterministic CROSS-ISA by construction (fixed per-element loop
order and fused mul_add; MC/NC work assignment is disjoint and bit-neutral
across thread counts). Evidence: FNV-64 golden hash over a
48×36×300 α-scaled product = `0x1d7a_a3c6_b631_7ef0`, recorded on
aarch64-apple, required to match on x86-64 in the test suite.
Factorizations: same class; golden hash over Cholesky L + LU solve +
TSQR R + SVD σ = `0x181f_8f95_82d6_87ed`, verified identical on both
reference ISAs. Mixed precision: ladder decisions + solutions + reports
hashed over a κ ∈ {1e3, 1e7, 1e11} battery = `0x8e09_2d4a_ff1b_5028`
(bumped once: test fixture hardened from platform `powf` to strict
exp/ln). Eigensolvers: Lanczos + LOBPCG outputs on the 1D Laplacian =
`0x87da_0cb3_2344_b097` (bumped once: start vectors moved from platform
sin to strict sin after an ACTUAL cross-ISA divergence — the golden
discipline catching its first real bug). All verified identical on both
reference ISAs. Batched small-dense: bit-deterministic by CONSTRUCTION
and additionally BATCH-MEMBERSHIP INVARIANT — a matrix factored in a
batch of N is bitwise-equal to the same matrix alone in a batch of 1
(each member's arithmetic is independent, all loops fixed-order
mul_add; tested per op family). Golden hash over GEMM + Cholesky solve
+ LU + det/inv + eigh3 = `0x0377_a8c9_5992_aee9`, verified identical on
both reference ISAs.
Randomized NLA: keyed-Philox replayable (every estimate is a pure
function of its seed); FNV-64 golden over RSVD σ + posterior estimate +
Hutchinson trace = `0xeef1_0550_7daf_c0d5`, verified identical on both
reference ISAs (aarch64-apple M4, x86-64 trj) and in BOTH debug and
release on each (trj:/data/tmp/rn_verify2/run_{release,debug}.log,
2026-07-09). Bumped once with cause: the original fixture
built its spectrum with `f64::powi`, whose rounding is
optimization-level-dependent (1-ulp debug/release divergence from
exponent 4 up), so the sentinel bits depended on build mode
(0x3e92_8bac_8cf9_fd48 debug vs 0xf3dc_b63b_e63f_8ab9 release — the
latter was briefly and incorrectly pinned). The fixture now uses a
fixed-order product chain. Contract rule, sibling of the platform-libm
rule above: NO `f64::powi` with a variable or >3 exponent in any path
that feeds golden bits (tracked workspace-wide in bead
frankensim-powi-build-mode-determinism-4xnt).
The generic GEMM has fixed `i,j,k` traversal and delegates each arithmetic
step to `GemmScalar::mul_add`; its determinism is therefore conditional on the
scalar implementation. The in-tree f64 and fs-ad Dual implementations inherit
the deterministic fused arithmetic contracts above. This statement is a
construction claim, not fresh dual-ISA execution evidence for the new bridge.

## Cancellation behavior
`gemm_f64_parallel_with_pool` implements request → drain → finalize under an
`fs_exec::CancelGate`. It polls while initializing/staging output and
pack storage (every 4096 elements), before each packed A/B micro-panel (at
most MR×KC / NR×KC copies), and before every MR×NR×KC compute tile (at most
8224 fused multiply-adds including alpha/write-back). A request stops
TilePool acquisition; each NC/KC panel uses its deterministic ordinal as the
`run_declared` identity, and that call joins every worker and drops every
tile-scoped arena before returning, which is the drain barrier. All writes
before that barrier target private staging, so cancellation leaves C
unchanged. The current TilePool worker lifetime uses joined
`std::thread::scope`, not yet an asupersync child scope; fs-exec documents that
precise L0 no-claim.
After the final poll, copying the
complete staged result into exclusively borrowed C is the non-cancellable
finalize step; a later request applies to the next operation.

Batched kernels remain bounded synchronous loops; chunking a large batch
to tile quanta (and Cx poll points between chunks) is the fs-exec driver's
job.
`gemm_scalar_checked` is likewise a synchronous, allocation-free reference
loop with no poll points; callers must keep each invocation within their tile
work bound.
`admit_jacobi_eigh` performs only a fixed number of checked integer operations,
has no callback or allocation boundary, and therefore needs no cancellation
poll. The admitted `jacobi_eigh` kernel itself remains a synchronous O(n³)
trusted leaf with no `Cx`; callers requiring bounded cancellation latency must
route it through an admitted higher-level tile/service boundary.

## Unsafe boundary
`unsafe_code` is denied workspace-wide except in the capsules registered in
unsafe-capsules.json per docs/CONVENTIONS.md, each with its SAFETY.md:
`src/eigen/jacobi_fma.rs` (the Jacobi eigensolver's FMA target-feature body,
called only after runtime `fma` detection) and
`src/eigen_complex/cancellable/fma/mod.rs`.

## Feature flags
None. Frontier features use `frontier-*`, moonshots `moonshot-*`, default off.

## Conformance tests
In-crate GEMM suite: bitwise same-order oracle across shape sweep, β/α
edge semantics (β=0 NaN overwrite, α=0, k=0, empty m/n), transpose
identity, submatrix consistency, mixed == widened-f64 bitwise, f32
tolerance battery, determinism + golden hash; G4 deterministic
mid-dispatch cancellation injection proves bounded polling, real TilePool
traversal receipts, worker drain, arena quiescence, and unchanged C; G5 proves
the success path is bitwise the serial contract across 1, 2, host-parallelism,
and advisory-pinned pool configurations.
The shared `fs-casebook` runner records three bounded G0 cases: the retained
`0x1d7a_a3c6_b631_7ef0` GEMM bit golden, exact β=0 overwrite and α=0 poisoned
operand no-read semantics, and deterministic LU tie-breaking plus typed
`Singular { index: 1 }` / `NotSpd { index: 1 }` refusals. Canonical frames bind
bit-semantics versions, generator arithmetic, fixtures, policies, and expected
results. Disclosed seed `0xF51A_0001` corrupts the GEMM golden and must produce
one structured red record plus `assert_green` refusal. This Casebook tranche is
portable G0 evidence; it preserves the larger batteries and makes no new
performance or dual-ISA execution claim. The structured tranche remains
central-package-proof pending.
`tests/frankenscipy_linalg_oracle_casebook.rs` adds a dev-only external oracle
for the public dense factorization solve seam. It retains an exact manufactured
system plus finite general-LU and positive-definite Cholesky fixtures, comparing
`factor::{lu, cholesky}` with the declared `fsci-linalg = 0.1.0` Rust oracle.
Canonical input frames bind the authoritative `constellation.lock` sibling pin,
both crate versions, exact factorization choices and oracle options, matrices,
right-hand sides, reference solutions, residual policy, and agreement ceilings. Output
receipts retain both implementations' solution bits, residuals, deltas, and
margins and must replay exactly within one executing build. Non-finite output,
scaled residual above its ceiling, or excess cross-oracle or
manufactured-reference delta fails closed. A disclosed seeded reference-bit
mutation must reproduce one stable red record that the
`assert_green` merge gate refuses. The path dependency does not itself attest
the live sibling checkout identity. This finite battery is not Python SciPy
evidence, a conditioning survey, or a forward-error certificate; it makes no
claim for singular or ill-conditioned systems, QR/SVD/eigen/least-squares,
performance, cancellation, or fresh cross-ISA execution.
`fs-ad/tests/la_dual_bridge_casebook.rs` is the cross-crate G0 seam for the
generic reference kernel. It runs a literal `Dual64<2>` 2x2 product inside
fs-la, pins both derivative lanes, compares them bitwise with two `Dual64<1>`
runs and the optimized f64 primal, exercises a nested Dual, and proves
full-scalar zero plus transactional shape-refusal policy. A disclosed
one-bit reference corruption must produce one replay-identical red record and
make the Casebook merge assertion refuse it.
`tests/rand_gemm_replay_casebook.rs` is the cross-crate G5 composition seam
between fs-rand logical streams and fs-la GEMM. It materializes one exact
finite A/B/C fixture from Philox positions keyed by logical matrix identity,
replays those bits under several simulated generation partitions and traversal
orders, and compares the serial kernel bitwise with the actual scoped-thread
GEMM path for `m=257`, `n=7`, `k=9` and worker requests `{1,2,3,5,8}`.
Request `1` is the serial-fallback control; requests `{2,3,5,8}` enter the
current scoped-thread implementation.
Canonical frames bind both crate
versions, the stream and GEMM bit-semantics versions, logical keys, generation
policy, dimensions, alpha/beta, worker schedules, and every input bit. A
disclosed one-bit output-reference corruption must yield one replay-identical
red record and make `assert_green` refuse it. This code-first tranche remains
central-package-proof pending.
`tests/gemm_suite.rs` additionally runs bead 4nh8's 600-case shrink-armed
adjoint-consistency property (seed `0x1A_4A48_0001`) over generated 1×1 through
4×4 dense matrices and vectors. It exercises `gemm_f64` for `Av` and the live
`gemm_f64_op(..., Trans::T, ...)` path for `Aᵀw`; the fixed GEMM golden
`0x1d7a_a3c6_b631_7ef0` and all existing shape pins remain unchanged. This is
a claim about the dense GEMM transpose action, not every operator in fs-la.
`tests/metamorphic.rs` declares the G3 relation
`gemv-vector-scale-equivariance` for `gemm_f64` (seed `0x2ACE_0001`, 384
generated 2×2 matrix/vector/scale cases, `2e-12` absolute-relative component
tolerance). Each generated matrix is a dimensionless linear operator; both
vector components carry one coherent unit, so the positive nonidentity factors
`2^k`, `k in {-4, -3, -2, -1, 1, 2, 3, 4}`, rescale both input components and
the output together. The exponent remains jointly shrinkable with the operator
input without admitting the identity transform. The fixed shape/oracle/golden
pins and the separate transpose-adjoint property above remain authoritative
and independent.
`tests/eigen_admission.rs` is the allocation-free G0 conformance selector
(`cargo test -p fs-la --test eigen_admission`). It pins the exact largest
admitted boundary `n=4095`, including every schema-v1 receipt field; proves
that `n=4096` is the first typed cap refusal; distinguishes portable square
shape overflow from later aggregate-formula overflow; and invokes the live
kernel with an empty slice at the refused boundary to prove that the shared
authority fires before length checking or any huge allocation. The legacy
panic must retain the exact typed refusal in its diagnostic, so an independent
or reordered kernel guard cannot silently drift from public admission.
Batched battery (tests/batched_battery.rs): GEMM vs scalar oracle
across size classes + β-accumulate path; batch-membership bitwise
invariance for Cholesky and pivoted LU; L·Lᵀ reconstruction and solve
for k ∈ {4, 6, 12, 24, 48}; NotSpd/Singular members flagged while 8/9
healthy neighbors stay bit-correct; PA = LU residual + solve; det
closed forms cross-checked against LU diagonal-product-with-parity;
inv·A = I; eigh3 closed form vs per-matrix Jacobi as sorted sets plus
trace identity and eigenvector residuals, degenerate (isotropic and
diagonal) fixtures; 128-byte plane alignment; cross-ISA golden hash.

## Perf-lane evidence (bead xdgf, measured)
- Release, macos-aarch64 (Apple M4 Pro, Mac16,11), single thread,
  fs-roofline `MachineAxes::probe()` peak 51.7 GFLOP/s (register-file-
  sized probe): gemm_f64 through the fs-simd NEON 8×4 capsule
  microkernel reaches 43.9–45.1 GFLOP/s at n ∈ {256, 512, 1024}
  square = 85–87% of measured peak — the ≥75% roofline gate PASSES
  (`tests/perf_lane.rs`, best-of-3, 2mnk flop model). n = 128: 38.4
  (0.74 — blocking overheads at small n, reported not gated).
  EXPLORATORY / NON-CITABLE (bead ss0n): this lane normalizes against
  an in-process probe with no historical baseline, sealed
  `ProductionRun`, or ledger Fresh receipt; its rows carry
  `"citable":false` and a pre/post denominator-drift check (>10%
  drift fails the lane). Citable GEMM performance evidence is the
  sealed fs-roofline production family; migrating this lane there is
  tracked follow-up work.
- The capsule (`fs_simd::ops().mk8x4_f64`, NEON `vfmaq_laneq`) is
  BITWISE-identical to the scalar twin per element (same k-ascending
  fused order), so the GEMM golden 0x1d7a_a3c6_b631_7ef0 is
  tier-invariant — verified by the in-crate golden test on both the
  capsule and scalar paths (aarch64 + the twin), and by fs-simd's
  equivalence battery (kc ∈ 0..17 ∪ {256}, special values, nonzero
  starting accumulators).
- The second-ISA (x86-64/AVX) capsule + attainment row are ARMED
  PENDING x86 hardware (fleet ARM-only by census; scalar twin
  dispatches there meanwhile, correct but ungated).

## Perf-lane evidence (bead 9ekv, measured, TARGET NOT MET)
- Batched small-dense (tests/batched_perf_lane.rs, M4 Pro, roofline
  intensity model 24k² B/elem, 2k³ flops/elem, ~50 MB working sets):
  after the 9ekv slice-1 optimizations (m-chunking, fs-simd 4×4-tile
  capsule, power-of-two stride padding, plane-vectorized LU updates —
  all bitwise-neutral, golden 0x0377_a8c9_5992_aee9 unchanged),
  batch_gemm reaches 5.5–15.3 GFLOP/s = 10–29% of each binding roof;
  batch_lu reaches 22–32% of its binding roof. The plan's ≥60% target is
  explicitly compute-peak-relative and is NOT met on this machine: rows report
  both `attainment` (binding roof) and `target_attainment` (compute peak), and
  only the latter decides `target_met`. The asserted lane gate is an
  anti-collapse floor of 0.08 against the binding roof, not the target; an
  environment-invalid row fails the evidence lane rather than yielding a green
  no-claim run. Successor design notes remain in bead 9ekv.

## No-claim boundaries
- `JacobiEighAdmission` proves exactly the target-width checked arithmetic and
  schema-v1 practical element-cap proposition it records. It is not a memory
  reservation or allocator-success guarantee, does not count allocator
  metadata, concurrent retained state, or process RSS, and does not authenticate
  `a.len()`, matrix contents, symmetry, finiteness, or provenance. It makes no
  accuracy, convergence, conditioning, scientific-certificate, throughput,
  cancellation-latency, or cubic-work-budget claim. The receipt does not turn
  `jacobi_eigh` into a fallible kernel: that compatibility surface still panics
  on admission or length refusal, and higher layers must retain the typed
  preflight result before calling it.
- The Philox-to-GEMM Casebook proves exact input-generation replay and
  worker-count bit identity only for its disclosed finite fixture in the
  executing build. It is not fresh cross-ISA execution evidence and makes no
  randomness-quality, general-shape, throughput, scheduler-placement, NUMA,
  cancellation, or drain-latency claim. Its finite-f64 mapping from
  `Stream::at` words is test-defined; it does not exercise or claim sequential
  `Stream::next_f64` advancement, checkpoint transport, or distribution
  quality.
- The randomized-NLA replay Casebook is same-build, same-ISA G5 evidence for
  one finite matrix, two seeds, and the named returned fields. It does not
  strengthen the probabilistic error indicators into certified bounds, prove
  approximation accuracy or distribution quality, exercise worker-count or
  cancellation behavior, establish performance, or replace the retained
  cross-ISA golden evidence above. Its seeded red proves that Casebook's merge
  gate rejects one disclosed synthetic RSVD-reference mutation; it is not a
  general production-memory or artifact-corruption detector.
- The eigensolver replay Casebook is same-build, same-ISA G5 evidence for one
  finite stencil, two disclosed split schedules, fixed deterministic starts,
  and the public pair/progress fields. It does not prove eigenvalue accuracy,
  convergence order, persisted checkpoint transport, arbitrary caller-operator
  determinism, cancellation/drain behavior, performance, or fresh cross-ISA
  equality. Its seeded red is one synthetic derived eigenvalue-reference
  mutation, not a general runtime-corruption detector.
- `gemm_scalar_checked` is a correctness/reference and integration surface,
  not the optimized packed microkernel. It claims no dual SIMD packing,
  roofline attainment, parallel scheduling, cancellation latency, or
  performance parity with `gemm_f64`; arbitrary third-party `GemmScalar`
  implementations retain responsibility for their own arithmetic semantics.
- `FRANKENSIM_DEPGRAPH_RECEIPT` is supplied by the build environment. Strict
  canonical parsing prevents malformed/ambiguous receipt shapes, and
  `--verify` detects later drift under the same declared selection, but neither
  authenticates the operator nor proves that the receipt describes the Cargo
  process compiling fs-la. Receipt-backed publication must retain that exact
  artifact and state this operator-observed boundary. The workspace salt is a
  development equivalence class only; graph correctness and evidence-bearing
  tune publication from salt-class builds are not claimed.
- Path-package hashing covers the complete bounded package-root file tree but
  cannot discover a build script's dynamic reads from environment variables,
  network services, files outside its package root, or previously generated
  Cargo `target` outputs. Such a build must bind those external inputs through
  `FRANKENSIM_GEMM_CODEGEN_ID` (and retain its operator protocol); receipt-only
  equivalence for undisclosed dynamic inputs is not claimed. `.git` metadata and
  build outputs are intentionally non-semantic rather than accidentally hashed.
- Compiler and wrapper executable bytes are watched and content-addressed, but
  a wrapper that changes generated code through mutable configuration outside
  the declared Cargo/Rust environment must set `FRANKENSIM_GEMM_CODEGEN_ID`.
  Tune reuse across an unsalted non-transparent wrapper configuration is not
  claimed.
- `GemmMemoryReport` is deterministic logical reservation accounting, not RSS
  or allocator-overhead measurement. It excludes TilePool slots, deques,
  victim tables, worker stacks, and each `fs_exec::RunReport`'s dynamic
  `cancel_latencies_ns` and `tiles_by_worker` vectors;
  the shared generic executor lease is
  `frankensim-epic-substrate-wf9.16`. Arena high-water counts an allocation
  attempt before calling the allocator so concurrent live reservations cannot
  be underreported; a refused attempt can therefore make the logical peak
  conservatively exceed physically committed bytes.
- Batched small-dense throughput is NOT claimed roofline-competitive
  yet (see 9ekv evidence above): in-kernel AoS repacking or per-matrix
  packed-GEMM routing for large k, the autotuned interleave, and the
  f32/mixed batched variants remain open 9ekv scope.
- Perf scope still open after xdgf slice 1 (recorded successors):
  autotuned MC/NC/microkernel-shape sweep (KC retune = golden bump),
  CCD-aware fs-exec parallel tiling (fz2.2 lane), f32/mixed packed
  paths + capsules, AVX-512 microkernel, nightly perf-regression
  history through fs-roofline::regress.
- Factorization v1 is single-threaded; fs-exec tile-parallel
  panel/update drivers and arena packing are recorded follow-up scope.
  The compact-WY trailing update is applied reflector-sequentially (the
  fused WY GEMM form joins the perf lane).
- `tsqr_r` returns R only; implicit-Q tree factors (for applying Qᵀ in
  parallel TSQR) join the fs-exec driver work.
- Rank-deficient TSQR carries the tier contract frozen in
  `tests/tsqr_rank_deficient.rs` (bead frankensim-epic-bedrock-6ys.5.1.1):
  fixed-tree bitwise rerun stability (T1) and per-schedule reconstruction
  validity (T0) hold today. Unique-R, cross-schedule factor equality,
  canonical signed-zero handling, scale-aware rank-revealing decisions,
  non-finite input admission refusal, and a tree-independent canonical
  rank-profile construction remain deliberate 6ys.5.1.2 / 6ys.5.1.3
  proof-and-implementation obligations, never inferred properties of
  diagonal sign normalization.
- `condition_1` is an estimate (typically within a small factor; a lower
  bound in theory) — not a certified bound (fs-ivl owns certified claims).
- Jacobi SVD targets small/medium n (O(n²·m) per sweep); no blocked
  driver yet.
- Batched small-dense makes NO roofline-competitive claim yet. The current
  packed 4×4 f64/f32 capsules are bitwise-equivalent execution paths, but the
  ≥60%-of-compute-peak acceptance, autotuned interleave width, and a
  lane-vectorized pivoted LU remain open. Batched QR/SVD and eigh3 closed-form
  EIGENVECTORS (currently via per-matrix Jacobi) are recorded follow-up scope.
- `batched_f32` (9ekv scope e): `BatchMatF32` + `batch_gemm_f32` (fused
  f32 chain) + `batch_gemm_mixed` (f32 storage, EXACT widen, fused f64
  chain, exactly ONE f32 rounding per output — the intended substrate
  for a future LBM moment path; no production `fs-lbm` consumer yet).
  Bit-deterministic and membership-invariant by the same construction as
  the f64 path; own golden `0x5600_7cfe_6a6d_1f9a` (registered against
  `fs-la:batched-f32-bits=2`; v2 fixes the promised α = 0 no-read path),
  verified identical debug+release on
  aarch64. NO performance claim: v1 is plain plane sweeps (no MBLK
  chunking, no packed tiles, no capsules) — the perf treatment joins the
  9ekv lane; cross-ISA golden row pending the next x86 run.
- `eigen_complex::eig` runs UNBALANCED explicit shifted QR (O(n²) per
  sweep; implicit bulge-chasing and a balancing pass are recorded perf/
  robustness refinements) and returns eigenvalues only (eigenvectors
  via inverse iteration are follow-up). Canonical output ordering is
  roundoff-sensitive for near-tied real parts — consumers comparing
  spectra should match as SETS (the battery does).
- Lanczos v1 uses FULL reorthogonalization (selective ω-recurrence is a
  recorded refinement); LOBPCG has no deflation/soft-locking yet and
  identity preconditioning by default. Eigenvector adjoints are recorded
  follow-up (dλ/dp = vᵀ(∂A/∂p)v composes caller-side with fs-ad).
- Randomized-NLA error estimates are PROBABILISTIC indicators with
  empirically validated coverage, not certified bounds (fs-ivl owns
  certificates); SRTT sketches (via fs-fft), an LSQR driver, and
  e-process stopping integration are recorded follow-up scope.
- `condition_estimate` in `RefineReport` is a Hager-style ESTIMATE (not
  a certified bound); the ladder thresholds are engineering headroom,
  not proofs. Componentwise (per-entry) backward targets, Krylov
  inner/outer precision splits, and ledger event emission are recorded
  follow-up scope (fs-obs schema wiring + consumers do not exist yet).

### Direct complex singular vectors and cancellable general QR

`eigen_complex::svd_complex_with_cancel` computes a thin complex Jacobi SVD
`A = U diag(sigma) V^H` for explicitly admitted `0 <= n <= m <= 1024`.
It orthogonalizes the original working columns directly; it does not form
normal equations or square their condition number. One global component scale
and separately normalized column correlations preserve weak representable
directions. Singular values are returned in deterministic descending order;
no numerical rank cutoff or small-mode truncation is applied by this owner.
Exact zero singular values receive a deterministic orthonormal completion.
Unrepresentable scaling, rotations or singular values refuse explicitly.

The caller supplies the orthogonality tolerance and sweep cap. Exhaustion
returns a typed error, never a partial decomposition. Two dense arrays of
`m*n+n*n` complex entries plus linear scratch suffice beyond the borrowed
input. Cancellation is polled at row, pair and column boundaries. The eight
native regressions in `eigen_complex/svd/tests.rs` check complex rectangular
reconstruction and known singular values, both vector bases, exact nullspaces,
repeated and zero singular values, extreme uniform scales, weak correlated
columns, nonconvergence, cancellation/replay and numerical admission.

`eigen_complex::eig_with_cancel` exposes the same existing Hessenberg/Givens
QR owner with an explicit per-window sweep cap and cooperative cancellation.
The original `eig` delegates with its existing 120-sweep cap. No second QR
algorithm or eigenvector approximation is introduced. This supplies a bounded
small general-spectrum solve for contour methods; it does not add balancing,
large-scale sparse eigensolving or a forward eigenvalue-error certificate.

### Contour discovery of finite nonlinear poles

`nonlinear_eig::beyn::beyn_with_cancel` discovers isolated simple finite poles
inside an explicitly declared counterclockwise ellipse without individual
mode seeds. The operator and analytic derivative use the existing
`PoleEvaluation` contract. T must be holomorphic on and throughout that
region; meromorphic operator poles or branch cuts invalidate its count.

The two Beyn moments use original coordinates and one fixed operator scale.
Each node factors once with the existing cancellable LU. Full inverse columns
supply both probe moments and an independent argument-principle trace. Their
rowwise backward residual is
`|A_i*x-b_i|/(|b_i|+||A_i||_1*||x||_inf)`; up to three corrective solves reuse
the LU. This scale remains meaningful at structural zero inverse entries.
No entry is clipped. The contour margin also includes the declared coefficient
envelope, so scalar near-poles are not hidden by a condition number of one.

Even nodes reuse the same evaluations for a nested half-resolution quadrature.
Both argument integrals must agree with the same integer and the numerical
moment rank; moment differences must meet the declared indicator tolerance.
The direct complex SVD, existing general QR and shared original-equation
bordered Newton owner produce and refine the modes. Full n probes use the
identity; narrower probes use a deterministic integer generator and refuse
saturation. All accepted poles stay inside the region and unresolved duplicate
roots refuse. No original physical state is truncated by this seed extraction.

Dimension, fine nodes (8..4096, even), probes, SVD/QR sweeps, refinement,
simultaneous payload and dense work have explicit admission before assembly.
Cancellation reaches the callback and numerical owners. Callback caches,
assembly work, source storage and process overhead are outside the numerical
payload/work bounds. Refusal publishes no partial spectrum.

The native regressions in `nonlinear_eig/beyn_tests.rs` cover nonnormal
complex modes, quadratic companion truth, a Lambert-W spectrum and live
16/32/64 quadrature ladder, a singular descriptor, extreme uniform coefficient
scales, contour/probe/empty-region refusal, exact node and probe caps,
cancellation and exact replay.
The same source passes isolated-pole and complex SVD regressions, including
comparison against the real embedding. Nested quadrature and residuals are
numerical evidence, not interval enclosures or a rigorous completeness certificate. Two moments cannot
resolve more modes than the available probe rank, dependent eigendirections,
or unresolved repeated/defective poles; such cases refuse.


## Structured tridiagonal solves

`tridiagonal::TridiagonalWorkspace` owns reusable O(n) factors and RHS scratch
for real tridiagonal matrices. Adjacent partial pivoting selects the larger
current diagonal/subdiagonal magnitude, retaining the current row on a tie.
Row swaps retain their second superdiagonal. Factorization and substitution
use fixed scalar order and fused multiply-add; no allocation occurs after
fallible workspace construction. Factors can serve multiple right-hand sides.
The numerical storage and work remain linear in dimension.

Inputs must have exact n-1/n/n-1 matrix lengths and n-entry right-hand sides.
Empty and scalar systems are supported. Unrepresentable extents, allocation
failure, nonfinite input/intermediates, exactly zero pivots, missing factors
and cancellation have explicit errors. There is no arbitrary small-pivot
threshold. A rejected replacement factorization invalidates earlier factors.
A rejected solve retains valid factors and leaves the caller's output or
in-place RHS bit-for-bit unchanged. Cancellation is polled at start/end and
at most 128 rows apart; the final checked output copy is an uninterrupted
publication step.

This native safe Rust implementation supplies no condition estimate, matrix
scaling, iterative refinement or forward-error certificate. Its physical or
nonlinear caller must still check the original residual and its own acceptance
criteria. Five focused original-source tests exercise adjacent pivots, the
second superdiagonal, original-system residuals, repeated RHS/refactor reuse,
empty/scalar/tiny-unit systems, singular/nonfinite refusal and every observed
cancellation boundary. The bounded native test run passes; it is not a claim
that the full workspace dependency/build gates ran.


## Blocked complex LU temporary storage admission

`eigen_complex::lu_complex_blocked_workspace_bytes(n, workers)` returns the
additional logical slice-descriptor payload of the existing fixed-block complex
factorization. The bound uses that owner's actual block size and descriptor
types: per-worker borrowed row-pair arrays, outer vector descriptors and split
edges. The widest first upper-block phase bounds later phases; a matrix with no
upper-block phase requires zero such workspace. Arithmetic overflow returns
`None`. Worker normalization matches the factorization entry point.

The caller separately accounts for its input matrix, copied LU, permutation and
other retained vectors, and must use the same worker count for admission and
factorization. Allocator bookkeeping, thread runtime metadata and stacks remain
outside this logical payload bound. `fs-bem` uses it when admitting a doubled
fluid-interface solve and compares that peak against solve/output storage. The
80-panel/64-worker regression refuses the former serial-sized allowance before
factorization. This helper changes no pivots, arithmetic, cancellation or solver
results.

## Positive acyclic decay and independently integrated transformation counts

`decay` owns bounded dense evolution of a closed, acyclic first-order transfer
network with supplied nonnegative rates and positive branching fractions. Caller
node order and repeated parent/daughter endpoints are retained. Decaying-parent
fractions must sum to one within `32*f64::EPSILON`; cycles, missing daughters and
outgoing stable-node branches refuse. No physical rate data is inferred.

`DecayPlan` prepares population and independently integrated parent-transformation
maps. Positive uniformization and triangular semigroup composition avoid
equal-rate Bateman cancellation. Deterministic exp/expm1 diagonals are refreshed
at every scale so an unrelated stiff component cannot erase slow parent counts.
The componentwise positive-series tail bound uses the longest actual transfer
path plus the count/source accumulator edges, not the total inventory width.
Shallow branching inventories therefore do not require one series term per
unrelated nuclide; the original width-based truncation allowance is preserved.
Application returns populations, integrated counts and the uncorrected population
balance residual without mutating caller data. Plans are reusable across cells.

When every radioactive parent feeds only stable daughters, preparation constructs
the original-order maps directly from independent scalar survival/loss factors.
Uniform production uses the same owner's independently evaluated mean-age factors,
so fresh source material retains its distribution of ages. Duplicate branches
retain compensated accumulation. This path needs no common scaled interval,
uniformization terms or matrix squaring, and reports zero series terms and
squarings. Unrelated fast and slow parents therefore cannot cause a scaled-rate
hierarchy refusal. Map validation, work limits, cancellation and representability
checks still apply. Networks with decaying daughters retain the general solver.

Node/edge, series, squaring and scalar-work limits bound preparation, with
cooperative cancellation. Nonnegative maps, closed population columns, per-node
transfer balances and acyclic visit-count bounds are numerical admission checks,
not certified forward-error enclosures. Unrepresentable scaled direct transfers
refuse. Same-node exponential survivors use the original scaled scalar attenuation
kernel when their stored diagonal is subnormal or zero. Other population and
integrated-count coefficients retain the large-inventory representability checks;
uncertain cases refuse unless a conservative tail bound proves the contribution
unrepresentable in the caller's selected amount unit.

The closed acyclic `DecayPlan` API excludes cyclic reactions, fission/multiplication,
external production, changing rates, adjoints and physical-data certification. Physical identities,
activity units, radiation products and energy partitions belong to the caller.

## Constant production on the shared decay owner

`decay::source::DecaySourcePlan` extends the same bounded acyclic propagator
with constant nonnegative production. It retains the original population map P
and integrated-transformation map C plus dimensionless mean-age maps
F = integral(P)/t and G = integral(C)/t. Applying total uniformly produced
counts J gives N_new = P N_old + F J and decays = C N_old + G J.
A source's newly created daughters can themselves transform within the interval.
Zero duration requires zero injected counts; a discrete dose belongs in an
explicitly constructed inventory.

The source blocks use the original positive uniformization and graph order.
Their weighted terms satisfy Z_k=(mu Z_(k-1)+Pterm_(k-1))/k and
W_k=(mu W_(k-1)+Cterm_(k-1))/k, avoiding an inverse tiny rate or a second solver.
Doubling uses F(2h)=(F(h)+P(h)F(h))/2 and G(2h)=G(h)+C(h)F(h)/2.
Exact scalar mean-age survival and loss diagonals are restored at every scale.
The positive-series tail allowance includes the source's extra transition.
The original stochastic, visit-count and per-node transfer admission also
checks the source maps. Existing homogeneous preparation does not allocate or
compute these optional blocks.

Maps remain bounded by one, with O(nodes squared) retained storage and
application work; general-chain preparation still grows logarithmically with
the fastest dimensionless rate. Direct-to-stable mixtures use the closed-form
construction above. The original work, memory-shape and cancellation limits
apply to the extra operations. Sources supply total produced counts per
application, independently of preparation. Rate-times-duration conversion and
physical energy destinations belong to the physical owner.

An amplified zero or subnormal source coefficient explicitly refuses. A
continuing source always creates fresh material, so the original initial-only
Erlang exhaustion bound cannot justify discarding its source response.
Accounting tolerances and exact-arithmetic series bounds remain distinct from
a certified floating-point forward-error enclosure.

All 22 owning tests passed in a direct native Rust source build: the 14 original
homogeneous tests plus eight production tests covering stable/zero intervals,
analytic single-parent buildup, repeated-rate ingrowth, small mean-age losses,
unrelated stiff components, semigroup composition, range refusal and bounded
cancellation/work. This does not claim a full workspace Cargo gate.

## Positive reaction networks with product multiplicity

`decay::reaction::ReactionPlan` admits a separate, explicitly general network
`N' = (Y-I) diag(lambda) N`. Supplied nonnegative removal rates and positive
product yields may form sinks, cycles, repeated endpoints or self-return paths.
Columns of Y need not sum to one. This supports product-forming reactions
without altering the existing closed acyclic decay/source contracts or
normalizing physical multiplicities away. Physical units and data stay with
the caller. The dense resource limit is 64 represented nodes.

Preparation retains both endpoint populations and independently integrated
parent-removal maps. Nonnegative uniformization of the population/count block
and semigroup composition avoid endpoint subtraction and negative-population
clipping. Exact scalar survival/removal diagonals are refreshed at every scale
for nodes without a nontrivial return cycle; cyclic nodes retain all return
paths. For competing channels the physical owner attributes removal counts
using each channel's fraction of its parent's total removal hazard.

The original node/edge, work, series and squaring limits apply, with bounded
cancellation checkpoints and immutable reusable maps. Preparation uses cubic
dense products per series/scaling stage; applying a prepared map is quadratic.
Admission checks nodewise production/removal and the independent total net-yield
balance. Large cyclic event counts cannot justify an unbalanced total inventory.
Structurally reachable underflowed coefficients refuse when a large inventory
could amplify them; only conservatively exhausted acyclic tails are exempt.

The positive-series tail target and balance tests are numerical admission,
not a floating-point forward-error certificate. Extreme cyclic stiffness,
growth or unrepresentable transfers can refuse. No spatial transport, adaptive
changing-rate integration, sparse full-library depletion or isotope data is
provided by this mathematical owner.

## Continuous production in general reaction networks

`decay::reaction::source::ReactionSourcePlan` extends the original positive
reaction/count propagator to a constant external production vector. For
integrated supplied counts J over an interval t, it applies
`N1 = P*N0 + Fbar*J` and `removals = C*N0 + Gbar*J`, where
`Fbar = integral(P)/t` and `Gbar = integral(C)/t`. Newly supplied populations
retain their actual distribution of reaction ages, including repeated visits
through cycles, finite sinks, self-return and declared product multiplicities.
Source-map coefficients may exceed one; no yield normalization or population
conservation is invented.

Optional source terms reuse the existing nonnegative shifted powers and
semigroup compositions. No inverse generator, quadrature, added numerical
nuclides or duplicate homogeneous matrices are required. All 64 original node
slots remain available. Each additional allocation stage, matrix product and
source series step uses the original work limits and cancellation boundary.
The source-series tail test accounts for its additional integration order.
Noncyclic diagonals retain independently evaluated phi1/phi2 limits, including
net-zero self-return and multiplication; cyclic paths retain their complete
positive matrix responses.

Initial populations and supplied counts remain separate in node and aggregate
balance calculations, so small supplies cannot disappear when added to a much
larger initial inventory before accounting. Continuing production has fresh
material even when old transient populations have exhausted: source coefficients
receive no exhausted-inventory exception to the large-inventory underflow guard.
Zero duration requires zero supply; an instantaneous dose belongs in the initial
inventory. Source vectors are independent of preparation and can change between
applications of the same frozen operator and interval.

The normalized source interpretation is the standard exponential-integrator
phi-function construction; see [Al-Mohy and Higham (2011)](https://eprints.maths.manchester.ac.uk/1591/).
This implementation retains FrankenSim's existing positive reaction algorithm,
not that paper's general algorithm or backward-error guarantees. Existing dense
node/work bounds, extreme cyclic-stiffness and representability refusals remain.
Numerical balance admission is not a certified floating-point error enclosure.

The focused native numerical gate passed all 44 decay, source and reaction
regressions, including nine general-source cases: independent scalar/cyclic
solutions, equal-rate multiplying daughters, self-return, composition/order,
stable and zero intervals, full node capacity, stiff tiny events, fresh-source
range refusal and exact work/cancellation boundaries.

## Optional reaction population integrals

`decay::reaction::ReactionPlan::prepare_with_population_integrals` retains
`J = integral_0^dt exp(A s) ds` alongside the existing population and removal
maps. `population_integral_matrix` observes the row-major map, while
`integrate_populations[_with_cancel]` applies it to the original population.
This accounts for population born within the interval, including zero-removal
receiving nodes. Neutron fluence and residence therefore need no invented
self-removal clock or division by a vanishing removal rate.

The optional path reuses the original uniform-production owner's normalized
population map J/dt, positive series, scalar diagonal updates and interval
composition. Charged scaling retains dimensional J; it does not introduce a
second exponential solver. Existing ordinary and uniform-production paths keep
their prior behavior and work admission. Source-removal map preparation is an
explicit additional cost of the opt-in integral path. Positive unrepresented
coefficients/contributions refuse, and cancellation remains bounded. The
independent removal map checks consistency with diag(lambda)J.

Focused checks exercise isolated stable populations, stable receiving nodes,
scalar absorption/self-return/multiplication, tiny and stiff transfers, cycles,
interval composition, work limits and cancellation. The actual combined
owner passed all 50 tests: 35 earlier decay/source/reaction tests, nine concurrent
uniform-reaction-production tests and six new population-integral regressions.
Numerical identities are admission checks, not certified floating-point
forward-error bounds. Full workspace Cargo and cross-ISA verification remain
separate gates.

## Uniform-source population residence

`ReactionSourcePlan::prepare_with_population_integrals` optionally retains the
original J = integral exp(A s) ds [s] and source residence K/t [s], where
K = integral (t-s) exp(A s) ds. For explicitly uniform injected totals I,
`integrate_populations` returns J*N0 + (K/t)*I, including zero-removal receiving
nodes. It does not treat the feed as an initial or endpoint dose. The existing
positive shifted series and semigroup composition supply the additional block;
no inverse generator, added numerical species or time quadrature is used.
Source rates and initial inventories remain outside immutable preparation.

The opt-in block has explicit storage/work charges, bounded cancellation, and
range checks against independently integrated removals. Existing ordinary and
source-only preparation retain their prior maps and work charges. Zero duration
requires zero injection. The new analytic residence, source-age, stiff scalar,
cycle and unequal-interval composition checks use the existing decay tests.

## Conservative two-state exchange

The original `ReactionPlan` recognizes a closed two-state exchange only when
each removal produces exactly one constituent in the other state, without
self-products, sinks or yield normalization. Positive forward and reverse rates
give the exact stationary projector and exponentially decaying transient.
Preparation uses fixed bounded scalar work, independent of the number of
exchange lifetimes, while preserving the original population and event maps.
Other cycles retain the general algorithm except for the passive pair below.

The same decomposition supplies uniform-production populations and removals,
initial residence and source-aged residence. Independently evaluated small
phi-function complements retain transfers and repeated events at tiny times.
Integrated events include repeated visits; equilibrium does not stop the
physical clocks. Rate sums and products need not be formed when they overflow,
and subnormal rates are scaled by elapsed time before event integration.

Focused native regressions compare analytic equilibrium and event counts,
unequal rates, tiny intervals, overflowing rate sums, subnormal rates and
source/residence semigroup composition. Work limits, exact-yield admission and
late cancellation remain mandatory. These are numerical tests of the admitted
two-state model, not physical calibration or a certified forward-error bound.

Passive two-state cycles with sinks also use positive analytic projectors when
the removal rates differ by at least a factor of two and the interval spans at
least one lifetime of the faster removal rate. The slow decay rate retains both
authored sink fractions; it is never obtained by subtracting nearly equal
eigenvalues or normalizing the yields. The same scalar moments supply endpoint,
event, uniform-source and residence maps, preserving nanosecond singlet return
beside slow triplet annihilation without stepping every fast lifetime. All map
coefficients must remain positive and finite; otherwise the original general
owner retains its existing admission and tail rules. Fixed work charges,
cancellation and both original basis-column balance audits remain mandatory.
Independent high-precision block-exponential references, reversed state labels,
tiny sinks and interval-composition regressions exercise this admitted path.

Stiff three-state cycles retain low arithmetic parts through the original
positive uniformization, event/source series and semigroup composition using
the shared `fs_math::dd::Dd` primitive. This bounded path is selected when
scaling can amplify binary64 rounding beyond the requested admission target.
Generator construction and scalar damping also retain low parts; final maps
round once before the unchanged balance and range audits. Nanosecond singlet
decay can therefore coexist with weak pumping and millisecond-to-second
exposures without physical lifetime subdivision, population normalization or
tolerance changes. Initial and uniform-source residence use the same history.
The extra arithmetic is charged to the original work budget, with bounded
cancellation. Independent high-precision matrix references, analytic weak-pump
limits and interval composition cover the numerical claim; this is not a
certified floating-point error enclosure or physical coefficient calibration.

## Representable late reaction survivors

`ReactionPlan::apply` scales noncyclic same-node survival through the shared
`fs_math::decay::attenuate` owner before a cached exponential rounds away.
Self-products use their original net removal rate; integrated event counts
retain the actual removal rate. Uniform-source application reuses this same
homogeneous path. General ingrowth, cyclic return and count coefficients keep
their existing conservative representability checks. Native regressions cover
large and subunit inventories, net self-return, interval composition, continuing
production, cancellation and unchanged refusal of unrepresented non-scalar tails.


## In-place reaction plan re-preparation and application

`decay::reaction::ReactionScratch` owns the temporary dense buffers used during
positive uniformization, semigroup squaring, acyclic tail propagation, and
column balance checks (flat CSR-style incoming edge storage; no nested
`Vec<Vec<_>>`). Additive methods `ReactionPlan::{empty, reprepare_into,
reprepare_with_population_integrals_into, apply_into,
integrate_populations_into}` and `ReactionSourcePlan::{empty, reprepare_into,
reprepare_with_population_integrals_into, apply_into,
integrate_populations_into}` reuse the capacities of `self`, `scratch`, and the
caller's output buffers (`ReactionAdvance` derives `Default`) across repeated
steps with unchanged or smaller node count, performing zero warm heap
allocations across all branches (zero duration/rate, exact two-state exchange,
damped pair, double-double three-state cycle, and general `n`-state series).

Arithmetic, work accounting, tail tests, balance admission, and refusal errors
are identical to the allocating `prepare*`, `apply*`, and
`integrate_populations*` entry points (which delegate directly to the same
in-place implementation). Invalid parameter pre-checks leave the existing plan
unchanged; a mid-preparation failure clears the plan's logical `node_count` to
zero (retaining allocated buffer capacity) so a half-built plan cannot be
applied.


## Work-conjugate constrained subspaces

`subspace::LinearSubspace` admits the original physical lift N using the original
homogeneous constraint rows A, positive coordinate scales S, the represented
A*N residual, and the scaled column Gram matrix. Explicit dimensions and
bounded cancellation precede publication. Independent-row rank and nullspace
completeness remain with the original factorization/domain owner; this module
does not replace QR or select a rank.

The immutable map supplies physical displacements N*z, work-conjugate forces
N^T*f, and full N^T*L*N operators using the shared double-double arithmetic.
Signed and nonsymmetric stiffness/damping survive unchanged. A separate
symmetric-input congruence requires exact original symmetry and evaluates each
paired entry once. Fully locked and empty spaces retain their exact empty
reduced operators; unrepresentable products refuse instead of losing work.

Eight native G0/G1/G3 regressions cover analytical geared energies and modal
ratios, virtual work and reaction annihilation, signed row rescaling, gyroscopic
and negative stiffness, full/locked/empty spaces, admission, range loss and
cancellation. They execute this production source with the original fs-math
owner. Full workspace and native QR integration remain separate checks; these
numerical residual gates are not certified forward-error enclosures.
