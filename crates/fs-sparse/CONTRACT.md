# CONTRACT: fs-sparse

## Purpose and layer
Sparse matrix formats (CSR, BSR, SELL-C-σ), deterministic COO assembly,
SpMV/SpMM kernels, and pattern algebra (transpose, symmetrize, Gustavson
SpGEMM — the building block of AMG's Galerkin triple product). Layer:
**L1 BEDROCK**. The default numeric core uses only `std`; the off-by-default
`fnx-interop` and `fnp-interop` features add the documented FrankenNetworkx and
FrankenNumpy path dependencies. Plan §6.2.

v1 includes the scalar correctness core plus compact-index CSR, deterministic
sharded CSR/SELL SpMV, tiled parallel COO assembly, blocked SpMM, sparse-SPA
SpGEMM, and a runtime-dispatched x86 AVX2+FMA code-generation capsule. The
ignored release-only roofline harness reports attainment against measured
STREAM and enforces its 85% gate only when `FS_SPARSE_ROOFLINE_GATE=1`;
results are machine-specific, not a universal throughput guarantee.

### Cooperative sparse products

`Csr`, `Bsr`, `Sell`, and `CsrCompact` expose `spmv_with_checkpoint` and
`spmm_with_checkpoint`. They compute directly from each format's storage,
retain runtime AVX2/FMA dispatch and each output's ascending-column fused
accumulation, and use eight-column RHS tiles. Explicit stored zeros retain
their IEEE arithmetic; BSR padding and SELL's unused slots never read the RHS.

The caller's fallible checkpoint can poll a `Cx`, deadline, or work budget.
`APPLY_CHECKPOINT_WORK` bounds the gap to 256 visited row/storage slots,
scalar FMAs, or staged writes, including wide single rows and BSR padding.
Initialization of the output-sized temporary is checked in bounded chunks.
Shape multiplication and buffer lengths are checked before allocation or
callbacks; reservation failure is structured. `SparseApplyError::Interrupted`
preserves the caller's error. Cancellation or an unwinding checkpoint panic
leaves the entire destination, including signed-zero and NaN bits, unchanged.

The final successful checkpoint is the local publication boundary. The
subsequent copy completes without another checkpoint; requests arriving after
that boundary apply to later work. Allocation and that final copy have no
bounded latency claim. These APIs do not mint executor invocation, memory
grant, finalized-run, or root-transaction authority. Existing allocation-free
and parallel products remain available; the wider P0 sparse migration is not
declared complete by these local APIs.

The `checked_apply::tests` G0/G1/G4/G5 battery covers an independent integer
oracle, all four formats, original FMA bits, RHS tails, inert NaN padding,
shape/overflow refusals, zero-work huge RHS counts, wide-row and padded-block
polling, cancellation at every observed checkpoint, and panic atomicity.

### Cooperative sparse assembly

`Coo::assemble_with_checkpoint(SparseBuildLimits, checkpoint)` constructs a
complete canonical CSR with fallible allocation, checked storage/work sizes,
and caller-supplied interruption. Stable counting passes serve populated index
ranges; wide sparse shapes use a stable merge sort whose scratch scales with
staged entries, never the declared column range. Ordinary `Coo::assemble()`
shares this ordering and retains its infallible interface. Both preserve the
original insertion-order duplicate sums, stored zeros and IEEE value behavior.
A few-entry matrix may have `usize::MAX` columns; CSR still requires a
representable row-pointer table.

`SparseBuildLimits` bounds charged work and simultaneously requested new vector
payload bytes, including scratch and output. Construction admits conservative
work and sort storage before allocation, then exact distinct-entry output
storage after sorting. Borrowed input, allocator overhead and excess allocator
capacity are excluded. `SparseBuildError` distinguishes geometry/size overflow,
work and memory refusals, reservation failure and the unchanged callback error.
`BUILD_CHECKPOINT_WORK` bounds traversal, copy and arithmetic gaps to 256 local
work units, including long duplicate runs, sort merges and empty rows.

The source remains unchanged on interruption or callback unwinding; only a
complete matrix is returned after the final checkpoint. Allocation/deallocation
latency, executor memory authority, task draining and root-invocation publication
are outside this local API. This advances `frankensim-epic-bedrock-6ys.21.3`;
it does not close the broader sparse Cx migration. The focused
`checked_assembly::tests` compare independent stable-sort construction bits,
wide sparse shapes, resource boundaries and every observed interruption point.

### Cooperative sparse format conversion

`Bsr` and `Sell` expose `from_csr_with_checkpoint` and
`to_csr_with_checkpoint` with the same `SparseBuildLimits` and typed failures
as COO assembly. All source matrices remain unchanged. Complete structures
and maps are returned only after a final checkpoint, with original column
order, explicit zeros, signed-zero and NaN payload bits intact.

BSR discovers block columns by bounded stable merges and in-place duplicate
compaction, without a column-sized table or quadratic insertion shifts. Its
sort and binary-search work bounds precede the associated allocations. Exact
block padding, the occupancy mask and retained index capacity count toward
storage admission. Reverse conversion polls even through empty padding;
only occupied slots become CSR entries.

SELL stably orders rows within each declared sorting window, preserving the
original row order on ties. Bounded merge sorting, metadata initialization,
padding initialization and entry copies all poll. The exact padded layout is
admitted before allocating values and column indices. Reverse conversion uses
flat output buffers and the inverse row placement, avoiding per-row vectors
and ignoring unused padding. Ordinary `Sell::to_csr` shares that flat path.

Focused BSR/SELL tests compare the existing layouts and independent expected
row order, exercise huge sparse column dimensions, empty axes, asymmetric
blocks and ragged slices, refuse padding/storage/work limits, and interrupt
every observed construction checkpoint. The assembly API's local authority
and allocation-latency boundaries also apply to these conversions.

### Cooperative tiled FEM finalization

`assemble_banded_tiles_with_checkpoint` consumes borrowed row-banded tile
views and returns canonical CSR through the same local limits and typed
refusals as checked COO construction. It validates the complete row partition,
tile band counts, triplet array lengths and index ranges. Empty bands are
allowed. Row bucketing visits tiles and their entries in input order; bounded
stable column sorting and duplicate reduction preserve that order, stored
zeros and IEEE value behavior. No flat COO copy or column-sized table is used.

Storage admission includes both row tables, staged buckets and indices,
one reusable largest-row sort buffer, and exact distinct-entry output.
The scatter cursors become the final CSR row pointers. Conservative work is
admitted before row/bucket allocation, and all traversal, initialization,
sorting and reduction phases poll, including empty rows and empty bands.
Borrowed tiles stay unchanged on refusal or callback unwinding; the complete
matrix is returned only after its final checkpoint. Finalization runs on the
calling thread; tile producers can remain parallel. Allocation latency and
executor/root-publication authority remain outside this local API.

Four focused tests cover literal numerical layouts, tile-order-sensitive
sums and IEEE bits, malformed ingestion, work/storage boundaries, overflow,
empty work, every observed interruption point and callback-unwind atomicity.

## Public types and semantics
- `Coo` — triplet staging; duplicates ACCUMULATE (FEM element-assembly
  contract). `assemble()` produces canonical CSR.
- `Csr` — the canonical format. INVARIANT: within each row, columns are
  strictly ascending, no duplicates. Every constructor establishes this
  (`from_parts` validates and panics otherwise); every algorithm may rely on
  it. `try_from_parts_with_checkpoint` validates the same invariant without a
  panic and invokes a caller callback once per row and stored column, allowing
  cancellation-aware callers without adding an executor dependency. `row(r)`
  doubles as the graph neighbor view (CSR IS the adjacency structure). `spmv`,
  `spmm` (dense row-major right-hand sides), `to_dense` (oracle use),
  `identity`, `get`.
- `Bsr` — block CSR with fixed r×c blocks for FEM vector unknowns.
  `from_csr` requires divisible dimensions (padding is a modeling decision,
  never invented by a conversion). `to_csr` drops only unoccupied padding,
  preserving explicitly stored zeros.
- `Sell` — SELL-C-σ, stable-sorted by descending row length within σ-row
  windows, lane-fastest layout. Stores TRUE per-row lengths; pad slots exist
  physically but are never read. `Sell::from_csr` returns `Result` and refuses
  zero chunk height or unrepresentable sorting/storage geometry through
  `SellError`; `to_csr` is bitwise lossless.
- `ops::{transpose, symmetrize, spgemm, spgemm_sparse_spa}` — pattern
  algebra on canonical CSR. `spgemm` is the dense-SPA reference path;
  `spgemm_sparse_spa` uses a per-row BTree accumulator for very wide products
  without O(ncols) scratch, while preserving the reference accumulation order
  and ascending-column output.
- `interop::{csr_to_graph_snapshot, graph_snapshot_to_csr, WEIGHT_KEY,
  InteropError}` (feature `fnx-interop`, bead gtql) — FrankenNetworkx bridge.
  `Csr → GraphSnapshot`: square adjacency only (else `NotSquare`); node `i` ⇄
  key `"i"`, stored `(r, c, v)` ⇄ directed `EdgeSnapshot` `r→c` with weight `v`
  under `WEIGHT_KEY`, emitted in canonical row-major/ascending-column order.
  `GraphSnapshot → Csr`: nodes map to indices BY ORDER (keys may be arbitrary
  strings), weights read from `WEIGHT_KEY` (`Float`/`Int` coerced, else `1.0`),
  parallel `(r, c)` edges SUM (multigraph → simple). Necessarily COPIES (fnx's
  `Graph` is string-keyed and owned — no zero-copy path; the honest deviation
  from "wrap, do not copy"). Round-trip `Csr → snapshot → Csr` is the identity,
  bitwise on values.
- `precond::{Precond, IdentityPrecond, Chebyshev, Ilu0/ilu0/IluBreakdown,
  SaAmg, NodalAmg, pcg/PcgReport, lambda_max_estimate, spectral_radius_upper_bound}`
  — the solver-stack toolkit.
  `ilu0_controlled` and `Ilu0::apply_controlled` preserve caller checkpoint
  errors and poll within long sparse rows, at most 256 scalar operations apart.
  Factorization stores one flat copy of the original CSR pattern and values,
  without per-elimination row clones; inverse application allocates nothing.
  Missing/zero pivots, nonfinite source coefficients and nonfinite arithmetic
  refuse without shifting the physical matrix. An incomplete-pivot breakdown
  does not establish singularity of the original operator. Failed inverse
  output is scratch and must be discarded or replaced by caller policy.
  The focused preconditioner battery covers nonsymmetric unequal-capacity
  diffusion, original-versus-controlled equality and bounded cancellation.
  `Precond::apply(r, z)` is the operator interface. Chebyshev: degree-k
  three-term recurrence on the band [λmax/α, λmax], with the upper endpoint
  at least the outward-rounded maximum absolute row sum. Deterministic power
  iteration is a heuristic only; its historical 1.1-scaled estimate is retained
  when it gives a wider band. The row-sum bound covers the supplied finite
  coefficients, not symmetry or positive definiteness, which remain caller
  assumptions. ILU(0): zero-fill on the CSR pattern, sequential
  v1, typed `IluBreakdown{row}` (shift-retry is caller policy).
  `ilu0_controlled` and `Ilu0::apply_controlled` expose the same
  ascending-order elimination and substitution with caller checkpoints.
  Flat CSR factors retain O(rows + stored entries) storage and use a row-position
  marker for constant-time update lookup without per-pivot row copies or merge
  rescans. Finite signed pivots remain valid. Missing/zero pivots and nonfinite
  arithmetic retain their original `IluControlledError::Breakdown` row;
  failed reservations return `Capacity` and checkpoint errors remain unchanged.
  Unsafe substitution leaves scratch output for caller fallback. The original
  `ilu0`/`Precond::apply` APIs retain their allocation/nonfinite panic behavior.
  SaAmg:
  symmetric strength graph, whose threshold θ applies to the given matrix and
  is halved on each coarser level (Vaněk, Mandel & Brezina 1996), GREEDY
  INDEX-ORDER aggregation with
  lowest-index tie-breaks (P2 on setup), Jacobi-smoothed prolongator
  (the historical power-estimate weight is retained only when the conservative
  bound proves ω·ρ(D⁻¹A) < 2; otherwise ω targets 4/3 using that bound),
  Galerkin triple product via in-crate SpGEMM,
  V-cycle with Chebyshev smoothing and ILU-PCG coarsest solve;
  NodalAmg: the same construction for several unknowns per node and any number
  of given softest motions, for elasticity the six rigid ones. Whole nodes are
  aggregated by the norms of their blocks, every aggregate keeps the motions made
  orthonormal, the cycle sweeps forward and back by Gauss-Seidel, and a level of
  at most 600 unknowns is factored. It borrows the finest matrix. `None`, not a
  changed matrix, where a diagonal entry is not positive, the levels do not
  shrink or the coarsest is not positive definite. The largest eigenvalue used
  to smooth the prolongation is an estimate, which can cost iterations but not
  symmetry or positivity of the cycle;
  `operator_complexity()` and `level_sizes` are the memory-honesty
  evidence. `pcg` is a REFERENCE driver (solver stack supersedes it).
  Its report recomputes `b - A*x` for the returned iterate; recursive residual
  drift restarts the search without resetting the iteration budget. Norm and
  positive-curvature ratios use exact power-of-two scaling when ordinary
  accumulation would overflow, underflow, or become subnormal. A zero RHS
  converges only with a zero residual, and zero tolerance requires exact
  recomputed zeros. Nonpositive/nonfinite curvature or an unrepresentable
  update stops at the last finite iterate. Matrix and preconditioner SPD
  remain caller obligations; this does not make unrepresentable matrix
  products or solution values representable.
- `direct::{amd_order, DirectOrdering, SymbolicLdlt, LdltFactor, LdltOptions,
  LdltError, Inertia, FactorStats}` (bead frankensim-fsim-sparse-direct-4a38j)
  — sparse symmetric direct factorization P·A·Pᵀ = L·D·Lᵀ. `amd_order` is a
  dependency-free approximate-minimum-degree port (quotient graph,
  element absorption, ADD approximate external degree; deterministic
  smallest-index tie-breaks). `SymbolicLdlt::analyze` validates squareness
  and structural symmetry, orders, builds the elimination tree/postorder and
  per-column L structures, and certifies fundamental supernodes by EXACT
  structure comparison — one analysis serves every same-pattern numeric
  factorization (the (K − σM) shift-ladder contract: factor-per-shift,
  analyze-once; callers batch right-hand sides per shift). `factor` is
  multifrontal: per-supernode dense fronts, extend-add of children's Schur
  updates, and 1×1/2×2 threshold pivoting (Duff–Reid growth bound)
  RESTRICTED to the fully-summed block, which is pattern-preserving because
  supernode columns share identical structure; a column with no acceptable
  pivot DELAYS to its parent front inside the update matrix and is
  eliminated there (`FactorStats::pivots_delayed`). D's block signs yield the
  Sylvester `Inertia` (the spectrum-slicing no-missed-modes primitive);
  `FactorStats` records nnz(L), fill ratio, flops, peak front bytes, pivot
  counts, and max front dimension. `LdltFactor::solve` serves repeated
  right-hand sides.

`LdltFactor::solve_into(rhs, output)` and `solve_in_place(values)` reuse the
same immutable numeric factor without allocating solve buffers or using a
mutable shared cache. The factor prepares one leader per nontrivial permutation
cycle; this retained capacity is included in numeric-payload admission. Each
call applies the permutation in place, visits the original block-then-panel
fused reductions and original 1x1/2x2 diagonal arithmetic, then restores the
original variable order. Independent callers own separate output slices.
The allocating `solve` keeps its gathered arithmetic and reuses one front
buffer across the forward and backward sweeps of each call.

These entries are synchronous, like the original owner. They do not add
mid-solve cancellation, a throughput target, or a cross-ISA qualification.
The existing residual and RHS-scale fixtures now compare allocating, portable
in-place, dispatched in-place and caller-output results bitwise, including
indefinite/delayed pivots. Empty and disconnected factors are covered.
The native x86-64 unit suite passed on FMA and portable dispatch hosts,
including these solve paths.

## Invariants
IRP M1.5-W1 extends the direct owner with `DirectOrdering::NestedDissection`
and `ordering_nd::{NdOptions, NdOrdering, SeparatorTree}`. AMD remains the
default in consumers. `nd_order` performs deterministic heavy-edge matching,
balanced bisection, locked-move FM passes with best-prefix rollback, and an
explicit vertex cover of cut edges. Original-index ties are stable; AMD orders
leaves and separators. `nd_order_with_coordinates` and
`SymbolicLdlt::analyze_with_coordinates` optionally use finite, supplied xyz
coordinates for longest-axis geometric bisection instead. No coordinates are
invented. Separator trees retain original vertex ids; all left/right edges
must be absent after removing the corresponding separator. Expander/complete
subproblems without a useful split fall back to AMD, with no separator claim.
No universal fill superiority over AMD is claimed. George1973,
doi:10.1137/0710032 is the nested-dissection reference; the three-dimensional
30^3/45^3/60^3 comparison is an executable fixture gate, pending native proof.

`LdltOptions.max_factor_bytes` is optional numeric-payload admission. The
existing factor refuses `FactorBudget` from `estimated_factor_bytes()` BEFORE
numeric allocation. Before each front allocation it checks actual dimensions
again, so delayed pivots cannot silently exceed the cap. This conservative
payload bound covers factor, fronts, live updates and numeric scratch; it is
not an OS RSS/allocator-overhead or symbolic-construction memory guarantee.
`symbolic_bytes`, `estimated_flops` and `FactorStats.peak_factor_bytes` disclose
retained symbolic payload, no-delay work estimate and conservative numeric
peak respectively. Numeric arithmetic, AMD permutation and the pre-existing fill/pivot
statistics remain unchanged. Tests `nested_dissection` cover permutation,
separator separation/order, repeat identity, leaf/coordinate refusals, exact
budget cap versus cap+1, five-shift analytic 3-D inertia and release-only fill
growth. These new gates have not yet run centrally.

1. **Cross-format bitwise SpMV equality**: CSR, BSR, and SELL SpMV produce
   BIT-IDENTICAL outputs. Mechanism: every kernel accumulates each row in
   ascending-global-column order with fused `mul_add` from a +0.0 start; BSR
   fill zeros are provably inert (a fused `0·x + acc` is exactly `acc`, and
   `acc` cannot become −0.0 from a +0.0 start under round-to-nearest); SELL
   never reads pads. Tested on FEM, random, and skewed fixtures.
2. **Assembly canonicalization**: `Coo::assemble` output is a pure function
   of the triplet multiset ordered by (row, col, insertion sequence) —
   stream/tile interleavings that preserve each (row, col)'s own contribution
   order produce bitwise-identical matrices (tested with shuffled streams).
   Contribution order within one (row, col) pair is LOGICAL identity (e.g.
   element id); callers parallelizing assembly must preserve it.
3. `spmm` output equals column-by-column `spmv` bitwise (tested).
4. `transpose` is a bitwise involution: `(Aᵀ)ᵀ = A` exactly; values are
   moved, never recomputed.
5. `symmetrize` output is bitwise symmetric (`Sᵀ = S` exactly; IEEE
   `midpoint` commutes) and fixes symmetric inputs.
6. `spgemm(A, I) = A` and `spgemm(I, A) = A` bitwise; contributions to each
   C[i][j] accumulate in ascending-k order (deterministic).
7. `spgemm_sparse_spa(A, B) = spgemm(A, B)` bitwise on tested random and
   very-wide products; it changes accumulator storage only, not numerical
   order or output canonicalization.
8. Preconditioner setup and solves are rerun-deterministic BITWISE
   (hierarchy shapes, iteration counts, and solutions — tested). Chebyshev's
   band and AMG's Jacobi relaxation use an outward-rounded absolute-row-sum
   bound, so a dominant eigenspace missed by the fixed power seed cannot
   make their spectral admission unsafe. Focused adversarial tests exercise
   that missed-mode failure and extreme power-normalization scales.
9. AMG on 2D Poisson: near-grid-independent PCG iterations (32² vs 64²
   within a tested band), operator complexity < 2, and the anisotropic
   ε = 1e-3 fixture converges (tested). On 3D Poisson (16³ and 24³) the
   complexity also stays < 2 and the coarsest level has at most 64 unknowns
   (tested). Before 2026-12-22 one threshold served every level: the 24³
   hierarchy held 3.4 times the matrix's entries, the 16³ one stopped at 514
   unknowns, and a 134,400-cell cooling-cht duct reached 7.6.

## Error model
Structural violations panic with structured messages: out-of-range COO
indices, non-canonical `from_parts` input, dimension mismatches in
spmv/spmm/spgemm/symmetrize, indivisible BSR block shapes. These are
programmer errors; silently proceeding would void determinism claims. Most
kernels use std's allocation behavior; controlled ILU reserves all factor and
marker storage fallibly and returns typed `Capacity`. The checkpointed CSR constructor
instead returns `Ok(None)` for malformed canonical parts and passes through a
caller checkpoint error as `Err`. SELL tuning parameters are a separate typed
admission boundary: `Sell::from_csr` returns `SellError::InvalidChunkHeight`
or `SellError::GeometryOverflow` without arithmetic or indexing panics.
The direct-factorization stages refuse through typed `LdltError` variants
carrying stable `FS-SPARSE-DIRECT-*` display codes: non-square input,
structurally asymmetric patterns (with a witness entry), non-finite values,
symbolic/numeric pattern mismatch, invalid options, and pivot breakdown.
Pivot breakdown REFUSES rather than perturbing — a perturbed D would corrupt
the inertia count downstream certification treats as authority.

## Determinism class
**Bit-deterministic cross-ISA by construction**: kernels are fixed-order
+, ×, mul_add with no libm or data-dependent reassociation; parallel assembly
and sharded kernels preserve their serial twins' logical accumulation order.
Evidence: the conformance battery (three-matrix zoo × three formats ×
transpose/symmetrize/SpGEMM) folds all output bits into FNV-64 golden hash
`0xbcf5_52b6_c5bf_aed6`, recorded on aarch64-apple (M4 Pro) and verified
identical on x86-64 (Threadripper), remains unchanged. The preconditioner
battery's historical pin `0x752f_215a_26e3_2fea` predates the conservative
spectral admission. Safer coarse-level bands change the AMG trajectory and
solution bits while retaining the numerical convergence checks. That old pin
is deliberately unchanged and currently fails; re-admitting a replacement
requires the golden-evidence policy's reference-ISA runs. Single-machine
regressions and repeatability do not establish fresh cross-ISA evidence for
the repaired preconditioners.

## Cancellation behavior
The serial and `std`-threaded numeric kernels do not accept an asupersync `Cx`
and are uninterruptible once called. Scoped parallel lanes join/drain their
workers before returning. After top-level shape checks,
`Csr::try_from_parts_with_checkpoint` invokes a caller checkpoint once per row
and once per visited stored column. Checkpointed ILU setup and substitution
poll between at most 256 visited numerical entries/row steps and bounded copy
chunks. Allocation itself is not preemptible. A setup refusal returns no factor;
interrupted or numerically unsafe substitution leaves incomplete output that
must be discarded or overwritten, while the factor remains reusable.
No bounded-latency cancellation claim is made for SpMV, SpMM, SpGEMM, parallel
assembly, or the other preconditioners.

## Unsafe boundary
One registered capsule exists at `src/fma/mod.rs`, with its calling invariants
recorded in `src/fma/SAFETY.md` and `unsafe-capsules.json`. On x86-64, safe
dispatchers verify AVX2+FMA support before calling private `#[target_feature]`
functions; the unsafe scope is the target-feature calling contract, while the
kernel bodies remain safe slice arithmetic. Workspace-level `unsafe_code =
"deny"` remains in force outside that module-local capsule.

## Feature flags
- `fnx-interop` (default OFF) — pulls the optional `fnx-classes` + `fnx-runtime`
  path deps and enables the `interop` module (Csr ⇄ FrankenNetworkx
  `GraphSnapshot`). Off by default so the L1 crate stays dependency-lean; the
  numeric core never pulls a constellation crate.
- `fnp-interop` (default OFF) — pulls the optional `fnp-ufunc` + `fnp-dtype`
  path deps and enables the `interop_fnp` module (Csr ⇄ FrankenNumpy
  `UFuncArray`). Same dependency-lean rationale.

## Conformance tests
`tests/conformance.rs`: cross-format bitwise battery + golden hash. In-crate
suites: assembly canonicalization + stream-order invariance, SpMV vs dense
oracle, linearity, adversarial patterns (empty rows, dense row, single
column, empty matrix), BSR/SELL round-trips, SELL padding economics,
SELL hostile worker/chunk-height admission and checked geometry refusal,
checkpointed CSR publication and malformed canonical-part refusal,
transpose involution, symmetrize bitwise symmetry, SpGEMM vs dense oracle +
Laplacian-square pattern sanity, sparse-SPA SpGEMM vs dense-SPA reference on
random and 2e6-column-wide products, structured rejections. Any
reimplementation must pass the conformance battery bit-for-bit.
Bead 4nh8 adds 600 shrink-armed generated 8×8 cases (seed `0x5A_5001`): up
to 64 integer COO triplets, including duplicates and stored zeros, are applied
to an integer vector through CSR, BSR 4×4, and SELL-C-σ `(8, 32)` and compared
bitwise. The fixed cross-ISA golden `0xbcf5_52b6_c5bf_aed6` is unchanged.

Bead 6ys.18.7 adds the cheap structured PR subset through `fs-casebook`: an
exact out-of-order COO assembly KAT with duplicate chains, exact CSR/BSR/SELL
SpMV agreement against an independent literal result, checkpointed canonical
publication plus typed and malformed-input refusals, pinned input digests, and
a disclosed one-bit seeded corruption proving structured failure reporting and
merge-gate refusal. It preserves the aggregate golden and the broader
property, WSBF, preconditioner, release-performance, and cross-ISA lanes as
separate evidence; this subset awards no fresh oracle, performance, nightly,
or dual-ISA claim.

`tests/preconditioner_casebook.rs` adds a structured portable subset for the
preconditioner surface. Canonical frames retain complete CSR storage, right-hand
sides, known solutions, initial output/iterate bits, Chebyshev and AMG setup
options, PCG tolerances and caps, refusal policies, crate/record versions, and
every numerical ceiling. Receipts bind direct-apply and solve bits,
`PcgReport` fields, the Chebyshev band, AMG hierarchy sizes and operator
complexity, independently recomputed residuals, solution deltas and framed
ceilings, and typed or panic refusal observations, and must replay exactly
within one executing build.
The green subset covers one exact dyadic ILU(0) KAT, bounded Chebyshev and
genuine multilevel SA-AMG fixtures, and explicit ILU/Chebyshev admission
failures. A disclosed seeded exact-solution reference mutation must reproduce
one stable red record that `assert_green` refuses. This does not replace or
re-award the retained cross-ISA preconditioner golden. It makes no claim for
large-grid or grid-independent behavior, arbitrary SPD matrices, performance,
cancellation, an independent external oracle, or fresh dual-ISA/full-G5
execution.

`tests/frankenscipy_oracle_casebook.rs` supplies the missing test-only
FrankenScipy sparse baseline. Identical canonical CSR storage is admitted by
`fs-sparse::Csr` and `fsci_sparse::CsrMatrix`; a 4×5 dyadic KAT pins both
outputs bit-for-bit, including an empty-row positive zero. Twelve disclosed
LCG fixtures (root `0x5A25_5A25_D15C_0001`, 84 output rows) compare the fused
FrankenSim path with FrankenScipy's separately rounded matvec under the
declared absolute oracle-agreement bound `32·f64::EPSILON`. Canonical
little-endian frames retain every row pointer, column, value, vector,
implementation/API version, tolerance, and expected KAT bits. The input
frame is sufficient to regenerate both outputs; the passing structured record
retains separate FNV digests of all 84 computed output-bit rows, while any
failing row logs both implementations' exact bits and the full frame. The
input digests are `d7c1b8ae30777f71` (KAT), `735ea2d324e967bc` (seeded), and
`3d1185b7e82a131f` (shape-refusal policy). Seed `0x5A25_0000` flips one
reference bit, producing one replay-identical red record at digest
`323f3591ddcb0d6e` and an `assert_green` refusal. The structural case records
fs-sparse's documented actionable programmer-error panic and FrankenScipy's
typed `IncompatibleShape` refusal, with the fs-sparse output unchanged.
`fsci-sparse` remains a development dependency only; this tranche is central
package-proof pending.

The direct-factorization suites (executed green 2026-08-06, 36 lib + 3
casebook tests): in-crate
`direct::tests` — hand-checked elimination tree; AMD permutation validity on
path/random/grid graphs; the arrow-matrix fill contrast (natural ordering
fills catastrophically, AMD stays linear — the scrambled-ordering guard); SPD
tridiagonal solve + all-positive inertia; the zero-diagonal `[[0,1],[1,0]]`
fixture requiring a 2×2 pivot WITH its mutation control (2×2 disabled ⇒ named
`PivotBreakdown`, proving the path is load-bearing); saddle-point KKT inertia
(3, 2); inertia vs analytic tridiagonal eigenvalue counts across five shifts;
random symmetric + indefinite solve-residual gates at three densities;
bitwise repeat-factorization determinism; symbolic-reuse pattern-mismatch
refusal; named refusals (non-square, asymmetric, non-finite, singular,
invalid options); empty/singleton matrices. `tests/direct_casebook.rs` — the
shift-ladder e2e: one analysis of a 10⁴-unknown grid pencil, five interior
nonsingular shifts factored with JSON-line evidence rows (nnz, fill, flops,
peak front bytes, 1×1/2×2/delayed pivot counts, inertia, solve residual,
timings), every inertia certified against the ANALYTIC grid-Laplacian
eigenvalue counts; an exactly singular shift (σ = 4, an eigenvalue of the
fixture) proving the named refusal; and a bitwise repeat-determinism stage.

## FrankenNumpy interop (bead gtql item c, feature `fnp-interop`)

Scout verdict recorded: fnp-ndarray holds only layout metadata; the
owned array type is `fnp_ufunc::UFuncArray` (owned `Vec<f64>` +
shape), so these are CONVERSIONS by necessity — no zero-copy view
exists into another crate's owned storage; the borrowed views remain
`Csr::row`/`Csr::to_dense` on this side. `csr_to_dense_array`
densifies (O(nrows·ncols), overflow-refused) with unstored entries as
+0.0 — explicit stored zeros are documented lossiness (round trip is
the identity exactly for CSRs without them). `dense_array_to_csr`
accepts rank-2 only, reads the f64 value plane, drops ±0.0, and
REFUSES non-finite entries with their position (fail closed). Off by
default; the L1 core pulls no constellation crate unless opted in.

## No-claim boundaries
- **Performance scope**: `tests/roofline.rs` reports machine-specific STREAM
  attainment and asserts the ≥85% all-core gate only under
  `FS_SPARSE_ROOFLINE_GATE=1`; no every-host throughput guarantee is made.
  Software-prefetch/autotuner integration and fs-tilelang-generated bodies are
  not present. The shipped x86 acceleration is runtime AVX2+FMA codegen for the
  existing fixed-order bodies.
- BSR `to_csr` is only structurally lossless for matrices without stored
  exact-zero values (fill is dropped by value test); the dense expansion is
  always bitwise faithful.
- `spgemm_sparse_spa` is a deterministic scalar BTree-accumulator path, not a
  tuned hash-SPA throughput path; wide-matrix memory shape is improved, but no
  speedup claim is made.
- ILU(0) is sequential (level scheduling recorded); IC(0)-specific
  symmetric storage is unclaimed (ILU covers SPD use). AMG coarsest solve is
  ILU-PCG (dense direct coarse solve joins solver-stack integration).
  No 1e8-DOF scaling claims yet (release-mode scaling lane).
- **Direct-factorization scope** (`direct` module): pivoting is restricted
  to each front's fully-summed block, with DELAYED-PIVOT migration to the
  parent front when no acceptable pivot exists (the MA57/MUMPS mechanism;
  tested on exactly-zero-diagonal shifted fixtures that width-1 supernodes
  cannot pivot locally). This is robustness machinery, not a formal
  backward-stability theorem for adversarial indefinite matrices; the
  Duff–Reid growth bound (`pivot_threshold`) is the stability knob. A column
  that remains unpivotable at a ROOT front refuses (`PivotBreakdown`) —
  demonstrated on an exactly singular shift (a grid-Laplacian eigenvalue),
  where refusing is mandatory because a perturbed factorization would
  fabricate an inertia certificate. Numeric values are read from the row of
  the eliminated column; the input contract is a numerically symmetric
  matrix (only structural symmetry is verified). Inertia never reports zero
  eigenvalues: numerically singular pivots refuse instead. `FactorStats`
  reports ACTUAL nnz(L)/fill (delays add fill beyond the symbolic
  prediction, which `SymbolicLdlt::nnz_l` still states for the no-delay
  case). AMD v1 omits supervariable merging and dense-row handling
  (ordering QUALITY/SPEED boundaries, never correctness). Sequential only;
  no unsymmetric multifrontal, no out-of-core, no GPU, no refactorization
  with modified values in place. Determinism is bitwise across repeat runs
  on one host (tested); cross-ISA goldens are not yet recorded for this
  module.
- **Interop scope**: `fnx-interop` copies between square CSR adjacency and the
  owned `GraphSnapshot`; `fnp-interop` converts between CSR and the owned dense
  `UFuncArray`, requiring O(nrows·ncols) memory when densifying and losing the
  distinction between explicit and unstored ±0.0. `Csr::row` remains the
  borrowed sparse neighbor/value view; no zero-copy FrankenNetworkx or
  FrankenNumpy view type is claimed.
- Canonical `Csr`, `Bsr`, and `Sell` use `usize` indices. `CsrCompact` narrows
  column indices to `u32` and refuses dimensions outside that space; compact
  BSR/SELL indices are not claimed.
- The FrankenScipy Casebook proves agreement for its fixed canonical KAT and
  disclosed seeded finite fixture family. It does not establish Python SciPy
  execution, arbitrary-matrix equivalence, performance parity, fresh
  dual-ISA execution, or the umbrella's full G5 sweep. The `32·EPSILON`
  margin is an absolute oracle-agreement bound for the fixture's five terms per row and
  `|a_ij|, |x_j| ≤ 1/2`; it is not a dimension-free tolerance for callers.

## Bounded positive-factor spectral reduction

`direct::DirectLimits`, `SymbolicLdlt::analyze_bounded` and
`factor_bounded` add explicit symbolic-entry, graph-work, numeric-work and
frontal-dimension limits to the existing native AMD/multifrontal algorithms.
Numeric payload is separately limited by `LdltOptions::max_factor_bytes`.
Fill and widened fronts are admitted before their allocations. Cancellation
is polled during graph traversal, between fronts and numeric pivots, and
before publication; no partial symbolic object or factor is returned.
The legacy entry points retain their existing arithmetic and default limits.
The bounded analysis entry supports AMD and natural ordering; nested
dissection requires a future matching owner budget and currently refuses.

`direct::positive::PositiveWhitening` admits a complete positive scalar-pivot
factor and exposes transpose-consistent actions for
S = Pᵀ L⁻ᵀ D⁻¹/². It refuses negative/non-finite pivots and every 2×2 D block;
callers prepare this lane with `allow_2x2: false`. There is no diagonal
regularization. The actions need caller-owned O(n) workspace and O(nnz(L))
arithmetic, preserve original variable order at the physical boundary, and
reuse the registered native-FMA dispatch. Cancellation/failure makes an action's
output unspecified; it must not be published. The factor remains immutable.

This is a bounded sparse-factor route, not a guarantee of cheap fill for
arbitrary meshes. Work counters and payload estimates are local resource
admission, not elapsed-time, process-RSS, interval-positivity or spectral
completeness certificates. The native tests cover Sᵀ A S, full inverse parity,
permutations, positive-block refusal, cancellation, work/fill refusal and
portable/dispatched bit identity.

## Sharded canonical CSR products and bulk SoA COO staging

`Csr::spmv_sharded` partitions canonical CSR rows into nnz-balanced contiguous
shards via `Csr::shard_bounds`, writes disjoint `y` slices with `split_at_mut`
(zero staging allocation), and dispatches each shard through the registered
AVX2/FMA capsule so results are bit-identical to `Csr::spmv` at every worker
count. `Csr::spmv_sharded`, `CsrCompact::spmv_sharded`,
`Sell::spmv_chunked_sharded`, and `Coo::assemble_parallel` fast-path
single-worker requests directly onto their serial kernels with zero thread
spawn. `Coo::assemble_parallel` and `assemble_banded_tiles` (consuming
per-tile `TripletBand` buffers with zero flat-COO copy) bucket entries per row
in linear time and stably sort each row by column so duplicate accumulation is
bit-identical to `Coo::assemble`. `Coo::extend_soa` appends pre-validated SoA
triplet slices in exact insertion order for tiled assemblers, and
`CsrCompact::spmv_abs` / `Sell::spmv_abs` expose the entrywise absolute-term
action and longest stored row length matching canonical CSR.

`assemble_banded_tiles` validates the complete band partition before spawning
workers, then assigns contiguous band ranges to at most the host's available
parallelism and the matrix row count (with a minimum of one). A single worker
runs on the calling thread; empty bands share these bounded worker ranges.
Workers retain tile/insertion order within each band and their results join in
band order, preserving CSR structure, signed zeros and duplicate-sum bits.
Tests cover extreme band-count scheduling without creating those bands, plus
actual empty bands and order-sensitive duplicate chains. This bounds worker
creation; it does not add cancellation or byte-budget authority to this
ordinary infallible API.
