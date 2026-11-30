# fs-fmm CONTRACT

## Purpose and layer

Layer: L2. Kernel-independent black-box FMM (plan §8.3 [F], bead
tfz.20): the Fong–Darve Chebyshev scheme — every translation operator
is polynomial interpolation, so any kernel smooth away from the
diagonal works unchanged, and accuracy is controlled by one number
(the interpolation order p).

## Public types and semantics

- `Kernel` (trait): `eval(x, y)` — smooth off the diagonal; the
  diagonal convention is the caller's (Laplace3d returns 0 there).
- `Laplace3d`: `1/(4π|x−y|)`.
- `Fmm::new(kernel, points, order, leaf_cap)`: fallible UNIFORM-depth octree
  (depth from N/leaf_cap, empty cells omitted, ancestors registered;
  `leaf_cap` targets uniform-cloud occupancy rather than imposing a strict
  clustered-leaf capacity) —
  on a uniform tree, "adjacent leaves run P2P, first-separated
  ancestors run M2L" partitions every source–target pair EXACTLY ONCE
  (no gap, no double count). `potentials(charges)` runs P2M/M2M
  (anterpolation to p³ Chebyshev grids), M2L (kernel evaluated between
  well-separated same-level grids whose parents are adjacent), L2L/L2P
  and the direct near field. `direct(charges)` is the O(N²) oracle;
  `stats()` the octree ledger row.

## Invariants

1. Accuracy is controlled by p: the order sweep against the direct
   oracle falls monotonically, reaching < 1e-5 relative L2 at p = 7 on
   uniform clouds (fmm-001; curves ledgered).
2. G3 translation invariance: a rigidly shifted cloud reproduces
   potentials to < 1e-9 relative (fmm-002).
3. Scaling: time-vs-N fitted exponent < 1.6 over a 4096→32768
   doubling ladder (fmm-003; O(N log N)-class trend — the 10⁷-point
   wall-clock target is the perf lanes' scope, stated, not silently
   skipped).
4. Determinism: BTree-keyed tree, fixed traversal orders.

## Error model

`FmmError` rejects empty/non-finite/oversized clouds, invalid order or leaf
capacity, charge mismatches/non-finite charges, non-finite kernel output, and
conservative coefficient-slot, cell-pair scan, M2L translation, direct-oracle,
and distribution-aware near-field pair work envelopes before the corresponding
large allocation or pass.
No silent accuracy degradation: the order is explicit at construction and the
battery curves are the evidence. These are admission guarantees, not a claim
that process-level allocator exhaustion is recoverable: `BTreeMap` and several
internal pass buffers still use Rust's infallible allocation APIs after the
request has passed its bounded envelope.

## Determinism class

Bit-deterministic across runs on a platform. Cross-ISA goldens not
yet recorded.

## Cancellation behavior

The current passes are synchronous and do **not** accept a `Cx`, poll
cancellation, or serialize mid-pass resume state. The explicit work envelope
bounds admitted calls, but is not a cancellation-latency claim. Cross-crate
Cx/resume integration is tracked separately under `frankensim-ccmn`.

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None ([F] realized as a standalone crate per the crate-granular
gating rule).

## Conformance tests

`tests/battery.rs`: fmm-001 order sweep vs oracle; fmm-002
translation invariance; fmm-003 scaling trend; invalid geometry, tuning,
charge, and work-envelope refusal.

Completed battery cases emit schema-validated `fs-obs` JSONL under suite
`fs-fmm/battery`. Aggregate identities are `fmm-001` through `fmm-003`, with
distinct `fmm-00N/measurement` companions that retain the order/error/tree,
translation-error, and timing/exponent rows. Their literal input roots are
`0x1001_2026_0708_0001`, `0x1001_2026_0708_0002`, and
`0x1001_2026_0708_0003`; the last root is intentionally replayed independently
for every size in the scaling ladder. Measurements and aggregate verdicts are
emitted before the original terminal assertion, so a failed gate remains an
ordinary Rust test failure as well as a canonical error event.

## No-claim boundaries

- Adaptive trees (U/V/W/X interaction lists) — the uniform-depth
  partition ships; adaptivity is the recorded successor.
- SIMD-batched near field and precomputed M2L tables (perf lanes).
- Gradient outputs (consumers run per-component kernels today;
  a fused gradient pass is follow-up).
- Periodic/boundary-image variants.
- Recoverable allocator exhaustion for internal tree/map/pass buffers. Work is
  bounded before those allocations, but allocator failure remains process-level.
- The `fmm-003/measurement` timing rows are diagnostic observations, not
  portable performance authority; performance claims still require the
  machine-fingerprinted perf lanes and their acceptance bands.
- Retired from v1 (owner decision 2026-09-01, bead frankensim-rc-root-q61wp.25):
  the adaptive kernel-independent (bbFMM) tree that would drive an FMM-accelerated
  vortex particle method is NOT scheduled; the promise is preserved in deferred
  epic frankensim-rc-root-q61wp.43 and un-parks only behind a consumer journey.

## Complex Helmholtz extension (IRP M2.5-W5a)

`ComplexKernel::eval -> fs_math::c64::C64` and `FmmC64` provide complex charges
and potentials. The existing real `Kernel`, `Laplace3d` and `Fmm` arithmetic is
unchanged. The complex engine reuses the existing uniform-depth tree builder
at order 2, which allocates no expansion coefficients, then applies its own
order-dependent admission and complex passes. It uses the same exactly-once
near/far pair partition. `direct` remains a separate, bounded quadratic oracle;
`potentials` never falls back to it.

`FmmC64::near_field_blocks()` borrows each nonempty leaf's original point
indices in deterministic tree order. The blocks partition all input indices
exactly once. Callers can split these lists to build bounded local
preconditioners; the method adds no kernel evaluation or change to the pair
partition. The `near_blocks_partition_indices_in_fixed_order` unit test checks
this partition directly; BEM exercises it through block-Jacobi solves.

The outgoing convention is `exp(-i omega t)`, `G=exp(ikr)/(4 pi r)`, matching
`fs-bem::helmholtz`. Shipped kernels are `HelmholtzSingle`, `HelmholtzDouble`
(`dG/dn_y`), `HelmholtzAdjointDouble` (`dG/dn_x`), `HelmholtzGradient` (one
Cartesian `grad_x G` component), and `HelmholtzHypersingular` (the mixed normal
derivative **away from the diagonal**). Self terms, jumps, finite parts and
singular/near-panel quadrature remain BEM's responsibility. These point kernels
alone are not a complete Burton–Miller panel operator.

Double/adjoint/mixed constructors accept one unit normal per point, squared
norm tolerance `1e-12`. Source normals weight three P2M charge fields; target
normals contract three L2P fields. Normals are not interpolated or evaluated at
synthetic grid points. No automatic normalization changes caller geometry.
All new kernel and interpolation transcendentals use `fs_math::det`; inherited
tree-depth selection still uses the real builder's platform `ln`. The existing
real interpolation and Laplace `powi` remain untouched. The claim is repeated
execution on the same platform/profile, without a new cross-ISA claim.

The requested interpolation-order ladder is `4,6,8,10,12` against the complex
direct oracle for root-box `kD=1,5,10` (D includes the builder's `1e-9` padding).
`helmholtz_order_for` conservatively recommends p=12 only within `kD<=10` and
`1e-6<=tol<1`. Higher kD or tighter requested tolerances return the named
`FmmError::HelmholtzRegime`, route `M2.5-W5b`. Actual Helmholtz constructors
also enforce the kD ceiling. Generic custom kernels must report their
Helmholtz wavenumber through `ComplexKernel::wavenumber` when applicable.
Explicit lower p values are diagnostic approximations. The order selector is
an empirically tested domain recommendation, **not** a universal relative-error
certificate for arbitrary charge cancellation or untested point distributions.
Consumers needing such a certificate must independently bound their operator
error; this extension does not mint that authority. The new numeric ladders
remain pending central native verification until the bead's run receipt exists.

`MAX_COMPLEX_COEFFICIENT_SLOTS=MAX_COEFFICIENT_SLOTS/2` keeps the original byte
budget. Admission counts source and target channels, every actual tree cell,
and two extra cells for transient coefficient buffers. M2L work counts actual
interaction pairs times `p^6` times source/target channel counts, with the
existing `MAX_TRANSLATION_WORK` ceiling. Tree/cell-pair/point/near-field caps
remain in force. This avoids the real path's overly conservative M2L estimate
rejecting p=12 even on a small sparse tree.

`MAX_TRANSLATION_WORK` is 8e9 multiply-adds per pass, double the v1 4e9.
- The 20480-panel (icosphere-5) sphere at order 6 is the finest rung of both
  the impedance sphere series and the routed band bake. It counts 4000005504
  for the whole pass.
- The coefficient-slot ceiling is unchanged.
- The directional ladder's slot refusal accumulates retained factors, so it is
  not a near-miss.
- Allocation failure and cancellation boundaries remain as described above.

A caller can declare a different per-pass M2L ceiling with `ComplexBudget`
and the `new_within`, `new_double_within`, `new_adjoint_double_within` and
`new_hypersingular_within` constructors.
- The plain constructors use `ComplexBudget::V1`, which is
  `MAX_TRANSLATION_WORK` and `MAX_COMPLEX_COEFFICIENT_SLOTS`.
- `ComplexBudget::max_coefficient_slots` declares the peak complex
  coefficients in the same way. W5a admission and `set_workers` check it, and
  it changes no bit. `fmm_c64_declared_coefficient_budget` admits exactly the
  counted slots with bit-identical potentials and refuses one less. fs-bem's
  reciprocity twins (orders p + 2 and p + 4) need it on the finest routed
  spheres (.105).
- A larger budget is a longer uncancellable pass, chosen explicitly. The
  81920-panel (icosphere-6) sphere at order 6 counts roughly four times the
  icosphere-5 pass.
- Admission still counts every multiply-add, and the budget changes no bit.
  `fmm_c64_declared_translation_budget` admits exactly the counted work, with
  bit-identical potentials, and refuses one less.
- The directional route's whole-request W5a delegation uses
  `DirectionalOptions::w5a_budget`, which defaults to `V1`.

M2L evaluates each kernel block once per same-level cell offset. Same-level
Chebyshev grids are translates, so a translation-invariant operator has one
block per `(level, offset)`. Every shipped Helmholtz operator is
translation-invariant; a custom scalar kernel qualifies only through
`ComplexKernel::translation_invariant`.
- Each target-node row of the block is evaluated once and applied to every
  pair in the group.
- The application is a contiguous complex dot product: unfused IEEE products,
  summed in four fixed partial sums. It is bit-identical across ISAs and avoids
  one libm `fma` call per term on targets without FMA.
- On x86-64 CPUs with AVX2, a registered capsule (`complex/avx2`) runs the same
  body four lanes wide instead of two. AVX2 enables no FMA, and no multiply is
  fused, so the bits are unchanged. `avx2_dot_capsule_is_bitwise_the_portable_body`
  pins this.
- Work admission still counts every multiply-add.
- `stats()` reports `m2l_kernel_blocks` beside `m2l_pairs`.

`shared_m2l_blocks_match_per_pair_evaluation_g1` compares sharing against
per-pair evaluation for the single, double, adjoint and mixed operators. They
agree within 1e-12 of the largest potential. An opted-out kernel keeps one
group per pair.

`FmmC64::cache_near_field(max_bytes)` evaluates every adjacent-leaf pair once,
in the order `potentials` consumes them, and reuses the values on later
passes.
- The values are the same `pair` evaluations, so potentials are bit-identical.
- A cache over `max_bytes` (an inclusive cap), or one that cannot be reserved,
  refuses with `WorkEnvelopeExceeded` and leaves the engine uncached.
- The directional route refuses: it owns a different near partition.
- `stats()` reports `near_cache_bytes`.
- `near_field_cache_is_bitwise_and_budgeted_g0` checks bitwise equality and the
  cap / cap-1 boundary.

`FmmC64::set_workers(n)` declares worker threads for the non-directional
passes; one worker (the default) runs the serial pass unchanged.
- Every coefficient and output receives the serial operations in the serial
  order, so potentials are bit-identical for every count:
  - upward and downward passes split each level's cells;
  - M2L splits target cells, and each worker applies the translation groups
    in their fixed order to its own targets;
  - leaves accumulate their own points, using near-cache offsets in the
    serial order.
- A non-finite M2L block reports the serial path's first error.
- Each extra worker's M2L kernel row is charged to the coefficient-slot
  envelope; a refused declaration keeps the previous one.
- On the directional route the same declaration runs the M2L stage and the
  direct near pass (pexfp.111); its upward and downward passes stay serial.
  - M2L groups pairs by target expansion. Workers own whole target
    expansions, and each local receives its pairs in pair order through one
    `translate` helper shared with the serial loop.
  - The near pass groups pairs by target leaf. A target starts from its
    far-field value and adds its pairs in near-list, then source, order.
  - A refusal is the lowest-index failing pair's, which is the serial error.
  - `dfmm_declared_workers_leave_every_potential_bitwise` covers four kernel
    kinds at 2/3/16/4096 workers. On 20480 sphere points (mixed, k = 5,
    tolerance 1e-4) one pass took 41.6 s serial and 6.3 s on 16 workers.
- `Kernel` and `ComplexKernel` are `Sync` so that workers can share the
  engine.
- `declared_workers_leave_potentials_bitwise_g0` covers five operator shapes
  with no cache, the near cache, the row cache and both, at 1, 2, 3, 7 and
  300 workers.

`FmmC64::cache_m2l_rows(max_bytes)` evaluates each translation group's M2L
kernel rows once, on the declared workers, and both passes reuse them.
- They are the same `block` evaluations, so potentials are bit-identical.
- A cache over `max_bytes` (an inclusive cap) or one that cannot be reserved
  refuses with `WorkEnvelopeExceeded`.
- A non-finite row refuses with the passes' own first error.
- The directional route refuses.
- On every refusal the engine stays uncached.
- `stats()` reports `m2l_cache_bytes`.

`FmmC64::far_potentials` runs the same upward, M2L and downward passes as
`potentials`, with their order and bits, and omits the adjacent-leaf direct
sum. `near_field_neighbor_leaves` names, for each leaf of `near_field_blocks`
and in that order, the ascending leaves its points pair with in that sum,
itself included; `leaf_box_size` is their side. These are exactly the omitted
pairs, so a consumer can supply its own near field, such as panel quadrature,
consistently with the far pass.
- `new_far_field_within` (scalar) and `new_double_far_field_within` build an
  engine whose consumer supplies that near field. The direct sum is never run,
  so its pair work is not charged against `MAX_NEAR_FIELD_PAIR_WORK`; every
  other admission is unchanged. Such an engine's `potentials` and
  `cache_near_field` refuse with `ComplexRequest`.
- The directional route refuses `far_potentials` and names no leaves: it owns a
  different pair partition.
- `far_field_route_omits_exactly_the_named_near_pairs_g0` checks, for the
  scalar and double layers on a four-level tree: far-field engine bits equal
  the full engine's far pass; far plus the named pairs equals `potentials`
  within 1e-13; the named pairs count equals the near-field cache; workers
  1, 2, 5 and 300 are bitwise. `far_field_route_is_not_charged_the_direct_sum_it_never_runs_g0`
  builds a 20000-point cloud whose direct sum the full constructor refuses.

`tests/battery.rs` includes `battery/helmholtz.rs` in the existing test target.
It emits fs-obs JSONL rows for the single/double order ladders, adjoint/gradient/
mixed checks, `1e-12` translation, high-kD refusal (including an unguarded
test-only p12 failure), coefficient cap/cap+1 and bitwise replay. Unit tests
independently finite-difference the single-layer kernel to check all derivative
signs, check analytic outgoing phase, and check pair partition and input errors.
`laplace_bitwise_unchanged` freezes the original real operation-tree source at
`ee8e613806eaa9ac3979a8b139af5e1528b699d5`; it is a source guard, not a fabricated
historical runtime golden. Existing fmm-001..003 stay intact. Native comparison
against a baseline run is still required to claim historic measurement identity;
elapsed timing rows are diagnostic and cannot be bitwise reproducibility claims.

## Directional Helmholtz extension (IRP M2.5-W5b)

`FmmC64::new_directional` and the normal-layer constructors
`new_double_directional`, `new_adjoint_double_directional`, and
`new_hypersingular_directional` preserve the existing `potentials`, `direct`,
`near_field_blocks` and `stats` interface. They reuse W5a's Cartesian kernel
channels, normal factoring, Chebyshev nodes/barycentric weights, and exact point
near field. No BEM self term or quadrature is introduced. Entire requests with
root kD below `low_freq_threshold` delegate to W5a without changing its operation
tree. The frozen real source-operation-tree fingerprint remains unchanged.

High-frequency pairs use cube-face angular bins with resolution proportional
to cell k*side. Only levels with active interactions or nested bases admit an
angular grid; unused coarser levels store no cones or expansions. Each accepted
pair uses the nearest quantized direction u and the centered factorization
`exp(ik u.(x-c_t)) K_u(x,y) exp(-ik u.(y-c_s))`. K_u is interpolated at the
existing tensor Chebyshev grids. Upward and downward transfers include the
phase difference between a parent direction and its nearest child direction.
Zero-direction transfers retain the ordinary low-frequency arithmetic.
This is the nested plane-wave interpolation of Messner, Schanz & Darve (2012),
doi:10.1016/j.jcp.2011.09.027, and Borm & Melenk, arXiv:1510.07189 section 2.2.

Repeated translation offsets share compressed demodulated M2L blocks. Full
residual pivoting forms low-rank factors until the entire grid block's relative
Frobenius residual meets `compression_tolerance` (default 0.01 times the
requested tolerance). Pivots break ties by lowest index; coefficient/work
budgets include stored factors, residual-matrix scratch and rank vectors.
`max_rank` is explicit, capped at 1728; exhaustion is a named refusal. The
three-rung diagonal singular-value oracle independently checks rank, residual,
rescaling and exact cap boundaries. This rounded matrix residual is not an
interval enclosure or a global field-error certificate. One-use blocks retain
uncompressed matrix-free tensor M2L rather than paying for unused compression.
`ComplexKernel::translation_invariant` defaults to false; only declared
translation-invariant kernels share offset blocks. Normal channels and the
shipped single/gradient kernels have that property.

Directional Cartesian gradients preserve the exact affine factor
`d_axis G = (x_axis-y_axis) G'(r)/r`. `ComplexKernel::helmholtz_gradient`
declares this analytic identity (default `None` for custom kernels). The
directional owner interpolates the shared radial remainder with two diagonal
source/target moment channels, anchored at the root lower coordinate to avoid
large absolute-coordinate cancellation. The point/direct and exact near-field
owners retain the original derivative kernel. Whole-request low-frequency
delegation also retains the original W5a arithmetic. This uses the same order,
cones and resource caps; additional moment storage/work is admitted normally.
It avoids consuming an interpolation degree on a component's vanishing linear
factor, which otherwise amplifies relative transverse error near an angular
zero. `dfmm_transverse_gradient_retains_coordinate_factor` retains the failing
kD50/p5 case, an axis permutation/translation, and a live unfactored control
that fails the unchanged 1e-3 tolerance; the factored operator must pass.
`dfmm_coplanar_transverse_gradient_is_exactly_zero` checks the exact planar zero.

The dual-tree partition accepts equal-size cells only if center distance >=
4*side and, for directional cells, `3*k*side^2 <= distance-sqrt(3)*side`.
Unaccepted pairs descend both trees. At leaves they use the exact point
kernel, with self excluded by index. Every pair occurs exactly once; the
partition unit test checks all point pairs independently. There is no global
direct fallback to hide a cap or unqualified regime.

`DirectionalOptions` makes tolerance, order, angular resolution, low-frequency
threshold, leaf capacity, compression tolerance/rank and active-level cone cap
explicit. The parameter
indicator 4^-p selects minimum orders 5/9/12 for tolerances 1e-3/1e-5/1e-7.
It is an interpolation design indicator, not a measured or rigorous relative
error certificate for arbitrary charge cancellation or custom kernels.
`DirectionalAccuracy` refuses tighter requests than the implemented order
range or a request whose supplied order is below that selector. Native oracle
ladders remain the accuracy authority on their declared domains.

The existing point, near-pair, cell-pair scan and per-pass translation
ceilings are retained. Directional work admission counts actual M2L channel
products (compressed or tensor), interlevel transfers and leaf interpolation
before complex pass allocation. Storage accounts for source and target
active cone sets, retained factors and transient coefficients/matrices.

Three directional envelopes are caller-declared in `DirectionalOptions`.
`for_tolerance` sets each to its v1 ceiling, so the defaults refuse exactly
what v1 refused.
- `max_coefficient_slots` (C64 units) bounds that storage. The default is
  `MAX_COMPLEX_COEFFICIENT_SLOTS`. Any positive value up to
  `MAX_DECLARED_COEFFICIENT_SLOTS` is admitted, so the f64 count and the bytes
  stay representable.
- `max_setup_work` bounds the counted coupling-setup products. The default is
  `MAX_TRANSLATION_WORK`. Construction polls no cancellation, so a larger
  budget is a longer uncancellable construction, chosen explicitly.
- `max_near_pairs` bounds the counted near-field point pairs. The route
  caches none, so it also bounds the direct work of every pass. The default
  is `MAX_NEAR_FIELD_PAIR_WORK`; zero is refused. A plan is refused during
  the pair traversal, before any coupling setup
  (`dfmm_declared_near_pair_envelope_is_neutral_and_enforced`: exact count
  admitted, one below refused).
- No budget changes the plan or its arithmetic, only what is admitted.
  `dfmm_declared_envelopes_are_neutral_and_enforced` checks that the widest
  budgets give bit-identical potentials, and that each budget is enforced at
  its counted value (setup at its exact count, refused one below).
- `setup_workers` (default one, the original loop) declares threads for the
  coupling setup. A shared block's factor depends on no envelope, so workers
  compress every (block, channel) under unbounded ceilings. One serial replay
  then makes each admission check of the serial path, in order, so factors,
  statistics and refusals are bit-identical for every count
  (`dfmm_declared_setup_workers_are_bitwise_and_refuse_identically`). Each
  extra worker's residual matrix is charged to the slot envelope during
  setup. On 20480 sphere points (mixed, k = 5, tolerance 1e-4) setup took
  687 s serial and 53 s on 16 workers.
- A request whose root kD is at most `low_freq_threshold` delegates whole to
  W5a, at the directional order and leaf capacity, under
  `DirectionalOptions::w5a_budget` (default `ComplexBudget::V1`).
  - A static k = 0 operator always delegates. At order 7 and 5120 panels its
    mixed pass counts more than 8e9 M2L multiply-adds.
  - fs-bem's iterative owner sets `w5a_budget` from its own
    `max_translation_work`.
- The motivating case is the ka = 5 unit-sphere Burton-Miller series (IRP
  M2.5-W7). From 5120 panels on, its double, adjoint and mixed operators need
  more than 8e9 setup products, and its mixed operator more than 8.4e6 C64
  slots.
New explicit limits are depth 10 and 16,777,216
directions in any active level's angular grid; this grid is sparse, not an
allocation of every possible cone. All cap failures return named
`WorkEnvelopeExceeded` diagnostics. No order, cap or tolerance silently changes.

`DirectionalStats` reports active-level angular grid sizes (zero on unused
levels), active source/target expansions, pair scans, high-frequency and total
M2L pairs, exact near pairs, work, coefficient storage, coupling ranks/residuals,
setup work and parameter indicator. Its memory figure counts retained logical
directional coefficient/index/interaction payload, not base geometry,
preparation scratch, allocator overhead or measured process RSS. `direct_at_targets` is an
independent bounded direct oracle for at most 1000 caller-selected indices,
also subject to the existing point-pair budget; it is never the production
`potentials` implementation.

`tests/directional.rs` emits schema-validated fs-obs measurements under
`fs-fmm/directional`. High-kD 20/50/130/370 and tolerance 1e-3/1e-5/1e-7 ladders
cover all Helmholtz channels, including separate far-only checks, a distributed
sphere and a >16384-point sampled-direct case. Overlap checks both methods
against direct and each other; rigid transforms, bitwise replay, and cone,
order, depth, charge and oracle caps have focused tests. The performance domain
is a growing cylindrical surface, radius .02 m, 8 points/ring, axial spacing
.125 m, k=5/m, N=4096/8192/16384/32768. Both surface sampling directions retain
fixed points per wavelength. Quiet-host median matvec time and counted work,
both alone and including preparation, must each have a fitted exponent <=1.3
over that ladder. This is a finite,
declared family, not a generic large-sphere or hardware-independent complexity
claim. Unfused p^6 translations and active-cone storage can refuse much larger
or less slender distributions under the retained caps.

All new numerical, scaling and resource claims remain pending central native
verification until the bead's run receipt exists. Traversal and cone ties are
deterministic on a platform/profile. Passes remain synchronous without mid-pass
cancellation; BEM continues to poll at its matvec boundaries.

### Directional far passes for triangle quadrature

`FmmC64::new_single_far_field_directional`,
`new_double_far_field_directional` and
`new_hypersingular_far_field_directional` reuse the same directional
partition, coefficients and M2L passes while omitting direct leaf-pair work.
Their `far_potentials` evaluates that far field; `potentials` refuses on
these far-only owners. The existing full directional constructors also
support `far_potentials`, retaining their own full-route admission.

`near_field_neighbor_leaves` now returns the actual sorted omitted
source-leaf indices for every directional target leaf, in the same leaf
order as `near_field_blocks`. A panel consumer uses those exact pairs
to supply its quadrature without omitting or double-counting point
contributions. Adjacent spatial boxes alone do not define this directional
near set. Metadata remains subject to the original pair-scan/storage
envelopes. Far-only `DirectionalStats::near_pairs` is zero and no
`max_near_pairs` work is charged because P2P is not evaluated; full
constructors retain their original P2P limits and arithmetic.

The existing root-kD threshold delegates a far-only request to the original
W5a far-only owner, including k = 0, without changing its operation tree.
Its omitted partition can differ from a dynamic directional pass over the
same points; consumers must query each actual pass.

Three focused native tests in `complex/directional/far_tests.rs` compile
the complete production fs-fmm and fs-math sources. On a two-cluster fixture
with active high-frequency interactions, orders 4/6/8 reduce independent
partitioned-direct relative errors for all S/D/N layers from about 5.8e-3
through 8.2e-5 to below 3.8e-7. The omitted direct field reconstructs the full
directional field within 3e-14 relative error; one/three workers give
bit-identical far fields. The tests also retain full-route P2P refusal and
verify bit-identical W5a low-frequency results and partitions for all three
layers. This adds no new performance benchmark or global relative-error
certificate; the existing FMM approximation and resource qualifications
continue to apply.

### Reusable `fs-exec::TilePool` execution and parked-crew passes

`FmmC64` now builds an immutable integer-indexed octree layout once at
construction (non-directional) and precomputed target-expansion/near-leaf
groups once at construction (directional), avoiding per-matvec `BTreeMap`
lookups and scratch allocations in P2M/M2M/L2L/L2P. Multi-worker passes
(`set_workers(w)` for `w > 1`, `cache_m2l_rows`, `cache_near_field`, and
directional coupling compression) execute on deterministic `fs-exec::TilePool`
parked crews instead of ad-hoc `std::thread::scope` spawns. Non-directional
M2L tiles over target Chebyshev nodes `0..p^3`, so every translation-group
kernel row is evaluated or read once across all workers while preserving the
exact serial accumulation order and `NonFiniteOutput` tie-breaking bit-for-bit.

`FmmC64::potentials_pooled` and `FmmC64::far_potentials_pooled` accept a
caller-owned `&fs_exec::ParkedTilePool<'_, Caps>` so iterative solvers such as
`fs-bem` GMRES reuse one parked worker crew across all layer passes and
iterations with zero per-iteration OS thread spawns and bit-identical outputs
across worker counts.
