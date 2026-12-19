# CONTRACT: fs-cheb

> Status: PARTIAL — the 1D core, collocation, ORR–SOMMERFELD,
> 2D low-rank, Fourier-periodic, and colleague-root sections are in
> force; 3D low-rank and Qty integration remain follow-up scope.

## Purpose and layer
Chebfun-style function objects (plan §6.5): smooth 1D functions as
adaptively truncated Chebyshev expansions, plus spectral collocation
differentiation matrices. Layer: **L1**. Deps: fs-fft (DCT/FFT pair),
fs-la (LU/eigen paths), fs-math (strict elementary functions),
fs-ivl (interval root certification), and fs-exec (`Cx` for the
budgeted, cancellable entry points).

## Budgets and admission (`budget` module, bead sj31i.55 slice 1)
- `ChebBudget` (schema `CHEB_BUDGET_SCHEMA_VERSION = 3`, non-exhaustive,
  explicit caps: retained coefficients, total adaptive samples,
  collocation dimension, abstract work ops, peak temporary bytes) plus
  `admit_adaptive_build` / `admit_dirichlet_eigs` / `admit_root_scan`:
  conservative worst-case samples/coefficients/work/temporary-byte
  formulas run with CHECKED `u128` arithmetic BEFORE allocation or
  function evaluation. The adaptive envelope includes sampled values,
  DCT-II complex data/scratch, twiddles, output, and six-step headroom;
  root admission includes normalization, derivative recurrence/output,
  every-cell refinement, and retained candidates; eigensolve admission
  includes persistent matrices, cyclic-Jacobi copies, blocked-LU update
  and GEMM-pack workspace, iteration vectors, and result storage.
  huge requests refuse as typed `ChebError::CapExceeded` or
  `ChebError::Overflow` — never a saturated size that still iterates,
  panics, or allocates. `ChebAdmission` (sealed) is the evidence the
  preflight ran.
- Budgeted, cancellable entry points thread an explicit `Cx` and poll
  at bounded boundaries: `try_build_budgeted` (per adaptive round;
  bitwise-identical to `Cheb1::build` on the happy path; `Cancelled`
  carries a `resume_from` grid whose resumption is deterministic and
  bitwise-equivalent to an uncancelled run),
  `dirichlet_laplace_eigs_budgeted` (before/after opaque matrix kernels,
  per shift, and per 10 inverse-power sweeps; cancellation retains only
  a prefix of completed fixed-sweep estimates, with NO convergence or
  residual certificate), and `Cheb1::roots_budgeted`
  (per 64 scan cells; cancellation returns NO partial — an incomplete
  scan is not a root-set claim). Terminal states are explicit:
  `Complete`/`Cancelled` run enums with deterministic `WorkReceipt`s,
  typed `ChebError` refusals (`Domain`/`Shape`/`CapExceeded`/`Overflow`/
  `Unresolved`/`NonFinite`/`Numerical`/`Cancelled`) where the classic
  APIs panic. The budgeted eigensolve also refuses `k > 64` (the fixed
  FD surrogate supplies at most 64 shifts; the classic API silently
  shorts).

## Public types and semantics
- `Cheb1` — coefficients over FIRST-KIND Chebyshev points (roots grid):
  values ↔ coefficients is exactly fs-fft's DCT-II/III pair. `build`
  doubles the grid until the trailing quarter of coefficients sits at
  the configured numerical plateau (2.2e-15 relative), then truncates;
  unresolvable functions panic at `max_degree` with a structured
  message. `eval` (Clenshaw), `eval_with_checkpoint` (the bit-identical safe
  Clenshaw twin with a caller poll before every nonconstant coefficient),
  `differentiate` (coefficient recurrence, domain chain rule), `integral`
  (even-coefficient formula), `add`,
  `mul` (dealiased reference-grid DCT product), `roots` (fixed reference-grid sign scan +
  safeguarded reference-coordinate bisection/Newton polish for isolated,
  well-conditioned sign-changing roots).
- `lobatto_points`, `diff_matrix` — Chebyshev–Lobatto collocation:
  Trefethen construction with the negative-sum-trick diagonal (rows sum
  to EXACT zero, tested bitwise).
- `orr_sommerfeld::{growth_rates, max_growth, critical_reynolds}` —
  plane-Poiseuille temporal stability via clamped Chebyshev collocation
  (Trefethen D4c construction from the φ = (1−y²)u substitution),
  generalized problem reduced through fs-la's complex LU, spectrum via
  the complex QR eigensolver. `growth_rates` is the "modal growth rates
  σ₁..σ_k" first-class query (descending real part, deterministic
  tie-breaks). ACCEPTANCE EVIDENCE: the neutral crossing at α = 1.02056
  reproduces the published Re_c = 5772.22 (displayed digits exact at
  N = 48); stability verdicts correct on both sides; golden hash
  `0x7b3b_e74e_d5a6_faad` cross-ISA.
- `dirichlet_laplace_eigs` — deflated inverse-power-iteration demo of
  the collocation eigen path (validates against analytic (kπ/2)²).

## Invariants
1. Machine-precision recovery on analytic fixtures with expected degree
   growth (exp ≤ 20, Runge in (exp, 300], sin(20x) on [0,3] in
   (40, 200]) — tested.
2. Calculus identities: d/dx exp = exp to 1e-11; definite integrals to
   1e-12 with domain scaling — tested.
   Affine domain maps preserve the established ordinary-domain rounding path
   while avoiding either an overflowing `b-a` or a finite-width doubled
   numerator overflow on extreme one-sided and same-sign domains.
   Center/radius evaluation retains representable offsets around the center;
   calculus scaling is combined before intermediate overflow/underflow;
   integral accumulation uses an error-free partial expansion so representable
   cancellation residuals survive even when every naive prefix is finite, then
   falls back to exact common power-of-two normalization when an expansion
   prefix would overflow. Tests cover constants,
   physical/reference linears, subnormal and scale-separated integrals, and
   roots across the finite endpoint range. Polynomial values or derivatives whose
   final f64 result is itself unrepresentable remain an explicit no-claim.
3. Plateau detection does NOT chase noise floors (tested with a
   deterministic ~1e-18 jitter fixture).
   This construction rule does not truncate algebra of already retained
   polynomials. `Cheb1::mul` and `mul_budgeted` share two DCT-III syntheses
   and one DCT-II analysis on a grid resolving the degree sum, with O(N log N)
   work and O(N) storage. They never map the product grid into physical
   coordinates: even adjacent-f64 domain endpoints retain the original
   reference polynomial and its generated sum/difference harmonics. Only
   exact input zeros and the known output degree remove coefficients;
   constant factors scale coefficients directly, preserving weak high modes.
   Product admission includes all transform buffers and optional six-step
   headroom, with polls at transform boundaries and every 64 scalar entries.
   Transform rounding and unresolved content in the input interpolants remain
   outside an exact-real or continuum-error claim.
4. `diff_matrix` rows sum to exact zero (differentiation annihilates
   constants bitwise).
5. Deterministic per ISA: all state is built on strict fs-math cos/sin
   and fixed-order arithmetic. The current aggregate golden
   `0x5d2f_e305_ce90_06fb` was admitted after the root/integral semantic
   changes and reproduced bitwise in debug and release on both aarch64 M4 Pro
   and x86-64 ts1 at evidence tree `0fba65d`. The upstream FFT stage-path
   golden remains independently verified in all four ISA/profile quadrants.
6. Policy-filtered colleague candidates agree with the sign scanner on the
   admitted isolated fixtures, recover the retained even-multiplicity fixtures
   the scanner cannot see, and
   certification boxes are reported in physical-domain coordinates.
   Approximate colleague coefficients use exact power-of-two normalization and
   refuse any coefficient exponent range, matrix half-ratio, or recurrence-row
   addition that would lose a non-zero term before eigenanalysis. Certified roots likewise refuse
   coefficient information loss, perform the c0/2
   convention in interval arithmetic, and enclose the exact-real derivative
   through interval automatic differentiation. Affine
   images are outward-rounded with interval arithmetic and clamped to the
   finite physical domain; a widened physical box is revalidated over its
   full inverse image before retaining Certified existence-and-uniqueness
   authority. `certified_roots` currently interprets `min_width` in the
   dimensionless reference coordinate; a typed physical-width API is tracked
   separately.
7. `Cheb2` captures separable rank exactly on fixture functions, keeps
   deterministic pivot tie-breaking, and converges spectrally on the
   smooth non-separable fixture. All public components have one common x-domain,
   one common y-domain, and finite non-zero inverse pivots. Three-factor component products try the
   established order first and then safe pairings so a representable result is
   not silently lost to an overflowing or underflowing intermediate. Component
   sums use the same error-free expansion as 1D integration, and fixed-slice DCT
   terms apply `2/n` before accumulation so a representable coefficient is not
   rejected merely because its unscaled prefix would overflow.
8. `FourierSeries` exactly recovers trigonometric fixture modes and uses c₀
   for the periodic integral. Calculus acts on the continuous retained
   polynomial: `differentiate` keeps the highest cosine/sine pair, including
   the Nyquist sine that is invisible on the original sampling grid. Its
   coefficients use double weight for interior modes and single weight for
   the highest mode, so an imaginary highest coefficient is meaningful for
   off-grid evaluation and subsequent derivatives. This replaces the former
   odd-derivative collocation convention that discarded the highest mode.
   `mul` computes the full nonlinear product with a power-of-two output grid
   strictly above twice the sum of retained degrees. Sparse spectra use
   coefficient convolution with compensated summation, preserving weak
   generated partials that would disappear during sampling alongside much
   stronger modes, and exact zeros outside the sum/difference support.
   Dense spectra use a shared real-FFT plan.
   Input highest-mode coefficients are halved when embedded as interior
   modes. Strict padding preserves even the product's highest sine; all
   sum/difference harmonics are retained, with no plateau cutoff. Only exact
   zeros reduce the input degree, and coefficients above the known product
   degree are set to zero. For K and L nonzero input coefficients, sparse
   convolution is selected when KL <= N and costs O(N + KL); otherwise work
   is O(N log N). Storage is O(N); constant factors use direct coefficient
   scaling. Tests cover off-grid Nyquist derivatives
   and Laplacians, second-harmonic generation without a spurious mean,
   imaginary highest coefficients, unequal resolutions, the product rule,
   continuous Parseval energy, weak generated partials, exact cubic parity,
   and dense-product fallback. This is algebra of retained interpolants,
   not a claim that input sampling resolved the original functions; the
   classic operations do not add a budget or cancellation certificate.
   Construction and nonlinear products condition amplitudes with exact powers
   of two before FFT arithmetic, then restore physical units together with
   normalization. Representable coefficients survive oversized unnormalized
   transforms and reciprocal operand scaling; unrepresentable output
   coefficients refuse. Construction explicitly makes DC and Nyquist real,
   so endpoint twiddle roundoff cannot invent an off-grid Nyquist sine.
   The budgeted constructor shares this numerical path and its finite-result
   checks, with normalization work included in its admission.

## Error model
Structured panics for programmer/modeling errors: non-finite or
inverted domains, non-finite samples/coefficients, unresolved functions
at `max_degree`, domain mismatches in algebra, invalid colleague
policies, an unrepresentable colleague normalization, matrix half-ratio, or
recurrence-row addition, failed or non-finite colleague eigensolves,
non-positive certification widths, non-identical algebra domains,
an unrepresentable algebra/transform coefficient or Cheb2 inverse pivot,
an exact root normalization (scanner or certifier) that would lose coefficient information,
a root query on the identically-zero polynomial (whose root set is a
continuum), a detected root candidate whose local slope the fixed-grid
fallback cannot resolve honestly, a physical
derivative whose coefficient representation is not finite `f64`, malformed
public `Cheb2` or `FourierSeries` fields, non-power-of-two Fourier sample
counts, an overflowing Fourier product grid size, and non-finite Fourier
derivative coefficients, product coefficients, or FFT/product intermediates.
`colleague_roots_budgeted` uses the same numerical path and returns typed
`Shape`, `Numerical`, or `NonFinite` refusals for these colleague failures;
the classic convenience API retains its panicking contract.

## Determinism class
Bit-deterministic per ISA by construction. The golden hashes coefficients
+ integral + derivative sample + roots + collocation eigenvalues. The
current value `0x5d2f_e305_ce90_06fb` was admitted at commit `2c4c20ab`
after the reference-coordinate root-refinement and exceptional-integral
changes, with aarch64 and x86-64 debug/release reproduction at evidence tree
`0fba65d`. The coupling remains registered in `golden-couplings.json` against
`fs-fft:transform-bits=1` so later transform changes cannot strand it. New
semantic changes still require a fresh admission; stale binaries cannot
replace the registered value.

## Cancellation behavior
Classic construction/search entry points are bounded by their degree caps and
retain their established no-poll behavior. Classic `eval` is caller-bounded
when coefficients arrive through `from_coeffs` and likewise remains no-poll.
`Cheb1::eval_with_checkpoint` is the bit-identical alternative for callers
that admit externally supplied coefficient vectors: it polls before every
nonconstant Clenshaw step and returns no partial value. The budgeted twins poll
before allocation/evaluation, at adaptive sample
boundaries, before/after opaque transforms and dense kernels, per eigen
shift and 10-sweep tile, throughout root normalization/refinement, and
per 64 scan cells. A final poll precedes every complete result. They
drain to explicit `Cancelled` states: resumable for construction,
diagnostic-prefix-retaining for the eigensolve, and refusing without
partials for the root scan.

## Unsafe boundary
One registered capsule: `src/fma/mod.rs` (+ SAFETY.md beside it, entry
in `unsafe-capsules.json`) — the bead-nabk x86 FMA-codegen pattern.
The `unsafe` is ONLY the `target_feature(enable = "avx2,fma")` calling
contract around `#[inline(always)]` safe bodies (Clenshaw `eval`, the
Dirichlet D·D product and Rayleigh matvec, the Orr–Sommerfeld matmul);
runtime-detected, and the portable body IS the twin. Bit-identical by
construction (native fused instruction vs correctly-rounded libm
`fma()`; chain shapes untouched). NO performance claims are made for
these paths — the crate has no perf lane; the capsule exists to close
the baseline-x86 per-element-libm-call hazard class, not to certify a
number. The census sites deliberately NOT capsuled: `FourierSeries::
eval` (trig-call-bound), `Cheb1::differentiate` (once-per-call, alloc-
dominated), the `os_matrices` D4-clamp assembly (one O(n²) pass beside
three O(n³) matmuls).

## Feature flags
None.

## Conformance tests
`tests/conformance.rs` is the cheap structured G0 PR subset. The shared
`fs-casebook` runner records exact direct-coefficient Clenshaw/calculus known
answers, exact checkpoint parity plus typed early refusal, and the n = 1
Lobatto negative-sum differentiation KAT. Canonical frames bind arithmetic
conventions, operation order, inputs, expected outputs, callback policy, and
stable digests. Disclosed seed `0xF5CE_0001` corrupts one exact evaluation bit
and must produce one structured red record plus `assert_green` refusal. This
portable subset does not rerun or re-award the retained adaptive aggregate
golden and adds no fresh adaptive-build, root, colleague, Fourier, Cheb2,
Orr-Sommerfeld, performance, or dual-ISA execution proof; central package
proof remains pending.

`tests/frankenscipy_integrate_oracle_casebook.rs`, the dev-only quadrature
oracle Casebook, adds an exact polynomial KAT and finite exp, Runge, and
oscillatory comparisons against the declared
`fsci-integrate = 0.1.0` Rust oracle. Canonical input frames record the
authoritative `constellation.lock` sibling pin and exact integration options;
the path dependency does not itself attest the live checkout identity. Each
agreement bound is the disclosed numerical floor plus eight times the
oracle-reported error, and an independent absolute ceiling rejects oracle
bounds above `1e-11` as too loose for this Casebook. Output
receipts bind crate and record versions, fixture inputs, complete Chebyshev
coefficient bits, computed and oracle outputs, reported errors, derived bounds,
and output digests. The green receipt must replay exactly, while a disclosed
seeded reference mutation must reproduce a stable red receipt that the
`assert_green` merge gate refuses. This is not Python SciPy evidence or a
forward-error certificate, and makes no claim for extreme, discontinuous, or
improper integrals, ODEs, performance, or fresh dual-ISA execution.

tests/cheb_battery.rs (recovery, calculus, plateau robustness, roots,
collocation accuracy, eigen demo, golden hash).

tests/budget_battery.rs (bead sj31i.55, cases cb-001..cb-006): G0
admission boundary tables incl. huge requests refusing before
allocation and at-cap/one-over work and temporary envelopes; typed
domain/shape/root-normalization refusals;
bitwise parity between budgeted and classic construction/eigensolve/
root paths; real cancellation with deterministic resume equivalence
and empty-prefix refusal; typed `Unresolved`/`NonFinite` refusals where
the classic API panics; same-profile receipt determinism. Cross-ISA G5
evidence remains pending as stated above. Slice-2/3 cases
cb-007..cb-009: colleague admission boundaries + bitwise budgeted/
classic candidate parity + pre-eigen cancellation drain; additional
policy/normalization/matrix refusal tests cover invalid tolerances, zero
or trimmed-constant polynomials, lossy normalization, half-ratio overflow and
underflow, and absorbed recurrence terms without unwinding; admission
tables for Cheb2/Fourier/Orr-Sommerfeld incl. typed shape refusals and
huge requests; budgeted builder twins (Fourier bitwise mirror with
typed non-finite/shape refusals, Cheb2 and OS admission-gated wrappers
with boundary drains, solver failures mapped to `Numerical`). Case cb-010
adds admission-bounded algebra/calculus twins for add, multiply,
differentiate, and integral, including bitwise classic parity, typed domain
and capacity refusals, and cancellation before publication.

## Variants (bead kw89)

- `colleague::colleague_roots` — the Chebyshev companion matrix
  (three-term-recurrence rows, coefficient-loaded last row scaled by
  −1/(2aₙ)), eigenvalues via the fs-la complex nonsymmetric stack,
  filtered by a DOCUMENTED [`ColleaguePolicy`] (trailing-coefficient
  trim, imaginary tolerance, domain slack, √ε-scale cluster dedupe —
  a double root's eigenvalue pair splits at ~5e-9, measured). This COVERS the
  retained even-multiplicity fixture that motivated the path: an
  (x−r)²(x−s) case the sign scanner misses is found under the retained policy
  (cheb-102). Close candidates can be clustered or filtered, so this API does
  not claim complete enumeration. Cheb1 stores
  the Σ′ convention (c₀ un-halved) — the colleague and interval
  paths halve it on entry (a measured 2.2e-1 root error before).
- `colleague::certified_roots` — fs-ivl interval Newton on Clenshaw
  evaluated in interval arithmetic: eligible isolated interior roots can come
  back CERTIFIED (unique-root proofs, widths ~6e-15 measured). Multiple or
  endpoint roots and `min_width` termination can return honest `Possible`
  boxes. The list-only convenience entry point now refuses a spent box budget
  instead of discarding the exhaustion result; callers needing partial roots
  use `certified_roots_bounded`.
- `colleague::{certified_roots_bounded, certified_roots_budgeted,
  certified_roots_with_checkpoint}` retain a `CertifiedRootReport`:
  closed physical domain, exact stored-polynomial classification, disjoint
  physical root clusters, examined-box count, domain-exhaustion flag, and the
  dimensionless reference-width trajectory. Checkpoint/Cx outcomes distinguish
  completed subdivision, box-budget exhaustion, and the original cancellation
  error. Zero polynomials explicitly represent a continuum of roots; even a
  nonzero subnormal constant is classified before its c0/2 could round to zero.
  Nonconstant normalization refuses information loss as a typed numerical
  error. `admit_root_certification` bounds coefficient storage, interval work,
  subdivision/result buffers and affine revalidation before allocation.
  Coefficient scans and interval Clenshaw poll every 64 coefficients; interval
  Newton polls before numerical calls; physical mapping polls every 64 boxes;
  publication polls once more. Cancellation preserves conservative root
  coverage. Bounded sorting/mapping finalization is synchronous.
  Outward affine images are independently revalidated before retaining local
  uniqueness; overlapping physical images merge to `Possible` clusters.
  `domain_exhausted` does not mean every cluster is resolved. The checked
  `isolated_unique_roots` projection is available only for nonzero polynomials
  after completed subdivision with every disjoint physical box certified.
  These claims concern the represented real polynomial, not the function from
  which an interpolant was sampled, complex roots, or algebraic multiplicities.
- `cheb2::Cheb2` — Chebfun2-style adaptive cross approximation:
  deterministic max-residual pivots, rank-1 slice updates at FIXED
  resolution (ACA residual slices carry absolute cancellation noise,
  so the adaptive builder's machine-plateau test cannot pass on them
  — measured panic, documented in-module), exact rank on separable
  fixtures, spectral rank convergence on smooth ones, separable
  integration.
- `fourier::FourierSeries` — trigonometric interpolants on [0, 2π)
  via fs-fft's real transform (power-of-two samples): eval,
  continuous ik-multiply differentiation retaining the highest sine,
  dealiased multiplication, integral off c₀, and a tail-magnitude
  spectral-decay probe. Construction and multiplication condition amplitudes
  before transforms to avoid unrepresentable temporary spectra.

`tests/variants.rs`: cheb-101 colleague vs subdivision vs analytic;
cheb-102 even-multiplicity recovery; cheb-103 1e-3 clustered roots;
cheb-104 physical-domain interval certification (+ honest
non-certification of the double root); cheb-105 ACA
ranks/accuracy/integral; cheb-106 Fourier recovery/derivative/decay/
Bessel integral; cheb-107 bitwise replays; cheb-108 fail-fast guards
for invalid policies, domains, samples, widths, and public spectral
structs.

The same variants battery checks explicit zero/constant classification,
partial-domain coverage under a one-box allowance, physical-coordinate
mapping and overlap merging on adjacent-float domains, retained repeated-root
ambiguity, checked finite enumeration, every callback cancellation boundary,
and admission/normalization refusals. These are focused G0/G3/G4 numerical
regressions, not new cross-ISA or multiplicity/completeness-theorem evidence.

## No-claim boundaries
- Even-multiplicity roots: the colleague path recovers the retained admitted
  fixtures under its declared filtering policy, including a case missed by the
  sign-grid path. It does not establish generic recovery, multiplicity, root
  count, or completeness. The v1 sign-grid `roots` keeps documented no-claims
  for even-multiplicity,
  clustered, and multiple/ill-conditioned roots, and does not certify that its
  returned vector is complete. It remains the zero-dependency fallback.
- No 3D low-rank (2D ships; tensor-train is the successor), no
  complex-root REPORTING policy (real-only surfaced, documented), no
  Fourier rootfinding-on-the-circle, no Qty-dimensioned functions,
  and no FrankenScipy cross-checks beyond the finite quadrature tranche above.
- `mul` may overshoot the minimal degree (resample-based); fine for
  correctness, recorded for the perf lane.
- Budget coverage after cb-010: EVERY module now has an exact-u128
  admission preflight (`admit_adaptive_build`, `admit_dirichlet_eigs`,
  `admit_root_scan`, `admit_colleague_roots`, `admit_cheb2_build`,
  `admit_fourier_build`, `admit_growth_rates` — the last four typed-
  refuse the shape violations the classic constructors panic on), and
  the heaviest paths have Cx-threaded budgeted twins (adaptive build,
  Dirichlet eigensolve, sign-grid root scan, colleague candidates).
  `colleague_roots_budgeted` polls around one non-preemptible,
  admission-bounded eigen tile. It shares the classic candidate arithmetic
  and returns typed policy, normalization, matrix, and eigensolve failures.
  `cheb2_build_budgeted` and `growth_rates_budgeted` also poll at their tile
  boundaries; their classic paths retain numeric-evidence asserts
  (non-finite samples, zero pivots, fixture-scale eigensolver convergence);
  `fourier_build_budgeted` is a faithful fallible MIRROR (bitwise
  spectrum parity, typed non-finite/shape refusals, 4096-sample polls).
  Algebra and calculus now expose admission-bounded `add_budgeted`,
  `mul_budgeted`, `differentiate_budgeted`, and `integral_budgeted` twins;
  the classic APIs keep their panicking contracts unchanged for existing
  callers.
- The abstract op counts in receipts are ADMITTED worst-case bounds,
  not measured cycle counts; no performance claim is attached.
- `EigsRun` values are fixed-sweep estimates. `Complete` means all
  requested shifts finished; neither complete nor cancelled output is a
  convergence, residual, ordering, or uniqueness certificate.

## Recoverable analytic time-history rates

`Cheb1::try_differentiate_with_checkpoint` runs the original physical-domain
derivative recurrence and its jointly scaled fallback, preserving successful
coefficient arithmetic. It polls before each coefficient step and reserves
storage fallibly; cancellation, allocation failure and unrepresentable
physical derivative coefficients return a typed refusal with no partial
object. The ordinary finite branch scales its retained buffer in place.
Callers can prepare a derivative once and reuse allocation-free evaluations.

`differentiate_budgeted` retains its original admission and now delegates to
this checked owner, so a finite source with an unrepresentable physical rate
does not panic through the budgeted API. The classic `differentiate` keeps its
existing panic contract. The callback entry point does not itself admit a
coefficient budget. G0/G1/G4 tests in `checked_derivative.rs` cover the exact
cubic chain rule, wide-domain scaling, overflow refusal and cancellation.


## Free-surface Nusselt-film spectral stability

`orr_sommerfeld::film::PreparedFilmSpectrum` solves temporal stability of the
Newtonian Nusselt profile with one no-slip wall and a deformable, shear-free
surface. It retains surface displacement, the kinematic condition, tangential
stress, normal viscous stress, normal gravity and surface tension. Length and
velocity scales are thickness and mean speed; eigenvalue real parts are growth
on the corresponding advective clock. Positive finite kh is required.

The wall-factored Chebyshev coefficient basis uses the original `Cheb1`
differentiation/evaluation owners. Surface displacement is eliminated by its
tangential-stress relation. Row/column-equilibrated shift-invert uses the existing
complex LU/QR; no replacement eigen kernel, fitted dispersion, artificial
damping or long-wave expansion is introduced. Prepared derivative grids are
reused across material, wavenumber and path queries.

The caller supplies two orders, requested modes, QR/SVD sweep caps and residual/
resolution tolerances. Degree is bounded by 64. Both orders' rightmost mode sets
must match, and native SVD right vectors check the original pencil's
componentwise backward residual (with one Oettli-Prager componentwise-reweighted
SVD witness pass when an unweighted row-L1 witness leaves relative error on
low-degree modes; the eigenvalue, operator and backward-error gate are
unchanged). Failure/cancellation returns no partial spectrum. Order differences
are reported numerical indicators, not certified enclosures or bounds over
unsampled wavenumbers.

Focused regressions cover the mean-speed Yih threshold, Nusselt long-wave phase
speed, free-surface viscous half-integer modes, finite-Re/finite-kh references
from an independent generalized-QZ calculation, and resolution/cancellation
refusal. The model assumes a locally parallel planar Newtonian film without
gas dynamics, side walls, contact lines, nonlinear waves or evolving rheology.

## Resolved generalized-Newtonian free-surface film spectrum

`orr_sommerfeld::film::generalized` extends the original native film owner with
the actual no-slip/shear-free base at both cached collocation grids. Velocities
use thickness and mean-speed scales; apparent viscosity `mu` and differential
viscosity `M=d(mu*gamma)/d(gamma)` use one common reference viscosity. The bulk
stress is `(D²+alpha²)[M(D²+alpha²)phi]-4alpha²D(mu Dphi)`; convection retains
actual `U` and `U''`. The exact one-sided surface `M'` is an explicit input
to normal stress. Tangential displacement uses the actual surface curvature;
neither a rigid lid nor a parabolic velocity profile replaces the free surface.

`prepare_profile` retains both source arrays and computes viscosity derivatives
once through original Chebyshev differentiation. Expanded product rules retain
the analytic wall-factored basis derivatives without aliasing its final two
columns. Each wavelength calls the same original equilibrated pencil, native
LU/QR, paired-order matching and SVD residual admission. No alternate eigensolver,
effective viscosity, fitted dispersion or turbulent threshold is introduced.

Caller-supplied fields must be the same normalized physical base at both orders,
with finite one-sided coefficient derivatives through second order. Original
no-slip and zero-shear boundary states, positive apparent/tangent viscosities,
finite source fields and cancellation are admitted before publication. The
numerical resolution/residual indicators are not rigorous enclosures or a check
of an unprovided constitutive law. The SI vessel adapter owns that original-law
binding. Focused tests recover the Newtonian spectrum, nonlinear flux-wave speed,
an independent uneliminated-surface generalized-QZ reference, and the nonzero
surface differential-viscosity gradient term.

## Certified real & complex roots, set-valued multiplicity, and completeness (`complex_roots`, bead `frankensim-sj31i.47`)

- `complex_roots::{ComplexInterval, RootDomain, MultiplicityAuthority, ComplexRootCluster,
  RootCompleteness, ComplexRootConfig, ComplexRootReport, clenshaw_complex_interval,
  krawczyk_complex_step, certify_winding_multiplicity, certified_complex_roots,
  verify_complex_root_report}`:
  - classifies stored coefficients before search (`IdenticallyZero` -> `WholeDomainRoots`,
    `NonzeroConstant` -> `NoRoots`, `Nonconstant { degree }`);
  - evaluates both `p(Z)` and `p'(Z)` in outward-rounded `ComplexInterval` arithmetic and applies
    the 2-D complex Krawczyk contraction test for certified exclusion (`K(Z) ∩ Z = ∅`) and simple
    existence/uniqueness (`K(Z) ⊂ int(Z)`, `ExactSimpleKrawczyk`);
  - proves exact total algebraic multiplicity `N(B)` on repeated or tightly clustered roots via
    `certify_winding_multiplicity`, subdividing `∂B` until every oriented boundary segment maps
    strictly inside an open half-plane avoiding `0` so the integer quarter-turn sum `∑ ΔH = 4 N(B)`
    is topologically exact in `ℤ`;
  - keeps unresolved boxes, boundary-straddling roots, and exhausted budgets explicitly as
    `UnresolvedRange` / `RootCompleteness::Partial` (never laundered into `Complete`), verifies
    conjugate-pairing consistency on conjugate-symmetric regions, and exposes independent
    certifier-of-certifier verification (`verify_complex_root_report`).
- `tests/complex_roots_battery.rs` covers G0 polynomial classifications & refusals, G1 simple real
  and complex-conjugate Krawczyk isolation, G2 repeated roots `(x-r)^2`, `(x-r)^3`, and tight
  Wilkinson clusters via Argument-Principle winding counts, G3 affine physical-domain invariance and
  extreme-domain overflow safety, G4 cancellation and budget-exhaustion `Partial` honesty, and G5
  bitwise replay determinism.

