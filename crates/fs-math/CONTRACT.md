# CONTRACT: fs-math

## Purpose and layer
Deterministic elementary functions (strict mode) and the workspace
floating-point POLICY: FMA contraction, subnormals, NaN, ULP budgets
(patch Rev O; plan §5.4/§6.4). Layer: L0.

## Public types and semantics
- `quadratic::increment` evaluates the change of an unchanged symmetric
  quadratic form through the caller's original fallible linear action. Endpoint
  differences and means retain their low words before the action; separate
  leading/cross/trailing reductions return double-double `change` and
  `increment_quadratic = delta^T A delta / 2`. Two buffers are reused; a second
  action is needed only for nonzero difference tails. The caller retains
  symmetry, operator accuracy, positivity and all physical meaning. For mass
  in backward Euler, the latter term is numerical kinetic loss, never heat;
  centered integration does not consume it as loss. Five native leaf tests
  cover coupled counter-motion, exchanged inventories, retained work residuals,
  fallible/cancelled actions and incomplete outputs. This new path adds no
  universal relative bound, interval enclosure or dual-ISA qualification.
- `quadratic::endpoint_work` contracts the mean endpoint force with actual
  endpoint displacement using the same separate leading/cross/trailing
  reductions. It retains mean and difference tails without allocation and
  polls every 256 components. Force interpolation, physical units and heat
  interpretation remain with the owner. Two additional native tests cover
  cancelling force means, displacement tails, shapes and refusal paths.
- `decay::{remaining_fraction, decayed_fraction, attenuate, relax_toward}` —
  allocation-free scalar exponential kernels for nonnegative integrated hazard,
  including its infinite limit. Separate survival/loss evaluation retains tiny
  losses; split-exponent scaling retains representable late tails; affine
  relaxation preserves zero-time identity and resolved short-time increments.
  Invalid exposure or nonfinite physical values return canonical NaN. Physical
  owners retain units, rate admission and model validity. G0/G3 regressions
  compare half-life landmarks, a separate libm/log-domain tail oracle, and
  interval composition. No correctly-rounded or interval claim is added.
- `clock::clock_endpoint(start, elapsed, step, target, additions)` — the
  endpoint of one rounded clock step toward an end time. It returns `target`
  when the step reaches it, or when the interval the step would leave is at
  most `(additions + 2) u max(|start|, |target|)`: the clock's own rounding
  after `additions` round-to-nearest additions plus one float spacing of the
  target (Higham, 2nd ed., §2.2 model, §4.2 recursive summation). Otherwise
  it returns the rounded `elapsed + step`. A final step therefore exceeds its
  request by at most that clock-rounding amount. Unordered or nonfinite input
  returns canonical NaN. Physical owners keep their step-error control and
  state the stretch beside their step bounds. Seven native tests replay the
  measured stranded leftovers of the fs-thermal crystallization, fs-material
  sublimation and cyanide-aeration schedulers (1.0, 1.25, 257.5 and 3.0 u
  times the end time), a clock from below zero, the one-spacing case at zero
  additions and a resolvable planted leftover that keeps its own endpoint.
- `STRICT_CORE_SEMANTICS_VERSION = 1` and
  `STRICT_CORE_GOLDEN_HASH = 0xeb79cab7a01643e5` — package-version-independent
  certificate identity for the strict core. Downstream interval, neural, and
  wire artifacts bind both and fail closed after an intentional arithmetic
  change until their own semantic schemas are advanced.
- `det::{exp, expm1, ln, sin, cos, sin_cos, tanh, sqrt}` — strict-mode functions
  built EXCLUSIVELY from IEEE arithmetic (+,−,×,÷, mul_add, sqrt): bit-
  identical cross-ISA BY CONSTRUCTION, empirically PROVEN (golden hash
  0xeb79cab7a01643e5 identical on aarch64-apple M4 Pro and x86-64 TR 5995WX).
  `sin_cos` shares one range reduction and returns components bit-identical to
  separate `sin` and `cos` calls; it adds no new numeric semantics to the
  retained strict-core golden.
- `det::sin_cos_dd(Dd)` is an additive extended-precision path for coherent
  physical contractions. It keeps the original integer Payne--Hanek remainder
  in DD, reduces each finite input component independently, and evaluates
  bounded reduced sine/cosine series in DD. Small angles retain their cosine
  decrements and independently evaluated neighboring phases retain low bits.
  Work is fixed and allocation-free; scalar strict-core outputs and FFT
  twiddles remain unchanged. Focused tests cover independent decimal landmarks,
  low-component clock shifts, tiny angles, large finite phases and symmetry.
  Accuracy is limited by the original reduction and DD arithmetic: no correct
  rounding, interval, arbitrary-null relative bound, or new two-ISA empirical
  qualification is claimed.
- Declared ULP budgets (measured maxima in parentheses, vs platform-libm
  oracle, 200k samples + edges): exp 3 (1), expm1 3 (2), ln 3 (1),
  sin 3 (2), cos 3 (2), tanh 5 (3). sqrt is 0 ULP (IEEE-correctly-rounded
  hardware).
- EXTENSION FAMILY (bead wf9.14, additive): `det::{tan, atan, atan2,
  erf, erfc, pow}`. Declared budgets (measured, 200k+ samples + edges):
  tan 8 (shared Cody–Waite reduction; tan = sin/cos BITWISE on even
  quadrants — an identity, not an approximation), atan/atan2 4 (+1 for
  atan2 composition), erf 6, erfc 10 (deep tail included: exact-dd x²
  before exp — plain f64 there would cost ~x²/2 ULP), pow = the HONEST
  formula 3·(|y·ln x|+1)+5 (the exp∘ln magnification is intrinsic;
  dd-ln refinement recorded). erf/erfc run their cancellation-prone sums
  in double-double (why dd lives at L0). Oddness of tan/atan/erf and
  atan2's y-sign symmetry hold BITWISE by construction. In the erf
  band x ∈ (1.5, 3.5) the external test oracle is weaker than the
  implementation; budget-grade evidence there is DISJOINT-PATH
  cross-validation (Taylor-dd vs CF-dd agree ≤ 3 ULP, tested).
- PINNED-ORDER INTEGER POWERS (bead 4xnt, additive): `det::powi(x, n)` —
  LSB-first binary exponentiation with a fixed source-level operation tree
  (negative powers use one final reciprocal, with a reciprocal-base
  range-recovery pass only when an overflowed intermediate would erase a
  representable subnormal; n = 0 → 1.0 for every x; i32::MIN handled).
  Exists because `f64::powi`'s rounding
  is optimization-level-dependent (llvm.powi has no pinned order;
  observed 1-ULP debug/release divergence from n = 4 up), which is a
  build-mode determinism hazard in any golden-feeding path. Positive
  n ≤ 512 agrees BITWISE with `pow`'s integer fast path (same order,
  every exponent tested). NOT correctly
  rounded: one rounding per executed multiply; measured ≤ 2 ULP vs
  platform powi for |n| ≤ 64. Own golden hash, identical in both build
  modes by construction.
- INVERSE-TRIG COMPLETION (bead t88x, additive): `det::{asin, acos}` via
  atan2 on the FACTORED complement √((1−x)(1+x)) (endpoint-conditioned;
  1 − x² cancels catastrophically at |x| → 1). Declared budget 6
  (measured worst 3, 200k samples). asin odd BITWISE (atan2's sign fold
  + commuting factors); acos(±1) = {0, π} and asin(±1) = ±π/2 exact
  through atan2's special table; |x| > 1 → NaN. Identity checks measure
  at the IDENTITY's scale (π − acos re-measures at the small result's
  scale and inflates conditioning ~16× — measured, documented in the
  battery).
- `det::TRIG_DOMAIN` = 2²⁰: the Cody–Waite/Payne–Hanek dispatch boundary
  (4-part Cody–Waite at and below; the `payne` module's 1280-bit reduction
  above). Trig budgets now hold for ALL finite arguments: declared
  `SIN_LARGE_ULP_BUDGET` = 4 beyond the boundary, measured max 1 ULP over a
  4000-sample exponent sweep 2²¹..2¹⁰⁰⁰ against the platform-libm oracle,
  0 ULP on the published worst-case double 6381956970095103·2⁷⁹⁷ (reduced
  |r| = 4.7e-19). Odd/even symmetry BITWISE at every landmark.
- External high-precision audit status (bead
  `frankensim-extreal-program-f85xj.3.1`): the isolated `tools/oracle`
  development lane compares production results with correctly rounded,
  256-bit MPFR references. Its deterministic 4,096-generated-sample run per
  family, plus fixed edges, passed 327,049 observations with zero failures.
  Every declared ULP budget has the following explicit status:

  | Budget | External-audit status |
  | --- | --- |
  | `exp` 3, `expm1` 3, `ln` 3 | Externally audited by the MPFR lane. |
  | `sin` 3 / large-argument 4, `cos` 3 / large-argument 4 | Externally audited by the MPFR lane over deterministic finite-bit inputs and fixed edges. |
  | `tanh` 5, `sqrt` 0 | Externally audited by the MPFR lane. |
  | `tan` 8, `atan2` 5 | Externally audited by the MPFR lane; `atan` 4 is not externally audited by this lane. |
  | `erf` 6 | Externally audited by the MPFR lane; `erfc` 10 is not externally audited by this lane. |
  | `pow` = 3·(|y·ln x|+1)+5 | Externally audited by the MPFR lane over its disclosed positive-base generated families and fixed signed-integer edges. |
  | `powi` measured ≤ 2, `asin`/`acos` 6, `hypot` 2 | Not externally audited by this lane; only the platform-comparison and internal evidence described above applies. |

  This is finite-sample evidence, not an exhaustive proof over all binary64
  inputs. It makes no external-audit claim for `atan`, `erfc`, `powi`, `asin`,
  `acos`, or `hypot`, and it does not replace the retained cross-ISA
  determinism evidence.
- `payne`: SELF-VERIFYING constants — the 2/π limbs are hardcoded AND
  regenerated at test time by an all-integer Machin bignum (π = 16·atan(1/5)
  − 4·atan(1/239) in u64-limb fixed point, binary long division for 2/π);
  the regeneration test compares every limb and the π hex expansion against
  published digits (G5: integer arithmetic, bit-identical on every ISA).
  The `Fx` bignum doubles as reference machinery for hard-case tests.
- Policy vocabulary: `canonical_nan`, `next_up/next_down`, `nudge_out`
  (fs-ivl's directed-rounding primitive), `ulp_distance`.
- `c64::C64` — complex f64 (bead urvw): operator traits with strict
  arithmetic, overflow-safe magnitude (max-scaled, no libm hypot —
  tested at 1e±300), Smith division/reciprocal at ordinary magnitudes
  with allocation-free, exponent-separated EFT/DD products at finite range
  extremes. Division retains representable subnormal and weak quadrature
  components, including when Smith's intermediate ratio underflows; the
  ordinary-scale operation tree is unchanged. Focused regressions span
  2^-1074 through 2^1023, full-scale cancellation, and mixed-scale phasors.
  Multiplication compensates both component sums with the second product's
  FMA residual: conjugate power stays real and small quadratures exposed by
  destructive cancellation survive. This is allocation-free Kahan A3, with
  componentwise accuracy in the absence of underflow/overflow, not a correctly
  rounded or range-extended product. The final components remain f64; source
  banks that need product residuals across many sources still accumulate
  complete products in their existing extended-precision owner. Exact dyadic
  G0/G3 regressions cover cancellation, conjugate products, phase rotation,
  scale changes and IEEE edge behavior. The strict-core golden is unchanged;
  no new cross-ISA execution or throughput claim is made.
  Principal sqrt via stable half-angle formulas (both half-planes
  tested). The shared complex home going forward; fs-fft's private
  mini-type migration is recorded cleanup.
- `eft::{two_sum, quick_two_sum, two_prod}` — error-free transformations:
  the returned (result, error) pair reconstructs the EXACT real value
  (bitwise-testable identities; `quick_two_sum` requires |a| ≥ |b|,
  debug-asserted). Relocated here from fs-la's mixed-precision scope so
  fs-ivl and fs-la share one implementation (beads 6ys.8/6ys.12).
- `eft::{CompensatedPair, sum2, sum2_pair, dot2, dot2_pair,
  merge_compensated_tree, compensated_tree_sum, compensated_tree_sum_pair,
  compensated_tree_dot, compensated_tree_dot_pair}` — canonical index-ordered
  Ogita–Rump–Oishi (`Sum2`/`Dot2`) compensated reductions and zero-allocation
  left-complete binary tree merge (`mid = len.next_power_of_two() / 2`).
  Built solely from IEEE `+, -, *` and `two_prod_tail`, so parallel tile
  executions across arbitrary worker counts and scheduling orders match
  single-threaded `compensated_tree_sum`/`compensated_tree_dot` bit-for-bit
  and cross-ISA on all finite non-overflowing operands (bead 3gc12.28.1).
  Non-finite operands fall back to plain IEEE addition so `±inf + finite` stays
  `±inf` rather than producing `NaN`. No correctly-rounded or overflow-free
  universal bound is claimed beyond finite IEEE binary64 range.
- `dd::Dd` — double-double (~106-bit significand) via std operator traits
  (+, −, ×, ÷) plus `abs/sqrt/lt`. Documented error bounds: add/sub/mul
  ≤ 2⁻¹⁰⁴ relative, div/sqrt ≤ 2⁻¹⁰³, finite non-over/underflowing
  operands. Normalization invariant `hi = fl(hi+lo)` property-tested.
- `qd::Qd` — quad-double (~212-bit significand) via four non-overlapping
  binary64 components `c0 + c1 + c2 + c3` with `|c_{i+1}| ≤ ½ ulp(c_i)`
  (bead 6ys.23.1.1). Checked construction via `from_parts_checked` returns typed
  `QdError`, `from_parts` and `renormalize` enforce canonical non-overlapping
  representation, and byte conversions round-trip deterministically.
  Precision is a value representation, never certification authority.
- `special::{bessel_j1, struve_h1, one_minus_two_j1_over_x}` — shared real
  circular-piston special functions, with double-double defining series and
  generated, optimally truncated Hankel/Struve asymptotics (DLMF 10.2.2,
  10.17.3, 11.2.1, 11.6.1). J1 is odd, H1 is even; the cancellation-free
  remainder has value zero at zero. Fixed iteration caps bound the work.
  G2 tests target 1e-13 relative on [1e-4, 200] against independent
  180-decimal landmarks, a quad-double series rung through 80 and the
  dev-only fsci-special Struve oracle above 80. Series/asymptotic overlap
  at H1's named switch 36 targets 1e-14 absolute. These new tests await native
  qualification; they do not inherit the strict-core golden's measured proof.
  Relative error is ill-conditioned at J1 zeros; no uniform relative bound
  over neighborhoods of zeros or an interval enclosure is claimed.
- `special::semicircle_hat_weights(h, maximum_taps)` — normalized causal
  semicircle-kernel integrals against linear interpolation hats, shared by the
  nonlinear duct and finite-memory vent radiation owners. The caller supplies
  dimensionless clock/support spacing and a tap budget. Closed-form integrals
  preserve the unit integral and first moment up to roundoff; negative or
  nonfinite weights refuse. Physical impedance, port state and energy accounting
  remain with consumers. The vent's G1 tests compare the transformed kernel to
  the independent Bessel/Struve functions and check second-order time refinement.

## Invariants
- No platform libm on any strict path (sqrt excepted: IEEE-exact).
- Reduction constants are EXACT bit patterns with trailing-zero mantissas
  (j·part products exact) — decimal literals are forbidden there (a 184-ULP
  bug class, regression-tested).
- tanh/sin odd and cos even BITWISE (symmetry by construction).
- exp(0)=1, ln(1)=+0, sin(0)=0, cos(0)=1 exactly; NaN in → NaN out;
  subnormals never flushed.
- Golden hash changes require a schema-bump-style justification.
- The strict-core semantic version and golden fingerprint are public protocol
  inputs, not test-local constants; changing either invalidates downstream
  certificates that bind the prior arithmetic.

## Error model
Total functions; domain violations return NaN/±inf per IEEE conventions.

## Determinism class
Deterministic CROSS-ISA (the strongest class in the workspace) — proven.
The systematic build-configuration evidence is the committed
`trust-root-determinism-matrix.jsonl` (bead f85xj.3.4, regenerated by
`scripts/ci/trust_root_determinism_matrix.sh`): the full fs-math + fs-ivl
batteries green across {aarch64-apple-darwin, x86_64-unknown-linux-gnu} ×
{debug, release} on the pinned nightly, with next-nightly and alternate
codegen flags recorded as explicit NOT-RUN cells rather than omitted. Run
the matrix before and after any toolchain bump.

## Cancellation behavior
Scalar arithmetic is straight-line and needs no poll points. The vector
`quadratic::increment` path polls the caller's cancellation probe every 256
coordinates and around each action; the action receives that same probe and
retains its own bounded checkpoints and typed refusal.
`quadratic::endpoint_work` has the same bounded vector polling and no callback.

## Unsafe boundary
None.

## Feature flags
None (fast-mode platform-libm variants are recorded follow-up scope).

## Conformance tests
Per-function ULP batteries (budget-gated, measured maxima printed as JSONL),
tiny-x expm1 cancellation battery, near-1 ln battery, bitwise symmetry
sweeps, special-value policy table, nudge bracketing, cross-ISA golden hash,
core-only + worst-case-point + constant-integrity regressions
(tests/core_regression.rs). All verified on BOTH reference ISAs.

`tests/conformance.rs` registers three fixed-order exact Casebook records:
the production 25,000-point strict-core fingerprint
`0xeb79cab7a01643e5`; canonical-NaN and exact IEEE next/nudge vectors for zero,
`±1`, and the minimum normal; and known answers for `two_sum`,
`quick_two_sum`, and `two_prod`. Every failure retains the complete canonical
input frame plus exact observed/reference bits. A disclosed `0xF5A70001`
seeded corruption flips bit 0 of the core oracle and proves both the typed red
report and `assert_green` refusal paths. These records make central failures
replay-complete; one local record is not, by itself, a dual-ISA G5 proof.

`tests/frankenscipy_special_oracle_casebook.rs` adds the plan's test-only
FrankenScipy special-function seam for `det::{erf, erfc}`. It compares the
production functions with `fsci_special::{erf_scalar, erfc_scalar}` under a
versioned, canonical input frame. Signed zero and infinity outputs are exact;
canonical NaN is checked by class without a payload claim. Fourteen fixed
`erf` points outside the known weak-oracle band use a 12-ULP agreement margin;
fourteen positive dyadic/integer `erfc` points through 26 have exact `x*x` and
use 16 ULP. Each record checks same-run replay, retains separate observed
output-bit digests, and emits exact computed/reference bits plus the full
input frame on disagreement. The input-frame digests are
`9e82a07fef5e77cd` (special values), `ea07b7ba4630b7ba` (NaN policy),
`6357985eff784c7e` (`erf`), and `3735a50a7ae00f90` (`erfc`). Disclosed seed
`0x5AEC_0000` flips bit zero of the exact `erf(+0)` reference, producing one
replay-identical red record at `b85f44ff0d7d3109` and an `assert_green`
refusal. `fsci-special` is a development dependency only; this tranche is
central package-proof pending.

## No-claim boundaries
- cbrt/log1p: not yet implemented (follow-up bead). (tan/atan/atan2/pow/
  erf/erfc/asin/acos/powi landed via wf9.14, t88x, and 4xnt — see above;
  this line previously understated the implemented surface.)
- `det::powi`: f32 variant not provided; no claim that its bits match
  platform `f64::powi` (the source-level tree is intentionally pinned).
- Trig beyond |x| > 2²⁰: RESOLVED (bead r6r5, `payne` module — see above).
- Fast mode (lower-accuracy feature-flagged variants): BLOCKED on consumers
  declaring tolerable budgets (fs-material/LUMEN) — deliberately not built
  speculatively, per the bead's own instruction.
- The FrankenScipy Casebook is agreement evidence for its disclosed finite
  fixture family, not a forward-error certificate. It does not establish
  Python SciPy execution, arbitrary-input or full-special-function coverage,
  performance parity, or fresh dual-ISA execution. The existing disjoint-path
  test remains the stronger evidence inside erf's known external-oracle-weaker
  cancellation band. `erfc` points at and above the oracle's
  `sqrt(CEPHES_MAXLOG)` cutoff are excluded because that path returns zero
  before fs-math's subnormal-preserving cutoff; the Casebook does not erase or
  adjudicate that declared policy difference. Observed FrankenScipy output
  digests are same-run diagnostics, not cross-ISA goldens.
- The isolated MPFR lane's external-audit labels apply only to the disclosed
  4,096-sample deterministic families and fixed edges. They do not prove the
  budgets exhaustively over binary64, authenticate the surrounding run, or
  extend external coverage to `atan`, `erfc`, `powi`, `asin`, `acos`, or
  `hypot`.
- The nightly ULP-ledger re-measurement lane: the budget-vs-measured tests
  ship here and run in every suite; wiring them into a dedicated nightly
  regression lane belongs to the CI/CD bead family (huq.4 closed; the perf-CI
  bead fz2.4 owns nightly gates).
- Correctly-rounded (0.5 ULP) results: NOT claimed — budgets above.
- dd-oracle billions-scale nightly battery arrives with fs-ivl.

## Complete-sphere interference moments

`special::{SphericalBesselMoments, spherical_bessel_moments}` provides the
scalar, vector and tensor moments of exp(-i x n.e) over the full unit sphere.
It returns double-double j0(x)-1, j1(x), j1(x)/x-1/3 and j2(x), with continuous
zero-separation values. Keeping the two small remainders separate prevents
an early subtraction of their constant baselines from erasing weak
subwavelength radiation. The functions are spherical Bessel functions,
distinct from the existing cylindrical circular-piston J1.

Finite signed inputs are accepted; nonfinite inputs return None. Eighteen
fixed series updates per channel cover |x| <= 1; the large-argument branch
uses one deterministic sin/cos evaluation and reciprocal powers. There is no
allocation, no argument-squared overflow at large x, and no change to the
strict-core operation tree or golden. The series truncation at the switch
is below 1e-40, which is not a floating-point error certificate. Underflow
and ill-conditioned source nulls remain subject to representable range;
no universal relative bound or interval enclosure is claimed.

The added unit regressions cover parity and zero limits, tiny representable
remainders, an independent polar-angle quadrature for all three moments,
the series switch, and finite extreme arguments. These new Rust tests await
native execution; they do not inherit the existing strict-core qualification.
