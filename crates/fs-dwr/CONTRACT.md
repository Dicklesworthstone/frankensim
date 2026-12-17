# fs-dwr CONTRACT

## Purpose and layer

Layer: L3 (FLUX). Dual-weighted-residual goal-oriented adaptivity
(plan §8.6 [F], bead tfz.23): the adjoint solution weights local
residuals by their influence on the quantity being optimized, and ONE
signal drives all four refinement mechanisms — octree h-refinement,
anisotropic metric synthesis, the h-vs-p decision, and wavelet tile
thresholding. In a design-optimization system, accurate OBJECTIVE and
GRADIENT is the goal, not accurate simulation; DWR is the estimator
that knows the difference.

## Public types and semantics

- `GoalContext` / `goal_value`: volumetric goal functionals
  `J(u) = ∫ jw·u` (region averages, windowed integrals) evaluated
  over the built `Space` using its retained active topology and certified
  cut quadrature. Evaluation returns `Result` and refuses missing or
  non-finite nodal/goal evidence rather than substituting zero.
- `estimate` → `DwrEstimate`: primal and adjoint solves on the given
  quadtree, an ENRICHED adjoint solved on `Quadtree::refined_once` (the
  documented higher-resolution enrichment; patch recovery is the recorded
  alternative), and SIGNED per-cell indicators from the full discrete
  residual — interior `∫ f·w − ∇u_h·∇w` plus the Nitsche interface
  terms in fs-cutfem's exact sign convention. `eta_signed`
  approximates `J(u) − J(u_h)`; `eta_abs` is the marking mass. The
  coarse ghost-penalty residual contribution is a deliberately
  omitted O(γh)-scaled correction absorbed into the measured
  effectivity band. The two-level weight is evaluated pointwise as
  `z_{h/2} - z_h`; every requested corner in either active space must
  exist and be finite, so a non-nested topology never becomes a plausible
  zero coefficient.
- `estimate_compliance_controlled` fixes the boundary data to zero and
  the goal weight to the deterministic source `f`. For this symmetric
  problem the primal also solves the coarse adjoint equation. `ScalarSolve`
  retains its space, nodal values, iteration count and typed residual
  measurement for downstream sampling. The enriched solve and active
  hierarchy checks still apply. Stopping between phases returns `Ok(None)`.
  G5 compares the indicators and objective to the general three-solve path.
- `estimate_elasticity_compliance` → `ElasticityDwrEstimate`: vector
  CutFEM compliance estimator with `J_h = b_h^T u_h`. Symmetry makes the
  compliance adjoint equal to the primal, so the enriched weight is the
  pointwise, fail-closed difference `w = u_{h/2} - u_h`; there is no
  second adjoint solve and no missing-node zero fallback. Signed bulk,
  symmetric-Nitsche, outer-traction, and stabilization terms are exposed
  separately. Cell indicators reconstruct `eta_signed`; `eta_abs` is only
  Dörfler marking mass; canonical coarse-face indicators reconstruct the
  reported stabilization correction. `cell_terms` exposes the same signed
  bulk, Nitsche, outer-traction, and ghost decomposition per coarse cell while
  `indicators` remains their complete marking sum. Uniform and balanced
  2:1-graded coarse spaces are both supported; mixed-level ghost evidence uses
  fs-cutfem's exact shared-face patches rather than reconstructing separate
  face geometry in this crate. The estimate also retains each solve's actual
  recomputed Euclidean relative residual and aggregate CG iteration count.
  A future non-Euclidean residual is refused by the typed accessor rather than
  being reported as recomputed algebraic accuracy.
- `ElasticityGhostMethod::CoarseConsistentEnergy`: the elasticity ghost
  term is the coarse consistent-limit correction `+g_h(u_h,u_h)` on the
  actual coarse ghost-face set, split equally between its two cells. It is
  `-g_h(u_h,w)` in the smooth-adjoint limit, where the exact adjoint has no
  normal-derivative jump and `jump(w) = -jump(u_h)`. This avoids inventing
  enriched traces on inactive halves of a coarse ghost face. It is measured
  estimator evidence, not a certified bound.
- `dorfler`: fixed-energy marking, DETERMINISTIC — |indicator|
  descending, cell key ascending on ties, smallest prefix reaching
  θ·total. Bitwise-reproducible (P2).
- `adapt_loop` → `AdaptStep` rows: solve → estimate → mark → split →
  rebalance under CONSTRAINED Dörfler admission. Candidates retain the
  deterministic indicator order, but a local split is committed only when an
  exact fs-cutfem build proves that it preserves the scalar ghost cut band.
  A candidate whose raw split is inadmissible but whose one-cell-inflated
  interface target rises may deliberately advance the entire band to that
  higher target; this preserves the original quality-gated 3-to-4 policy.
  An already-admissible local split remains local. A mismatch at an unchanged
  target is deferred, and lower-ranked candidates continue until the requested
  original indicator mass is actually refined. Ledger-style JSON records dofs,
  J, η, and the count of original indicator cells actually refined.
- `synthesize_metric`: per-cell 2×2 metrics from recovered Hessians
  (two-sided second differences — a one-sided stencil vanishes by
  antisymmetry at an odd layer's inflection, a measured pathology)
  weighted by adjoint importance, anisotropy-capped 100:1, floored,
  and complexity-normalized so Σ√det(M)·|K| meets the target. The
  3D-embedded form is fs-mesh `MetricField`-compatible; unstructured
  execution through fs-mesh's remesher is the consumer wiring.
- `haar_threshold` → `ThresholdOutcome`: 2D Haar with per-coefficient
  budgets taken as the MINIMUM of the local budget over the covered
  block (conservative); DWR-weighted budgets spend accuracy where the
  adjoint says the goal cannot see.
- `h_vs_p` → `Decision`: the smoothness classifier
  `s_K = h·|H|_F/(|∇u|+δ)` routing kinks/layers to h and smooth
  regions to p. Emitting decisions only — executing local p awaits
  the high-order FEEC families.

## Invariants

1. Effectivity: signed estimate over true goal error within [0.5, 1.6]
   on known-truth MMS goals across BOTH frontends (all-embedded disk;
   strong+Nitsche strip) at two levels (dwr-001).
2. G3 monotonicity: `eta_abs` decreases under uniform refinement at
   rate ≥ 1.2 (theory 2; measured ~1.7–2.0).
3. Marking is bitwise-deterministic and the marked set is a MINIMAL
   Dörfler prefix (dwr-002).
4. Goal-oriented beats uniform on localized QoIs: strictly better
   accuracy (≤ 0.5×error) at no more DOFs, accuracy-per-DOF curves
   ledgered (dwr-003).
5. Metric synthesis: implied complexity within 5% of target; layer
   alignment ≈ 1.0; a metric-instantiated graded mesh halves the
   isotropic interpolation error at equal DOF (dwr-004).
6. Weighted thresholding: ≥5× compression with goal impact under the
   budget, and ≥2× better goal impact than unweighted thresholding at
   MATCHED compression (dwr-005).
7. h-vs-p: >90% correct routing on a kink+smooth composite (dwr-006).
8. Determinism: BTree traversal, deterministic solves and marking —
   bit-identical runs.
9. Vector residual signs match fs-cutfem assembly: bulk
   `f·w - sigma(u_h):epsilon(w)`; Nitsche
   `t(u_h)·w + t(w)·(u_h-g) - (beta*mu/h)(u_h-g)·w`; outer
   traction `t_bar·w`; coarse consistent-limit stabilization
   `+g_h(u_h,u_h)`.
   The signed cell allocation reconstructs the term sum to roundoff.
10. Vector compliance effectivity uses an independent reference solve
    finer than the estimator's enriched solve. The signed ratio
    `eta_signed / (J_ref - J_h)` must be finite, non-degenerate, and in
    the fixture's measured acceptance band; `eta_abs` is never substituted
    for the signed numerator.
11. Scalar enrichment is fail-closed with bidirectional direct coverage: every
    enriched active cell has an active direct coarse parent, every coarse
    active cell has at least one enriched active child, and every field or
    coarse/enriched adjoint corner needed by a retained quadrature rule exists and is
    finite. One active child is sufficient; four-child coverage is not
    invented as a stronger topology precondition.
12. A non-final adaptive iteration with marked cells derives its reserved
    balance/enrichment headroom with checked arithmetic. A zero-level grid
    refuses as `InvalidFemInput`; it never underflows or silently wraps the
    refinement ceiling. The marking fraction theta must be finite and in
    `[0, 1]`; theta zero is the documented empty marking and requires no
    headroom.
13. Graded vector integration passes the unmodified compliance indicator map
    into fs-topopt's shared `refine_dwr_cut_band` policy for two consecutive
    positive split waves. Each wave is followed by a successful mixed-active-
    level CutFEM vector re-solve, with deterministic structure, coefficients,
    reconstructed nodes, and compliance on replay.
14. Scalar adaptive refinement is atomic and locality-preserving: every trial
    split is balanced and checked by the exact production `Space::build`
    admission path. When the raw build reports `CutBandNotUniform`, a higher
    one-cell-inflated target authorizes a deliberate whole-band advance. At an
    unchanged target the candidate is deferred rather than promoting its
    connected interface component; every other build refusal propagates. A
    successful wave refines at least theta times the original absolute
    indicator mass, counting indicator cells split as balance or
    authorized-band side effects. Insufficient admissible mass refuses without
    mutating the caller's grid. Ghost-free scalar paths admit the same local
    grades normally.

## Error model

fs-cutfem's `CutFemError` teaching errors propagate unchanged
(build/solve refusals). The scalar estimator and `goal_value` use
`InvalidFemInput` to refuse the level-16 enrichment cap, active-space
parent/child mismatch, missing or non-finite nodal/adjoint-corner data,
non-finite goal/residual terms or totals, retained topology/rule mismatch, a
zero-level adaptive grid that needs another marked refinement iteration, or a
constrained marking wave with insufficient admissible indicator mass. The
adaptive driver also refuses a non-finite or out-of-range marking fraction
before solving or mutating the grid.
Non-finite primal source/boundary callbacks may first surface through the
propagated scalar build/solve teaching error because they enter assembly before
the residual sweep.
The vector estimator makes the analogous refusals through its documented
elasticity-input path and additionally refuses duplicate canonical ghost
faces or failed signed allocation reconstruction. Marking on empty/zero
indicators returns empty. `synthesize_metric`/`h_vs_p` panic (structured
asserts) on non-uniform grids — the documented v1 surface, not a recoverable
state.

## Determinism class

Bit-deterministic across runs on a fixed platform (inherits
fs-cutfem's discipline; no ambient state, no threading). Cross-ISA
golden hashes not yet recorded (follow-up).

## Cancellation behavior

Bounded synchronous loops (solves are fs-cutfem's, estimator sweeps
are linear in cells, and each fixed adaptive iteration tries at most two
admission builds per indicator cell: raw, then optionally target-advanced).
Chunked Cx polling belongs to the fs-exec driver (L3 discipline).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None. The plan marks §8.6 [F]; per the crate-granular gating rule
(fs-cutfem/fs-feec precedent) the frontier surface ships as this
standalone crate.

## Conformance tests

`tests/battery.rs`: dwr-001 effectivity + monotonicity (two
frontends, known-truth goals); dwr-002 marking determinism + minimal
prefix; dwr-003 localized-QoI adaptive-vs-uniform accuracy-per-DOF;
dwr-004 metric synthesis (complexity/alignment/graded-beats-iso);
dwr-005 weighted Haar thresholding vs matched-compression unweighted;
dwr-006 h-vs-p routing. Unit tests: Haar lossless/mean roundtrips.

Scalar adaptivity unit coverage pins the exact certified-inside halo candidate
that would otherwise force a connected cut-band promotion: constrained marking
defers it, advances a lower-ranked safe candidate to the requested mass,
preserves the caller grid on refusal, replays bit-identically, and accepts the
same local grade when ghost stabilization is disabled. A separate fixture pins
the intentional initial 3-to-4 band-target advance, preventing the locality fix
from freezing all interface resolution.

`tests/elasticity.rs`: independent-reference vector compliance
effectivity rows across bulk/traction, embedded-Nitsche/ghost, and
plate-with-hole fixtures; exact zero/empty stabilization evidence when
`ghost_gamma = 0`; signed term/cell/face reconstruction; deterministic
replay; and falsifiable top-decile localization of the non-traction residual
at the hole boundary. That residual is bulk plus ghost in the traction-free
hole fixture; Nitsche remains in the generic decomposition but is zero there.
The separately reconstructed dead-load traction term is intentionally excluded
from that spatial claim because it correctly localizes on the loaded design-box
edge; it remains in the actual marking indicator and effectivity estimate.
Scalar estimator unit regressions cover a missing active nodal corner, a
missing enriched-field corner, non-finite nodal/goal evidence,
fine-to-coarse and coarse-to-fine
active-space mismatch, valid one-child coverage, and level-16 refusal before
`refined_once` can panic. A level-4 disk regression proves that legitimate
absent mapped fine nodes succeed through the coarse-adjoint two-level weight;
a level-15 boundary regression retains exactly one legal enrichment level.
Its graded regression also requires a nondegenerate mixed-level ghost patch,
exact face/operator energy reconstruction, and bit-identical estimator replay.
The feature-gated `fs-topopt/tests/marquee.rs` integration owns the two-cycle
estimate/refine/graded-re-solve composition so this L3 crate does not depend
upward on the L4 policy owner.

## Native material body loads in 3-D two-grid goals

`elasticity3::reaction::estimate_affine_assembled_goal3` accepts the actual
coarse/fine affine goal forms and an optional `MaterialBodyLoads3`. Each native
stencil must belong to its supplied operator, and the fine physical occupancy
must exactly inherit its coarse parent. The native transfer independently
requires the full reference material to be parent-inherited. Refiltered probe
occupancy is refused before reference-load callbacks or field admission.

Body forces enter the actual primal right-hand sides as `B*rho`. Their fine
cell work `rho[cell]*(B^T test)[cell]` augments the existing weak residual before
absolute-value marking, including the coarse-space and finite-solve terms.
For compliance, callers supply total-force goal vectors on both grids, so body
force differences remain in goal transfer. Reaction goals retain their native
gradient and separate prescribed-motion offset transfer. The same four actual
field-residual gates and complete two-grid identity apply; no solver, quadrature
engine or continuum-error claim is added. Preparing both stencils from the same
reference acceleration and supplying the same physical goal remain caller
obligations. `tests/material_goal3.rs` covers native localization, total-force
compliance, affine offsets, and refusal of noninherited occupancy.

## No-claim boundaries

- p-enrichment EXECUTION (local high-order spaces await dcng/FEEC-p;
  this crate emits the routing decisions).
- Unstructured anisotropic remeshing execution (fs-mesh's remesh
  consumes the synthesized `MetricField`-compatible tensors; the
  graded tensor-product instantiation here is the shipped proof of
  the metric's value).
- Patch-recovery adjoint enrichment (higher-resolution solve ships;
  recovery is the cheaper documented alternative).
- The scalar estimator's coarse ghost-penalty residual term (O(γh)
  correction absorbed into its measured effectivity band). The vector
  estimator instead reports the explicitly named coarse consistent-energy
  correction; it is the smooth-adjoint limit of the coarse ghost residual,
  not an exact evaluation against the non-nested enriched field.
- fs-opdsl-generated DWR residual terms (the DSL bead's one-source
  path; the hand path here passes the gates the generated one must).
- Error-Ledger/fs-plan budget reallocation wiring (AdaptStep rows are
  the ledger-ready shape; the composed-budget loop is Bet 12's bead).
- Graded-tree metric recovery and time-dependent (reverse-sweep)
  DWR.
- A certified upper/lower error bound. Every vector `eta` is Estimated;
  effectivity is fixture evidence, not a certificate.
- Physical-work semantics for nonzero embedded displacement data. In that
  case `b^T u` is only the algebraic assembled-load compliance.
- A general vector adaptive-loop driver in this crate. The shipped two-cycle
  proof is deliberately composed in fs-topopt, which owns the band policy;
  arbitrary goal functionals, stopping rules, and optimization-design updates
  remain consumer work.
- Exact treatment of the non-nested active-space variational crime. The
  coarse consistent-energy ghost method is logged on every estimate and its
  adequacy is measured by independent-reference effectivity fixtures.
