# fs-topols CONTRACT

## Purpose and layer

Layer: L4 (ASCENT). Level-set topology optimization (plan §9.5 [S/F],
bead 7tv.12): shape-gradient velocity advection with topological
derivatives for hole nucleation — genuine, mathematically justified
topology changes. The level set IS the geometry: physics is evaluated
by fs-cutfem's canonical elasticity operator directly on the evolving discrete SDF
with zero meshing anywhere in the loop.

## Public types and semantics

- `optimize::{require_traction_support, require_cantilever_support}`: shared
  fixed-load admission for single-load and multi-load compliance, sampled
  stress, DWR assessment, optimization and checkpoint recovery. Every declared
  traction band must remain strictly inside material over its entire bilinear
  trace, including zero-objective-weight scenarios. Nonfinite geometry, gaps,
  absent material and uncertain/cut support refuse. CutFEM's active-boundary
  traction integration is unchanged; topology optimization cannot reduce its
  declared load by removing the material beneath it. G3 consumer tests check
  interior gaps and consistent single/multi-load values; G4 refusal tests
  preserve caller geometry and prevent admitting an invalid checkpoint.
  The fixed-run and checkpoint engines also share the material-law admission,
  load-pad retention, Q1 Sobolev matrices, snapshot hashing and solver controls;
  resume does not maintain a second copy of those numerical primitives.
- `GridSdf`: nodal φ on a uniform `[0,1]²` lattice, bilinear between
  nodes, implementing fs-cutfem's `CutSdf`. The enclosure is EXACT up
  to an outward roundoff pad — a bilinear attains its extrema at the
  corners of any axis-aligned rectangle, so a box's range is the hull
  of per-cell clipped-corner evaluations (certified classification
  holds on the moving geometry). Horizontal, vertical, and point boxes
  lying exactly on lattice lines still visit an adjacent cell and return a
  finite enclosure; they do not degrade to `Interval::WHOLE`.
- `weno::advect` + `Velocity::{Linear, Normal}`: WENO5 (Jiang–Shu)
  spatial stencils with TVD-RK3 time stepping under a CFL number;
  linear advection for the order battery, Godunov/Rouy–Tourin normal
  flow `φ_t + v_n|∇φ| = 0` for the optimizer; band-masked updates.
- `fim::redistance` → `RedistanceAudit`: fast-iterative-method eikonal
  relaxation (Godunov upwind updates, alternating-order Gauss–Seidel
  to an order-independent fixed point) with the interface FROZEN at
  values reconstructed from zero crossings; audits carry the sampled
  zero-set Hausdorff drift (units of h) and |∇φ|−1 statistics — the
  redistancing-frequency policy's inputs. `zero_crossings`/`hausdorff`
  are the audit primitives.
- `veloext::extend_velocity`: interface-normal extension by
  ascending-|φ| upwind sweeps (deterministic ordering).
- `topder::topological_derivative`: the compliance sensitivity to
  infinitesimal traction-free hole insertion (plane-strain
  Amstutz-form coefficients), NUMERICALLY GATED — the battery punches
  a real hole and checks the measured compliance change against
  `DT·πρ²` within a documented first-order band, so wrong signs or
  scales cannot ship. `nucleate`: greedy best-gain hole punching with
  spacing, box-edge margins (clamps/loads excluded), and per-event
  ledger rows (`NucleationEvent`).
- `stiffness_limit::limit_field` → `LimitField`: a displacement and an energy
  threshold that show how stiff ANY layout of a given area could be. For every
  layout `Ω` of area at most `A`, every `u` that vanishes on the clamp and every
  `m >= 0`, `C(Ω) >= L(u)² / (m A + ∫ max(e(u) − m, 0))`. The field is the
  displacement of a plate of variable thickness with the same total material
  (15 thickness updates, sparse LDLᵀ). This module proves nothing: any field and
  threshold give a valid limit, and `fs-checker` recomputes it. At area 0.45 the
  canonical load gives 9.68, 10.24 and 10.49 J at levels 3, 4 and 5.
- `optimize::optimize_compliance` + `OptimizeSettings`/`Cantilever` →
  `OptimizeReport`: the descent loop — CutFEM solve (traction-free Γ,
  strong box-edge clamps, a checked right-box-edge traction band), nodal
  strain-energy densities sampled inside material, normal extension,
  fs-adjoint Sobolev H¹ smoothing, one interface move per iteration with
  `v_n = clamp(ln(w/ℓ), −1, 1)`, where `ℓ` is the median boundary energy
  density and also the multiplier each row reports (`boundary_speeds`),
  redistance + audit, then a scheduled material-area
  projection (`schedule_material_area`: a common nodal offset moves the
  area at most 0.04 toward the target per update, cannot overshoot it,
  and holds it within 1e-3 once reached; best effort, since the plain step
  stands if no offset meets the tolerance on a very coarse grid).
  `ell0` and `mu_al` are still checked but no longer steer any optimizer. Until
  2026-12-22 the velocity was `w − ℓ` divided by its LARGEST value, which the
  stress peaks at the clamp and the load pad set, so most of the boundary hardly
  moved: the
  32-step bracket ended at 23.38 J with settings that now give 12.29 J. The
  multi-load optimizers use the same speeds, holes and area schedule, with the
  weighted sum of the cases' energy densities, or the governing case's for the
  worst weighted case; one load of weight one repeats the single-load run bit for
  bit. With the old rule, four families of one to three loads all ended a 32-step
  level-5 run in a refused solve; all eight runs now finish. They
  cannot hold a member width: a load on the right plus one on top ended with a
  member of 0.05 cells and gave 12.4 J in the worst case on its own grid, 38.7 J
  on one twice as fine (2026-12-22). The worst-case search follows only the governing case;
  there the other case once rose by a third in one step. Scheduled nucleation by EXCHANGE RATE
  (`topder::nucleate_by_exchange`): a hole is punched where the compliance
  topological derivative `DT(x)` is below `Λ`, the median interface
  `σ:ε = 2w`. Because the area is re-projected, a hole is a trade of interior
  material for boundary material, so the gain is `(Λ − DT)·πρ²`. Keep-outs
  cover only the clamped strip and the load pad; free edges need only room
  for the hole. The node must be `ρ + h` deep. The former multiplier
  threshold and six-radius margin on ALL edges never admitted a hole on the
  canonical bracket. With move 0.5 and hole radius 2 cells it now ends at
  12.10 J with three openings along the clamped side; the same shape solved on
  levels 6 and 7 has 12.41 and 12.59 J (2026-12-30, ghost penalty 0.1). Ledger rows
  with compliance, volume, ℓ, drift, and FNV snapshot hashes. The load is
  definitionally zero outside the checked `EdgeBand`; unrelated SDF cuts on
  the same edge are skipped, while a caller-supplied cut through supported load
  refuses before mutation. After every optimizer-owned advection,
  redistancing, or nucleation update, a deterministic two-cell-deep
  non-design material pad is retained around the loaded band with one cell of
  endpoint clearance. Per-iteration ledger rows and `OptimizeReport` retain
  the number of nodal assignments made by that policy.
  fs-topols constructs `IsotropicElastic` and calls fs-cutfem directly; the
  historical Nitsche and ghost coefficients are multiplied by
  `(lambda + 2*mu)/mu` so removing the fs-solid compatibility facade does not
  change the discrete operator. The solver retains its `1e-12` relative gate
  and 60,000-iteration cap.
  Reported compliance is canonical assembled-load `b^T u`, not the former
  node-mask/trapezoid proxy. With zero body force and embedded displacement
  data here, it is the exact discrete external work.
- `OptimizeSettings::member_width` (`HeldWidth { width, from_step }`): a smallest
  member width for `optimize_compliance`. The width at a boundary point is the
  diameter of the largest disc that touches the outline there and stays inside.
  Up to `from_step` the run is the one without a width, bit for bit. At that step
  each narrower member is tried widened and removed, narrowest first, at the same
  area, and the stiffer plate stays; material over the target area is charged
  `2ℓ` per unit area. From then on no hole opens, narrower members are widened,
  corners sharper than the disc are rounded, material the clamp does not hold is
  removed and the area follows its schedule. The load pad is as deep as the width.
  Widths below two cells or above half the box are refused, and the multi-load
  and projected optimizers refuse any width. `OptimizeCheckpoint` holds it as the
  uninterrupted run does, bit for bit, wherever it is stopped and resumed. The bottom, top and loaded
  edges bound a member along them; the clamped edge does not. The width is held on
  the study's bilinear level set to about 0.05 cells. One pass over the members is
  not a search over all their combinations. On the 32-step bracket at level 5
  (compliance in J at levels 5, 6 and 7, 2026-12-31): free 12.103, 12.415, 12.589
  with a narrowest member of 0.40 cells; 3 cells 12.313, 12.531, 12.689; 4 cells
  12.261, 12.431, 12.600. At level 6 with 64 steps, 6 cells give 12.288 J, then
  12.385 J at level 7 and 12.424 J at level 8. Dropping members by their share of
  the load during the whole run was tried and rejected: later holes undid it, and
  compliances ran from 11.7 to 14.4 J with the width (2026-12-22).
- `member_width::narrowest_member`: the narrowest member of any level set by rays
  straight into the material from a lattice finer than the grid. It uses neither
  the discs nor the outline samples of the step that holds the width. A ray counts
  where it leaves within 60 degrees of straight across. Where the two sides
  converge, material must go on one cell further that way: the tip of a corner is
  no member, a neck between two holes is one.
- `optimize::material_volume`: certified cut-quadrature area of
  `{φ < 0}`.
- `GridSdf::material_area_enclosure(halvings)`: proved lower and upper
  bounds on the area of `{φ < 0}` for the exact bilinear field. Each grid
  cell is halved up to `halvings` times; a piece whose certified range is
  below zero counts as material, one at or above zero as none, and a piece
  still cut at the end only in the upper bound. For a power-of-two `n` both
  sums are exact; at most `2^26` finest pieces per side.

## Final-design goal-error assessment

`assess_compliance_dwr` and `assess_compliance_dwr_controlled` evaluate the
unchanged final bilinear level set through fs-dwr's canonical vector-compliance
estimator. Clamp, typed load support, material, quadrature, stabilization,
60,000-iteration cap per solve and 1e-12 recomputed Euclidean residual target
match `evaluate_compliance_design`. The original geometry is solved on its
declared uniform grid and one finer grid; no projection, redistancing, or
optimization step is performed. Assessment admits levels 1..=5 and enriches
through level 6.

`ComplianceDwrAssessment` binds the original nodal snapshot and material area
to coarse/enriched compliance, signed DWR estimate, absolute indicator mass,
bulk/Nitsche/traction/ghost decomposition, DOF counts, actual recomputed
Euclidean residuals and actual CG iteration counts. These are Estimated
numerical quantities, not certified continuum bounds. Absolute indicator mass
is a marking signal, not an interval radius; algebraic residuals do not bound
discretization error.

`assess_weighted_compliance_dwr[_controlled]` assesses the actual linear
weighted-sum objective over 1..=16 independent traction cases, including cases
with zero objective weight. Each case uses the same material, clamp, support,
traction and solver settings as `evaluate_robust_sampled_stress`, with two
solves on the unchanged geometry. Forces are never summed. Ordered weighted
sums combine coarse/enriched compliance, signed estimates, absolute indicator
masses and residual terms; per-case loads and numerical evidence remain
available. The library test compares every coarse compliance bitwise with the
sampled-stress owner and checks quadratic load scaling and phase cancellation.
This estimates compliance error only, not stress error or stress feasibility.
Worst-case objectives are not supported by this linear-sum assessment.
Cases run sequentially, with cancellation before each two-solve case and before
publication; a stopped attempt returns no partial family. Levels 1..=5 bound
enrichment at level 6. No optimum or certified continuum-error bound follows.

Cancellation checks bracket the entire two-solve estimator. A stop returns no
partial assessment and cannot mutate geometry. There is no cancellation point
inside its assembly, solves or residual integration. Focused G3 tests compare
the exact canonical coarse evaluation, quadratic load scaling and a thinner
geometry; G4 tests stop before estimation and before publication. The CLI
consumer supplies admission budgets and retains accepted geometry before work.

## Invariants

1. Enclosure containment holds on the DISCRETE moving geometry
   (bilinear corner-hull law, dense-sample battery).
2. WENO order on smooth advection: measured order > 1.6 at the finest
   pair, absolute error < 5e-4 after half a revolution (tls-001;
   design order 3 with RK3 dominates asymptotically).
3. Redistancing moves the sampled zero set < 0.2h, restores
   |∇φ| = 1 to mean deviation < 0.05, and is idempotent (< 0.05h on
   repeat) — tls-002.
4. Extension is constant along interface normals (radial fixture
   deviation < 0.15 across a 0.13-wide annulus) — tls-003.
5. Volume is conserved under rigid rotation through five
   advect+redistance cycles within 1%, with per-cycle drift audits
   < 0.25h (tls-004 — the drift POLICY evidence).
6. Sensitivities are numerically gated: topological-derivative
   prediction vs a real punched hole and shape-velocity prediction vs
   a real uniform boundary motion both land in [0.25, 4]× with the
   right SIGN (tls-005) — the bead's adjoint-vs-FD gate.
7. The cantilever descent converges to the volume target within 0.05,
   stabilizes (tail variation < 20%), fires nucleation with positive
   predicted gain producing a GENUINE interior hole (flood-fill
   verified), keeps every redistancing drift < 0.5h, and BEATS the
   trivial uniform-band design at equal volume (tls-006). The actual final
   optimizer field also crosses the L4→L2 honesty boundary: cell-center
   sampling into fs-topo's public `VoxelField` must yield exact cubical
   `b0 = 1`, `b1 >= 1`, and `b2 = 0`; the H0 persistence filtration's
   face-connected alive-component count is retained separately for
   localization, and an independent repeat reproduces the complete audit
   identity bitwise.
8. Determinism (P2): two descent runs produce bitwise-identical FNV
   snapshot sequences.
9. Typed right-edge load support (G0/G3): aligned or non-aligned checked bands
   wholly inside material solve deterministically; an SDF crossing through
   the supported band refuses. Non-finite/non-positive load magnitudes, band
   half-widths outside `[0, 0.5]`, and material settings outside the canonical
   finite coercive plane-strain regime refuse before the level set mutates.
10. LOAD SUPPORT IS NON-DESIGN: once the initial canonical solve admits the
    caller geometry, every optimizer-owned geometry update restores a
    two-cell-deep right-edge material pad extending one cell past both support
    endpoints. The complete supported segment remains strictly material on the
    next solve. The policy scans only the last three lattice columns, records
    every changed-node count, and replays exactly; it never weakens canonical
    cut-edge refusal or fills unrelated columns.

## Error model

fs-cutfem's `CutFemError` propagates unchanged from physics solves.
`InvalidElasticityInput` names
invalid cantilever load/band data, invalid optimizer material data, or the
canonical typed-support refusal when the initial SDF cuts a loaded segment.
Optimizer-owned erosion of an already-admitted load pad is repaired by the
explicit bounded non-design policy and recorded, not passed to the solver or
silently accepted. The
inherited certified plane-strain bound is `(lambda + 2*mu)/mu <= 4`,
equivalent for the isotropic card to `nu <= 1/3`; larger values refuse rather
than entering the unsupported near-incompressible regime. Structured asserts
(panics) guard programmer contracts: lattice/grid alignment, nodal-array
lengths, non-uniform grids where v1 requires uniform. Audits never silently
degrade — drift and gradient deviations are returned, not clamped.

## Determinism class

Bit-deterministic across runs on a fixed platform: BTree/index-ordered
sweeps, deterministic solvers underneath, snapshot hashes asserted
bitwise in the battery. Cross-ISA goldens not yet recorded.

## Cancellation behavior

Bounded synchronous loops (fixed iteration counts, FIM sweep caps,
CFL-bounded step counts). Load-pad retention adds at most three lattice-column
visits per geometry publication. Chunked Cx polling belongs to the fs-exec
driver (L4 consumes fs-cutfem's canonical L3 kernel directly).

## Unsafe boundary

`#![deny(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

None. §9.5's [S] core (evolution, redistancing, coupling) and the [F]
nucleation operator ship together as a standalone L4 crate per the
crate-granular gating rule.

## Conformance tests

`tests/battery.rs`: tls-001 WENO order; tls-002 FIM audits +
idempotency; tls-003 normal extension; tls-004 volume conservation +
drift policy; tls-005 numerical sensitivity gates (DT vs punched
hole, shape velocity vs FD); tls-006 the cantilever descent (volume,
stabilization, nucleation with interior-hole flood-fill proof,
determinism, recorded/replayed load-pad intervention, final typed-support
validity, beats-trivial-at-equal-volume). tls-006 additionally sends that
same final field—not a synthetic replacement—through fs-topo's production H0
persistence and exact cubical Betti oracle after a one-cell extrusion. A
versioned fs-obs receipt binds both crate versions, the optimizer's final
snapshot, every sampled level-set bit, grid metadata, threshold, Betti tuple,
and persistent material-component count. A repeat must reproduce the receipt
bitwise; the receipt explicitly records whether face-connected persistence
localization agrees with the closed-cube Betti component authority. Disclosed
filled-void and two-island mutations must respectively erase the tunnel and
produce exactly two components before the passing `ConformanceCase` can be
emitted. Unit tests: enclosure
containment including degenerate lattice-aligned boxes, planar extension,
typed aligned-band success/replay, supported-cut refusal, deterministic strict
load-pad retention without unrelated-column fill, and invalid fixture/material
no-mutation refusals.

## No-claim boundaries

- SIMP cross-validation on a SHARED fixture: fs-topopt's SIMP is
  3D-tet-based while this crate is 2D plane strain — a
  dimension-matched pairing (2D density pipeline or 3D level set)
  closes it; recorded follow-up. The shipped quality gate is
  beats-trivial-at-equal-volume plus the sensitivity gates.
- Octree narrow bands (uniform-lattice bands ship; fs-rep-sdf tile
  storage wiring is the consumer path per the plan's shared-substrate
  design).
- 3D, multiple load cases, stress constraints, compliant mechanisms.
- Certified clipping of an SDF-cut loaded edge segment is not claimed; typed
  support refuses that case. The optimizer's non-design pad prevents its own
  evolution from creating that unsupported case; it is not a cut-edge
  quadrature implementation. The two-point rule is exact for the shipped
  constant traction times Q1 edge shapes, but no quadrature-error claim is made
  for arbitrary traction callbacks.
- fs-adjoint Hadamard boundary-form velocities (the volumetric
  energy-density form ships; the Hadamard trace form composes when
  the FEEC trace machinery lands).
- Perimeter/curvature regularization beyond Sobolev smoothing;
  velocity CFL coupling to BAND MAINTENANCE beyond the shipped
  one-move-per-iteration policy.
- The vessel flagship's lip-channel fixture (§15.3) — the cantilever
  classic ships; the flagship composes downstream.
- The output audit is exact for the sampled cubical solid only. Cell-center
  sampling can miss sub-cell features of the continuous bilinear `GridSdf`, so
  it is a resolution-scoped cross-layer audit rather than a continuous-topology
  theorem. fs-topo's shipped persistence pairing is H0; the nucleated planar
  hole is checked by exact cubical `b1`, not laundered into an H1 persistence
  claim.

## 3-D Adaptive Octree CutFEM Topology Optimization (`topopt3d`, bead `q61wp.19`)

- `topopt3d::optimize_3d_cantilever` composes `fs-cutfem::elastic3::adaptive::AdaptiveElasticity3`,
  `Octree3`, `AdaptiveTransfer3`, `SampledSdf3`, and `quad3` for zero-remeshing 3-D compliance
  minimization under a binding material volume constraint.
- **Volume-conserving Helmholtz filter:** solves `(diag(V) + r^2 L_w) rho_tilde = V rho` over
  `AdaptiveElasticity3::filter_edges()`, preserving total material volume identically (`1^T V rho_tilde = 1^T V rho`)
  with exact discrete adjoint `dJ/drho = V (diag(V) + r^2 L_w)^{-1} (dJ/drho_tilde)` verified
  against centered finite differences.
- **Equal-material feasible baseline & cross-representation checks:** records the feasible
  equal-volume/equal-load baseline compliance, DWR-marked 2:1-balanced octree refinement via
  `AdaptiveTransfer3::cell_residuals`, Goodhart finer-rung compliance delta, and an independent
  matched-PDE body-fitted CSR Q1 hex cross-solve (`fs-sparse::Csr`, zero calls to `CutElasticity3`).
- **No-claim boundaries:** `topopt3d` certifies discrete algebraic residuals, exact discrete
  filter/scale adjoints, conservative `quad3` domain-volume enclosures, and bounded cross-solve
  agreement. It does not claim continuum optimality, L4 experimental validation, or global KKT
  uniqueness.

