# fs-rep-nurbs — CONTRACT

Rational B-spline charts (plan §7.2): bounded EXACT spline algebra, trimmed
patches with certified classification, measured closest-point brackets,
bounded outward unsigned-distance enclosures with exact trim coupling,
and the HONEST Boolean position.

Ambition tags: exact algebra / trims / closest-point [F per bead label;
what is shipped is tested to [S] discipline]; direct B-rep Booleans
deliberately NOT shipped (see the Boolean position).

## Purpose and layer

Layer **L2** (MORPH). Runtime deps: `std`, fs-evidence, fs-exec, fs-geom,
fs-ivl, fs-math. Consumers:
fs-iga (geometry basis = analysis basis), fs-render NURBS tracing
(shares the clipping/Newton machinery), the NURBS↔SDF converter beads
(wqd.11/12).

## Public types and semantics

- `Rat` — exact i128 rational scalar (gcd-reduced, overflow-CHECKED:
  leaving the exactness domain is never silent wraparound). Fallible exact
  helpers return `NurbsError::Exactness`; the present operator traits cannot
  transport it and retain a named panic at that boundary.
- `Scalar` — the field abstraction; the SAME generic basis/curve/surface
  code runs at `f64` (fast) and `Rat` (exact). The conformance suite
  also instantiates it at a test dual, so derivative checks flow through
  the identical code path. Scalar domains explicitly define weight
  admissibility; the f64 path rejects subnormal weights whose multiplication
  by a basis value can underflow an otherwise positive denominator.
- `KnotVector` (finite, nondecreasing, exact clamped-end multiplicity
  `degree+1`, no knot run above `degree+1`), Cox–de Boor basis
  (Piegl–Tiller A2.2 shape). Knot storage and degree are sealed behind checked
  construction and read-only accessors. `AdmittedKnotVector` borrows one exact
  immutable snapshot, so its domain/span/basis path reuses structural validation
  and safe mutation while the view is live is unrepresentable. Owning
  convenience calls remain fallible; basis allocation is fallible and
  triangular degree work shares the defensive legacy ceiling.
  `KnotVector::new_with_cx` returns transactional `KnotConstructionRun` state
  and publishes only a completely validated sealed owner after constant-time
  shape and static work admission.
  `KnotVector::try_clone_with_cx` returns transactional `KnotCloneRun` state
  and publishes only a complete sealed copy after checked work and a 64 MiB
  retained-output gate. The existing trait `Clone` remains a compatibility
  surface without those fallible or cancellable claims.
  `KnotVector::admit_with_cx` returns `KnotAdmissionRun` and publishes the
  lifetime-bound admitted authority only after every validation pass and its
  final checkpoint complete.
  Owning `domain_with_cx` returns transactional `KnotDomainRun` state and
  publishes both validated endpoints together after a distinct final domain
  checkpoint.
  Owning and admitted `span_with_cx` return transactional `KnotSpanRun` state:
  the complete scalar span index or cancellation with no published index.
  Owning and admitted `basis_with_cx` return transactional `BasisRun` state:
  complete span/values or cancellation with no partial row. Owning entry points
  carry one gate through structural admission and the admitted operation while
  preserving aggregate validation-plus-operation work admission; admitted
  entry points reuse immutable source authority without rescanning it.
- `NurbsCurve<S, DIM>` — homogeneous de Boor evaluation in dimensions 0–3;
  construction rejects non-finite homogeneous products rather than accepting
  finite source values whose multiplication overflowed. f64 derivatives
  pass both the explicit legacy order ceiling 64 and structure-sensitive
  retained-net work plus 64 MiB payload ceilings, with fallible reservation
  (homogeneous differencing +
  rational Leibniz, including nonzero rational derivatives above polynomial
  degree). At an interior repeated knot, this API returns only ordinary
  derivatives through the knot's continuity order and refuses requests that
  would silently mean a one-sided jet;
  checked Cartesian or homogeneous construction seals the knot/control
  representation. Cartesian `new_with_cx` and homogeneous
  `from_homogeneous_with_cx` return transactional `CurveConstructionRun`
  state and publish only a completely validated sealed owner. Owning
  `try_clone_with_cx` returns transactional
  `CurveCloneRun` state and publishes only a complete sealed copy after a
  checked work and 64 MiB retained-output gate. `AdmittedNurbsCurve` binds a
  validated immutable snapshot and evaluation consumes its admitted knot view
  without a second structural scan. Owning `admit_with_cx` returns
  `CurveAdmissionRun` and gates the
  lifetime-bound authority after knot and control validation. Its owning and
  admitted `eval_homogeneous_with_cx` entry points return transactional
  `CurveHomogeneousEvaluationRun` state and never publish a partial finite
  homogeneous representation. Its owning and admitted `eval_with_cx` entry
  points return transactional `CurveEvaluationRun` state and never publish a
  partial Cartesian point. Owning evaluation carries one gate through source
  admission and the admitted evaluation; admitted evaluation avoids repeating
  structural validation.
  Its f64-only owning `derivatives_with_cx` carries one gate through structural
  admission and the admitted derivative pipeline. The admitted-only
  `derivatives_with_cx` avoids that source rescan. Both return transactional
  `CurveDerivativesRun` state and publish only a complete Cartesian jet.
  Its owning and admitted `insert_knot_with_cx` entry points return
  transactional `CurveInsertionRun` state and publish only a complete validated
  exact refinement generation. Owning insertion carries one gate through source
  admission and the admitted transformation; admitted insertion avoids
  repeating structural validation.
  Its owning and admitted `remove_knot_with_cx` entry points return
  transactional `CurveRemovalRun` state and publish only a complete validated
  exact coarsening after a cancellable full-representation reinsertion
  verifier. Owning removal likewise spans source admission; admitted removal
  avoids repeating structural validation.
  Within admitted removal, and after successful owning admission, the
  open-domain check and count-derived aggregate work plus 64 MiB
  simultaneously-live derived-storage envelope precede cancellation; one gate
  then spans occurrence discovery, fallible knot/control allocation, exact
  reconstruction, derived validation, reinsertion, comparison, and final
  publication; restored verifier storage is dropped before the final
  checkpoint.
  Its owning and admitted `span_boxes_with_cx` entry points return
  transactional `CurveSpanBoxesRun` state and publish only the complete
  ordered box table. The owning path carries one gate through source admission
  and the admitted builder; the admitted path avoids repeating structural
  validation.
  Its owning and admitted `to_bezier_form_with_cx` entry points return
  transactional `CurveBezierRun` state and publish only a fully validated
  exact derived generation. The owning path carries one gate through source
  admission and the admitted conversion; the admitted path avoids repeating
  structural validation.
  Its owning and admitted `elevate_degree_with_cx` entry points return
  transactional `CurveElevationRun` state and publish only a fully validated
  exact elevated generation. The owning path carries one gate through source
  admission and the admitted elevation; the admitted path avoids repeating
  structural validation.
  EXACT Boehm `insert_knot` under checked aggregate work and a 64 MiB derived
  output envelope; EXACT `remove_knot` under checked aggregate work and a
  64 MiB simultaneously-live derived-storage envelope (reconstruction checked
  with scalar EQUALITY — in `Rat` a proof); Bézier decomposition; EXACT
  `elevate_degree` under a checked aggregate work and 64 MiB
  simultaneously-live derived-payload envelope (per-segment binomial elevation
  reassembled on a full-multiplicity knot vector — valid and
  evaluation-identical, including legal discontinuous full breaks whose
  independent endpoints and raised multiplicity are preserved;
  minimal-multiplicity elevation is a follow-up).
- `NurbsSurface<S>` — sealed tensor-product representation with checked
  Cartesian/homogeneous construction. Cartesian `new_with_cx` and homogeneous
  `from_homogeneous_with_cx` return transactional `SurfaceConstructionRun`
  state and publish only a completely validated sealed owner. Owning
  `try_clone_with_cx` returns
  transactional `SurfaceCloneRun` state and publishes only a complete sealed
  copy after checked work and a 64 MiB retained-output gate.
  `AdmittedNurbsSurface` reuses one source validation through tensor evaluation,
  first partials, and per-span control boxes. Owning `admit_with_cx` returns
  `SurfaceAdmissionRun` and gates the
  lifetime-bound structural authority after U-knot, V-knot, and row-major
  control-net validation. Its owning and admitted
  `eval_homogeneous_with_cx` entry points return transactional
  `SurfaceHomogeneousEvaluationRun` state and never publish a partial finite
  homogeneous representation. Its owning and admitted `eval_with_cx` entry
  points return transactional `SurfaceEvaluationRun` state and never publish a
  partial Cartesian point. Owning evaluation carries one gate through source
  admission and the admitted evaluation; admitted evaluation avoids repeating
  structural validation;
  its f64-only owning `partials_with_cx` carries one gate through structural
  admission and the admitted partials pipeline. The admitted-only
  `partials_with_cx` avoids that source rescan. Both return transactional
  `SurfacePartialsRun` state and publish value plus both first partials only as
  one complete result;
  its owning and admitted `span_boxes_with_cx` entry points return transactional
  `SurfaceSpanBoxesRun` state and publish only the complete U-major, V-minor
  box table. The owning path carries one gate through source admission and the
  admitted builder; the admitted path avoids repeating structural validation;
  its owning and admitted directional `insert_knot_u_with_cx` /
  `insert_knot_v_with_cx` entry points return transactional
  `SurfaceInsertionRun` state and publish only a complete validated exact
  derived surface. Owning insertion carries one gate through source admission
  and admitted transformation; admitted insertion reuses immutable source
  authority without repeating structural validation.
- `TrimLoop`/`TrimmedPatch` — trim curves in EXACT RATIONAL form
  (closure and continuity validated by rational equality, including exact
  left/right-limit agreement at any full knot break). Loop, curve, and
  subdivision storage is sealed; borrowed admitted views bind closure and
  structure validation to the immutable source. Owning `new_with_cx` returns
  transactional `TrimLoopConstructionRun` state and publishes only a fully
  validated closed exact loop. Owning
  `try_clone_with_cx` returns transactional `TrimLoopCloneRun` state and
  publishes only a complete sealed exact copy after the nested curve-copy
  envelope. `TrimmedPatch::try_clone_with_cx` returns transactional
  `TrimmedPatchCloneRun` state after aggregate nested-copy work and retained
  output admission. Owning and admitted
  `reversed_for_hole_with_cx` entry points return transactional
  `TrimLoopReversalRun` state and publish only a complete
  opposite-orientation loop after checked aggregate work/retained-storage
  admission and full derived validation. The owning path carries the same
  caller context through exact source admission before the admitted reversal.
  Aggregate loop-count/structure validation is admitted before the first deep
  scan and spends the same defensive classification budget;
  shell ingestion shares a bounded construction-validation ledger across all
  trims. For degree-one trims with positive weights, `classify` evaluates
  the exact Cartesian segments. Closed-box contact is `Boundary`; after
  separation, half-open ray crossings give the box's winding. Higher-degree
  trims separate from Bézier span hulls before using exact polygon winding.
  Ambiguous hulls subdivide at rational midpoints and return `Boundary`
  at the admitted depth limit.
- `closest_point_curve`/`closest_point_surface` — best-first
  branch-and-bound over rational-Bézier hull boxes (positive weights
  survive de Casteljau, so every sub-segment hull bounds it), one local
  split per iteration, split junctions as free upper-bound samples,
  Newton polish on curves. Returns
  `DistanceBracketEstimate { lower, upper }` with hulls heuristically
  expanded by one ULP. Cartesian division, evaluation and norm
  arithmetic are ordinary f64, so dense-oracle containment is measured
  evidence rather than a rigorous enclosure.
  Owning `closest_point_curve_with_cx` and
  `closest_point_surface_with_cx` carry one `Cx` through bounded source
  admission and the admitted measured search while retaining the aggregate
  source-work charge. An admitted curve or surface also exposes repeatable
  `closest_point_with_cx` without repeating structural validation or adding
  source-admission work to the request. `ClosestPointRun` publishes
  either a complete estimate or `Cancelled`; cancellation never publishes
  admitted authority or a partial frontier-derived bracket.
- `distance` module (behind `nurbs-sdf`; bounded portion of
  `frankensim-sj31i.57.1`): an independent outward unsigned-distance primitive
  for one `AdmittedNurbsSurface<f64>` with positive normal weights.
  `distance_enclosure_with_cx` covers every nonzero original U/V knot-span
  rectangle using interval tensor de Boor directly on the stored homogeneous
  controls. Bound-producing coordinate and norm arithmetic uses `fs-ivl`
  outward bounds. Each
  de Boor blend intersects the convex hull of its inputs; projection also
  intersects a separately outward-projected Cartesian control hull. These
  independent inclusions keep the positive denominator and constrain interval
  dependency even with large weight ratios. A scaled interval Euclidean norm
  avoids avoidable square overflow and underflow. Finite outward arithmetic
  that cannot be retained produces a `NurbsError::Domain` refusal.
  The target is the real rational spline defined by the **stored binary
  homogeneous controls and knots** in the source's Cartesian units, with a
  finite query and positive finite absolute distance-width tolerance.
  Earlier Cartesian construction roundoff is not erased. Repeated knots and
  full-multiplicity discontinuities retain all nonzero spans: the distance is
  an infimum over the entire image, including its limits. An upper bound comes
  only from an interval point evaluation at an actual in-domain parameter;
  a left limit at a discontinuity is never published as that witness.
  A deterministic best-first frontier refines the minimum outward cell lower
  bound, inherits valid parent bounds, and excludes cells only against a
  retained witness upper bound. `SurfaceDistanceRun::Complete` meets the
  requested outward interval width. `Unresolved` retains a valid whole-domain
  enclosure with `SplitLimit`, `WorkLimit`, `MemoryLimit`, or
  `ParameterResolution`; even zero splits can return a useful enclosure.
  Both outcomes carry a `SurfaceDistanceEnclosure` with private fields binding
  the original immutable source borrow, query, tolerance, interval, witness,
  and coverage/work accounting. Insufficient resources to cover all original
  spans produce a refusal instead of a partial enclosure.
  `SurfaceDistanceBudget` shares one charged work allowance across source and
  span scans, hull construction, seeding, and refinement (defensive ceiling
  1,073,741,824 units). Its memory allowance covers simultaneously retained
  source allocation **capacities**, span indices, frontier, and reusable
  evaluation scratch, under a 256 MiB ceiling. Allocation is fallible;
  observed capacities are checked before seeding. Allocator bookkeeping and
  bounded stack storage are outside this payload metric. Cancellation is
  checked every 64 inner source/copy/blend steps, at stage boundaries, and
  after scratch destruction before publication; `Cancelled` carries no
  enclosure, witness, or resumable frontier. The primitive reuses structural
  admission and does not consume the `Cx` budget or own executor scope
  drain/finalization. This untrimmed entry point supplies no trims, sign,
  topology, unique minimizer,
  portable certificate/checker, or scene-field authority. The measured
  `closest` and `sdf` results retain their existing semantics; the broader
  bead remains open.
- `trimmed_distance_enclosure_with_cx` couples that same outward search to an
  `AdmittedTrimmedPatch`, with the result bound to both immutable sources.
  The target is the closure of **actual surface images of kept parameters**:
  in-domain points away from the trim curves with nonzero total winding.
  Ordinary trim boundaries are approached from the kept side. At a full
  surface break, evaluation uses the actual owned span; a left image limit
  belongs only if approached by kept parameters. This is not the image of the
  closed parameter region, which can differ at a discontinuity. Conservative
  closed cells can retain additional unkept limits and leave width unresolved.
  Every cell uses the exact connected-box trim classifier: only `Outside`
  excludes it, while `Boundary` stays covered. Only a point proved `Inside`
  (directly or through its whole cell) supplies a finite upper bound. Binary
  f64 parameters convert to their exact reduced `Rat` values where i128 can
  represent them, with no fixed-grid snapping; unsupported values remain
  `Boundary`, never a kept witness or an exclusion. Compound cell and point
  classification use at most two and four exact refinement rounds respectively,
  and never exceed the admitted trim policy.
  `TrimmedSurfaceDistanceRun::Complete` requires a finite width-closed interval
  and a kept witness. `Unresolved` retains full coverage; if no kept point was
  found its upper bound is +infinity and its witness is absent. `Empty` requires
  exhaustive exact outside exclusion and carries neither a distance nor a
  witness. Empty trim-loop lists have the classifier's zero-winding semantics.
  Geometric and exact-trim work spend the same `SurfaceDistanceBudget` allowance.
  A classifier `Domain` or `Exactness` refusal retains the affected cell as
  `Boundary`, finishes the already-admitted cell coverage, and returns
  `Unresolved` with the `ClassificationRefused` stop and original diagnostic. No work
  allowance is reissued. The memory envelope reserves the classifier's full
  64 MiB defensive peak, actual trim-source allocation capacities, and all
  surface-search payload simultaneously; the reserve is conservative even for
  tiny trims. Cancellation crosses classification, geometry, and final
  publication and returns no partial bound or empty-region verdict.
  The exact trim kernel still has its documented i128 arithmetic boundary:
  generic `Rat` Add/Sub/Mul/Div during curve conversion, subdivision and winding
  can raise a named overflow panic instead of a typed refusal. This path makes
  no total panic-free claim and publishes no result on that failure. It adds no
  sign, topology, portable certificate/checker, scene-field, or executor
  drain/finalize authority; the broader `.57.1` bead remains open.
- `segment_distance_enclosure_with_cx` consumes the outward point-distance lane
  to bound minimum clearance over **every point of a real affine segment**,
  optionally against the exact trimmed target above (plan §7.4). Stored finite
  binary endpoints define `P(t) = (1-t) A + t B`, `0 <= t <= 1`; ordinary rounded
  interpolation does not redefine that path. Each segment cell subtracts an
  outward whole-cell radius from a point-distance lower bound using distance's
  unit Lipschitz property. Every upper bound is re-evaluated between an interval
  affine point at an actual retained parameter and an actual kept surface
  witness. The rounded point-query center is never substituted for that pair.
  Results bind the surface, optional trim, endpoints, tolerance, and witness.
  Zero-length segments and zero split allowances are supported. `Complete`
  requires a finite width-closed interval and witness; `Unresolved` preserves
  full coverage (possibly with +infinity upper and no witness); `Empty` requires
  the nested exact empty-target proof. Strict radius comparison proves swept-ball
  separation or witnessed proximity; equality stays undetermined. A positive
  lower bound excludes intersection on this finite segment only. There is no
  first hit, contact time, normal, signed-solid overlap, or infinite-ray claim.
  `SegmentDistanceBudget` reserves the requested segment frontier and caps each
  nested query by the remaining aggregate work and live memory allowance.
  Nested calls prepay their allowance; only returned work receipts refund its
  unused part. Refusals retain their diagnostic and full attempted allowance.
  A parent cell stays live until both children succeed, so a refusal during the
  second query cannot leave a hole. Trim-classifier refusal prevents completion;
  the inherited i128 arithmetic boundary remains unchanged. Cancellation shares
  the nested gate and final publication checkpoint and returns no partial result.
- `boolean(op, policy)` — THE BOOLEAN POSITION: always a structured
  `BooleanRefusal` in v0. Default policy routes through SDF (convert →
  implicit CSG → re-fit); `DirectCertificateGated` refuses pending a
  coverage-complete continuum watertightness certificate. The current
  sampled sheaf interface-agreement evidence is insufficient. An attempt,
  never a promise.

- `sdf` module (plan §7.3 edge 3, bead wqd.11; [F], behind the
  `nurbs-sdf` feature until its Gauntlet tier is green): the current measured
  NURBS → distance-field approximation. `ShellSdf::distance` uses
  convex-hull branch-and-bound plus damped Gauss–Newton, but its bracket is
  not outward-rounded. The search classifies closed parameter cells against
  the exact trim loops, discards only certified `Outside` cells, retains
  ambiguous `Boundary` cells, and accepts only certified `Inside` witnesses.
  It searches the kept region when the untrimmed closest point is removed,
  including disconnected islands and hole boundaries approached from inside.
  Optional unconstrained polish cannot replace a kept witness with a point in
  a hole. If the split budget finds no kept witness, the query carries an
  infinite upper value and the chart returns `NoClaim`; this is not an empty
  surface certificate or a proved miss.
  `SdfDistanceBudget` bounds splits per surface and one exact trim-work
  allowance shared by all surfaces, cells and witnesses. No classification
  reissues that allowance. The ordinary query uses at least 8,388,608 shared
  trim work units for a trimmed shell, subject to the existing aggregate
  query ceiling; `distance_with_budget_and_cx` admits explicit caller limits.
  A compound cell pass performs at most two exact trim refinement rounds,
  and a point pass at most four, never exceeding the source trim policy.
  Remaining ambiguity drives surface-cell subdivision rather than repeated
  attempts to separate a cell that actually crosses the boundary. Floating
  parameters are enclosed in the existing exact 2^-20 grid before trim
  classification. Very narrow features or unsupported parameter magnitudes
  may therefore remain unresolved. The surface frontier and exact trim
  scratch retain their respective 256 MiB and 64 MiB defensive ceilings;
  these are simultaneously live and are not a caller-owned memory quota.
  The new Cx path is restart-only: `SdfDistanceRun::Cancelled` publishes no
  query, frontier or resumable checkpoint. Exact-trim work exhaustion,
  allocation and arithmetic failures remain typed `NurbsError` refusals.
  The direct Cx query checks the caller's ambient deadline during admission
  and at nested checkpoints. An expired or unenforceable deadline requests
  drain and returns `Cancelled`.
  `ShellSdfChart` construction validates the configured aggregate query work
  and support padding and returns a structured error if it could only refuse at
  evaluation time. `ShellSdf::control_aabb` likewise rejects malformed padding
  and any outward expansion that leaves the finite AABB domain through `Result`
  rather than admitting unbounded support or panicking on public configuration.
  Its transactional `control_aabb_with_cx` preserves padding and checked
  control-traversal work refusals ahead of cancellation, polls after at most 64
  homogeneous controls, and publishes only a complete finite outward box.
  It presents `nurbs-sdf/estimated-signed` under declared local
  orientation or `nurbs-sdf/estimated-unsigned` otherwise; it emits
  `NumericalKind::Estimate`, no Lipschitz authority, and no continuity claim:
  finite-budget best-first selection can switch sampled witnesses.
  `generate_tile` is effort-adaptive under defensive static sample/split
  ceilings, not caller-budgeted (P4 remains successor work): refinement fires
  within two cell diagonals of the surface, and achieved pre-storage measured
  widths, outward-expanded f64→f32 quantization errors, and branch-and-bound
  splits are reported per tile. Finite underflow may produce a signed-zero f32
  sample, but its absolute loss remains visible in the storage-error field. A
  trim-downgraded cell emits
  an infinite sentinel/no usable distance rather than the finite distance to a
  point that is not on the kept surface.

- `refit` module (plan §7.3 edge 4, bead wqd.12; [F], behind the
  `nurbs-refit` feature — which enables `nurbs-sdf`, since the CSG
  sampled forward-converter and interface-evidence loop): the SDF → NURBS
  RE-FIT, the edge that makes the
  honest Boolean policy work (§7.2: Booleans route through F-rep, then
  re-fit when a spline chart is required). v1 pipeline for star-shaped
  domains: radial-bisection sampling ON THE FIELD ITSELF, tensor-product
  B-spline least squares with discrete thin-plate (control-lattice
  Laplacian) regularization, exact G⁰ seam closure by control-column
  tying (G¹ measured). ERROR HONESTY: the spline→field direction separately
  reports `max sampled |f(S)|` and the geometric probe-spacing estimate
  `(L_u+L_v)·Δ/2`, where `Δ = 1/probe` is the per-axis probe spacing, with
  each hodograph coefficient evaluated using its actual clamped knot span,
  `L_u = max_i p‖ΔC_i‖/(u_{i+p+1}−u_{i+1})` (and analogously for v).
  The generic closure API supplies no units, admitted Lipschitz witness, or
  metric-error-bound witness, so it does not add these potentially
  dimensionally incompatible quantities. All arithmetic is ordinary f64 rather
  than outward-rounded. Neither quantity is a continuum field enclosure or a
  Hausdorff certificate. The other direction is the worst retained radial
  sign-bracket-target fit residual; a generic closure supplies no continuity
  or root-existence witness, so this is not named source-surface coverage.
  The report records all three estimates. Features encountered by retained
  projection rays can produce STRUCTURED WARNINGS with parameter and world
  locations; a feature missed by every ray is invisible to this API. The
  standalone `project_radial_with_cx` primitive returns a transactional
  `RadialProjectionRun`: constant-time center/direction/extent refusals happen
  before its first checkpoint, each attempted bracket or bisection sample has a
  preceding checkpoint (two plus 40 on a complete run), and one final
  checkpoint gates publication. `Cancelled` carries neither the narrowed
  bracket nor a provisional radius. This primitive accepts a finite nonzero ray
  direction; it neither requires nor proves that the direction is unit length,
  so the returned scalar is the caller's ray parameter rather than certified
  geometric distance. The open-uniform U/V knot owners bind their
  constructor-validated authority once
  and reuse admitted views for every dense sample basis row; the conservative
  legacy work charge is intentionally unchanged. The patch-density knobs are
  the ErrBudget trade, ledgered.
  The G¹ seam-angle diagnostic evaluates the open `v` interior at the exact
  two `u` seam endpoints. Its report explicitly marks `v=0,1` as excluded,
  because pole-chart tangent directions may be undefined; those endpoints gain
  no implied G¹ authority pending the chart-aware pole audit. After constructing
  the fitted surface, the report binds one admitted immutable snapshot across
  every dense probe, hodograph estimate, and seam-partial evaluation; construction
  validation remains a separate stage, but the report does not repeatedly scan
  the whole control net and knot vectors.

## Invariants

1. **Refinement exactness (the definitive test)**: knot insertion,
   degree elevation, and surface insertion leave evaluation EXACTLY
   equal (rational `==`) at common parameters; insert+remove recovers
   the control net exactly.
2. **G0 laws in exact arithmetic**: partition of unity sums to exactly
   1; clamped endpoints interpolate exactly.
3. **Derivatives match duals**: the generic evaluator instantiated at a
   dual scalar equals the analytic derivative pipeline.
4. **Trim classification never lies**: adversarial fixtures (nested
   square/diamond/island, near-tangent vertices, sliver holes) classify
   correctly; on-boundary points report `Boundary`.
5. **Closest-point estimates cross-check sampled oracles**: dense-sampling
   oracles (1e5 curve samples, 300² surface grid) fell inside `[lower, upper]`
   in the retained fixtures. This is measured evidence, not a universal
   containment theorem.

## Error model

`NurbsError`: `Structure`, `Domain`, `Exactness`. Fallible exact helpers use
`Exactness` for an unrepresentable reduced result. Current `Rat` operator-trait
overflow still panics with a named message because those traits cannot return a
typed refusal (exactness-domain exit — a documented boundary, never wraparound).

## Determinism class

**D0**: exact arithmetic on the `Rat` path; fixed iteration orders
everywhere; best-first ties broken by a monotone logical insertion identity.

## Cancellation behavior

Trim and closest-point subdivision loops carry explicit static iteration
limits. Direct `KnotVector` domain/span/basis admission charges live-knot
validation, worst-case span search, and Cox–de Boor triangular degree work
before allocating or iterating. Borrowed admitted knot, curve, and surface
views make repeated source validation unnecessary for basis, evaluation,
partials, and span boxes. Owning `domain_with_cx` preserves checked
validation-work refusal before one gate spans fixed-stride structural
validation and a distinct final endpoint-pair publication checkpoint.
`KnotDomainRun::Cancelled` publishes neither admitted authority nor one domain
endpoint. Owning `span_with_cx` preserves aggregate
validation-plus-span work refusal before one gate spans fixed-stride source
validation and the admitted search. Cancellation observed during source
validation can precede the later parameter refusal. After source admission,
the admitted path preserves checked span-work then parameter-refusal
precedence, polls the directional linear search after at most 64 span steps,
and gates final index publication. It allocates no payload. Owning
`basis_with_cx` similarly preserves aggregate validation-plus-basis work
refusal before carrying the gate through source validation and the admitted
basis pipeline; the admitted path preserves checked basis-work then parameter
refusal precedence, polls before allocation and publication plus every 64
logical span/initialization/triangle/finite-check operations, and drops all
scratch on `BasisRun::Cancelled`. Source validation and each operation retain
independent defensive ceilings. These primitives do not claim wall-time
preemption, caller-budget consumption, or executor drain/finalize authority;
individual generic-scalar comparisons remain non-preemptible.
`KnotVector::try_clone_with_cx` preserves count-derived work and 64 MiB
retained-output refusal precedence, then polls before and after allocation,
every 64 ordered scalar copies, and immediately before publication.
`KnotCloneRun::Cancelled` exposes no partial vector and drops all allocated
output. The borrowed source is excluded from the retained envelope; allocation,
individual scalar copies, and destruction are non-preemptible. The primitive
performs no source revalidation and claims no wall-time bound, exact caller-budget
consumption, executor drain/finalize, or resumability. Trait `Clone` remains
available but does not acquire these measured-path claims.
Owning `NurbsCurve::eval_homogeneous_with_cx` carries one gate through bounded
source validation and the admitted homogeneous pipeline; the admitted entry
point avoids repeating structural validation. Both continue that gate through
admitted basis construction, poll the four-lane homogeneous accumulation every
64 logical scalar updates, check each accumulated component for finiteness,
and gate final homogeneous publication.
`CurveHomogeneousEvaluationRun::Cancelled` contains no partial representation.
This path does not divide by the weight and therefore makes no
denominator-admissibility, Cartesian-finiteness, regularity, topology, or
geometric-certificate claim. Generic scalar operations remain non-preemptible;
exact caller-budget consumption, executor drain/finalize, and resumability
remain outside the primitive claim.
Owning `NurbsCurve::eval_with_cx` likewise spans source validation and the
admitted Cartesian pipeline; the admitted entry point consumes the same
internal accumulation directly. Both preserve denominator/projection checks
and the existing final Cartesian publication gate without adding the
homogeneous publication checkpoint. `CurveEvaluationRun::Cancelled` contains
no partial point; caller-owned affine budget/drain/finalize semantics remain
outside this primitive claim.
`NurbsCurve::try_clone_with_cx` preserves count-derived copy-work and 64 MiB
retained-output refusal precedence, then carries one fixed-stride gate through
fallible knot allocation/copy, fallible control allocation/copy, and final
publication. `CurveCloneRun::Cancelled` exposes no partial copy and drops all
partial output storage. The borrowed source is excluded from the output
envelope; allocator calls, scalar/array copies, and destructors are
non-preemptible, and the primitive adds no source revalidation, wall-time,
exact caller-budget, drain/finalize, resumability, or geometric-certificate
claim.
`NurbsSurface::try_clone_with_cx` likewise preserves count-derived copy-work
and 64 MiB retained-output refusal precedence before carrying one gate through
the ordered U-knot copy, V-knot copy, outer row table, every fallible inner-row
allocation and row-major control copy, and final publication.
`SurfaceCloneRun::Cancelled` exposes no partial surface and drops all nested
output storage. The retained envelope includes both knot payloads, every inner
row header, and every homogeneous control while excluding the borrowed source.
Allocator calls, scalar/array copies, and nested-vector destruction are
non-preemptible; the primitive performs no source revalidation and claims no
wall-time bound, exact caller-budget consumption, executor drain/finalize,
resumability, surface regularity, topology, or geometric certificate.
`NurbsCurve::derivatives_with_cx` preserves its constant-time dimension, order,
and parameter refusals before carrying one gate through bounded structural
admission and the admitted derivative pipeline.
`AdmittedNurbsCurve::derivatives_with_cx` preserves request,
ordinary-continuity, checked work, and retained-memory refusal precedence, then
polls before every allocation and through derivative-net copies and
differences, reduced knot and basis scans, homogeneous accumulation, the
rational quotient recurrence, and final jet publication.
`CurveDerivativesRun::Cancelled` carries no admitted authority or partial jet
and drops all scratch. The f64 scalar operations and allocator calls themselves
are not preemptible, the conservative legacy envelope is not an exact caller
work-budget ledger, and one-sided jets, executor drain/finalize, and
resumability remain outside the claim.
Owning `NurbsCurve::insert_knot_with_cx` carries one gate through bounded source
validation and the admitted exact insertion; the admitted entry point avoids
repeating structural validation. The insertion phase preserves open-domain,
checked aggregate-work, and 64 MiB derived-output refusal precedence, then
carries the gate through the admitted span search, output allocations and
copies, homogeneous blends, both derived structural-validation passes, and
final generation publication. Source validation and insertion retain
independent defensive work ceilings. `CurveInsertionRun::Cancelled` carries no
admitted authority or partial curve and drops all derived storage. The borrowed
source is excluded from the output envelope; allocator calls and individual
generic-scalar operations are not preemptible, and this primitive adds no
wall-time, exact caller-budget, drain/finalize, resumability, or
geometric-certificate claim.
Owning `NurbsCurve::remove_knot_with_cx` likewise spans bounded source
validation and the admitted exact-removal verifier; the admitted entry point
avoids repeating structural validation. The removal phase preserves its
open-domain check and count-derived aggregate-work plus 64 MiB simultaneously
live derived-storage refusal before observing phase cancellation. Its
fixed-stride gate covers the ordered knot-occurrence scan, fallible knot and
reconstruction/control allocations, the exact forward recurrence and meet
check, both candidate validation passes, restoring insertion, full
representation comparison, and final candidate publication. Source validation
and removal retain independent defensive work ceilings. Restored-generation
storage is dropped before the final publication checkpoint, but the individual
destructor is non-preemptible. `CurveRemovalRun::Cancelled` contains no admitted
authority or partial curve. Interior-knot absence is discovered by the
cancellable source scan, so an already-observed cancellation may win before
that data-dependent refusal. The borrowed source is excluded from the
derived-storage envelope; allocator, destructor, and individual generic-scalar
operations are not preemptible, and this primitive adds no wall-time, exact
caller-budget, drain/finalize, resumability, or geometric-certificate claim.
Owning curve and surface `span_boxes_with_cx` carry one gate through bounded
structural validation and the admitted builder; admitted entry points avoid
repeating source validation. The span-box phase preserves its existing checked
traversal-work and 64 MiB retained-output envelopes before carrying the gate
through output allocation, candidate spans (including skipped zero-width
spans), Cartesian projection/bound updates, and final table publication.
Source validation and span-box construction retain independent defensive work
ceilings. Cancelled variants expose no admitted authority or partial box
vector. Individual allocator calls and generic scalar division/comparison
remain non-preemptible; the APIs add no wall-time, Cx-budget, drain/finalize,
tight-box, topology, or certificate claim, and the documented exact-scalar
overflow boundary is unchanged.
`NurbsCurve::new_with_cx` preserves dimension, count, aggregate validation-work,
and 64 MiB derived homogeneous-control retained-byte refusal precedence before
observing cancellation. The retained envelope excludes the transferred sealed
knot payload, borrowed Cartesian points and weights, allocator rounding, and
spare capacity. One gate then spans ordered knot, weight, and coordinate
validation; fallible homogeneous output allocation; control-order
multiplication; complete underflow and overflow
checks in the synchronous constructor's error order; and final owned
publication. The maximum three active coordinates keep those scans and output
assembly inside the existing conservative 16-work-unit price per control.
Cancellation drops the transferred knot owner and any partial derived output,
but does not own the borrowed inputs. Individual allocator, destructor, and
generic-scalar operations remain non-preemptible, and the primitive adds no
exact caller-budget, wall-time, drain/finalize, resumability, regularity,
topology, or geometric-certificate claim.
`NurbsCurve::from_homogeneous_with_cx` preserves dimension and aggregate
validation-work refusal precedence, then carries one gate through knot
validation and every control-count, weight, finite, Cartesian-projection, and
inactive-lane check plus final owned publication.
`CurveConstructionRun::Cancelled` exposes no partially validated curve and
drops every caller-transferred input. Each synchronous constructor shares its
corresponding validation core. Individual scalar operations and destruction
remain non-preemptible, and the primitive adds no exact caller-budget, wall-time,
drain/finalize, resumability, or geometric-certificate claim.
`NurbsCurve::admit_with_cx` preserves dimension and static work-refusal
precedence, then carries one cancellation gate through both knot validation and
the homogeneous-control weight, finite, quotient, and inactive-lane scans. A
final checkpoint gates `CurveAdmissionRun::Complete`; construction ownership,
`Cx` budget consumption, and executor drain/finalize remain outside the
admission claim.
`NurbsCurve::to_bezier_form_with_cx` preserves dimension and checked source
validation-work refusal precedence, then carries one gate through bounded
structural admission and the admitted conversion. The admitted entry point
avoids repeating structural validation. Both preserve the existing checked
conversion-work and two-generation retained-byte envelope, then poll exact
planning, source copies, repeated target scans, every insertion copy/blend,
both derived knot-validation passes, control validation, and final publication
at phase boundaries and after at most 64 logical operations. Cancellation
drops all partial owned generations and returns `CurveBezierRun::Cancelled`.
Source admission and conversion retain independent defensive work ceilings;
neither API consumes a caller work budget. Individual allocator calls and
scalar operations are not preemptible; the APIs claim a logical-operation
bound, not a wall-time bound, and do not claim `Cx` budget consumption or
executor drain/finalize authority.
Owning `NurbsCurve::elevate_degree_with_cx` carries one gate through bounded
structural validation and the admitted elevation; the admitted entry point
avoids repeating source validation. The elevation phase preserves the
synchronous checked Bezier-conversion plus elevation work and 64 MiB peak-live
derived-payload envelope. The gate spans the reused conversion plan, exact
conversion, fallible metadata and output reservations, knot-run and
candidate-span scans, every four homogeneous-lane blend, knot replication,
both derived validation passes, and final publication, polling after at most
64 logical operations within linear phases. Source validation and elevation
retain independent defensive work ceilings. `CurveElevationRun::Cancelled`
exposes no admitted authority or partial curve. The peak is the maximum of the
conversion peak and the assembly phase holding the converted curve,
distinct-knot and multiplicity tables, and final knot/control payloads together.
The borrowed source, vector headers, allocator rounding, and spare capacity are
excluded. Individual allocator calls, scalar operations, and destructors remain
non-preemptible. The primitive does not claim wall-time bounds, exact
caller-budget consumption, executor drain/finalize, or resumability.
Synchronous owning and admitted elevation share the same non-cancelling core.
Owning `NurbsSurface::eval_homogeneous_with_cx` carries one gate through bounded
source validation and the admitted homogeneous pipeline; the admitted entry
point avoids repeating structural validation. Both evaluate the U basis and
then the V basis under that gate, preserve the synchronous U-major/V-minor
tensor arithmetic order, poll the pair product and four homogeneous lane
updates after at most 64 logical operations, check all four accumulated
components for finiteness, and gate final homogeneous publication.
`SurfaceHomogeneousEvaluationRun::Cancelled` carries no partial representation
and drops any allocated basis workspaces. This path does not require an
admissible weight or divide into Cartesian coordinates, so it claims no
normalization, Cartesian-finiteness, regularity, topology, or geometric
certificate.
Owning `NurbsSurface::eval_with_cx` likewise spans source validation and the
admitted Cartesian pipeline; the admitted entry point consumes the same
internal tensor accumulation directly. Both preserve the lane-three
denominator-refusal-before-poll ordering, continue the fixed-stride remainder
through Cartesian checks, and retain the existing final publication gate
without adding the homogeneous publication checkpoint.
`SurfaceEvaluationRun::Cancelled` carries no partial accumulator or point and
drops any allocated basis workspaces. Generic scalar operations remain
non-preemptible, and neither primitive claims exact caller-budget consumption,
executor drain/finalize, or resumability.
`NurbsSurface::new_with_cx` preserves checked aggregate construction-work and
64 MiB derived row-table plus homogeneous-control payload refusal precedence
before cancellation. Its work envelope composes U/V knot validation,
16 units per borrowed control, four additional assembly units per control,
two row-allocation/publication units per U row, and two fixed phase units.
The retained envelope covers `U * size_of::<Vec<[S; 4]>>() + U * V *
size_of::<[S; 4]>()`; transferred knot payloads, borrowed points/weights,
allocator rounding, and spare capacity are excluded. One gate spans ordered
U/V knot validation; complete row-local shape, weight, coordinate, underflow,
and overflow validation before any output allocation; fallible outer/inner
reservation; U-major/V-minor assembly; and final owned publication.
Cancellation drops both transferred knot vectors and partial nested output but
does not own the borrowed inputs. Individual allocator, generic-scalar, and
destructor operations remain non-preemptible. The primitive adds no exact
caller-budget, wall-time, drain/finalize, resumability, regularity, topology,
or geometric-certificate claim.
`NurbsSurface::from_homogeneous_with_cx` preserves aggregate validation-work
refusal precedence, then carries one gate through ordered U-knot, V-knot, outer
and inner grid-shape, weight, finite-lane, Cartesian-projection, row-major
control validation, and final owned publication.
`SurfaceConstructionRun::Cancelled` exposes no partially validated surface and
drops all caller-transferred nested storage. The synchronous homogeneous
constructor shares the same validation core. It allocates no derived payload
and adds no clone-style retained-output cap. Individual scalar operations and
nested-vector destruction remain non-preemptible, and the primitive adds no
exact caller-budget, wall-time, drain/finalize, resumability, regularity,
topology, or geometric-certificate claim.
`NurbsSurface::admit_with_cx` preserves
checked static work-refusal precedence, then carries one cancellation gate
through U-knot validation, V-knot validation, grid-shape and row-major control
validation, and final authority publication. It allocates no payload and does
not certify regularity, trimming, topology, closest-point bounds, or rendering.
Surface construction ownership, aggregate affine-budget consumption, and
executor drain/finalize remain outside the admission claim; allocator calls
and individual scalar operations are not wall-time preemptible. The owning
`KnotVector::new_with_cx` path preserves constant-time degree/length and static
validation-work refusal precedence, then carries one gate through finite-value,
ordering, multiplicity, clamping, and nonempty-domain validation plus final
owned publication. `KnotConstructionRun::Cancelled` exposes no partially
validated vector and drops the caller-transferred storage. The synchronous
constructor shares the same validation core. Individual scalar comparisons
and destruction remain non-preemptible, and the primitive does not consume
the `Cx` budget or own caller drain/finalize, wall-time, or resumability
semantics. The owning
`KnotVector::admit_with_cx` path applies the
same fixed stride across finite, ordering, multiplicity, and clamping validation
and gates admitted authority at publication. The production `fs-render` ray path
preflights sealed metadata and cancellation, then binds one admitted surface
across domain lookup, seed evaluation, and Newton partials.
Owning U/V surface insertion carries one cancellation gate through bounded
source validation and the admitted exact transformation; admitted entry points
reuse immutable source authority without repeating structural validation.
After owning admission, both paths preserve open-domain, conservative aggregate
work, and 64 MiB requested derived-payload refusal precedence, then cover
directional span lookup, direct tensor Boehm row/control assembly, both knot
copies, inserted-knot and complete surface validation, and final publication.
Source validation and insertion retain independent defensive work ceilings.
`SurfaceInsertionRun::Cancelled` carries no admitted authority or partial
surface and drops all derived storage. The payload model includes both knot
arrays, every row-vector header, and all homogeneous controls while excluding
the borrowed source; allocator rounding and individual generic-scalar
operations are not preemptible. These methods claim no wall-time, exact
caller-budget, drain/finalize, resumability, or geometric certificate.
`NurbsSurface::partials_with_cx` preserves its constant-time U-then-V parameter
refusals before carrying one gate through bounded structural admission and the
admitted partials pipeline. `AdmittedNurbsSurface::partials_with_cx` preserves
U-then-V parameter, aggregate-envelope, and ordinary-derivative refusal order
before carrying that gate through both basis rows, the sequential U and V
isocurve contractions, both shared curve-derivative engines, and final tuple
publication.
`SurfacePartialsRun::Cancelled` exposes neither the value nor one directional
jet and drops all temporary nets and derivative scratch. It proves only one f64
value/first-partial request on one structurally admitted source: construction,
one-sided jets, regularity, normals/orientation, geometric certificates, exact
caller-budget consumption, wall time, drain/finalize, and resumability remain
outside the claim.
`TrimLoop::admit_with_cx` carries one gate through exact curve/knot admission,
both endpoint evaluations, full-break continuity traversal, and final
lifetime-bound authority publication. `TrimLoopAdmissionRun::Cancelled`
publishes no admitted view. Polling is fixed-stride between logical knot-run
and continuity checks; an individual exact-rational operation is not
preemptible. The primitive does not consume caller budget or own surrounding
request drain/finalize, wall-time, or resumability semantics.
`TrimLoop::new_with_cx` reuses that full admission pipeline for the
caller-transferred exact curve, then adds a final checkpoint before publishing
the owned loop. `TrimLoopConstructionRun::Cancelled` exposes no loop and drops
the transferred curve. Construction allocates no derived loop payload; the
sequential endpoint basis scratch retains its existing bounded allocation
policy. Allocator calls, exact-rational operations, and destructors are
non-preemptible, and this primitive adds no exact caller-budget, wall-time,
drain/finalize, resumability, topology, classification, or certificate claim.
`TrimLoop::reversed_for_hole_with_cx` first carries its `Cx` through exact
source-loop admission, then reuses the resulting lifetime-bound authority in
the admitted reversal without rescanning the source. Cancellation observed
during source admission can precede reversal-plan refusals. Once source
admission completes, `AdmittedTrimLoop::reversed_for_hole_with_cx` preserves
count-derived aggregate work and simultaneously-live retained-storage refusal
precedence, then carries the same `Cx` through fallible reversed-knot
allocation, exact same-sign-safe knot mirroring, fallible reversed-control
allocation, ordered fixed-stride copies, full derived loop admission, and final
owned publication. Source admission and reversal retain independent defensive
work ceilings.
`TrimLoopReversalRun::Cancelled` exposes no partial loop and drops all derived
storage. The borrowed source is excluded from the retained envelope; allocator
calls, individual exact-rational operations, and destructors are
non-preemptible. The primitive adds no `Cx` budget consumption, wall-time,
drain/finalize, resumability, topology, or geometric-certificate claim.
`TrimLoop::try_clone_with_cx` inherits the nested exact curve copy's
count-derived work and 64 MiB retained-output refusal precedence, then carries
the same `Cx` through fallible knot/control allocation, fixed-stride ordered
copies, and final sealed-loop publication. `TrimLoopCloneRun::Cancelled`
exposes no partial loop and drops all partial output storage. The borrowed
source is excluded from the output envelope; allocator calls, exact-rational
copies, and destructors are non-preemptible, and the copy performs no source
revalidation. It proves representation identity only: closure, continuity,
topology, classification, exact caller-budget consumption, wall time,
drain/finalize, and resumability are outside the claim.
`TrimmedPatch::try_clone_with_cx` preserves a constant-time loop-count lower
bound before cancellation, then uses one fixed-stride metadata pass to admit
`K + 4C + 4L + 2` aggregate work for `L` loops, `K` knots, and `C` homogeneous
controls. Work refusal precedes the 64 MiB retained-output gate, which covers
the outer `TrimLoop` table, all exact knot payloads, and all homogeneous control
payloads while excluding the borrowed source. The same `Cx` spans fallible
outer allocation, ordered nested `TrimLoop` copies, table moves, and final
publication. `TrimmedPatchCloneRun::Cancelled` exposes no partial patch and
drops all partial nested output. Allocator rounding/spare capacity is outside
the requested-payload model; allocator calls, exact-rational copies, and nested
destruction are non-preemptible. The copy revalidates no source and adds no
topology, classification, exact caller-budget, wall-time, drain/finalize, or
resumability claim.
`TrimmedPatch::admit_with_cx` retains the constant-time minimum loop-count work
refusal ahead of cancellation, then carries the same caller gate through the
exact aggregate validation-work scan, every nested loop/curve admission, and
final patch-authority publication. Plan and loop-table traversal polls at most
every 64 logical entries in addition to the nested curve/loop gates.
`TrimmedPatchAdmissionRun::Cancelled` exposes no partially admitted loop table.
Individual exact-rational operations remain non-preemptible, and the primitive
does not consume the `Cx` budget or own caller drain/finalize, wall-time, or
resumability semantics.
Owning and admitted trim `classify_with_cx`/`classify_box_with_cx` preserve the
componentwise box-order and constant count-only work refusals ahead of
cancellation. One caller gate then spans owning patch admission when needed,
persistent-source accounting, exact U-then-V witness construction, Bezier plan
and conversion scans, span-box assembly, ordered offending-interval scans,
midpoint insertion and reconversion, exact control-polygon winding, cleanup,
and terminal verdict publication. `TrimClassificationRun::Cancelled` carries
neither a partial winding nor `Inside`, `Outside`, or `Boundary`. Linear loop,
box, interval, and polygon traversal polls at most every 64 logical entries in
addition to the nested curve gates. Individual allocations, exact-rational
operations, and derived-curve/vector destructors remain non-preemptible. These
paths retain the static defensive work ceiling and do not consume an affine
`Cx` budget, own request drain/finalize, promise wall-time preemption, or expose
resumable subdivision state.
Owning trim classification now binds one admitted patch/loop/curve generation
through exact Bezier conversion, span boxes, and winding. Its checked conversion
plan charges scan/insertion work and old-plus-new curve storage before the first
clone; all patch-owned source curves, each subdivision insertion, and the
simultaneously retained converted curve, span boxes, and offending intervals are
admitted under a 64 MiB defensive peak before allocation. Offending intervals
use fallible reservation and winding projects controls on demand without
retaining a second polygon. An admitted patch can classify repeatedly without
revalidating its immutable source.
Degree-one loops use one ordered pass over projected vertices, with work
reserved for the edge scan and any diagonal determinants. After proving
separation from the loop, linear-only patches use a box corner as their
winding witness. Checked determinants that cannot separate the box retain
`Boundary`. This path requires no derived curve, span table or interval
allocation. Higher-degree loops retain their midpoint, subdivision, and
lease-admitted scratch path.
For positive-area search cells, a straight edge coincident with a cell side
or touching a corner can leave the open interior disjoint. If every loop
separates from that interior and its total winding is zero, the cell can be
excluded. Kept points disjoint from the trim have an open neighborhood,
which would intersect the cell interior even for a point on a cell edge.
The closed-box classifier retains boundary contact, and both distance
searches still require a strict inside verdict for each point witness.
Curve closest-point execution now validates its immutable source once, consumes
the exact Bezier conversion plan, pre-reserves the admitted heap extent, and
reuses the admitted source for optional derivative polish. Its 256 MiB payload
ceiling composes the borrowed source with the maximum of conversion,
converted-curve plus queue/frontier/scratch, and post-release derivative-polish
phases; the converted curve and queue are dropped before polish. The owning
wrapper rejects malformed requests before scanning the source, while an
`AdmittedNurbsCurve` can repeat closest-point calls without rescanning source
structure. Owning `closest_point_curve_with_cx` preserves malformed-request
then count-derived source-work refusal order before carrying one `Cx` through
bounded structural admission and the admitted search; its aggregate preflight
includes that source-admission charge. The admitted-only
`closest_point_with_cx` path keeps malformed-request and count-only pre-scan
work refusals ahead of cancellation while using zero source-admission charge
for its already validated reusable snapshot. Both continue the same `Cx`
through Bezier planning/conversion, seed copies and hulls, heap traversal, de
Casteljau splits, Newton polish, final evaluation, and publication. Linear and
triangular logical work polls at most every 64 operations, with explicit gates
around owned allocations and bounded heap operations. `Cancelled` publishes no
admitted view or partial estimate; cancellation inside optional
derivative/evaluation kernels is not downgraded to a polish miss.
Individual allocator, heap, scalar, and destructor calls remain
non-preemptible. This measured primitive does not consume the caller budget,
own request-drain-finalize, promise wall-time preemption, or provide resumable
frontier state. Surface closest-point execution follows the same
malformed-request before source-scan order and exposes an admitted repeat path.
It reuses that source admission through conversion planning and final
evaluation, pre-reserves the exact `seed_leaves + max_splits` heap extent,
bounds every push, and prices
log-height heap operations. Its stage-faithful knot-insertion, expanded-grid,
run-scan, and queue-seeding estimate is charged before conversion, including
when the requested split budget is zero; degree-scaled de Casteljau split work
and the worst retained queue/scratch frontier are admitted before allocation.
The conversion preflight reuses the directional insertion engine's own
per-generation work and 64 MiB derived-output envelope at the largest planned
generation, so an admitted closest-point request cannot first discover that
nested refusal after conversion begins.
Its 256 MiB requested-payload ceiling composes the borrowed source with the
maximum of exact-conversion allocations, the converted surface plus traversal
frontier, and that retained search state plus final basis-evaluation workspace.
The conversion bound covers surface row tables and the exact overlap of the
largest old/new direct tensor insertion generations; it does not claim
allocator metadata, rounding, or pre-existing spare source capacity.
Owning `closest_point_surface_with_cx` preserves malformed-request then
count-derived source-work refusal order before carrying one `Cx` through
bounded structural admission and the admitted search; its aggregate preflight
includes that source-admission charge. The admitted surface
`closest_point_with_cx` path keeps request and count-only pre-scan refusals
ahead of cancellation while using zero source-admission charge for its already
validated reusable snapshot. Both poll the ordered U/V planning scans, fallible
source clone, alternating exact U-then-V conversion, U-major and V-minor seed
copies/hulls, both patch-split axes, heap traversal, optional center evaluation,
cleanup, and final publication. Fixed-stride loops observe the gate at most
every 64 logical operations; `Cancelled` never carries an admitted view,
partial frontier, or bracket, and cancellation from optional evaluation is not
treated as an ordinary evaluation miss. Converted storage and the frontier
remain live through final evaluation as admitted by the aggregate envelope.
Individual allocations, heap calls, scalar operations, and nested-`Vec`
destructors remain non-preemptible; cleanup latency, caller-budget consumption,
wall-time preemption, resumability, and request-drain-finalize ownership remain
explicit no-claims.
Complete refit construction paths are not migrated yet; they make no claim of
caller-budgeted preflight or end-to-end validate-once execution. The currently
migrated building blocks are narrow exceptions. The standalone radial-projection
primitive
`project_radial_with_cx` validates its constant-time request before polling,
polls at the start of each attempted sample for up to 42 field calls (42 on a
complete run), and gates its complete radius behind a final publication
checkpoint. It drops the local bracket on cancellation, but does not consume a
caller budget or preempt a field closure already in flight, drain/finalize
caller work, or make
`refit_radial` cancellation-aware.
`build_open_uniform_refit_knots_with_cx` preserves checked positive degree,
control/order/count arithmetic, aggregate fill-plus-sealed-validation work, and
requested knot payload ahead of allocation. One caller gate spans fallible
reservation, ordered leading clamp/interior/trailing clamp fill, complete
`KnotVector` validation, and final owner publication, polling after at most 64
filled or validated entries. `RefitOpenUniformKnotRun::Cancelled` drops partial
or fully filled but unpublished storage. Vector headers, allocator
metadata/rounding, spare capacity, and destructor latency are excluded from the
retained envelope; individual allocations remain non-preemptible. The primitive
does not consume a caller budget, migrate refit orchestration, own
drain/finalize, promise wall-time preemption, or grant fit/geometric authority.
`close_refit_u_seam_with_cx` takes exclusive ownership of a rectangular control
net and admits count-derived shape/finite-validation/midpoint work plus requested
row-header and control payload before scanning. One caller gate spans bounded
shape and finite-coordinate checks, deterministic componentwise midpoint tying
of the first and last U rows, and final publication. Cancellation or error drops
the consumed net, so no partially tied owner escapes. The primitive allocates no
numerical payload; spare capacity, allocator metadata/rounding, input-drop
latency, and scalar-operation wall time remain outside its envelope. Exact G0
closure grants no G1, surface-validity, caller-budget, drain/finalize, or
resumability authority.
`evaluate_refit_dense_basis_with_cx` consumes an admitted knot generation and
preserves aggregate basis-plus-dense-expansion work plus the maximum of nested
basis scratch and active-basis-plus-dense-row requested payload ahead of the
first nested allocation. The caller gate spans admitted span/basis evaluation,
fallible dense-row allocation, zero fill, active-value placement, and final
publication, with fixed-stride polling inherited by the basis core and after at
most 64 dense entries. `RefitDenseBasisRun::Cancelled` exposes neither a
partial nonzero basis nor a partial full-axis row. Borrowed knots, vector
headers, allocator metadata/rounding, and spare capacity are excluded from the
retained envelope; individual allocator calls remain non-preemptible. This
primitive does not consume a caller budget, migrate sampling/refit
orchestration, own drain/finalize, promise wall-time preemption, or grant fit or
geometric authority.
`build_refit_sample_basis_row_with_cx` composes two admitted knot generations
under deterministic U-then-V request precedence. Aggregate work covers both
nested dense-basis phases and the complete row-major tensor fill; retained-byte
admission covers the maximum of U scratch, retained U plus V scratch, and both
dense axis rows plus the output row before the first nested allocation. One
caller gate spans both basis evaluations, fallible output reservation, finite
tensor arithmetic, fixed-stride fill, and final publication. Cancellation drops
all local rows. Spare capacity, allocator metadata/rounding, scalar wall time,
caller-budget consumption, drain/finalize, conditioning, and fit/geometric
authority remain outside this measured primitive.
`assemble_refit_right_hand_sides_with_cx` preserves sample/target count
compatibility, count-derived row/value validation and all three `B^T targets`
workloads, and requested three-vector output payload before its first checkpoint.
One gate spans bounded rectangular-row, finite-target, and finite-weight
validation; three fallible zero-output allocations; deterministic row-major
three-axis accumulation with finite arithmetic checks; and final publication.
Cancellation drops all partial RHS vectors. Borrowed sample rows/targets, vector
headers, spare capacity, allocator metadata/rounding, scalar wall time,
caller-budget consumption, drain/finalize, conditioning, solve, fit, and geometry
authority remain outside this measured primitive.
`summarize_refit_residuals_with_cx` preserves sample/target/parameter count
compatibility, sample-row versus rectangular control-net dimensions,
count-derived borrowed validation and U-major point-evaluation work, and the
worst-case retained warning payload before its first checkpoint. One gate spans
bounded shape and finite-value validation, fallible exact warning reservation,
deterministic paired-parameter residual/RMS/max accumulation with finite
arithmetic checks, localized warning construction, and final publication.
`RefitResidualSummaryRun::Cancelled` exposes no provisional statistic or
warning. Borrowed sample rows, targets, parameter pairs, and control net; vector
headers; spare capacity; allocator metadata/rounding; scalar wall time; caller
budget consumption; drain/finalize; and destructor latency remain outside the
envelope. The outputs measure only the retained pairs and grant no field,
zero-set, Hausdorff, topology, continuum-fit, or geometric-distance authority.
`measure_refit_field_probe_with_cx` composes the complete cell-center grid size,
the conservative admitted Cartesian-evaluation work envelope for every probe,
and the exact peak requested nested basis-buffer payload before its first
checkpoint. One caller gate spans deterministic row-major parameters, both
nested basis/evaluation paths, a cancellation check immediately before each
opaque field call, finite absolute-value reduction, and final scalar
publication. Cancellation exposes no provisional maximum. Evaluations are
sequential, so their peak temporary payload is not multiplied. The closure is
opaque: an in-flight call is non-preemptible, and its cost, side effects, units,
continuity, Lipschitz behavior, zero-set meaning, distance semantics, and
between-sample behavior remain outside the envelope and authority. The measured
scalar does not consume a caller budget, migrate refit orchestration, own
drain/finalize, or establish a field or geometry certificate.
`assemble_refit_normal_with_cx` preserves checked dimensions, finite
non-negative regularization, count-derived aggregate work, and the 256 MiB
requested dense-output envelope ahead of its first checkpoint. One gate then
spans borrowed row-shape and finite-value validation, fallible zero-matrix
allocation, deterministic `B^T B` accumulation, the five-point thin-plate
stencil, finite-arithmetic checks, and final publication, polling after at most
64 logical scalar operations and around every row allocation. Cancellation
drops the entire partial matrix and returns `RefitNormalAssemblyRun::Cancelled`.
The borrowed sample matrix, allocator metadata/rounding, and spare capacity are
outside the retained envelope; individual allocator calls are non-preemptible.
This primitive does not consume a caller budget, factor or solve the matrix,
migrate the refit pipeline, own drain/finalize, promise wall-time preemption, or
grant conditioning or fit-quality authority.
`factor_refit_normal_with_cx` consumes one dense matrix after count-derived
worst-case work admission and carries a single gate through square-shape,
finite-value, and exact f64 symmetry validation; deterministic lower-triangle
Cholesky factorization; and final publication, polling after at most 64 logical
scalar operations. `RefitNormalFactorRun::Cancelled` exposes no partial factor
and drops the transferred matrix. The primitive allocates no derived numerical
payload; transferred storage, allocator metadata, and destructor latency are
not caller-budgeted. It does not solve a right-hand side, prove conditioning,
migrate `refit_radial`, consume a `Cx` budget, own drain/finalize, or promise
wall-time preemption.
`solve_refit_normal_with_cx` borrows a completed factor, consumes one
right-hand side, and preserves constant dimension plus count-derived work
refusal before its first checkpoint. The shared gate spans square lower-factor
shape, finite/positive-diagonal and right-hand-side validation, deterministic
forward/back substitution, finite-arithmetic checks, and final publication,
with at most 64 logical scalar operations between polls.
`RefitNormalSolveRun::Cancelled` exposes no partial substitution state and drops
the transferred right-hand side without modifying the factor. It allocates no
derived numerical payload and does not prove conditioning, consume the `Cx`
budget, migrate the pipeline, own drain/finalize, promise wall-time preemption,
or cover destructor latency.
`assemble_refit_control_net_with_cx` consumes three completed coordinate
vectors after checking the rectangular axis product, exact vector lengths,
aggregate finite-validation/U-major fill work, and the peak overlap of all
transferred coordinate payload plus requested output rows before its first
checkpoint. One gate spans finite coordinate validation, fallible outer/row
reservation, deterministic Cartesian assembly, and final net publication.
Cancellation or error drops every transferred vector and partial row. The
three transferred `Vec` headers, spare input capacity, allocator
metadata/rounding, scalar wall time, and destructor latency remain outside the
envelope. The primitive consumes no caller budget and grants no solve,
conditioning, fit, seam, or geometric authority.
`estimate_refit_surface_lipschitz_with_cx` consumes an already admitted surface
view, preserves count-derived control-traversal work refusal before its first
checkpoint, and carries one gate through the complete U/V hodograph-hull scan,
finite projection/norm/coefficient checks, and final tuple publication. It
polls after at most 64 control visits and allocates no numerical payload;
`RefitLipschitzEstimateRun::Cancelled` publishes neither directional value.
The ordinary-f64 outputs remain measured estimates rather than outward
enclosures and grant no field regularity, certified Lipschitz, distance,
sphere-tracing, or no-tunneling authority. The primitive does not consume a
caller budget, migrate the report/refit pipeline, own drain/finalize, or promise
wall-time preemption.
`measure_refit_seam_g1_with_cx` bounds its 46 U-partial evaluations with the
admitted surface-partials envelope before its first checkpoint. It contracts
the V value basis, so tangential knots need only a well-defined value at the
fixed V parameter. The same caller gate spans U=0 then U=1 partials at the
23 fixed interior V parameters, stable tangent normalization, finite-angle and
degeneracy reduction, and final tuple publication; nested partials retain their
existing parameter, continuity, temporary-payload, allocation, and
finite-arithmetic refusals. Evaluations are sequential, so their exact peak
requested temporary payload is not multiplied. Cancellation exposes neither a
running maximum nor a partial degenerate count. Positive infinity is an
intentional complete no-claim result when a retained tangent direction is
zero. The ordinary-f64 diagnostic excludes both V endpoints and grants no G1
continuity, pole, topology, geometric-error, or certification authority; it
does not consume a caller budget, own drain/finalize, or promise wall-time
preemption. The SDF shell rejects malformed
point/tolerance input before surface planning, reuses the immutable surface and
trim admission established by shell construction through closest and Gauss-Newton
polish, and carries the winning admission into gradient, orientation, and
regular-witness sign work.
It reuses the same split/frontier model, exports worst-case seed and split heap
coefficients into its aggregate work gate, and additionally charges
structure-sensitive polishing, sign-repair, and trim coefficients; a shell for
which even a zero-split query exceeds the ceiling is not constructible. The SDF
control-support primitive has an effective fixed-stride `Cx` checkpoint and
final publication gate. `distance_with_budget_and_cx` carries one gate through
conversion, kept-region search, trim classification, polish and publication.
`ShellSdfChart::eval` carries the caller's Cx through that query, gradient
partials and regular-witness sign fallback. For trimmed surfaces the
substitute stays on the original owning spans and an exact inside verdict
must cover its entire connecting parameter box. This classification spends
the query's remaining trim allowance. Cancellation returns the non-finite
`NoClaim` sample. Nested kernels retain their fixed-stride
polling; destructors, allocators and wall-time preemption remain outside this
claim.
Normal Chart evaluation checks the caller's absolute deadline at those same
checkpoints. A missed deadline or a timed context without an ambient clock
returns the non-finite `NoClaim` sample and requests executor drain through
the caller's cancellation gate. Use `eval_with_cx` for a typed deadline or
quota stop and a caller-owned shared work and poll ledger.

The caller can carry one `Cx` and `AdmittedBudget` through
`ShellSdf::new_with_cx`, `ShellSdfChart::new_with_cx`,
`ShellSdfChart::eval_with_cx`, and `generate_tile_with_cx`. Admit the
accountant with `AdmittedBudget::admit_ambient`. Each entry point checks the
cancellation gate, ambient clock, limits and memory ledger against that
admission before spending quota. Shell admission checks the existing shape
caps before it visits any trim slot. Each exact trim work charge is reserved
before loop, knot, control and endpoint validation, against both the existing
shell ceiling and the caller's cost quota. Shell surface planning charges its
validation and knot scans before reading the source. Its nested knots,
control-net validation, Bézier plan, and query subdivision span counts observe
the same cancellation gate, deadline and poll quota. Chart preparation
charges its plan scan and
control support before traversal. Point and tile queries charge the admitted
search envelopes using that same accountant. Interruption exposes neither
an unfinished shell or chart nor a measured sample from interrupted work.

With an operation lease, moving buffers into a shell admits the capacities
of the surface and trim arrays, knot vectors, control-net rows, trim loops
and their curves. A budgeted chart adopts existing buffers on the same
terms. The charge follows the shell into the chart until storage drops.
Leased geometry requires the same memory ledger, including when the caller
uses a cloned handle. An unleased chart can still be borrowed as externally
owned geometry. The execution path reserves the planned closest-search
frontier and conversion peak, the differential workspace, and exact-trim
generation and classification scratch on the caller's lease. The upper
bound covers requested payload, and caller-side allocation before transfer,
allocator overhead and thread stacks are outside that accounting.

The chart retains the control-support box and distance plan validated at
construction. Each point query checks its coordinates and reuses that plan.
`generate_tile_with_cx` walks the same x-fastest grid and uses the same
coarse and fine distance estimates and f32 storage as `generate_tile`. The tile
validates both search plans once and checks its sample and value-buffer limits
before allocation. A caller-owned `AdmittedBudget` reserves the conservative
whole-tile work envelope before sampling, and retains the charge on an
interrupted run. Reusing one accountant across tiles shares cost and poll
quotas. Its checkpoints cover planning, both nested searches, sign witnesses,
storage and the final publication boundary. The published
`SdfTileOutput` holds the quantized sample allocation's lease until drop.
With a lease, insufficient bytes return a typed memory refusal before the
affected allocation. The nonfallible `Chart::eval` reports a lease fault
to its executor and returns a no-claim value. Cancellation or work-budget
exhaustion returns a typed stop with no tile. The tile is restart-only and exposes no
checkpoint or partial buffer. The caller still owns executor-scope
drain/finalize and the nested kernels retain their static frontier caps.
The individual legacy point and refit routes do not charge this accountant.
The complete P4/P7 orchestration gate remains open.

Structural admission proves representation well-formedness only. It does not
grant enclosure, geometric certification, cancellation, caller-budget,
allocation-completeness, replay, or downstream publication authority.

## Unsafe boundary

Zero `unsafe`.

## Feature flags

All OFF by default per the Ambition-Tag rule:
- `nurbs-distance` [F] enables outward point and segment clearance, including
  the trimmed distance primitives. It gates `distance`, `segment_distance`,
  and `trimmed_distance` independently of the SDF adapter.
- `nurbs-sdf` [F] enables the NURBS→SDF converter and implies `nurbs-distance`.
  It gates the `sdf` integration target and remains opt-in pending its Gauntlet tier.
- `nurbs-refit` [F] — the SDF→NURBS refit (implies `nurbs-sdf`; its current
  acceptance evidence is sampled and does not close a continuum certificate).
  Gates the `refit` integration target.

## Conformance tests

`tests/conformance.rs` (JSON verdicts, suite `fs-rep-nurbs/conformance`):
nb-001 exact G0 laws + derivative-vs-dual through the generic evaluator;
nb-002 six random rational curves: insertion/elevation evaluation-exact +
insert/remove lossless round trip; nb-003 adversarial trim battery
(nesting, tangency, slivers, boundary honesty); nb-004 measured curve +
surface brackets vs dense oracles plus non-finite, scaled-norm,
adjacent-float termination, multiplicity, and rational-high-derivative
regressions (iteration stats logged, no enclosure claim); nb-005 the
Boolean policy refusals with teaching routes; nb-006 exact surface
refinement + partials vs central differences.

## No-claim boundaries

- **No direct B-rep Booleans** — by design, not omission. The SDF route
  is the product; the direct path requires the successor coverage-complete
  continuum watertightness certificate. The sampled interface evidence from
  wqd.13 is intentionally insufficient for that authority.
- **Degree elevation emits full-multiplicity knot vectors** (valid,
  evaluation-identical, with discontinuous full breaks preserved rather than
  silently healed); minimal-multiplicity reassembly is a follow-up.
- **Closest-point and NURBS→distance brackets are measured estimates.** The
  one-ULP hull expansion is heuristic and cannot authorize `Enclosure`, exact sign,
  a 1-Lipschitz field, or no-tunneling. The fs-ivl/Taylor path with outward
  rational projection, norm bounds and interval Newton is the certified upgrade.
- **Greville/Gauss quadrature tables for IGA** land with the fs-iga
  consumer (tfz.9), which owns the quadrature accuracy claims.
- **`Rat` is i128-bounded**: deep repeated refinement can exceed the
  exactness domain; the current failure is loud and named. Converting that
  boundary to a fully fallible exact-arithmetic API remains required before
  hostile inputs can be treated as an ordinary data path.
- Ray intersection shares this machinery but ships with the LUMEN
  chart-backend bead (qfx.2).

## No-claim boundaries (sdf converter)

- Lower estimates come from f64 control-hull boxes; near MEDIAL AXES (many
  equidistant patches) and pole-degenerate parameterizations, bracket
  widths converge slowly with splits — the documented budget trade
  (~1e-3 at 2000 splits/cell, 2.6e-4 at 8000 on the unit-sphere tile).
  Interval-Newton (Krawczyk) contraction of the projection equations is
  the upgrade path when fs-ivl grows 2-D machinery.
- Sign is estimated from the declared local B-rep orientation; the winding-style
  fallback for imperfect shells lands with the quarantine/census beads
  (fs-io owns mesh-side honesty).
- The kept-region B&B does not certify a global closest point, trim-boundary
  minimizer, sign, topology or a requested error tolerance. Finite witnesses
  still yield only measured f64 brackets. Insufficient subdivision, ambiguous
  trim cells or the rationalization grid may leave no kept witness, in which
  case the converter widens to `NoClaim` rather than using a removed point.

## No-claim boundaries (refit)

- v1 parameterization is RADIAL (star-shaped domains around the given
  center; the bracket failure is a structured teaching error).
  General-topology segmentation over the dual-contoured mesh (wqd.10)
  is the upgrade path.
- The generic refit accepts an arbitrary scalar closure and therefore grants
  no field, zero-set, or distance authority. Even a proven 1-Lipschitz field
  satisfies `|f(x)| ≤ dist(x,Z)` (the opposite direction from the upper
  geometric bound a Hausdorff claim needs); a geometric promotion requires a
  separate metric-error-bound witness such as `dist(x,Z) ≤ κ|f(x)|`, plus
  outward-rounded evaluation and coverage evidence. Min/max CSG fields do not
  acquire that authority automatically.
- Retained radial sign-bracket-target → spline evidence is sampled at the
  projection grid: a feature no ray hits is invisible, and without admitted
  continuity/root-existence evidence the target is not authorized as a point
  on a source surface. Density is the caller's knob. The warning channel
  reports only a retained paired-parameter residual above threshold; it does
  not distinguish thin geometry from smoothing, inadequate global density,
  conditioning, noise, or stateful caller-field behavior.
- The legacy closure API uses validated dimensions plus a conservative live-
  payload allocation estimate, fallible checked reservations before initializing
  every stage-owned numerical `Vec`/matrix buffer, and fixed
  probe/algorithmic-work ceilings with stage-named checked product/sum
  accounting so malformed or arithmetically unrepresentable configurations
  refuse before evaluating the field. Refit-owned U/V knots reuse their sealed
  constructor validation across all sample-row basis evaluations. Allocator
  metadata, diagnostic strings, arbitrary
  closure cost, and every small transient are not a complete memory or time
  budget. These caps are process constants, not caller budgets. The synchronous
  `refit_radial` dense pipeline still has no workflow-wide `Cx`; only its
  separately exposed one-ray primitive has per-evaluation checkpoints and a
  transactional publication gate. Typed admitted-field authority, ledgered
  caller budgets, bounded cancellation latency for arbitrary field calls and
  the remaining dense stages, and outward-rounded geometric certification
  remain explicit successor work.
- G¹ cross-seam continuity is measured, not enforced; pole rows are
  least-squares-collapsed, not pinned.


## Certified Affine-Arithmetic NURBS Distance & Homotopy Sign (`certified_distance`, `certified_sign`)

- `certified_distance::certified_distance_nurbs_surface` evaluates Cox–de Boor
  basis functions over admitted knot spans in correlated `fs_ivl::affine::Affine`
  arithmetic with outward-rounded Chebyshev positive-weight reciprocals (`O(h^2)`
  wrapping instead of `O(h)` plain-interval explosion), strict positive-weight
  preflight (`WeightEnclosureNonPositive`), coverage-complete best-first B&B,
  and outward-rounded witness evaluation.
- `certified_sign::certified_signed_distance_nurbs_shell` combines certified
  unsigned NURBS distance bounds with `fs_rep_mesh::CertifiedWindingTree` under
  the strict homotopy guard `d_lo > cage_hausdorff_ub`, returning
  `CertifiedInside`/`CertifiedOutside` only when both distance and winding
  bounds separate cleanly and returning honest `IndeterminateSign` otherwise.
- `certified_sign::admit_closed_shell_topology` gates global sign and uniform
  field-chart authority behind a content-addressed `ClosedShellTopologyReceipt`
  verifying finite vertices, non-degenerate triangles, closed oriented
  2-manifold edges, single-cycle vertex-link manifoldness (rejecting pinch /
  bowtie vertices), per-component outward-rounded interval signed volume with
  strict nesting for negative-volume cavities (rejecting inverted and opposing
  multi-component shells), and non-adjacent triangle-triangle self-intersection
  freedom, with cooperative `Cx` cancellation checkpoints. Shells without an
  admitted receipt preserve unsigned distance enclosures and refuse sign
  promotion (`TopologyNotAdmitted`).
- `certified_sign::build_certified_uniform_field_chart` publishes an exhaustive
  1-Lipschitz uniform field chart (`CertifiedNurbsFieldChart`) with four
  strictly non-confusable authority grades (`UnsignedEnclosure`,
  `LocalOrientationEstimate`, `GloballyCertifiedSign`,
  `UniformFieldChartAuthority`), three-valued cell classification (`Inside`,
  `Outside`, `BoundaryOrUnknown`), outward-rounded half-diagonal 1-Lipschitz
  uniform envelopes `[c_lo - r_cell, c_hi + r_cell]`, cell-count budget caps,
  and transactional `Cx` cancellation (zero partial chart published).
- `certified_checker::verify_certified_nurbs_field_chart` independently
  reconstructs exhaustive grid partition coverage, raw closed-manifold mesh
  topology, outward half-diagonals, 1-Lipschitz uniform bounds, three-valued
  sign soundness, and cell/chart hashes without sharing the builder's decision
  code, failing closed on gaps, duplicates, reordering, bounds shifts, forged
  Lipschitz envelopes, unsound signs, hash tampering, or authority laundering
  (verified by `scripts/ci/nurbs_authority_e2e.sh --case closest-sdf`).
- Both modules are purely additive and leave `sdf.rs` and `closest.rs` untouched.
