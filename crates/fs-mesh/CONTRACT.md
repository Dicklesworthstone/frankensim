# fs-mesh — CONTRACT

## Purpose and layer

`structured_hex` (IRP M1.3-W1b) owns deterministic HEX20/HEX27 mapped-block
connectivity, canonical local reference-node tables and Gmsh 17/12 permutations.
`extruded_box_hex` requires explicit SI box lengths, positive cell counts,
family, node/element budgets and Cx. `profile_extruded_hex` requires every
increasing x station and positive rectangular width/depth/centre, then retains
them in a piecewise-linear trilinear extrusion. No undercut depth is inferred.
Global node IDs follow sorted logical half-grid coordinates; HEX20 omits face
and body centres rather than returning unused nodes. Adjacent cells share all
retained face nodes. Counts refuse before mesh allocation; generation polls
Cx by station/cell/node/output element, and cancellation publishes no mesh.
The module's `structured_hex_*` G0 tests cover exact node counts, conformity,
replay, cap/cap+1, profile sample retention and malformed data. Solid-element
Jacobians, mass and physical convergence are tested downstream in fs-solid;
these outputs make no unstructured meshing, curved-CAD or global intersection
claim. No dependency on fs-solid is added at this layer.

`planar` (IRP M1.2-W6) is an additive L2 constrained-triangle owner for explicit
outer loops and holes. Exact `orient2d`/`incircle` signs control topology;
deterministic cavity recovery and unconstrained-edge hole flooding retain
source segments and exclude holes. Bounded circumcentre insertion and segment
bisection refine size/angle; acute input vertices and incident exempt triangles
are recorded without rounding tips. Success audits Euler characteristic,
polygon area and every nonexempt angle. Metric arithmetic remains f64; work
exhaustion and unrepresentable exact-collinear midpoints refuse. This is not
a universal finite-precision termination theorem or a continuum CAD certificate.
Parametric loops require an explicit second-derivative bound and chord
tolerance; sampling uses the interpolation bound `max|p''| dt²/8`. Its bound is
caller-supplied, not independently certified. `PlanarMesh::refine_uniform`
provides nested h-refinement at fixed polygonal geometry and preserves source
chains; descendants of acute-corner exemptions require a new quality audit.
All paths poll Cx cancellation and check vertex/triangle/work caps. The
`planar` unit and `planar_outline` integration targets define G0 topology,
holes/refusals/budgets, G1 circle/ellipse area order and G3 rigid transforms.
No native pass is implied by source presence; physical shell assembly belongs
to fs-plate and is not a runtime dependency of this crate.

`planar::mesh_regions` meshes several materials at once. An interface is a curve
inside the domain that the mesh follows, closed or running between vertices of
other curves; curves may touch at shared vertices only. The caller names every
region by one point. A region with no point or with two, and a point on a curve
or outside the domain, refuse, so a label is never guessed. Coordinates are
rounded to a declared power-of-two grid, as in `solid_parts`, and the mesh
records the largest rounding. `RegionMesh::refine` splits every triangle into
four, keeps the labels and, given the curves, moves each new vertex of a curve
onto it, so a ladder converges to the curved geometry. It makes no new claim
about angles: the receipt reports the smallest one.

`RegionMesh::extrude` turns the section into one layer of tetrahedra for a
solver of solids. Side faces are split from the lower-numbered bottom vertex to
the higher-numbered top vertex, so neighbouring prisms always agree.
`ExtrudedLayer::face` says whether a face lies on an end or over which segment of
which curve, from vertex numbers alone. A P1 solution with adiabatic ends still
varies slightly through the thickness; the variation falls with the ratio of
thickness to edge length and is no part of the section's own error.

L2 (MORPH). Body-fitted tet meshing (plan §7.5) for when a mesh is
WANTED — final verification, shells, export — remembering CutFEM-on-SDF
exists precisely so meshing stays optional inside optimization loops.
v1 is the Delaunay KERNEL — BRIO-ordered incremental Bowyer–Watson on
fs-ivl's exact predicates, with ghost tets carrying the hull, plus
radius-edge quality refinement — and SURFACE REMESHING: the
Botsch–Kobbelt split/collapse/flip/smooth loop measured in a Riemannian
metric (isotropic = identity metric), chart-projected, feature-locked.
The goal-oriented adaptivity seam additionally publishes bounded,
declaration-only accounting receipts over opaque retained L3/L6 identities;
it does not introduce an upward crate dependency or recreate the authority of
the estimator or Machine-IR lineage record it names.
Everything the crate claims about its output, it re-checks (`audit`,
half-edge round-trips, closed-manifold audits).

## Public types and semantics

- `delaunay(&[Point3], cx) -> Result<Tetrahedralization, MeshError>`:
  BRIO order (deterministic LCG shuffle → doubling rounds → Morton sort
  within rounds), visibility-walk location with locality hints,
  Bowyer–Watson cavity insertion. Bitwise-duplicate points are skipped
  WITH a stats receipt. Conflict rules are exact and canonical: real
  tets by strict `insphere` (cospherical `Zero` = NOT in conflict — the
  deterministic weak-Delaunay choice); ghost tets by `orient3d`, with
  exactly-coplanar cases delegated to an in-plane exact `incircle`
  (the halfspace-closed-by-the-disk rule). SoS appears ONLY in the
  walk; conflict regions are SoS-free, which is what makes the cavity
  star-shape argument (real boundary facets strictly visible) hold —
  the growth-repair path is a counted safety net, 0 on the whole zoo.
- `Tetrahedralization`: `tets()` (positively oriented, canonically
  ordered), `points()`, `hull()` (outward-oriented `Soup`),
  `complex()` (fs-rep-mesh `TetComplex`, δδ = 0), `stats()`,
  `audit(full_insphere)`.
- `volumetricize(UnverifiedPlc, VolumetricPolicy, cx)`: constrained
  multi-region PLC volumetricization (bead s93ej.1). Type-state is
  `UnverifiedPlc` → `AdmittedPlc` → `ConstraintRecoveredPlc` →
  `LabeledTetComplex` → `AuditedLabeledTetComplex`. Each region is a
  closed oriented 2-manifold with a strictly interior seed. Segment and
  facet recovery reuse the existing conforming kernels; recovered faces
  are walls; seed-flood assigns chambers; exterior leftover that can
  reach a ghost without crossing a wall is carved; cavities are
  discarded; only the independently audited type is a geometry
  authority. The auditor reclassifies every retained tet by
  `winding_exact` of each region's own surface, requires positive
  orientation, and checks tet volume against the closed-surface
  triple-product identity with a second, distinct tet-volume formula.
- `rounded_cylinder_tet_mesh`: deterministic conforming P1 tetrahedra for a
  solid cylinder with equal circular outer-rim fillets. Geometry, fillet,
  radial/azimuthal/axial resolution, and count budgets are explicit. The
  cap/fillet tangent is a retained radial ring. Its derived boundary triangles
  carry outward normals, centroids, and areas for rendering/BEM consumers.
- `audit`: exact self-audit — positive orientation, mutual adjacency,
  LOCAL Delaunay on every internal facet (the Delaunay lemma lifts
  local to global), Euler characteristic = 1, hull closed, hull
  EXACTLY convex; `full_insphere` adds the O(n·t) global
  empty-circumsphere check for fixture-scale belt-and-braces.
- `refine(&mut Tetrahedralization, RefineOptions, cx)`: worst-first
  radius-edge refinement by circumcenter insertion through the same
  kernel; offenders whose circumcenters escape the hull are SKIPPED
  AND COUNTED (`unrefinable_remaining`) — the honest v1 policy until
  constrained boundary handling lands. Steiner points append after
  `steiner_from`.
- `GHOST`: the at-infinity sentinel (slot 3 of hull tets), exposed for
  audit tooling.
- `remesh(&Soup, Option<&dyn Chart>, &dyn MetricField, RemeshOptions,
  cx)`: unit-METRIC-length remeshing — split above 4/3, collapse below
  4/5 (link condition, no-new-long-edge and normal-flip guards), flips
  toward valence 6 (fold-over guarded), Jacobi tangential smoothing —
  with Newton projection onto the chart for every placed or smoothed
  vertex. Dihedral creases, boundaries, and non-manifold fins are
  LOCKED (never flipped/collapsed; endpoints never smooth); split
  midpoints always project, which is a no-op on straight creases.
  Passes are FUNCTIONAL (connectivity rebuilt in `BTreeMap`s, ops in
  canonical order): auditable and P2-deterministic over raw
  throughput, until the perf lane profiles it. Scalar policy admission is
  allocation-free and precedes Soup cloning, cosine evaluation, polling, or
  metric work: `smoothing` is finite in inclusive `[0, 1]`, and
  `crease_angle` is finite in inclusive `[0, π]` radians so periodic cosine
  aliases cannot silently select a different threshold. Both signed-zero
  encodings are accepted and canonicalized to positive zero.
- `MetricField` / `UniformMetric`: the SPD tensor input — isotropic
  remeshing IS `UniformMetric`; anisotropic fields (ultimately FLUX's
  DWR error metric) reuse the identical op set.
- `AdaptivityReceipt::admit`: dependency-clean accounting seam for dynamic
  h/p and anisotropic mesh evolution. It binds a typed action and
  contact/wear/fracture/moving-mesh/goal-oriented trigger; explicit declared
  connectivity, physical-topology, and gradient-discontinuity effects; opaque
  source and target mesh-state plus lineage-record identities; state-bound
  before/after QoI-evidence identities; separate estimator and
  representation-conversion upper bounds; a retained remap-invariant identity
  (quantity, units, and balance convention), remap-evidence identity, signed
  balance defect, declared tolerance, and projection error; and a strict
  `Decreased`/`Unchanged`/`Increased` QoI-bound result. Effects are retained
  rather than inferred from a coarse action name. The only constructible
  authority is `DeclarationOnly`: `fs-mesh` validates complete accounting but
  cannot certify caller-supplied DWR, conversion, conservation, or lineage
  claims. Canonical JSON is available for an owning ledger to hash.
- `conservative_cell_remap(source_values, target_count, contributions,
  source_coverage_tolerance, balance_tolerance, cx)`: bounded sequential
  piecewise-constant remap for one cellwise EXTENSIVE scalar. Contributions
  are source-volume fractions and must arrive in strict `(source, target)`
  order, with every source row partitioning unity and every target receiving
  data. The kernel rejects duplicate/out-of-order pairs, gaps, invalid indices,
  zero/negative/non-finite/>1 fractions, non-finite values, arithmetic
  overflow, excessive local coverage defect, and excessive global
  target-minus-source balance before publishing any target vector. It polls
  cancellation through source, overlap, allocation-initialization, target
  coverage, and publication scans; static cell/contribution and 256 MiB
  auxiliary-storage ceilings precede work. The canonical report is explicitly
  `measured-f64`; `report.accounting(...)` requires the caller's own invariant,
  evidence, and projection-error declaration before feeding the receipt seam.

- `hexdom` module (plan §7.5, bead wqd.18; [F], behind
  `frontier-hexmesh`, OFF the critical path): hex-dominant meshing via
  octahedral frame fields. SH9 realized as a FIXED SPHERICAL SAMPLING
  of the degree-4 octahedral polynomial (a linear image of the SH9
  coefficients — exact Wigner-D machinery is the growth path); MBO =
  graph diffusion + deterministic seeded projection to the variety
  (energy decreases monotonically, boundary frames pinned); the
  24-element cube group drives matchings; SINGULARITIES are loop
  holonomies of matchings around lattice edges (winding, not local
  twist — a 45° isolated cell is NOT singular, measured);
  `extract_hex_dominant` routes frame-field / polycube-fallback /
  refusal by DOCUMENTED criteria, and refusals name IGA/CutFEM (the
  honest-alternatives doctrine); `accuracy_per_dof` reports both
  element classes whichever way it falls.

## Invariants

1. On general-position clouds the FULL exact audit is clean: global
   empty circumsphere, local Delaunay, orientation, adjacency, Euler,
   exact hull convexity (tmesh-001).
2. The degeneracy battery completes CORRECTLY on exact predicates:
   integer grids (massively cospherical/coplanar), exactly cospherical
   shells, collinear runs — all clean under the full audit; bitwise
   duplicates are skipped with receipts; all-coplanar input refuses
   with a teaching error (tmesh-002).
3. Determinism (P2/G5): identical input gives BITWISE-identical
   meshes; relabeled input gives the identical geometric tet set;
   dyadic translations preserve connectivity exactly with
   exactly-shifted coordinates (G3) (tmesh-003).
4. The hull soup is closed, 2-manifold, outward-oriented (winding +1
   inside), and the oriented complex satisfies δδ = 0 exactly
   (tmesh-004).
5. Refinement leaves NO interior-refinable offender above the
   radius-edge bound, keeps the full exact audit clean through every
   Steiner insertion, and is deterministic; hull-escaping survivors
   are counted, not hidden (tmesh-005).
6. Scale: 10k-point clouds build with clean O(t) audits and BRIO
   locality (order-10 walk steps per insertion, no exhaustive
   fallbacks) (tmesh-006).
7. Isotropic remeshing concentrates edges at unit metric length (>85%
   in [0.7, 1.4]), keeps every vertex ON the chart to fp precision,
   bounds centroid sag by the chord sagitta, stays closed/manifold/
   outward, is BITWISE deterministic, and is translation-equivariant
   in QUALITY PROFILE (threshold-driven ops legitimately flip borderline
   decisions under shifted fp arithmetic — the honest G3 statement)
   (tmesh-007).
8. Randomized remesh storms keep half-edge invariants, closed-manifold
   status, and Euler = 2 after EVERY round (tmesh-008).
9. Remeshing a cube keeps all 8 corners BITWISE, keeps every
   crease-grade output edge on a cube edge line, and stays on the box
   chart (tmesh-009).
10. The boundary-layer metric is realized: metric-unit conformity,
    physically stretched equator-aligned layer elements, and a MEASURED
    interpolation-residual win over isotropic at comparable element
    count — the adaptivity loop's value, demonstrated (tmesh-010).
11. An adaptivity receipt names one declared QoI on both sides, retains exact
    source/target/evidence/lineage digest bytes, rejects non-finite or negative
    bound components and non-finite composed totals, and reports a strict
    QoI-bound trend without treating unchanged or regressed steps as
    successful. An error-free two-sum rounds outward only when the computed
    sum rounded down, so moving an identical error total between estimator and
    conversion-ledger components cannot change the trend. Signed zero is
    canonicalized for replay-stable JSON (G0/G3).
12. Before/after QoI snapshots must name the lineage source/target states.
    Declared effects refuse physical-topology change without connectivity,
    cannot suppress the gradient-discontinuity flag without a future evidence
    path, and must match the fixed semantics of h, p, and untangle actions.
13. A successful conservative cell remap has exactly one canonical overlap
    entry per source/target pair, covers every source and target, retains every
    source-row unity defect below the caller tolerance and the static `1e-6`
    ceiling, and retains its measured global extensive defect below the caller
    balance tolerance. Non-negative inputs plus admitted non-negative fractions
    cannot publish a negative target value. Signed-zero outputs and report
    totals canonicalize to positive zero.
14. `volumetricize` on a closed axis-aligned multi-region PLC retains only
    declared solid tets, assigns exactly one region to each, carves hull
    fill that is not a declared solid, discards seeded cavities, and
    matches the closed-surface volume identity under two independent
    tet-volume formulas. Open, non-manifold, unlabeled-enclosed, boundary-seed,
    and duplicate-region inputs refuse without an audited mesh (s93ej.1
    corpus). A sheared (non-axis-aligned, exactly planar) pair of
    adjacent solids keeps both unit volumes and a labeled interface
    through the production `volumetricize` path. Parent conduction E2E
    remains a no-claim.
    Facet Steiner midpoints snap to the parent supporting plane, so a
    planar facet stays planar under bisection even when it is not
    axis-aligned.
    A facet counts as recovered when SOME set of coplanar mesh faces
    tiles it — its own bisected sub-triangles when they are all faces
    (the historical rows, byte-identical), otherwise any tiling whose
    only free edges lie on the facet boundary (vertex membership by
    provenance and the `1e-12` chord tolerance). The old sub-triangle
    test was a sufficient condition that co-circular ties defeat: an
    axis-aligned rectangle's corners share a circle, the kernel's tie
    break picks one diagonal, and bisection only manufactures smaller
    squares with the same tie. Facet recovery runs in PASSES until a
    whole sweep changes nothing, because a later insertion can flip
    away faces an earlier facet had conformed to; only the verification
    against the finished mesh decides, and the independent winding
    audit is what caught the single-sweep leak. A facet Steiner point
    within the chord tolerance of an existing vertex adopts it (no
    ulp-twin vertices). After carve-and-label and BEFORE the audit,
    `repair_flat_tets` removes zero-volume tets — coplanar co-circular
    quadruples the kernel's symbolic perturbation admits between two
    triangulations of one planar quad — by edge removal: the flat tet's
    in-plane diagonal is shared by a ring of tets on one side; the ring
    polygon is re-triangulated (a fan from a ring vertex, the first whose
    tets are all positively oriented, none flat, volumes conserved) and
    paired with both edge endpoints. Boundary faces, region labels and the
    union are unchanged by construction; the audit re-checks orientation,
    volume and winding, and the census after the pass is what consumers
    read. The one-fin comb needs no repairs and retains 221 tets. The
    four-fin comb repairs all 9 flat tets and retains 713 tets. Their
    smallest dihedrals are 6.4° and 6.1° (`tests/comb_quality.rs`).
    Corpus: `tests/comb_prism.rs` — a finned
    heatsink comb prism (one, two and four fins; 36/60/108 facets)
    volumetricizes under the default policy with the analytic volume,
    where every earlier build refused with unrecovered facets at any
    budget. CONSEQUENCE, stated plainly: coplanar simulation-of-simplicity
    tie-breaking (`facet_sees_sos`), within-round BRIO Morton tie-breaking,
    constraint-segment/facet admission and recovery ordering, and retained
    tetrahedron canonicalisation (`canonical_positive_tet`, `tet_coord_keys`)
    key on lexicographic IEEE-754 coordinate keys (`coord_key`) with vertex
    index only as a duplicate-point fallback. On the single-round, distinct
    vertex fixtures in `tests/volumetric.rs`, the tested vertex, triangle
    and region permutations preserve the ordered geometric tetrahedra.
    Above 32 input points the BRIO shuffle can assign a vertex to a different
    round after renumbering. Consumers that duplicate interface vertices by
    `(vertex_idx, region_id)` can also renumber boundary slots.
    Simple polygonal facets also accept the mesh's existing coplanar tiling.
    Exact `orient2d` half-open ray crossings in the dominant-axis projection
    classify the polygon, and each candidate face must keep its edges inside:
    notch crossings, boundary-vertex skips, and strictly enclosed reflex
    vertices reject the face. Boundary membership retains the same measured
    `1e-12` chord/plane tolerance; it has no fixed edge-count bitmask. One
    incident-tet side sheet must have exactly the current boundary chains as
    its free edges, excluding gaps and extraneous coplanar double covers.
    Simple-loop admission rejects self crossings, repeated vertices, and
    backtracking edges with exact projected predicates. These scans poll
    cancellation before publishing correspondence. The triangular path and
    successful existing fan/ear-clipped paths keep their original ordering.
    `tmesh-021` recovers every cyclic start and both windings of an already
    tiled quadrilateral with zero refinement budget on three supporting planes;
    internal recovery tests cover a U-shaped notch, general-position rotation,
    both diagonal sheets, boundary subdivision, incomplete cover, more than
    eight edges, and cancellation. Facets with inner hole loops are admitted and
    recovered via `PolygonalFacet::with_holes` and `recover_polygonal_facets`
    (`tmesh-022`): hole loops must be coplanar, simple, strictly inside the
    outer loop, and pairwise disjoint/non-nested under exact `orient2d`
    predicates; both shortest-first visibility triangulation and existing
    annular coplanar-tiling recognition exclude hole-interior triangles while
    matching outer + hole boundary chains (`repeated-vertex` single-loop bridges
    remain refused).
15. Every public remesh call validates its two floating-point policy controls
    before geometry-dependent work. Exact endpoints admit; the adjacent
    representable value outside either interval refuses with stable field,
    rejected bits, and exact inclusive bound bits. Geometry translation or
    rescaling cannot change that scalar admission result (G0/G3).
16. `LabeledTetComplex::refine_uniform` is the h-ladder CONTROL, not a
    quality improver: one uniform 1→8 split (Bey/Zhang red refinement) of
    every retained tet by its edge midpoints — four corner copies in the
    parent's vertex order and four interior tets on the central
    octahedron's SHORTEST diagonal (canonical tie-break), each interior
    child given the parent's exact orientation sign by the predicate.
    Conforming by construction (a shared face splits identically on both
    sides); recovered walls (source faces) split four ways in their own
    plane with the parent facet inherited, so boundary classification by
    parent facet survives every rung; region labels replicate; per-region
    volume is preserved to the rounding of the midpoints; recovery and
    flat-repair evidence are carried unchanged as the base's provenance.
    Liu–Joe (1996) bounds every descendant's quality below by a constant
    times the parent's. MEASURED 2026-09-02 (`tests/uniform_refine.rs`,
    `src/uniform.rs`): two-fin comb 425 → 3,400 → 27,200 tets, smallest
    dihedral 6.86° → 4.738° → 4.738° (the interior class appears once and
    then persists; a regular tet and a skewed tet show the same over five
    generations), max radius-edge 45.0 unchanged (scale-invariant, so no
    uniform rung can improve it — that is constrained refinement's job).
    CONSEQUENCE for consumers: a dihedral floor applied to refined rungs
    must allow the first-generation class drop (here ×0.69); a 5° floor on
    the base would pass and then refuse rung 1 of this very comb.
    `refine_uniform_with_policy` preserves the same split while checking
    units, cell count and the exact number of distinct edge midpoints.
    `project_boundary` exposes the incident source facets for each boundary
    vertex. It preserves connectivity and interior vertices. A fresh volume
    and winding audit follows the orientation and dihedral checks. The audit
    covers the projected polyhedron, without an error bound to a smooth CAD
    surface. The G1 cube regression in `tests/volumetric.rs` checks the
    resulting volume against an independent affine stretch.
17. Constrained refinement (`VolumetricPolicy::refinement`, off when `None`)
    runs between recovery and carving: rounds of worst-first circumcenter
    insertion restricted to the seeded chambers, every recovered wall
    (correspondence row) protected by its EQUATORIAL sphere — the smallest
    sphere through the three vertices, the only one whose emptiness keeps a
    face Delaunay (the hull code's minimum ENCLOSING sphere under-protects
    obtuse faces: guarding walls with it broke six comb facets in one
    round) — each round followed by segment and facet re-recovery and the
    exact audit, with the facet driver seeded INCREMENTALLY from the previous
    correspondence (`recover_facets_with_points`) so bisection repairs only
    what an insertion destroyed; re-recovery from a previous tiling with no
    insertions is a proven no-op (`tests/constrained_refine.rs`). A vertex
    that lies in a facet's plane strictly inside its loop is classified
    interior by geometry as well as by provenance. Evidence
    (`RecoveryEvidence::refinement`) discloses rounds, insertions, worst
    radius-edge before/after, offenders remaining, encroach-skips, wall
    splits and the stop reason. MEASURED 2026-09-02 on the two-fin comb
    with `split_walls: false` (the default): all 171 offenders' circumcenters
    encroach a wall, nothing is inserted, the mesh is untouched and the
    evidence says so — on thin bodies wall splitting is the whole game.
    `split_walls: true` (split the encroached wall at its in-plane point,
    handed to the driver as a known interior point) is opt-in and NOT yet
    claimed: 23 splits left 13 of 60 facets unrecovered within the recovery
    budget; the re-tiled facets were not recognised by the coplanar-tiling
    classifier (`tile:none` under `FS_MESH_TRACE_RECOVERY=1`), the open
    question for the next increment.
18. Delaunay kernel, coplanar ghost rule. A point exactly coplanar with a hull
    facet conflicts with that facet's ghost iff it lies strictly inside the
    facet's circumcircle, tested with the exact `insphere` against an apex
    lifted off the facet plane. The apex is `a` offset along the coordinate
    axis most aligned with the facet normal by the facet's longest edge —
    NOT `a + n`: on a hull sliver with nearly collinear vertices the normal is
    tiny (MEASURED 2026-09-02 on the rotated two-fin comb: |n| = 7e-20 against
    coordinates of 0.1), `a + n` rounds back to `a`, both predicates return
    Zero, `Zero == Zero` read as a conflict, the cavity's growth repair then
    absorbed a real tet that was not in conflict, the mesh ended with 227
    local-Delaunay violations and insertion of a later point swallowed hull
    vertex 9. Every sphere through a, b, c meets the plane in the same
    circumcircle, so the decision is apex-independent: a differential test
    over 2.4 million coplanar integer configurations shows zero disagreements
    with the previous rule wherever it was sound (`delaunay::ghost_rule_probe`).
    An exactly collinear ghost facet keeps the historical convention (it
    conflicts with everything and never survives the next insertion; the
    collinear-run battery mints such ghosts). The exact audit now also reports
    an input vertex absent from every live tet (bitwise duplicates exempt:
    whichever twin BRIO order met first is the present one), and
    `AdmittedPlc::recover` audits BEFORE counting unrecovered constraints so a
    kernel defect is named as one instead of as a recovery budget problem.
    Corpus: `tests/body_corpus.rs` — the rotated comb's point set keeps all 32
    vertices under the full audit (116 tets); the rotated comb volumetricizes
    with the exact volume (247 tets, 60/60 facets, 43 Steiner points, min
    dihedral 2.5°, no flat tets); a plate with a rectangular through-hole
    volumetricizes with the exact volume (180 tets).
19. Flat-tet repair, boundary cases. `repair_flat_tets` no longer refuses every
    flat tet that touches a wall; wall safety is decided per removal edge by
    the ring walk (a wall face on the ring refuses). A flat tet that sits IN
    the boundary — two wall faces, its other two faces shared with same-region
    tets, every vertex attached elsewhere — is DROPPED: rotation rounding
    leaves a segment Steiner point a hair off its edge, the Delaunay keeps the
    original triangle and mints a zero-volume tet between it and the
    degenerate sliver face (rotated comb: [0, 2, 3, 56], volume 1.9e-22), and
    neither diagonal is removable (one is a wall edge, the other's fan mints
    another zero-volume tet). Dropping removes zero volume, moves the two
    walls onto the tet's interior faces with the parent facet inherited, and
    the independent winding audit re-checks the result. Any other flat tet
    that resists removal stays disclosed as `unrepaired`.
20. Facet tilings close against their neighbours. A facet is recovered only
    by a tiling whose free edges are exactly the CHAIN of every mesh vertex
    on each of its edges (`recovery::chain_on_chord`: the endpoints and every
    vertex within the segment tolerance of the chord, in parameter order,
    evaluated with the endpoints in index order so both facets sharing a
    segment reach the same verdict). A face whose edge lies along a facet
    edge without being a chain sub-edge is never a tile, and a facet's own
    sub-triangle that is a mesh face but skips a chain vertex counts as
    missing, so longest-edge bisection adopts the vertex when its edge comes
    up (raw midpoints of dyadic chains coincide bitwise; `adopt_near` covers
    the ulp). After recovery, `AdmittedPlc::recover` and the constrained
    refinement re-recovery refuse with `Audit { reason: "recovered facet
    tiles do not close the region surface" }` unless every edge of each
    region's tile set is used exactly twice — the property the seed flood
    depends on and per-facet tiling cannot prove. MEASURED 2026-09-02 on the
    rotated four-fin heatsink shell: the crease edge (10, 13) between fin 1's
    top and side was tiled across the original edge by one facet and through
    the midpoint 114 minted on that edge by the other; both tilings passed
    the old test; the flood walked through the one sliver-shaped hole into
    the exterior, every zero-volume tet under the bottom plane was retained,
    and the winding audit tripped on the first of them far from the hole.
    The edge survived its own midpoint because the fin tops are a nearly
    coplanar HULL layer whose flat tets have circumspheres so large that the
    exact f64 midpoint, a rounding hair off the plane, falls outside them:
    Bowyer–Watson did not consume the whole star of the edge and a needle
    tet kept the edge alive beside its midpoint (14 such midpoints on that
    shell; none with eight far bounding-box points, which is not what ships).
    Dead end, measured: adopting the chain vertices by fanning the facet's
    triangle over them made interior splits run away (3393 of 3703 Steiner
    points on the four-fin comb that needs 136); balanced bisection does not.
    `FS_MESH_TRACE_RECOVERY` names the open edges, every midpoint that left
    its edge alive, and each unrecovered facet's anatomy; `FS_MESH_DUMP_MESH`
    writes the finished mesh as text for offline analysis.
21. Coplanar tiling is a one-sided sheet. Four coplanar co-circular points —
    every rectangle of a facet grid and every square bisection makes of one —
    are tetrahedralized with a zero-volume tet whose faces are BOTH
    triangulations of the quad (item 19), so once bisection has moved a facet
    away from its own sub-triangles the faces in its plane are a stack of
    double covers and no edge count can accept a tiling: on the rotated
    four-fin shell one base-top strip reached 4614 sub-triangles, twenty
    times its local feature size. `coplanar_tiling` therefore takes, when the
    in-plane faces are not already one clean tiling (that answer is kept,
    byte-identical), the sheet on one side of the facet's plane: the
    in-plane faces with exactly one incident tet whose apex lies strictly on
    that side — the boundary of that side's tets, manifold by construction;
    both sides are tried because a hull layer has real tets on one side only
    (`recovery::sheet_on_side`, unit-tested on a synthetic double cover). The
    flat tet between the two triangulations then lies either outside the
    walls (carved) or inside with two wall faces (item 19 drops it). Corpus:
    the rotated four-fin heatsink shell volumetricizes with the exact volume
    — 378 tets, 154 vertices, 98 Steiner points, 108/108 facets, two interior
    zero-volume tets disclosed — and the axis-aligned bodies are unchanged
    (four-fin comb prism 136 Steiner points).
22. Sliver repair by dihedral. `repair_flat_tets` treats a tet as removable
    when it is flat by volume (≤ 1e-9 of the largest, item 19) OR when its
    smallest dihedral angle is below 1° (`REPAIR_SLIVER_DIHEDRAL_DEG`, the
    conduction stage's mesh-quality floor): an STL imported at f32 precision
    (fs-io's weld) leaves the two triangulations of each facet a rounding
    hair apart, and the tets between them have a volume of 1e-6 of the
    largest — never "flat" — with dihedrals of 1e-6 degrees. Edge removal
    conserves the volume of the ring INCLUDING the removed tet (exact for a
    flat, its own volume for a sliver), and a fan that would mint a flat tet
    or a sliver is rejected, so every accepted flip strictly improves the
    census. Boundary drops stay reserved for true zero-volume flats: dropping
    a sliver would shave its volume off the region. MEASURED 2026-09-03 on
    the rotated four-fin shell at f32: 28 slivers → 2 (701 tets, exact
    volume); at f64 the two interior zero-volume tets of item 21 remain. The
    survivors are coplanar-cluster slivers whose ring apexes all lie in the
    same near-plane, so every re-triangulation of the ring mints another thin
    tet (`FS_MESH_TRACE_REPAIR` names the ring, the apex distances and the
    reason each fan was refused); item 23 clears them.
23. Needles and Steiner perturbation. Two more repairs finish the job. (a) A
    needle — a tet with one vertex ON the chord of one of its own edges (an
    original edge the kernel kept alive beside its midpoint, item 20, or two
    collinear input segments whose f32 rounding bent the line) — is repaired
    by removing THAT edge, whose star re-tiles through the on-chord vertex;
    its planar-quad diagonals are chord sub-edges and were rightly refused.
    (b) `volumetricize` then spends up to three rounds of Steiner
    perturbation on whatever survives: ONE Steiner vertex per surviving tet
    (moving every corner of a co-circular rectangle toward its centre only
    scales it — measured) is moved 5 % of the tet's shortest edge toward its
    centroid ALONG its own constraint — its input segment's chord, its wall
    tile's plane, or freely — the mesh is rebuilt from all points through
    the same kernel, recovery, carve and repair, and the result is kept only
    if the survivor count strictly drops; input vertices are never moved and
    a cancelled rebuild propagates. For the rebuild, `recover_segments`
    seeds each segment's chain with every mesh vertex already on its chord
    (a fresh PLC has none, so its chains are unchanged): bisection beside a
    moved chord vertex would otherwise mint midpoints until the depth cap
    (measured: 6 segments unrecovered). The rotated four-fin shell at
    f64 now has 377 tets, smallest dihedral 2.74°, no flat tet and exact
    volume after two perturbation rounds (`tests/body_corpus.rs`).
    The 2026-09-03 measurement at f32 (the CLI's PLC) was 704 tets,
    smallest dihedral 1.09°, no flat tet, exact volume (2 → 0 in one round).
    `FS_MESH_TRACE_REPAIR` prints each round, and
    `FlatTetRepair::perturbation_rounds` records the accepted round count while
    keeping `FlatTetRepair::to_json()` byte-compatible with the existing
    `solve-conduction-receipt.v7` schema.
24. What the repair is, and is not, budgeted for. `repair_flat_tets` sweeps
    candidates with one face map per sweep and rebuilds it only after a
    commit, because a refused attempt changes nothing: the previous fixed
    32-round loop silently stopped after 32 removals however many candidates
    there were (MEASURED 2026-09-03 on a 128-segment tessellated cylinder:
    767 found, 17 removed, 5 s). Within a sweep ZERO-VOLUME tets are tried
    first and without a budget — they are fatal and few — while dihedral
    slivers share a cap of `SLIVER_ATTEMPT_CAP` flip attempts, and the
    perturbation of item 23 is skipped entirely once more than
    `PERTURB_MAX_VERTICES` tets survive. NO CLAIM is made that this produces
    a usable mesh on a body whose tessellation is intrinsically sliver-rich:
    every rim of a tessellated cylinder is a set of co-circular points, its
    Delaunay is slivers almost everywhere, and no flip helps because the
    neighbours are slivers too. MEASURED on that cylinder at 1280 facets:
    recovery is free (all 1280 facets recovered, ZERO Steiner points — the
    Delaunay already contains the surface), 1.3 s total, and the census
    discloses 1373 tets under 5° and a radius-edge ratio of 1642, which the
    conduction stage's quality floor refuses. Such a body needs REFINEMENT
    (`VolumetricPolicy::refinement`, item 17), not repair. Corpus: a vented
    enclosure — a box shell whose interior void reaches the outside through a
    slot, so no part of the void is a sealed cavity and every wall is a thin
    feature — recovers all 188 facets with one Steiner point, 1136 tets,
    exact volume, smallest dihedral 2.0°.
25. Delaunay kernel, coplanar ghost rule: which axis lifts the apex. Item 18
    offsets the apex along the axis most aligned with the facet's rounded
    normal. That normal only orders the axes. On three hull points nearly in
    line it can round to exactly zero (MEASURED 2026-12-22 on a rotated
    gridded wall: exact normal 7e-22 along x, rounded normal 0), the axis
    then picked can lie in the facet's plane, and the zero orientation was
    read as "no area, conflicts with everything": from there the cavities
    absorbed 166 tets not in conflict and two input vertices were swallowed,
    and the audit refused the body. An axis in the plane is now passed over;
    only when all three are has the facet no area. The decision is independent
    of the apex, so a facet whose first axis was already off the plane decides
    as before.
26. One new vertex where no flip does. On a surface gridded in squares a flat
    tet can stand between two cubes cut along opposite diagonals: one fan of
    either diagonal's ring mints the next flat tet, the other is inverted,
    and the perturbation of item 23 breaks more squares than it repairs. For
    what then remains, `volumetricize` replaces the flat tet and the ring
    around one of its diagonals by one interior vertex joined to every outer
    face. Such a vertex exists for a flat tet: the middle of the diagonal sees
    every outer face of the ring and lies in the plane of the other two, so a
    point a little inside the ring sees all of them. It is taken only when
    the volume is conserved and no new tet is below the 1° floor; outer faces,
    walls and regions do not change, and a mesh with nothing left over after
    item 23 is not touched. MEASURED 2026-12-22: the chip heatsink gridded at
    5 mm goes from 4 flat tets of 4422 to none, with 4 vertices more and a
    smallest dihedral of 6.0°. With items 25 and 26 every one of 168 rotated
    gridded walls (thickness 1.5 to 9 mm, seven angles) can be solved on, at
    f64 (49 before) and at the f32 precision of an STL file (4 before); 48
    such walls are in `tests/body_corpus.rs`.
27. Whole flat faces. A round flat face is cut into triangles along arbitrary
    diagonals of co-circular corners, and recovering those triangles splits
    them again and again. A caller that allows it
    (`UnverifiedPlc::allowing_whole_walls`) gets the face recovered as one
    polygon instead, in four steps. (a) Input facets that meet at an edge,
    bound the same regions and lie in one plane become one wall. The patches
    the caller names stay apart, so a named surface keeps its exact area, and
    every mesh face is attributed to the input facet under its centroid.
    (b) Corners that rounding left off their walls' planes are moved onto
    them, by at most 16 times that rounding. It is taken as f32 precision at
    the body's farthest coordinate, and at most 5e-5 of its bounding diagonal.
    A face that is not flat after that keeps its own triangles, and nothing
    moves in a body whose faces are flat already. (c) Points are added on the
    walls and inside, spaced by twice the volume over the area (the part's
    thickness), at most about 10,000 of them. A wall's recovery then starts
    from the Delaunay triangulation of the mesh vertices on it, so it splits
    only the tiles the mesh does not follow. MEASURED 2026-12-23 on a plate
    with ten fins 1.5 mm thick, started from the input's own triangles
    instead: 27,824 points added and 22 walls still open. (d) The mesh is
    accepted only without a tet below the 1° floor. If there is one, or
    recovery has added as many points as the body was given (and at least
    4,000), the spacing goes to 0.7, 0.5 and 0.35 of the first. The body's own triangles always go first,
    with a budget of two points per facet, and get their full budget last. So
    a body that needs no more than that keeps its mesh byte for byte.
    `RecoveryEvidence::whole_walls` holds the number of joined walls, the
    points added and the largest move, and is absent otherwise. MEASURED
    2026-12-22: 14 parts (pins, discs, tubes, washers, drilled plates, a
    bracket, a nut, a gear and two plain bodies), at four angles, 0, 0.5 and
    3 m from the origin, at f64 and f32, give 336 meshes in 336 cases with a
    smallest dihedral of 1.01°. Three vendor STL files of 452 to 1,020 facets
    that were refused give 16,000 to 18,000 tets at 1.0° to 2.6°. No claim is
    made for solids that touch, for a file that holds several bodies, or for
    curved faces: a cylinder stays the prism its file describes.
    A caller that needs elements of a certain size, not only a mesh, names the
    distance between points (`UnverifiedPlc::with_points_apart`). The body
    then goes through (a) to (d) at once, with that distance in place of its
    thickness and up to 40,000 points; more are refused with their number. No
    point is added between corners that lie closer already, so facets smaller
    than the distance stay as they are. The answer is the first mesh, at 1,
    0.7, 0.5 or 0.35 of the named distance, whose tets all have a dihedral of
    0.001° or more, and otherwise the last. Slivers between that and 1° stay:
    long narrow facets leave some at any distance. `LabeledTetComplex::quality`
    counts them. Item 30 holds for these bodies.
28. Exact triangulation of a polygon with holes. Whether a diagonal and a
    triangle lie inside was read from a rounded midpoint and a rounded
    centroid. On rim corners nearly in a row (a straight side, turned) both
    can land across the rim, and the face was refused. A diagonal is now
    placed by exact orientations at the corner it leaves, and an empty
    triangle with at least one such diagonal is inside.
29. One contact area for two bodies. Bodies drawn one by one share no facet
    where they touch. `match_joined_faces` cuts the flat faces in which the
    joined pairs of regions lie on each other along both outlines. Both
    bodies then have the common part as the same facets, and the rest of each
    face stays outside it. A corner on another body's edge and a crossing of
    two outlines become vertices of every facet with that edge, so each body
    stays closed, with its volume and its area. A corner off that edge by less
    than four times the rounding of f32 coordinates counts as on it; the edge
    then goes through the corner, and volume and area change by as little. The
    common plane is tested exactly on the given coordinates, no cut joins two
    patches the caller named, and faces whose common part already matches come
    back bit for bit. A contact is left uncut when two corners miss each other
    by less than that, when the outlines touch in a single point, or when a
    triangle no higher than that would be left. No claim is made for curved
    contacts, for faces with a gap between them, or for bodies that overlap.
30. Long narrow facets. A fillet comes out of a CAD program as strips as long
    as the part and a fraction of a millimetre wide. Three things kept such a
    body from a mesh; all three are changed only where the caller names the
    distance between points, so every other body keeps its mesh byte for byte.
    (a) A facet's own triangulation was cut further and further apart from the
    faces the mesh had there. Its diagonals are now turned until it is Delaunay,
    as the mesh is; of two diagonals of four corners on one circle it takes the
    one the mesh has. (b) A triangle that is still missing was halved at its
    longest edge, which on a strip is the diagonal. That point lies so near both
    rims that they need points of their own, and then the next strips do. It is
    halved at its longer rim, where that is more than 1.5 times its height.
    (c) Evenly spaced points on parallel edges lie on circles across the part,
    and four on one circle make a tet without volume that no flip removes. A
    point on an edge is moved along it by at most 0.02 of the distance to the
    next, and by at most a quarter of the narrower strip's width times the sine
    of the bend between the two facets there; the edge itself stays where it
    is. No claim is made for a fillet whose two ends are divided differently:
    its strips are fans that meet in a corner, and such a body can still be
    refused.

## Error model

`MeshError` teaching errors: `TooFewPoints`, `DegenerateInput` (exact
all-coplanar detection, says to triangulate in 2D instead), `InvalidFinite`
(preserves the rejected bits and refuses non-finite `crease_angle` or
`smoothing` before remeshing work), `InvalidControlRange` (preserves stable
field, rejected bits, and exact inclusive bound bits for finite policy
violations), and `Cancelled`. Kernel internals hold invariants by construction
(no flat tets: every created tet's apex is strictly visible); the audit exists
so any regression is LOUD rather than silently non-Delaunay.
`AdaptivityError` refuses a source state reused as its own target, before/after
QoI or source/target-state mismatch, contradictory action/effect declarations,
an unbacked continuous-gradient claim, non-finite or negative accounting, and
non-finite bound composition before any receipt is published. Digest parsing
deliberately adds no authority and accepts every 32-byte value, matching the
upstream identity adapter boundary.
`ConservativeRemapError` separately names empty/oversized requests, memory
admission, invalid tolerances/values/fractions/indices/order, missing local
coverage, excessive source-row or global balance defects, arithmetic overflow,
allocation refusal, and cancellation. A refusal owns no partial target vector.

## Determinism class

Fully deterministic and sequential in v1: fixed-seed BRIO shuffle,
exact predicate signs, canonical conflict rules, coordinate ordering for
coplanar ties with an index fallback, `BTreeMap`/`BTreeSet` only. Identical input bytes →
identical output bytes (tmesh-003 is the trip-wire). The bead's
"same mesh at any thread count" criterion is met NON-trivially by
`delaunay_colored` (uee3 item 4): read-parallel conflict regions
(cavity + growth repair + one-ring, mirroring the insert transaction)
across scoped threads, FLIP-SAFE coloring (k = 1 + the largest
overlapping color — same-color members pairwise disjoint AND every
order-flipped cross-color pair disjoint, so cospherical TIE groups
keep their original order), canonical application. Thread count can
change only the wall clock; tmesh-013 gates raw thread-count
invariance, canonical kernel merge on general-position AND degenerate
fixtures, exact audits, adversarial within-color commutativity
(reversed application), and the width ledger. Two designs were
REJECTED on measurement: first-fit coloring (flipped tied pairs —
diverged on the 6×6×6 grid) and stop-at-first-clash prefix batching
(raw-order-preserving but BRIO locality collapsed width to ~3). Batch
width is STRUCTURAL (~6 at window 256: Hilbert-ordered windows form
mutually-overlapping chains, one color per chain element); strided
sampling would widen batches but reorders ties — rejected; the read
phase parallelizes independently of width.
Adaptivity accounting is a pure fixed-order operation. It canonicalizes signed
zero, preserves exact retained ID bytes, uses a strict total-bound comparison,
and serializes fields in one schema-fixed order (G3).
Remesh control admission is bit-stable and geometry-independent. The admitted
intervals prevent scalar extrapolation and periodic policy aliasing; they do
not certify non-inversion, quality monotonicity, convergence, Newton-projection
stability, exact threshold robustness, or cross-ISA bitwise cosine
classification.

## Cancellation behavior

`delaunay` polls `cx.checkpoint()` every 256 insertions; `refine`
polls per round; `remesh` polls per iteration. Cancellation returns `MeshError::Cancelled` between
insertions (request → drain → finalize; no torn mesh states escape
since the error consumes the builder).
Adaptivity receipt admission is fixed-size synchronous metadata work and does
not accept a `Cx`; it publishes only after every input check completes.

## Unsafe boundary

None. `#![forbid(unsafe_code)]` via workspace lints; no capsules.

## Feature flags

- `frontier-hexmesh` [F] (default OFF) — hex-dominant meshing (bead
  wqd.18); gates the `hexdom` integration target.

## Conformance tests

`tests/conformance.rs` defines 40 schema-validated fs-obs `ConformanceCase`
aggregates in a green run. The exact identities are the one-row cases `tmesh-001`,
`tmesh-002`, `tmesh-002b`, `tmesh-003` through `tmesh-012`, and `tmesh-017`;
`tmesh-013-threads-{1,2,4,8}`, `tmesh-013-audit-{1,2,4,8}`,
`tmesh-013-batch-width`, `tmesh-013-width-scaling`,
`tmesh-013-commutativity`, and `tmesh-013-degenerate-grid`;
`tmesh-014-{recovered,correspondence,audit-and-hull,replay}`;
`tmesh-015-zero-depth-existing-face` and
`tmesh-015-{recovered,coplanar,audit,replay,honest-caps}`; and
`tmesh-016-{recovered,tiles-L,audit,replay}`. Any reimplementation must pass
the suite unchanged.

`tests/planar_regions.rs` checks labels, areas and refusals of region meshes, the
second-order approach to curved areas, and that the extruded layer is conforming
with every outer face tagged; a prism split by its own corner order must fail the
same audit. The solve on such a layer is `tests/cross_section.rs` in
fs-conduction, against Kennelly's resistance of a buried cylinder.

Input-seed attribution follows the fixture, not the executor. `tmesh-001`,
`tmesh-002`, `tmesh-002b`, `tmesh-003`, `tmesh-004`, `tmesh-005`,
`tmesh-006`, and `tmesh-008` retain respectively
`0x1001_2026_0706_0021`, `0x1001_2026_0706_0022`,
`0x7115_ED00_C0B1_A11E`, `0x1001_2026_0706_0023`,
`0x1001_2026_0706_0024`, `0x1001_2026_0706_0025`,
`0x1001_2026_0706_0026`, and `0x1001_2026_0706_0028`. The
`tmesh-002` and `tmesh-002b` details name those roots because each aggregate
also contains fixed adversarial fixtures; each has only one stochastic input
root. `tmesh-011` and `tmesh-017` intentionally share
`0x1001_2026_0708_0011`; `tmesh-012` uses
`0x1001_2026_0708_0012`; every non-grid `tmesh-013-*` row uses
`0x1001_2026_0708_0013`; every `tmesh-014-*` row uses
`0x1001_2026_0708_0014`; the five non-zero-depth `tmesh-015-*` rows use
`0x1001_2026_0709_0015`; and every `tmesh-016-*` row uses
`0x160B_2026_0709_0016`. Fixed fixtures `tmesh-007`, `tmesh-009`,
`tmesh-010`, `tmesh-013-degenerate-grid`, and
`tmesh-015-zero-depth-existing-face` record input seed zero. Each listed LCG
root owns one sequentially derived fixture stream; no subordinate input stream
is silently replaced by the shared `Cx` provenance
(`0x7E7`, kernel 1, tile 0, iteration 0).

Eight object-shaped `Custom` companions retain the structured forensics:
`tmesh-001/measurement` (`mesh-delaunay-stats`),
`tmesh-005/measurement` (`mesh-refine-stats`),
`tmesh-006/measurement` (`mesh-scale-stats`),
`tmesh-007/measurement` (`mesh-remesh-iso`),
`tmesh-010/measurement` (`mesh-remesh-aniso`),
`tmesh-011/measurement` (`mesh-hull-split-evidence`),
`tmesh-012/measurement` (`mesh-sliver-exudation-evidence`), and
`tmesh-017/measurement` (`mesh-boundary-layer-pipeline-evidence`). Each has a
scope distinct from its aggregate, so fresh emitters cannot duplicate a
`(session, scope, sequence=0)` identity. Both companions and aggregates are
failure-linted, serialized, wire-validated, then printed. Ordinary aggregates
select Info/Error from their pass bit and perform the pre-existing terminal
assertion only after printing. For tmesh-011, tmesh-012, and tmesh-017, the
diagnostic remains at the old pre-assert boundary; their canonical passing
aggregate is deliberately withheld until all old gates have passed. Custom
measurements are diagnostic, not aggregate verdict authority, and this
observability migration does not enlarge any geometric, quality, determinism,
or performance claim. The primary target is default-feature compatible and
does not exercise `frontier-hexmesh`.
`tests/adaptivity.rs` adds G0/G3 admission, QoI-regression visibility,
state/lineage/accounting retention, effect and trigger coverage, a byte-pinned
schema-v1 JSON fixture, exact replay tests for the adaptivity receipt seam, and
piecewise-constant remap refinement/signed-cancellation, hostile overlap,
coverage-vs-balance, arithmetic-overflow, cap, and cancellation fixtures.
`tests/hexdom.rs`, cases hd-001..hd-005 behind `frontier-hexmesh`, emits
schema-validated fs-obs `ConformanceCase` verdicts and object-shaped,
wire-validated `Custom` measurements. hd-001 retains the actual MBO input-seed
family rooted at `0x5eed`; hd-002..hd-005 are fixed fixtures recorded with input
seed zero, and no execution/Cx seed is invented. Custom measurements are
diagnostic and do not substitute for or aggregate verdict authority. Existing
case-internal assertions may still abort before the verdict boundary; whenever
the verdict emitter is reached, it records an Info/Error event with a lintable
failure record, validates and prints the wire row, and only then performs its
terminal assertion. The target's central proof must explicitly enable
`frontier-hexmesh`; a default-feature workspace pass does not exercise it.

`tests/perf_lane.rs` remains an explicitly ignored ladder intended for the
documented release invocation. Each executed rung emits one failure-linted,
wire-validated `Custom` event under session `fs-mesh/perf-lane` at the dynamic
scope `mesh-perf/n-{n}/measurement`, so the 10⁴, 10⁵, 10⁶, and optional
10⁷ rows cannot reuse a sequence-zero identity. A compound row retains the
wall seconds, points/s, tet count, audit mode, the exact `debug_assertions`
mode, an escaped machine-configuration label, and its FNV-1a-64 label
fingerprint. The label uses OS, architecture, a best-effort CPU model, and
logical-CPU count; it identifies the recorded configuration and is not a
unique physical-host identity. It records cloud input seed `0xBEAD5EED`
separately from the Cx execution provenance (seed 41, kernel 77, tile 0,
iteration 0). The wall-clock values are finite-safe and explicitly
non-replayable, scoped only to that run and recorded configuration; `Custom`
is intentional because `BenchmarkResult` cannot bind the compound audit and
provenance receipt in one row. Without `FS_MESH_PERF_FULL=1`, the 10⁷ cloud, execution,
timing, and audit do not run; a Warn event instead records normalized status
`skipped`, the human instruction, null input/execution provenance, and the
configured seed at the distinct `mesh-perf/n-10000000/skip` identity. Event
emission remains at the old output boundaries, before the same throughput
assertions.

### Addendum (bead uee3, partial): policy floor, hull-split evidence, exudation

- `RefineOptions` gains `min_edge_factor` (the SMALL-INPUT-ANGLE
  POLICY: a minimum-new-edge floor from the input's closest-pair
  spacing; insertions below it YIELD and are counted as
  `protected_by_policy`) and `split_hull_facets` (default OFF): hull-facet
  splitting now runs under DIAMETRAL ENCROACHMENT PROTECTION
  (`facet_diametral_ball`) — the classical Ruppert rule, split a facet IFF a
  circumcenter lands in its minimum-enclosing sphere; an escaping circumcenter
  encroaching nothing is skipped (an unfixable boundary sliver). The in-plane
  split point is blended strictly into the facet interior (a point exactly on a
  hull edge is collinear-degenerate: the audit went red before the blend). It is
  exact-audit-clean and deterministic and MEASURABLY shrinks the convex-hull
  regression (~2.8e18 → ~3.5e17, ~8×, gated in tmesh-011 at `worst_after < 1e18`),
  but does NOT eliminate it: residual slivers come from near-boundary INTERIOR
  vertices, so true full-Ruppert quality stays coupled to constrained boundary
  recovery, exactly as the classical termination theory requires.
- `exude` / `ExudeOptions` / `ExudeStats`: sliver removal by
  deterministic Steiner PERTURBATION — offending Steiner vertices
  nudged by seeded deterministic offsets, full rebuild through the
  exact kernel, rounds kept only when the sliver census strictly
  drops AND the exact audit stays clean; input points are never
  touched (bitwise-checked). The weighted-Delaunay exudation pump
  needs a weighted exact predicate — recorded no-claim below.

## No-claim boundaries

- Multi-region volumetricization does not claim quality/conformity
  beyond the recovered-face walls, the parent conduction E2E runner, or
  a cross-ISA mesh-byte identity. Facet Steiner midpoints are snapped
  onto the parent supporting plane; a point already on the plane is
  left bitwise unchanged. Constraint-edge (crease) midpoints stay raw
  so two non-coplanar parent facets adopt the same Steiner vertex
  (tmesh-019). Self-intersection of
  distinct region surfaces is refused only when both windings claim the
  same retained tet, not by a complete triangle-triangle predicate
  sweep. The discarded cavity/exterior volume fields on the witness are
  producer diagnostics and are not an independent certificate.
- The rounded-cylinder primitive is a piecewise-planar approximation of the
  exact circular meridian and circular revolution. Its output reports the
  meridian and azimuthal chord-error estimates; neither the volume mesh nor its
  boundary is an exact curved geometry. The v1 constructor refuses fillets that
  collapse the cylindrical side or planar cap instead of emitting degenerate
  elements. General line/arc profiles, annular topology, anisotropic sizing,
  and curved high-order volume elements remain outside this constructor.

- Weighted exact insphere predicate (the Edelsbrunner weight-pump
  exudation variant; the perturbation flavor ships).
- INTERIOR FACET recovery ships in CONFORMING form for SIMPLE convex and
  non-convex planar facets (`recover_facets`, tmesh-015/016/021): existing
  coplanar tilings or batched longest-edge midpoint bisection of the fan/ear
  triangulation (one-split-per-round was
  MEASURED to starve at the rounds cap; batching finished the fixture
  in 7 rounds), twin adoption via the shared coordinate-bits index,
  a facet correspondence table re-verified against the finished mesh,
  and honest starved-budget counters. Steiner midpoints snap to the
  parent supporting plane (tmesh-018), so a planar facet stays planar
  when it is not axis-aligned. Constraint-edge midpoints stay raw so a
  crease shared by two parent planes twins (tmesh-019). Remaining no-claim:
  Full-Ruppert QUALITY:
  the diametral encroachment machinery cut the hull-split regression
  ~8× (tmesh-011); the residual is coupled to boundary-layer
  refinement — still successor scope.

- SEGMENT recovery now ships in CONFORMING form (`recover_segments`,
  tmesh-014): recursive midpoint Steiner bisection with twin-vertex
  ADOPTION at shared midpoints (the four body diagonals of a box meet
  at its center — abandoning bitwise-duplicate midpoints was measured
  to strand 3 of 4 segments before adoption landed), a boundary
  CORRESPONDENCE table mapping every sub-edge to its parent segment
  (built by construction, re-verified against the finished mesh), and
  honest `unrecovered` counters at depth/budget caps. Steiner midpoints
  snap onto the original parent chord (tmesh-020) so a general-position
  segment stays on the line. Crossing diagonals that no longer share a
  bitwise midpoint adopt the existing centre if it lies on the chord.
  Convex hull-facet conformity is gated test-side.
- Refinement is radius-edge with the minimum-new-edge policy floor;
  full local-feature-size Ruppert guarantees remain successor scope
  (sliver exudation ships in `exude`).
- Parallel domain coloring SHIPS (`delaunay_colored`, tmesh-013) —
  see Determinism; v1 is sequential.
- The 10⁷-point perf lane RAN (2026-07-09, ts1: Threadripper PRO
  5975WX, Linux x86_64, release): 10⁷ points in 100.0 s = 100,034
  points/s, 67.6M tets, throughput near-FLAT across the ladder
  (10⁴: 116k, 10⁵: 115k, 10⁶: 105k, 10⁷: 100k pts/s — BRIO locality
  holding over three decades), exact structural audit clean at every
  rung (full insphere certification at 10⁴). The historical ledger rows
  remain in bead uee3; current runs emit canonical fs-obs evidence from
  `tests/perf_lane.rs`. tmesh-006 pins 10⁴-scale
  behavior in CI; the nightly perf-CI cadence belongs to fz2.4.
- Remeshing no-claims: curved creases round under midpoint projection
  (straight creases are exact); boundary loops are locked, not
  remeshed; metric gradation control, log-Euclidean metric
  interpolation/intersection, and DWR-supplied discrete metric fields
  join with FLUX's estimator bead; the functional-pass architecture
  trades throughput for auditability until the perf lane says
  otherwise.
- Adaptivity receipts are accounting artifacts, not DWR, conversion-error,
  topology, or gradient certificates. The remap kernel covers only one
  piecewise-constant cellwise extensive scalar and MEASURES algebraic f64
  balance; the caller still owns overlap geometry, units, geometric/projection
  error, admissibility of internal variables, higher-order accuracy,
  monotonicity beyond non-negative scalar input, vector/tensor frame semantics,
  and continuum conservation evidence. Marked-cell refinement, mesh
  untangling, and dependent invalidation remain unimplemented. Those algorithms
  must retain their own evidence and feed this seam rather than infer authority
  from it. Effect booleans are explicitly caller-declared and do not prove the
  named outcome. Opaque 32-byte IDs are one-way adapter boundaries for
  lower/higher-layer identity types, not a new competing identity scheme.
- `orient3d_sos` is a projection cascade, not the full 3D
  Edelsbrunner–Mücke ladder (fs-ivl's documented no-claim); it is used
  only for walk routing here, never for conflict decisions.

## No-claim boundaries (hexdom)

- v1 lattice tier: frame fields, singularity graphs, and extraction
  live on box-lattice domains; general tet-domain frame fields, true
  CubeCover parameterization, and curved hex extraction are the
  research core this tier deliberately does not claim.
- The SH9 sampling is a faithful linear image, not the coefficient
  basis; exact band-4 Wigner-D rotation is the named growth path.
- Scaled Jacobians are exact (1.0) only for the axis-aligned tier;
  warped-element quality arrives with the parameterization.
- IGA and CutFEM cover most hex use-cases at higher accuracy — this
  module's own refusal says so, by design.

## Boundary-layer quality: the measured decision (bead iw3l)

- tmesh-017 runs the refine(split_hull_facets) → exude pipeline on the
  ledgered convex-cloud fixture: exudation cuts the sliver census 27%
  (183 → 134) and lifts the worst dihedral off exact zero, and the
  longest/2·shortest EDGE-aspect of the final mesh is ~19 — the
  ledgered 3.5e17 "radius-edge" is CONFINED to near-coplanar hull
  slivers whose circumradius explodes while their edges stay tame.
- A hull-EDGE diametral protection tier was implemented and MEASURED
  COUNTERPRODUCTIVE (worst 3.5e17 → 4.3e18, reverted): convex-hull
  edges of a point cloud are not PLC features; the classical segment
  rule protects INPUT segments only.
- `split_hull_facets` therefore stays default-OFF: removing the
  residual near-coplanar hull sliver class needs WEIGHTED exudation on
  an exact weighted insphere predicate (the recorded fs-ivl no-claim)
  — the honest continuation, demanded-driven.


## Tetrahedron/Cartesian-cell overlap moments

`overlap::tetrahedron_box_moments` constructs the actual tetrahedron/box
intersection and integrates volume, first moments and symmetric second moments
about an explicit caller origin. Six bounded half-space clips retain shared-edge
consistency; local normalization avoids world-origin determinant cancellation.
Both tetrahedron orientations are admitted. Degeneracy, unrepresentable metric
arithmetic, geometry caps and cancellation refuse before returning a result.
Cap ordering uses the existing deterministic elementary-function owner.

Predicate signs concern the normalized f64 geometry; intersections and moments
are measured f64 results, not certified bounds. Consumers must check aggregate
source coverage and conserved quantities against explicit tolerances.
Constitutive-history transport, momentum reconstruction, kinetic projection
accounting and native-fluid initialization remain higher-layer responsibilities.
The analytic tests cover simplex and clipped moments, cell partitions, translated
geometry, orientation reversal, invalid input and cancellation.

## Solid parts and boundary-frozen tet quality (IRP M1.3-W4)

`solid_parts` turns descriptions and identified tessellations into closed PLCs
for `volumetricize`, each with the exact surface it approximates:

- `profile_bar`: length, width, a C1 piecewise-cubic Hermite depth profile
  `h(x)` and circular through-holes across the width. `outline_solid`: a
  polygon with polygonal holes, extruded by a uniform or affine thickness.
  Both mesh one planar section with `planar::mesh_outline` and extrude it.
  Curves are sampled to the declared chord tolerance. Section coordinates are
  rounded to a declared power-of-two grid so boundary midpoints stay exactly
  collinear, and the receipt records the largest rounding (zero for on-grid
  input).
- `imported_solid`: an identified tessellation (for example an admitted STEP
  tessellation) becomes a PLC. The tessellation is the surface of record. A
  leak, a non-manifold edge or an orientation conflict refuses; nothing is
  repaired.
- Every part declares `fs_geom::ReferenceState` (the type fs-io's
  representation admission re-exports). `None` refuses.
- Curved patches are re-bound through the parent-facet index of
  `source_faces`, never by vertex keys. `SolidPart::snap` and
  `SolidPart::refine_snapped` (the `refine_uniform` split) move boundary
  vertices onto their exact patch. A vertex on two curved patches refuses.
  `midside_projection` tabulates the exact-surface midside node of every
  boundary edge for `fs_solid`'s TET10 `BoundaryProjection`.
- An optional quality pass follows each snap. It first peels boundary slivers
  whose two boundary faces lie on one patch; every boundary vertex stays on
  the exact surface. Then `tet_improve::improve_tets` runs: it smooths free
  vertices (untangling inverted stars first) and makes 2-3/3-2 flips across
  interior faces and edges. Frozen vertices never move. Flip candidates are
  built with the parent tets' orientation, so a positive sign is the validity
  test. The pass refuses if a tet stays inverted or if the oriented volume
  sum moves by more than 1e-10 relative. It aims at a target dihedral and
  reports what it reached; it certifies nothing.

Measured (ts1, `tests/solid_parts.rs`, release). Undercut bar, 3 rungs (26 262
/ 210 096 / 1 680 768 tets): straight-sided volume order 1.986 then 1.997;
exact-surface TET10 order 3.99 then 4.00 (relative error 2.8e-9 at rung 2);
minimum dihedral 5.004 deg on every rung against a declared 5 deg floor;
genus 2 and solid Euler characteristic -1 on every rung. Bridge outline with
three holes: volume equals shoelace area x thickness within 7e-15.

No-claim: generated holes run across the width only. `outline_solid` takes
polygons (no curved outlines) and a uniform or affine thickness. The quality
pass has no vertex insertion or multi-face removal, so a configuration it
cannot improve is reported below target, not hidden. The floor is met by
improvement after each snap, not by `volumetricize` itself (its census still
shows about 1 deg).

## Density-weighted tetrahedron/Cartesian intersections

`overlap::tetrahedron_box_density_moments` retains an explicitly supplied
positive P1 density field through the SAME bounded six-plane clipping as the
original geometric-moment entry. Clipped vertices carry one normalized affine
density scalar; their identity and cap membership depend only on XYZ.
Convex interpolation preserves positive density, and integration-center
position/density use the same face-occurrence weights.

The result contains unweighted volume, physical mass, and first and raw second
mass moments about the explicit input origin. Positive tetrahedral decomposition
integrates the cubic `rho*x_i*x_j` polynomial exactly on measured f64 geometry.
These moments integrate affine enthalpy/linear momentum, angular momentum and
quadratic kinetic storage without a centroid-density or uniform-density
substitution. The rotational inertia tensor is trace(second)*I-second.
A caller transporting an affine material cell supplies its original rho/J;
this owner does not infer material sources, phase changes or thermal expansion.

The original volume-only path keeps its own moment integration and uses the
same three-coordinate clipping specialization. The density path adds one
scalar per clipped vertex and constant-size polynomial work, without another
geometry solve or adaptive quadrature. Binary-factored moment products retain
representable combined density, volume and coordinate scales. Nonpositive or
unrepresentable normalized density/mass refuses; no absolute density floor is
introduced. Existing geometry limits, cancellation points, orientation checks
and complete-result publication apply. Coverage/conservation audits remain
with the caller, and neither path claims certified intersection bounds.

The production numerical leaf's six Rust tests passed with the pinned compiler:
independent cubic Dirichlet integrals, density-weighted centroid/rotation,
vertex/density transforms, origin translation, extreme representable products
and invalid input. Five additional native overlap regression definitions cover
six-plane and thin-box cuts, density-weighted storage, partition conservation,
orientation, world/unit transforms, the uniform-density limit and cancellation.
Those native integration tests have not been compiled or run in the constrained
environment; the numerical-leaf pass is not a full-crate build claim.

### Phase E6 Conservative Remap & Adaptivity Gate (`e6.conservative_remap`, `frankensim-ext-adaptivity-remap-u7ay`)

`crates/fs-mesh/tests/conservative_remap_e6.rs` and
`tests/e2e/new_domains/contributions/u7ay/e6.toml` wire the `e6.conservative_remap`
release gate over `MarkedTetRefinement`, `overlap::{tetrahedron_box_moments,
tetrahedron_box_density_moments}`, `conservative_cell_remap`, and
`AdaptivityReceipt`:
- conforming 6->12 edge-star Kuhn tet refinement with mark-order invariance,
  exact `parent_elements` lineage, and exact P1 affine prolongation (`< 1e-14`);
- actual convex tet-to-Cartesian 2x2x2 overlap clipping and affine density moment
  conservation (`volume = 1.0`, `mass = 1.6`, `mx = 0.85`, all `< 1e-12`);
- extensive `conservative_cell_remap` fed directly by geometric overlap fractions
  (`max_cov_defect < 1e-12`, `|balance_defect| < 1e-12`, uniform-density target
  reproduction `< 1e-12`);
- declaration-only `AdaptivityReceipt` covering both QoI improvement and a
  visible QoI-regression / exceeded-balance fixture;
- byte-exact replay and 6/6 hostile typed refusals (`Cancelled`, `TooMany`,
  `SourceCoverageExceeded`, `NonFiniteSourceValue`,
  `PhysicalTopologyWithoutConnectivity`, `GradientContinuityUnproven`).

