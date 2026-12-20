# CONTRACT: fs-contact

## IPC-family smooth log-barrier body-body lane (`ipc_barrier`, bead `frankensim-ext-contact-ipc-lane-wmwt`)

`ipc_barrier` hoists the reusable Incremental Potential Contact (IPC) smooth log-barrier (`LogBarrier`), scalar Huber and 2D $C^1$ IPC friction mollifiers (`HuberFrictionKernel`, `IpcFrictionMollifier`), feature-aware body-body distance evaluation (`pair_distance`), outward-rounded interval trajectory distance enclosures (`pair_distance_interval`), conservative broad-phase candidate generation, interval-checked CCD-limited filtered Newton line search (`step_ipc_barrier`), conditional non-intersection certificates (`NonIntersectionCertificate`), local feature-regime sensitivity classification (`SensitivityDisposition`), and Rep-Router-style explainable lane selection (`select_contact_lane`) into `fs-contact`. `fs-solid::contact` consumes `fs_contact::ipc_barrier::{LogBarrier, HuberFrictionKernel}` directly (strict `fs-solid -> fs-contact` dependency direction).

Non-intersection is claimed **only conditionally** (`NonIntersectionDisposition::ConditionalVerified`) when all five audited preconditions hold: initially admissible geometry (`d_lo > 0`), complete conservative candidate set, interval-certified CCD-limited steps on every accepted iterate, converged Newton/friction optimization within budget, and independent post-step all-pairs outward-rounded interval verification over `[x_n, x_{n+1}]`. Any violation emits `NonIntersectionDisposition::Withheld` naming every failed precondition. Smooth sensitivities are scoped strictly to fixed smooth feature/friction interiors (`SensitivityDisposition::LocalSmoothVerified`); topology, crease/medial-axis, and stick-slip transitions emit `SensitivityDisposition::NoClaimGeneralizedNeeded`. Verified in `crates/fs-contact/tests/ipc_barrier.rs` and `crates/fs-solid/tests/contact.rs`.

## Complete symmetric narrowphase coverage for `ConvexHull`, `TriangleMesh`, `HeightField`, and `Sdf` (`sdf`, `dispatch`)

`sdf` provides exact 1-Lipschitz Euclidean polyhedron signed distance/gradient (`hull_signed_distance_and_gradient`) and three warm-zero-allocation narrowphase kernels complementing `collide_sdf_into` and `collide_mesh_sdf_into`:
- `collide_hull_sdf` / `collide_hull_sdf_into` (`NarrowphaseRoute::HullSdf`): `ConvexHull` vs `PosedSdf` (parametric & octree SDFs) with origin bounding-sphere culling, direct hull vertex evaluation, tetrahedron circumsphere pruning, and SDF anchor projections.
- `collide_mesh_hull` / `collide_mesh_hull_into` (`NarrowphaseRoute::MeshHull`): concave `TriangleBvh` vs `ConvexHull` with BVH circumsphere pruning, Halton-seeded Frank–Wolfe, and flat-face inset vertex projection (suppressing phantom zero-depth side-wall normals on resting manifolds).
- `collide_heightfield_sdf` / `collide_heightfield_sdf_into` (`NarrowphaseRoute::HeightFieldSdf`): `HeightFieldChart` vs `PosedSdf` with tight `aabb_in_frame` subgrid extraction, 2×2 min/max pyramid & 2-bit `zmin` culling, and smooth SDF-gradient normals free of internal-edge ghost catches.
- `dispatch::collide_geom_pair` additionally routes `(TriangleMesh, Primitive)` symmetrically via `SdfGeometry::Primitive` (`NarrowphaseRoute::MeshSdf`) with primitive/parametric anchor projection and flat-face inset support, propagates `ContactQuery::tangent_hint_world` into SDF frames, and preserves exact swap symmetry across `collide_geom_pair`, `geom_distance`, and `object_distance`. Verified in `crates/fs-contact/src/dispatch.rs` and `crates/fs-contact/tests/sdf_narrowphase.rs`.

## Dynamic BVH refit & 3-way self-collision midphase (`broad_phase::mid_phase::BodyBvh`)

`BodyBvh` supports zero-allocation, single-pass reverse-DFS-preorder bottom-up dynamic
refitting (`refit_from_bounds`, `refit_from_fixed_elements<K>` matching MuJoCo
`flexElemAABB` + `updateDynamicBVH`), fixed-arity deformable element construction
(`build_from_fixed_elements<K>` for 1D rods, 2D shell triangles, and 3D tetrahedra),
iterative AABB overlap queries (`query_aabb_overlaps[_with_scratch]`), and MuJoCo-style
3-way self-collision midphase (`query_self_overlaps[_with_scratch]`) with topological
adjacency skipping, `(contype, conaffinity)` pruning, canonical ascending output, and
atomic fail-closed validation. Verified against exact `O(N^2)` brute-force oracles in
`crates/fs-contact/tests/sap_broad_phase.rs`.

## Unified signed surface distance & multi-geom proximity (`dispatch::{geom_distance, object_distance}`)

`dispatch::geom_distance` computes exact signed surface distance (`< 0` penetrating,
`> 0` separated up to `distmax >= 0`, `== distmax` beyond cutoff) and MuJoCo-compatible
`fromto[6]` closest witness points (`from_a`, `to_b`) across all `GeomCollider` shapes
(analytic primitives, general convex hulls, heightfields, SDFs, and mesh-SDFs) with
pure geometric surfaces (stripping per-geom solver margins) and exact swap symmetry.
`dispatch::object_distance` computes the minimum signed distance across two multi-geom
bodies/subtrees with dynamic cutoff tightening, skipping `UnsupportedPair` combinations
while failing closed on invalid cutoffs or malformed poses. Verified in
`crates/fs-contact/src/dispatch.rs`.

## Original source history after admitted finite contact motion

`SourceThermalEllipticCoulomb::accept_postcontact_motion` accepts an independently resolved finite phase without solving another impulse, compliance or traction response. Its declared first-order quadrature uses delta-slip = h v_post and unsigned path = |h v_post|. The original source query owner replaces speed and accumulated-distance coordinates from that motion, retains each principal source's accepted path origin and pinned claims, and refreshes coefficients for the next phase. Explicit temperature/pressure conditions retain their original schema and range checks. The original native law records the same resolved slip.

Independent absolute length gates check actual represented vector and source-path increments; a nonzero increment that disappears entirely refuses even with a loose tolerance. Cancellation/source/range failures publish no candidate. Input/output share the phase tangent frame, whose objective material transport belongs to the mechanical composition. The scene owns physical time. No pressure, physical contact duration, heat allocation or second mechanical response is inferred from an impulse. The caller must independently admit the finite contact path before adopting this candidate.

Three native and four source regression groups cover vector reversal, unsigned travel, objective transport, source pins/origins, actual speed, representation limits and atomic refusal. Pinned rustfmt and scoped whitespace checks passed; native compilation/test execution remains blocked by the available environment's full filesystem and exhausted dependency-build memory. These new fixtures are not claimed as executed.

> Status: ACTIVE (Stage 1, increment 1 — bead tqag). Capability-routed
> body-to-body contact over certified motion.


## Simultaneous directional Coulomb impacts

`frictional_multicontact::elliptic::solve_elliptic_frictional_contacts`
admits an explicitly oriented principal friction ellipse at each original
contact. A power-conjugate block congruence maps every normal, tangential and
cross-contact response into the existing non-associated circular Coulomb owner;
physical impulses and endpoint velocities are reconstructed in the original
basis. Normal impulses are solved together with friction, not supplied as
independent estimates.

Equal principal coefficients retain identity coordinates, including the
frictionless pair. Principal coefficients may be nonnegative: a single zero
admits exact free slip on that principal tangent axis with bounded Coulomb
traction on the other. The original disk solver uses a decoupled auxiliary
coordinate whose exact impulse vanishes; no physical compliance or epsilon
friction is introduced. The original full active mobility passes its existing
symmetry, positive-semidefinite and numerical-rank admission before the
singular coordinate map. Unrepresentable transforms and unproved determinacy
refuse. The original
contraction witness uses the exact two-dimensional spectral norm for tangent
blocks, preserving roundoff inflation and the strict contraction margin.

Acceptance independently checks original normal complementarity, ellipse
capacity, final-slip traction, tangential duality gap, coordinate/work agreement
and passivity. Native determinacy evidence remains labelled in its transformed
basis. Canonical contact-ID assembly preserves caller-permutation determinism;
cancellation and solver budgets retain the native owner's limits. This is an
instantaneous rigid impulse model: it introduces no duration, compliance,
contact pressure, thermal partition or finite-slip history.

The original tests cover analytical normal/tangential coupling, constructed
multi-contact roots, rotated frames, circular/frictionless reduction,
redundant/nonunique response, permutation, cancellation and refusal. Additional
free-slip regressions cover resisting-axis sticking during free-axis sliding,
shared contacts with different principal axes, and invalid physical mobility
that a singular map could otherwise conceal. Physical endpoint velocities use
the original complete mobility, retaining free-axis response to normal and
other-contact impulses. The coordinate transformation adds bounded quadratic
assembly; singly-zero coefficients also require original-mobility admission.
No performance benchmark or experimental friction calibration is claimed.

## Source-pinned directional impact coefficients

`sample_preimpact_coefficients` exposes the same complete original-source
refresh before a simultaneous mechanical owner knows any normal impulse or
mobility. Its candidate carries the selected impact coefficients and both
refreshed static/kinetic continuation laws. The existing single-contact impulse
entry point delegates to this sampler; neither route advances accepted path
coordinates, native slip, texture or finite-step temperature. Cancellation is
polled before, between and after the source work. A focused regression checks
normal-impulse-independent sampling, complete history preservation and every
sampler cancellation boundary. The mechanical consumer owns final admission
and publication of these private candidates.

`SourceThermalEllipticCoulomb::solve_preimpact_impulse` refreshes the original
principal claims at actual incoming tangent speed. The caller explicitly selects
kinetic or static source coefficients as one fixed impact ellipse, with no
automatic branch switch or inferred compression history.

Shared `SourceFrictionConditions` retains the complete query and explicit
temperature/pressure boundaries. Existing guards enforce original schema, fixed
external coordinates, claim pins, domains and matching physical conditions. Every
declared speed uses incoming slip norm; every accumulated-distance coordinate
retains its own accepted value exactly. Normal impulse does not define pressure.

The native impulse owner uses a temporary equal-coefficient law. Its loss remains
unallocated mechanical loss. The returned source candidate retains both refreshed
static and kinetic coefficient pairs for subsequent supported contact; native
accumulated slip, texture and last finite-step temperature do not advance. No
fictitious duration or finite-displacement step is used.

Both source bundles and the native result are admitted before returning a
candidate. Cancellation is checked between source axes and around native work;
all failures preserve borrowed history. Six focused groups cover analytic and
oblique impacts, all speed/path coordinates, physical condition ownership, claim
receipts, late refusal/cancellation, and subsequent static/kinetic support
continuity. These synthetic reference cases do not establish experimental
calibration of an impact coefficient model.

## Source-consistent physical segments for moving contact

`advance_driven_motion_consistent_with_segments` resolves original directional
material claims against the same segmented native trajectory that will move
the body. Source-distance trials use a no-op visitor. Once the source root is
accepted, its held coefficients are replayed from the original pre-phase
history and the actual visitor receives only that accepted trajectory.
The complete native replay report must equal the trial report.

Replay performs one additional bounded native integration and no additional
material query. Source evaluation counts retain their existing meaning.
Original claims, texture, path history and static/sliding admission stay intact.
Source and callback errors retain distinct owners. Visitors stage their own
physical state because a later segment failure or cancellation can follow
earlier visits; no accepted source history is mutated by this API.

Three focused groups check a sourced analytic breakaway with no speculative
pose visits, full-matrix zero-drive segment/path/work reconstruction, original
query receipts, and source/visitor/cancellation refusal with retry. General
curved segmented motion needs inner timestep refinement; changing source
conditions need a separate outer phase control.

## Source-owned driven directional motion

`SourceThermalEllipticCoulomb::advance_driven_motion_consistent` carries the
original ordered material claims, principal coefficients, texture and accepted
Resting/Sliding mode into the native driven friction owner. Each private source
trial starts from the same accepted history and mode. Temperature-dependent
static capacity can release a previously resting contact; a moving contact
continues on the kinetic branch.

The shared distance closure sets every declared speed to unsigned travel over
duration and advances each owned accumulated-distance coordinate from its own
accepted origin. It uses the actual native path, including changing direction,
rather than the net-displacement norm. Original material pins and receipts stay
intact. The caller supplies a physical/source bracket; full-matrix drive does
not supply a general free-slip upper bound. Accepted roots retain the existing
lower-sided residual and explicit evaluation budgets.

Four driven groups cover load-band hysteresis, temperature-triggered release,
speed-dependent breakaway with an independent scalar solution, curved full-matrix
path closure, source identity, and atomic refusal/retry. Coefficients remain
held within each phase. Inner curved-motion time refinement and outer
source/thermal refresh are separate accuracy requirements; no unique branch,
global error bound or measured material admission is inferred.

## Source-owned continuous directional sliding and arrest

`SourceThermalEllipticCoulomb::relax_motion_consistent` closes the original
ordered interface's declared speed and accumulated-distance coordinates against
the native `EllipticCoulomb::relax_velocity` trajectory. Distance is the unsigned
curved path, not the norm of net displacement. Speed is that distance divided by
the phase duration; each path coordinate starts at its own accepted source value.
Both selected principal coefficient bundles, their claim pins and the transported
native texture/history refresh together. The source point retains the original
temperature/pressure and every fixed external coordinate.

The existing scalar motion root and complete source-coordinate validation are
shared with the held-step consumer. The explicit bracket must lie inside the
physical/source domain; native full-matrix recoil supplies no Euclidean free-slip
upper bound. Acceptance requires the actual distance residual from below, not
merely a narrow bracket. Source/native evaluations are bounded and cancellation
is polled. A failed query, root, force admission or native trajectory returns no
changed source/history candidate. Motion-independent sources use one query.

Coefficients, normal load and geometry are held inside one phase. Average-speed
and endpoint-path queries are a time discretization for varying sources, not an
exact varying-coefficient ODE. Convergent subdivision belongs to the trajectory
owner. Nonmonotone sources do not imply a unique root; the native quadrature
estimates remain estimates. G1/G3/G4 tests cover analytic speed feedback and a
three-rung time ladder, path-dependent arrest and restart, unsigned curved travel,
source pins, independent coordinate origins, and transactional refusals.

## Purpose and layer

Blocker B3 (expansion plan, phase E2): body-to-body contact detection
with certificates instead of sampled heuristics. Layer: **L3** (deps:
fs-motion L2, fs-query L2, fs-geom L2, fs-ivl L1, fs-exec L0).
Explicitly NOT a dependency of-or-on fs-solid/fs-mbd solver internals —
those consume adapters; reusable contact protocols live here.

## Public types and semantics

### Independently held material environments in normal contact

`interface_binding::bind_isotropic_elastic_interface_at_fixed_environments`
and `PointContactMaterialCards::resolve_at_fixed_environments` retain separate
original query points and quantity schemas for each bulk material and the
ordered interface. Source-qualified moisture, composition, pressure and
concentration may differ; no coordinate is copied between materials or averaged.
Every participant retains its own explicit positive absolute temperature.
Optional `omega` values share one angular-frequency applicability point.

The original material owner computes the reduced modulus and limiting yield
stress. Selected bulk and interface coefficients must be constant at the held
conditions; rate, strain, stress and frequency-response samples cannot become
frozen Hertz coefficients. Interface-law coordinates and their quantity schema
remain bound to its own identity. Existing common-state and temperature-only
entry points retain their stricter schema rules and the admitted common-state
identity. The normal model continues to validate all three complete states.

The same immutable `SourcePointContact` supplies force, pressure, elastic
storage and Hunt--Crossley loss at the original geometry and operating limits.
This does not infer moisture transport, swelling, prestress changes, or
environmental work during loaded evolution. The existing source-point tests
exercise independent material/interface states, analytical Hertz pressure and
force, loss, source identity, model temperature limits and frequency refusal.

The additive `PointContactMaterialCards::resolve_from_bulk_states_at_temperatures`
and `resolve_from_bulk_states_at_fixed_environments` entry points accept the
existing complete `IsotropicSolidStatePoint` projections. Young/Poisson,
Young/shear and bulk/shear sources therefore feed the same original
Hertz/Hunt--Crossley evaluator, including yield, interface, geometry and
operating-envelope admission. Both supplied solids must belong to the exact
configured immutable cards. No bulk claim is reselected or replaced by a
derived property. Physical contact identities retain the selected parameter
roles; an unchanged source bundle cannot conceal a different constitutive
choice. These are frozen-state bindings, not a new thermal derivative or
contact-history law.

- `normal_patch::NormalLawSource` presents `(U,F,dF)` from an immutable
  `SourcePointContact` or a `FiniteGapResponseCurve`. Point stiffness remains
  derived from the bound bulk/interface model and geometry; finite-gap values
  remain the original curve's integrated force, segment tangent and energy,
  with `Estimate` authority and no extrapolation. No power-law fit or new
  constitutive trait is introduced. Original point/curve errors remain typed.
  Generic storage composition and point lowering live in
  `fs-couple::unilateral_contact::binding`, preserving dependency direction.

- `SpacetimeBody` — a finite body-frame support box bound to a
  `fs_motion::CertifiedMotorTube` (body-to-world). Validation refuses
  non-finite/inverted supports.
- `spacetime_candidates(bodies, window, max_pairs, cx)` →
  `BroadPhaseReport`: the conservative spacetime broad phase. Each
  body's windowed world box is `CertifiedMotorTube::box_action_over`
  over the WHOLE window — an enclosure for every `t`, so a
  non-overlapping pair provably cannot touch inside the window (no
  sampled instants, no tunneling between samples). Deterministic
  sweep-and-prune on the axis with the fewest closed-interval overlaps
  (x/y/z ties, then stable body indices); output pairs sorted; report
  carries checked/pruned counts and the worst
  motion versor-defect bound, which consumers must carry forward.
- `NarrowRoute` / `narrow_phase(pair, route_a, route_b, iters, cx)` →
  `NarrowVerdict`: capability routing. Stage 1 routes Convex×Convex
  through fs-query's certified `convex_separation` (its semantics pass
  through unchanged: `separation_proven ⇔ lo > 0`, overlap never
  claimed). Any pairing without a compatible declared route refuses
  with `MissingCapability` naming the pair and capability — never a
  guess.
- `ContactError` — typed refusals throughout;
  `CandidateBudgetExhausted` (program risk #2) lists every unresolved
  overlapping pair beyond the budget so the resolved prefix is never
  mistaken for the complete candidate set.

### Finite-patch normal response (bead `frankensim-b8bxd.5.1`)

`normal_patch` is a solver-independent, SI-only finite-patch constitutive
surface. Elastic Hertz sphere/plane and cylinder/plane rungs retain force,
patch dimension, peak pressure, pressure second moment, reversible energy, and
tangent. `PointNormalPatchReceipt` uses `N`, `J`, and `W`; the distinct
`LineNormalPatchReceipt` uses `N/m`, `J/m`, and `W/m`, so zero-valued outputs
cannot erase the dimension distinction. The Hunt--Crossley sphere rung adds
explicitly passive rate-dependent work for a bounded loading/unloading step.
Receipts carry canonical request and
receipt identities, caller input-authority ceiling, uncertainty, and checked
half-space, curvature, small-strain, layer, yield, rate, temperature, and
nonadhesion applicability ratios. `ConstraintBarrierReceipt` is deliberately a
different type with no force, patch, or energy fields, so IPC/barrier output
cannot masquerade as physical compliance.

The cylinder rung's existing logarithmic approach law uses
`delta(q) = q (ln(4R/a(q)) + 1/2) / (pi E*)`, with `a(q)` proportional to
`sqrt(q)`. Its recoverable energy per unit length is the physical loading work
`integral q d(delta) = q^2 (ln(4R/a(q)) + 1/4) / (2 pi E*)`; complementary
energy `integral delta dq` is not stored elastic energy. The public receipt
therefore satisfies `dU/d(delta) = q` on its admitted branch. Focused G1 checks
differentiate receipt storage and refine independent force/approach work
quadrature across four decades of line load. This does not extend the declared
half-space, curvature or small-strain applicability of the approach law.

`NormalPatchRequest::evaluate_displacement_controlled` drives the same laws
from `indentation_m`; the generic mechanical embedding uses this path. For
cylinders it solves `s - ln(1+s) = ln(2R/delta)`, with
`s = 2 ln(4R/a) > 0`, by bracketed Newton iteration capped at 64 steps. The
original evaluator then supplies every response, source-envelope check and
identity; an unresolved inverse or forward residual refuses. The supplied
line-load field neither sets nor seeds mechanical force. Zero penetration
gives zero elastic force and storage. Direct `evaluate` retains its explicitly
load-controlled cylinder query. G1 embedding tests check both control paths,
force/tangent/storage derivatives and work refinement; G0/G4 checks retain
source limits, lift-off, deterministic replay and atomic refusal/retry.

### Source-backed Hertz--Mindlin tangential contact

`interface_binding::mindlin::SourceMindlinContact` implements the shared
`fs_tribo::TangentialLaw` using an original `SourcePointContact`, both admitted
bulk elastic states and an explicitly selected scalar property from the same
ordered interface card. It obtains the circular patch radius and normal load
from the original Hertz evaluator and retains each original source shear
modulus. Independent K/G sources feed both normal and tangential stiffness
without a lossy reconstruction through E and nu, including near the auxetic
and incompressible limits. The coefficient is never inferred from a material
name or copied from the normal model. Original property-use receipts, uncertainty,
authority and the normal operating envelope remain accessible.
`SourceMindlinState` additionally retains the exact original normal-model and
resolved-friction identities. Numerically equal coefficients from a different
ordered interface, specimen history, query or selected claim cannot import
retained shear. Its native constitutive state is exposed read-only.

The caller explicitly selects the classical decoupled, isotropic, constant-load
Mindlin approximation with one local Coulomb coefficient. It does not combine
unequal static/kinetic coefficients. Missing properties, wrong units, rate- or
history-restricted sources, noncircular geometry, nonelastic normal models and
zero-area contact refuse. Stepping retains the original source temperature and
normal load; a nominal-pressure refresh, transverse motion, foreign mechanical
or source checkpoint or excessive step duration refuses before publishing history.
Thermal coefficient changes and changing normal load need a separate physical
history-transfer model; a newly unloaded contact is not such a transfer.

The generic modal tangential consumer can use this source owner directly.
`tests/source_mindlin.rs` covers the independent `8 a G*` stiffness and Hertz
backbone, distinct material/interface substitutions, original receipt retention,
frictionless data, domain refusals and exact retry from retained preload. These
synthetic G1/G3 checks establish numerical/source integration, not calibration
against a measured specimen.

### Source-backed circular Hertz sliding and spin

`interface_binding::mindlin::sliding::SourceHertzSlidingPatch` reuses the
original `SourceMindlinContact` admission, including its explicit ordered
interface coefficient, bulk materials, fixed external conditions and exact
normal response. The native Hertz law integrates local Coulomb traction under
the original pressure distribution for simultaneous two-axis translation and
normal-axis spin. Mixed motion reduces both the resultant sliding force and
spin moment relative to independently saturated limits. The response retains
the original normal-model and resolved-friction identities; complete source
receipts, uncertainty and authority remain available through the binding.

Construction checks a borrowed, source-matching elastic checkpoint with exactly
zero retained shear energy and force. It leaves that checkpoint unchanged and
does not transfer or erase loaded Mindlin history. This selects a distinct
zero-storage gross-sliding model. It does not solve partial slip, static
friction, rolling deformation or a transition between these constitutive laws.
At complete rest its zero wrench is one admissible set-valued selection.

The evaluator requires the original normal load and temperature, rejects a
pressure refresh and enforces the original step envelope. Prescribed slip and
spin are held over the admitted interval: heat is exactly the pressure-integrated
sliding power times that duration. Bodies, changing kinematics and heat
partition remain owned by their mechanical and thermal consumers.
`tests/source_mindlin/sliding.rs` checks actual pure/mixed force, moment and heat,
material/interface/geometry substitutions, complete source retention and
loaded-history, foreign-source and operating-domain refusals.

### Source-backed temperature-dependent Coulomb friction

`interface_binding::thermal_friction::SourceThermalCoulomb` implements the
shared `TangentialLaw` with explicit static and kinetic coefficient requirements
from one original ordered dry interface card. Every candidate evaluates those
same selected claims at its supplied contact temperature and, when explicitly
mapped, nominal pressure. Other admitted external coordinates remain fixed.
Property-use receipts, uncertainty, original selection and authority remain
available; no fitted material-name coefficients or silent source substitution
are introduced. Static pressure needs its quantity semantics, and rate, slip,
area, strain and history restrictions refuse even for constant-valued claims.

The native set-valued Coulomb solver owns traction, sticking, sliding and body
compliance. Temperature and pressure refreshes retain its accumulated slip.
There is no reversible contact potential: coefficient evolution changes the
dissipative law without introducing unreported elastic parameter work. Accepted
states bind the original card, fixed query, selected sources, coefficient roles,
axis mapping and authority. Foreign history, missing/out-of-support conditions,
wrong units, negative coefficients or kinetic friction above static friction
refuse the whole candidate. The mechanical and thermal consumers own normal
load/pressure generation, temperature evolution and heat partition.
`tests/source_thermal_friction.rs` checks the actual temperature/pressure force
and heat response, static breakaway, pinned source support and atomic retry.

The same source owner implements `ObjectiveTangentialLaw`: changing the contact
frame rotates only the native accumulated slip. Original ownership, selected
coefficient receipts and last physical temperature/pressure remain unchanged;
only a subsequent constitutive advance refreshes them. Identity transport is
exact and foreign-source checkpoints refuse. The retained-source regression
checks a loaded quarter-turn, unchanged receipts, physical continuation at a
different temperature, foreign-source refusal and exact retry. This lets framed
articulated heat trials reuse their accepted histories without aging or
re-querying them during orientation transport.

### Source-backed full speed-law parameters and Hertz traction

`interface_binding::thermal_friction::rate_dependent::SourceThermalFriction`
resolves every typed parameter of an explicitly selected original Coulomb,
clipped affine, Stribeck, hyperbolic or shifted-power curve from one ordered dry
interface. Initial source selection, parameter roles, quantity conventions,
fixed external coordinates and authority bind its identity. Temperature and
explicit nominal-pressure refreshes evaluate the same complete pinned claims;
they cannot substitute another usable source. Local speed remains the original
`FrictionLaw` argument at each Hertz pressure quadrature point. No centre-speed
coefficient or new constitutive formula replaces the original patch.

The bridge admits static external parameter sources only. Speed, path or other
unowned mechanical/history applicability refuses even on constant-valued
parameters. Curve parameters retain their actual dimensions (speed in m/s,
slope in s/m); the original law checks signs, coefficient ordering and positive
scales after every refresh. Shared roles may name exactly one shared
requirement, while ambiguous aliases refuse. Normal load and radius remain the
original normal owner's inputs, independently of source nominal pressure.
Each `SourceHertzFriction` retains the complete resolved parameter receipts and
original `HertzFrictionPatch`. No history, thermal store, data fit, experimental
validation or source-authority promotion is introduced; parameter support alone
does not establish the selected curve's empirical validity over speed/geometry.
Four focused tests in `tests/source_thermal_friction/rate_dependent.rs` cover
all five original curves at changing temperature, actual mixed shear/spin
traction, independent Coulomb pressure moments, source identity and sharing,
and quantity/support/physical-domain refusals.

### Source-backed directional temperature-dependent Coulomb friction

`interface_binding::thermal_friction::elliptic::SourceThermalEllipticCoulomb`
composes two existing `SourceThermalCoulomb` owners, one per material principal
direction. Both must retain the same ordered interface, fixed original query,
temperature/pressure axes and authority. Each selected static and kinetic claim
keeps its original source pin, uncertainty and usage receipt. The effective
interface texture direction is explicit; opaque surface names do not determine
it or a blend of differently oriented textures.

Each candidate refreshes both original coefficient pairs at the supplied
temperature and pressure, then calls the shared associated elliptical law once.
Coefficient evolution retains accumulated slip and the objectively transported
material direction, with no invented elastic storage or parameter heat. A
failure in either principal source rejects the entire candidate. The existing
matrix/multicontact consumers can use this `TangentialLaw` directly. The four
groups in `tests/source_thermal_friction/elliptic.rs` cover source-driven force
and heat, directional static breakaway, frame transport followed by coefficient
refresh, original pressure surfaces, pinned receipts and atomic domain refusal.
These are synthetic source-integration checks, not measured friction validation.

`SourceThermalCoulomb::resolve_with_query_axes` additionally admits explicit
surface-temperature, nominal-pressure, sliding-speed and accumulated-path
coordinates. `advance_at_query` requires the original complete coordinate
schema and refuses changes to every unowned external condition. Both response
axes and applicability-only bounds pass the original material owned-coordinate
checker. The source owner does not evolve these coordinates: mechanics and
thermal consumers must supply their actual coupled endpoint. The ordinary
temperature-only entry refuses additional owned axes rather than freezing them.

The directional owner refreshes both principal bundles at that same query and
retains their original pins, texture and accepted slip. Its explicit kinetic
mode uses only kinetic resistance for already-moving intervals while retaining
the full static coefficients in the returned checkpoint. A zero-slip kinetic
candidate still needs the dynamics owner's independent arrest admission. Four
groups in `tests/source_thermal_friction/query.rs` exercise two-temperature,
speed/path source response, preserved breakaway capacity, complete-query and
source-domain refusal, canonical coordinate ownership and atomic retry.

### Original directional sources with full matrix compliance

`SourceThermalEllipticCoulomb::advance_at_query_with_compliance` combines the
complete caller-owned query with the native full-matrix directional solve.
Both original principal source bundles are resolved once before the native
projection. Their ordered interface, selection policy, source pins,
authority, conditions and query receipts remain attached to the resulting
constitutive state. The explicit matrix owns all mechanical compliance;
a nonzero scalar compliance refuses.

The query refresh preserves every unowned coordinate and the existing
declared ownership of surface temperatures, pressure, speed and unsigned
path. Static-or-sliding and kinetic continuation use the same original
owners; kinetic continuation retains their static limits for subsequent
steps. Source/domain, force-budget or mechanical failures publish neither
refreshed source receipts nor constitutive history.

The caller remains responsible for consistency between motion-dependent
query coordinates and actual resolved slip. Released displacement is not
physical slip when compliance is nonzero. This bridge neither infers a
speed/path query from free motion nor supplies the surrounding consistency
root, thermal solve or trajectory event search.

The source-friction ellipse and query regressions cover rotated
off-diagonal compliance, independent associated work, static/kinetic
continuation, exact owned query coordinates, original source pins and
atomic source/budget refusals.

### Actual-slip closure for directional material queries

`SourceThermalEllipticCoulomb::advance_motion_consistent` closes the complete
original source query against the direct full-matrix native response. Every
declared speed is queried at `r/dt`; each declared accumulated path starts at
its own accepted source value and advances by `r`. Both selected principal
source bundles, fixed conditions, thermal/pressure owners and texture survive.

`elliptic::motion::MotionQuerySolve` supplies an explicit finite distance
bracket, absolute/relative length tolerances and a source-evaluation budget.
The safeguarded scalar solve admits only an actual residual
`r - norm(resolved_slip) <= 0` within tolerance. Bracket width alone cannot
grant a result, and full-matrix slip is never bounded by released Euclidean
displacement. Exact prescribed motion and motion-independent sources use one
source/native evaluation where applicable. Source, budget, arithmetic,
bracket and cancellation failures publish neither history nor source receipts.

The bracket is a mechanical/source-domain input. Nonmonotone or discontinuous
speed/path laws have no global existence, uniqueness or lowest-root claim;
unresolved responses refuse. The reported length defect induces a speed defect
of that length divided by the duration. Successive path defects remain visible
to an outer physical path owner. Branch selection and arrest localization
remain with mechanics. Four new G1/G3/G4 regression groups exercise independent
associated roots, rotated frames, actual-slip amplification, path continuation,
source pins, static/kinetic branches, one-query limits and atomic refusals.

### Source-backed thermal Hertz force and spin

`SourceThermalCoulomb::hertz_at(T, p, N, a)` binds the same pinned coefficient
claims to the original joint `HertzWrenchContact`. The immutable
`thermal_friction::hertz::SourceHertzWrench` retains the original owner identity,
complete resolved query/usage receipts and native law. Scalar Coulomb and Hertz
share one query-refresh admission; coefficient roles, uncertainty, selection,
fixed external conditions and authority remain unchanged. No different claim
may replace the original outside its support.
This T/p-only entry refuses sources with additional owned evolving coordinates
(surface temperatures, speed or path); it cannot silently freeze those inputs.

Compressive normal load and positive circular radius remain caller-normal-owner
inputs. Native admission checks their numeric physical domain; this bridge does
not derive normal elasticity, prove a Hertz footprint or promote normal geometry
authority. Nominal pressure is supplied only when mapped to the original source
coordinate and is never inferred from force and patch area, including at zero
load. The enclosing owner accepts temperature, mechanics and source receipts
together. The bridge adds no solver, history, storage, heat partition or reservoir.

Six focused Hertz groups cover temperature-dependent force/spin/heat, thermal
static breakaway with full response, explicit pressure versus normal geometry,
typed temperature aliases/fixed conditions, and source/domain/geometry refusal
with exact retry, including complete-query ownership refusal. All six and the
seventeen original/concurrent scalar, objective, elliptic and complete-query
groups pass in the original-source native lane; this is not a full Cargo/DSR
workspace gate.

### Source-backed Hertz--Mindlin normal loading and recontact

`interface_binding::mindlin::loading::SourceHertzMindlinContact` reuses an
original admitted `SourceMindlinContact` and the shared analytic changing-load
owner. Its initial positive indentation and normal storage are original Hertz
initial conditions; no new normal work is inferred at construction. Shear
storage remains separate from that normal potential in `TangentialLaw`.

Each `normal_step` takes an explicit target indentation and duration. The
original `SourcePointContact` admits the whole monotonic constant-rate segment's
operating box and evaluates its endpoint force, pressure and footprint. Native
history transfer must agree with the original Hertz geometry/energy within
arithmetic roundoff; source-domain bounds are never relaxed. Normal work and
normal energy come from the original source potential. Shear memory/heat come
from the existing analytic Hertz--Mindlin owner, including unloaded recontact.
No private modulus, friction default, coefficient refresh or memory reset is
introduced. Both normal and friction source identities bind every checkpoint.

All selected bulk, normal-interface and friction properties must retain static
source support. Complete query coordinates use the canonical material role
policy, with pressure excluded: a pressure-dependent value, pressure-only
validity bound, or even an extra pressure query cannot silently survive a change
in actual load and footprint. This also refuses unowned force, area, stress,
rate and unknown roles without guessing from axis names. Fixed temperature,
composition, moisture and concentration retain their declared meanings.

`normal_step` followed by `advance` retains the explicitly split
normal-at-fixed-shear/held-load-shear path. `advance_coupled_path` additionally
admits simultaneous affine indentation and scalar shear through
`loading::path::SourceMindlinPathInput`. The original normal source derives the
endpoint load, pressure, footprint and normal potential from indentation; no
independent force override or friction default enters this adapter. Initial and
endpoint kinematics retain the original duration/rate/geometry envelope.

The shared analytic `fs-tribo` path solves actual shear against the mechanical
owner's released displacement and nonnegative compliance, using its average
effort for both recoil and contact work. Source identities and complete history
survive loading, unloading, reversal and separation. The result keeps original
normal work/storage separate from shear storage and microslip heat. Cancellation
or source/constitutive refusal publishes no candidate. Normal dynamics, rotating
tangent frames, curved trajectory refinement and changing material conditions
remain with their physical owners; temperature stays at the original source
condition.

Seven source integration groups cover original Hertz work/authority, growth and
release, separation/recontact, typed condition refusal, material/interface
substitutions, simultaneous compliant motion with work/load-line closure at
1e-13 absolute, exact zero-compliance delegation, and retry after cancellation,
operating-envelope or foreign-source refusal (G1/G3/G4).

### Generic normal-patch embedding (bead `frankensim-b8bxd.5.2`)

`normal_patch::embed` maps public constitutive requests into a generic contact
port without accessing law internals or depending on multibody dynamics. A
`SmoothFixed` and converged solver sample alone can publish a typed point or
line action/reaction wrench, zero action/reaction residual, and tangent. The
immutable successor state records a deterministic exactly-once work key; a
checkpoint is the only rollback source. Eventful, stale, future, duplicate, and
nonconverged samples refuse before publishing a port. The embedded transition
retains the law receipt identities, uncertainty, and applicability fields.

### Finite-gap elastic half-space contact

`normal_patch::solve_finite_gap_half_space` is the reference rung for contact
patches whose exact undeformed separation is no longer adequately represented
by a local quadratic tangent. The caller supplies an arbitrary finite relative
gap on a uniform tangent-plane grid and a prescribed rigid approach. Exact
constant-rectangle integrals of the Boussinesq `1/r` surface-compliance kernel
couple the cells; a deterministic active-set solve enforces nonnegative
pressure, nonnegative final separation, and complementarity. The receipt
retains the complete pressure/opening fields, resultant, pressure centroid and
second-moment footprint, reversible elastic energy, active-set count, residual,
and a content identity.

`normal_patch::sample_finite_gap_from_chart` supplies the representation-neutral
geometry bridge. Given any solid `fs-geom::Chart`, a caller-bound geometry
identity, and an orthonormal support frame, it brackets the first
outside-to-inside surface crossing along the inward normal at every grid cell.
Its strict route requires the chart's rigorous continuous trace enclosure,
refuses missing outside/inside brackets or an unresolved zero-straddling
sample, and retains both endpoints of every height bracket rather than silently
collapsing geometry uncertainty into the nominal midpoint. A caller may
explicitly admit a finite nominal `NoClaim` chart for convergence-reference
work; any such sign decision downgrades the complete sampling receipt to
`Estimate`, and its retained intervals cease to be presented as rigorous
bounds. Consequently analytic, SDF, FRep, NURBS-derived, or mesh-derived charts
can feed the same contact solver under an explicit evidence policy; the adapter
contains no Euler-disc profile special case.

This is deliberately a convergence-reference and response-table generator,
not a per-audio-sample dense solve. Positive pressure inside a caller-required
boundary ring is a typed domain-size refusal, so a truncated pressure patch can
never be presented as a physical result. G1 manufactured coverage compares an
independently sampled paraboloid against the analytic Hertz force and footprint.

`normal_patch::build_finite_gap_response_curve` performs that offline-to-hot-path
transition without replacing the constitutive response by a fitted Hertz law.
It runs the dense solver at explicit, strictly increasing approach nodes,
requires nondecreasing force, and retains every underlying contact identity.
Runtime interpolation is piecewise linear in force and analytically integrated
over the same segment, so its tangent and stored energy obey
`dU/d(delta) = F`. The independent dense-solve strain energy remains attached
to every node; construction refuses when the curve-integral discrepancy exceeds
the caller's absolute-plus-relative refinement budget. Evaluation refuses
extrapolation rather than silently extending a table beyond its geometry/load
domain. The curve retains the source gap's authority separately, but every
interpolated response is explicitly `Estimate`: even an enclosed source gap
does not promote a piecewise-linear value between dense nodes without an
interval interpolation remainder.

`normal_patch::FiniteGapResponseFamily` composes curves on one identical
approach grid across a caller-named scalar configuration coordinate. Bilinear
force and stored-energy interpolation preserves `dU/d(delta) = F` at fixed
configuration, while both coordinate and approach extrapolation refuse. This
is the reusable hot-path surface for slowly changing geometry state such as
inclination; it remains `Estimate` and does not hide configuration-grid
refinement error.

### Source-bound JKR adhesion

`normal_patch::adhesive::SourceJkrSphereContact` supplies the short-range JKR
sphere/plane approximation from the original ordered dry interface, two bulk
elastic states and their explicit `adhesion-energy` work-of-adhesion claim.
Construction requires static sources at fixed external conditions, an explicit
attraction range, a Tabor parameter of at least five, and declared small-patch,
half-space, layer, nominal-strain, repulsive-pressure/yield and process-zone
limits. These are model applicability screens, not a certified approximation
error or a finite bound on the singular tensile edge stress. Original sources
remain attached to the owner; responses are model estimates, with explicitly
synthetic inputs retaining their synthetic classification.

The allocation-free evaluator preserves signed approach and force, actual
attached area, the Hertz repulsive contribution, the elastic-plus-surface
potential and its consistent tangent. A bounded safeguarded scalar solve avoids
subtractive cancellation near the displacement spinodal by using an offset from
its radius. `friction_contact_state` feeds the same area and repulsive load
to `fs-tribo` junction shear; a zero or tensile resultant never erases attachment.
`point_port` maps signed action/reaction forces and moments and refuses the
spinodal's unbounded tangent. Existing nonadhesive rungs retain their refusals.

`advance_monotone` follows explicit source-bound history tokens. Attachment at
zero approach and detachment at the displacement-controlled spinodal localize
each jump and report its released energy separately from smooth elastic work.
A prescribed-displacement segment satisfies `work = delta(stored energy) +
jump loss`; accepting the returned token prevents repeated detachment losses.
Smooth work uses `reversible_work_between` and `attached_path_average` on the
original radius parametrization. Five fixed Gauss--Legendre nodes exactly
integrate its degree-nine force/displacement polynomial in real arithmetic.
Scaled displacement moments avoid energy/radius subtraction, including tiny
motions and the fold. Original source admission remains active at both ends;
work crossing a snap belongs only to the explicit history owner. The bounded,
allocation-free calculation is a floating-point estimate, not a certificate.
`attached_path_end_derivative` differentiates that same mean force with the
start held fixed. Factored force differences and analytic interval-width
cancellation retain near-fold precision. Coincidence uses half the original
force tangent; the coincident fold is singular, while unequal admitted paths
ending there retain their finite mean-force derivative.
Load-controlled pull-off is exposed separately and is not used as a displacement
event. Finite machine stiffness, roughness, precontact finite-range attraction,
rate-dependent adhesion, viscoelasticity, mixed-mode peeling and experimental
validation require additional models. The original theory is Johnson, Kendall
and Roberts (1971), <https://doi.org/10.1098/rspa.1971.0141>.

`tests/adhesive_jkr.rs` reconstructs the original physical equations, independently
integrates cycle work, checks potential/force/tangent derivatives, distinguishes
force and displacement pull-off, exercises attachment and repeated separation,
checks zero-load/tensile friction and port signs, and verifies source scaling,
the weak-adhesion Hertz limit and applicability/history refusals.
Additional physical regressions compare smooth path work with dimensional
force integration, reversal/subdivision and one-ulp tensile/compressive motion.

`NormalLawSource::JkrAttached` explicitly selects this original stable attached
branch for native mechanical storage. Identity, signed approach, detached
energy reference and source applicability are unchanged. The fold supplies
finite energy and force while refusing a smooth tangent; crossing the fold or
maximum approach refuses. No phase switch, snap impulse or heat is inferred.
The original path-mean force supplies reciprocal contact work to `fs-couple`.

`normal_patch::adhesive::motion::JkrNormalMotion` adds finite relative normal
inertia with a held external force and the frozen original JKR source. Each
attached substep condenses the kinetic/contact discrete-gradient equations to
one safeguarded scalar root using the original path mean and its derivative;
detached flight is exact. Original touch and displacement-fold events split
time, preserve velocity and expose only the source's released storage. Ordered
fixed-capacity events, signed reaction impulse and its first time moment let
native free-body coordinates restore the same trajectory. Independent kinetic
work, contact storage, momentum and coordinate-moment checks gate the complete
proposal. Turning extrema, force extrema and any intervening effective-potential
barrier are checked before accepting a smooth path. Explicit source, travel,
speed, force, trial, root, event and cancellation limits publish no partial
state. An initially marginal attached fold refuses; detached touch at zero
attaches once at offset zero. Nine original-source regression groups cover
capture versus rebound from original snap losses, near-fold escape, exact free
flight and event timing, equilibrium moments, second-order smooth convergence
against independent force integration, wrong-root refinement and bounded retry.
This is one fixed normal with quasistatic contact radius; general elastic
networks, contact waves, finite-range attraction and automatic heat deposition
are outside this owner's scope.

The normal motion owner also accepts one frozen, undamped linear support with
explicit nonnegative stiffness and zero-force indentation. Its midpoint spring
reaction participates in the same kinetic/contact discrete gradient; detached
motion uses conservative midpoint integration and retains exact free flight
at zero stiffness. Original JKR force, source history, fold, and snap releases
remain unchanged. Contact and support work, impulses and first time moments
stay separate; endpoint energy includes both storages. Native consumers can
restore the sum of reaction moments while retaining the original spring port.
The existing force budget independently bounds contact, support and held load,
including spring-force extrema during reversals. Source, mass, numerical policy
and support parameters bind the immutable motion history.

The original monotone contact tangent locates the combined force minimum once
at construction. Each held-load call resolves at most one intervening maximum
of the contact-plus-spring effective potential, reused by all its substeps;
an energy-preserving endpoint solve cannot silently cross an inaccessible
barrier. Independent contact, support, kinetic-work and complete-energy gates
prevent a large preload energy datum from masking a local accounting error.
Six additional physical regression groups cover the exact detached oscillator
and second-order convergence, equilibrium reaction channels, stiffness/preload
changes to pull-off, inaccessible supported barriers, interior force limits,
and support-bound history. The nine original free-motion groups still pass.
Support adds no damping, moving anchor, changing material, or general elastic
network capability.

`interface_binding::adhesive_shear::SourceAdhesiveShear` selects constant
junction shear from explicit `adhesive_static_shear_strength` and
`adhesive_kinetic_shear_strength` claims in Pa at the SAME ordered interface and
query point. Both source receipts are retained. Missing data, incorrect units,
unowned rate/history restrictions, inverted strengths or normal-state identity
drift refuse. No shear strength is inferred from work of adhesion or bulk yield,
and no extra Coulomb term is silently added. `evaluate_jkr` checks the response's
normal-source identity and supplies its real area to the existing passive shear
leaf, including zero and tensile net load. The original input authority remains
unchanged, and frictional power is returned once for the thermal owner.
`tests/adhesive_shear.rs` covers source/refusal cases and the coupled JKR-to-shear
path through zero load, tensile load and detachment. This uncoupled local model
does not evolve shear-induced peeling, partial slip, wear or bond aging.

### Ordered material/interface binding

`interface_binding` retains the complete immutable `InterfaceSystemCard`, its
ordered material and texture roles, and the dependency-light `fs-tribo`
interface identity without promoting authority. Two complete
`IsotropicSolidStatePoint` bundles may bind only when their material roles and
exact physical query points agree with the interface card. The derived Hertz
modulus and limiting yield stress retain both full bulk-property bundles and
their usage receipts. Normal-contact binding additionally requires an explicit
nonnegative, dimensionally correct `adhesion-energy` claim resolved from the
same interface card and exact state point; absence or card/state rebinding
refuses rather than implying zero adhesion.

### Smooth tangential adapter (bead `frankensim-b8bxd.7.2`)

`tangential::smooth` is a solver transaction adapter over the public
`fs_tribo::partial_slip` law. Its regularization and fixed-branch derivative
are local numerical controls, not a smoothness, friction-calibration, or
cross-branch differentiability claim. The creepage deadzone acts on the
tangent-plane slip MAGNITUDE (isotropic), never per frame component, so the
world-frame receipt is covariant under the caller's tangent-frame rotation —
the componentwise form was an executed defect (7e-5 relative world-force
frame dependence) caught when the parked SO(2) conformance test first ran.
The endpoint wrench and its work remain unchanged by energy bookkeeping:
`SmoothResidual` forwards the law's independent work-closure residual and
nonnegative backward-Euler numerical loss. This loss is separate from the
physical microslip heat, including on purely elastic intervals.
The retained constitutive checkpoint includes the accepted tangent frame.
Changing the query gauge re-expresses the preloaded state without changing
its physical wrench. Common material-frame spin passes through unchanged;
the relative-slip regularization must not damp this rigid transport. Prepare,
rollback and restart preserve the same frame/history transaction.

The smooth fixed-branch tangent uses one original constitutive response and
the same analytic regional return stiffness as the nonsmooth solver. Its full
chain rule retains shear/spin coupling and the radial creepage derivative.
The existing probe scales declare a local tangent-creepage ball and spin
interval; they no longer select finite-difference stencils. A conservative
1-Lipschitz screen checks each region's yield and static/kinetic reloading
decision throughout that neighborhood. An unresolved boundary refuses even
when the aggregate state label is unchanged. These are floating-point local
screens, not interval differentiability certificates. Small-slip evaluation
retains the cubic regularization response without subtractive cancellation.
G1/G3 regressions compare all nine derivatives in elastic, partial-slip and
gross-slide states, retained frame/spin transport and reversal, tiny-radius
invariance, the subscale limit and stationary kinetic-boundary refusal.

## Invariants

- Broad-phase candidacy is conservative over the query window: a pair
  absent from `pairs` has certifiably disjoint windowed enclosures.
- Output ordering is a pure function of the inputs (deterministic
  sort keys everywhere; no HashMap iteration).
- Refusals leave no partial claim: budget exhaustion returns the
  unresolved remainder, capability gaps name the pair.
- Nonadhesive normal-patch laws refuse non-finite/negative and overflowing inputs, invalid
  curvature/modulus, adhesive, plastic, layered, out-of-rate, or out-of-
  temperature requests rather than silently extrapolating. Solver
  complementarity, residual assembly, and resolved contact state remain
  consumer responsibilities.
- The request declares a local geometry. A sphere law cannot be evaluated as a
  cylinder, and toroidal or highly elliptical contact is a typed refusal rather
  than an effective-radius approximation.
- Embedding does not upgrade a constitutive receipt into a solved contact
  complementarity claim. Its residual is only the explicit action/reaction
  closure of an admitted fixed branch; active-set, global convergence, and
  event resolution stay with the consuming solver.

## Error model

`ContactError` wraps `fs_motion::MotionError` and
`fs_query::QueryError` unchanged (their teaching text passes through)
and adds contact-specific refusals: body-count/support/window
validation, candidate budget exhaustion with the unresolved list,
missing narrow-phase capability, cancellation.

## Determinism class

Bit-deterministic given deterministic inputs: sorted sweeps, fixed
tie-breaks, fs-motion/fs-query deterministic enclosures underneath.

## Cancellation behavior

`Cx` checkpoints per body enclosure and per sweep row; narrow phase
inherits fs-query's cancellation strides.

## Unsafe boundary

None. Workspace lints; no `unsafe` blocks.

## Feature flags

None yet. CCD lanes will gate under features when they land.

## Conformance tests

`tests/contact.rs`, cases ct-001..ct-004: analytic screw-motion broad
phase (approach window overlaps, retreat window disjoint, both against
hand-computed enclosure geometry); determinism replay; budget
exhaustion listing exact unresolved pairs; capability refusal; convex
narrow-phase distance containment at a frozen time against the
analytic value.

`tests/normal_patch_law.rs` supplies G0/G1/G3 independent reconstruction of
Hertz resultants, pressure moments, reversible energy, and numerical tangent;
cylinder approach, energy, tangent, and scaling; Hunt--Crossley
loading/unloading passivity; zero/grazing and adhesion/layer/yield/rate/
temperature refusals; typed point-versus-line receipts; and deterministic
identity/authority replay. Test cards are synthetic and do not admit materials
or a contact configuration.

`tests/normal_patch_embed.rs` supplies manufactured prescribed-approach and
point/line unit checks; action/reaction and moment reconstruction; exactly-once
power/work, checkpoint rollback/retry, fixed-branch tangent difference,
stale/future/duplicate/event/nonconverged refusals, toroidal-refusal
propagation, and embedding identity mutation.

## Certified CCD (bead tqag, increment 2)

`certified_ccd(a, b, window, time_tolerance, max_windows, cx)` proves
clearance or localizes possible contact by conservative window
bisection over `CertifiedMotorTube::box_action_over` enclosures:

- SOUNDNESS (the Sev-0 no-tunneling claim): a subwindow is cleared only
  when the two whole-subwindow image enclosures are disjoint along a
  coordinate axis — no instant inside it can produce contact, with no
  sampling anywhere. Everything not proven clear subdivides to the time
  tolerance and is reported as a possible-contact window; the union of
  reported windows contains every true contact instant. ct-005 drives a
  bullet fully through a thin plate INSIDE the window (both endpoint
  enclosures disjoint — the exact trap endpoint sampling falls into)
  and requires a possible window containing the true crossing,
  localized to under 1% of the window.
- HONESTY: contact is never CLAIMED (box overlap is necessary, not
  sufficient); `ClearWindow` carries a certified lower bound on the
  axis gap; budget exhaustion is a refusal carrying the exact pending +
  unresolved windows in time order, never a truncated verdict (ct-008).
- THE ROOT-GUARD REFUSAL, EXECUTABLE (ct-007): bodies overlapping the
  whole window have no separation sign change for a global-root guard
  to find; certified CCD reports one possible window covering the whole
  domain instead of a false clear. This is why the design bisects
  enclosures rather than guarding roots of `separation(t)`.
- Determinism: LIFO bisection with the earlier half examined first;
  reports replay bit-identically (ct-006).

## Swept-vertex-hull refinement (bead tqag, increment 3)

`refine_possible_windows(a_vertices, a_tube, b_vertices, b_tube,
windows, max_windows, max_iterations, cx)` re-tests each
`PossibleContact` window
for POLYTOPE bodies: every body-frame vertex trajectory is enclosed by
`point_action_over`, and the convex hull of all trajectory-box corners
contains the body's image at every instant (a rigid image of a hull is
the hull of the vertex images). Certified separation of the two swept
hulls (`fs_query::convex_separation`; corner selection is the support
trait's documented exact case) PRUNES the window with a certified gap —
tight exactly where per-instant axis-aligned boxes are structurally
loose. ct-009 pins the trap: two 45°-rotated cubes passing on the
diagonal whose AABBs overlap at EVERY instant (the box route can never
clear them at any tolerance) prune with the analytic edge-to-edge gap.
Soundness: pruning requires `separation_proven` over a SUPERSET of each
swept body, so a window containing true contact can never be pruned
(ct-010 keeps the bullet's crossing window Retained); retention claims
nothing, exactly like the box verdict.

## SDF-obstacle route (bead tqag, SDF increment)

`refine_windows_against_sdf(vertices, tube, obstacle, windows,
time_tolerance, max_windows, cx)` prunes possible-contact windows for a
polytope body against a STATIC exact-distance chart. Soundness: exact
Euclidean signed distance is 1-Lipschitz (the theorem carried by
`TraceStepClaim::ExactDistance` — weaker claims refuse at entry by
capability name), so with the swept-vertex-hull corners enclosed in a
ball of radius `r` around any center `c`, every swept point satisfies
`φ(q) ≥ φ_lo(c) − r`; a positive bound proves the whole subwindow clear
with a certified gap. The center is the overflow-safe component-wise
bounding-box midpoint, and every corner distance is evaluated with
outward-rounded `fs-ivl` operations. Subnormal squared-distance underflow
therefore remains enclosed; arithmetic overflow produces an infinite radius
and disables pruning rather than creating a false-clear certificate. The
center choice affects only tightness. Because certified_ccd MERGES adjacent
possible windows, the route bisects internally with the same
LIFO/tolerance/budget discipline (budget exhaustion refuses with exact
partial state). ct-011 pins the value (a corner-region pass the AABB
route retains forever prunes against the curved surface; a lying chart
with a weaker claim refuses at entry) and ct-012 the soundness arm (a
through-shot's sphere-entry window survives as Retained).

## No-claim boundaries

- Normal-patch receipts are local analytic constitutive evaluations, not
  finite-element contact solutions, material-card admission, friction or heat
  partitioning, lubrication/EHL, plasticity, general adhesion beyond the explicit
  source-bound JKR rung, roughness, calibration,
  experimental validation, Euler-disc target fitting, or any one-millimetre
  optimum/ranking claim. Hunt--Crossley dissipation is a declared point-contact
  model rung, not a measured loss mechanism or coefficient-of-restitution
  shortcut. It augments either the admitted sphere/plane coefficient or the
  actual two-principal-curvature elliptic Hertz coefficient; force, consistent
  tangent, elastic storage, irreversible work, pressure, and patch axes remain
  one constitutive receipt. Toroidal and highly elliptical patches outside the
  elliptic-law numerical envelope have no physical-compliance claim in this
  module; they require a separately validated law. The generic embedding is not a port-schema-v2
  implementation, cancellation proof, global solve, or a replacement for the
  upstream coupled-port contract.
- Material/interface binding proves exact identity, dimensional admission, and
  state-point consistency. Its normal-model bridge selects exactly one
  supported immutable interface-card law (or one explicitly pinned card),
  derives its rate scale, damping coefficient, applicability ratios, and finite
  temperature domain, and rejects missing, ambiguous, out-of-domain,
  dimensionally wrong, or surplus parameter data. This is executable schema
  admission, not physical validation: it does not infer missing
  friction/roughness/damping values, establish a surface as representative of a
  physical specimen, or extend a solid material through a phase transition.

- The finite-gap rung removes the *quadratic-gap* approximation only. It still
  assumes frictionless, nonadhesive, small-strain linear elastic half spaces and
  piecewise-constant pressure cells. Grid/domain refinement, half-space-depth
  and finite-layer applicability, yield/fracture, material uncertainty,
  roughness/load sharing, and comparison with a finite-body FEM/BEM or an
  experiment remain caller obligations. Chart-to-gap bracketing proves one
  first crossing along each requested normal line; it is not a global convexity,
  single-valued-height, support-point, or topology certificate. Its
  second-moment semiaxes summarize the pressure field; they do not assert a
  Hertz pressure shape. A response curve is a passive table approximation to
  its retained dense solves, not a certificate between approach nodes; approach
  refinement and inclination/profile-state interpolation remain caller-visible
  error dimensions.

- Certified CCD verdicts remain ENCLOSURE verdicts: `PossibleContact` /
  `Retained` windows localize in time but never adjudicate contact;
  time-of-impact enclosures tighter than window bounds, refinement for
  non-polytope MOVING bodies (needs swept support maps from fs-motion),
  and MOVING SDF obstacles (the chart is static in this increment) are
  later work in this bead's staging plan. Stage 2 consumes
  simulated-flow tubes through a tube-source-agnostic interface.
- Narrow-phase routes: Stage 1 is Convex×Convex only. SDF-pair local
  gaps (fs-query `ImplicitGapOracle`), nonconvex decomposition,
  interval global optimization, and mixed-route pairings all refuse
  as `MissingCapability` today.
- Penetration depth is never claimed (fs-query's convex overlap
  no-claim passes through); EPA-class certificates arrive with
  fs-query bead hk8f5.
- Rep Router conversion/motion errors do not yet inflate contact
  bounds (fs-query bead fugfk); claims apply to the presented charts,
  not to abstract regions behind conversions.
- The broad phase and CCD prune on certified geometry enclosures, but
  the motion versor defect is REPORTED (`BroadPhaseReport::max_defect`,
  `CcdReport::max_defect`), not folded into the boxes; the fold is
  still open in this bead's staging plan.

## Evolving partial-slip coefficients

`SmoothTangentialAdapter::prepare_with_coefficients` consumes the original partial-slip changing-coefficient continuation without resetting regional history. Actual force, slip, heat, and the successor law use the new coefficients; signed `generalized_work.coefficient_work_j` remains an independent parameter-work port. The coupled caller must balance that port and publish its coefficient driver together with the contact candidate. It is not caloric heat. Existing commit, rollback, restart and work-key deduplication remain active, and ordinary prepare/restore remain coefficient-exact. The smooth-contact regression checks changed reaction, rollback/retry, new-law restart, and duplicate-work refusal through the real adapter.

## Single-contact normal impulse law

`impact::solve_normal_impact` is an allocation-free frictionless Newton law for
one scalar normal contact. Inputs are finite nonnegative gap and activation
tolerance, finite relative normal speed (negative means approach), positive
inverse effective mass `w = J M^-1 J^T`, and restitution `e` in `[0,1]`. Every
negative gap refuses; the activation tolerance never authorizes penetration
repair. Inactive or nonapproaching contacts receive zero impulse.

For an active approaching contact the response is `p = -(1+e)*v/w`, with target
speed `-e*v` and nonnegative loss `(1-e)*(-v)*p/2`. The result includes activation
and impact flags and an independently reconstructed fused impulse/velocity
residual. Arithmetic avoids intermediate overflow when the final response is
representable; nonfinite outputs, unrepresentable positive impulse, and a
restitution-velocity residual above `64*EPSILON` relative to approach speed
refuse. Consistent SI inputs yield N s, m/s, and J. The Newton law and midpoint
impulse work follow [Acary (2014), equations 5 and 21–22](https://arxiv.org/html/1410.2499v1).

The caller owns geometry, contact selection, Jacobian/inertia assembly, actual
state update and global momentum/work checks. This owner neither certifies a
sequence of pairwise impacts as globally admissible nor implements simultaneous
contact, friction, a Moreau–Jean stepper, gap stabilization, or partition of loss
into heat/damage. Six focused unit regressions cover the independent energy
and restitution identities, activation/refusal, scaling and extreme finite
responses. The broad nonsmooth-contact bead remains open.

## Coupled nonsmooth finite-patch tangential contact

`tangential::nonsmooth` solves supplied positive-load finite patches together
using the original unregularized `fs-tribo` regional return maps and the existing
Newton–Krylov owner. The caller supplies B = J M^(-1/2), so mobility B B^T is
passive by construction and may be rank deficient for shared-body contacts.
Slip/spin coordinates have an explicit torsional length and conjugate forces.
Canonical patch ordering makes simultaneous transitions invariant to input
permutation. No branch smoothing is introduced.

Newton–Krylov uses the analytic fixed-branch tangent of the original regional
elastic/Coulomb return. Its local blocks follow the constrained elastic
compliance projection, including the mixed shear/spin cross derivatives; the
same block is used for every Krylov direction at one Newton point. Exact yield
equality keeps the law's elastic branch. A static-to-kinetic traction drop
remains a discontinuity, with no claim of a classical derivative across it.
Blocks and work vectors are reused: each action needs two mobility-factor
products and O(N) local work, without a dense contact matrix, additional law
evaluations, or velocity difference stencils. `difference_step_mps` remains a
positive compatibility field and no longer changes the solve.

Acceptance independently checks endpoint velocity balance, each regional
Coulomb cone and associated-flow complementarity, and mechanical work plus
stored-energy change, physical heat, distinct elastic/mechanical backward-Euler
losses, and signed coefficient work. Coefficient continuation preserves loaded
regional history; parameter work is not thermalized. Prepare/retry leave
accepted history unchanged. Commit consumes all contact work once. Release
requires explicit export of retained elastic storage; recontact starts unloaded.

Native physical regressions cover analytic stick/partial/gross
slide, shared-body recoil and permutation, mixed slip/spin and frame covariance,
checkpoint/release/recontact, cancellation/nonconvergence, timestep refinement,
and changing coefficients. Tangent regressions check the original return inside
all three modes, passive symmetric response, paused kinetic history and elastic
unloading, and linear Krylov actions at an exact yield boundary. A full shear/spin
coupling case closes independent impulse and energy balances with three law
evaluations, independent of the former difference scale.
Normal-load/geometry admission, normal complementarity,
impact timing/restitution, Painleve classification, global uniqueness and
classical adjoints remain outside this tangential solver. Regional plastic
increments in `PartialSlipStep` expose the original constitutive flow for the
independent check without changing the return map.

### Low-Tabor adhesion with finite-range attraction

`normal_patch::dmt::SourceDmtSphereContact` supplies an explicitly low-Tabor
sphere/plane model. The contacting DMT-M branch retains Hertz geometry and
subtracts `2*pi*R*W`; an explicitly selected constant-traction Dugdale/Derjaguin
tail supplies finite-gap attraction up to the declared range. Potential and
force are continuous across touch and cutoff. One-sided tangents remain
explicit, and smooth point ports refuse those corners. Negative tail stiffness
remains visible to the enclosing mechanical solver.

Actual contact area excludes the attractive footprint. The source-bound shear
bridge's `evaluate_dmt` therefore produces no junction friction or frictional
heat across a gap, while finite attached area supports shear at zero/tensile
net load. Original source identities and synthetic authority remain intact.
Contact-load inversion includes zero and tensile load. Runtime evaluation is
allocation-free O(1), and conservative endpoint work invents no intrinsic
hysteresis or jump loss.

Tabor <= 0.1 and explicit range/curvature/elastic/stress limits are model-selection
screens, not an accuracy certificate. This is not the intermediate Maugis
crossover, rough contact, a fluid bridge or viscoelastic adhesion. Primary
references: <https://doi.org/10.1016/0021-9797(75)90018-1> and
<https://doi.org/10.1016/0021-9797(92)90285-T>. Seven `adhesive_dmt` regressions
cover original equations, derivative/energy consistency, corners, work cycles,
contact/noncontact friction, scaling and applicability; `adhesive_shear` adds
the original-source DMT-to-shear integration case.

`normal_patch::dmt::fixture::DmtSpringFixture` connects that same source-bound
finite-range law to a massless loading spring of stiffness K. With
S=2*pi*R*W/z0, stability requires K+F'(delta)>0. For K>S the attractive-gap
branch is stable and approach/retraction is reversible. For K<S that branch
is unstable: immutable history localizes snap-in at stage D=-z0 and snap-off
at D=-2*pi*R*W/K. The contact's geometrical regime remains separate from the
sign of the total force; an attractive gap never supplies solid shear area.
K=S is neutral with nonunique gap equilibria and refuses explicitly.

The original normal sources, authority and indentation envelope remain in
force. A bounded allocation-free scalar solve supplies contacting equilibria;
gap/separated equilibria and stability thresholds are analytic. Responses retain
spring storage, total potential, force-balance residual and the condensed stage
tangent. Geometric corners have no smooth tangent. Branch jumps report the
finite tip motion and release of contact-plus-spring potential at fixed stage.
The external transient/thermal owner decides where that release goes. Smooth
stage work uses the original exact-piece DMT work and a factored spring-energy
difference; only accepting a successor token commits a release. Total work
closes storage change plus jump release. Machine inertia, tip dynamics,
viscoelasticity and experimental validation are not introduced.

G1/G3 `tests/adhesive_dmt_fixture.rs` checks the original dimensional equilibrium,
the energy curvature of stable and unstable tail solutions, both event
thresholds, independent integrated cycle work, reversible stiff-machine cycles,
potential gradients/tangents, dimensional similarity and source/history refusals.
The fixture is a direct energy derivation for the existing DMT-M/Dugdale model;
the machine-stiffness motivation is Deng and Kesari (2019),
<https://doi.org/10.1016/j.jmps.2019.07.009>.

`normal_patch::dmt::dynamics::DmtInertialContact` resolves finite-mass normal
motion on the same original potential. With explicit mass m, loading spring
K, fixed-reference dashpot c and held external force Q, it advances
`m x'' = Q + K(D-x) - F_DMT(x) - c x'`. K=0 admits load control, c=0 retains
conservative motion, and the prescribed stage D has its own work port.
The source's exact-piece reversible work supplies the discrete contact force;
inertia, spring and damping use work-conjugate midpoint quantities. Snap-in
and pull-off therefore pass through finite-gap motion and kinetic energy,
without equilibrium jumps or automatic conversion of released potential to
heat. Only the explicit dashpot reports dissipation. Endpoint `DmtResponse`
retains the actual evolving solid area, repulsive load, original identities and
authority for tangential consumers. Gap attraction still supplies no shear area.

Each allocation-free proposal has explicit time, iteration, displacement,
velocity, force and source-range limits. `4m/dt^2 + 2c/dt + K > S` is required:
the original force slope is bounded below by -S, so this admits a unique
discrete-gradient root even through the two corners. A safeguarded scalar
solve refuses an out-of-range or unresolved step. Immutable history retains
geometry, velocity, stage, clock and physical model identity; rejected trials
or discarded successors change no accepted state. Separate stage work, held
load work, contact work and damping loss close kinetic/contact/spring storage,
with explicit force and energy residual gates. Mass may be a declared reduced
mass; this scalar owner does not invent the rest of a multibody assembly.

G1/G3 `tests/adhesive_dmt_dynamics.rs` checks detached impulse/work, conservative
attachment and detachment with finite kinetic release, damped settlement to
the original spring equilibrium, separate driven work ports, second-order
convergence to an independent unstable-gap trajectory, dimensional similarity
and transactional refusals. The scalar discrete-gradient method follows
Gonzalez (1996), *J. Nonlinear Science* 6, 449-467,
<https://web.ma.utexas.edu/users/og/PUBLICATIONS/paper_DisHamSys.pdf>.
Energy closure is not a temporal error certificate. Source conditions remain
fixed; adhesion kinetics, elastic-wave propagation, viscoelastic contact and
shear-driven peeling need their own constitutive and mechanical owners.

## Simultaneous normal impact admission

`multicontact::solve_normal_impacts` consumes one full contact-space inverse
mass `W = J M^-1 J^T` and solves all geometrically active normal impulses
together through `fs-solver::orthant::active_set`. Active contacts include
initially separating witnesses: an impulse elsewhere may make them approach.
Each declared rebound target is `-e*min(v_before,0)`; the coupled quadratic
imposes nonnegative impulse, endpoint speed above that target and normal
complementarity. Geometrically inactive contacts receive zero impulse while
their cross-contact velocity response is still reported.

Every gap must be finite and nonnegative, including values inside the activation
tolerance. Restitution remains the caller's coefficient in `[0,1]`; positions
are not projected and coefficients are never reduced silently. A solution of
the normal complementarity problem alone is insufficient for acceptance. The
owner reconstructs all endpoint speeds from the original supplied matrix and
checks separation, complementarity and the assembled relative midpoint work
`sum(p_i*(v_before_i+v_after_i)/2)`. Positive relative work beyond the explicit
energy allowance and arithmetic roundoff returns `EnergyIncrease`. Any admitted
positive numerical work is retained as `passivity_residual`; dissipation is not
a hidden thermal-heat assignment. For a physical assembly, relative work equals
kinetic-energy change minus prescribed-support work.

The positive-definite numerical candidate admits at most 64 contact rows and
retains its original active-set path. Redundant positive-semidefinite rows now
reuse the simultaneous Coulomb owner's original-matrix spectral/rank admission
and `fs-solver::orthant::solve_gram_orthant` bounded coordinate baseline. The
factor reconstruction is checked and reported; every accepted endpoint and
work value is independently reconstructed from the original supplied mobility.
No compliance, diagonal shift, or weakened physical tolerance is introduced.
Indefinite, rank-ambiguous and unresolved directions still refuse.

`MultiImpactDeterminacy` distinguishes `UniqueImpulses` from `UniqueVelocity`.
For two normal-complementarity solutions, monotonicity gives
`delta_p^T W delta_p <= 0`; admitted PSD mobility fixes `W*p`. With a complete
mechanical Gram matrix this determines native velocity, but a redundant
contact's impulse is only one law-satisfying representative. It is not an
authoritative local load, pressure, heat or moving-support-work allocation.
Before publishing a total loss, the PSD lane checks that pre-impact relative
velocity lies in the admitted mobility range within the existing speed and
spectral tolerances. Then `v_before dot delta_p` vanishes for an impulse gauge,
so total relative work is determined. Incompatible redundant prescribed motion
returns typed `UnresolvedWork`; no arbitrary dissipation is assigned. This is a
sufficient admission, not a complete classification of every source-work case.
`MultiImpactSolver` retains the actual SPD or Gram receipt rather than
fabricating a positive pivot for a singular system. These are floating-point
numerical admissions, not interval determinacy proofs. Cancellation returns no
accepted partial event. The existing one-contact law is unchanged.

G1/G3 unit regressions reconstruct rank-one impact/rebound and four-foot rigid
support motion independently, including roll/pitch inertia, input permutation,
unit scaling, differing restitution targets, the 64-row boundary and a
redundant energy-injecting chain. Weak unresolved modes refuse; every queried
PSD cancellation checkpoint refuses without publication. A redundant moving-
support counterexample with one fixed endpoint velocity and a continuum of
different passive losses must refuse.
This is a bounded frictionless instantaneous response, not CCD, a Moreau–Jean
time stepper, persistent contact, a Coulomb-cone solve, or a general
Painleve/nonuniqueness classifier. The nonsmooth-contact bead remains open.

### JKR applied load and compliant fixtures

`SourceJkrSphereContact::evaluate_force_controlled` evaluates the stable applied-load
branch from the closed-form JKR radius, including its marginal pull-off point.
It retains the original contact response and rejects loads below pull-off or
outside the original indentation envelope; it does not advance servo/history
state or invent a finite compliance at the force-controlled fold.

`normal_patch::adhesive::fixture::JkrSpringFixture` adds an explicit linear loading
spring between the contact and a prescribed stage. It solves `F = K(D - delta)`
and admits only the branch stable under both contact-radius and fixture
perturbations. The fixture fold satisfies `dF/d(delta) = -K`, interpolating
between force- and displacement-controlled pull-off. Total storage includes
contact plus spring energy; its derivative with respect to stage displacement
is the stage force. The stage port exposes the statically condensed tangent,
with the fold marked nonsmooth.

Immutable source/stiffness-bound history localizes attachment at zero stage
approach and separation at the fixture fold. Each event reports the finite tip
motion and the released total energy. A monotone segment satisfies
`stage work = delta(contact + spring storage) + jump release`; replaying an
accepted detached state cannot release the same energy again. Evaluation is
allocation-free with bounded scalar solves. The original material, geometry
and JKR applicability limits remain in force. The fixture is massless,
quasistatic and linear: frame inertia, nonlinear compliance, servo dynamics
and a dynamic jump solution are not inferred. Unresolvable finite-stiffness
folds refuse rather than silently becoming rigid control. The formulation
follows Deng and Kesari (2019), <https://doi.org/10.1016/j.jmps.2019.07.009>.

`tests/adhesive_fixture.rs` compares the dimensional force/radius equation,
independent full-energy stability Hessian, energy gradients and condensed
tangents, stiffness limits, next-representable values near the two folds,
ports and refusal/history behavior. A complete cycle is compared against an
independent radius-coordinate work integral, including both jump energies.

## Ballistic contact timing and isotropic Coulomb impulses

`ballistic::first_ballistic_contact` finds the earliest closing (or isolated
grazing) zero of a nonpenetrating constant-acceleration scalar gap over an
inclusive finite horizon. It includes an initially departing body's return,
uses a scaled stable quadratic evaluation, and refuses unresolved numeric
ranges. This is an analytic floating-point query, not interval-certified CCD
for arbitrary shapes, motion tubes, or persistent-contact response.

`tangential::impact::solve_isotropic_coulomb_impulse` consumes the existing
`fs-tribo::FrictionLaw`. For equal static/kinetic Coulomb coefficients, a supplied
normal impulse, and positive scalar tangent inverse mass, it returns the exact
two-dimensional maximum-dissipation disk projection. The inverse mass must
include spin, and normal/tangent response must decouple. The normal impulse is
unchanged. Actual endpoint velocity, capacity, nonnegative relative-mode loss,
and independent velocity/impulse-work residuals are checked before acceptance.

Both operations use constant work and storage. G0/G1 tests cover exact impact
and slip responses, spin-aware inertia, grazing/returning trajectories and
missed-endpoint collisions; G3 tests cover tangent rotation and unit scaling.
The mechanics owner supplies geometry, state application, moving-surface work,
and any slip-arrest event splitting. No finite-patch storage, heat partition,
unequal static/kinetic coefficients, general anisotropic or multicontact
friction, calibrated material authority, or certified nonintersection is
claimed by these two primitives.

## Coupled normal restitution and Hertz patch impulses

`tangential::impact::hertz::solve_hertz_impact` resolves one normal impulse
together with finite Hertz sliding and spin. The complete four-coordinate
mobility acts on `[Jn, Jtx, Jty, L/radius]` and returns
`[vn, vtx, vty, radius*spin]`. Each bounded normal trial delegates to the
original `fs-tribo::HertzImpulsePatch` with the normal-induced tangent/spin
velocity included. Its friction response then closes the original Newton
normal target. No associated-cone dilation, independent spin clamp, or
normal-first/tangent-after approximation replaces this non-associated law.

A sufficient global existence/uniqueness region is admitted before a root is
selected. For `W=[a,b';b,C]`, positive `a-mu*|b|` bounds normal growth.
With `S=C-b*b'/a`, the normalized Hertz wrench set's unit-ball containment gives
the sufficient uniqueness bound
`(mu/a)*sqrt(b'*S^-1*b)*sqrt(lambda_max(S)) < 1`.
Original SPD factors, a conservative Schur row-sum bound and a reconstructed
inverse residual supply the numerical witness. This is not an interval
certificate or a classification of every inconsistent/nonunique contact;
unproven feedback regions refuse explicitly.

Original four-coordinate endpoint compatibility, normal complementarity,
inverse-mobility impulse reconstruction, kinetic change and simultaneous
midpoint work govern acceptance. Coupled Newton candidates that create energy
beyond the explicit allowance refuse even when restitution is at most one.
Tiny signed roundoff remains visible and is neither clipped nor assigned heat.
The conditional patch loss is not an independently additive part of the total
impact loss. Global support evaluations, outer iterations, original patch
trial limits and cancellation are bounded independently.

The effective radius and normalized Hertz pressure-impulse shape are supplied
physical assumptions. The operation does not resolve an evolving footprint,
normal compliance/contact duration, multicontact, retained elastic history or
thermal partition. Opening contact returns the zero action within the admitted
model; nonzero closing speeds are not removed by a tolerance band.

## Continuous coupled dry-friction motion

`tangential::impact::multiple::relaxation::advance_coupled_friction`
advances `dv/dt = W*(drive + friction)` with the complete original SPD response,
held physical drives, and held symmetric force capacities. The declared model
has equal static and kinetic bounds. Moving coordinates retain opposing
Coulomb force; all exactly resting coordinates resolve their coupled reactions
through the original bounded solver. A resting coordinate leaves when the
coupled force balance cannot hold it. Each affine segment ends at its first
isolated zero-velocity event, so arrest and reversal require no speed-capture
band or timestep-dependent friction regularization.

Signed travel, absolute travel, drive/friction impulses and continuous per-port
work are integrated over the actual segments. Per-port friction work is
nonpositive along this path. Pairing one integrated impulse with only the two
outer endpoint velocities does not replace that work when modes interact or
reverse. The original-matrix impulse endpoint is retained separately from the
analytical stopped/held endpoint. Original inverse-mobility reconstruction,
kinetic change, work closure, capacity roundoff and actual force/impulse bounds
are independently checked before return; no impulse or residual is clipped.

The original 32-port bound, fixed stack banks, DD time/work accumulation,
bounded segment/active-set work and cancellation remain explicit. Zero duration
is an admitted identity after input/mobility admission. Singular/dependent,
unrepresentable, unresolved or over-budget paths refuse without a partial
candidate. Geometry and normal-load inference belong to the consuming physical
owner; changing held loading can be represented by successive declared
segments. Unequal static/kinetic history, wear and heat allocation are outside
this operation.

## Coupled scalar friction impulses

`tangential::impact::multiple::solve_coupled_friction_impulses` resolves up to
32 scalar friction ports simultaneously. The caller supplies the complete
positive-definite mobility and one frozen symmetric impulse capacity per port.
All coordinates are work-conjugate metres/second and newton-seconds; an angular
consumer retains its authored length when converting rate and torque impulse.
The candidate minimizes `v_before.p + p.W.p/2` over the original product of
physical intervals, including every cross-port response.

A bounded deterministic active set solves the free ports together, advances to
the first physical bound and releases incorrectly active bounds. Diagonal
normalization changes numerical coordinates only. One original admission factor
and one cached free-face factor use fixed stack storage, with no heap allocation.
A repeated free set reuses its factor. Singular or unresolved mobility refuses
without regularization. Independent per-port clamping is not this coupled law.

Acceptance uses the original supplied matrix's endpoint KKT residual, exact
box feasibility, support gap, reconstructed impulse and independent
inverse-mobility kinetic/work closure. Actual endpoint residuals are retained.
Initially nonzero reacting motion reaches a solve before tolerance admission,
so the velocity tolerance does not create a zero-impulse dead band. A separate
numerical impulse budget may refuse a required result but never shrinks its
physical capacity.

Total midpoint impulse work determines unallocated mechanical dissipation.
Individual port-work allocations can be signed when relative modes exchange
energy; they are not local heat shares. The input capacities declare this event's
set, without automatic static/kinetic history, normal-contact or trajectory
inference. Empty input is an exact identity. Every bounded matrix/solve pass
polls cancellation, and refusal publishes no partial candidate.

## Simultaneous non-associated normal/Coulomb point impacts

`frictional_multicontact::solve_frictional_contacts` solves the complete
normal/tangent Delassus coupling in one Newton–Krylov natural-map problem.
Separate nonnegative normal complementarity and tangential disk projection
implement Signorini–Coulomb without the artificial normal dilation of an
associated cone quadratic. Newton restitution and caller-owned nonnegative
normal velocity targets remain explicit, distinct laws. Initial penetration
refuses, and geometrically inactive contacts receive no impulse.

Stable contact identities canonicalize assembly and reduction. Independent
normal primal/dual feasibility, friction-cone, complementarity, sliding and
tangential duality checks follow the nonlinear solve. Actual midpoint contact
work then gates global passivity; a locally valid restitution candidate that
creates assembled energy is refused. All impact loss remains unallocated
mechanical loss, not an automatic thermal or friction-heat source.

The default input cap remains 21 contacts. Explicit `maximum_contacts` and
`matrix.max_variables` budgets can admit up to 256 supplied contacts and 768
scalar rows. More than 63 ACTIVE scalar rows require normalized SPD admission
and the original global weighted contraction witness. They use the same fully
coupled semismooth Newton/Krylov law, original-matrix residuals and work gates;
no sequential pairwise approximation, compliance or tolerance change is used.
The input capacity is not an acceptance guarantee: larger singular mobility
or unresolved determinacy refuses. Dense PSD/range, SVD and candidate-energy
spectral work remain bounded to 63 active scalar rows. Larger graphs may need
explicit Krylov restart/cycle budgets within the existing evaluation cap.

The larger SPD path reuses its admitted mobility factor for right
preconditioning when every normal projection branch is loaded. With the
natural-map row steps S, it applies W^-1 S^-1; this is the exact inverse of
J=S*W on a fully loaded sticking branch. If any normal branch separates, the
solve retains identity preconditioning. The exact Jacobian, true linear
residual, determinacy certificate and original physical acceptance gates
remain authoritative. Small SPD and bounded PSD/range paths retain their
existing preconditioners. The connected 64-contact mixed-friction and native
32-sphere fixtures pass with the default Newton/Krylov work budgets.

For small numerically SPD groups, a positive weighted contraction witness or
the full-rank candidate energy criterion below establishes unique impulses;
admitted semidefinite rows use the separate velocity-image witness below.
Distinct independently checked passive roots return `Nonunique`; a checked
root without a sufficient witness returns `UnresolvedDeterminacy`. General
unresolved rank-deficient manifolds and a complete Painleve existence
classifier remain outside this scope. Configuration
stepping, CCD, contact manifold discovery and a complete Moreau–Jean integrator
are separate owners.

Seven native physical test groups cover analytic oblique coupling, 3D sticking,
explicit target/restitution semantics, shared-body simultaneous response and
permutation/tangent-frame invariance, the existing frictionless oracle,
adversarial global energy injection, independently derived multiple Coulomb
roots, and numerical/geometry/cancellation refusal. The exact semismooth action
and redundant-contact right preconditioner below supersede directional finite
differences. The 1e-12 outer target and independent physical gates are unchanged.

## Straight-line swept-sphere contact timing

`swept_sphere::first_sphere_contact` finds the earliest entering or isolated
grazing contact from actual relative centres and velocities, the sum of the
radii, and a finite inclusive horizon. Common acceleration is admissible
because it cancels from relative motion. Initially overlapping spheres refuse;
touching departing or tangential pairs do not create a new entering event.

The constant-work, allocation-free query uses dimensionless closest-approach
and chord geometry with a rationalized entry root. It avoids squaring physical
distances or speeds, retains a B-to-A normal and relative normal speed, and
refuses unresolvable radius/separation or time ranges. Six G0/G1/G3 tests cover
interior crossings, oblique entry, grazing, misses, initial-contact modes,
near-touch cancellation, rotation, and large/small length scaling.

The transverse geometry uses compensated differences of products. Parallel
input directions therefore retain zero cross product instead of acquiring a
rounding offset that grows as separation/radius when the contact normal is
formed. A rotated central-flight regression checks the normal and absence of
an artificial orbital angular impulse across large and small length scales.

This is analytic floating-point sphere geometry. It does not certify arbitrary
shapes, accelerating relative trajectories, or general motion tubes; the
mechanics owner still checks the actual event geometry and momentum response.


### Redundant Coulomb contacts with determined velocity

`frictional_multicontact` separates numerical PSD/rank admission from physical Coulomb determinacy. It reuses original `fs-la` eigendecomposition, checks original-matrix spectral and orthogonality residuals and a separated numerical rank, and retains the unmodified mobility for every nonlinear, cone, complementarity and work check. No compliance or dropped physical row is introduced.

An exactly zero diagonal is admitted only when its entire ORIGINAL row and
column are exactly zero; negative diagonals and any nonzero coupling still
refuse. This allows constrained tangent directions without fictitious motion.
If both tangent self-mobilities vanish, the natural map uses the finite normal
step as its common tangent numerical scale. The original zero mobility and
Coulomb disk remain unchanged; positive tangent mobility retains the original
step. Positive normal mobility is still required.

When both original active tangent rows and columns are exactly zero, their
relative slip is fixed independently of every impulse. The original Coulomb
disk then fixes `p_t = -mu*p_n*v_t/|v_t|` for every nonzero slip. This exact
traction is completed before the unchanged full-law/work audit, including
slips below the numerical velocity tolerance and coherent-gauge proposals.
The zero columns make this a law identity with no velocity change, rather than
a sequential approximation to coupled recoil. Zero slip retains the static
disk as a representative load; it earns no unique local traction claim.
Genuine nonzero mobility is never declared locked, and the existing admitted
single-axis static/frictionless cases retain their original range proof.

`UniqueImpulses` retains the independent-row contraction result. When that
sufficient bound fails, the same checked candidate energy criterion may admit
the full positive spectrum without dropping any direction. Then
`impulse_energy_witness` records rank equal to the active dimension and the
global positive energy margin; `contraction_bound` remains one and its weights
empty. Strong normal/tangent coupling therefore need not reject a determined
friction response merely because a block norm bound exceeds one. The extra
bounded spectral work runs only after the contraction fast path fails.

`UniqueVelocity(PsdVelocityWitness)` has an explicit `PsdVelocityCriterion`: `NormalRangeObservable` uses the earlier friction-weighted normal-range feedback bound; `CandidateFrictionDirection` uses subgradients of an audited candidate. For any second Coulomb root, norm monotonicity gives `E + delta_p_n dot C delta_v_t <= 0`, with `E = delta_p^T W delta_p`. When this bilinear feedback annihilates the admitted mobility nullspace and its symmetric energy form is positive on the range, all roots have the same `W*p`, even when individual normal reactions vary. On a full-rank mobility this also determines every impulse coordinate. The report retains actual weighted directions, normalized null coupling, energy margin, spectral/orthogonality residuals and traction/subgradient residuals. Near-zero slip uses the declared sticking resolution; sliding directions and null coupling are checked relative to friction magnitude, including tiny coefficients.

A bounded SVD may propose a coherent traction representative, but it must preserve the ORIGINAL mobility image to roundoff and pass the complete original law/work audit before use. Neither representative nor minimum norm assigns a physical pressure distribution, per-contact heat, or individual moving-support work. Distinct checked velocity roots report `Nonunique`; two different impulse gauges alone do not. Unproved determinacy still refuses. These are sufficient floating-point admissions, not interval uniqueness or general Painleve classification.

Every accepted `UniqueVelocity` result also carries an
`impulse_work_witness`. For two roots with the same mobility image, the
midpoint-work difference is `v_before dot delta_p`, with `W*delta_p=0`.
The cached numerical range therefore checks the preimpact velocity's
nullspace projection before publishing TOTAL relative work or loss. The
witness retains its canonical active coordinates, rank, dimensional velocity
residual/allowance and original spectral/orthogonality residuals. Unresolved
work returns typed `UnresolvedWork`; a chosen passive representative is not
enough to assign a physical dissipation.

Before any raw-velocity work admission, an exactly locked sliding pair admits
the work identity
`v_before dot delta_p = (v_n - mu*|v_t|)*delta_p_n` for its three coordinates.
`impulse_work_witness.locked_tangent_substitutions` records each canonical
active contact, weighted slip direction and DD normal covector shift. Incoming
normal velocity and friction terms stay separate in DD arithmetic, preserving
a finite friction coefficient that ordinary subtraction would erase. Neither
physical W nor any state is transformed.

A cached-range dual supplies a candidate `y`; the ORIGINAL-matrix residual
`r = work_covector - W^T*y` is reconstructed with signed DD products. For a
cone-dual probe `x`, every same-motion root satisfies `(W^T*x) dot p = D`.
If every normal margin `g_k = (W^T*x)_n - mu*|(W^T*x)_t|` is positive,
`|p| <= hypot(1,max(mu))*D/min(g)` bounds ALL admissible representatives.
The candidate impulse and a fixed normal-only probe are tried; a selected
representative's norm alone is never taken as a bound. Original product
magnitudes set cancellation-aware numerical allowances. Unresolved or
underflowed positive bounds refuse conservatively.

`locked_tangent_work_admission` records the resulting maximum work variation
`2*B*|r|`, the actual event energy allowance in joules, the all-root impulse
bound, and any identically zero-friction coordinates. An absolute small
velocity residual cannot establish small work under a large pressure gauge.
Only work variation within that numerical energy allowance is admitted;
there is no exact/interval uniqueness claim. Compatible redundant loads
remain admissible, while differing losses, tiny slip amplified by large loads,
and swallowed normal-covector shifts refuse. The original velocity proofs
remain separate, and the result conservatively retains `UniqueVelocity` even
when fixed sliding happens to determine all impulses.

Exactly zero-friction tangents have zero impulse under the original law. If
their independent velocities defeat the full-range check, one bounded checked
principal-mobility analysis may omit only those coordinates. This admits
frictionless belts with different tangential speeds and mixed frictional /
frictionless contacts without replacing or dropping any row in the actual
contact solve. Nonzero coefficients, including tiny ones, keep both tangents.
The independent-impulse path performs no added spectral work. Downstream
mechanical consumers can combine determined body kinetic change and total
relative work to determine total moving-support work, including compatible
rigid rotation; individual redundant loads and source allocations stay
representative. Focused regressions include an analytic two-contact family
with identical velocity but losses ranging from zero to two joules, and
zero-friction/mixed-coordinate work admission.

Three added groups in `tests/frictional_multicontact/range.rs` cover normal
capture with one or both exact-zero tangent directions, frictionless null-space
slip with restitution, and refusal of tiny nonzero couplings or negative
diagonals. The full-lock sliding case now retains its finite physical friction
and admitted total work through the explicit law reduction above. Eleven groups
in `tests/frictional_multicontact/locked_tangents.rs` additionally cover both
tangent axes, basis changes, tiny nonzero slip, static load nonuniqueness,
normal coupling, compatible/incompatible redundant loss, directional ellipses,
original matrix limits, passivity and late cancellation. A private exact-root
regression exercises the real DD work admission for a sub-ULP friction shift
whose finite loss survives at very large pressure; the public seam retains its
earlier physical-complementarity refusal when its natural map cannot resolve
that pressure. Five native groups in
`fs-mbd/tests/articulated_locked_tangents.rs` use actual one-axis sliders and
full-tensor hinges: full support force/couple, signed base/plane work, real
linear/angular momentum, directional friction, endpoint limits and atomic
refusal. No tangent compliance, heavy support, collision discovery, finite-step
friction law or impact-to-heat partition is inferred by this extension.

Sixteen focused integration groups pass: the twelve earlier groups plus physical four-foot cube stick/threshold/oblique sliding with two independently constructed pressure allocations, independent tangent-frame covariance and permutation, an exact heterogeneous-friction example with two passive motions, and tiny heterogeneous-friction refusal. Three original analytic-action/preconditioner tests also pass. Native body motion follows for an actual mechanical Gram matrix; whole-workspace Cargo/DSR verification and broader Moreau-Jean scope remain separate.


### Finite-zone Maugis adhesion

`normal_patch::maugis::SourceMaugisSphereContact` solves the Maugis--Dugdale
cohesive-zone equations (Maugis 1992, DOI 10.1016/0021-9797(92)90285-T;
Leroy and Willert 2021, DOI 10.1002/zamm.201900313, equations 2--8).
Original elastic/interface sources and explicit interaction range select the
constant cohesive traction W/z0. The outer-zone closure is a positive quadratic
at fixed annulus angle; a single bounded scalar inversion selects stable
displacement- or force-controlled contacting equilibria across JKR/DMT limits.

Responses retain signed resultant force, true contact area, the Hertz repulsive
component, analytic tangent, and the finite radial pressure distribution.
The cohesive annulus contributes attraction but no solid junction-shear area.
Source identity and synthetic authority survive unchanged. Geometric smallness,
half-space/layer depth, nominal strain, cohesive stress and compressive pressure
limits are checked on the authored envelope. Smooth ports preserve action/reaction.

A zero-area contacting endpoint can retain attraction; a displacement fold is
also not a detached state. Endpoint smooth tangents refuse. Explicit-budget work
quadrature integrates the original force along the stable contact branch and
returns an error estimate, not an interval certificate. Distinct inputs that
collapse to one representable branch coordinate refuse zero-work inference.
No detached-reference absolute potential, deformed noncontact continuation,
attachment/snap dynamics, roughness, plasticity or universal material calibration
is claimed.

## Source-preserving adhesive held friction

`SourceAdhesiveShear::bind_jkr`, `bind_dmt`, and `bind_maugis` retain the original
ordered normal state, original shear claims and receipts, and actual solid
contact area in `SourceAdhesiveTangential`. Response/source identity mismatch
refuses. The Maugis cohesive annulus and DMT noncontact attraction contribute
no solid junction shear. The explicit source query remains frozen; the held
input must preserve its common contact temperature and current repulsive load. A
nominal-pressure source refresh is not inferred. Original synthetic/caller
authority is preserved. The adapter implements the existing tangential trial
trait and neither owns normal-area evolution nor claims mixed-mode peeling.

`SourceAdhesiveContactUpdate::{from_jkr,from_dmt,from_maugis}` carries the actual
normal response's solid area, repulsive force and original normal identity in a
small allocation-free value. `tangential_for_update` prepares a trial leaf;
`update_contact` publishes only its geometry after checking that exact identity.
The ordered source owners, selected strengths, query and temperature stay fixed,
and their allocations are neither replaced nor copied per update. Source drift
refuses before mutation. This accepts geometry resolved by the external normal
owner; its dynamics, normal work and any junction separation event remain that
owner's responsibility. Source regressions exercise JKR tensile-area evolution,
DMT contact/gap/reattachment, fixed source allocation/temperature, wrong-source
rollback and exclusion of the Maugis cohesive annulus from solid shear.

## Conservative DMT work in native dynamics

`NormalLawSource::DmtSphere` retains the original immutable DMT owner and its
absolute detached-reference potential. Signed negative approach reaches the
finite-range attractive branch. `energy_and_force` remains continuous at
touch and range cutoff, while the smooth-tangent `potential` interface still
refuses those corners. The low-Tabor envelope and source identity remain
authoritative.

`reversible_work_between` integrates the original piecewise force analytically
without subtracting nearly equal endpoint energies. The allocation-free scalar
midpoint numerator uses a centered Hertz series and exact quadratic-hinge
remainders for the same potential. No new damping, heat, snap hysteresis,
Maugis detached reference, or changing-source energy law is inferred.


### Exact semismooth action and redundant-contact Newton corrections

The coupled normal/Coulomb natural map now supplies an analytic semismooth Jacobian action through the existing `fs-solver` nonlinear interface. Normal positive-part and circular tangential-projection branches are fixed at each exact Newton iterate. Cached local blocks leave one original mobility-vector product per Krylov action; they do not perturb accepted contact state or turn a mode boundary into a classical adjoint. The unused `difference_step_impulse` configuration field is removed.

For admitted semidefinite mobility only, the owner caches a numerical pseudoinverse of the current Newton Jacobian as a right preconditioner using the existing `fs-la::factor::svd_jacobi`. Its cutoff is proportional to machine precision and matrix dimension. This preconditions the numerical correction only: the original contact mobility, Jacobian action, nonlinear residual, strict outer convergence target and independent physical gates remain unchanged. An unrepresentable right-hand-side component remains visible to the original Krylov residual. No artificial compliance, physical impulse clipping, or acceptance of a stalled solve is introduced.

The evaluation budget counts residual, Jacobian and right-preconditioner calls. Ordinary actions are quadratic; a new semidefinite Newton point may require one bounded cubic factorization, cached across its inner solve, with cancellation before and after. The 63-row cap remains in force.

All twelve physical contact regressions pass against this implementation. Three additional native unit tests independently compare smooth-branch derivatives with central differences, check exact-boundary action linearity and unchanged iterate, and demonstrate that an unfittable right-hand-side component is not hidden by the range preconditioner. Native rigid sustained-support regression and timestep evidence are recorded by the `fs-mbd` consumer. Verification is bounded native source-selected execution, not a full workspace/DSR gate.

## Accelerated relative sphere paths

`swept_sphere::accelerated::sphere_path` admits original relative position, velocity, constant acceleration, radius sum and inclusive horizon. It returns first entering contact and minimum gap on the entire unimpeded quadratic path. The derivative of squared distance is cubic; its quadratic turning points separate every monotone interval. At most three interior extrema and one entering root use bounded bisection (128 iterations each), fixed storage and a nonpenetrating entry bracket. Distances determine gaps without subtracting large squared distances. Exactly zero relative acceleration retains the original straight-line fast path.

Isolated tangent touches are not entering events. A touching stationary pair accelerating inward is reported for the response owner to resolve or refuse; no reaction is invented. Initial overlap, non-finite data and unresolvable numerical ranges refuse. Four G1/G3 groups cover hidden crossings between separated endpoints, accelerated departure/return, three distinct distance extrema, independently manufactured 3-D entry, grazing versus inward support and length/time scaling.

This is floating analytic geometry, not an interval enclosure or arbitrary-shape CCD certificate. A negative minimum after entry describes the unimpeded path; mechanics must stop before entry and independently audit its actual complete segment and witnesses.

## Shared bounded spatial broad phase

`broad_phase` owns one deterministic closed-AABB sweep shared by certified
motion and numerical trajectory consumers. Inputs carry unique stable IDs;
results retain original input indices and sort canonical ID pairs. Touching
boxes overlap. Invalid or nonfinite bounds and duplicate IDs refuse before
enumeration. The input cap is 65,536 boxes.

The sweep counts exact one-dimensional interval overlaps on each coordinate
axis and selects the least populated axis, breaking ties x/y/z. The count
preflights the explicit comparison budget before pair enumeration. Candidate
storage has a separate budget: exhaustion returns a typed error with a bounded
prefix, never a successful incomplete pair set. Cancellation is checked during
validation, counting and enumeration and around bounded sorts. Setup is
O(n log n); enumeration is O(n + k) for the selected axis, followed by sorting
the retained pairs. These are operation-count bounds, not hardware timing
claims. The certified wrapper keeps its complete unresolved-pair error list.

`swept_sphere_aabb` encloses a straight centre segment with an explicit sphere
radius and nonnegative padding, rounding finite bounds outward. It rejects
nonrepresentable enclosures. The caller owns the assertion that its motion and
shape lie inside the supplied boxes; a spatial overlap result alone does not
certify a curved trajectory, collision time, contact manifold or response.
The original certified wrapper still obtains each box and defect from its
`CertifiedMotorTube`; extraction of the shared sweep does not change that
authority boundary.

Seven focused native G0/G3/G4 groups cover 240 independent all-pairs scene
comparisons, permutation/replay, closed touching and signed zero, work/output
budget refusal, outward sphere bounds, malformed inputs/body ceilings, and
cancellation. A 4,096-body vertical fixture performs zero selected-axis pair
comparisons instead of the 8,386,560 required by a fixed x sweep. This is
operation-count evidence. The focused run compiles the production module with
the original geometry owners; it does not establish a full runtime-dependent
certified-wrapper or Cargo/DSR workspace gate.

## Conservative mixed-mode JKR peeling

`normal_patch::adhesive::mixed_mode::SourceJkrMixedMode` selects a circular, ideally brittle, conservative full-stick Griffith extension of the original sourced JKR sphere contact. It retains the original ordered interface identity, query, elastic states, work of adhesion, radius, interaction range and applicability envelope; tangential elastic stiffness uses the shared Mindlin half-space compliance. One potential determines actual contact area, normal and vector tangential efforts, reversible normal/shear/surface storage, energy-release rates and reciprocal coupled stiffness. Force control and displacement control expose their distinct stable branches and marginal peeling limits; bounded solves refuse missing equilibrium, invalid inputs, source-envelope violations and unresolved numerical equilibrium. No slip rule, empirical mode-mixity dissipation, post-instability trajectory or snap heat is inferred. The ideally brittle model can overpredict experimental area reduction and is not a universal adhesion calibration.

`SourceAdhesiveContactUpdate::from_mixed_mode` and `SourceAdhesiveShear::bind_mixed_mode` transfer the actual reduced solid area and original repulsive load into the retained source-bound junction-capacity owner. The caller must recompute the mixed-mode solution consistently with actual tangential loading and separately resolve any slip/peel transition; geometry exchange does not introduce a second elastic shear storage owner. Force control is closed form and displacement control uses two monotone solves bounded to 64 iterations each, without evaluation allocation. Seven original-source physical groups check independent Griffith equations, area reduction, both folds, energy gradients, full stiffness/compliance, vector path work, rotation and scaling; the sourced shear integration and original Mindlin regressions remain passing.

`mixed_mode::path` supplies a symmetric coupled discrete gradient of that same
normal/shear/surface potential. Exact polynomial product differences and the
radial stationarity secant give factored original work and an analytic endpoint
tangent without quadrature, finite differences, or division by a vanishing
coordinate increment. Original finite equilibrium error stays visible in a
separate work residual; a singular radial secant refuses. This endpoint work
exchange does not itself admit a physical trajectory. `admit_quadratic_path`
separately encloses the entire quadratic Bezier motion using convex hulls,
monotonic radius corners and bounded de Casteljau subdivision. It retains all
original applicability limits and the sourced static strength on the evolving
real area; interior probes can reject a path but never establish admission by
sampling. The shared evaluation budget, cancellation, unresolved bounds, fold,
static-capacity and source-identity refusals preserve the input source. These
are conservative floating-point screens, not interval certificates or an
inferred dynamic post-slip, post-fold, dissipation or healing law.

`prepare_discrete_path` retains a sealed original endpoint so subsequent trials
reuse its constitutive solve; mutable returned diagnostics cannot replace that
endpoint, and failed trials preserve the accepted cache.

`mixed_mode::motion::transport` rebinds accepted elastic shear through the
existing checked tangent-history rotation and a caller-supplied complete native
mobility and actual projected rates. Normal approach, original source and shear
owners, numerical policy, clock and step count remain fixed; an identity transfer
with unchanged projection preserves the exact token. One or two original source
queries admit the transported constant state, strict attached branch, actual-area
static capacity, force and speed under the shared work budget. The original
normal/shear/surface storage must remain unchanged within the stated numerical
energy gate. This is an orientation/projection transfer, not an integration of a
fictitious shear chord. The reported change of `v^T W^-1 v/2` is only a signed
contact-observable kinetic repartition; it is neither work nor heat. The native
owner must authenticate compatible geometry, actual momenta and total body
energy. Contact migration, relative torsion, intervening finite-rotation accuracy
and reattachment remain outside this source-level operation. Refusal preserves
accepted history and all physical owners.

`mixed_mode::motion::temperature` continues an accepted coupled trajectory
through the existing sealed held-indentation normal refresh and original pinned
junction-claim rebind. All three mechanical coordinates, velocities, clock,
step count, full native mobility and motion budgets remain fixed. The new
mixed-mode source and shear owner must match those exact authenticated
successors; refreshed stability, applicability and actual-area static capacity
are admitted under the shared evaluation budget. Signed parameter work includes
the separately reported normal-elastic, tangential-elastic and surface-energy
changes, with an independent total-storage balance. Pure-normal refresh work
cannot substitute for the energy of a sheared contact. No impulse, mechanical
step, dissipation, heat, thermal expansion or intervening thermal-path stability
is inferred, and failed continuation leaves accepted history unchanged.

`mixed_mode::motion::JkrMixedModeMotion` uses that original discrete gradient in
a joint normal/two-shear midpoint inertial solve with all nine entries of the
held native mobility. Analytic source tangents and one reusable prepared 3x3 LU
drive bounded Newton/backtracking; a positive symmetric local inertial tangent
is required. The original quadratic-path owner admits the complete accepted
kinematic interpolation and real static capacity under the same source-query
budget. Exact-source contact work, relative kinetic change and held external
work close independently of the solver residual. Original source, shear data,
mobility, numerical policy, position, velocity, time and step count remain sealed
in immutable continuation states. Failed source, solve, range, work or cancellation
checks publish no state. This conservative attached full-stick phase adds no slip,
snap release or thermal loss; timestep refinement remains necessary and neither
global nonlinear uniqueness nor finite-rotation trajectory accuracy is claimed.
Four G1/G3/G4 integration groups verify full-force equilibrium, convergence to an
independent original-force RK4 trajectory, normal/shear recoil, actual area and
energy, time reversal, tangent-frame covariance, chronology and atomic refusal.

## Fixed-volume planar capillary adhesion

`capillary_bridge::SourcePlanarCapillaryBridge` retains the original liquid and both ordered wetting source states at one frozen physical query. Its declared geometry is a symmetric, translationally invariant liquid bridge between parallel, identically wetting rigid plates, with fixed liquid volume and acute equilibrium angles. Exact circular Young–Laplace profiles supply surface areas, pressure, attractive force, and the derivative of the same Young–Dupré free energy. The explicit topology rule continues a connected profile to zero neck, then retains all liquid in two equal-volume caps; closing caps reform a bridge when they touch. This geometric rule is not a certified physical stability or dynamic pinch-off threshold.

Monotone-gap proposals integrate connected-branch work analytically and return its work-conjugate mean normal force, including event-crossing intervals. Nonnegative topology releases remain separate from mechanical work and are not automatically heat. Source, geometry, quasistatic, energy/work, or cancellation refusal leaves accepted state unchanged. The existing `PointNormalPort` carries equal/opposite endpoint resultants; event work remains with the accepted `BridgeStep`. Evaluations and proposals allocate no memory. Six original-source regression groups independently check geometry, volume, pressure/line force, energy derivatives, event work, scaling, source retention, and refusal. No finite-width end effects, three-dimensional breakup, unequal liquid partition, evaporation, cavitation, dynamic wetting, measured calibration, or full-workspace validation is claimed.

## Capillary mechanical load line

`SourcePlanarCapillaryBridge::refresh_at_query_point` supplies an explicit
source-preserving endpoint update on the accepted gap and attached/detached
branch. The same complete liquid and ordered-interface bundles refresh with
their original pinned claims, including direct or adhesion-derived wetting.
Volume, width and limits stay fixed; density changes refuse to conserve closed
liquid mass, and a new source requiring rupture or coalescence refuses instead
of resetting branch history. The immutable candidate exposes the exact
predecessor and signed surface-free-energy parameter work. This account is
separate from plate work and irreversible release: it is neither deposited heat
nor a complete thermal internal-energy/entropy balance. Only endpoint support
is checked; continuous thermal paths and contact-line relaxation need their
own physical owner. Focused source tests cover force and wetting changes,
both branches, claim retention, reversible parameter work, and mass, topology,
source, domain and cancellation refusal.

`capillary_bridge::load_line::PlanarBridgeLoadLine` borrows the original sourced bridge and the caller's complete projected held-force compliance. It solves `gap = free_gap + compliance * mean_force` with the original analytic connected-path force, including rupture and coalescence. `BridgeStep` now provides the exact derivative of that mean force with respect to the endpoint gap; it is distinct from the endpoint-force tangent and stays factored at short connected intervals. The solver allocates nothing and uses bounded damped Newton continuation from accepted geometry, with original source, rate, geometry and energy admission on every proposal. A caller-selected positive compatibility-slope margin refuses unresolved attractive branches for timestep refinement; this local solve does not certify global root uniqueness or trajectory accuracy.

No proposal publishes accepted history. Native mechanics must independently reevaluate actual endpoint motion and the complete work account. Four focused source tests extend the six original bridge groups: independent mean-force derivatives on each topology branch; 700 exact held-force two-body steps with conserved momentum and kinetic/surface/release energy through rupture; prescribed and compliant coalescence; and source, range, budget, unstable-slope and cancellation refusal/replay.

## Finite tangential apparatus and first slip/peel boundary

`normal_patch::adhesive::mixed_mode::loading::JkrShearSpringFixture` couples
the original conservative full-stick JKR owner to an explicit tangential spring
at fixed normal approach. Its actual stage load line, contact-plus-spring
potential, apparatus-relaxed radius curvature and stage tangent use the same
equilibrium. Each candidate obtains static capacity from the original resolved
shear law on its actual shrinking contact area and repulsive load; no junction
strength is inferred from work of adhesion or bulk material properties.

The immutable source-bound checkpoint follows reversible loading, unloading
and reversal, ending at the first gross-slip capacity or apparatus-radius
instability. It reports the admitted boundary, physical storage, prescribed
stage work and signed untraversed travel. Iteration and operating-range limits
are explicit; failed proposals leave the accepted checkpoint unchanged and
continuation allocates nothing. Root brackets localize a floating-point
boundary, not an interval certificate. Partial slip, post-event sliding,
dynamic landing and conversion of released storage to heat remain outside
this owner.

## Three-dimensional axisymmetric liquid-bridge equilibrium

`capillary_bridge::axisymmetric::SourceAxisymmetricCapillaryBridge` solves
the actual fixed-volume Young--Laplace meridian between parallel plates with
two original, possibly unequal acute Young angles. The original liquid and
wetting sources remain attached. A first-integral radius formula, bounded
angular quadrature and scalar gap solve produce the neck, circular contact
areas, liquid-gas area, pressure, force, energy and branch sensitivities.
The model admits one-neck nonpositive-pressure profiles on an explicit suction
interval, with caller-specified continuum, gravity, suction and work limits.
Runtime shape solves allocate nothing.

Admission additionally requires a conservative sufficient second-variation
bound for axisymmetric, first-order volume-preserving radial graph
perturbations with mobile Young contact lines and fixed plates. This is not
an exact fold or a full three-dimensional/nonlinear/dynamic stability claim;
lateral translations are neutral. Continued equilibria report their actual
converged gap and requested-gap residual. Surface-energy differences define
work-conjugate mean force on that actual gap increment. If subtracting two
large endpoint energies cannot resolve the mean force, bounded dyadic
quadrature instead integrates the same original force against its exact
branch height derivative. Normalized integrals retain finite-step force and
tangent accuracy without dividing nearby energy or force differences.
This fallback allocates nothing and uses the original quadrature panel ceiling;
ordinary resolved energy secants remain unchanged. Stored-energy roundoff is
reported separately from force-work error and never becomes heat or physical
dissipation. Geometrically unresolved increments still refuse. These numerical
estimates are not interval certificates.

This branch is quasistatic and has no finite-rate liquid or contact-line model.
Positive pressure, obtuse angles, pinning, evaporation, cavitation, dynamic
pinch-off and bridge topology changes are outside its scope. A solver or
stability refusal does not manufacture rupture, surface release or heat.

## Closed-mass capillary material continuation

`BridgeVolumeConstraint` supplies the same explicit closed-liquid choice to the
planar and axisymmetric original-source refresh paths. `FixedVolume` retains the
existing density-equality admission. `FixedMass` derives the new volume from the
original retained mass and refreshed density, to floating-point roundoff. The
same original liquid and ordered wetting claims remain selected; volume change
does not substitute a density, phase, equilibrium angle or topology. Planar
attached/detached history, invariant width and all physical limits remain active.

`SourceAxisymmetricCapillaryBridge::refresh_at_query_point` resolves the actual
Young--Laplace shape on the existing suction/stability branch at the predecessor's
requested gap. The original equilibrium budget and a parameter-work error estimate
including both quadrature and root-gap terms must admit the result. The immutable
candidate carries its exact predecessor, successor and signed surface free-energy
parameter work. Branch exit, unsupported source, unresolved work or cancellation
refuses without mutation. This is endpoint material continuation, not a transient
thermal solver: surface parameter work is distinct from deposited heat, bulk
pressure work, latent heat and a complete thermodynamic energy balance. No flow,
evaporation, phase change or branch jump is inferred. Focused tests cover mass and
volume response, both planar topologies, original 3-D sources, reverse parameter
work, branch/accuracy refusal and cancellation.

## Axisymmetric capillary work against actual mechanical compliance

`capillary_bridge::axisymmetric::load_line::AxisymmetricBridgeLoadLine`
couples the original sourced axisymmetric Young--Laplace bridge to a caller's
complete projected held-force compliance. It solves the mechanical load line
using the original work-conjugate energy-secant force and actual converged
profile gap. Source identity, admitted branch, stability, quadrature, root,
work and physical increment limits remain active on every proposal.

Independent force-error and compatibility-error estimates accompany bounded
cancellation-aware continuation. An unresolved physical gap/force integral or
nonpositive admitted compatibility slope refuses without changing accepted
state. Runtime continuation allocates nothing. `advance_actual` supplies the
same constitutive and accuracy checks for the receiving mechanics' final
staged-motion audit. Numerical estimates and a positive local slope do not
certify global uniqueness, interval accuracy or physical trajectory accuracy.
The liquid model remains quasistatic; no rupture, topology release, heat or
liquid inertia is inferred.

Focused G1/G3 regressions include tiny opening/closing increments, the original
force and half-tangent limits, conservative signed work, explicitly retained
surface-energy residuals, fine-gap mechanical load lines and the native modal
owner's prescribed-motion energy account. The receiving modal balance includes
the stored-energy residual separately; force accuracy is never contaminated by
dividing that residual by a tiny gap increment.

## Coupled sourced DMT adhesion and real-area junction shear

`normal_patch::dmt::coupled::DmtCoupledLoadLine` solves normal adhesion and
both tangential reactions against the complete reciprocal positive-definite
3-by-3 held-force compliance. The original sourced DMT potential supplies
normal work. An analytic integral of actual contact area along the same
straight normal path supplies the original source-bound static and kinetic
junction capacities. Attraction across a gap supplies no fictitious shear
area or pressure-derived Coulomb force.

Static Schur elimination and bounded sliding Newton continuation retain all
cross-axis compliance entries. Analytic derivatives, preallocated fixed-size
LU workspaces and a sufficient mechanical monotonicity screen support
allocation-free runtime trials. Source identity, physical range, work,
iteration, evaluation and cancellation gates apply before an accepted state
can be returned. Native receiving mechanics can audit the original law at
actual motion and reconcile occupancy with authenticated endpoint velocity.
A moving endpoint does not regain the larger static capacity merely because
the sample has zero net slip.

`DmtCoupledLoadLine::with_temperature_refresh` admits the original normal
owner's held-indentation successor at the exact accepted three-coordinate
position, with the canonical successor of the original selected shear claims.
The original full compliance, solve bounds and occupied static/kinetic branch
survive; changed coefficients rerun source and mechanical-stability admission.
Finite-gap attraction retains zero real shear area. Held-load equilibria,
stale positions, foreign source/shear tokens and cancellation cannot transfer
the state. Prescribed normal-potential parameter work remains an explicit
external account; the fixed-position source change produces no slip loss.
Focused temperature regressions retain contact/gap/separated states, original
claims under competing hot data, exact no-op identity and immutable retry.

This is a constant-junction-strength, straight-coordinate-path DMT model.
Work closure is not proof of physical trajectory accuracy or event-resolved
stopping. Mixed-mode JKR peeling, partial-slip elastic storage, evolving frames,
plasticity, wear, heat destination and bond healing remain outside this owner.

## Event-resolved collinear adhesive sliding

`normal_patch::dmt::events::DmtSlipEvents` resolves junction stopping, static
support, breakaway and geometric contact entry/exit for a finite relative mass
under held tangential force and linearly prescribed normal approach. The
original DMT endpoint areas anchor piecewise affine source-backed static and
kinetic capacities, retaining the original frozen-source threshold exactly.

Analytical event roots and polynomial segment integrals expose signed friction
impulse, its first time moment, total absolute slip, frictional loss, external
work and original prescribed normal work. A zero-net-displacement reversal
retains its positive slip and dissipation. Only an analytically located stop
publishes zero velocity. Fixed-size storage, explicit event/time/physical
budgets, interior extrema checks, work/impulse gates and cancellation preserve
transactional replay without runtime allocation.

This lane assumes a fixed tangent direction and prescribed normal trajectory.
It does not infer arbitrary vector stopping, normal inertia, mixed-mode peeling,
shear elasticity, evolving sources or a heat destination. Floating-point event
gates do not provide interval certificates for nearly multiple roots. Nine
focused original-source tests cover actual stopping, reversal, breakaway,
entry/exit, partition invariance, two-body reconstruction and atomic refusals.

## Mixed-mode pull-off through finite loading apparatus

`normal_patch::adhesive::mixed_mode::pull_off::JkrPullOffFixture` binds the
original conservative full-stick JKR and sourced junction-shear owners to
finite normal and tangential apparatus springs. A normal stage withdraws under
a fixed two-component shear stage. Actual tip motion, shrinking contact area,
both spring energies and the full symmetric stage stiffness follow the same
original potential. A strictly monotone scalar fold ratio and the independently
sourced gross-slip threshold select the first admitted boundary.

Separation publishes an irreversible detached successor only when its relaxed
geometry is noninterpenetrating and the released energy is nonnegative. The
successor retains cumulative released-energy transfer, emitted once for a
separate fast-transient owner. Gross slip and unsupported folds retain the
actual boundary storage and untraversed stage motion. Detached states do not
spontaneously rebond. Explicit source/range/work budgets and cancellation keep
trials atomic and runtime continuation allocation-free.

This is a quasistatic failure handoff under constant mode-independent adhesion
energy. It does not resolve inertial snap trajectories, post-slip JKR behavior,
partial slip or empirical mixed-mode toughness.
Six focused original-source tests recover the pure-normal finite-spring limit,
check complete energy gradients/stiffness and independent normal-work
quadrature, retain release across subdivision, and cover source/refusal/retry.

`JkrPullOffFixture::refresh_at_held_stages` now continues its actual accepted
mixed-mode state under independently prescribed original bulk and interface
temperatures. Original pinned claims, geometry, apparatus stiffnesses, stage
coordinates and bounds remain fixed; the successor recomputes contact area,
tip motion, spring storage and static shear capacity consistently. Its signed
parameter work is the complete contact-plus-spring potential change. Held
external stages perform no mechanical work, and no caloric heat is inferred.
Lost attachment or newly exceeded slip capacity refuses; detached history and
cumulative release remain detached and unchanged. No-op queries retain the
exact fixture and response. Four G1/G3/G4 regressions cover independent source
temperatures and spring work, thermal-cycle recovery, detached release retention,
and atomic source/domain/stability/cancellation refusals. This is endpoint
continuation; an intervening thermal path, thermal expansion and snap dynamics
remain outside the model.

`JkrPullOffFixture::advance_tangential_stage` now follows a complete straight
vector shear-stage segment while holding the actual accepted normal stage.
Original sources and apparatus stiffnesses stay fixed; contact area, normal
tip motion and both spring stores follow the same coupled equilibrium. Actual
actuator work is the total potential change, with no normal-stage work or new
release. A single connected stable branch is established from the strictly
log-concave relation between squared shear-stage magnitude and contact radius.
Endpoint slip/fold screens and a conservative interior minimum-magnitude check
also reject reversals that would exceed the radius cap between valid endpoints.
One original evaluation budget covers the old state, the single successor
construction, the interior check and the new equilibrium. Exact no-ops reuse
the fixture; detached motion preserves cumulative release and never reattaches.
Five focused regressions cover independent force-work quadrature, reversal and
rotation, an interior radius violation, first slip/fold and atomic refusals,
and detached history. This owner refuses an inadmissible whole segment; it does
not manufacture post-slip or post-fold motion.

`advance_tangential_stage_until_event` now locates the first sourced gross-slip
or apparatus-radius boundary on that same vector loading segment. Analytic
normal-spring elimination and bounded scalar radius roots avoid rebuilding a
fixture at every probe. A stable quadratic chooses the outward intersection
after any initial unloading/reversal. The result retains the canonical last
admitted response, a numerical critical-radius bracket, actual reversible
actuator work and unused vector travel. A relative 128-epsilon stage guard
keeps the response on the supported side of the numerical boundary; it does
not regularize friction or claim exact radius accuracy at a fold. One original
work budget covers all queries and the single successor. Physical event kinds
remain distinct from source/applicability errors. Boundary storage and prior
cumulative release stay owned; no post-slip motion, snap, new release or heat
destination is inferred. Four focused tests compare against the independent
normal-withdrawal boundary, check reaction-work quadrature, vector reversal and
subdivision, initial/detached history, and atomic domain/budget/cancel refusal.

`withdraw_and_shear_until_event` advances the normal and both tangential stages
SIMULTANEOUSLY on one straight path. Attached paths require nonincreasing normal
stage and nondecreasing shear-stage magnitude from the start; a nonmonotone
combined path refuses rather than trusting its endpoints. Eliminating both tips
makes the original Griffith residual a quadratic in path fraction at each
radius. On its tensile domain that residual is strictly convex in radius and
nondecreasing along the declared loading direction. The retained radius thus
decreases to a unique fold, while the original static-capacity ratio increases.
Bounded scalar radius roots locate the first slip/fold with no source query or
fixture reconstruction inside the search. Original radius/applicability screens,
decreasing indentation and convex nominal-strain bounds admit the entire prefix.

The `JkrCombinedStageTransition` carries the canonical source/response pair,
critical-radius bracket, event fraction and all THREE untraversed stage
increments. Its work is the change in complete contact-plus-apparatus potential,
including `N dD_n` as well as both shear-stage contributions. Numerical retreat
from the event uses a 128-epsilon stage-coordinate allowance; held coordinates
remain bit-exact. All queries and the single successor share the original work
budget. Detached paths keep their cumulative release and never rebond; attached
event handoffs retain storage without inventing slip, snap dynamics or heat.

`advance_combined_stages` also admits the reverse attached path: nondecreasing
normal stage and shear magnitude that never increases along the complete
straight segment. Shear direction may turn; its endpoint dot-product condition
rules out a hidden interior minimum, so merely smaller endpoint magnitude is
insufficient. The owner constructs the original-source endpoint, then applies
the same first-boundary radius solve to the segment traversed backwards. The
old state, successor construction and whole-path proof share one original
evaluation budget. Outward requests retain the existing first-slip/fold result;
reverse requests preserve attachment and cumulative release, return signed
reversible actuator work, and still refuse excess contact radius, source-domain
violations or an unresolved branch. No new release, heat, healing, rebonding or
postfailure law is introduced. Detached motion retains its existing history
and nonoverlap rule. Combined paths with competing normal/shear trends or an
interior shear reversal remain outside this owner's monotone proof.

Four native G1/G3/G4 regressions check independent normal-withdrawal boundaries,
three-component reaction-work quadrature, subdivision and tangent rotation,
single-axis recovery, initial/zero-capacity limits, detached history, and atomic
nonmonotone/source/budget/cancellation refusal. Four additional regressions
exercise complete noncollinear loading/unloading cycles, independent three-stage
unloading-work quadrature, subdivision, tangent-frame covariance, original
single-axis limits, detached release, and shared-budget/refusal behavior. Both
first-boundary cases also reverse their retained attached handoff without
creating a failure event or losing stored energy.

## Dynamic wetting, contact-line pinning and mechanical adhesion

`capillary_bridge::contact_line::SourceContactLineBridge` evolves the actual
wetted footprint of the original symmetric planar, fixed-volume bridge. The
original ordered liquid/substrate sources supply surface tension, equilibrium
wetting, line friction and separate advancing/receding thresholds. A bounded
low-speed line law admits pinned, advancing and receding states; bulk liquid
viscosity is not substituted for the independently sourced line coefficient.

The same circular geometry and surface energy supply normal force, footprint
force and their analytic derivatives. A symmetric discrete gradient transfers
work between gap motion, surface storage and separately reported viscous-line
and pinning losses. Bounded quadrature avoids cancellation from subtracting
nearly equal energies. Geometry and quadrature estimates enter both force and
energy admission. Immutable source-bound states, fixed-size storage and explicit
geometry/iteration/evaluation limits preserve allocation-free atomic trials.

`contact_line::load_line::ContactLineBridgeLoadLine` couples this history to
finite mechanical compliance. Every probe advances the same old state over the
same physical timestep; nonlinear iteration cannot add physical relaxation.
The original implicit force derivative, compatibility slope, propagated force
uncertainty and actual-motion replay remain part of mechanical admission.

Six focused original-source tests cover equilibrium reduction, independently
integrated geometry, relaxation, pinning/depinning, analytic tangents and
second-order refinement against an independent physical ODE. This is a
two-dimensional connected bridge with frozen coefficients and a bounded
near-equilibrium contact-line law. Bulk-flow dissipation, liquid inertia,
asymmetric wetting, evaporation and resolved pinch-off remain outside it.
Numerical uncertainty estimates are not interval certificates, and loss of
admitted geometry does not manufacture rupture or a heat destination.

## Elastic loading, resolved junction events and actual dashpot loss

`normal_patch::dmt::elastic_events::DmtElasticSlipEvents` binds the original
DMT area and sourced static/kinetic junction strengths to finite relative mass,
an actual tangential loading spring and a fixed-reference dashpot. Normal
indentation is held; the spring stage may move linearly during each call.
Actual spring load selects static support and release. The loading apparatus
does not substitute for an unmeasured adhesive shear spring.

Phase-limited analytic oscillator cells and monotone velocity brackets resolve
stops and restarts in all damping regimes. Interior force/velocity extrema,
source identity, physical ranges, event/root/phase budgets and cancellation
remain active. Runtime stepping allocates nothing. Junction and total reaction
impulses and their first time moments permit actual receiving-body propagation.

Spring storage, positive direct integration of dashpot loss, junction loss,
applied-load work and moving-stage work remain distinct. Numerical work
uncertainty includes conservative propagation and static segments and must fit
inside energy admission; it is neither physical dissipation nor an interval
certificate. Seven original-source tests cover independent oscillator and
dashpot references, threshold release, reversal loss, multi-period partition
consistency and atomic refusal/retry. Arbitrary elastic networks, evolving
normal area, two-dimensional slip and thermal deposition remain outside this
scalar event owner.

## Independently sourced wetting on unlike surfaces

`capillary_bridge::asymmetric_contact_line::SourceAsymmetricContactLineBridge`
evolves two independent physical footprints over the original fixed liquid
volume. Each ordered substrate retains its own equilibrium wetting source,
line friction and advancing/receding thresholds. Circular segment geometry
supplies both plate resultants, surface energy, gradients and full geometric
Hessian without manufacturing a symmetric material bundle.

A symmetric gap/footprint-block discrete gradient and a vector-field integral
retain reciprocal plate exchange and reduce to the original symmetric law.
The two-variable active-set solve permits one plate to remain pinned while the
other moves. Each plate's viscous and pinning losses stay separate. Root,
quadrature and surface-energy arithmetic uncertainty enter force/work gates;
numerical probes never advance history more than once.

The original symmetric and asymmetric sources share one sealed, statically
dispatched `DynamicContactLineLoadLine`. Existing symmetric constructors and
result types remain available through aliases. Seven original-source tests
cover independent volume/force/energy references, source asymmetry, every
active set, plate exchange, symmetric reduction, ODE refinement and atomic
refusals. Both models retain connected two-dimensional, acute-angle, frozen
source applicability; they do not resolve bulk liquid flow or pinch-off.

## Dynamic circular contact lines on actual axisymmetric liquid bridges

`axisymmetric::contact_line::SourceAxisymmetricContactLineBridge` retains the original liquid and both ordered wetting sources while evolving a genuine circular footprint. This initial branch requires equal Young angle, line friction and advancing/receding thresholds on the two surfaces. The original Young--Laplace first integral and quadrature supply fixed-volume shape, pressure and surface area; no toroidal or planar substitute is used.

Inverse gap/radius geometry has analytic first variations and a reciprocal Hessian. A symmetric discrete gradient and actual circular-perimeter resistance exchange normal work with surface storage, viscous line loss and pinning loss. Canonical physical coordinates retain separate geometric residuals, and shape/force/work estimates must fit explicit numerical budgets. Bounded local solves and actual-source mechanical continuation share the existing dynamic load-line owner.

Six focused test groups cover original Young-equilibrium reduction, independent radial-graph shape integration and first variations, physical perimeter losses and eventual pinning, analytic implicit tangent, second-order refinement against independent shooting/RK4, source/domain restrictions and atomic refusal. Liquid motion remains quasistatic and line-friction dominated; unequal circular footprints, bulk-flow inertia/dissipation, topology changes and full 3-D stability remain outside this branch.


## Independently moving circular wetting lines on unlike surfaces

`capillary_bridge::axisymmetric::asymmetric_contact_line` retains the original
three-dimensional fixed-volume Young--Laplace bridge and both ordered wetting
sources. The two circular footprints may have different Young angles, line
frictions, pinning thresholds and surface histories. The original equilibrium
owner requires a common medium, third body and surrounding environment while
retaining each surface's independent history in its source identity.

A three-coordinate inverse solve recovers gap and both physical radii through
the original first-integral meridian quadratures. Analytic first variations and
the full reciprocal Hessian feed one average-vector-field work quadrature.
A coupled active-set solve admits one pinned footprint while the other moves,
and retains the actual per-line circumference: viscous loss is
`2*pi*zeta_i*mean(radius_i)*delta_radius_i^2/dt`. Advancing/receding pinning work,
normal mechanical work and signed surface storage are separate accounts. The
implicit normal tangent includes both footprint responses. All hot-path arrays
are fixed-size; geometry, quadrature, iteration and backtrack work are bounded.

Accepted physical coordinates retain numerical shape discrepancies separately,
so inverse residuals do not accumulate as gap or footprint drift. Force and work
uncertainty estimates include quadrature, inverse geometry and local implicit
residuals. These estimates are not interval certificates. Cancellation or any
source/domain/work/accuracy refusal leaves the immutable accepted state intact.
The shared dynamic-contact-line load-line seam exposes the same source to native
mechanics without a substitute surface law.

Admission remains quasistatic, line-friction dominated, connected, acute-angle,
nonpositive-pressure and interior-neck, with explicit gravity and low-speed
screens and a conservative fixed-footprint axisymmetric stability criterion.
Bulk-flow loss/inertia, positive-pressure topology branches, evaporation,
pinch-off and full three-dimensional stability are outside this owner. G1/G3
checks compare both halves against independent radial-graph integration and
recover second-order time refinement against independent two-line motion;
G0/G4 checks retain source/history, budgets, cancellation and identical retry.

`SourceAsymmetricCircularContactLineBridge::refresh_at_query_point` continues
the same selected liquid and both ordered wetting claims at a new material
endpoint. The original bounded inverse Young--Laplace solve retains the exact
accepted gap and both actual circular radii, including nonequilibrium footprints.
Refreshed equilibrium angles and line resistances affect subsequent physical
motion; they do not reset contact lines or manufacture elapsed time or line loss.
Fixed mass admits the sourced density/volume change; fixed volume still refuses
a density change. Original shape, coordinate and arithmetic estimates must fit
the original energy gate before an immutable candidate is returned.

The candidate binds its complete predecessor and reports signed surface
parameter work separately from mechanical work, contact-line dissipation and
heat. It is an endpoint source transfer with frozen coefficients within each
later increment, not a thermal transient, evaporation model or bulk caloric
balance. Focused regressions exercise actual thermal unpinning, independent
surface-area work, fixed-mass expansion, reverse transfer and atomic refusal.

## Exact source-owned elastic Hertz path averages

`normal_patch::source::SourcePointContact::elastic_path_average` supplies the
mean normal force, its final-indentation derivative and signed reversible work
for an affine indentation path. The coefficient comes from the original
material-bound finite-patch evaluator, including actual elliptic geometry.
Scaled positive polynomials avoid cancellation between nearly equal endpoint
potentials and require constant work and no allocation per evaluation.

Both endpoints, the actual affine rate and duration retain the original source
limits. First contact, unloading to zero and equal-depth tangents are explicit;
Hunt--Crossley models refuse instead of losing their dissipative port. Three
physical test groups compare original source energies, independent derivative
probes, subdivision, reversal, one-ulp travel and applicability refusals. Native
mobility, evolving geometry and time integration remain the mechanical owner's
responsibility. This operator supplies elastic work, not a normal-impact law.

## Original-source Archard wear on each ordered surface

`interface_binding::wear::SourceArchardWear` retains dimensionless Archard
coefficients from the same original ordered dry interface and positive
pressure-valued indentation hardness from each original bulk material. Complete
property keys, declared hardness test context, exact selected claims, quantity
schemas, material roles and source authority remain with their existing owners.
Only declared friction coordinates and each named bulk-temperature coordinate
may evolve; other admitted external conditions stay fixed on every refresh.

Given actual unsigned travel, compressive load and original solid caloric
endpoints, `advance_candidate` refreshes pinned endpoint coefficients/hardness
and calls native `ArchardLaw` for both volumes, `delta_V_i = k_i*N*delta_s/H_i`,
without mutating accepted state. Endpoint k/H with held N is a time
discretization requiring refinement under changing conditions. This supplies
cumulative removed-volume diagnostics, not surface recession, debris/mass
transport, energy partition or hardness-scale conversion. Native coupled
regressions exercise curved travel, reversed sliding, zero wear, individual
thermal hardness, fixed-condition/source refusal and complete late rollback.

## Source-bound circular junction spin resistance

`SourceAdhesiveShear::{sliding_patch_jkr,sliding_patch_dmt,sliding_patch_maugis}`
bind the original static/kinetic junction strengths to the actual circular
solid-contact disk. `SourceAdhesiveSlidingPatch` borrows both original normal
and shear owners, preserving their complete source claims, selected state and
receipts without per-query allocation. Its kinetic leaf returns coupled
translation/spin effort and unallocated mechanical loss; its static leaf
supplies the support of the full force/moment capacity set.

JKR attached area retains torsional resistance under tensile resultant load.
DMT attraction across a finite gap contributes no solid spin friction, and a
Maugis cohesive annulus is excluded from the radius and area. Source mismatch
and inconsistent circular geometry refuse. Four source-backed regression
groups in `tests/adhesive_shear/spinning.rs` exercise these distinctions,
detachment, both strengths and original owner identity. These adapters do
not replace normal branch history, solve spin-induced peeling or claim new
source authority.

## Thermal junction strengths on frozen adhesive normal geometry

`SourceAdhesiveSlidingPatch::at_temperature` produces an immutable
`spinning::temperature::SourceThermalAdhesivePatch` from the original ordered
card and pinned static/kinetic shear claims. Only one admitted absolute face
temperature changes; all other coordinates and quantity conventions remain
fixed. The original uniform-disk law uses those actual strengths and the
original solid radius, including zero or tensile net normal load. Detached
zero-area states refuse this solid thermal-face entry.

The original normal source, its temperature, elasticity, adhesion energy and
geometry stay unchanged. This explicitly held-normal split does not supply
normal thermal feedback or peeling. The surrounding owner must accept face
temperature, native recoil, source receipts and combined sliding/spin heat
together. Five source regression groups in `tests/adhesive_shear/temperature.rs`
cover analytic spin power, pinned claims, fixed pressure, typed temperatures,
source-domain and strength-order refusal, detachment and unchanged originals.

## Original-source Hertz--Mindlin surface observations

`SourceMindlinContact::surface_response` and
`SourceHertzMindlinContact::surface_response` expose native radial pressure,
signed endpoint shear traction and relative elastic surface displacement from
the original source-bound checkpoint. Each adapter requires the original normal
and friction identities before forwarding, without a material refresh or
constitutive advance. The native scalar decoupled-model limits and exterior
elastic displacement remain explicit. Changing-load observations use the
current sourced patch; separation has zero fields and recontact begins without
released shear memory.

Three source integration groups check original Hertz/material/Coulomb
propagation, loading/open/recontact fields and identity, and foreign-source or
invalid-radius refusal without mutation. All 22 source Mindlin tests pass.

## Temperature-driven normal adhesion and junction continuation

`normal_patch::adhesive::temperature` refreshes the original ordered bulk
elastic states and interface claims at three explicit positive temperatures.
Every selected claim, held coordinate and quantity convention is retained;
each bulk uses its own temperature. Original card hashes are required even for
an unchanged query. `SourceJkrSphereContact` rebuilds the same radius, attraction
range and applicability envelope and reevaluates its actual stable equilibrium.
Held-indentation transfer preserves the original attached/detached branch token;
loss of equilibrium refuses rather than silently detaching or inventing heat.
Held-load equilibrium separately reports the actuator's F times delta(delta).
Actual normal-potential change minus that mechanical work is signed parameter
work. This endpoint split is not an entropy calculation, thermal expansion,
path-stability proof or autonomous caloric feedback.

The same source/result owner refreshes `SourceDmtSphereContact` and
`SourceMaugisSphereContact` without switching approximations. DMT retains its
original attraction range and actual contact/gap/separated regime at held
indentation; a finite attractive gap still has zero solid area. Its held-load
entry remains on the stable contacting branch and reruns pull-off and low-Tabor
admission. Maugis transfers the original immutable contact, noncontact or
detached equilibrium token, reevaluates that same phase and retains its absolute
elastic-plus-surface potential. Loss of a phase refuses; a no-op retains the
exact original token and energy. Held-load Maugis refresh uses its original
stable contact equilibrium and separately reports actuator work. Neither law
silently creates shear area from an attractive annulus or assigns parameter
work to heat.

`SourceAdhesiveShear::{rebind_jkr_temperature,rebind_dmt_temperature,
rebind_maugis_temperature}` continue the same selected junction-strength claims
on their immutable normal successor. The subsequent sliding/spinning patch
uses the successor's actual solid radius and area; the Maugis equilibrium entry
also verifies its original model token and supplies exact zero area for its
noncontact phases. The earlier frozen-normal strength-only API remains a
separate split. Nine source groups in `tests/adhesive_temperature.rs` and its
finite-range module cover independent dimensional JKR/DMT force/area/potential,
Maugis finite-zone equations and deformed-gap energy, unequal temperatures,
surface-potential parameter work, actuator work, original shear claims, zero
annular shear, claim pinning, source expiry, exact no-op receipts, branch loss,
foreign tokens, card roles and applicability.
Native continuation and its complete storage accounting are exercised in
`fs-mbd/tests/adhesive_thermal_normal.rs`.

## Original-source local sliding and Archard fretting wear

`SourceMindlinContact::advance_with_surface_sliding` applies the same original
normal/interface identity, frozen-temperature and source-envelope admission as
the existing contact step, then performs its native solve once. The private
observer exposes local irreversible sliding and work and the accepted integral
`I = integral p*abs(delta_s) dA`; consuming it returns the complete original
source-bound tangential candidate.

`mindlin::fretting::SourceMindlinWear` retains selected dimensionless Archard
coefficients from that same ordered interface and positive pressure-valued
indentation hardness from each original bulk card. Complete card identities,
frozen physical queries and axis conventions, exact selected claims and property
test contexts remain pinned. Construction resolves roles once; each step uses
the accepted pressure-weighted sliding integral directly in native Archard
`delta_V_i=k_i*I/H_i`, without a radial integration loop or a second contact solve.

The candidate contains retained contact memory and both cumulative wear volumes
together. Elastic storage and the original dissipative work are unchanged;
wear is a small-removal volume diagnostic without inferred geometry, mass/debris
transport or a separate energy sink. The admitted contact has fixed normal
load, frozen material state and one scalar direction; wear-induced profile
evolution and varying-condition fretting retain their own owners.

Four source groups verify small reversal-cycle wear against native analytical
work with a sticking center and less than 1% of the macroscopic-travel estimate,
the established gross-sliding and explicit frictionless Archard limits with
unequal A/B k/H, actual compliant unloading from zero offered displacement, and
original-source/role/query refusal plus second-surface overflow and late
cancellation without partial state. All 26 source Mindlin integration tests pass.

## Original-source fretting during changing normal load

`SourceHertzMindlinContact::advance_coupled_path_with_sliding` shares original
source admission and final binding with `advance_coupled_path`. The native
normal/shear history is solved once; the opaque receipt preserves that exact
candidate and its integrated pressure-weighted irreversible sliding. Positive
constant mu uses original native dissipation divided by mu. At zero mu the
original normal source supplies its exact nonlinear Hertz mean force, multiplied
by actual solved shear travel. Endpoint-load arithmetic cannot replace this
integral during first contact, unloading or separation. Source identity, normal
rate/duration/pressure limits, authority and uncertainty remain with the original
owner, and normal potential work stays distinct from shear heat.

`mindlin::fretting::loading::SourceHertzMindlinWear` admits an existing original
`SourceMindlinWear` material binding for simultaneous Hertz loading and scalar
shear. It retains both ordered k/H claims, queries and selected property contexts.
Temperature and coefficients remain fixed; changing-load admission refuses
pressure-, footprint- or rate-dependent material queries. The shared native
Archard leaf applies `delta_V_i=k_i*I/H_i` to both cumulative inventories without
a second constitutive solve, source refresh or local pressure mesh. Contact
history, normal work, shear storage/heat and both wear results return together.

Unloading can increase wear at zero imposed tangential travel, and lift-off may
finish a finite wear increment despite zero final load. Fully open motion adds
no wear; recontact begins without abandoned shear memory and retains the declared
wear inventories. These are small-removal volume diagnostics within the scalar,
isothermal Hertz--Mindlin approximation, without wear-induced geometry, mass or
debris transport, coefficient evolution, or an invented extra energy sink.

Eight new G1/G3/G4 source groups verify exact native-path preservation, original
nonlinear pressure means, fixed-load reduction, compliant recoil, unload/lift-off
fretting, two independent A/B inventories, source/rate refusal, second-surface
overflow and last-poll cancellation with complete rollback and identical retry.

## Source wear inventories on an already resolved native trajectory

`SourceHertzMindlinWear::advance_volume_candidates` exposes the existing ordered
Archard accumulation without another contact solve or history transfer. It
requires the original accepted contact and selected k/H identities and a
mechanical owner's admitted pressure-weighted local-sliding integral. It returns
both volume candidates together; the mechanical owner must accept them with
the same complete contact/body candidate. This is a volume-only operation and
does not certify caller-supplied motion, alter native work or add a heat sink.
The native Hertz--Mindlin consumer exercises actual changing-normal recoil,
external drive, frictionless Hertz averaging, selected-role refusal and late
second-surface overflow without partial publication.

## Exact temperature continuation of retained Mindlin history

`SourceMindlinContact::continue_at_temperature` transfers an original accepted
history to a contact re-resolved at independent bulk-A, bulk-B and interface
temperatures. Original full cards, ordered roles, selected property requirements
and claim identities, model, geometry, operating envelope, normal load/footprint,
axis schemas and every non-T coordinate must remain unchanged. The complete
native law, including both G/nu pairs, mu and history capacity, must be identical.

For each changed temperature interval, the selected properties must be scalar
`ConstantWithinValidity` claims with no response axes. Both admitted endpoints
then lie in the same original convex validity box, proving constancy throughout
the interval. Matching samples at the endpoints of a temperature-dependent
curve or surface do not establish this invariant and refuse. Changing
constitutive coefficients retains the need for a thermoelastic/plastic owner.

The continuation retains the complete analytic spring history and replaces
only its source identities. It performs no mechanical solve, normal update,
storage correction or heat deposition; refusal/cancellation preserves both
source bindings and the accepted checkpoint. Four G1/G3/G4 groups exercise
independent temperatures, loaded/reversal histories, exact unchanged-T behavior,
equal-endpoint nonconstant mu(T) and E(T), original-card/claim/domain/schema
refusals and cancellation with identical retry. This exact invariant-parameter
transfer enables same-transaction finite heat without silently resetting memory.

## Finite-stiffness Maugis loading and adhesive snap history

`normal_patch::maugis::fixture::MaugisSpringFixture` connects the original
Maugis--Dugdale sphere owner to an explicitly supplied linear loading spring.
It solves `F(delta)=K(D-delta)` on the stable contacting or deformed noncontact
branch; the finite-stiffness fold follows `K+F'(delta)=0`, rather than either
ideal-control pull-off threshold. The same original source identities, work of
adhesion, finite interaction range, elastic properties and applicability bounds
remain attached. The attractive disk retains zero solid junction-shear area.

Construction prepares the contact fold, any stable noncontact interval, and
the snap-in/snap-off states. Scalar solves are bounded to 128 iterations and
allocate nothing. Shared radius-to-energy evaluation avoids a second branch
inversion. Indistinguishable branch limits, unresolved equilibrium, invalid
source domains and snap landings beyond the original envelope refuse.

The force-equilibrium residual remains unmodified. Its exposed arithmetic
admission allowance includes the original indentation operands before their
subtraction, amplified by the loading stiffness; a small final indentation does
not imply small roundoff in its elastic and adhesive components. This allowance
is not a certified physical error bound. Connected states refuse when it reaches
the original load scale `max(pi*W*R, abs(F))`, instead of admitting an unresolved
spring through an arbitrarily large allowance.

An explicit initial phase selects metastable history. Monotone proposals
localize jumps at fixed stage, retain actual spring storage, and expose the
decrease of total spring/contact potential as a separate release. Continuous
stage work uses the original force-work quadrature plus the spring-energy
increment; the noncontact stage integral is analytic. An independent total
energy gate precedes publication of the immutable successor token. Rejected
steps leave accepted history unchanged; zero-length or already detached steps
cannot release the same event again. Folds and junctions withhold smooth stage
tangents. The stage port and tip port have different conjugate coordinates.

The focused `adhesive_maugis_fixture` regressions cover original-law recovery,
spring equilibrium/storage, force and energy derivatives, compliant pull-off
and both control limits, deformed noncontact geometry and zero-area continuity,
complete loading/unloading energy, source/stiffness mismatch and budget refusal.
This is massless axisymmetric quasistatic loading, with numerical work-error
estimates rather than interval certificates. Inertial snap trajectories,
nonaxisymmetric stability, frictional peeling, heat partition, evolving material
conditions and experimental adhesive calibration remain outside this owner.

## Attached Maugis forces in native mechanical evolution

`normal_patch::maugis::mechanical::MaugisAttachedPotential` explicitly selects
the original stable contacting branch and its detached-reference absolute
elastic/surface energy. `NormalLawSource::MaugisAttached` preserves its source
identity, negative indentation, tensile force, real contact area and original
applicability envelope. It does not automatically select a phase or load the
quasistatic fixture. A branch endpoint retains energy/force but withholds a
smooth tangent; an approach outside the branch refuses.

An explicit `with_noncontact_continuation` policy extends this potential through
the continuous zero-solid-area junction when the original Maugis model has a
stable deformed noncontact disk. The policy is retained in the potential and
exposed by `noncontact_continuation`; the default contacting-only policy stays
unchanged. The original disk equations supply attractive force, positive gap
and absolute elastic/surface potential with exactly zero solid friction area.
Disk path work is evaluated analytically in its radius coordinate, with a
cancellation-stable mean effort and no quadrature evaluations. A crossing path
splits at the original zero-area junction and integrates only its contacting
part. Force and original energy remain continuous while bodies make or lose
solid contact. The terminal noncontact fold still refuses; this policy does
not prescribe a discontinuous jump to the detached phase.

The mechanical path integrates the original force using the existing bounded
adaptive Simpson owner. Symmetric physical-indentation samples subtract the
central force before integration, so a short path retains a resolved mean
effort without dividing nearly equal endpoint energies. Each quadrature sample
uses at most two bounded original kernel inversions; evaluation is allocation
free. A separate gate compares integrated work with the original analytic
endpoint potentials before returning the mean. Work-error estimates remain
numerical estimates, not interval certificates.

The original `path_end_derivative` supplies the endpoint derivative of that same
mean force. It integrates the analytic original radius-coordinate force and
approach slopes as factored triangular moments. The coordinate interval cancels
before division, preserving tiny motions and unequal paths ending at a fold
without force subtraction or displaced source probes. Successive five-point
Gaussian refinements use the original work budget: the absolute derivative
tolerance is its absolute work tolerance divided by the squared indentation
scale; relative tolerance and evaluation limit are retained. Each quadrature
sample is one explicit original kernel evaluation, with no inverse solve or
allocation. This remains bounded quadrature, not an interval certificate.
The disk derivative is closed form, and crossing paths retain both original
branches at the zero-area junction. A coincident terminal fold refuses a finite
derivative. Focused tests compare independent original work identities, reversed
paths, tiny motion, negative disk stiffness, and budget/domain refusals.

This connects the original source to `fs-couple::BoundNormalStorage` and its
native `fs-phs` stepping. Local elastic contact remains quasistatic while the
caller-owned bodies carry inertia. Fold crossing, snap-induced elastic waves,
interfacial kinetic energy, damping and thermal partition need additional
physical owners. No release is converted to an impulse or heat.

### Prescribed source temperatures on attached Maugis mechanics

`MaugisAttachedPotential::with_held_indentation_refresh` consumes the original
sealed held-indentation `SourceMaugisThermalRefresh` at actual accepted mechanical
geometry. Original identity, canonical predecessor, physical phase, radius,
interaction range and envelope must agree. Work/energy budgets remain fixed.
A selected noncontact continuation is rebuilt from the successor's original
finite-zone equations, including its changed junction and fold. Loss of that
selected branch refuses; the policy never silently becomes contacting-only.

A no-op retains the exact original potential and equilibrium. For changed
sources, the receipt retains its resolved radius while native geometry remains
fixed. The successor is reevaluated at that geometry, and its actual potential
change must agree with the original signed parameter work under the existing
contact-sized energy budget. This allows only the original representation
roundoff, not a shifted physical coordinate or an inferred phase jump.
The result is an immutable candidate; the explicit temperature driver owns
its signed parameter supply, without an inferred impulse, loss or caloric heat.

The `adhesive_maugis_temperature` tests cover changed bulk/interface sources,
continued contact work, exact no-op, negative-stiffness noncontact attraction
with zero solid shear area, lost noncontact-policy support, and stale, foreign,
replayed, detached or held-load refresh refusal.

### Finite-inertia JKR motion with elastic and viscous support

`normal_patch::adhesive::motion::JkrNormalMotion` advances the original
quasistatic JKR branches with a fixed relative mass and held applied force.
`new_with_support` supplies an undamped linear spring;
`new_with_damped_support` also admits a nonnegative viscous coefficient.
These are external mechanical support laws, not a modified adhesive surface
law or a calibrated viscoelastic material model. Their coefficients and anchor
are frozen and bound into the sealed continuation identity.

The spring path mean and dashpot midpoint force participate in the same scalar
discrete-gradient equation as the original contact path mean. Smooth support
loss is `D = c * h * v_mid^2 >= 0`; spring work remains reversible storage,
and adhesive snaps release only the original branch storage. The finite-time
account closes kinetic, contact and spring energy changes plus viscous loss
and snap release against applied work. Reaction impulses and first time
moments retain distinct contact, elastic and viscous channels. Native adapters
can independently reconstruct those channels on their original bodies.

The original touch/fold thresholds still split the motion and preserve event
velocity. Event duration includes viscous work, while arrival direction uses
the actual endpoint velocity. The supported conservative barrier cannot be
crossed by crediting negative partial drag work. Damping timescale refinement
avoids the pure-dashpot midpoint velocity sign-flip artifact; it consumes the
original trial allowance. True endpoint and trajectory damping/combined
support force bounds remain separate from the midpoint impulse force.
Zero damping retains the elastic path and zero support retains exact flight.

`advance_with_dissipation_trace` optionally retains an immutable
`JkrNormalMotionTrace`: its privately held original step and positive-loss
segments expose original offsets, duration, midpoint velocity, average power
and work. Fallible storage is bounded by the existing trial limit. Ordinary
`advance` retains no segment allocation, and `JkrNormalMotionStep` remains
copyable. Receiving heat code consumes this sealed trace rather than mutable
public work observations.

The midpoint loss is a time-discrete passive quadrature, not the exact
continuous integral along the quadratic interpolation. Mechanical timestep
refinement remains necessary. Source applicability, quasistatic contact
radius, frozen normal geometry/material, root/travel/force/work limits and
bounded cancellation remain binding. Physical contact waves, arbitrary
support networks, rotating normals and temperature feedback are outside this
owner. Focused tests exercise damped oscillator convergence, passive loss,
damping-driven capture and pull-off, force/refinement gates, trace work and
unchanged zero-damping motion.

### Prescribed-temperature continuation of normal inertia

`JkrNormalMotion::continue_at_temperature` consumes the original immutable
held-indentation `SourceJkrThermalRefresh` without restarting mechanical
history. The successor borrows the refreshed original source and retains
approach, velocity, elapsed time, accepted step count, relative mass, support
stiffness and anchor, dashpot coefficient, and every numerical budget. Its
sealed candidate carries the complete predecessor and successor. Foreign or
stale source history, held-load control, a changed geometry, lost or marginal
attached equilibrium, source/force limits, and cancellation refuse before any
accepted owner changes.

Only original contact potential changes in this instantaneous operation.
The signed prescribed-driver supply is exactly the original refresh's
`parameter_work_j`; kinetic and support storage are unchanged. The contact
storage/work check is independent of large common mechanical energy datums.
No impulse, branch release, viscous loss or caloric heat is created. Subsequent
motion uses the refreshed original force, area, stiffness and branch limits.
An unchanged original temperature query preserves the complete motion token.
This is a prescribed-temperature parameter-work port, not an autonomous
interface-temperature or entropy/internal-energy closure.

## Original normal work in mixed adhesive assemblies

`NormalLawSource::mean_force_between` also supplies the original Hertz and
finite-gap conservative paths, so their native mechanical footprints can share
an assembly with finite-zone adhesion. Signed affine unilateral paths include
the inactive gap fraction; the original source sees only positive indentation.
This distinction preserves force/work consistency when a patch makes or loses
contact during a step.

`SourcePointContact::conservative_path_average` reuses the existing stable
Hertz polynomial for both elastic and Hunt--Crossley storage, without assigning
a duration or rate. The original elastic-only timed API retains its stricter
model/rate/step admission. Actual Hunt--Crossley loss and its complete operating
box remain with the mechanical dissipative port.

`FiniteGapResponseCurve::mean_force_between` integrates the same retained
piecewise-linear force segments as its stored energy. Lookup is logarithmic
and work is linear in crossed segments, bounded by the original node limit,
without allocation, quadrature or another half-space solve. Normalized local
trapezoids and compensated accumulation avoid endpoint-energy cancellation.
Extrapolation, invalid segments, discontinuous public node energy and
unrepresentable work refuse. Source identities and interpolation estimate
authority remain unchanged; no table refinement accuracy is newly claimed.

`NormalLawSource::mean_force_end_derivative` differentiates the same signed
path work with its initial approach held fixed. Hertz/Hunt--Crossley uses the
original stable polynomial and the exact derivative of the active path
fraction. DMT integrates its original Hertz contribution and negative cohesive
tail stiffness, splitting at both original corners. Finite-gap curves integrate
their original segment slopes with compensated accumulation and retain their
source support and public-node continuity checks. Coincident piecewise corners
use an explicitly one-sided Newton representative; this does not grant a smooth
DMT potential tangent at a corner. Coincident JKR and Maugis terminal folds
remain singular. Maugis uses the original path derivative described above.

All these derivative paths allocate no memory. Frozen Hertz potential queries
also reuse the conservative owner, avoiding cold pressure/identity receipt
allocation while retaining original indentation admission. Focused
`normal_work_derivative` tests check independent energy/force identities,
negative stiffness, onset and release, reversal, one-ULP paths, corner
representatives and original domain/continuity refusals.

## Sustained normal and Coulomb forces through original mechanics

`sustained` evaluates held forces in N against the original mechanical owner's
endpoint gap and accumulated tangential slip in m. The normal equation enforces
nonnegative force/gap complementarity. The tangential equation uses the shared
material-owner Euclidean disk projection and isotropic Coulomb maximum
dissipation. Positive N/m natural-map scales condition these equations; they add
no spring, compliance, stored energy, damping, or physical regularization.

`sustained::solve` couples up to 21 contacts through the original
`NewtonKrylovState` and FGMRES. At each iterate it retains fixed analytic
contact-law derivative blocks and differences only the supplied original
mechanical response. Every response starts from the same accepted physical
state. One shifted response suffices per nonzero Jacobian action; no finite
difference crosses the contact projection itself. Initial forces are explicit
warm starts. Original source errors, cancellation, non-finite responses and
bounded work/workspace failures refuse without substituting a physical state.

A successful solve always replays the original response at its returned forces,
requires nonnegative actual normal gaps and normal forces, and independently
checks the unchanged force residual. If numerical Newton convergence leaves a
candidate on the penetrating side, bounded force-space refinement measures the
original response's diagonal normal sensitivity and updates one violating
normal-force coordinate. A negative normal force is replaced by a detached
trial: zero normal force and, since the Coulomb capacity is then zero, zero
tangential force. Every correction reevaluates all contacts through the
complete coupled response. Natural-map conditioning scales are not substituted
for mechanical mobility; no state, velocity or returned gap is projected.

Sensitivity probes and corrections spend the original response budget, with a
hard limit of 64 corrections. A contact-local correction grows only if that
contact's actual negative gap has not changed. Nonpositive sensitivities,
unrepresentable corrections, source failures and exhausted budgets refuse.
The original Newton receipt remains unmodified; the separate
`feasibility_refinements` count identifies this additional numerical work.
The final original response must satisfy the same full force-law residual
bound, so refinement cannot silently weaken Coulomb or complementarity gates.

The receiving owner still audits contact modes, unresolved velocity reversals,
conjugate contact work, original material loss, and complete energy balance
before adoption. The original cohesive regressions include a mass-coupled
arrival with simultaneous impulses and an independent cold post-impact support
solve, retaining strict actual nonpenetration throughout. Cached diagonal
sensitivities remain a local numerical strategy: adverse coupling or changing
nonlinear response can refuse. Numerical convergence alone is not physical
admission, uniqueness, an arbitrary Painleve-regime theorem, a general impact
integrator, or a geometry/CCD owner.

Focused exact-source tests exercise loaded rest, static/sliding/breakaway
friction, full off-diagonal inertia, shared contacts, elastic midpoint storage,
fixed derivative actions, final replay, errors, cancellation and resource limits.

### Work-conjugate sustained directional friction

`sustained::elliptic::EllipticForceCoordinates` prepares an oriented Coulomb
ellipse for the same sustained solver. Physical tangent force is `f = A q`;
physical slip/velocity is transformed by `A^T`, retaining `f dot s = q dot s'`.
The normalized principal columns retain the original directional coefficients
without forming a cancellation-prone symmetric squared metric. Normal force
and gap are unchanged. The complete original mechanical trace and its transpose
must both use this map; applying it only to a friction limit would change the
physical law. The fs-solid dense, complete-spectrum and prescribed-support
owners consume these coordinates through their original held-force responses.

Equal coefficients use exact identity, including zero friction. Unequal
coefficients must both be positive with a representable inverse. A singly-zero
ellipse is explicitly refused in this sustained lane; unlike the separate
instantaneous impact owner, it has no auxiliary free-axis construction. Invalid
axes, coefficients and non-finite force/path transformations refuse. The map
does not introduce material stiffness, thermal allocation or a second dynamics
solver. Native contact/path admission and original work checks remain mandatory.
Focused coordinate tests specify ellipse support, conjugate work, inverse
mapping, exact isotropic reduction and singular-input refusal.


## Complete simultaneous impulse response and work reductions

The normal, circular Coulomb and directional-ellipse impact audits reduce each
complete original Delassus response before rounding its reported velocity.
Double-double products and sums retain small cross-contact motion between
large opposing impulses, including geometrically inactive observations. Work
uses the unrounded response and compensated impulse/midpoint products before
the final assembled reduction; it does not subtract rounded bulk kinetic
energies. The shared product accumulator retains representable fused
cancellation when an individual velocity product would overflow.

These reductions leave the physical contact laws, native solver candidates,
determinacy classifications, contact tolerances, passivity allowances and
cancellation/resource policies intact. Independent downstream native-state
momentum and energy admission remains necessary. The normal three-body
counterwork regression and circular/directional inactive-response regression
exercise physical transfers that sequential f64 accumulation can erase. This
is finite floating-point arithmetic, not an interval conservation certificate
or a benchmark performance claim.

## Pressure-valued indentation hardness in wear

The Archard sliding and Mindlin fretting source adapters share
`fs_material::hardness::indentation_hardness_property` admission. The typed route
requires `QuantityKind::IndentationHardness` in Pa and retains the exact
indenter, loading/dwell protocol and linked observation in the property key.
Empirical Rockwell, Brinell, Vickers and Shore values, typed pressure/stress,
and tensor components cannot silently enter an Archard hardness denominator.

The explicitly selected legacy dimension-only Pa route remains a caller-declared
hardness estimate; admission does not convert units, infer a test, upgrade source
authority, or reinterpret yield strength as hardness. Both paths require a
finite positive value and the exact requested key. Existing ordered-surface,
condition, selected-claim and thermal-refresh checks remain binding. Wear remains
a volume diagnostic with the original k*N*distance/H law; geometry recession,
debris transport and a heat partition require their own physical owners.

## Hardness-limited finite-gap indentation and permanent surface history

`normal_patch::FiniteGapPlasticModel` extends the rectangular-cell Boussinesq
half-space compliance with a local pressure-saturation law. At one prescribed
signed approach, it minimizes the convex elastic contact functional subject to
0 <= p_i <= H_i, where each finite positive H_i is supplied in Pa. The original
gap minimum is removed once when constructing the owner. Previously accumulated
plastic depth remains in the relative gap during unloading, opening and
reloading; no new datum is subtracted from a dented surface.

The deterministic feasible active-set solve warm-starts the original pressure.
Each free solve uses the existing cancellable Cholesky factorization, advances
only to the first encountered pressure bound, and releases a violating bound
after the free minimum is feasible. This avoids cycling caused by simultaneous
unconstrained bound switches. Exact rectangular compliance offsets are prepared
once per model. The existing 16,384-cell grid limit remains; the dense free set
is explicitly limited to 2,048 cells, with bounded iterations and cancellation
during assembly, factorization and substitution. These are resource limits,
not an audio-rate or benchmark performance claim.

At the upper pressure bound, unresolved closure adds nonnegative permanent
relative indentation. Receipts retain every pressure, elastic displacement,
plastic increment, contact area, yielded-cell count, force, complementarity
residual and original datum. Reversible elastic energy remains one half of
integral(p*u dA). Irreversible surface work is integral(H*delta_plastic_depth dA)
and accumulates separately. It is not automatically assigned to heat. Complete
model, predecessor, candidate and response identities retain the original
history. Foreign-state, nonfinite, convergence, cancellation and boundary-ring
failures return no adopted candidate and leave the input history unchanged.

`normal_patch::plastic_source::SourcePlasticContact` binds this law to the
original ordered dry, nonadhesive interface, its elastic states, and two strict
`IndentationHardnessStatePoint` sources. Card identities, material roles,
complete external conditions, quantity conventions and indentation tests must
match. Original elastic and interface properties must also be static at fixed
external conditions; a rate- or frequency-dependent snapshot cannot silently
become this quasistatic law. The softer surface's supplied pressure hardness caps the relative
contact; permanent relative depth is not arbitrarily split between the bodies.
Explicit approach, permanent-depth and footprint-to-homogeneous-depth limits
screen every candidate before return, using the farthest loaded cell corner
for the footprint radius. The source and its envelope seal the history even
when another source has numerically identical coefficients.

This is an explicit quasistatic surface pressure-saturation approximation.
It is not bulk J2 plasticity, strain hardening, pile-up, a residual subsurface
stress model, dynamic impact, debris transport or an autonomous thermal law.
Changing temperature or material state requires a physical history-transfer
operation; rebuilding an owner does not grant permission to reset old dents.
No universal hardness/yield ratio or empirical hardness-scale conversion is
provided. Source and numerical identities do not constitute experimental
validation or a certified approximation-error bound.

The finite_gap_plastic regressions specify an independent one-cell solution,
elastic limiting response, heterogeneous caps, unilateral/KKT conditions,
retained unloading/reloading dents, irreversible work and atomic refusals.
source_plastic_contact specifies original material/test propagation,
softer-surface pressure control, source-order/condition mismatch and late
physical-domain refusal. These are synthetic numerical and source-contract
checks; execution status belongs to the associated validation record.

## Spatial adhesive traction and conservative annular transfer

`normal_patch::traction::AdhesiveTractionProfile` exposes the actual JKR or
Maugis axisymmetric pressure field from its original material/geometry owner.
`NormalLawSource::adhesive_traction_profile` keeps the existing mechanical
binding's branch policy, including explicitly enabled deformed Maugis
noncontact continuation. JKR point pressure refuses its singular contact edge;
finite annular loads integrate that singularity without clipping tension.
Maugis retains the original finite cohesive annulus and uniform noncontact
disk. Neither attractive annulus nor noncontact disk contributes solid area.

Closed annular integrals use factored radius differences and a positive-term
angular expression; no adaptive quadrature or cumulative-load subtraction is
needed. Each query takes constant work and memory. The caller-owned annular
transfer uses two linear passes with constant scratch, checks full footprint
coverage and the original signed resultant against an explicit absolute force
gate, then publishes all ring forces. A failed source or partition leaves the
output unchanged. These forces are work conjugate to piecewise constant normal
ring velocities; finite-body or nonaxisymmetric structural compliance remains
the receiving solver's responsibility. Original source authority is retained.

The existing DMT-M resultant, arbitrary finite-gap curves and nonadhesive point
bindings return no profile from this adhesive entry point. In particular, a
rigid-parabolic DMT annulus is not silently presented as an exact elastic
traction field. No contact history, snap selection, tangent, plastic yield
certificate or experimental calibration is added by the spatial transfer.

`tests/adhesive_traction.rs` covers dimensional JKR fields, finite edge forces,
Maugis pressure and full-load recovery across adhesion ranges, partition and
virtual-work invariance, narrow rings, noncontact solid-area exclusion,
original binding admission and atomic source/partition refusals (G1/G3).

## Continued indentation under surface recession and material changes

The finite-gap pressure-saturation state separately retains residual plastic
indentation and accumulated relative surface recession. Equilibrium uses the
original gap plus both histories; the original gap datum remains fixed.
A normal reload therefore sees the actual worn profile and the old dent.

`FiniteGapPlasticModel::recede` adds a finite nonnegative recession field at
held rigid approach, then re-equilibrates the coupled pressure. Removing one
loaded region can redistribute pressure and cause plastic flow elsewhere.
A zero increment preserves the complete physical state. Positive increments
that cannot change the stored recession are refused. This operation changes
the sampled contact surface; it does not transport debris or update a body's
bulk mass/inertia.

`FiniteGapPlasticModel::refresh_from` explicitly transfers an accepted
predecessor to a successor with new reduced modulus and/or indentation
hardness. Original grid, gap samples, datum and numerical controls must match.
Both irreversible histories and cumulative prior plastic work survive.
A reduced hardness can cause additional indentation; a later hardness increase
does not heal it. A clipped pressure is only a feasible numerical warm start,
never an accepted intermediate. Ordinary advance still rejects foreign states.
Identical physical inputs preserve the accepted state exactly.

Both operations return the original native pressure/plastic response plus
previous and successor elastic storage and signed parameter work
delta(U_elastic) + delta(W_plastic). Negative supply denotes energy released
from the modeled contact under the prescribed change. It is not automatically
wear heat or thermal heat, and supplies no caloric law or entropy theorem.
Energy changes use a compensated symmetric difference of endpoint products,
so a small change is not discarded by subtracting large storage totals.
This is endpoint bookkeeping for an unresolved parameter/geometry path;
finite changes require path refinement when intermediate equilibria matter.
All source, domain, convergence, resource and cancellation failures remain
transactional. Version-2 state identities include the independent recession
field; continuation receipts bind the original and successor owners.

Focused synthetic G1/G3 checks exercise one-cell recession, complete opening
and reload, softening-induced indentation, increased hardness without healing,
changed elasticity, retained recession during material refresh, no-op history,
independent work accounts, small parameter work, two-cell pressure redistribution
and additional yielding, and incompatible-geometry/source refusal.

## Original-source thermal and Archard evolution of the finite contact surface

`plastic_source::SourcePlasticContact::refresh_at_temperatures` reuses the
existing ordered normal-source temperature resolver and exact hardness adapters.
Each body retains its own prescribed absolute temperature and the interface
retains its separately prescribed temperature. Immutable cards, selected claims,
indentation tests and non-temperature coordinates stay original. The original
normal source, geometry, approach and physical envelope accompany native
material continuation. Extra yielding must pass the same permanent-depth and
footprint limits as mechanical loading. No-op queries preserve source/history
identity, including the original selection receipts.

`plastic_source::wear::SourcePlasticArchardWear` couples native Archard
removal to this actual contact field. For each original cell it uses the
accepted normal pressure p_i and caller-supplied unsigned irreversible local
sliding distance s_i. Each body has its own original coefficient k and hardness
H; the pressure cap's minimum hardness is not substituted for either body's
wear denominator. Initial-pressure quadrature gives
M = sum(p_i*s_i*cell_area), delta(V_body) = (k_body/H_body)*M, and
delta(recession_body_i) = (k_body/H_body)*p_i*s_i.
The aggregate volume update reuses the native Archard owner. No source lookup
or provenance clone occurs inside the cell loop.

Each body retains a separate removed-volume inventory and recession profile;
their relative increment drives native held-approach re-equilibration.
Represented depth increments, integrated removed volume and retained inventory
must agree within explicit floating arithmetic allowances. A positive update
that disappears from a retained profile or inventory refuses. Body-specific
recession bounds and footprint/remaining-homogeneous-depth limits remain active
after wear and during subsequent loading. Plastic indentation and removed
volume are distinct physical histories and are never charged twice.

The wear owner also composes prescribed-temperature continuation: original
interface coefficients and both body hardnesses refresh through pinned claims,
while both removed-volume inventories, both profiles and the contact history
remain intact. Its complete candidate includes pressure redistribution,
elastic-storage changes and any additional plastic work. There is no inferred
frictional heat, debris destination, bulk mass loss, or global mesh/topology
update. The local sliding field must come from the actual tangential owner;
elastic tangential motion does not imply irreversible slip.

This beginning-pressure wear quadrature is first order in sliding distance.
Refinement is required as pressure redistributes; finite-distance accuracy is
not inferred from exact endpoint equilibrium. Focused source tests cover
separate hardnesses, loaded versus unloaded-cell sliding, unloading an existing
dent by wear, retained reload history, scalar/profile volume agreement, a
single-cell pressure-decay refinement oracle, late physical-domain refusal,
and temperature changes after wear. These are numerical/model tests, not
experimental qualification of a material pair.

## Prescribed normal force for a hardness-limited finite contact

The native plastic contact model also solves for rigid approach at a prescribed
compressive force. Every equilibrium trial uses the same accepted plastic depth
and prior work; unsuccessful trials cannot add a residual dent. A bounded
safeguarded force solve retains explicit approach bounds, absolute/relative
force tolerances, approach resolution, and an equilibrium-evaluation budget.
The load receipt reports the actual force residual and remaining approach/load
bracket. It does not establish actuator dynamics or the work of an unresolved
force ramp.

A positive load on a true perfectly plastic plateau does not determine unique
indentation. The force owner refuses that ambiguity instead of selecting an
arbitrary deeper dent. Exact accepted equilibria may be retained unchanged.
Zero load follows the explicit unloaded-approach convention in the native API.
Capacity, boundary, resolution, convergence and cancellation refusals remain
transactional.

Maintained-load recession solves the changed gap and approach together against
the original accepted plastic history. It requires the predecessor already to
match the requested force within the declared force tolerance; changing force
is a separate normal loading operation. No held-approach plastic intermediate
is committed.

Continuation receipts separately retain the original and final approach,
normal boundary work F*delta(approach), elastic-storage change, and additional
plastic work. Recession parameter work is delta(U)+delta(W_plastic)-normal_work.
The original held-approach operations retain zero normal work. Signed parameter
work is not assigned to heat or debris; it remains an explicit account of the
prescribed geometry change. Finite geometry paths still require refinement.

## Source-bound force control and adaptive surface wear

Original-source normal load control retains the selected material claims,
indentation tests, complete source owner, and physical applicability envelope.
The approach search cannot exceed that envelope. The final pressure field,
residual indentation and contact footprint must pass the same admission checks
as an approach-controlled advance.

The Archard wear owner can maintain a normal force while the sampled surface
recedes. Both bodies retain their own hardness, coefficient, recession profile
and removed-volume inventory. All pressure trials use the original accepted
history plus the new relative recession; restoring force does not follow a
fictitious held-approach indentation step. Ordinary load changes preserve wear
and use the remaining homogeneous-depth check.

Adaptive sliding integration follows a prescribed nonnegative local slip field
along a fixed normalized path, with fixed original sources and either fixed
approach or maintained normal force. One full increment is compared with two
half increments, and only the refined physical history may be accepted.
Irreversible depths are never Richardson-extrapolated. Depth and pressure
error estimates, positive progress, finite attempted-step limits and
cancellation govern the subdivision. This is an estimated local error
controller around the existing first-order law, not a certified global error
bound or a new second-order constitutive model.

`integrate_wear_during`, `integrate_wear_at_load_during` and
`integrate_wear_with_drive_during` also accept the positive physical duration of
the prescribed path. Every full and half trial gets both its own local slip and
elapsed time from the same path endpoints, preserving each cell's prescribed
speed while pressure-dependent coefficients are resampled. Source queries use
the fixed whole-segment `total_slip / duration` prepared once per cell; dividing
rounded subinterval endpoints cannot move a supported speed outside its claim.
Actual trial slip and time still govern motion and accounting. Refinement never
changes the physical speed or uses the entire duration for a shorter trial,
and source bounds are never widened or snapped to a nearby supported speed.
Invalid durations refuse even for zero sliding; a zero path needs no speed
coverage. Unrepresentable positive time subdivisions refuse with the same
atomic resolution limit as lost slip increments. Variable speeds and evolving
source temperatures require successive prescribed segments.

Only accepted substeps contribute removed volumes, pressure-weighted sliding,
plastic work and the separate normal/recession work accounts. Rejected trials
are discarded without changing the caller's state. The original source and
remaining-depth bounds apply to all accepted history. Tangential slip remains
a caller-owned physical input; the driver does not infer slip from reversible
tangential motion, move the material registration, evolve temperature, or
introduce a debris/heat model.

Focused G1/G3 fixtures specify one-cell force/compliance, preserved dents,
constant-load Archard volume and approach, separate boundary/parameter work,
exponential pressure decay at fixed approach, pressure redistribution,
refinement, retained source identity, and immutable refusal. Timed G1/G3 checks
cover exact speed-dependent constant-load wear, distance/time subdivision, and
nonlinear pressure-dependent decay against an independent scalar solution at
held approach and spring position. Exact speed-support endpoints and one-ULP
interior paths at nonbinary durations remain admitted under all three controls.
These are synthetic model and implementation
checks; experimental validation remains separate.


## Material changes at maintained load and a finite loading-device stiffness

`FiniteGapPlasticModel::refresh_from_at_load` changes the original contact
modulus and/or pressure-hardness field while maintaining an already accepted
normal resultant. New compliance and pressure caps act directly on the original
plastic depth, recession and prior work. A held-approach thermal return map is
never inserted before restoring load, because its irreversible dent would belong
to a different boundary condition. Original geometry, gap datum and numerical
controls must match. Unattainable force, unresolved plastic plateaus and original
physical/numerical refusals remain explicit and transactional.

The native `FiniteGapPlasticDrive` supplies a finite positive stiffness K and an
unloaded device position u in the original approach chart. Its equilibrium is
F_contact(delta) = K*(u-delta). Positive K determines displacement on a fully
plastic contact-force plateau; it does not change material hardness or introduce
strain hardening. A separated equilibrium has zero spring compression at delta=u.
The direct solver shares the original native pressure box law and eliminates
spring displacement with its rank-one compliance. It starts from accepted
irreversible history and needs one native equilibrium solve. Actual force balance,
finite approach admission bounds, explicit work budgets and cancellation remain
required. The reported residual is not a rigorous position enclosure.

At maintained force, normal work is F*delta(approach). At a held device position,
recession transfers minus the change in spring storage to contact; the stationary
actuator does no work. The continuation separates this normal boundary work from
contact storage, plastic work and parameter work:
parameter_work = delta(U_contact) + plastic_work - normal_work.
Spring storage is reported separately. A change of prescribed force or device
position supplies an endpoint, not an invented work integral along its unknown
loading path. No account is automatically classified as heat.

The five maintained-load material regressions and eight native drive regressions
cover analytical series compliance, cap softening and redistribution, no spurious
intermediate dent, plastic plateau travel, unloading, retained histories, work
closure and transactional refusals. These are synthetic G1/G3 model checks, not
experimental validation, a loading-machine dynamic model, or bulk plasticity.

## Conservative signed-gap source normal port

`normal_patch::source_port::SourceNormalPathPort` embeds an original `NormalLawSource` in a fixed spatial normal and moment frame. It retains signed separation for adhesive laws, uses the selected source branch and its exact mean-force/work protocol, and exposes equal-and-opposite force and moment wrenches. Translation and rotation increments must be integrated spatial twists about the same common moment origin; the adapter checks their relative normal displacement against the supplied gap change before receiver admission.

Source potential change versus signed source work and actual receiver wrench work versus source work have independent acceptance gates. Large rigid-body motion cannot silently replace the relative-gap work check. Original Hertz rate and duration limits remain active; a Hunt–Crossley source with nonzero dissipation is refused because this conservative port has no dissipative work receipt. Undefined branch evaluations remain source refusals rather than clipped force or invented detachment events.

The receiving callback stages downstream state. Time, approach, energy, and accepted-step count publish only after all source, motion, work, callback, and cancellation checks succeed. Force, energy, rate, duration, and step-count budgets are explicit. Stepping uses fixed-size adapter state without a new solver or heap scratch. Frame changes, snap transitions, and frictional or caloric heat evolution require their respective owning protocols.


## Original-source thermal hardness and wear under physical loading boundaries

Original-source contact and wear expose maintained-load temperature continuation.
Each body retains its own selected indentation-hardness test and bulk temperature;
interface coefficients follow the independently prescribed interface temperature.
Both normal boundary modes share source resolution. Immutable cards, exact claims,
non-temperature conditions, both removal inventories and permanent indentation
remain original. The changed normal equilibrium is solved directly from accepted
history, without a fictitious held-approach indentation step. Only the complete
candidate, including all refreshed wear claims and remaining homogeneous-depth
checks, may be adopted; a late refusal leaves every accepted account unchanged.

Source-bound finite-stiffness loading uses the same original physical envelope.
The wear owner supports explicit normal loading, local recession at a held device
position, and adaptive integration of a prescribed sliding path against that
spring. The same native Archard cell loop and the same adaptive full-versus-two-
half-step driver serve fixed approach, maintained force and finite stiffness.
Each body retains its own k/H, removed-volume inventory and recession field.
Pressure and approach respond to removal; plastic history is never extrapolated
or borrowed from a rejected coarse trial.

At fixed device position, the normal-work account accumulates spring-to-contact
energy transfer, not external actuator work. Contact storage and spring storage
remain separate. Adaptive error estimates cover pressure, both body recessions,
permanent indentation and rigid approach; only accepted fine steps contribute
work and removal. These are local estimates, not certified global error bounds.
Changing the force, device position, temperature or spatial slip pattern requires
an explicitly supplied new path segment. There is no autonomous heating, inferred
sliding, empirical hardness conversion, debris transport or bulk-plasticity claim.

Ten source regressions specify independent temperature-dependent k/H wear,
retained original histories and claim identities, correct maintained-load work,
finite-stiffness plastic indentation, spring-energy release during wear, exponential
finite-distance pressure decay, adaptive recovery from oversized steps, and atomic
source/domain/budget/cancellation refusals. Their analytical fixtures are numerical
model checks and do not establish experimental accuracy or benchmark performance.


## Temperature continuation with a held finite-stiffness device

Original-source contact and wear also continue temperature-dependent modulus and
hardness with a finite loading spring held at its prescribed position. The native
successor model solves the new pressure field and approach directly from original
plastic depth, recession and prior work. It does not pass through either a
held-approach or held-force intermediate. The requested drive must balance the
accepted predecessor; its stiffness and position are fixed over this continuation.
The enclosing physical owner supplies the device boundary and retains its history.

A reduced cap can release loading-spring energy and produce further permanent
indentation while changing the force. A later hardness increase preserves the
dent rather than restoring the previous force by healing material. Modulus changes
also redistribute deformation between the contact and spring. The continuation
uses both material compliances for contact-storage change and the actual spring
endpoint forces for normal work. Thus parameter_work = delta(U_contact) +
plastic_work + delta(U_spring), with zero external work at the stationary actuator.
This remains an endpoint material-parameter account; unresolved condition paths
need refinement and no term is silently treated as heat.

Contact temperature resolution and original k/H/inventory transfer are shared
with the existing held-approach and maintained-force paths. Separate body and
interface temperatures, exact original test/claim selection, per-body removal,
remaining homogeneous depth and transactional late refusal are retained. The
returned refreshed source can continue wear against that same specified drive.
Native and source analytical regressions cover series compliance, cap-softening
indentation, retained dents on cooling, absence of fictitious intermediate flow,
changed future wear, and immutable refusal. They do not supply a thermal evolution
law, caloric closure, strain hardening, or experimental validation.


## Bounded matrix-free pressure and direct series-spring equilibrium

`FiniteGapPlasticModel::new_with_linear_solver` selects the existing dense
reference or an opt-in matrix-free free-set solve. Existing `new` calls retain
the dense default and its model identity. The iterative choice and its explicit
iteration/correction budgets are part of state ownership; material refresh must
retain that choice along with the original geometry and numerical controls.

The matrix-free lane delegates Krylov recurrence and bounded defect correction
to `fs_solver::checked_cg`. It applies the same symmetric free principal matrix
as dense assembly using the precomputed rectangular half-space kernel, normalized
by positive diagonal compliance. The inner target reserves part of the declared
absolute displacement tolerance. Both an explicitly recomputed Euclidean residual
and an independent residual in metres must pass before the free solution is used;
the full physical pressure box and final separation checks still govern acceptance.
Operator work checks cancellation within bounded tiles, and exhaustion returns a
typed refusal with free-set size, consumed iterations and measured residual.

This lane removes the dense 2,048-free-cell ceiling without allocating a dense
free matrix or factor. Kernel and vector storage scale with sampled grid size;
the existing 16,384-total-cell bound remains. The direct `MatrixFree` choice
still performs quadratic pair interactions; the optional `Fft` choice below
accelerates repeated applications. No runtime benchmark speedup, forward-error
certificate or material-validation claim is made.

Finite spring stiffness K is incorporated as the rank-one compliance
`C + (cell_area / K) 1 1^T`, with right-hand side
`u - original_gap - accepted_plastic_depth - recession`. The common active-set
box solve retains all pressure hardness bounds and returns approach
`u - F / K`. Original base compliance is then applied again for physical
separation, contact elastic energy and permanent indentation. Spring energy is
separate, so the rank-one term cannot be charged as contact storage. Positive
forces and extensions must remain representable, and actual reconstructed spring
force must pass the supplied force tolerance.

New drive equilibria consume one equilibrium evaluation; an exactly retained
accepted state consumes none. Approach controls admit the selected physical point
and are no longer evaluated as artificial search endpoints. Receipt endpoints are
that actual point and its actual residual. Native active-set and Krylov budgets,
boundary checks, original history ownership and immutable refusal remain active.
Recession and temperature continuations use this same equilibrium and preserve
the existing distinction between spring transfer, plastic work and parameter work.

Synthetic regression fixtures specify a manufactured 2,209-free-cell patch with
known pressure and force, independent mixed capped/elastic cell solutions, direct
series compliance under both solvers, physical storage/work, bounded failure and
continuation ownership. These fixtures are model checks, not experimental
qualification or evidence of an executed performance benchmark.


## Original-source selection of the bounded pressure solver

`SourcePlasticContact::new_with_linear_solver` exposes the native numerical
selection through the same original-material factory. The dense constructor
remains the default. Original body ordering, indentation-test context, exact
claim selection, per-body pressure hardness and physical applicability bounds
are unchanged. The selected algorithm and work budgets participate in the
native model and complete source identities, so foreign numerical histories
cannot be silently adopted.

The shared temperature resolver preserves the selected algorithm when rebuilding
contact at independently prescribed body and interface temperatures. Held
approach, maintained force and held finite-stiffness loading all retain that
selection. Existing wear continuations compose this same refreshed contact while
retaining each body's original k/H claims, recession and removed-volume inventory;
no duplicate constitutive or temperature solver is introduced.

Focused source regressions specify dense/iterative physical equivalence through
elastic loading, saturation, unloading and reloading; ownership by algorithm,
budget and original test; retained depth/footprint limits; cancellation; and all
three prescribed-temperature boundary modes. They do not alter the local
pressure-saturation approximation or supply experimental qualification.


## FFT applications for isolated hardness-limited contact

`FiniteGapPlasticLinearSolver::Fft` selects the same bounded checked-CG free
solve with cached discrete-convolution FFT applications. It retains the native
pressure saturation law, original datum and histories, direct spring coupling,
and all original-source temperature continuations. Dense and direct-matrix-free
identities remain unchanged; FFT selection, its budgets and the shared transform
bit semantics enter a separate numerical owner.

The cached spectrum uses the exact canonical lower-triangle influence samples
used by dense assembly, including mixed-sign offsets. Each axis is zero-padded
to a power of two at least `2*n-1`; pressure outside the physical grid is zero,
so the original-grid action includes no periodic images. Free vectors scatter
to that grid, use the shared `fs-fft::FftNd` transform, and gather back. The
rank-one loading spring remains a separate uniform compliance contribution.

Immutable plans/spectrum are shared on clone. Per-solve padded work and reusable
pencil buffers are retained across Krylov iterations and defect corrections.
Contact sizes stay below the shared FFT's optional allocating six-step threshold;
operator applications perform no heap allocation. Normalization bounds spectral
arithmetic without changing the physical units of acceptance. Construction and
applications preserve explicit grid/padding limits and bounded cancellation.

A Krylov operator application takes O(P log P) work for P padded cells. The
independent free-equation residual, original physical opening/KKT checks and
active-set constrained terms still perform direct interactions. Thus this is an
acceleration of repeated linear applications, not an end-to-end near-linear
complexity or measured-speedup claim. Failed FFT/CG work cannot publish a partial
pressure field or history.

Synthetic tests specify isolated edge impulses, signed rectangular convolution,
dense/direct-CG/FFT mixed-cap histories, coupled spring work, and a nonuniform
2,115-free-cell manufactured patch. Original-source temperature fixtures also
retain FFT selection under all three loading boundaries. Experimental contact
accuracy and performance measurements remain separate.

The isolated discrete-convolution construction follows the influence-coefficient
and zero-padding distinction in Liu, Wang and Liu, Wear 243 (2000), 101-111,
DOI: 10.1016/S0043-1648(00)00427-0.


## Original-source sliding drives hardness-dependent surface removal

`normal_patch::plastic_source::wear::sliding::SourcePlasticSlidingWear`
connects the retained hardness-limited pressure patch to the existing sourced
Coulomb and Archard owners. Each original cell supplies its beginning pressure
times cell area to the native tangential law. The caller supplies released
two-axis relative displacement and a nonnegative isotropic held-force body
response. The native law resolves sticking or actual sliding; only the length
of that actual incremental slip advances per-body removal. Released elastic
motion and the norm of accumulated signed travel are not wear distances.

The same cell loop serves held approach, maintained normal force and a held
loading spring. Original recession methods then re-equilibrate the new surface
against the original accepted indentation history. Ordinary approach, load and
device-position changes preserve both removal inventories, both recession
fields and every native signed shear checkpoint. Reversal can return net signed
travel to zero while the two positive sliding paths still remove material.

Binding retains the identical ordered dry interface and fixed source coordinates,
quantities, original claims and per-body hardness tests. Friction may add an
explicit local-pressure coordinate; selected coefficients are queried at actual
loaded cell pressures. Equal pressure samples share source receipts, and a
pressure-independent law resolves once per step. Detached cells require no
coefficient query at unsupported zero pressure and claim no such source sample;
their native zero-load branch still validates motion, duration and controls.

The result retains local traction, solved slip, branch, native residuals, source
samples, summed frictional dissipation, separate Archard volumes/profiles, and
the original normal continuation and load/drive receipts. Late source, cell,
wear, normal-equilibrium, domain or cancellation failure publishes none of the
candidate shear, indentation or removal histories.

This is an explicit beginning-pressure split at held material/interface
conditions. Motion refinement is required when pressure redistributes. Tangent
axes and material-to-grid registration stay fixed; body-response storage belongs
to the external mechanical owner. Cross-cell tangential elasticity, partial-slip
Mindlin response, moving registration, speed/history-dependent source closure and
autonomous thermal evolution are not supplied by this adapter. Friction work,
normal plastic work, spring transfer and recession parameter work remain separate;
no implicit heat allocation or combined-energy theorem is introduced.

Six synthetic regressions specify sticking/no wear, hardness-dependent traction
and actual slip, neighboring indentation caused by removal, all three normal
boundaries, load changes with retained shear history, reversal-path removal,
pressure-dependent original sources and transactional refusal.

## Combined sliding/wear continuation at independent source temperatures

`normal_patch::plastic_source::wear::sliding::temperature` continues the complete
`SourcePlasticSlidingWear` owner under held approach, maintained normal force,
or a held finite-stiffness device. Each original body's elastic response and
indentation/wear hardness follow its own prescribed temperature. The original
interface friction and Archard coefficients follow a separately supplied
interface temperature. The existing normal/wear thermal factory performs the
direct selected-boundary solve; no intermediate held-approach return map is
introduced for load or device continuation.

The same immutable ordered cards, hardness tests, source claim selections,
non-temperature coordinates and quantities, solver selection, geometry and
physical envelopes remain bound. Every native per-cell signed tangential state,
both removed-volume inventories and both recession fields transfer unchanged.
Temperature continuation itself takes no tangential step and removes no
material. Falling hardness can still create additional permanent indentation
through the native normal equilibrium.

Loaded successor cells must admit the original pinned friction claims at the
actual new interface temperature and local pressure before any successor
owner/history is returned. Identical pressure queries share one sample;
pressure-independent friction resolves once. Detached cells record no
coefficient sample and make no claim of source coverage at zero pressure.
A later loaded step resolves its actual current temperature/pressure query.
The original initial friction query remains provenance; it no longer supplies
a stale temperature to subsequent sliding. The current held temperature is
available separately from the temperature retained by each native state at its
last genuine tangential advance.

The sealed refresh returns its successor source and complete state together
with native normal continuation, optional load/device diagnostics, original
friction samples and per-cell sample indices. Any late source-domain,
normal-equilibrium, ownership, material-envelope or cancellation failure leaves
the accepted indentation, recession and tangential histories unchanged.
Normal work, plastic work and signed material-parameter work remain explicit
separate accounts. This API supplies prescribed-temperature continuation, not
caloric evolution, a heat partition, or a thermodynamic closure for those work
ports.

## Coupled static breakaway and kinetic sliding

The original `tangential::impact::multiple::relaxation` event and continuous-work
owner now accepts a distinct-bound law through its `stiction` child. Each source
supplies nonnegative kinetic capacity no greater than its static capacity, the
full positive-definite mobility, held drive and physical duration. Any nonzero
velocity slides at the kinetic force; exact resting coordinates may hold within
the static interval. There is no numerical capture speed.

The declared ideal-law continuation preserves maximal admissible sticking sets
by set inclusion. Original principal mobility factors resolve coupled holding
forces and test released directions. Multiple incomparable continuations, or
multiple surviving directions, return a structured ambiguity refusal rather
than an order-selected branch. Unresolved static-bound rounding refuses rather
than widening the physical threshold. This convention does not claim global
uniqueness for discontinuous stiction or supply compliant presliding history.

Distinct-bound islands have at most six ports, at most 729 candidate modes per
phase, and an explicit total mode-evaluation budget. Principal factors are reused
across release signs; storage retains one witness and one factor workspace.
Common bounds delegate to the existing solver. Both laws share isolated stop
events, double-double path integration, signed drive work, passive friction work,
endpoint momentum/energy audits, cancellation and physical resource gates.
Receipts now retain minimum and maximum absolute speed over the entire path,
including internal events, for downstream material applicability.

Nine new tests cover exact static thresholds, one-ULP breakaway, arbitrarily
small genuine sliding, recapture/reversal, full-mobility holding reactions,
partial release, interior speed extrema, ambiguity in both port orders,
work-conjugate scaling, exact legacy equivalence, all 729 six-port candidates,
budget exhaustion and cancellation. The eight existing continuous-flow tests
also pass against the shared implementation.

## Original-source local fretting depth

`mindlin::fretting::SourceMindlinWear::advance_with_surface_wear` retains the
original fixed-load Mindlin solution together with both validated Archard
inventories. Its borrowed observer exposes local pressure, signed irreversible
sliding and separate A/B removal depths `delta_h_i(r)=k_i*p(r)*abs(ds(r))/H_i`.
The original selected wear coefficients, hardness tests and material identities
remain pinned. Sticking material removes nothing despite elastic motion; the
zero-pressure patch edge removes nothing despite sliding. Radius queries reuse
the native analytic sliding observer, allocate no additional history and perform
no contact solve or source lookup. `into_candidate` returns the same complete
contact/wear candidate as the existing volume-only API.

Depths are small-removal increments on the unchanged Hertz patch. They do not
evolve geometry, accumulate a spatial profile, remove mass, infer debris energy,
or change the original heat account. Frozen load, temperature, k/H and monotone
scalar-segment assumptions remain; changing-load paths cannot substitute their
endpoints into this observer. A local depth can refuse as unrepresentable even
when its area-integrated volume is finite, without altering either accepted
state or the already validated volume candidate. Three G0/G1/G3 regression groups
cover the sticking disk and sliding annulus, independent A/B hardness scaling,
convergent spatial integrals through reversal and gross sliding, the frictionless
Hertz limit, and local-radius/depth refusals.

## Local hardness-limited equilibrium sensitivities

`FiniteGapPlasticModel::linearize_advance` prepares a borrowed active set from
one original native advance and its exact accepted predecessor. It checks the
opaque candidate against the original equilibrium and retained plastic history,
then requires explicit positive pressure/gap margins above the primal
displacement tolerance. Opening, first yield and a previously yielded cell's
loading/unloading corner refuse a classical tangent. The returned margins are
measured slacks, not a certified finite-step radius.

`FiniteGapPlasticLinearization::apply` computes a Jacobian-vector product for
signed approach, reduced-modulus, per-cell pressure-hardness and recession
directions. Accepted plastic history, original grid and datum remain fixed.
Capped pressures follow their own hardness direction; free pressures reuse the
original dense, matrix-free or FFT principal solve and its work limits. The
shared compliance application retains negative pressure directions. Each result
reports pressure, opening, new plastic depth, resultant force, elastic storage
and incremental plastic-work derivatives, plus the directly recomputed
directional equation residual. No perturbed contact solves or dense Jacobian
are needed; no measured speedup is claimed.

Material/source selection, equality of the two body hardnesses in a minimum,
finite changes and active-set switches require their own
chain rules or event treatment. The derivative residual is an absolute
displacement-per-parameter budget, not a forward-error enclosure. Plastic-work
derivatives can have either sign and are not heat or negative dissipation.
G0/G1/G3 tests specify independent one-cell elastic/plastic slopes, preserved
unloading memory, all three solver lanes against actual perturbed native
equilibria, signed hardness/modulus/recession effects, work derivatives, source
ownership, switch refusals and cancellation. These are numerical-model checks;
the pressure-saturation law is not promoted to full bulk plasticity.

### Sensitivities under prescribed force and finite loading springs

`linearize_load_advance` and `linearize_drive_advance` retain the exact ordinary
controlled advance and accepted predecessor. They apply the same strict contact
admission and recompute the original physical loading balance from the opaque
candidate. Continuation receipts cannot replace the original plastic increment.
Directions cover prescribed force, drive endpoint and stiffness, reduced
modulus, individual pressure caps and recession while preserving accepted history.

The force tangent caches one unit-approach response and resolves approach with
the resulting scalar contact stiffness. An explicit positive stiffness floor
refuses a nonunique plastic plateau or separated zero-force state. The finite
spring instead reuses the original rank-one augmented free operator, so it can
resolve fully plastic flow and strictly separated spring motion. Each direction
requires at most one native free solve; no perturbed contact histories or dense
Jacobian are stored. The returned approach, native contact derivatives and
signed spring-storage derivative retain their physical units. Spring-storage and
plastic-work derivatives are neither heat nor an inferred actuator work history.

Every direction independently checks the final original-kernel displacement
residual and differentiated loading-force residual under explicit budgets.
Neither residual establishes a forward-error enclosure or finite admissible
step. Independent one-cell force/spring balances, preserved unloading history,
mixed elastic/plastic finite differences in all three native solver lanes,
opening/unloading refusals, receipt mismatch and cancellation specify the
G0/G1/G3 numerical-model coverage.

### Local wear coefficients at actual pressure and sliding speed

`SourcePlasticArchardWear::new_with_local_coefficients` retains separate original
A/B wear claims and indentation-hardness tests while owning explicitly typed
local pressure and irreversible mean-speed coordinates. The native Coulomb
solve supplies actual slip divided by the physical interval. Released motion
cannot replace that speed. Timed wear steps support held approach, maintained
force and finite loading springs; the coupled thermal path supplies its own
actual duration and original interface temperature. Existing source curves and
supported surfaces select k; no trivariate interpolation or wear calibration is
invented. Every body retains its own measured H in the denominator.

Equal local queries share original receipts within a step. Detached/sticking
cells remove nothing without asserting coefficient coverage at zero speed.
Unsupported loaded sliding conditions refuse transactionally. Native compensated
heterogeneous Archard quadrature and geometric recession must close to the same
original per-body inventory. Static coefficients retain their existing fast
path. Temperature continuation keeps the original selected claims, coordinate
ownership and mechanical histories. This is held-condition quadrature requiring
physical refinement, not an inferred wear-regime transition or debris model.

## Implicit endpoint-pressure surface removal

`SourcePlasticArchardWear::advance_wear_implicit` solves the original local
Archard law at the worn endpoint pressure with held approach, maintained normal
force or a fixed loading spring. Each residual reuses the original per-body
hardness/coefficient quadrature, volume/profile consistency checks and native
normal continuation from the exact accepted predecessor. No trial becomes the
next trial's plastic history; no fabricated contact state supplies pressure.

Only nonzero-slip cells are nonlinear unknowns. Pressure/cap coordinates use
the semismooth residual `x - p_native(clamp(x,0,1))/H`, keeping quadrature inside
the native pressure box while retaining the unprojected root equation. Original
source-domain refusals remain explicit. Existing Newton--Krylov iteration and
numerical Jacobian actions obey separate unknown, evaluation and iteration
budgets. Physical pressure and per-body recession equations are independently
gated at the returned endpoint, including a fresh original k(p, speed) query.
Only the accepted quadrature's normal, plastic and parameter-work receipts count.

This is first-order backward-Euler wear with prescribed actual slip and mean
speed at held temperatures. It supplies no friction closure, debris/heat model,
global path-error bound or uniqueness theorem for arbitrary empirical k(p).
The explicit initial pressure guess and existing cumulative physical envelopes
remain binding. G1/G3 tests use independent large-step scalar, maintained-load,
finite-spring and nonlinear local-coefficient equations plus atomic refusals.

## Original hardness exposed by local material removal

`plastic_source::depth_wear::SourceDepthHardnessWear` retains two original
test-qualified H(depth) profiles, the fixed original ordered interface and k_A,
k_B, homogeneous elasticity, complete native contact history, per-body material
recession and inventories in one immutable accepted owner. Only actual removal
advances original material depth. Relative plastic indentation remains entirely
in its native owner and is never assigned to either body. Each cell wears with
its own body's H_i(z_i); the contact pressure cap is min(H_A(z_A), H_B(z_B)).

The first-order held-approach step holds beginning pressure, coefficients and
local hardness during prescribed actual unsigned slip. A native heterogeneous-H
Archard quadrature updates each original inventory once, with compensated volume
closure against retained body recession. Original native recession is followed
by cap refresh, sharing the prepared compliance kernel. Both original continuation
receipts, including their signed parameter work and additional plastic work,
accompany the complete successor; neither parameter work nor removal is labeled
heat. Every continuation obeys the original plastic/footprint limits and the
remaining homogeneous elastic depth after actual wear. Source, arithmetic,
geometry or cancellation refusal publishes no partial history or inventory.

Prepared continuous source profiles avoid source queries during stepping.
External conditions and elasticity stay fixed within each wear interval;
the temperature continuation below updates them between accepted intervals.
The depth owner supplies no layered kernel, coating fracture, annealing, debris
or implicit wear integration; the sliding adapter below supplies native local
Coulomb closure. Physical slip refinement is required as hardness/pressure change.
Synthetic G1/G3 checks cover independent graded-hardness wear integrals and
first-order refinement, separate local denominators, both native work accounts,
constant-profile equivalence in Dense/MatrixFree/FFT lanes and exact no-op
histories. G0/G4 checks cover original claim/test ownership, interior support
holes, negative hardness, actual body-depth limits and late refusal atomicity.

### Native preconditioning through the original depth profile

The same `SourceDepthHardnessWear` owner accepts H(z, alpha) profiles prepared
by `ResolvedDepthHardness::from_j2_accepted` or `from_cyclic_accepted`.
Admission checks the original ordered material card and fixed environment, the
private native-history receipt, actual dimensionless alpha, and identical
selected canonical Young/Poisson claims and values. Equal numerical moduli or a
swapped body profile cannot substitute for original-source agreement.

Each body's validated alpha stays fixed over its explicitly representative
preconditioned column. Removal changes only its exposed depth. The pressure cap
uses the smaller current H(z, alpha), while each body's wear integral and
inventory use its own profile. Existing exact depth integration, cap refresh,
native normal continuation and separate signed work accounts remain unchanged;
there is no new wear law or contact-indentation-to-alpha conversion. A changed
temperature requires new native admission instead of silently retaining an old
constitutive receipt.

Regressions drive native J2 preconditioning into the actual loaded contact,
compare both graded wear depths and inventories with independent quadratic
roots, retain alpha and exact claims at exposed endpoints, verify refreshed
caps and normal work, and reject profiles exchanged between original bodies.

### Further preconditioning on an already worn surface

`SourceDepthHardnessWear::refresh_hardness_profiles` and its `_at_load`
and `_with_drive` variants adopt complete newly validated original H(z, alpha)
profiles without restarting contact or wear. Both ordered bodies retain the
original material/card, exact indentation test and selected claim, native family
and complete cyclic branch identity, fixed environment and declared depth
ceiling. Native alpha cannot decrease. An ordinary fixed-profile counterface
must remain exactly unchanged.

New caps are evaluated at the existing per-body exposed depths. Original
recession, removed volumes, accumulated plastic indentation and work survive;
the prepared compliance operator is shared. The existing native material
refresh applies the requested held approach, maintained force or finite spring
directly and reports any new indentation and signed parameter work. Softening
can reduce pressure and add a dent. Subsequent rehardening raises the admissible
cap without healing that dent or automatically restoring the old pressure.
Failure to support a maintained force refuses the complete successor.

Regressions start with genuine J2 preconditioning followed by contact loading
and wear. They compare held-approach softening against independent indentation,
plastic-work and parameter-work equations, continue wear through a rehardening
profile, retain both inventories, check force and finite-spring work, and refuse
changed source/test/family/depth/environment, decreasing alpha, altered fixed
counterfaces and cancellation. This is endpoint property transfer over an
explicitly representative preconditioned column; it does not import bulk
residual stress, heat or plastic work or certify the intermediate loading path.

### Retained actual sliding during depth/history refresh

`SourceDepthSlidingWear::refresh_hardness_profiles` carries the same original
profile continuation through the existing friction/wear owner. The native depth
owner applies held approach, maintained force or the finite spring directly;
the entire genuine shear state, signed accumulated travel, last actual shear
temperature and original friction source stay unchanged. Refresh introduces no
shear interval, frictional work or material removal.

Before publishing the complete successor, the adapter resolves the original
fixed-temperature friction claims at every actual new loaded pressure. Shared
samples and cell indices accompany the original and successor source identities
and native normal/parameter-work receipt. A valid reference-pressure sample does
not excuse unsupported successor pressure. Late friction refusal publishes
neither the provisional normal indentation nor a partial profile/shear owner;
detached cells require no fabricated zero-pressure claim.

Regressions retain nonzero shear and both worn-body inventories through native
profile softening, perform a genuine reverse sliding step afterwards, compare
all three boundaries with their original native continuation, and refuse a
softened actual pressure outside the pinned friction support while preserving
the full predecessor.

## Mixed-mode JKR normal traction on structural faces

`AdhesiveTractionProfile::{jkr_mixed_mode_displacement,jkr_mixed_mode_force}`
evaluates the original `SourceJkrMixedMode` under its corresponding control and
retains the full mixed-mode identity, ordered normal-source identity and source
authority. Its normal field uses the actual peeled contact radius `a` and the
normal elastic opening: the tensile flat-punch coefficient is
`E*(a*a/R - delta)/(pi*a)`, rather than the pure-normal coefficient derived from
total adhesion energy. Shear energy release is therefore not counted again as
normal attraction. Original source, shear and branch limits still apply,
including the distinct force- and displacement-controlled peeling folds.

The same opaque profile feeds the existing exact annular and polar transfers
and `fs-solid::loads3::adhesive` P1 face projection, retaining signed normal
force, first moments and work on the actual prescribed structural motion.
Tangential traction, coupled elastic storage and subsequent slip/peel evolution
remain with the original mixed-mode owner; this normal-pressure export does not
introduce a self-consistent finite-body contact solve or a new material law.
Focused regressions specify dimensional pressure/load and normal energy release,
source retention, fold admission, thin-ring and affine-work transfer, and native
P1 deformation under shear-dependent pressure at fixed zero normal resultant.
These are numerical-model regression specifications, not experimental validation.

`advance_wear_integrated`, `advance_wear_integrated_at_load` and
`advance_wear_integrated_with_drive` instead solve each original profile's
`integral H(z) dz = k_i * p_begin * abs(ds)` across the exposed affine segments.
The actual path mean H supplies the existing native Archard inventory kernel;
retained per-body recession and volume must still close within arithmetic
resolution. This integrates hardness through the removed material without
requiring slip subdivision solely to resolve that original depth profile.
Beginning pressure and k remain fixed over removal. Pressure redistribution,
yielding and force relaxation still require physical slip refinement.

The force and finite-spring paths apply their requested native boundary at
both recession and newly exposed cap refresh. They retain both control receipts
and both original mechanical work accounts, with no held-approach trial dent.
Maintained-force work is force times total approach change; fixed-drive work is
the spring's released storage. New normal-control methods change the force or
drive while retaining all exposed depths and inventories. An unsupported depth,
unrepresentable removal, mismatched predecessor, unattainable softened load or
late physical refusal publishes no partial successor. Numerical regressions
cover affine-profile force integration, spring relaxation and plastic softening,
work/storage closure, constant-profile native equivalence in all three solver
lanes, zero slip and atomic final-cap refusal.

## Adaptive depth-hardness wear with pressure feedback

`SourceDepthHardnessWear::{integrate_wear,integrate_wear_at_load,integrate_wear_with_drive}`
refines a fixed proportional path of actual unsigned local slip. It compares
one full exact-depth step with two half steps, retaining only the complete fine
history. Existing `WearIntegrationControls` bound local recession, indentation,
approach and pressure error; their pressure tolerance also bounds each body's
original exposed hardness and the native softer-body cap. Depth relative scales
use current-interval physical increments, not old accumulated dents or wear.

Only accepted fine steps contribute both original continuation work accounts,
separate body volumes and pressure-weighted sliding. Endpoint-difference slip
preserves the prescribed total. Finite step/evaluation budgets, representable
increments, original source support and cancellation guard the whole immutable
candidate. Coarse source-support overshoot may be retried only against the
original profile integral; accepted leaves never extrapolate. Invalid fixed
boundary controls and native arithmetic or work-budget failures refuse directly.
These are local error estimates, not rigorous global enclosures or a friction law.

Numerical regressions cover graded-cap feedback and plastic-work convergence,
maintained-force exact-profile integration, finite-spring relaxation with coarse
support recovery, hardness-only refinement, and atomic late refusal. They do not
constitute empirical material validation.

## Native frictional slip with depth or accepted-history hardness

`wear::sliding::hardness::{SourceDepthSlidingWear,SourceHistorySlidingWear}`
pair the complete original hardness/contact/wear owner with native signed shear
history in unchanged cell/tangent order. Their concrete adapters and ordinary
`SourcePlasticSlidingWear` share one original cell Coulomb closure. Each cell
uses its actual beginning normal force p*A, prescribed released body increment,
physical duration and independent diagonal body compliance. Only the norm of
the native irreversible slip increment enters wear. Sticking removes no material;
reversing travel accumulates both actual distances even at zero net signed slip.

Depth wear integrates each original H(z) exactly through removal and retains
both native recession and exposed-cap continuations. Accepted-history wear uses
each body's explicitly mapped H and retains its original single recession
continuation. The requested approach, force or finite spring applies throughout;
all native boundary/work receipts and separate body inventory increments accompany
the complete successor. Normal loading and accepted-field refresh preserve shear.
Initial registration begins zero shear travel without resetting existing wear.

Original friction samples retain pinned claims and the exact held interface
conditions. Equal loaded-pressure queries share one sample; detached cells need
no unsupported zero-pressure claim. Any source, local solve, wear, mechanical,
arithmetic or cancellation failure leaves both predecessor histories intact.
Native friction dissipation, pressure-weighted slip, irreversible indentation
and signed normal parameter work remain separate accounts, without heat allocation
or a whole coupled-step energy theorem.

This is a beginning-pressure split. Refine physical motion when pressure changes
appreciably; cross-cell tangential elasticity and adaptive friction/contact
co-integration are outside this local closure. Synthetic regressions cover
sticking, released versus actual slip, exact graded-depth removal, reversal at
all three boundaries, mapped own-body hardness, retained field-refresh history,
loaded-query sharing, detached cells and atomic late refusals.

## Temperature-dependent hardness through the exposed depth

`SourceDepthHardnessWear::refresh_at_temperatures` and its `_at_load` /
`_with_drive` continuations re-query the original ordered material/interface
sources at independently prescribed body and interface temperatures. Each
original H(T, depth) profile is re-prepared over its full declared support, then
evaluated at that body's retained local material recession. Contact caps use
the softer exposed body; independently sourced E(T), nu(T) and k_A(T), k_B(T)
update through their original owners. Unchanged modulus shares the native prepared
compliance kernel; changed modulus uses its original constructor and rounding.

All three native boundaries re-equilibrate the actual accepted state. Heating
can add permanent indentation; cooling cannot heal it or restore removed
material. Both body inventories and recession fields remain unchanged by the
temperature update. Original signed parameter work, elastic storage, normal
work and irreversible indentation stay in the native continuation receipt.
Force control requires the predecessor and successor to support the requested
force; spring control retains the original finite-spring storage account.

Immutable cards, claims, tests and all other typed coordinates remain pinned.
A same-temperature call still verifies the original cards and preserves source
identity. Source/support, boundary, footprint, arithmetic or cancellation
failure returns no partial successor. Temperatures are supplied by the caller's
thermal owner: this endpoint operation does not create heat, conduction,
thermal expansion or annealing kinetics, or certify an intermediate thermal
path. Synthetic regressions check independently softened exposed profiles,
future exact-depth wear, independent body/interface temperatures, cooling,
no-op identity, force/spring compliance and work, and late atomic refusals.

`wear::sliding::hardness::SourceDepthSlidingWear::refresh_at_temperatures`
continues the complete depth-hardness sliding owner under the same three native
boundaries. After original H(T,z), elasticity and k(T) produce a provisional
normal endpoint, every actual loaded successor pressure must admit the original
pinned mu(T,p) claims. The shared sampler also serves ordinary sliding temperature
continuation; equivalent loaded queries share one source, and detached cells make
no unsupported zero-pressure query. A reference query establishes fixed-coordinate
agreement only and cannot establish coverage for actual loaded cells.

The complete genuine shear history is retained exactly, including signed travel
and the temperature of its last actual shear step. The separately held interface
temperature drives subsequent native friction solves. Refresh removes no material
and creates no shear increment or frictional work. Both body inventories, exposed
depths, native normal parameter work and each requested boundary receipt retain
their existing owners. A late friction-support or cancellation refusal publishes
none of the provisional thermal state.

Independent affine mu(T,p), H(T,z) and k(T) regressions check refreshed traction,
actual slip, separate work and subsequent exact-profile removal, retained histories
under approach/force/spring control and late actual-pressure
support refusal. This remains a prescribed thermal endpoint with a split sliding
interval; temperature evolution and frictional heat allocation belong to the
enclosing physical owners.

## Accepted bulk-history hardness on surface cells

`plastic_source::history_field::SourceHistoryHardnessWear` binds compact accepted
J2/Voce/Chaboche hardness fields to an explicit original cell-to-material-point
map, alongside independently selected fixed-hardness counterfaces. The local
pressure cap is min(H_A,H_B); each body's original Archard integral uses its own
mapped H and actual unsigned cell slip. Local body recession and original volume
inventories must agree within arithmetic roundoff. Prepared native compliance
kernels are retained, including dense and matrix-free operator storage.

Original cards, material identities, exact indentation tests, fixed environments
and selected canonical Young/Poisson claims must agree with the original ordered
half-space sources. Equal numerical elastic moduli alone do not establish this
binding. Native strain history is the only admitted owner of alpha; the ordinary
fixed-hardness admission is unchanged. A successor field retains the same source,
complete cyclic family/branch identity, point count and explicit cell map, and
cannot decrease any accepted alpha. Hardness itself may increase or decrease
according to its independently sourced test. Fixed-source sides remain fixed.

Normal loading, local removal and hardness refresh use the requested native
approach, maintained force or finite-spring boundary. Refresh retains body
inventories, recession and permanent indentation, re-equilibrating the changed
caps with the native signed parameter-work receipt. The complete immutable
candidate refuses on source, mapping, support, physical-bound, budget or
cancellation failure. No return map or source query runs inside contact stepping.

This is frozen external/preconditioning property transfer. The caller supplies
original geometry and a field representative of each mapped material column
through its declared recession bound. Residual stress, plastic displacements,
new elastic kernels and bulk work are not transferred. Bulk and reduced surface
indentation must not own the same deformation or work. `advance_wear` holds
beginning pressure, k and mapped H over one interval; refine slip when pressure
changes appreciably.

`SourceHistoryHardnessWear::integrate_wear` advances a proportional prescribed
unsigned-slip path with adaptive native pressure/recession feedback. Original
mapped hardness, coefficients, point registration and bulk histories stay fixed.
Full/two-half-step comparisons control each body's local recession, native
plastic depth, approach and pressure; only fine physical candidates and their
native work/volume accounts are accepted. The requested approach, maintained
force or finite-spring boundary applies to every trial. Work limits, cancellation
and unresolved arithmetic return no partial successor. Local error estimates are
not global error bounds or a friction law. Regressions compare single-cell
exponential pressure decay and heterogeneous two-cell redistribution with
independent closed forms, tolerance convergence, separate inventories and spring
work.
Numerical regressions cover heterogeneous mapped caps and separate wear,
external softening with retained dent/work, maintained force and spring storage,
fixed counterfaces, and atomic source/mapping/history/control refusals.

### Full mechanical recoil before mapped-hardness removal

`SourceHistorySlidingWear::advance_coupled` uses one retained
`HardnessSlidingCoupling` to register original surface cells with the native
prepared full 2N-by-2N tangential response. Cross-cell and cross-axis recoil
therefore participate in the simultaneous Coulomb stick/slip solve. Original
held-temperature/local-pressure friction samples are shared across identical
loaded queries; every native iteration starts from the same committed shear
history. Only the solved irreversible slip feeds each body's own mapped
hardness and Archard removal. The complete successor publishes shear history,
separate body inventories, recession and native approach/load/spring continuation
together, or refuses without a partial successor.

Only registered sites supply shear reactions. An omitted loaded cell's effect
must already have been eliminated consistently into the supplied response and
released motion; zero wear input there is not evidence of physical sticking.
Beginning pressure is held during the tangential interval, and wear then
re-equilibrates the original normal boundary. The caller refines the physical
interval when pressure changes matter. Existing admission still rejects
unresolved speed/path-dependent friction axes. Friction dissipation, normal
plastic work and signed parameter work remain separate; no heat partition is
inferred.

Regression cases cover the independent mixed stick/slip cross-cell oracle in
two tangent frames, separate own-hardness removal and full work reconstruction,
diagonal reduction under all three normal boundaries within native numerical
tolerances, and atomic registration, solver-budget, late-wear and cancellation
refusals.

## Full-stick vector traction transfer

The explicit vector queries in `normal_patch::traction::sectors::vector`
carry the same mixed-mode JKR disk's original shear efforts as well as its
normal pressure. Mindlin's circular full-stick field is
`q_i(r)=T_i/(2*pi*a*sqrt(a*a-r*r))`
([Mindlin 1949, equations 76 and 78](https://cybra.lodz.pl/Content/6930/vol_16_No_3.pdf)).
The immutable profile retains canonical shear from its original equilibrium;
ordinary normal JKR and Maugis sources carry exactly zero shear.

Sector forces and all first moments integrate the singular field analytically.
The existing tensile flat-punch centroid is cached once per ring and shared
with the shear calculation; angular factors are shared by all three traction
components. Complete-grid publication checks the full force vector and every
first moment under the caller's absolute norm gates. Cancellation and refusal
leave caller output unchanged. Normal-only APIs retain their original behavior.

Local component order is x shear, y shear, normal. Vector affine work includes
all translation and gradient components, and the wrench includes each sector's
in-plane shear couple. No moment is divided by a possibly zero normal force.
Original source identity, authority, applicability and control-dependent peeling
admission persist. This exports the selected reversible circular full-stick
model; partial slip, finite-body equilibrium and a new fracture law are outside
this transfer. Torsional compliance remains with the separate original source.

`AdhesiveTractionProfile::jkr_torsion_elastic` exports the original
`SourceJkrTorsionContact` response only on a fresh untwisted-to-elastic path.
It refuses angles beyond the source's critical twist and any plastic increment
or loss; no evolved lumped history is accepted as a local slip field. The
fixed-area source's radius, identity, authority and mode-III release screen
remain binding. The circular elastic field is
`q_phi=-4*G_bar*phi*r/(pi*sqrt(a*a-r*r))`, whose resultant torque is the original
resisting moment `M=-16*G_bar*a^3*phi/3` about the local normal. Polar point
queries require angle; the radius-only vector query refuses nonzero torsion.
Normal-only queries retain the same original JKR pressure.

Torsional force and first moments integrate the edge singularity analytically,
using the original flat-punch centroid and a positive polynomial in the
factored edge-root difference. Stable angular second moments retain narrow
sector work. Complete-grid checks recover zero net shear and the nonzero
canonical first-moment pair `m_yx=M/2`, `m_xy=-M/2`. This adds no quadrature,
per-sector allocation, local plastic-slip approximation or new contact solve.

The vector regressions specify dimensional Mindlin fields and quarter-disk
moments, rigid and general affine work, complete-grid resultants, one-ULP edge
rings, tangential rotation, zero-shear and finite-gap limits, and atomic refusal.
Torsion regressions cover the independent circular field and quarter-disk
loads, fresh elastic admission, one-ULP edge rings, narrow sectors and central
disks, original source torque, and independent `M*omega` affine power.

## Source-owned orthotropic sliding on actual Hertz footprints

`SourceThermalEllipticCoulomb::evaluate_hertz_patch` composes the original
`SourcePointContact` with the native `EllipticHertzSlidingPatch`. Both owners
must retain the same complete ordered interface and input authority. The normal
owner supplies the actual Hertz force, two semiaxes and original normal receipt;
its area-equivalent reporting radius never substitutes for an elliptical axis.
The footprint direction is supplied by geometry independently of the current
objectively transported material texture. Normal model identity, selected
friction claims, uncertainty and usage receipts survive the composition.

The primary friction temperature must equal the original normal interface
temperature. Explicit additional A/B temperature-axis roles read the two actual
bulk source states, including unequal temperatures. The full query schema is
checked before replacing placeholders. Nominal source pressure remains an
explicit supplied coordinate, distinct from normal peak or average pressure.
Both original static/kinetic principal pairs refresh atomically. Native retained
slip, texture and last finite-step temperature are unchanged; the instantaneous
patch law uses the current texture, while the candidate history keeps its own
original source/frame identity.

For pure translation, declared speed axes use the actual slip norm and accepted
path coordinates remain fixed. This uniform-source entry refuses a speed-dependent
source with nonzero spin because one centre speed cannot represent distributed
local slip; the resolved entry below handles that physical field explicitly.
Speed-independent sources retain the native joint translation/spin integral,
analytic radial reduction and bounded cancellable angular quadrature. Zero
indentation returns no footprint and exactly zero wrench; it does not assign a
fallback radius or bypass source/control admission.

This is a uniform-condition instantaneous gross-slip response, not a force or
velocity trajectory solve. It does not evolve distributed path memory, resolve
spatial temperature variation, select static capture, or allocate heat. The
native normal loss and tangential physical power remain separate. The normal
sample's work remains its original instantaneous-power-times-duration quantity,
not an integrated normal path. The caller accepts the candidate sources only
with its complete mechanical/thermal step.

Six focused native G1/G3/G4 integration groups pass: both-surface thermal
coefficient changes and original mixed wrench, independent rank-one Hertz spin
moment and indentation scaling, exact actual-speed translation, transported
texture/footprint covariance, unloaded admission, and transactional source,
geometry, schema and late-cancellation refusals. Existing numerical/source
owners are compiled directly in the focused harness; this is not full-workspace
or measured-material qualification.

### Local-speed source queries across spinning Hertz contact

`SourceThermalEllipticCoulomb::evaluate_hertz_patch_resolved` composes the same
normal and ordered material/source admissions with
`ResolvedEllipticHertzPatch`. Every original principal claim is queried at the
actual local speed `|u + omega J r|`; the native original associated ellipse
then supplies local traction. Each canonical pressure node retains its location,
velocity, pressure weight, actual law and both original usage-receipt bundles.
No centre or RMS coefficient stands in for the spinning patch. The actual
transported texture remains independent of the normal footprint direction.

Before integration, two source probes admit a conservative entire-footprint
speed interval using the maximum semiaxis. This can conservatively refuse a
narrow ellipse rather than let quadrature miss an out-of-domain edge. Those
probes are identified separately from physical pressure nodes. Every declared
speed axis is replaced by actual local speed; accepted path coordinates,
separate A/B bulk temperatures, interface temperature, nominal source pressure,
selected claims and authority retain their original meanings. Hertz pressure
weights never replace a nominal source-pressure coordinate. A spin variation
that cannot be represented at the current translational speed refuses.

The report contains the normal response, native force/torque/physical-power
integral, load and power residuals, envelope probes and bounded local receipts.
No node is promoted to a global source checkpoint: accepted native slip,
temperature history and cumulative path do not advance. Zero indentation keeps
no footprint and no quadrature nodes, while still admitting original sources.
Local law work is capped by the supplied native evaluation budget, plus two
envelope probes; cancellation polls extend through each original source refresh.
Normal, source, budget, allocation and cancellation failures return no partial
response. This remains instantaneous gross sliding with uniform external
conditions, no distributed memory, static capture, heat allocation or local
thermal solve. Neither envelope probes nor small work/load residuals certify
spatial convergence; the original cheaper uniform-law path remains available.

Three new G1/G3/G4 source integration groups independently reconstruct the
linear-speed Hertz force and second-moment spin torque, check every local speed
and source receipt with unequal bulk temperatures, transport anisotropic texture
through an arbitrary frame rotation, and exercise entire-footprint source
refusal, unrepresentable spin, budget failure, late cancellation, exact retry,
foreign identity and unloaded admission. All nine Hertz source integration
tests pass through the original source owners in the focused native build.

## Low-Tabor adhesion with evolving-area elastic microslip

`normal_patch::dmt::mindlin::SourceDmtMindlinContact` retains the original
DMT-M normal source and resolves an explicitly requested constant Coulomb
coefficient from the same ordered interface and physical query. Both original
bulk states determine the native Hertz--Mindlin compliance. The existing
analytic `HertzMindlinContact` owns growing/shrinking contact, nested scalar
reversals, elastic shear storage, partial slip and gross sliding. Only the
original Hertz repulsive pressure enters its capacity; zero or tensile net
normal force can coexist with finite shear. No adhesion datum is replaced by
zero to pass the nonadhesive source wrapper.

Simultaneous affine indentation and scalar shear use the original exact-work
average effort and optional scalar body compliance. Allocation-free probes
reuse the native analytic response/solve without constructing history; final
candidate construction still checks the original memory ceiling. The original
DMT potential supplies normal work and its stable piecewise analytic
`mean_force_between`, including the equal-endpoint limit. Adhesive normal
storage and native friction heat remain separate; neither is counted twice.

Signed finite endpoint indentations retain the exact positive-area interval
of the original affine normal/shear path. For contact duration fraction f, the
native active solve receives f times released shear travel and f² times scalar
body compliance; returned mean force uses f and its actual-travel tangent uses
f². Heat and storage changes remain unscaled. Entry/exit metadata includes both
the contact duration and normalized interval, preserving tiny durations when
event endpoints round together.

Zero-load gap drift is advanced in chronological order. Departure releases
native shear memory through physical microslip work; reentry adds unstrained
material after the actual gap motion. Gap attraction supplies only the original
DMT conservative normal force/work, with zero real area and zero shear capacity.
Initialization can retain an original signed gap checkpoint. Fully attached
paths keep the original native solve. Original DMT applicability limits, exact
source/checkpoint identity, fixed external property coordinates, numerical
representation, input/force/iteration budgets and cancellation remain enforced.
Normal mechanics, step/rate limits, finite-rotation transport, heat partition,
JKR partial slip, finite junction shear strength and shear-induced peeling
remain with their declared physical owners. This is the decoupled scalar
Hertz--Mindlin approximation on the DMT repulsive disk, not a general adhesive
friction model.

Nine G1/G3/G4 source regression groups cover independent zero/tensile-load
Cattaneo forces and radial tractions, evolving-area history and unloading heat,
adhesion-dependent normal work and force-controlled area, exact mean force,
explicit contact/gap decomposition, full release/flight/recontact, independent
DMT potential work, initial/equal-gap attraction, original evidence and atomic
source/domain/cancellation refusals. The native changing-load/path owner's
26 tests pass in a focused original-source Rust build with actual `fs-math`,
including seven executed signed-gap groups. Source adapter/tests parse with
the pinned Rust formatter; the source-bound contact suite and full workspace
build are not claimed by that limited run.

## Source-bound JKR adhesive rolling

`normal_patch::adhesive::rolling::SourceJkrRollingContact` obtains its reduced
radius, elastic modulus, work of adhesion and attached contact radius from the
original `SourceJkrSphereContact` response. The Dominik--Tielens small-shift
rolling stiffness therefore remains finite at zero or tensile normal force
while the original JKR branch remains attached. Authored critical displacement
and small-shift applicability limits are explicit; adhesion energy alone does
not determine the irreversible rolling threshold.

The original `fs-tribo` rolling law owns bounded elastic contact memory,
recoverable storage, analytic mean moment and nonnegative rolling loss. Exact
source, normal-state and rolling-control identity bind the accepted history;
foreign history and invalid trials refuse without mutation. This scalar,
fixed-axis, fixed-normal-state law does not transport memory under finite
rotations, evolve contact area, partition heat or model shear-induced peeling.
Regression groups cover zero/tensile-load stiffness, threshold/reversal work,
subdivision, source/history mismatch and atomic refusal.

## Source-bound JKR bonded torsion

`normal_patch::adhesive::torsion::SourceJkrTorsionContact` retains the original
JKR attached response and both original bulk shear moduli. It supplies
`K_phi = 16 G_bar a^3/3`, with `1/G_bar = 1/G_a + 1/G_b`, at zero, compressive
or tensile normal resultant. An explicit critical twist and small-angle ceiling
select the shared tribology owner's lumped elastic/plastic continuation.
No tensile-load cutoff, Coulomb coefficient or universal yield angle is inferred.

The independent authored ceiling on `G_III/W`, evaluated at critical stored
twist using `G_III = 4 G_bar a phi_c^2/pi`, screens the frozen-area approximation.
It is not a bound on area error or a mixed-mode Griffith solution, particularly
near a normal fold. Normal JKR storage, reversible twist storage and irreversible
twist loss remain distinct; the diagnostic release estimate adds no energy or
heat channel. Complete source, normal state and controls bind history. Changed
geometry/source/calibration and unsupported limits refuse without mutation.
G0/G1/G3 tests independently add unequal bulk compliances, retain tensile-area
resistance (one-quarter zero-load stiffness at force pull-off), reconstruct work,
exercise reversal and reject foreign history and excessive mode-III release.

## Relaxed-area axisymmetric adhesive torsion

`SourceJkrMixedMode::evaluate_torsion_displacement_controlled` extends the
existing conservative Griffith owner to prescribed normal approach and twist.
The original two shear moduli give `1/G_bar=1/G_a+1/G_b`. Radius stationarity of
normal elastic storage plus `8 G_bar a^3 phi^2/3 - pi W a^2` gives
`E*(delta-a^2/R)^2 + 8 G_bar a^2 phi^2 = 2 pi W a`. The response reports the
actual relaxed area, signed normal force, applied torque, separate reversible
energy terms, I/III release, equilibrium residual and reciprocal condensed
normal/twist stiffness. Positive torque enters storage; the receiver's resisting
couple has the opposite sign. Original material, geometry, small-scale-yielding
and authority checks remain effective. Existing shear envelopes bound the rim
displacement/radius and mean absolute circumferential traction.

The larger radial local minimum ends at a radial fold for negative approach.
At positive approach the zero-opening edge `a=sqrt(R delta)` binds first and
is explicitly distinguished from detachment. Zero approach has no finite ideal
fold. Bounded monotone solves retain distances near folds and solve the original
quartic near zero approach, where the ideal twist limit diverges. Unresolved
arithmetic refuses. No post-fold landing, closed-crack continuation, partial
slip, mixed-mode toughness fit, irreversible loss or heat is inferred.

`AdhesiveTractionProfile::jkr_torsion_equilibrium` consumes this original
equilibrium to construct the changed normal pressure and resisting torsional
traction. Existing exact sector first moments and solid P1 projection retain
the torque and affine work without inventing tangential resultant force.
Focused regressions exercise unequal-modulus intensity oracles, pure-normal
reduction, area shrinkage, coupled energy derivatives, reciprocal tangent,
twist work including normal/surface relaxation, both physical boundaries,
near-zero conditioning and original applicability refusals.

### Work-consistent relaxed-area torsional paths

`SourceJkrMixedMode::torsional_discrete_path` supplies normal force and torsional
moment together on the original radius-relaxed I/III potential. Symmetric
polynomial differences and the secant of radius stationarity retain reversible
work without subtracting endpoint energies or integrating with quadrature. The
analytic endpoint tangent differentiates the original implicit equilibrium;
coincidence returns the original efforts and half its condensed stiffness.
Finite equilibrium residuals remain visible in the work residual.

Admission encloses the entire straight normal/twist path using both extreme
approaches at maximum absolute twist, plus the maximum-radius corner at minimum
absolute twist. This catches opening-edge excursions between attached endpoints
and includes area growth during twist reversal. Every original source and
small-scale applicability screen remains active. A conservative box that cannot
establish attachment refuses and may require caller subdivision; a curved
inertial trajectory with overshoot requires separate admission. Neither a fold
nor the closed-crack opening edge is crossed. These are floating-point screens,
not certified error enclosures, a partial-slip law or a detachment continuation.

`prepare_torsional_discrete_path` retains an immutable source-bound endpoint for
repeated Newton proposals. Only accepted trials yield successor endpoints;
public diagnostic responses cannot replace material or contact state. An
uncached path uses at most five source queries, a prepared changed trial at
most four, and coincidence none; all are allocation-free and poll cancellation
before source queries. G0/G1/G3/G4 regressions in
`tests/adhesive_torsion_equilibrium.rs` cover independent normal/torque work,
reversal/subdivision, endpoint derivatives, one-ulp increments, original source
identity, path-boundary refusals, cancellation and a reversible rotor consuming
the public path/tangent API. No new material calibration, irreversible loss or
heat partition is introduced.

### Coupled normal/twist motion with native mobility

`torsion::motion::JkrTorsionalMotion` advances approach and twist together under
the original relaxed-area I/III discrete gradient. The complete reciprocal
positive native mobility maps force and torque to their respective coordinate
accelerations; its cross terms are retained. Diagonal mobility normalization
gives a dimensionally consistent two-by-two Newton system. The analytic original
path tangent supplies its Jacobian. Bounded damped continuation refuses a
numerically unresolved mobility or nonpositive symmetric inertial tangent;
these are local numerical screens, not global uniqueness or continuum stability
certificates. Held native projection, fixed material and temporal refinement
remain necessary assumptions.

Separate physical bounds cover duration, both coordinate increments, both
rates, original/discrete/equivalent external efforts and actual source-query
counts, including rejected proposals. The original endpoint is cached in sealed
source/mobility/policy state. The complete constant-acceleration quadratic path
is screened through its coordinate extrema, including reversals hidden from
the endpoint segment. Its enclosing normal/twist box retains the original
fold, opening-edge and material/geometry checks and bounds source force/torque.
Both the native trajectory endpoint and the source endpoint are enclosed when
the admitted nonlinear coordinate residual is nonzero. These conservative
floating-point screens may require subdivision; no post-fold or partial-slip
state is inferred.

An accepted phase returns positive resisting impulse and its time moment,
original reversible contact work, full-mobility kinetic change, held external
work and independent source/inertial residuals. No irreversible loss or heat is
invented. Cancellation, source refusal, a work limit or failed balance returns
no successor. `rebind_projection` authenticates the old owner and preserves the
exact source endpoint, coordinates, clock and step count while rebinding native
mobility and rates. Its projected kinetic repartition is diagnostic, not work;
the actual mechanical owner must separately audit body momentum and energy.

Focused tests in `tests/adhesive_torsion_equilibrium/motion.rs` compare coupled
motion against an independent point-force RK4 reference, check time reversal,
full mixed-unit kinetic work and impulse moments, exercise hidden intrastep
twist-boundary excursions and inertial ambiguity, and verify bounded refusal
and projection continuity without changing the original source history.

### Original-source temperature continuation of torsional motion

JkrTorsionalMotion::continue_at_temperature admits a sealed original normal
held-indentation refresh and its complete mixed-mode successor at the exact
accepted approach and twist. Independent bulk and interface temperatures,
selected source claims, geometry and every original applicability envelope are
retained. A pure-normal refresh alone cannot establish attached torsional
contact: the successor is evaluated under its own original I/III source and
must pass strict attachment and both effort limits. An unsupported original
claim, foreign source/control, lost attached state or exhausted work allowance
returns no successor.

The immutable continuation preserves both rates, complete native mobility,
numerical policy, clock and step count. It replaces only the authenticated
source and cached original response. The signed normal elastic, torsional
elastic and surface-energy changes jointly supply parameter work, including
temperature-driven area relaxation. Pure-normal refresh work is never
substituted for this loaded contact's storage change. No mechanical impulse,
time increment, dissipation, heat or entropy law is inferred; this endpoint
split does not establish stability along an unspecified temperature path.

The accepted old endpoint is reused. One canonical normal-witness query and
one original successor torsional query share the existing motion allowance;
the continuation itself allocates nothing. Four regressions in
tests/adhesive_torsion_equilibrium/temperature.rs exercise live-history transfer,
independent full-potential work, independently prescribed temperatures and
pinned claims, exact no-op/reversible cycles, torsional stability and effort
refusals, original claim-domain loss, cancellation and query limits.

## Prescribed torsional loading and explicit radial-fold release

`mixed_mode::torsion::loading::JkrTorsionalLoading` follows the original
source's fixed-approach I/III equilibrium under prescribed twist. It returns the
first attached boundary and unused angular travel, retains reversible work on
loading/unloading/reversal, and never crosses a source envelope to reach an
ideal fold. Endpoints and zero twist on reversal enclose every radius; the
original monotone/convex radius screens and monotone twist screens cover the
whole accepted segment. Bounds are floating-point screens, not interval proof.

The work-only part of the existing factored discrete potential is shared with
the dynamic path owner. It retains small work without subtracting large
endpoint energies, and reaches a marginal endpoint without inverting its
singular tangent. A cached original endpoint makes each continuation use at
most two source equilibrium queries; cancellation and the declared work budget
apply before those queries. No new constitutive model or root search is added.

`detach_at_fold` accepts only a sealed radial-fold endpoint at negative
approach. The original stationarity and zero-curvature equations imply
`U_fold = E*a*(delta^2/3 + a^4/(5*R^2)) > 0`. At held coordinates this
mechanical potential becomes an explicit retained release account. No heat
fraction, rigid-body impulse, crack speed or radiation split is inferred.
A positive-approach opening edge is not a detachment instability. Detached
history retains its release under subsequent twist, cannot release twice, and
cannot silently rebond. All candidate state is immutable until accepted.

Five regression cases cover both signed folds and independent fold-energy
elimination, torque quadrature and reversible work, radius expansion on
reversal, the distinct opening edge and zero-approach case, tiny work, budget
and identity refusals, cancellation and exact retry. Native Cargo execution
remains unverified in the resource-constrained shared environment.

## Permanent normal indentation with retained cell shear layers

`normal_patch::FiniteGapPlasticLayerContact` composes the original pressure-saturation
normal owner with fixed cell registrations of `ThirdBodyLayerContact` and the
existing `PreparedTangentialContacts` full mechanical response. Each layer uses
extensive coefficients for one complete grid cell. Its actual normal load is the
accepted local pressure times cell area; unmapped cells have no layer shear in
this composition. Scalar and tensor layer laws retain their original elastic,
plastic, Maxwell and Kelvin histories.

Normal approach, prescribed-force and finite-spring updates use the original
normal solvers and keep every shear history. A held-normal shear interval uses
the complete two-axis/cross-cell compliance, original layer temperatures and one
shared physical duration. Every solver trial starts from the accepted state;
iterative sweeps do not accumulate fictitious strain, elapsed time or heat.
Normal state and immutable owner/matrix data are shared between shear candidates,
and ordinary same-owner admission uses pointer identity before deep comparison.

The resulting checkpoint owns permanent normal indentation and signed permanent
shear together. Native normal storage/plastic work, reversible layer storage and
plastic/Maxwell/Kelvin shear loss remain separate. Per-cell forces and actual
resolved motion retain the original full-matrix work audit. The summed shear
force and `sum(x F_y-y F_x)` spin moment are work conjugate to rigid patch
translation and rotation in the fixed grid frame.

All registered layers must be compressed during shear. A normal update that
opens a layer with recoverable shear storage refuses without changing the
accepted checkpoint; a separate physical release/transfer owner is required.
Opening with zero shear storage preserves permanent slip. Normal and shear
updates are explicitly split at fixed registration and layer geometry. The
half-space owner supplies normal indentation while the independent thin layers
supply shear; this does not establish combined bulk J2 yielding, pressure-driven
shear strength, moving contact registration, wear removal or a thermal evolution
law. Normal endpoint receipts still do not infer work along an unspecified load
path.

`tests/finite_gap_plastic_layer.rs` specifies a complete elastic matrix oracle
that distinguishes cross-cell recoil from diagonalized coupling, patch
force/spin work, indentation/unloading plus tensor plastic reversal with
independent normal and shear work, force/spring boundary continuity, and atomic
opening, registration, late-cell and cancellation refusals. These are numerical
integration regressions, not measured material calibration.

### Retained plastic-layer coefficient continuation

The fixed-registration `FiniteGapPlasticLayerContact` also accepts explicit successor
normal and shear coefficients through `refresh_from`, `refresh_from_at_load`, and
`refresh_from_with_drive`. These operations compose the existing native material
continuations; they introduce no temperature-field solver or fitted material law.
The normal owner re-equilibrates directly from accepted indentation/recession
history under held approach, maintained resultant, or the original held loading
spring. In particular, force/spring continuation does not first run an artificial
fixed-approach plastic step.

The layer update is a **fixed-retained-strain coefficient substep**. It preserves
elastic slip, signed permanent slip, and every ordered Maxwell strain exactly,
while rebinding their admitted constitutive owner. Changing stiffness can change
spring force at fixed strain; this operation does not claim a new absolute shear
equilibrium at fixed external displacement. The next positive-time shear interval
uses the full prepared mechanical response to solve recoil and physical evolution.

`FiniteGapPlasticLayerRefreshAdvance` reports the native signed normal parameter
work, normal plastic work, and boundary work separately from each layer's signed
`coefficient_free_energy_change_j` and their compensated sum. The latter is the
difference of the old/new layer potentials at the retained strains; changing
Kelvin viscosity, yield force, or relaxation times contributes no stored potential
by itself. It is not dissipated heat. A thermal source must independently own its
caloric/entropy balance and any refinement of the coefficient path.

Continuation requires identical cell registration and prepared mechanical
response, compatible native strain domains and Maxwell branch correspondence,
and the original normal geometry/datum. A normal refresh that opens a mapped cell
is refused if either its old or new layer potential has positive storage.
Partial layer transfers, normal candidates, incompatibility, and cancellation
never alter the caller's accepted state. Physical regressions cover tensor
softening/cooling without plastic healing, independent potential and subsequent
shear-work accounting, maintained-force stiffening without fictitious indentation,
held-spring work, and refusal of opening with retained shear energy.

### Retained translation/twist loading apparatus for plastic shear layers

`normal_patch::PlasticLayerShearDrive` adds a physical three-coordinate loading
spring to the original finite-gap plastic/layer contact owner. Translation and
infinitesimal twist use conjugate coordinates
`q=[u_x,u_y,l*theta]`, `w=[F_x,F_y,M/l]`; a full reciprocal positive-definite
stiffness retains translation/twist coupling. The authored spin length is a
coordinate scale, not a material fit. Its stiffness must transform by congruence
when that scale changes.

The spring is integrated by its exact quadratic-potential midpoint relation.
Elimination adds `2*A*K^-1*A^T` to the original simultaneous contact response
and adds the retained spring extension to released motion. The matrix is
prepared once using the existing factorization and bounded contact owner.
There is no outer nonlinear solver, diagonalized recoil or second material
return map. All layer trials borrow the same original history and physical
interval; accepted spring, normal and elastic/plastic/Maxwell/Kelvin histories
form one complete candidate. Normal approach/load/spring substeps retain every
shear/apparatus coordinate and the original opening-energy refusal.

Receipts distinguish actual stage work, polarized loading-spring potential
change, original layer storage and physical losses, and signed work transferred
to the caller's original body response. That last account is
`sum(F*(C_body*F-du_body_free))`; it is neither heat nor invented body storage.
A stationary stage can release spring energy into actual plastic/viscoelastic
flow. Native normal plastic work remains separate. Complete physical work and
spring force balance must close before publication.

The fixed tangent registration, supplied body-response validity and explicit
accumulated small-rotation bound remain binding. This adds neither a moving
material grid, apparatus inertia, ideal force control, temperature prediction
nor calibrated friction. The body and thermal owners must jointly accept their
own motion and heat transactions. Four G0/G1/G3/G4 regressions specify an
independent uncondensed seven-unknown equilibrium, held-stage relaxation and
cyclic reversal, spin-length congruence, and atomic normal/opening/domain/
owner/cancellation refusals.

## Simultaneous normal, vector-shear and torsional adhesion

`mixed_mode::combined` equilibrates one original circular full-stick JKR area
under normal approach, two shear displacements and twist. Its potential adds
the original translation and torsional elastic terms to the original normal
and surface terms. All four work-conjugate efforts and the full reciprocal
4-by-4 relaxed tangent follow from that same radius-stationary potential.
Vanishing twist and vanishing shear retain the existing source responses and
their tangent blocks exactly.

The existing ideally brittle, mode-independent Griffith choice and decoupled
isotropic-halfspace, circular/perimeter-averaged assumptions remain explicit.
The original normal geometry/material checks still apply. Combined nominal
screens use the triangle bounds `|u|/a + |phi|` and
`8*Gstar*|u|/(pi*a) + 2*Gbar*|phi|` against the original displacement and
mean-shear/yield envelopes. These are not singular-edge slip certificates.
No partial-slip law, material default, fitted toughness, irreversible loss or
post-instability continuation is inferred.

The bounded, allocation-free radius solve keeps all original dimensional
coefficients in compensated arithmetic before normalization. It solves a
positive stationary minimum and a positive root offset without inverting a
vanishing radial tangent. Coefficient-side opening admission distinguishes a
closed crack even when rounded radius subtraction has the opposite sign.
Ambiguous fold or opening signs refuse; a generic marginal response additionally
requires zero original dimensional stationarity and curvature. Original
surface, normal, shear and torsional storage and finite radial residual remain
separate diagnostics.

`combined::path` supplies a symmetric discrete gradient of the same complete
potential and an analytic 4-by-4 endpoint derivative. Factored polynomial
differences and the radial-stationarity secant preserve small work without
quadrature or subtraction of endpoint energies. Sealed prepared endpoints need
zero original queries at coincidence; uncached paths require at most five.
Shared coordinate-box admission checks both approach extremes at maximum shear
and twist, encloses radius growth during reversal, then applies the original
normal and joint nominal envelopes. Folds, opening edges and singular secants
refuse. The motion owner supplies its actual quadratic trajectory extrema to
this same admission.

Five source regressions specify simultaneous-force/potential agreement, exact
pure-mode reductions, all sixteen relaxed derivatives and frame covariance,
combined applicability limits, and closed-opening refusal. A kernel regression
retains coefficient perturbations below binary64 resolution on both sides of a
fold and rejects a rounded-opening counterexample. Six path regressions cover
independent point-force work, subdivision/reversal, all sixteen endpoint
derivatives, one-ULP work and sealed caches, reversal-driven area expansion,
pure-mode limits and an unsafe interior opening edge. Rust test execution
remains unverified in the resource-constrained shared environment.

### Coupled normal, shear and torsional source dynamics

`JkrCombinedMotion` advances `q=[approach,shear1,shear2,twist]` and their
physical rates against the original jointly relaxed adhesive disk. A reciprocal,
resolved positive 4x4 native mobility retains every normal/shear/twist cross
term. Diagonal square-root normalization separates metre and radian units;
fixed Cholesky factors supply the mass metric, and a bounded analytic Newton
solve retains the nonsymmetric original discrete endpoint tangent.

Each accepted phase reports the original reversible storage change, equivalent
applied work, projected kinetic change, their residuals, and conjugate effort
impulses plus first time moments. The full constant-effort quadratic trajectory
must remain within one attached original branch and the joint rim-strain,
traction, coordinate, rate and effort budgets. Interior turns enter the same
source box even when both endpoints coincide. The conservative box and resolved
inertial-tangent screen can require physical step refinement; they are not
global uniqueness or interval-error certificates.

The immutable owner and sealed cached endpoint bind source, full mobility and
numerical policy while retaining clock and step count. Proposals allocate no
scratch, and cancellation or refusal leaves accepted history unchanged. This
inherits the circular ideal bonded full-stick approximation: no independent
Coulomb clipping, slip loss, heat, bond nucleation, temperature transfer or
finite-geometry reset is inferred.

`tests/adhesive_combined/motion.rs` specifies independent physical mass/work
checks, point-force ODE convergence and reversal, tangent-frame covariance,
the original normal/torsion limit, combined hidden-turn refusal and atomic
inertia, budget, source and cancellation guards.

## Prescribed normal loading with retained rolling memory

`normal_patch::adhesive::rolling::SourceJkrRollingContact::advance_normal`
continues the original attached JKR approach at held rolling angle. The same
material and interface sources, reduced radius, critical shift and small-shift
limits remain authoritative. Canonical contact radius changes rolling stiffness
and yield moment through the original `a^(3/2)` law while the complete
double-double elastic/plastic history survives. Immutable source receipts are
shared rather than copied on every proposal.

Original exact JKR path work and signed rolling spring-energy change have
separate accounts. A shrinking patch returns spring energy to the prescribed
normal controller; it does not create rolling loss or heat. Targets below the
attached fold or outside the original small-shift envelope refuse without
publishing a successor. Focused cases in `tests/adhesive_rolling.rs` exercise
normal-load dependence, tensile attachment, unloading after yield, reversible
and subdivided paths, and rejected history/geometry changes. This remains a
prescribed, one-way normal-area approximation: reciprocal mixed-mode rolling
equilibrium, detachment, temperature changes and frame transport are not supplied.

## Explicit rough-surface adhesive populations

`normal_patch::adhesive::asperity::SourceJkrAsperityContact` sums a declared,
finite population of independent spherical JKR asperities at a prescribed
nominal separation. Every bin retains its original source, radius, height,
positive multiplicity and separate attachment history. Loading and unloading
therefore give distinct area and force responses; never-touched summits do not
inherit a neighbour's tensile branch. Signed force, true solid contact area,
Hertz repulsive contribution, tangent, original surface/elastic storage,
prescribed work and localized jump releases remain separate. The summed real
area and repulsive load can feed an explicitly selected junction-shear law.

This is a finite-population Fuller--Tabor approximation, using the original
JKR branch and work owners. Greenwood (2017), DOI
`10.1007/s11249-017-0938-1`, sections 1, 1.1 and 3, describes the superposition,
history and summed jump-loss construction and its physical limits. Heights,
curvatures and quadrature weights must be supplied; no Ra-to-adhesion conversion
or Gaussian distribution is inferred. Nonoverlapping, elastically independent
asperities and local parabolic geometry are assumptions. The authored area
fraction screen does not certify those assumptions. There is no background
elastic interaction, patch coalescence, plastic flattening, shear evolution,
finite-range attraction or inferred heat conversion. Moderate Tabor values can
change approach hysteresis even when the attached JKR branch is useful.

The original ordered source must agree across all bins. Fixed arrays admit at
most 256 bins, cancellation is checked between original bounded source calls,
and proposals allocate no scratch or source clones. All branches publish
together only after every bin succeeds. `tests/adhesive_asperities.rs` covers
single-source recovery, staggered attachment/pull-off, independent dimensional
force/area/energy/tangent sums, mixed curvature, tensile-contact shear capacity,
closed-cycle work, path subdivision, bin partition, height-reference covariance
and source/envelope/cancellation atomicity. These are numerical regressions,
not calibration of a measured rough surface.

## Explicit viscous adhesion in thin planar bridges

`SourcePlanarCapillaryBridge::with_no_slip_squeeze_flow` explicitly selects
leading-order Newtonian Reynolds resistance for a thin, parallel, impermeable
planar gap. It uses the original sourced viscosity and actual fixed-volume wet
span, integrates the positive resistance analytically along each constant-rate
gap path, and supplies the exact derivative of the resulting mean force.
`BridgeStep::bulk_viscous_dissipation_j` remains separate from surface storage,
topology release and contact-line friction; `work_on_liquid_j` includes the bulk
loss. Source refresh retains the selected model and resolves updated viscosity.
Slender-gap, lateral Ca/We, Reynolds, momentum-diffusion and whole-path
absolute-pressure bounds refuse unsupported motion, including cavitation-risk
states and topology changes. No microscopic moving-contact-line regularization,
finite-width flow, fluid inertia or thermal recipient is supplied.

G1 tests reconstruct forces from the Reynolds pressure field and time
integration; G3 checks path subdivision, reversal and viscosity refresh; G0/G4
check identity/domain/cancellation atomicity. The existing compliant load-line
consumes the same total work-conjugate force without a second fluid solver.
The native `fs-couple` capillary transaction exports the bulk viscous loss
separately and includes it exactly once in its coupled body/surface energy
balance. Its regressions cover a dissipative prescribed gap cycle and
capillary-driven body motion with reciprocal impulses.

Reference: Shim et al. (2019), section 3.5, equation (3.1),
https://pmc.ncbi.nlm.nih.gov/articles/PMC6528685/.

## Adhesive rolling through attachment and separation

`normal_patch::adhesive::rolling::events` retains the original JKR normal
source, rolling calibration and sealed branch history across junction lifetimes.
Prescribed normal travel delegates branch selection and smooth work to the
original `advance_monotone`; attached rolling uses the original return map.
At separation the retained spring first reaches the actual displacement
spinodal radius. Its remaining storage leaves as a separate nonnegative release,
while signed stiffness work and normal snap release keep their own accounts.
Normal release, rolling release and plastic rolling loss accumulate separately
with compensated arithmetic. Detached angular travel stores no preload, and
reattachment starts stress-free without erasing the accumulated energy accounts.

All successors are immutable proposals. The source and critical-shift/radius
applicability screens apply at the event itself, including when the requested
endpoint overshoots it. Repeating a detached endpoint cannot release energy
twice. The source remains the prescribed-normal-area approximation; it adds no
reciprocal rolling-area equilibrium, body impulse, temperature evolution or
inferred destination for outgoing energy. G1/G3/G4 cases in
`tests/adhesive_rolling/events.rs` specify independent spinodal release formulas,
fresh recontact, subdivision, weak-work retention and atomic input refusal.

## Retained bonded torsion through attached normal loading

`SourceJkrTorsionContact::advance_normal` continues the original attached JKR branch at prescribed indentation while holding its complete loaded twist history. Radius and both shear moduli remain source-owned. Original normal contact work and signed torsional-stiffness work have distinct ports; neither becomes plastic heat. The independent critical-twist calibration and mode-III release/adhesion ceiling survive the update, and the ceiling is checked again at the changed area. Immutable normal receipts are shared through `Arc` rather than deeply copied per proposal. A foreign state, below-fold target, applicability violation or arithmetic refusal publishes no successor.

This is an explicit prescribed-area, homogeneous-twist approximation. It does not replace the separate relaxed I/III equilibrium owner or claim reciprocal normal effort, stress-free annular recruitment, separation, thermal feedback or moving-frame transport. Three new source integration groups cover tensile loaded continuation and cubic energy return, subdivision/sub-ULP history, continued yield, source identity and changing-area applicability refusal. These groups were written and formatted but were not compiled or executed in the constrained session; the underlying seven production torsion unit tests passed.

## Calibrated torsion through separation and fresh recontact

`normal_patch::adhesive::torsion::events::SourceJkrTorsionEvents` retains the original normal material source, critical-twist calibration and mode-III/adhesion applicability ceiling across attachment, loaded separation and recontact. Normal branch thresholds and smooth work remain owned by the original JKR solver. Before detachment, the original torsion continuation takes the retained homogeneous twist to that prescribed mode-I fold radius; the remaining spring storage is outgoing mechanical release, distinct from normal snap and plastic twisting loss. At a_s^3 = pi W R^2/(8 E*), retained twist release is (pi/3)(Gbar/E*) W R^2 phi_e^2, or 1/36 of its value at zero normal force. The implementation delegates this evaluation to the original torsion owner.

The sealed lifecycle retains separate double-double cumulative normal-release, torsion-release and plastic-loss accounts. Detached angular travel creates no contact work or future preload. Recontact starts an unstrained spring, retaining previous energy accounts. Zero angular travel authenticates a marginal attached state; normal continuation at the exact fold owns detachment. Identity, applicability or arithmetic refusal publishes no successor.

This keeps the prescribed-mode-I, homogeneous-twist approximation. It does not locate a coupled I/III fold, recruit stress-free annuli, assign heat destinations or create body impulses. Five G1/G3/G4 integration groups cover independent fold-energy formulas, fresh recontact, exact thresholds/overshoot/subdivision, weak history/work and refusal. Pinned formatting and recursive syntax/module resolution passed; these cross-crate integration tests were not compiled or executed under the existing unavailable remote runners and shared memory/disk limits.

## Sourced temperature continuation of loaded angular contacts

`rolling::temperature` and `torsion::temperature` consume the original sealed
JKR thermal refresh at held indentation and angular coordinate. Admission
checks the complete original source and canonical endpoint, attached branches,
zero normal actuator work, exact approach, unchanged geometry/envelope/range,
and original ordered material/interface cards. The same queried normal owner
supplies the new attached area, adhesion and bulk elastic response.

Rolling refreshes its original W/E* spring; bonded torsion refreshes both bulk
shear moduli and reruns its declared maximum G_III/W screen. Critical shift or
twist and all approximation ceilings stay fixed; their thermal validity remains
an explicit calibration responsibility. Complete double-double spring/angle
history survives. The report keeps original and refreshed owner identities,
normal endpoints, and separate normal/angular storage and signed parameter
work. No mechanical angular increment, plastic loss, snap or heat is introduced.
The refreshed source bundle moves into the successor without another deep copy.

Six focused integration cases cover independently manufactured bulk/interface
temperature laws, no-op and exact round-trip memory, subsequent reverse yield,
wrong owner/state/endpoint/control, original query domains and material order,
and renewed rolling/torsion applicability refusal. Formatting/parser checks
passed; these new cross-crate cases were not compiled or executed in the
resource-constrained session. This is attached-endpoint continuation, not a
thermal-path stability, reciprocal mixed-mode or caloric entropy model.

## Complete angular lifecycle histories through temperature continuation

The rolling and torsion `events::temperature` owners carry an attached lifecycle
through the original sealed held-coordinate material refresh. All accumulated
normal snap, released angular spring and plastic angular loss accounts retain
their exact compensated values. The original attached law preserves full spring
and angle history and supplies the signed normal/angular parameter-work report.
No completed event is repriced and no storage change is relabelled as loss.

The admitted refreshed contact seeds subsequent unstrained junctions; it is not
re-admitted at an unrelated zero-indentation operating point. Ordinary normal
separation and recontact retain their original owners and use the refreshed
material response. Detached temperature updates refuse because this endpoint
operation cannot choose a thermal branch event. Four new focused integration
cases cover prior separation/recontact and yielding, continued loaded release,
fresh junctions and atomic foreign/control/detached refusal. Parser and format
checks passed; cross-crate execution remains unverified in this session.

## Coupled normal, vector shear and twist through temperature changes

`mixed_mode::combined::motion::temperature` continues the original four-coordinate
I/II/III motion at held approach, both elastic shear coordinates and twist. The
original sealed normal thermal refresh authenticates independent bulk/interface
queries and pinned source selection. Its normal-only energy change is not used
as the work of the loaded combined contact: the original combined successor
relaxes one common radius and rechecks stable attachment, material/geometry
applicability and all four conjugate effort limits.

Complete mobility, rates, budgets, time and step count remain unchanged. The
cached original endpoint plus a canonical normal witness and one successor
combined query supply separate normal-elastic, tangential-elastic, torsional-
elastic and surface-energy changes. Their compensated sum is signed external
parameter work, with an independent total-storage residual. No motion, impulse,
heat, dissipation or intervening temperature-path stability is inferred.

Four focused integration groups independently reconstruct the complete potential,
retain nonzero chronology and resumed motion, recover shear-only/twist-only
limits, preserve exact no-op/round-trip states, reject lost combined equilibrium
when the normal model still admits, and check source/control/effort/budget and
cancellation refusals. Pinned formatting and parsing passed; these cross-crate
tests were not compiled or executed in the resource-constrained session.

## Objective combined adhesion through native projection changes

`JkrCombinedMotion::rebind_projection` preserves the original shared-radius
I/II/III source and accepted chronology while rebinding its complete native
four-coordinate mobility and rates. The existing checked tangent isometry
rotates only elastic vector shear. Normal approach and relative twist remain
unchanged; a common material spin or tangent gauge change does not integrate
a fictitious shear chord, advance physical time or initialize a new bond.

The sealed old response is cached. Unchanged coordinates need no source query;
changed shear components need one original strict point admission. Original
rate, effort and source-applicability bounds still apply. Complete reversible
storage and the sum of absolute normal/shear/torsion/surface storage defects
must satisfy the original energy tolerance. No component cancellation creates
an unreported work channel. The projected kinetic-energy difference is
diagnostic only: the native geometry owner must independently authenticate
actual body momentum, total kinetic energy and integrated pose travel.

The four new integration groups cover dense mixed-unit metric/tangent/work
covariance and subsequent dynamics, independent five-native-coordinate kinetic
repartition, common material spin and changing-normal transport, and refusal/
retry for identity, rates, mobility, effort, exact storage and cancellation.
Pinned formatting, recursive Rust parsing and scoped whitespace checks pass;
the integration groups are authored but uncompiled and unexecuted because the
full dependency build remains blocked by workspace disk and memory limits.
This source operation supplies no pose path, contact migration, slip, release,
material refresh, impulse, work or heat.

## First failure under simultaneous prescribed shear and twist

`combined::loading::JkrCombinedLoading` continues the original common-radius
I/II/III contact at held normal approach along
q=[delta,lambda*u1,lambda*u2,lambda*phi]. The signed dimensionless load factor
scales explicit metre/radian directions. A bounded scalar preparation solve
locates the first radial fold or opening edge without branch scanning or
inverting a vanishing tangent. It exposes numerical radius brackets and
original stationarity/curvature residuals and tolerances; this is not an
interval certificate. The existing response assembly remains the sole owner
of forces, four stored energies and source admission.

The source-owned history supports loading, unloading and sign reversal. Radius
decreases with absolute load, so the endpoints and cached zero-load state
enclose the complete admitted path. Original radius and joint nominal
shear/twist screens remain active, including when source applicability ends
before the ideal mathematical limit. The accepted prefix returns unused load
travel explicitly. Fixed-size states and reports and the cached preparation
avoid a new root search or redundant zero-load query on each ordinary step.

Prescribed work is a factored difference of the original normal, shear,
torsional and surface potentials, independently checked against total endpoint
storage. A separate irreversible operation admits release only from the sealed
radial-fold state at negative approach. The complete released potential stays
an explicit unresolved mechanical transfer. Opening-edge limits and folds at
nonnegative approach cannot authorize a separated landing. Detached histories
retain their release and do not rebond when loading reverses. No dynamic
impulse, heat fraction, partial-slip or thermal-path law is inferred.

Three production scalar-kernel tests were compiled and executed successfully
with the pinned Rust compiler and retained original fs-math library: a
manufactured simultaneous fold and stationarity check, competing boundaries
and pure-mode limits, and cancellation/probe/iteration bounds. The test wrapper
imports the actual production kernel directly without replacement equations
or stubs. Four additional source integration groups specify independent
four-store work/release, force-plus-torque quadrature and reversal, opening/fold
competition and pure-mode reductions, and source/identity/budget/cancellation
refusal with retry. Those four integration groups remain uncompiled and
unexecuted because the full dependency build is resource-blocked. Pinned
formatting, recursive parsing and scoped whitespace checks pass. The narrow
kernel execution does not establish whole-crate or native integration success.


## Temperature continuation of combined adhesive loading and failure

`mixed_mode::combined::loading::temperature` continues the original proportional
shear/twist loading owner through an authenticated held-indentation normal-source
refresh. Approach, both shear coordinates, twist, load factor, directions, solve
controls, accepted step count and accumulated released energy remain fixed.
Original ordered material claims, independent bulk/interface temperatures,
geometry and applicability envelopes retain their authority.

Attached continuation recomputes the first fold/opening boundary and the actual
common-radius endpoint under one shared evaluation budget, including the old
normal witness, preparation probes and endpoint. Lost equilibrium or a newly
exceeded boundary refuses without clamping, detaching or publishing partial
history. Exact no-op refresh preserves the cached fold response and state.
Changed-source detached continuation needs no hypothetical attached preload;
it remains usable when heating destroys every attached equilibrium, and cooling
cannot rebond it or erase prior release.

The four signed normal, shear, twist and surface storage changes sum to explicit
external coefficient work and are checked independently against total storage
change. This endpoint update supplies no caloric heat, mechanical impulse,
thermal expansion, dissipation or stability claim along an unspecified thermal
path. Cancellation and source, history or budget refusal return no candidate.
Five focused source integration groups cover independent potential reconstruction,
new failure limits, no-op/round-trip history, detached branch loss, source and
control refusals, and a shared evaluation-budget boundary. Formatting/parser and
whitespace checks passed; these groups were not compiled or executed because the
required constellation sibling checkouts and remote build runners were absent.


## Physical-time prescribed combined adhesive loading

`mixed_mode::combined::loading::timed` places the original proportional loading
path on an explicitly prescribed affine load-factor schedule. Its sealed ramp
retains the exact original mechanical step, accepted history and first-boundary
stop. No additional constitutive query is needed to locate the event: the
accepted load fraction determines its timestamp with compensated arithmetic.
An explicit absolute seconds tolerance gates the exposed rounding discrepancy;
an interior timestamp collapsing onto either requested endpoint refuses instead
of relocating the event. The untraversed time and load remain visible.

An outward request from an existing boundary stops at the initial time. Holding
the same boundary load consumes its positive held interval without another
arrival. Reversals retain the original zero-load radius extremum, while detached
history traverses the prescription without work, release or reattachment.
Constant-cost clock sampling preserves the original endpoint and boundary loads;
sampling the untraversed prescription does not authorize an attached state.
Source, history, clock, budget and cancellation refusals publish no candidate.

The caller owns chronological continuation and explicit separation. This
prescribed ramp supplies no inertia, impulse, automatic release, conduction,
rebonding or material-derived quasistatic timescale. Five focused integration
groups cover signed and exact-endpoint event times, reversal extrema, held and
outward fold requests, detached tails, collapsed/rounded clocks, source budget
and cancellation. Formatting/parser and whitespace checks passed; integration
compilation/execution remains blocked by the missing constellation siblings and
unavailable DSR/RCH runners in this environment.

## Analytic primitive narrowphase dispatch

`primitives` (bead `frankensim-mujoco-robotics-k6d9k.15`) dispatches the
`fs-query::primitives` pair kernels through a symmetric 6x6 route table.
`route(a, b)` classifies every pair as `Analytic { max_contacts }`,
`GeneralConvex` or `NoContactModel` (plane-plane). `collide` validates the
query and orders the pair canonically: by shape rank first; two shapes of the
same kind by size, then by pose. It then runs the kernel and flips the result
when it swapped the arguments. `collide(B, A)` therefore returns the exact
bitwise mirror of `collide(A, B)`: the normal and second tangent are negated
and the witnesses swapped. Pairs without an analytic kernel are refused as
`NeedsGeneralConvexRoute`, and plane-plane as `NoContactModel`. Dispatch never
allocates. `ContactQuery::tangent_hint_world` (a mecanum or omni roller axis,
for example) sets the first tangent of every contact. Without a hint,
plane-capsule contacts use the capsule axis and all other contacts use the
default axis.

No claims: there is no friction, solver, broadphase, warm start or persistence
across steps. The contacts are nominal geometry. Integration tests cover rigid
motion invariance over 10,000 poses per analytic pair (count, depth, normal,
position and witnesses to 1e-12), exact swap symmetry, the frame law on every
contact, and oracles built independently of the kernels: signed distance,
support points, golden-section segment distances, zonotope depth and
world-frame SAT. They also cover these regressions: parallel capsules, a
capsule through a box centre, a flat cylinder cap on a tilted plane,
coincident sphere centres, the 8-point octagon manifold, crossed edges, and a
capsule lying on a box face. A resting four-plate stack keeps its 4 + 8 + 8 + 8
manifold under 1e-13 pose noise with less than 1e-12 jitter.
`tests/primitive_narrowphase_alloc.rs` counts heap allocations per thread and
finds none.

## Opt-in `primal_proximal` (`Estimate` authority, soft-normal associated-cone)

- `fs_contact::primal_proximal` provides a unified `condim in {1, 3, 4, 6}` primal Newton / Hager-Zhang CG solver with MuJoCo cost-comparison warmstart gating (`PrimalProximalReceipt::warmstart_accepted`, falling back bit-identically to unconstrained `qacc_smooth` whenever `initial_qacc` does not strictly lower the initial primal objective), translated-cone contact adhesion (`PrimalContact::adhesion >= 0`, shifting the friction budget to `||f_T / mu||_2 <= f_n + adhesion` while explicitly reporting passive pull in `PrimalProximalReceipt::total_adhesion_pull`), closed-form rank-`(dim - 1)` elliptic cone Hessian factors, dense/sparse incremental rank-1 Cholesky updates (`MAX_DOWNDATE = 32` cancellation guard for `f64`, `8` for `f32`, `10 * U_quad > L_flops` refactor gate, adaptive cone folding), 3-tier safeguarded linesearch, and opt-in `primalnoslip` proximal friction tightening (`R_F -> 0`, retaining soft `R_N > 0`).
- **Default referee preserved (non-associated vs associated duality)**: Exact non-associated Signorini-Coulomb (`fs_contact::frictional_multicontact::solve_frictional_contacts`) remains the default `f64` referee solver. Associated-cone primal optimization is strictly opt-in, carries `NumericalKind::Estimate` / `ColorRank::Estimated` (`estimator = "fs-contact::primal_proximal"`, `model_form = "soft-normal associated-cone"`), and induces normal dilation `d_normal ~ mu * ||jar_T||` on sliding contacts (`audit_normal_dilation_discrepancy` quantifies this discrepancy directly against the non-associated referee).
- **No-claim boundary**: `primal_proximal` does not mint `Verified` or `UniqueImpulses` authority, does not eliminate normal dilation on sliding associated-cone contacts, and enforces hard elliptic cone membership `||f_T / mu||_2 <= f_n` via max-scaled tangent norms, diagonal Jacobi equilibration for badly scaled `condim = 6` rolling coefficients, and `solve_elliptic_qcqp_scaled`.

## Soft-constraint impedance, material combination, manifold culling, and islands (`impedance`)

- `fs_contact::impedance` (`#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic `fs_math::det::{sqrt, pow}`) provides MuJoCo-class regularized contact-parameter helpers:
  - `SolverRef` (`Standard { timeconst_s, dampratio }` with optional `refsafe` `2 * dt` floor, or `Direct { stiffness, damping }`, plus `from_mj_array`), `SolverImp` (5-parameter `C^1` piecewise power-sigmoid `d(|r|)` clamped to `[1e-4, 1 - 1e-4]`), `make_impedance` (mass-scaled compliance `R = max(min_r, ((1 - d) / d) * diag_approx)`, spring-damper `(k, b)`, speculative and penetrating `aref_normal`, and `aref_tangent`), `point_contact_diag_approx`, and `joint_space_diag_approx`.
  - `ContactMaterial` (`condim`, 5-tuple `friction`, `priority`, `solmix`, `solref`, `solimp`, `margin_m`, `gap_m`), `ContactPairOverride` (`<pair>`), `FrictionMix::{Max, Geometric}`, and `combine_contact_materials` (exact priority dominance, `solmix` blending, `includemargin = margin_m - gap_m`).
  - `cull_contact_manifold` (deterministic deepest-first normal-aligned near-coincident deduplication + greedy farthest-point spread down to `max_contacts`) and `discover_contact_islands` (deterministic union-find partitioning coupled dynamic trees and constraint edges into `ConstraintIsland`s).
- **No-claim boundary**: All impedance outputs describe regularized soft-constraint approximations (`Estimate` authority), not certified contact separation or exact non-associated Signorini-Coulomb complementarity. Invalid/non-finite parameters refuse atomically via `ImpedanceError`.

## Barrier-free Augmented Lagrangian IPC (`ipc_al`, `feature = "ipc-al"`, `[M]` Moonshot)

- **Claim (within admitted linear-motion domain)**: Opt-in barrier-free AL normal contact (`mu = omega^2 * m_min`, `scale = 0.9^cexp * mu`, `dd = g_raw - lambda / mu < 0`), midsurface CCD for 2D/3D cloth/shell (`delta_cap <= 1 mm`, flex radii never subtracted from CCD gap), physical-radius standoffs for circular 1D DER rods (`r1 + r2` rod-rod, `r` rod-geom), deterministic `BTreeMap` seam deduplication retaining all duplicates for CCD, order-independent per-vertex warm start (`flexvert_lambda`, `flexvert_conage`, `flexvert_engaged`), lagged regularized Coulomb friction with 1D rod axial twist coupling (`tau_twist = -sgn * r * ((e_hat x n) . f_t)`), and FMA-free conservative advancement CCD (`<= 32` iters, `<= 80%` gap closure per outer step, `same_body`-only mean removal). Pure safe Rust (`#![forbid(unsafe_code)]`), no `HashMap`/`HashSet`/`RefCell`, no FMA.
- **Explicit `[M]` No-Claim Boundary**:
  - Not part of the default certified `fs-contact` workspace contract; requires explicit `--features ipc-al`.
  - No certification for vertices attached to nonlinearly rotating parent joint chains (`Hinge`, `Ball`, `Free`, `CustomNonlinear`) or free vertices beneath jointed trees (both refused via `IpcAlError::UnsupportedParentJointChain` / `FreeVertexUnderJointedTree`).
  - No exact non-smooth Coulomb stick-slip complementarity or adjoint-uniqueness claim (friction is lagged, viscously regularized `Estimate`-grade damping for `DiscreteMetric`).
  - No initial-interpenetration repair claim (`g0 <= 0` fails closed with `IpcAlError::InitialInterpenetration`).
  - Default length/frequency/slip constants (`1 mm`, `3 mm`, `5e7 s^-2`, `1e-3 m/s`) are metre-scale defaults for mm-thick flexes at 1–2 ms timesteps; no automatic scale-invariance claim without rescaling `IpcAlConfig`.
  - Active-set overflow fails closed with `IpcAlError::ActiveSetBudgetExceeded` (never silently truncates).


## Multi-bearing indeterminate support redistribution (`support_balance`, `frankensim-physika-uplift-root-0vyf4.6`)

- `fs_contact::support_balance` (`#![deny(unsafe_code)]`, deterministic `fs_math::det::sqrt`) implements Davis--Yin 3-operator splitting minimizing residual bearing bending energy `0.5 * sum_b ||M_b(f)||^2` about each bearing's joint-stiffness centroid subject to exact 3D Coulomb friction cones `K_{mu_j}(n_j)` (`C_1`, closed-form Euclidean projection guarding `s == 0`) and exact 6-DOF rigid-body resultant force and torque conservation (`C_2`, twice-orthogonalized modified Gram--Schmidt nullspace projection).
- **Bearing-scale determinacy short-circuit:** For `<= 6` bearings, linear independence is checked on bearing-aggregated normal wrench columns (so a 3-leg tripod with 4-point foot patches short-circuits in `0` iterations with `SupportBalanceStatus::StaticallyDeterminate`).
- **Determinism & zero-alloc warm path:** Canonical lexicographical contact sorting + fixed sequential reduction make output bitwise-invariant to input permutation; caller-owned `SupportBalanceWorkspace` performs `0` heap allocations on warm calls; `Cx::checkpoint()` is polled every 16 iterations.
- **No-claim boundary (`NumericalKind::Estimate`):** Redistribution selects a minimum-bending feasible rigid-support distribution and reports `max_cone_violation_ns` directly on post-`C_2`-projection impulses; it does not model true deformable foundation compliance.

## Continuous-time swept moving-solid BVH & exponential-drag tracer transport (`swept_solids`, `frankensim-physika-uplift-root-0vyf4.12`)

- `fs_contact::swept_solids` (`#![deny(unsafe_code)]`, deterministic `fs_math::det` + `fs_math::decay::decayed_fraction` + `fs_math::{next_up, next_down}`) provides:
  - `subdivide_rotation_chords`: adaptive `<= 15°` SLERP rotation-chord subdivision (`cos_min < 0.99144486` => `ceil(24 * acos(cos_min) / pi)` uniform chords) with exact arc-sag AABB inflation and **sphere-spin elision** stripping rotation from spherical leaves so fast-spinning spheres never generate false curved-chord hits.
  - `SweptSolidScene`: flat preorder escape-index BVH over arc-sag-expanded swept body AABBs + propagated `OrientedSlab3` thin-axis secondary slabs + watertight exact-volume Plücker triangle mesh raycast (`SweptTriMesh`) + `birth_substep..retire_substep` mid-frame shard life windows.
  - Multi-contact local-frame departure tracking (`MAX_TRACER_CONTACTS = 4`), static-wall pinch guard, embedded-start outward reverse-cast recovery, typed `TracerOutcome::Trapped` on pinch overflow, and ULP-safe surface separation `separated(point, normal, skin)` valid up to `|point| = 1e9 m`.
  - Unconditionally stable `integrate_stokes_drag_exact` matching the analytical exponential relaxation ODE to `< 1e-13` across `dt / tau in [1e-9, 1e6]`, continuous two-branch `unwrap_euler_xyz`, zero-alloc `compact_active_tracers`, and mass-conserving `QuarticDensityGrid3` splatting.
- **Explicit coupling no-claim boundary (`Color::Estimated`):** Particle-solid transport is explicitly one-way coupled (solids deflect tracers; tracers exert zero back-reaction force on solids unless coupled externally). Ambient fluid velocities come exclusively from a caller-supplied `VelocityField`.

## Post-step leaf-center thin-sheet anti-tunneling recovery (`thin_sheet_recovery`, `frankensim-physika-uplift-root-0vyf4.5`)

- `fs_contact::thin_sheet_recovery` (`#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, deterministic `fs_math::det` + `fs_blake3::DomainHasher`) provides an explicit opt-in post-stabilization geometric containment guard against tunneling through zero-thickness static triangle sheets (`StaticThinSheet`) and moving kinematic thin panels (`MovingThinPanel`):
  - **Leaf-level swept crossing:** Operates per convex leaf (`ThinSheetBodyLeaf`) using `fs-rep-mesh`'s `DualWindingMeshBvh` (watertight `ray_triangle_exact_volume` strict-positive `t > 0` crossings) with flat preorder escape-index sheet BVH pruning and `is_thin_collider` gating so thick-body scenes pay zero sweep overhead.
  - **Support projection & multi-pass concave-corner recovery:** Projects crossed leaves back onto the incident side by `s = support_local(R^T(-n)) · R^T(-n) + margin`, strips only closing normal velocity relative to the sheet/panel while preserving tangential sliding and angular spin, resolves acute concave dihedral troughs over up to `max_corner_passes` (default `6`, with 2-plane active-set projection and final-pass prefix clamping), and shape-casts moving-panel pushes against `StaticObstacle`s so a moving gate cannot crush a body through a static wall.
  - **Zero warm-step allocations & explicit energy receipts:** Caller-owned `ThinSheetRecoveryWorkspace` performs `0` heap allocations on warm substeps, polls `Cx::checkpoint()` per body batch, and books every joule of stripped/imparted kinetic energy (`total_kinetic_delta_j`) and gravitational potential shift (`total_potential_delta_j = -sum m g · dx_recovery`) into a BLAKE3-bound `ThinSheetRecoveryReceipt`.
- **Explicit no-claim boundary (`NumericalKind::Estimate`):** `thin_sheet_recovery` is an `Estimate`-authority post-step geometric containment guard, NOT a certified spacetime non-intersection theorem (`crate::certified_ccd`). It does not claim certified global non-penetration across arbitrary nonlinear rotational trajectories or deformable meshes.

## Geometry-Scaled Tolerances, Scale-Free Inertia Floor & Direct Patch Reaction Records (`frankensim-physika-uplift-root-0vyf4.4`)

- `fs_contact::speculative::{GeometryTolerances, slender_velocity_iterations_override}` derive thin-part slop `clamp(0.02 * h_min, 1e-12, 1e-4)` m, speculative distance `min(h_min, 5e-3)` m, and per-island slender-sheet sweep elevation (`20` sweeps when `max_half_extent > 50 * inner_radius`).
- `fs_contact::frictional_multicontact::{InertiaTraceFloor, compute_inertia_scale_with_floor, island_inertia_scale_with_floor, mobility_inertia_scale_with_floor}` preserve `InertiaTraceFloor::MujocoMinVal` (`MIN_INERTIA_TRACE = 1e-15`) as the default on `FrictionalContactConfig` (preserving exact MuJoCo parity) while offering opt-in `InertiaTraceFloor::ScaleFreePositive` (`> f64::MIN_POSITIVE * 1e6`) for micro-scale MEMS/watch islands (`<= 1e-18 kg·m^2`) across both cold and warm-started island solves.
- `fs_contact::frictional_multicontact::{ContactReactionRecord, PatchReactionPointInput, toi_lever_arm_world, distribute_patch_friction_normal_weighted, build_patch_reaction_records}` extract converged direct solver impulses (`lambda_n * n + lambda_t * t`), compute exact TOI lever arms `p_hit - (com0 + f_toi * delta)`, distribute patch friction strictly in proportion to each contact point's normal impulse (`sum_k lambda_{n,k} == 0 -> [0.0; 3]`, zero heap allocations), and sort canonically for bitwise permutation invariance.


