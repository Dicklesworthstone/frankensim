# fs-wing — CONTRACT

## Ground fixed in world coordinates

`LiftingSurfaceConfig::ground_frame = GroundFrame::World` interprets `ground`
as a fixed world-space plane. Each window transforms it using the accepted
shadow pose, including the offset between the body's geometry origin and CG.
The prepared image system, chordwise circulation shares, strip downwash and
bound-midpoint velocities refresh together. The default `GroundFrame::Body`
retains the prescribed body-frame plane.

The plane is sampled at the **start** of the window and frozen during its
coupled solve. Moving ground geometry therefore has a first-order explicit
time error; the existing input JVP/VJP are exact for this discretization.
This does not claim midpoint geometry, a changing wake direction, an unsteady
wake model or the full Wright Flyer migration. Endpoint ground crossings
refuse through the existing image-law admission, with no clearance floor.
Continuous collision detection remains the contact owner's responsibility.

Geometry factors and row buffers belong to transient state workspaces, never
shared mutable component state or checkpoints. A failed or cancelled refresh
cannot become a valid cache hit; warm proposals reuse all storage. The model
identity distinguishes the two ground frames.

Alternatively, `LiftingSurfaceConfig::world_ground = Some(WorldGroundPlane { .. })`
(mutually exclusive with `ground`) re-poses the world plane at the step midpoint
`(pos_mid_w, q_mid)` with optional C¹ cubic minimum panel clearance floor/band
(`clearance_floor_m == 0.0` refuses at/below the plane; non-finite clearance is
always refused). It adds exact `GroundPlane::image_horseshoe_velocity` mirror
terms atop the precomputed free-air chordwise row ratios into lazily sized
transient workspace buffers (`0` bytes when unused, `0` warm allocations when
active), differentiates ground-plane motion through shared axis-aligned centered
differences so `jvp` and `vjp` remain exact algebraic transposes, and binds all
`WorldGroundPlane` parameters into `identity_words`. `lifting_surface_component`
checks altitude and rotated-CG equivalence against fixed-plane solves, input
tangents and their transpose, zero warm allocations through a climb, replay
and refusal recovery, and first-order lift-impulse refinement.

Bead: frankensim-wf-root-guzez.5.3.1 (E4.2-i, Wright Flyer program).
Spec: COMPREHENSIVE_PLAN §5.2 (ROUND 6 steady state). Conventions:
frame-conventions-v1 (frd body axes).

## Purpose and layer

L3. Coupled multisurface lifting-surface aerodynamics. E4.2-i ships the
WeissingerLLinear machinery: multisurface horseshoe-panel layout (both
wings, both canard planes, verticals; ≥2 chordwise rows where hinge
moments matter), influence assembly at the three-quarter-chord control
points, one deterministic dense LU with a condition estimate per solve,
Kutta–Joukowsky strip forces per surface. E4.2-ii adds the nonlinear
section closure (fs-airfoil datasets vs induced alpha, warm-started
safeguarded iteration, branch identity).

## Public types and semantics

- `Panel { surface, a, b, ctrl, normal, width }` — bound vortex a→b at the
  quarter chord, control point at three-quarter chord, unit normal.
- `flat_surface(...)` — rectangular n_span×n_chord layout builder.
- `solve_weissinger_linear(panels, freestream, rho) -> SolveReport
  { gamma, condition_est, surface_lift_n, total_lift_n, total_force_n }`.

- `images::CertifiedGround` + `solve_weissinger_ground` — the exact
  vortex-image system across the certified flat plane (mirrored corners,
  a/b swapped, mirrored-stream trailing legs); admissible ONLY inside the
  FlatnessCertificate bands (cross-linked with fs-flyer::prelaunch;
  `ground-uncertified` otherwise); `aircraft-below-ground` refusal.
- `nonlinear::solve_nonlinear` — the production force path: strip-level
  section closure vs TRAILING-SHEET induced alpha, warm-started
  safeguarded relaxation, branch identity, enforced operator-reuse rule.

The certified-ground solve requires finite freestream speed and positive
finite physical density; malformed values refuse as `freestream-invalid`.
Circulation remains independent of that uniform density, while all physical
force components and surface lifts scale with it. Unrepresentable forces
refuse as `aerodynamic-load-unrepresentable` rather than publishing nonfinite
loads. The image battery checks both this scaling and density/overflow refusal.

### Density in unsteady aerodynamic reduction

`rom::assemble_a1_lti` and `A1Lti::dc_direct` require the operating fluid's
uniform density in kg/m³. The full-order model retains that density beside
its output operators. Kutta–Joukowsky lift and hinge moment scale with density;
the inviscid circulation operators and reduced-time lag rates do not. The
shared-basis reduction and existing scheduler carry these dimensional outputs
through unchanged, so a density schedule needs no extra lag state. The Wright
reference campaign passes the same `DEC17_AIR` density to the model and referee.

Nonpositive/nonfinite density and unrepresentable physical outputs refuse as
`a1-density-invalid`. This remains a frozen, uniform-density, circulatory model:
varying viscosity, compressibility, spatial stratification and apparent mass
are not inferred from this input. G3 tests in `rom_battery` establish density
scaling of every physical output, transient history and independent steady
solve in free air and with ground images; `romsched_battery` checks held-out
density interpolation and frequency response in the shared reduction basis.
The reference-density operator digest remains unchanged.

### Complete circulatory force vectors

`SolveReport::total_force_n` and `NonlinearReport::total_force_n` expose all
three body-frame components [N] of the existing Kutta–Joukowsky reduction,
`sum(rho * gamma_j * (velocity_j cross (b_j - a_j)))`. Linear free-air,
certified-ground and nonlinear solves accumulate the streamwise and lateral
components alongside the existing lift reduction. `total_lift_n` and
`surface_lift_n` retain their negative body-z meaning; they are not wind-axis
lift magnitudes. The new vector's z component is assigned directly from
`-total_lift_n`, preserving that exact projection and the existing scalar
multiplication and accumulation order.

This makes vertical-fin sideforce and canted-wing loads available to linear
solve consumers without reconstructing circulation forces. It adds no
allocation or extra influence solve. The vector includes only the represented
circulatory force; profile drag, thrust and weight belong to their existing
owners, and this report adds no separate induced-drag model. Each solve retains
its existing choice of incident velocity, wash and circulation closure.

The historical nonlinear entry points measure incidence and trailing-sheet
induction in the global body xz plane. Arbitrarily oriented nonlinear sections
use the explicit section-frame entry points described below; reporting a full
force vector alone does not select that model. Ground-image rotation invariance
is asserted only for rotations preserving the certified horizontal plane.

`tests/force_vector_battery.rs` supplies physical regressions for signed
vertical/canted linear loading, rigid-rotation covariance of circulation and
force, force perpendicularity to uniform incident flow, ground-plane-preserving
rotation, and the analytic `q*S*cl` force projection under explicit local flow
and wash for a constant section coefficient of either sign.

### Circulatory spatial wrench and local-flow hinge loads

`wrench::CirculatoryWrenchAccumulator` streams accepted panel circulation and
the corresponding local incident velocity into an `fs_ga::Wrench`. Density
and moment origin are fixed at construction; all geometry, velocities and the
origin share one Cartesian frame. Each panel contributes
`F = rho * gamma * (V cross (B - A))` at the bound midpoint and
`M = (midpoint - origin) cross F`. The full bound segment retains swept,
canted and vertical loads and all three moments. Uniform or per-strip flow
uses the same API, without allocation on success, ownership reconstruction or
an additional aerodynamic solve. Insertion order and native Vec3 arithmetic
are retained.

Malformed geometry, nonfinite circulation/flow and unrepresentable panel or
accumulated wrenches refuse with `circulatory-wrench-invalid`; a failed add
leaves the accumulator unchanged. These are circulatory loads only: profile
and induced-drag models, section couples and apparent mass retain their own
owners. This force assembly does not extend the nonlinear section-plane model.

`hinge::hinge_load_with_incident` accepts one local velocity per panel in the
full geometry, retaining the coupled solution's wash, gust and rigid-motion
effects on selected hinge surfaces. It projects each panel's checked wrench
onto the hinge axis, then adds the existing section couples as free vectors.
The uniform entry point shares this owner while retaining its original scalar
projection/sum order and frozen golden.

Three wrench tests establish per-panel zero incident-flow work, six-component
bit parity with the previous native propulsion loop, shifted-origin moments,
rigid-frame/coadjoint transport and atomic refusal. The seven-case hinge
battery includes nonlinear local-wash/gust loading, an independent panel
quadrature, a live uniform-flow counterexample, origin shifts and uniform
bit equality. These and the unchanged nonlinear/continuation/oscillation
batteries pass in a 29-test native numerical-source run; this is not a full
workspace or frontend qualification.

### Spatially varying strip inflow

`nonlinear::solve_nonlinear_with_incident` accepts one body-frame incident
relative-air velocity per strip. Axial wash adds to the local x component before
incidence and chord-plane speed are computed; the same resulting local velocity
enters circulation and Kutta–Joukowsky lift. Spanwise flow does not increase the
2-D section speed. Nonfinite or nonpositive chordwise flow and incomplete strip
ownership refuse. The reference freestream still defines common straight
trailing legs and linear chordwise row ratios: this is quasi-steady strip gust
loading, without chord-resolved unsteady gust memory.

The compact uniform `solve_nonlinear` entry now uses that same local-flow
owner. Its scalar wash changes the x component before section incidence,
chord-plane speed, circulation and Kutta–Joukowsky force are evaluated. A
uniform vector and its repeated explicit-strip representation produce identical
reports, including nonzero spanwise flow and unequal wash. Finite positive
density/chords, complete strip ownership and positive local chordwise flow are
required. Independent signed constant-Cl tests recover the washed `q S Cl`
force and exclude spanwise speed from section pressure. Explicit physical
section frames retain their own forward-direction admission and complete-vector
wash convention.

Both nonlinear entry points cache immutable strip/panel Biot–Savart coefficients
once per solve and reuse iteration scratch, retaining the original product/sum
order. `nonlinear_battery` adds uniform exact-equivalence, mirrored nonuniform
loading/local lift, and wash-vector/refusal tests. Existing goldens are unchanged.

`NonlinearReport::alpha_eff_rad` retains each strip's effective incidence at the
accepted circulation. It reuses the prepared trailing-sheet coefficients once
after convergence, with the same local flow and geometric twist as the lift
closure. Section drag/moment consumers can therefore use the accepted incidence
without a second solve, repeated Biot–Savart construction, or ambiguous inversion
of a stalled lift coefficient. G0 checks invert a linear section law from the
returned circulation under nonuniform inflow and twist and verify that the
reported incidence includes a nonzero induction correction.

### Nonlinear sections in their physical lifting-surface frames

`nonlinear::SectionFrame` declares orthonormal forward-chord and directed bound-span
axes in the same Cartesian frame as the panels and incident flow. Their cross
product is the positive-incidence normal; positive section lift opposes it under
the native negative-circulation convention. `BODY_XZ` is (+x, +y, +z).
`SectionFrame::from_panel` derives the span from A to B and projects the vector
from the control point to the bound midpoint into the plane normal to that span.
Every row owned by a strip must share its directed span and chord/span lifting
plane, with an aft control point. Either sign of the boundary-condition normal
is legal because reversing it reverses both sides of the linear equation.
Degenerate, nonfinite or incompatible geometry refuses with `section-frame-invalid`.

`solve_nonlinear_with_section_frames` accepts these frames and one complete local
incident velocity per strip. Vector wash, gust and rigid-motion effects must be
composed before the call. `SectionFrame::flow` exposes the same section kinematics
to load consumers: chordwise `Uc`, normal `Un`, spanwise velocity, projected
velocity, incidence `atan2(Un,Uc)` and speed `U = sqrt(Uc² + Un²)`. Spanwise flow
does not inflate the two-dimensional polar speed. Forward flow is admitted in
the declared chord direction, even when its global x component is negative;
zero, reversed or nonfinite local chordwise flow refuses with `incident-flow-invalid`.

The strip equation uses `Gamma = -0.5*U*c*cl(alpha_eff)`. For trailing-sheet
induced velocity `W`, its first-order incidence correction is the directional
derivative `(Uc*Wn - Un*Wc)/(Uc² + Un²)`, including chordwise induction at finite
incidence. The projection onto `(Uc/U)*normal - (Un/U)*chord` is prepared once in
the existing scalar influence matrix. It adds no vector work per nonlinear
iteration. The shared safeguarded iteration and Newton continuation retain their
original row ratios, work budgets and strict `1e-10` accepted residual gate.
Accepted incidence and full Kutta–Joukowsky forces use that accepted circulation;
force assembly retains the original complete local velocity.

`StripSpec::chord_m` is the chord of the physical section normal to the bound
span. For a swept parallelogram this equals streamwise chord times cosine of
sweep; multiplying it by the actual bound-span length preserves the declared
section area. Callers must supply that chord explicitly. The model freezes
incident section speed, uses first-order induction and reference-freestream
straight trailing legs, and does not add crossflow separation, reverse-flow
polars, exact induced-velocity incidence, or unsteady memory.

`continuation::solve_with_section_frames` shares the existing residual/Jacobian
owner. Its layout identity additionally includes all frame axes and a distinct
domain, so legacy and framed continuation anchors cannot be interchanged even
for `BODY_XZ`. The existing body-xz APIs retain their arithmetic and frozen
golden; choosing frames is explicit and does not alter default flight behavior.

The five `tests/section_frames.rs` cases solve actual nonlinear systems. They
check rigid-frame covariance, signed vertical restoring force, global-axis
reversal with local forward flow, swept `q*S*cl` area and spanwise-flow exclusion,
an independent finite-incidence angle derivative and circulation residual,
framed Picard/Newton agreement and continuation identity, and all-row geometry
admission. These pass with the existing 30 numerical tests in a 35-test native
run of actual wing and solver numerical sources. This is not full-workspace or
frontend qualification.

### Spatial incident flow at native control and force points

`PanelIncidentFlow` carries complete relative velocities at every actual
control point and bound midpoint. `solve_weissinger_linear_with_incident`
shares the original geometry, matrix assembly, deterministic LU and condition
estimate; only each row's boundary right-hand side and force velocity change.
The declared common reference continues to set straight trailing-leg geometry.
This remains an explicit linear screen and never an automatic nonlinear fallback.

`InfluenceOperator::build_with_panel_incident` uses that native solution for
cold circulation and chord-row shares. Its identity additionally binds both
sample arrays. `solve_nonlinear_with_panel_incident` requires the same samples,
the existing section frames and an explicitly selected representative velocity
per strip. Changed control or bound samples require an operator rebuild. Each
sample must be forward in its owning section frame; malformed, nonfinite and
unrepresentable inputs/forces refuse.

The original nonlinear section/induction equation still determines each strip
total. Actual control flow determines its row distribution, and actual bound
flow determines each Kutta--Joukowsky force. Substantial opposing row loads whose
sum is at the absolute floor or within 64 eps times their magnitude refuse as
`panel-row-loading-degenerate`; the new lane cannot replace a resolved moment
with equal shares. Existing uniform/strip APIs retain their arithmetic.

This resolves spatial boundary loading and panel forces, not a new unsteady
polar, chordwise nonlinear pressure solve, pitch-rate constitutive law, free-wake
model or added mass. The representative section sample remains an explicit
modeling choice. Preparation is O(N) sampling/hashing plus the original dense
solve; the existing nonlinear loop adds no sample callbacks or vector induction.

Three focused `tests/panel_incident.rs` fixtures cover uniform exact parity,
manufactured circulation/no-penetration, independent resolved force and row-share
integrals, stale traces, reversed rows, incomplete/nonfinite flow and opposing-row
cancellation. These fixtures are authored; no execution is claimed here.

### Noncontracting alternating strip modes

The nonlinear owner also detects two successive residual-vector reversals
(angle greater than 120 degrees) without contraction in the Euclidean norm of
the unrelaxed circulation mismatch. Shared scaling makes this comparison finite;
an allowance of 64 machine epsilons recognizes a roundoff-level plateau. This
allowance is exclusively a safeguard diagnostic and never changes the acceptance
tolerance. The scalar relative residual alone cannot identify this defect: a
two-cycle may alternate between large and small denominators, while a gradually
growing negative mode may stay below the existing 25% growth threshold.

On detection, the solver halves its current relaxation and reevaluates the same
state. It uses the existing `OMEGA_MIN=0.02`, `MAX_ITERATIONS=600` (including
repeated evaluations), `GAMMA_TOL=1e-10`, section closure and starting state.
There is no Newton/global branch search, extrapolation, cold restart or linear
fallback. The additional scratch is one residual vector; reductions are fixed
order. Ordinary successful updates retain their prior arithmetic and the
original nonlinear golden remains unchanged. Nonfinite circulation mismatch
and an exhausted relaxation floor return `nonlinear-did-not-converge`.

`tests/nonlinear_oscillation.rs` freezes two actual low-speed Huffman launch
wing evaluations exposed by the corrected actuator-disk wash. The unchanged
owner exhausted 600 evaluations at residuals 3.220064062700418 and
6.113375193275809. The safeguard resolves the same attached solutions in 422
and 28 evaluations. Independent reconstruction from the returned circulation,
the complete public horseshoe field and a separate finite-bound-segment
subtraction measures final relative mismatches `8.095e-13` and `4.729e-11`,
respectively, both below the unchanged tolerance. Replay and warm continuation
retain that branch. These are discrete nonlinear-solver checks, not evidence of
global uniqueness, aerodynamic validity outside the section model, or full
flight calibration.

### Circulation sign changes and divergence detection

The two-consecutive-growth guard compares the Euclidean norm of the dimensional
circulation mismatch, using the same overflow-safe scaled squared norms as the
oscillation guard. Its 25% growth threshold, relaxation bounds, iteration budget
and final componentwise relative tolerance are unchanged. The convergence
denominator `|Gamma|+1e-9` is state dependent: a strip approaching zero circulation
can increase the relative residual even while its actual equation mismatch
contracts. Such a crossing must not trigger progressively smaller relaxation.

The third `nonlinear_oscillation` fixture freezes the real distributed wing and
canard flow from assisted Historical(3) flight at tick 974. The old guard made
five unnecessary cuts to `omega=0.021875` and exhausted 600 evaluations at
`9.460544473899003e-7`. The corrected guard solves the same attached branch in
162 evaluations; independent public-field reconstruction measures final relative
mismatch `7.657e-11`, below the original `1e-10` gate. Signed opposing wing loads,
bitwise replay and warm continuation are checked. The existing nonlinear golden
and both low-speed alternating-mode fixtures remain unchanged. In the actual
native SimLoop, the assisted flight now reaches physical ground contact at tick
1102 (8.575 seconds airborne, three undulations); the fixed-control fixture's
outer prop/airframe coupling refusal at tick 553 remains explicit.

## Invariants

- No scalar biplane factor anywhere: interference EMERGES from the
  influence matrix (battery: Munk-class gap trend).
- Deterministic assembly + LU (fixed pivot tie rule): mirror-symmetric
  inputs give mirror-equal circulations to 1e-12 relative.
- Every solve reports a condition ESTIMATE (honestly labeled estimate).

## Error model

Typed `Refusal`: `panel-count-invalid` (cap AND cap+1), `panel-invalid`,
`freestream-invalid`, `influence-singular`, `influence-ill-conditioned`,
`layout-invalid`.

## Determinism class

Deterministic: det:: sqrt in norms, fixed elimination order, fixed pivot
ties; golden pinned under `org.frankensim.fs-wing.e42i-golden.v1`.

## Cancellation behavior

Synchronous pure functions; nothing to cancel.

## Unsafe boundary

Workspace `deny(unsafe_code)`; none.

## Feature flags

None.

## Conformance tests

`tests/weissinger_battery.rs`: monoplane CL_alpha within 12% of the
lifting-line trend at AR 6; the EMERGENT biplane gap effect (1903 gap
factor < 0.97, deficit shrinking with gap, approaching 1 from below);
bitwise mirror symmetry; canard-wing coupling live (sign + measurable
wing-loading change); refusal caps; pinned golden over the 1903
five-surface layout at the Dec-17 condition.

## No-claim boundaries

- WeissingerLLinear is an EXACT FIXTURE / admission-selected debug mode —
  never the production force path (E4.2-ii's nonlinear closure) and never
  an automatic fallback after nonlinear failure (plan law).
- Flat-plate panels here: camber/thickness enter through the E4.2-ii
  section closure, not panel geometry.
- No unsteady effects, no ground images (E4.4a), no wake models (E4.7):
  trailing legs are straight semi-infinite lines.
- The condition number is an ESTIMATE (single-probe Hager class).

## Explicit circulation continuation under changing local flow

`nonlinear::continuation::solve_with_incident` adds a caller-owned continuation
lane for the existing strip equations. `WingContinuation` stores accepted panel
circulation, effective strip incidence, layout identity and measured solver/domain
diagnostics. It is numerical history, not air inertia, unsteady circulation physics
or a delayed load. The existing cold/Picard APIs and their arithmetic remain in
place; malformed raw warm vectors now refuse before indexing. The existing
nonlinear golden remains `2797bcda52ee7d52ff0cb8283c640fe463d1f5996bd4c3e4a5d02162823e1fe0`.

For strip total `G_s`, the exact residual is
`F_s = (G_s + 0.5*V_s*c_s*cl(alpha_s))/(abs(G_s)+1e-9)`, where `alpha_s` uses the
original trailing-leg induction, local incident velocity, vector wash and twist.
The same original linear row ratios scatter strip totals, and the original
Kutta--Joukowsky owner evaluates forces with the actual local section velocities.
The final accepted circulation is reevaluated and every residual component must
be finite and strictly below the original `1e-10` threshold. Solver convergence
alone is insufficient. The new lane reports regimes and incidence at that same
accepted circulation.

Newton--Krylov, FGMRES and Armijo backtracking are the existing `fs-solver` owners.
The adapter supplies a matrix-free Jacobian action: analytic row-scatter and
downwash derivatives, a declared centered numerical section slope, and the
derivative of `abs(G_s)+1e-9` itself. A finite-difference check differentiates the
complete normalized residual with signed circulation and signed row weights,
away from nonsmooth points. This numerical section tangent is not an exact
adjoint or a differentiability claim at a constitutive kink or zero circulation.
The source method is C. T. Kelley, *Iterative Methods for Linear and Nonlinear
Equations*, SIAM (1995), chapters
[6](https://doi.org/10.1137/1.9781611970944.ch6) and
[8](https://doi.org/10.1137/1.9781611970944.ch8). No unconditional convergence
guarantee follows from selecting this method.

`ContinuationControls` declares finite positive incidence and incidence-change
bounds, a signed row-sum condition cap, minimum incidence-probe distance from
straight trailing filaments in chord units, section-difference stencil and work
budgets. Absolute incidence must remain below pi/2. A section-slope stencil must
be representable at the current incidence and remain in that absolute domain.
Regime labels are recorded, not treated as mathematical branch boundaries: a
smooth attached-to-blended constitutive transition is explicitly tested and
accepted. Incidence continuity is a local admission rule, not proof of uniqueness
or physical validity of a post-stall root. The multiple-root and spanwise
oscillation risks are documented, for example, by Wu, Gopalarathnam and Kim,
[AIAA 2005-6169](https://ntrs.nasa.gov/api/citations/20050207439/downloads/20050207439.pdf?attachment=true);
this lane does not implement that paper's decambering model.

Signed chord-row ratios remain legal. A multirow strip refuses if
`sum(abs(g_linear))/abs(sum(g_linear))` exceeds its declared cap, is nonfinite,
or its total is at the original `1e-14 m^2/s` equal-share fallback floor. No ratio
clipping or equal-share fallback is admitted by this lane. Near-filament cases
refuse rather than altering the vortex kernel. Geometry/strip ownership changes
invalidate the anchor; current freestream, twist, incident flow and wash can
change, with the existing influence-operator rebuild rule still enforced.

Work is finite: at most 64 Newton attempts, 600 residual evaluations and 8192
Jacobian products may be declared, with a restart bounded by 32 strip unknowns
and four inner cycles per outer attempt. Section queries are bounded by
`n_strips*(residual_evaluations + 3*jacobian_products)`. Geometry coefficients and
scratch buffers are prepared once per solve. Nonfinite section sources and budget
exhaustion refuse. An out-of-domain line-search trial is a rejected trial that
native Armijo may backtrack from; it does not latch a terminal source failure.
An actual native-Armijo test exercises that retry and independently checks the
resulting scalar equation. No approximate answer or alternate cold root is
returned on failure, and a borrowed accepted anchor is unchanged.

Validation includes two private Jacobian/Armijo tests and four external
continuation tests: an independent dense section-equation and force oracle with
nonuniform flow and wash; a smooth actual stall-blend transition; stale-layout,
incidence, cancellation and filament admission; and bounded source/solver
failures, caps, malformed warm vectors and density admission. The existing
10-case nonlinear, two-case oscillation, six-case Weissinger and six-case hinge
batteries also pass. These are focused native runs of the actual wing source and
native solver numerics, not a claim that the complete workspace build passed.

## Prepared allocation-free lattice (`prepared::PreparedLattice`, `3gc12.11.20.2`)

`prepared::PreparedLattice` generalizes panel ownership to dense indexed
`GenericSurface` / `GenericPanel` descriptors (with `from_legacy` preserving
first-seen `SurfaceId` order), decouples `geometry_digest` from the freestream
velocity, assembles the Weissinger-L influence matrix into owned buffers,
factors it in place via `fs_la::LuWorkspace`, and evaluates the 1-norm
condition estimate via `fs_la::factor::lu(...).condition_1(...)`. Optional
mirror ground images use `images::GroundPlane`. Warm linear (`solve_linear_into`),
wake re-preparation (`reprepare_wake(..., compute_condition = false)`), and
nonlinear Newton (`solve_nonlinear_into`, backed by
`fs_solver::solve_fallible_newton_krylov_reuse` + `FallibleNewtonWorkspace`
with caller-owned warm-start anchors and `Cx` cancellation) perform zero heap
allocations. Forces sum Kutta–Joukowski `rho * Gamma_j * (V_loc_j x (b_j - a_j))`
at each bound midpoint including the full lattice-induced velocity so induced
drag emerges directly without an Oswald factor (`freestream_force_n` is retained
alongside for exact parity with legacy entry points). All legacy entry points
and golden digests are unchanged. No claim: `LuWorkspace` uses unblocked FMA
loops so panel circulations agree with legacy statement-split LU to floating-point
tolerance rather than bit-for-bit across ISAs.

## `LiftingSurfaceComponent` (`component` feature, `3gc12.11.20.3`)

Behind `component = ["dep:fs-ports"]` (with `fs-exec` already required),
`component::LiftingSurfaceComponent<S: SectionModel>` exposes all lifting
surfaces of one rigid body behind a single shared `PreparedLattice` influence
matrix under the frozen `fs_ports::component::Component` v1 and `PortTangent`
contracts (`Class::Smooth`, `Send + Sync`, no `RefCell`, `#![deny(unsafe_code)]`).
Ports: `body_force` (`FlowIn`, 3: `-v_mid_world -> F_world`), `body_torque`
(`FlowIn`, 3: `-omega_mid_body -> tau_body`), `wind` (`FlowIn`, 3:
`+v_wind_world -> F_world`), `heat` (`EffortIn`, 1: `T_amb -> -P_diss`),
optional `control` (`SignalIn`, `n_controls`), optional `incident` (`SignalIn`,
`3 * n_strips` body-frame wash), and `loads` (`SignalOut`, 4:
`[L, D, alpha_rad, beta_rad]`).

Setting `LiftingSurfaceConfig::enable_incident_power_port = true` enables
`incident` as a `MechanicalForceVelocity` `FlowIn` power port instead of the
prescribed `SignalIn`, independently of `enable_incident_port`. Each strip
returns the negative of its total body-frame physical force: all of its panel
Kutta–Joukowski forces plus its profile drag. Quarter-chord pitching moments
remain on `body_torque`. The incident contribution to incoming mechanical power
is `-sum_s(F_strip_body[s] dot incident[s])`, included in heat and the receipt.
This supports reciprocal loading through a power-preserving spatial map; a
prescribed signal does not carry this power. The power port is declared after
`loads`, so its effort outputs begin at offset 14 while all existing force,
torque, heat, and diagnostic offsets remain unchanged. Its input starts at
`10 + n_controls` in both modes. Existing nonzero-global-speed, positive local
chordwise-flow, and section Reynolds-domain admissions still apply; the new
port does not supply a calm-wind/zero-speed aerodynamic closure.

Air density `rho_kg_m3` and dynamic viscosity `mu_pa_s` are explicit constructor
parameters. `LiftingSurfaceState` carries shadow `(position_world, orientation)`
advanced with `fs-mbd`'s exact attitude map (`right_exp` when `tau_body == 0`,
`right_cayley` otherwise) plus the strip circulation warm-start anchor; its
transient `LuWorkspace` + scratch buffers are excluded from `STATE_CHARTER`,
`PartialEq`, and checkpoint encoding so warm `propose` performs zero heap
allocations. Stored energy is `0.0`; positive mechanical dissipation exits on
`heat` with entropy `P_diss * dt / T_amb`; a negative remainder within
`negative_power_tolerance_w` goes explicitly into `Receipt::numerical_loss_j`
(never clamped), and larger negative remainders refuse. `PortTangent` (`jvp` and
exact discrete transpose `vjp`) solves the exact implicit-function-theorem
linearization of the nonlinear strip circulation root through the half-step
Cayley rotation, local kinematics, Reynolds-dependent section polar, and
Kutta–Joukowski + profile loads. Under pure lateral crosswind (`v_rel_b.x == 0`,
`v_rel_b.z == 0`, polar singularity `beta = ±pi/2`), angle tangents/adjoints
`(dalpha, dbeta)` are zeroed symmetrically in `jvp`/`vjp` to avoid `0/0` `NaN`.
Non-claims: fixed body-frame straight trailing wake (no free-wake rollup or
unsteady Wagner/Theodorsen lag), and under default `LowSpeedClosure::Refuse`
zero airspeed (`||v_rel|| == 0`), reversed chordwise flow (`u_c <= 0`), and
sub-domain Reynolds numbers (`Re < re_min`) refuse.

### Low-speed / calm-wind separated flat-plate closure (`3gc12.11.20.10`)

Opting in with `LiftingSurfaceConfig::low_speed_closure = LowSpeedClosure::SeparatedFlatPlate`
admits zero global relative airspeed (`||v_rel|| == 0`, projecting diagnostic
`loads` onto `wake_dir_body` with `alpha_rad = beta_rad = 0`) and classifies each
strip without heap allocation:
- `||v_loc|| == 0`: quiescent (`Gamma_s = 0`, `F_s = 0`, `M_{c/4} = 0`).
- `||v_loc|| > 0` and (`u_c <= 0` or chordwise `Re_c = rho * u_c * c / mu < section.re_min(s)`): zero circulation
  (`Gamma_s = 0`, `M_{c/4} = 0`) with the strictly passive, globally `C^1`,
  zero-parameter sum of Rayleigh (1876) / Kirchhoff (1869) normal separated
  flat-plate pressure drag (`C_N(alpha) = 2 pi sin(alpha) / (4 + pi |sin(alpha)|)`)
  and Blasius (1908) double-sided laminar tangential skin friction
  (`C_{D,f} = 8 f''(0) / sqrt(Re_c)`, `f''(0) = 0.33205733621519630`, applied
  isotropically in the strip tangent plane with chord length `c`).
- `u_c > 0` and `Re_c >= re_min` (guaranteeing `Re(v_eff) >= re_min`): full coupled lifting-line Newton solve
  (bit-identical to `LowSpeedClosure::Refuse` whenever all strips are lifting
  and `||v_rel|| > 0`; `Re > re_max` and forward `|alpha| > max_abs_alpha` still
  refuse). Exact `jvp` and discrete transpose `vjp` differentiate all three
  regimes with zero warm allocations. `identity_words` is unchanged for default
  `LowSpeedClosure::Refuse` and appends tag `0x4C53_4650_0001` for
  `LowSpeedClosure::SeparatedFlatPlate`. Non-claim: omits 2-D Oseen logarithmic
  creeping-flow drag enhancement below `Re_c ~ 1` (`< ~7 um/s` at 2 m chord in
  sea-level air) rather than introducing a fitted crossover threshold, and uses
  strip chord `c` for oblique/spanwise tangential skin friction.

### Through the stall (`3gc12.29.49`)

- **Finding the circulation.** The damped Newton solve accepts a falling
  residual only. Past stall the solution it follows can cease to exist, and it
  then stops at a point that solves nothing. From the last accepted state the
  solve then lets the circulation relax, `dGamma/dtau = -R(Gamma)`, by
  implicit steps, and tries Newton again: at most 32 rounds of 16 steps. The
  tolerance is the same, and a solve that Newton closes alone keeps its bits.
  With several solutions it returns the one the relaxation reaches from the
  stored circulation. No claim is made about the rate at which a real stall
  spreads.
- **Induced angle.** `LiftingSurfaceConfig::induced_angle` is
  `InducedAngle::Small` by default, `atan2(u_n, u_c) + w / V`.
  `InducedAngle::Exact` uses `atan2(u_n + w, u_c)`, the angle of the summed
  velocity, which a slow strip beside a washed one needs. The two differ at
  second order in `w / V`. The choice appends the tag `0x4558_414E_474C_0001`
  to `identity_words`.
- **Moment and spin.** A section moment `M` on a strip that turns at `s`
  about its span comes with a force `F` along the strip's motion with
  `F . v = -M s`: the Kutta-Joukowski force on the chordwise vorticity that
  makes the moment, moved by the rotation. Without it a cambered wing pitching
  nose down gains energy from still air. It is zero without rotation.

Both derivatives include all three.

- **Section law.** `ThinAirfoilSection` takes its camber line as `ThinCamber`:
  angle of zero lift, angle of smooth entry and moment, from any `MeanLine` of
  `fs-airfoil`. With `stall_turn_rad = Some(t)` the part
  `1 - exp(-((alpha - smooth_entry) / t)^2)` of the load goes over from thin
  airfoil flow to a separated plate (Rayleigh and Kirchhoff, scaled to the
  measured 1.98 broadside). The lift reaches a plateau and does not drop
  steeply, because a lifting line has no single solution on a steep fall. `t`
  is the caller's, fitted or measured; `None` never stalls.
- **Flow a section meets.** Its own surface counts with its trailing legs at
  the bound vortex. Another surface, and every ground image, counts with its
  whole horseshoe at the three-quarter chord (Pistolesi). Without the other
  plane's bound vortex a biplane with a gap of one chord gained lift about a
  fifth too steeply. This holds for `LiftingSurfaceComponent`, in free air and
  with images. `nonlinear::solve_nonlinear` and its relatives keep the earlier
  rule, trailing legs only, and with it that error for close surfaces.

### The air around a surface (`3gc12.29.51`)

`LiftingSurfaceComponent::air` copies the horseshoe vortices into a
`LatticeAir`, which outlives the component's place in a system. With an
accepted state's pose and strip circulations, `LatticeAir::at` gives the flow
at that instant and `AirAtPose::velocity_world` its velocity at a world point:
bound segments, trailing legs and their images in a `WorldGroundPlane`, by the
formula the loads use. Tests: the bound segments in this flow give the
component's own force to 1e-6; the divergence is below 1e-5 1/s away from the
lines; nothing passes through the ground. A prepared `GroundPlane` is refused.
The legs are straight: the wake shape is prescribed, not computed. `core_m`
softens the swirl near a line for tracing paths, and zero is the loads' flow.
It is not a pressure, a boundary layer or a turbulent wake.

Incident effort and incident work are included in the exact JVP and discrete
adjoint. Per-strip force buffers and thread-local derivative workspaces are
retained so warmed `propose`, `jvp`, and `vjp` calls do not allocate.
`tests/incident_power.rs` checks analytic drag work, reciprocal effort signs,
nonuniform strip wash with multiple chordwise panels, component conformance,
finite-difference tangents, isolated heat/effort adjoints, allocation counts,
and unchanged domain refusals.

### Lifting-surface configuration identity

Component identity binds the optional ground image (presence, plane normal,
offset and flatness certificate), the complete strip-to-control CSR mapping,
and Newton and negative-power acceptance settings. Equal panel geometry and
flattened control gains do not make different ground conditions or different
controlled strips interchangeable. Floating zero signs are canonicalized in
these configuration words; the persistent-state codec is unchanged.
The incident identity word distinguishes disabled (0), prescribed-signal (1),
and reciprocal-power (2) modes, preserving existing identities for modes 0/1.
`tests/lifting_surface_identity.rs` checks these distinctions against changed
ground-effect loads and opposite rolling moments from the same flap channel.

## Flapping flight in cruise

`flapping::Bird` describes each wing with 4 to 64 equal-width strips. A
`Cruise` specifies airspeed, air density, load factor, climb and beat rate.
`Bird::beat` trims a repeating stroke for a given twist. `Bird::cruise`
searches twists and returns the feasible beat with the lowest muscle power
it found. Both return stroke angle, incidence, body motion and the split of
power between body drag, wing drag, wake and climb. `Bird::glide` gives
sink speed and lift coefficient with wings spread and still.

The model assumes quasi-steady flow with uniform downwash. It excludes
hovering and takeoff. Invalid inputs, stall and failure to trim return
typed refusals. The search gives no guarantee of a global minimum.

`tests/flapping.rs` checks the power balance and glide polar (G0) and
compares the predicted stroke of two gulls with the published span relation
to within 35% (G2). Beat rate and the span kept on the upstroke are inputs.
