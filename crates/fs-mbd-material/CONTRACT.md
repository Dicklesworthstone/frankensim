# fs-mbd-material

## Purpose and layer

L3 composition boundary from immutable material data and volume geometry to
`fs-mbd::articulated::SpatialInertia`. The numerical `fs-mbd` owner remains
independent of material databases; no replacement dynamics solver is introduced.

## Public types and semantics

The `resolve_body` function resolves one or more material regions into the
original rigid-body inertia representation.
`VolumeMoments` carries the geometry integrals used in that construction.
The source-bound bindings below reuse those owners in native dynamics.

## Invariants

Regions partition the represented mass. Sources remain attached to resolved
state, and tensor combination preserves the specified frame and centroid.
Physical store changes and spatial motion remain separate ledger terms.

## Error model

`MaterialInertiaError` covers invalid geometry/material admission and
inertia assembly. Coupled surfaces add their own source, solve and budget
refusals and retain accepted state when a candidate fails.

## Determinism class

Unique region keys fix the inertia reduction order. Trajectory replay also
depends on the chosen solver, source histories and numerical controls.

## Cancellation behavior

Checkpointed geometry and dynamics paths poll the supplied gate. The
spacing of checkpoints depends on the operation.

## Unsafe boundary

Unsafe Rust is denied by the crate root.

## Feature flags

`hydrostatic-equilibrium`, `dissipative-coupling`,
`electrothermal-coupling`, `thermoelastic-coupling` and `flexcomp-deformables`
enable their respective solver-backed composition surfaces (`flexcomp-deformables`
exposes `flexcomp_lower::{mjcf_flexcomp_to_grid_spec, mjcf_flexcomp_to_direct_solid_spec,
compile_mjcf_flexcomp, compile_mjcf_flexcomp_with_meshes, compile_mjcf_document_flexcomps,
mjcf_flexcomp_to_shell_spec, mjcf_flexcomp_to_shell_spec_with_meshes, compile_mjcf_flexcomp_shell,
compile_mjcf_flexcomp_shell_with_meshes, CompiledMjcfFlexComp, compile_mjcf_flexcomp_any,
compile_mjcf_flexcomp_any_with_meshes, compile_mjcf_document_flexcomps_any}`
lowering 3D MJCF `<flexcomp dim="3" type="grid|box|direct|mesh">` grids, inline tetrahedral meshes,
and star-shaped `<asset><mesh>` + `origin` solids into `CompiledFlexCompSolid` (with K4
isochoric 3D stretch plasticity from `<elasticity yield="..."/>`) and 2D
`<flexcomp dim="2" type="grid|square|box|ellipsoid|cylinder|disc|direct|mesh">` shells into `CompiledFlexCompShell`
(including watertight zero-pole-singularity closed manifold `box`/`ellipsoid`/`cylinder` shells ready for K7 pneumatic cavity gas, circular/elliptical `disc` membranes, `scale` on `direct`, H1 $CR_1$ bending + K2 crease plasticity from `<elasticity yield="..."/>` + K3 `EdgeTriMesh` + K6 persistent AL contact
+ L8 dynamic BVH refit/self-collision) with exact pose composition, 2D and 3D MuJoCo `GridID` pins,
and conserved total mass.

## Conformance tests

`tests/body.rs` checks independent volume and inertia references.
`tests/heated_mechanism.rs` and `tests/rotor_kinetics.rs` exercise
source-bound trajectories, original histories and thermal coupling.

## No-claim boundaries

Rigidity, geometry coverage and the applicability and uncertainty of
material sources remain model and caller obligations.

## Rigid body resolution

`resolve_body` requires a unique key, volume moments, material card, complete
state point and source selection for every region. Only density is required.
It retains the original resolved bundles and composes their mass, centre of
mass and full centroidal tensors, including products of inertia. Region keys
fix the reduction order. The parallel-axis merge works about the centroids,
not by subtracting origin tensors. Final spatial-matrix admission is performed
by the same downstream inertia owner used for momentum and kinetic energy.

`VolumeMoments` accepts moments from a geometry integration owner and supplies
analytic cuboid and straight-tetrahedron constructors. SE(3) placement uses
`fs-ga`; tensors remain centroidal after placement. Lengths are metres, volume
is m3, volume inertia is m5, density is kg/m3 and mass inertia is kg m2.
`cylinder` and `hollow_cylinder` are centred on the body origin with their axis
along body z. tests/body.rs checks them against the closed form, checks that a
tube equals the outer cylinder less the inner one, and checks that the
inscribed n-gon prism of straight tetrahedra falls short of all three
quantities at second order in 1/n (n = 32, 64). The quantities are the volume,
the transverse moment and the axial moment.

The caller supplies a non-overlapping rigid partition. Numeric admission does
not establish geometry coverage, mesh accuracy, rigidity or measured material
accuracy. Source uncertainty is retained, not propagated to a certified inertia
bound. Density at a changed state must be paired with the intended geometry:
compiling a new specimen is not a mass-conserving thermal-expansion update, a
live state transfer, or an implicit source of energy/momentum.

`thermal::expand_body` is that update. Its path runs along
`fs_material::state_point::thermal_path_axis`: the legacy `T`, or else the
state's one static absolute-temperature coordinate under any name; the seed
cards call theirs `temperature`. tests/thermal.rs checks that a card whose
axis is named that way expands with the same strain bits and inertia as the
same card on `T`, with the mass bits kept. It also checks the refusals: a
point with two absolute-temperature coordinates, a dimensionally typed
`temperature`, a current point that retypes it, and a changed other
coordinate. `fs-cli system` reaches it through a solid's `temperature_k`.

Compilation has a 4096-region hard cap and a caller-selected lower cap. Missing,
ambiguous, wrong-unit, nonpositive or unsupported density refuses. Cancellation
is checked before work, between fixed-size region operations, and before
publication. Sorting and each underlying material query are bounded cold-path
operations, not a real-time cancellation-latency guarantee.

`articulated::resolve_articulated` compiles complete material-defined link
geometry into the existing `ArticulatedModel` without placeholder inertias.
The region budget is global across all links. The existing owner still validates
root-first topology, unique names and physical joints. Bodies and source bundles
remain aligned with the unchanged link order. The resulting model feeds existing
forward/inverse dynamics, forward kinematics and unconstrained free-flight APIs.

`articulated::rebind_articulated` requires exactly one named material binding
for every link of an existing model. It preserves link order, parents, zero
transforms, joint axes and limits. Missing, duplicate or foreign bindings refuse
instead of retaining stale mass values. Publication is atomic and never mutates
the template or a live generalized state. This is model substitution, not an
energy-conserving material-exchange event in a moving system.

The `material_lever` executable evaluates the same geometry, joint and loads
using two explicit synthetic density cards through actual articulated solvers:
`cargo run -p fs-mbd-material --example material_lever -- 1000 3000`.
It reports mass, pivot inertia, torque-driven acceleration and gravitational
holding torque. The densities are demonstration inputs, not material measurements.
`cargo test -p fs-mbd-material --all-targets` includes the source/geometry,
full-mechanism and executable regressions. No independent time integrator,
contact law, stiffness law or empirical rigid-body qualification is claimed.

`ResolvedBody::principal_body` uses the existing L1 Jacobi eigensolver on a
scaled 3x3 inertia tensor and checks reconstruction through the actual returned
quaternion frame before supplying the existing free-body `MassProperties`.
Principal moments are not silently clipped. The centre-relative principal
frame is retained together with the original source-bound body. Its measured
relative tensor residual is distinct from source and geometric uncertainty;
repeated moments have non-unique eigenvectors, not a smooth frame guarantee.

`state_from_kinematics` maps the authored pose and origin twist to principal
centre-of-mass pose and momenta, including omega cross centroid. The reverse
`world_from_body` recovers the original geometry pose after free-body stepping.
`arm_for_body_point` maps original geometric/contact points to the existing
point-kinematics, effective-mass and impulse APIs. This retains one mechanics
owner while material-induced centroid and principal-axis changes propagate
without moving the geometry or misplacing contact forces. The source model
must match the state; the adapter does not infer a live material-exchange law.


## Continuous material-density fields and conserved affine deformation

`density_field::TetrahedralDensityBody` resolves the original positive density
requirement once at each shared reference vertex, retaining the complete
material state, query and selected source receipt. Explicit P1 interpolation
defines density within each tetrahedron. The native material-independent
`SpatialInertia::from_weighted_tetrahedron` integrates its mass-weighted centre
and full inertia analytically; averaging density preserves total mass but would
lose these centres and cross moments. Geometry and source interpolation remain
distinct assumptions. Only density is required from the source cards.

Cells and their indices are canonically ordered, with 4096 cells and 16384
vertices as hard bounds. `deform` uses the actual shared current vertices,
retains each cell's exact reference mass, and transports density by its positive
affine volume Jacobian. It recomputes the full tensor through the same weighted
integration. Different cell Jacobians can give different current densities at
a shared vertex; these remain per-cell quantities and are never averaged into
an artificial inventory. Inversion, collapse, unsupported sources, invalid
arithmetic and cancellation refuse the complete candidate.

Both reference and deformed bodies expose the original `SpatialInertia` and
`PrincipalFrame`, consumed directly by native articulated, impulse and
hydrostatic mechanics. This is a material-configuration calculation, not an
elasticity solve, live momentum remap, mixture law or measured density field.
Mesh coverage/nonoverlap, the nodal interpolation model and source applicability
remain caller obligations. No new density query at the deformed state changes
the mass of an existing closed specimen.

`tests/density_field.rs` checks independent cubic Cartesian moments, uniform
source equivalence, subdivision and all vertex permutations, full-tensor shear
and expansion, unequal cell Jacobians, and original native impulse/hydrostatic
motion. Synthetic density fields verify these numerical consequences; they
do not establish experimental material validity.

`density_field::motion` projects reference or deformed P1 nodal velocities into
the existing `PrincipalFrame` and native `RigidBodyState`. Positive cubic
tetrahedral integration retains original cell masses, full density-weighted
linear/angular momenta and source lineage, including unequal deformation
Jacobians. The best rigid velocity uses P/M and the existing full-inertia inverse;
direct residual-velocity integration reports and bounds unresolved internal
kinetic energy independently of a common translational boost. That account is
never silently converted to heat. The output feeds unchanged native stepping
and impulse APIs. This is explicit kinematic model projection; it supplies no
solidification, fracture, elastic-energy or reciprocal thermal transfer law.
Cancellation/refusal returns no partial candidate. Focused regressions use
independent analytic moments, deformation/subdivision, unequal Jacobians,
actual native stepping/impulses, boost invariance and atomic refusal.

## Heat transport to mechanical configuration

`thermal::heating::HeatedBody` binds each original region to its source-resolved
solid heat-capacity chart and an explicit thermal control volume. The compiler
copies the original mechanical mass into the thermal cell, checks the same
material card, density claim, state context and reference volume, and creates
the existing `fs-thermal` enthalpy timeline. Contact/boundary events are retained;
new mass is refused. `advance_to` returns the thermal history, configured body
and original energy audit only after all actual thermal substeps and material
checks succeed. A hot unsupported intermediate state cannot hide behind a
subsequent cool endpoint.

`advance_with` accepts the existing `DepositionObserver` interface for generated
heat and step-local transport. It uses `CoupledObservers`, not a second thermal
solve, so source heat is deposited and accounted once. Source observer history,
enthalpy history and mechanical configuration fail or succeed together. Original
caloric data and thermal-expansion receipts remain accessible.

This is one-way uniform-region solid free expansion, not constrained
thermoelasticity. Thermal areas, reference volumes and contact conductances are
not deformed automatically; this needs a justified small-geometry-change/Biot
approximation. The output inertia feeds existing dynamics, but updating live
momentum, mechanical work and stress is outside this adapter. Source claims,
uniform-region assumptions and refinement still bound accuracy.

Focused native regressions: `cargo test -p fs-mbd-material --test heating`.

## Loaded material heat and shape (MR21/MR70)

`TetrahedralMass::solve_thermal_with_nodal_forces` composes the existing source
resolution and compatible thermal solve with the original solid owner's dead
nodal forces. Current E(T), integrated expansion, reference density, constraints
and exact mechanical loads remain attached to the accepted shape and its
`initial_stress_pencil`. `support_reactions_n` subtracts applied support loads
from the original internal forces; free components remain zero.

`gravity_nodal_forces` integrates original per-region density through
`TetLoadGeometry3` on the same reference mesh and region/element map. Heating
changes actual shape and density without changing reference matter or weight.
`ConstrainedHeatedBody::new_with_nodal_forces` keeps the immutable force vector
through every actual thermal substep, generated-heat observer composition,
cooling and restart. Empty forces retain the thermal-only operator identity.

This is quasistatic, fixed-topology small-strain mechanics with reference-frame
dead loads, not follower-load or inertial dynamics. The heat audit stays thermal;
mechanical work and elastic storage are not silently added to or claimed by it.
Focused synthetic cases exercise density/weight, loaded softening and modes,
correct support reactions, heterogeneous element order, heat/cool/restart and
refusal. Native Rust execution remains a separate verification requirement.

`TetrahedralMass::solve_thermal_with_prescribed_dofs` and
`ConstrainedHeatedBody::new_with_prescribed_dofs` now carry absolute support
offsets through this same source-backed path. The native solid Dirichlet lift
owns equilibrium and stress recovery. Original reference-mesh offsets remain
attached to the accepted configuration, reactions and initial-stress pencil;
heating, cooling, generated-source observers and restart cannot reset or
accumulate them. Empty offsets retain the existing zero-support identities.
The prescribed displacement and total nodal displacement share the caller's
metre bound. Invalid/free/duplicate support DOFs or a later material, geometry,
budget or cancellation failure publish no candidate history.

Supports remain fixed throughout this thermal timeline. This models a held
prestrained specimen, not moving-actuator dynamics or reciprocal thermoelastic
heat. Incremental vibration fixes the same support DOFs about the finite
equilibrium. Native prestress recovery rechecks the exact offsets and dead
loads, so a changed support cannot reuse a stale solution. Focused analytical
tests exercise uniaxial thermal stress/Poisson motion, signed geometric
stiffness, conserved mass, modal softening, heating/cooling replay and refusal.

`ThermalCell` and `ConstrainedRegion` select the same explicit
`ThermalStiffnessModel`: isotropic E/nu or nine oriented orthotropic engineering
constants. The existing material-law owner admits the orthotropic compliance;
the existing solid owner rotates it once into the mesh's Mandel coordinates.
Both consume the original reference density, preserving closed specimen mass
without demanding a new density claim at the heated temperature. Source data,
rotation and orientation identity remain attached to the accepted state and
its prestressed vibration pencil. Missing orthotropic properties or invalid
axes refuse; there is no isotropic fallback. Every accepted heat substep uses
that same model, including after restart and cooling.

Thermal symmetry is now selected independently through `ThermalExpansionModel`
on both `ThermalCell` and `ConstrainedRegion`: the original isotropic path or
three source-integrated principal coefficients with explicit fixed axes.
`ThermalExpansionSource` retains the original integrated source and, for the
directional model, the existing solid owner's complete frame-transform receipt.
Its accepted mesh-frame `TetThermalStrainState` is used unchanged by equilibrium,
stress recovery and the retained initial-stress vibration operator. The scalar
route preserves the original arithmetic and identities. The two material
models may have different explicitly authored principal frames.

`ThermalCellSource::expansion()` exposes the selected source variant;
`thermal_strain()` exposes the exact accepted state. The latter avoids callers
reconstructing a scalar approximation. Geometry and full inertia follow the
actual compatible displacement while reference mass remains conserved. Every
accepted constrained heat substep, restart and cooling endpoint retains the
same expansion model, axes and source selection. Unsupported expansion paths
reject the entire proposed advance even when the caloric source remains valid.

Focused cases in `tests/thermoelastic_body/orthotropic.rs` cover the isotropic
limit, analytic rotated strain and fully restrained stress, compatible free
deformation and inertia, changed prestressed operators, heat/cool/restart and
atomic refusal. The constitutive fixtures are synthetic. This is small-strain,
fixed-principal-frame expansion and one-way quasistatic heat-to-mechanics
coupling; it supplies no general off-diagonal coefficient law, finite-strain
evolution, deformation-dependent heat geometry or experimental qualification.
Native Rust execution remains a separate verification requirement.

The public stiffness/expansion model names remain available through the same
`thermoelastic` API, but now re-export the common
`fs-solid::linear3::source` implementations used by spatial enthalpy coupling.
There is no second source resolver, rotation formula or scalar expansion path.
The reference density passed to that shared lowering is the same retained
density as before; existing prescribed-temperature arithmetic and identities
are unchanged.

## Continuing free-body motion under finite material heating

`PrincipalFrame` is the shared full-inertia lowering used by the original
`PrincipalBody` and by changed configurations. `transfer_state_from` retains
world centre-of-mass position, linear and spin angular momentum, and authored
body orientation when the centroid and principal axes change. The geometry
origin translates to retain the physical mass centre. Equal, bit-identical
mass is required; the composing owner must additionally establish unchanged
matter and a common body frame. The returned signed kinetic parameter work is
explicit and bounded. It is neither heat nor damping, and principal-axis
relabeling is not a new physical orientation.

`thermal::heating::motion::HeatedRigidBody` establishes that lineage from one
`HeatedBody`, retaining its original source/material inventory and thermal
timeline. Every actual thermal substep advances the existing free-body
integrator using the current inertia, resolves the next source expansion and
transfers the continuing momentum to that configuration. A mechanical step
limit tightens the same thermal scheduler; events and cooling retain one clock.
`advance_with` composes the existing generated-heat/transport observers without
another heat solve. Source failures, cancellations and work-budget failures
discard the entire proposed thermal and mechanical history.

The audit separates caloric heat, signed configuration work and fixed-inertia
numerical energy change. Limits apply to sums of absolute work/error during an
advance, so heating followed by cooling cannot hide an exceeded allowance.
This is one-way thermal forcing of free flight under uniform gravity. Internal
deformation velocities, thermal stresses, support/contact work and reciprocal
thermoelastic heat are omitted; configuration work is not silently debited from
the thermal cells. The retained thermal fixed points are in the moving body
frame, not world-space clamps. Uniform-region and small-geometry-change
assumptions remain. The split is first order in changing inertia and requires
time refinement independently of energy closure.

G1/G3 tests in `principal` and `heating_motion` cover full-tensor/centroid changes,
world angular momentum including its orbital contribution, source heat-capacity
changes to actual spin, nonuniform expansion, heating/cooling, restart equality,
and atomic source/work/cancellation refusal. Synthetic material fixtures test
the implemented mechanics; they are not empirical material qualification.

## Continuing articulated motion under material heating

`thermal::heating::articulated_motion::HeatedArticulatedMotion` binds the
existing `HeatedArticulated` inventory, source heat timeline and accepted joint
positions/velocities. Each actual heat substep advances `fs-mbd` ABA dynamics
through the existing checked `fs-time` RK45 owner, with stationary base,
constant declared joint efforts and uniform gravity. Position and rate error
scales are independent per coordinate, including mixed prismatic/revolute trees.

At a thermal configuration change, the native RNEA/ABA mass actions preserve
`p = M(q) qdot` at unchanged joint positions. This transfers the coupled
generalized momentum, not each link's angular velocity in isolation. The native
joint-position and velocity limits apply to the resulting state. Momentum is
not checked as actuator force; actual applied efforts retain their own limits.
No dense mass matrix or independent dynamics/time solver is introduced.

Thermal mass and original source ownership remain unchanged. Mechanical kinetic
and gravitational storage, exact held-effort work, signed thermal-configuration
work and fixed-configuration integration error are separate accounts. Total
absolute parameter work and numerical defects have caller-specified bounds;
opposite heating/cooling signs cannot conceal excessive unresolved work.
Parameter work is external to this one-way caloric model, never a second heat
credit. Joint momentum residuals use componentwise dimensional tolerances.

The original heat scheduler owns both clocks, generated sources and contact
events. `advance_with` composes ordinary thermal observers; source, material,
joint-limit, work-budget and late cancellation refusals discard the complete
proposed trajectory. Native recursions are bounded by the source mechanism's
global region/link cap; cancellation is checked at every RK stage and thermal
substep. Clone retains the full restart state.

Scope is the existing free-expansion rigid-link approximation with prescribed
or explicitly material-bound joint placements and fixed transport geometry.
The thermal/mechanical split is first order and requires step refinement.
No moving-base or closed-loop mechanism,
contact/impact, shape-change kinetic energy, reciprocal thermoelastic heat or
experimental qualification is claimed.

Focused G1/G3 tests: `cargo test -p fs-mbd --test articulated_mass` and
`cargo test -p fs-mbd-material --test heated_articulated_motion`. Synthetic
coaxial two-joint cases independently specify the full coupled inertia law,
heat-capacity-only swaps, applied work, cooling/restart and transactional
source/cancellation/work-budget refusal. Full workspace qualification remains
a separate gate.

### Material attachment geometry on the same thermal timeline

`JointMaterialAttachment` binds an existing non-root joint to named regions in
its immediate parent and child. `ExpandedRegion::transport_reference_point`
applies the exact source-integrated free-expansion map used for the region's
centroid. The original zero-placement translation follows the parent region;
the selected child region must expand about its body-frame origin. Native joint
type, local axis, rotation, limits and reference mass stay unchanged. Missing,
duplicate, foreign or unsupported origin assignments refuse. Geometric point
membership and compatibility remain explicit caller obligations.

`with_joint_attachments` on `ExpandedArticulated` or `HeatedArticulated` replaces
the complete optional attachment set transactionally. Unlisted joints remain
prescribed. Every thermal substep reconstructs placements from the ORIGINAL
geometry, so repeated heating/restart never compounds expanded offsets. Native
kinematics and articulated dynamics consume those updated transforms directly.
Material-coordinate rigid-body impulses use this same point transport owner.

Continuing articulated motion retains its existing frozen-configuration split.
Its native generalized-momentum transfer includes the changed lever arms in
the complete mass matrix, and its parameter-work account includes the changed
gravitational potential. That signed work is bounded separately from caloric
heat and numerical integration error. Continuously resolved expansion velocities,
their additional inertial forces, constrained joint deformation and reciprocal
thermoelastic heat are not supplied by this approximation.

Focused G1/G3/G4 tests in `heated_mechanism` and `heated_articulated_motion`
exercise source-only expansion substitutions, analytic two-link lever response,
joint displacement, bit-preserved masses, restart, full momentum transfer,
gravitational work and transactional source/cancellation/work-budget refusal.
These synthetic analytical cases establish implementation behavior, not measured
material validity or an accuracy claim for rapid thermal actuation.

## Original Maxwell memory in heated articulated shafts (MR03/MR21)

`HeatedArticulatedMotion::with_relaxing_torsional_joint_shafts` consumes the
original `ConcentricTorsionalSection::with_prony_torsion` source binding. Each
layer keeps its own equilibrium shear modulus, modulus increments, relaxation
times and finite heat cell. A source spectrum is never replaced by a fitted
single dashpot or an averaged time constant. Explicit Kelvin shear viscosity
continues as a separately sourced parallel loss mechanism.

Each original Maxwell spring contributes a persistent elastic twist z. With
`k_j = delta_G_j J_i/L`, the SAME native ABA/RK45 stages integrate
`dz/dt = omega-z/tau_j`, add torque `-k_j z`, retain energy `k_j z²/2`, and
integrate physical heat `k_j z²/tau_j`. The scalar differential law comes from
`fs_material::visco::prony_rate`, beside that owner's original exact-ramp law.
There is one time integrator and one mechanical energy account. Every arm's
integrated heat is deposited into its own original finite material cell, once,
alongside the original Kelvin/journal/brake/squeeze transfers. Neither a
mechanical energy defect nor a coefficient-change work term becomes heat.

Initial spring twists are explicit; relaxed and instantaneously strained
specimens have different histories even at the same current shaft angle.
Accepted twists survive continuation and cloning. At a thermal endpoint,
source-pinned moduli and times are resolved at the actual layer temperatures;
the same twist is retained. Its storage jump joins the existing signed
parameter-work account and absolute work budget. Every equilibrium/arm source
must cover the complete original-to-current temperature path and the declared
DC-to-maximum frequency band. Small-shear bounds apply to both total shaft
twist and each original layer spring. There are at most 128 arms across the
mechanism, with explicit twist and loss accuracy scales sharing the original
RK attempt budget. The additional constitutive arithmetic allocates nothing
and queries no sources inside mechanical stages.

This is a frozen-coefficient thermal split on fixed reference shaft geometry.
Refinement remains necessary; this does not claim unconditional numerical
stability, reciprocal thermoelastic heating, finite-strain plasticity,
time-temperature superposition, distributed torsional modes, or a spectrum
that was absent from the original source data. An explicit empty spectrum
retains the original Kelvin shaft path and numerical state exactly. Failed
source admission, strain/work limits, integrator exhaustion or cancellation
publish neither thermal nor mechanical history.

G1/G3/G4 source regressions use an independent three-exponential solution of
the coupled oscillator, analytical integrals of both Kelvin and Maxwell heat,
unequal per-layer coefficients and heat capacities, material substitutions,
continuation, finite heating of the original spectrum, explicit history
restart, empty-spectrum parity and late cancellation/domain refusal. Native
compilation and execution remain unverified in this delivery environment;
formatter parsing and analytical review do not establish those results.

## Material-driven torsional shafts on heated articulated motion (MR21)

`articulated_motion::torsion::TorsionalJointShaft` binds the original concentric
section temperature law to an actual revolute joint. It shares axial members'
finite-inventory admission: original ordered cards, density/expansion sources,
complete state contexts, reference layer volumes, masses and caloric objects.
Those masses already reside in the rigid links and are never added again.

The existing `ConcentricTorsionalSection` owns circular Saint-Venant stiffness
and independently selected Kelvin–Voigt solid shear viscosity. With reference
length L and twist theta, native mechanical stages receive
`tau=-(sum G_i J_i/L) theta-(sum eta_i J_i/L) omega`; the same elastic term
contributes `U=(sum G_i J_i/L) theta²/2` to the original energy accounting.
Each layer's original `eta_i J_i` receives its share of the integrated viscous
work on the SAME finite thermal interval. This joins the existing viscous-heat
account once and introduces no second force solver or thermal storage update.

The source owner refuses frequency/strain/stress/rate/field value dependence;
a sampled complex modulus or loss factor cannot become a time-domain dashpot.
Explicit viscosity, including explicit zero, and original frequency support
from DC through the caller's declared complete band are required. That band
is a modeling obligation, not inferred from one mode or a sampled trajectory.
Every thermal refresh re-queries the same pinned sources, checks continuous
G/eta support on the actual canonical T path and retains scalar reference
density. Only numerical torque, storage and power evaluation occurs inside RK.

An outer-fibre shear bound applies at every actual mechanical stage. Layer
temperatures update the next original stiffness and loss coefficients; stiffness
changes at unchanged q remain signed parameter work under the existing budget,
separate from physical shear heat. Source, phase, work, strain and cancellation
failures publish neither a mechanical nor thermal candidate.

This remains a lumped, small-shear circular shaft on fixed reference geometry.
Distributed shaft modes/inertia, axial/hoop stress, interlayer slip, noncircular
warping, plasticity and reciprocal thermoelastic heat are outside this entry.
Carrier expansion and its momentum/parameter-work transfer retain their
existing owner. G1/G3/G4 regressions check independent damped/elastic
oscillators, unequal layer heat capacities, material substitutions, thermal
stiffness/loss feedback through heating and cooling, frequency-source refusal
and atomic retry. Native
execution remains unverified; parser/source checks do not establish it.

## Source-bound axial compliance on heated articulated motion (MR21)

`articulated_motion::elastic::AxialJointMember` connects an original
`ConcentricThermoelasticLaw` to one actual parent-child prismatic coordinate.
`with_axial_joint_members` attaches up to 64 members once. Ordered layers bind
distinct complete finite cells of that child or its direct parent; no cell may
fund two members. Original card, full reference query, density and expansion
claim, registered caloric object, cell identity, reference volume `A_i L` and
mass `rho_i A_i L` must agree with the existing mechanism inventory. Member
attachment adds no mass. An explicitly supplied reference q defines zero total
strain; positive q extends the member with unit displacement Jacobian.

At every original RK stage, `epsilon=(q-q_ref)/L` enters the native section's
allocation-free `axial_force_and_energy_at_strain`. Its force `-N` enters the
same ABA effort vector as external efforts and existing dry/journal/film loads.
Its potential is `U=L sum(E_i A_i (epsilon-epsilon_th_i)^2/2)`. Layer self-stress
energy is retained even when the net axial force vanishes. `MechanicalEnergy`
includes `elastic_j`, so actual kinetic-plus-elastic exchange and dissipation
share the original numerical-energy admission. Existing brake/film heat is
still deposited once on the finite thermal timeline, never from an elastic
energy difference fitted after the solve.

Each thermal endpoint refreshes the original source-pinned section before
acceptance. RK stages perform no material queries or coefficient fitting.
The existing section owner admits scalar reference density and alpha, explicit
zero/negative expansion, scalar or globally affine E(T), and its original
continuous source support. Native layer limits apply to total, thermal and
elastic strain. Endpoint diagnostics expose current phases, source section,
force and stored potential; source/strain/inventory/cancellation failures roll
back the complete thermal and articulated candidate together.

This is lumped-mass axial compliance on the existing joint, with fixed reference
section and the member inventory already carried by rigid bodies. It does not
resolve distributed rod deformation/inertia, longitudinal rod modes, buckling,
interlayer slip, plasticity or remeshing. Positive elastic stiffness is not a
claim of compression stability. Thermal coefficients freeze over each capped
mechanical interval. At unchanged q, their potential change joins the existing
explicit `parameter_work_j` account and its absolute-work budget. That work is
external to the stress-free caloric model: reciprocal thermoelastic heat and
full thermoelastic internal energy `psi+T*s` are not closed by this split.
Initial attached potential belongs to the supplied initial configuration.

`tests/heated_articulated_elastic_motion.rs` checks independent oscillator and
damped-oscillator solutions, data-only modulus changes, thermal softening and
extension over two actual native steps, retained two-layer self-stress,
mechanical loss deposited into both finite bodies, and source/strain/cancel
refusal with clean retry. Source/parser checks are separate from native test
execution and empirical material qualification.

## Source-bound squeeze pressure on articulated motion (MR20)

`HeatedArticulatedMotion::with_squeeze_films` binds original
`fs-tribo::resistive_film::ResistiveFilm` pressure graphs to the mechanism's full
scalar joint ordering. Each native mechanical stage evaluates the graph at its
actual joint position and velocity, subtracts its complete generalized
resistance from the ABA efforts, and integrates that SAME pressure owner's
viscous power. Cross-coordinate pressure coupling is retained. Accepted work
enters the named finite caloric cell once and is included in `Audit.viscous_heat_j`;
it is an internal mechanical-to-thermal transfer, not additional external heat.
Each film retains cumulative accepted heat and endpoint pressure/force observations.

The same `LiquidTemperatureLaw` bundle supplies viscosity and the explicitly
named saturation-vapor-pressure claim. It retains every original claim and full
context. The reservoir pressure must be an explicit absolute Pressure/Static
coordinate. Only constant or single-temperature Newtonian source responses are
admitted, and original source-line queries check the complete declared pressure
envelope plus every crossed thermal breakpoint. Every stage and refreshed
endpoint checks actual absolute pressure strictly above the sourced saturation
pressure and gauge pressure within the declared small-pressure limit. No pressure
floor, clipped suction or substitute liquid is used. This conservative
full-liquid admission is not a cavitation-inception prediction; rupture,
starvation and reformation require the separate original cavitating-film owner.

The pressure core's usual consumer is an implicit mechanical equation. This
adapter explicitly admits its nonstiff ODE image through the existing capped
adaptive RK45 stages, independent integrated-loss tolerance and mechanical-energy
gate. It claims no stiff-film robustness. The authored linearized gap map remains
fixed; continuous surface expansion, compressibility, fluid inertia/storage,
entrainment, cavitation content and non-Newtonian effects are not inferred. The
film is massless and isothermal at its designated finite wall, with all its heat
assigned there. Source viscosity refresh and its fractional-change gate share
the original accepted thermal intervals, including composed observer heat.
Source, geometry, pressure, energy, work-budget and cancellation refusals preserve
motion, thermal state, source receipts and cumulative loss together.

`tests/heated_articulated_squeeze_motion.rs` uses independent one-chamber
Poiseuille resistance and exponential native translation, coupled sibling-joint
momentum, material substitution, temperature feedback and rollback oracles.
These are synthetic constitutive fixtures; syntax/source review alone does not
establish native runtime validation.

## Material-driven journal loss in continuing articulated motion (MR20)

`HeatedArticulatedMotion::with_journal_bearings` binds explicit revolute links,
receiving thermal cells, concentric geometry and source-pinned
`LiquidTemperatureLaw` instances. Native ABA/RK stages integrate the relative
resisting torque and its conjugate nonnegative power using the same coefficient.
Each accepted interval's integrated loss enters its receiving enthalpy cell
once. Endpoint viscosity/density refresh from the actual wall temperature and
original claims; the next interval uses that material state. All retained
liquid properties require continuous temperature-path source support.

`Audit.viscous_heat_j` is internal mechanical-to-thermal transfer already present
in the thermal owner's supplied heat. The combined audit cancels it, retaining
applied joint work, inertia-remap parameter work and numerical energy defect
as separate accounts. Native stages enforce a creeping-flow bound; endpoints
enforce the declared viscosity-change limit. Every source, budget, mechanical,
thermal or cancellation refusal leaves the accepted coupled history intact.

`with_expanding_journal_bearings` additionally binds each cylinder to its exact
child/parent material region. Its reference cylinders are coaxial with, and
centered on, the revolute joint; their free-expansion fixed points must match
that joint in their own frames. Each endpoint takes the original regions'
integrated expansion receipts, scales the original radii and takes the shorter
expanded axial overlap. The same geometry drives resistance, torque, Reynolds
admission and the next interval's integrated heat. A closed gap or excessive
geometric resistance change at an endpoint refuses the entire coupled step.
Geometry never compounds across updates, and each cylinder retains its own
temperature. These sampled checks do not localize intermediate contact events;
the caller's timestep and model regime must exclude unresolved gap closure.

The film is massless, isothermal and quasisteady. Geometry is either explicitly
prescribed or follows this declared free-expansion model; it is not inferred
from inertia moments. No pressure-supported load, eccentricity, cavitation,
turbulence, end effects, film thermal storage or spin-up is claimed. Radial
motion/squeeze-film work and constrained bearing stress are outside this
circumferential-shear model; callers must justify neglecting them. The
thermal/mechanical split remains first order. G1/G3/G4 tests in
`tests/heated_articulated_viscous_motion.rs` cover analytic spin-down/local heat,
two-link angular momentum, source-only viscosity feedback and refinement,
source expansion through clearance/motion/heat, independent cylinder heating,
continuation, gap closure, coefficient budgets and late rollback. Link inertia
parameter work remains separate from viscous heat; expanding a film does not
create a second heat or mechanical-work account.

### Original-source generalized-Newtonian journal feedback

`with_rheological_journal_bearings` consumes the original `LiquidTemperatureLaw`
with explicit physical shear-rate support and the SAME finite-gap journal
geometry, native articulated stages, integrated-loss coordinate and finite heat
receiver. The original piecewise-affine viscosity source line is compiled by
`fs-tribo::journal::GeneralizedNewtonianJournal` at the accepted wall temperature.
Every mechanical stage solves the actual radial shear profile and nonlinear
torque; it does not insert a representative apparent viscosity into a Newtonian
formula. Stage evaluation neither allocates a radial mesh nor queries material
data. The shared geometry owner retains the original exact Newtonian factor.

The entire source line includes zero shear, positive viscosity and strictly
monotone shear stress; missing support, yield surfaces, nonmonotone flow curves
and shear-dependent density/caloric storage refuse. Dynamic or kinematic
viscosity sources are admitted using the original density at the same state.
The reference `JournalBearingState.liquid` is at zero shear; `rheology` retains
the complete distinct inner/outer source bundles, actual wall shear rates and
native angular-rate solve defect. The reported resistance is the actual
endpoint torque/rate, with the zero-shear tangent at rest.

Thermal refresh preserves original claims and validates source lines at held
old profile breakpoints and wall shear rates, then the complete next-temperature
shear line. This follows the declared thermal split; it does not infer arbitrary
two-dimensional coverage from corner queries. The union of both charts' rate
breakpoints bounds the exact fractional viscosity change over the admitted
shear interval. A conservative Reynolds gate uses its minimum viscosity.
Optional cylinder expansion comes from the SAME material regions and free
strains as the native inertia. Source, thermal, geometry, solve, energy and
cancellation failures roll back all coupled histories. Film thermal storage,
pressure support, elastic memory, transient spin-up and Taylor instability remain
outside the existing massless isothermal creeping-flow domain.

`tests/heated_articulated_rheological_motion.rs` checks source-only material
substitution, independent finite-gap power-law decay and heat, distinct wall
receipts, actual temperature feedback, aligned restart and transactional
refusals. These synthetic source cases are implementation tests, not measured
lubricant validation; native runtime execution is a separate verification gate.

### Material dry joint brakes and two-body thermal feedback

`articulated_motion::dry::DryJointBrake` joins the existing ordered dry-interface,
tribology, articulated dynamics and finite-enthalpy owners. `with_dry_joint_brakes`
attaches prescribed parent-child sliding contacts to `HeatedArticulatedMotion`.
The existing ABA/RK45 stages apply native `FrictionLaw::regularized_traction_1d`
and integrate its mechanical power. Those same accepted loss increments pass
through native `DissipationStep`/`HeatPartition` into the two actual finite thermal
regions, using the existing shared substeps. No separate motion or heat solver is
introduced, and journal films and dry brakes can act together.

For a revolute joint, slip is `v = r qdot` and resisting generalized effort is
`r F`; for a prismatic joint they are `qdot` and `F`. This conjugate mapping
preserves the full articulated mass coupling and the opposite parent reaction.
Normal load, nominal contact area, revolute effective radius and heat fractions
are explicitly prescribed. The preload has no normal displacement/work in the
admitted coordinate. The source pressure is exactly load divided by nominal area.
The ordered interface is bound by `fs-contact`; surface A must be a thermal region
of the named child, B a region of its direct parent, retaining their original
bulk cards and caloric objects. There is no unnamed third heat destination.

Static/kinetic coefficients come from the existing canonical interface property
resolver. A scalar must explicitly declare `ConstantWithinValidity`; an exact
point sample is not promoted to a law over evolving temperature.
`ThermalInterfacePoint` keeps the two body temperatures distinct and
only supplies a mean temperature when explicitly declared. Each accepted endpoint
refreshes the original selected claims. The next mechanical interval therefore
uses the actual heated interface response, including thermally weakened friction.
The temperature-only constructor refuses rate, frequency, field, strain and
history-dependent responses/applicability without their evolving owners. Coefficient
curves and sampled surfaces may use one shared evolving temperature coordinate
(A, B or declared mean), with additional held pressure/composition coordinates.
Two evolving source-response temperatures refuse instead of treating point samples
as proof of support on a diagonal. Native source-line queries check continuous
support across every crossed knot/cell and the union of both coefficient breakpoints
checks `mu_k <= mu_s`. Per-step coefficient-change limits require split refinement.

Native regularization is an explicit positive speed and gives zero force at rest;
this does not claim static sticking, a contact onset/normal-compliance solve, wear,
texture-direction dependence, flash temperature, or a derived heat partition.
The two finite regions remain spatially lumped and solid. Thermal contact exchange
between them can be supplied separately by the existing thermal contact owner.
Normal force, area and radius do not change with expansion. Existing fixed-topology,
stationary-base and thermal-parameter-work limits still apply; reciprocal
thermoelastic work is not invented. The split remains first order and requires
time refinement independently of RK tolerance.

`Audit::friction_heat_j` is the mechanical loss already included in the thermal
owner's external heat counter; it is an internal transfer in the combined balance.
Numerical integration defects and inertia-parameter work remain separate accounts.
Each brake also retains the native cumulative two-destination `WorkLedger`.
There are at most 64 journal/brake loss channels in total. Every attachment and
advance is a candidate; source support, phase, mapping, coefficient, energy,
integration-budget or cancellation failure preserves motion, both heat stores,
source receipts and work history together. Source-line work polls the existing
checkpoint callback at bounded property/knot boundaries.

`tests/heated_articulated_dry_motion.rs` contains independent cube-inertia constant
deceleration with interface-data swaps and reversed motion, a coupled two-rotor
momentum/heat balance, prismatic translation, low-speed exponential decay including
rest, thermal-fade convergence against the analytically reduced coupled ODE,
aligned restart, wrong-body refusal, source-domain refusal and late cancellation.
These are synthetic constitutive fixtures, not measured brake validation. This
delivery has parser/source-review checks only; execution of these new regressions
is not claimed without a current-source compile/runtime result.

### Original speed-dependent dry friction on the shared mechanical/heat path

`with_rate_dependent_dry_joint_brakes` binds a `RateDependentDryJointBrake`
around the same ordered dry brake. Its explicitly typed m/s coordinate follows
the absolute physical child/parent slip speed; the sign still selects the
opposing generalized effort. Both friction coefficients retain the original
selected interface claims and support the entire declared interval from zero
to `maximum_slip_speed_m_s`. The reference context must declare zero speed.
Temperature-dependent curves or sampled surfaces keep one shared evolving
thermal response coordinate, with the existing ordered-body temperatures and
held preload pressure. Frequency, strain and frictional memory remain unowned.

At each thermal endpoint the native `query_line_typed` owner compiles the exact
piecewise-affine coefficient lines at that temperature. The union of their
source breakpoints must satisfy nonnegative `mu_k <= mu_s`, including between
different static and kinetic source knots. At most 256 combined breakpoints
are retained. Mechanical stages perform binary search and affine interpolation
on this cached line without allocation or material-database queries. A speed
outside the declared source interval refuses; no extrapolation or upper-speed
clamp changes the law. Ordinary temperature-only brakes keep their existing path.

The native speed-law regularization is preserved: traction uses the source
coefficient at `max(|v|, v_reg)` and ramps linearly by `|v|/v_reg` below `v_reg`.
The source interval must include that explicit positive regularization speed.
`DryBrakeState::rate_response` separately retains the actual speed-conditioned
material bundle/law and the traction sample speed/law. Thus the reported actual
material query does not disguise the numerical low-speed regularization.
Static coefficients provide the admitted capacity bound; this remains sliding
friction and does not add static sticking, rate-and-state memory or contact onset.

The same traction supplies native ABA generalized effort and integrated power,
and the original `DissipationStep`/`HeatPartition` deposits that work once into
the two finite bodies. Their updated caloric temperatures rebuild both complete
speed lines for the next interval. Continuous original-source temperature paths
are checked at speed breakpoints and accepted endpoint speeds. The union of old
and new breakpoints bounds each coefficient's thermal change throughout the
speed interval. This is the existing first-order thermal split, not proof of
arbitrary two-dimensional source support from corner samples. Source, rate,
coefficient-change, energy and cancellation refusal preserve the entire accepted
mechanical, thermal, material and work history.

`tests/heated_articulated_rate_friction.rs` exercises signed affine-speed rotor
or slider motion, two-body heat, source-law substitution, thermal feedback,
endpoint receipts, native constant-law compatibility and transactional refusal.
These are synthetic constitutive regressions, not measured brake validation.
Native execution must be reported separately from parsing and source review.

## Material interface damping and finite-body thermal feedback

With `dissipative-coupling`, `thermal::heating::motion::damping::DampedRigidPair`
retains two original `HeatedRigidBody` trajectories and their finite enthalpy
networks. An ordered `ResolvedLinearInterface` supplies a pure axial viscous
connector: explicitly sourced zero stiffness, positive damping over its fixed
declared area, and no constant-loss anchor. Attachments name original material
regions and reference body points. Existing source expansion moves those points;
their actual world separation determines the central impulse direction.
The caller establishes that points belong to the named regions and that the
lumped interface law represents the physical connection.

`MaterialDamper::temperature_side` explicitly selects the receiving cell whose
temperature supplies the interface law. Other original coordinates, surface
roles, property roles and selected claims are retained. `first_heat_fraction`
routes physical heat to side 0; side 1 receives the exact remainder. Neither an
average temperature nor an effusivity partition is invented. The connector has
no separate heat store. Original links and reservoirs remain with each body's
thermal network. `new` defaults to insulation between the bodies;
`with_thermal_contact` adds the ordered source-bound exchange described below.

Each step solves both public `fs-thermal::BackwardEulerStep` residuals using the
existing Newton-Krylov and fallible finite-difference owners. Unknowns are cell
energy increments in each body's original sorted order. Every trial starts from
the same accepted bodies and refreshes the source at the proposed temperatures.
A fresh final evaluation must pass local, global, and mechanical/thermal energy
gates before either history is returned. Unsupported sources, pending events,
nonlinear budgets, physical step limits and cancellation publish no endpoint.
The returned pair retains the accepted source for subsequent continuation.

For starting axial relative velocity v and summed native inverse effective mass g,
the frozen-geometry mode satisfies v_dot=-c*g*v. The exact impulse on the second
body is J=-v*(1-exp(-c*dt*g))/g. Deterministic `expm1` preserves small losses
without subtracting nearly equal numbers. The native equal-and-opposite
point-impulse owner updates both momenta. Independently calculated heat
D=v²*(1-exp(-2*c*dt*g))/(2*g) must agree with both its kinetic-energy change
and midpoint impulse work before it enters thermal storage once. The
implementation factors this heat through J, avoiding squared-velocity overflow
and cancellation between endpoint kinetic energies.
Central impulses conserve linear and total angular momentum in exact arithmetic.
Unlike midpoint damping, this subflow does not reverse axial slip at c*dt*g>2.
The caller still supplies a positive finite c*dt*g ceiling as a coupling-accuracy
budget for frozen attachment geometry and endpoint-temperature coefficients;
there is no artificial upper limit of 2 on that authored budget.
The original frequency domain must include
zero and the resolved relaxation rate; this does not establish broadband
physical validity or remove time-refinement obligations.

After the impulse, the original integrator advances actual positions and
orientations. Existing expansion/full-inertia transfer then updates configuration
while preserving world momenta. This is a first-order split. Its audit separates
physical dissipation, independently evaluated reservoir/authored heat, expansion
parameter work and native numerical drift. Mechanical heat generation is exactly
the physical damping loss. Expansion parameter work remains the existing explicit
unresolved thermoelastic-work boundary: this closes dissipative feedback, not a
general thermoelastic free-energy, entropy or coupled-passivity model.
Spring storage, dry friction, normal contact, connector mass and deformation
kinetics require their own owners.

The focused regression target is `heating_damping` with
`--features dissipative-coupling`. Manufactured sources exercise exact
impulse/heat, material-temperature feedback, continuing trajectories and joint
refusal. G1 compares weak and stiff relaxation against the continuous
exponential solution, including off-centre angular recoil and source-dependent
heat. G3 checks that constant axial coefficients give the same velocity and
integrated heat under 1/2/8 timestep partitions; split positions are explicitly
excluded from that equivalence. These tests specify implementation checks, not measured validation;
native execution must be reported separately from source review.

### Ordered thermal exchange through the same damping interface

`DampedRigidPair::with_thermal_contact` binds the shared `ThermalInterfacePoint`
to the existing complete interface bundle, which must already contain the
canonical area-specific thermal-contact resistance alongside stiffness and
damping. Admission retains the same interface card, ordered actual receiving
bulk cards, original claim pins, coordinate schema and fixed external
conditions. The declared side selected by `temperature_side` supplies the
mechanical layer-temperature coordinate `T`; both side temperatures, optional
phase fractions and any explicitly declared mean follow their actual caloric
states. No mean temperature is inferred.

The original mechanical interface area A and sourced resistance R'' [m² K/W]
supply G=A/R'' [W/K]. At every joint backward-Euler trial the complete original
bundle refreshes together, and Q=dt G (T_A-T_B) enters the first network as -Q
and the second as +Q. Each network retains its original cells, conduction,
reservoirs and authored sources. Generated dashpot heat keeps its explicit
partition. `contact_heat_to_second_j` and `contact_conductance_w_k` expose
internal transfer separately from dissipation, external heat, expansion
parameter work and numerical drift.

This is a fixed-area, negligible-storage connection between lumped thermal
nodes. It infers no bulk half-cell resistance, evolving gap, contact active set
or pressure law. Source refusal, cancellation or failed energy closure returns
neither proposed body. Cloning and the third `into_parts` component preserve
the contact binding. The `heating_damping` regressions cover unequal starting
temperatures in both side orders, data-only nonlinear resistance swaps that
alter both thermal histories and motion, lossless restart and atomic refusal.

## External impulses on continuing heated material bodies

`thermal::heating::motion::loads::MaterialAttachment` identifies an original
material region and a point in reference body coordinates. The current source
expansion maps that point about the region's original fixed point; the existing
principal-frame owner supplies its actual centre-of-mass-relative arm.
`HeatedRigidBody::material_point_kinematics` exposes that same world point,
velocity and angular velocity for an external load or contact owner.

`apply_material_impulses` applies an explicitly bounded, ordered batch of native
point-impulse events to a private candidate. Each impulse uses the existing
`fs-mbd::RigidBodyState::apply_impulse_at_body_point` owner and the current
source-derived mass and full inertia. Signed external work is independently
evaluated as impulse dot midpoint point velocity and compared with native work
and the actual kinetic-storage change, at both event and batch level. Extraction
of mechanical work remains signed; it is not relabeled as generated heat.

Accepted events retain the original thermal cells, sources, event cursor,
configuration, pose and physical clock. The returned body continues through the
same thermal/mechanical advance, so subsequent heating updates its inertia
without discarding the applied momentum. Failed attachment admission, native
dynamics, work bounds or cancellation publish no partial batch. The audit keeps
the ordered native receipts and separate external-work/storage accounts.

This is an instantaneous mechanical-input boundary. The caller supplies the
physical impulse law, the other body's reaction and any separately resolved
impact/friction heat. It does not infer a contact active set, a force-holding
duration or a continuous-force time integrator. Material coordinates do not prove
geometric contact or membership inside a region; the geometry owner supplies
that physical correspondence. Focused tests in `heating_loads` exercise analytic
off-centre work/momentum, continued heating, source-only density and expansion
changes, and atomic refusal. Native execution is reported separately.


## Conserved finite-bath buoyancy

`hydrostatic::FiniteHydrostaticTank` uses the original non-overlapping
`DisplacementMesh` tetrahedral clipping and source fluid snapshot to solve
`A*h - V_sub(h,pose) = V_liquid` for a rectangular tank's free surface.
Liquid inventory and source-derived mass stay fixed as the body rises, sinks,
rotates or expands through the existing `HydrostaticReservoir` boundary.
A bounded safeguarded secant reports its actual volume defect and work count;
dry/full queries reuse cached complete-mesh moments. No wet-vertex fractions,
body-density substitutions or implicit overflow sources participate.

The original displaced-volume centroid supplies the force and torque. The
pressure potential is the finite liquid's gravitational-energy change from
the empty-tank level,
`rho*|g|*(integral_sub(h-z)dV - V_sub^2/(2*A))`; adding the infinite-reservoir
potential again would double count storage. Native endpoint-load Verlet and
its absolute energy-defect gate therefore include the waterline's response.
This is instantaneous hydrostatic equilibration: fluid inertia, sloshing,
hydrodynamic drag, added mass and tank motion are outside this model.

Admission requires one homogeneous incompressible liquid, a stationary
rectangular tank aligned with gravity, and a caller-admitted non-overlapping
displacement envelope strictly above the floor and inside the side walls.
The body's top may emerge above the rim. A bounding footprint preserves
positive open waterplane area; wall/floor contact, a sealing piston,
overflow or an unmet volume/evaluation budget refuse without a candidate.
No normal moving-wall or resolved free-surface capability is implied.

G1/G3/G4 definitions in `tests/hydrostatic/finite_tank.rs` exercise an
independently integrated bath energy, dry/full/partial displacement, force and
finite-rotation torque as potential derivatives, arbitrary world frames,
finite-bath heave on the original time integrator, overflow and cancellation.
The heave reference is `k=rho*g*a*A/(A-a)`, which differs from the prescribed
infinite-reservoir stiffness `rho*g*a`. These are code regression definitions,
not a claim of executed or experimentally validated sloshing dynamics.

`FiniteHydrostaticTank::rebind_source_at_pose` carries that exact liquid mass
to one externally supplied new source state. It uses `V_new=M/rho_new`, the
same tank/gravity and original clipping/root solve at one held body pose.
Equal-density updates preserve volume and fill bits; the new source is frozen
after one checked transport evaluation. `FiniteTankDensityChange` includes the
change of the empty-bath datum `M*|g|*h_empty/2` as well as the native relative
displacement potential. Their sum is the complete liquid gravitational-storage
change, including expansion when the body is dry. The external thermal/EOS
owner must account for this energy and any caloric/ambient-pressure work;
the update does not supply free energy, integrate heat or model fluid motion.
`FluidTransport` has no material/composition identity, so another admissible
state of the same single-phase liquid is an explicit caller obligation, not
inferred from equal numerical tuples. Overflow, source refusal, failed fill or
late cancellation returns neither a new tank nor a partial audit. Focused
regressions exercise analytic energy/waterline changes, continued native body
motion, the dry-body datum, same-density exactness and atomic refusal.

### Several moving bodies in one finite liquid inventory

`FiniteHydrostaticTank::load_bodies` and `step_bodies` admit 1..=64 independently
moving material frames/envelopes within the original total displacement-cell
budget. One surface solves `A*h - sum(V_sub,i) = V_liquid`; the original source
density supplies each body's displaced-fluid mass, buoyancy and torque. The
liquid potential is `rho*|g|*(sum(I_depth,i) - sum(V_sub,i)^2/(2*A))`, retaining
the cross-body displacement term and appearing exactly once in batch storage.
`HydrostaticBuoyancy` carries force/moments without a duplicated fluid potential.
Prepared frame maps and accepted clipped moments are reused; no combined mesh
or source refresh is performed.

Native `RigidBodyIntegrator::begin_verlet` / `VerletStage::finish` split the
existing callback integrator without changing its arithmetic. All initial loads
precede every native half-kick/drift; one shared endpoint waterline supplies every
final half-kick. One absolute total-energy gate and final cancellation precede
publication of the entire batch. Original single-body loading and callback
stepping remain supported. Bodies must remain disjoint and retain the same
bindings/source/inventory during the accounting window; contact, collision
detection, fluid inertia, waves and damping are not inferred. Regressions check
independent shared volume/energy and cross-body loading, each body's force/torque
potential gradient, both collective heave modes with time refinement, exact
singleton parity, collective-only overflow, frozen sources and batch rollback.

### Binary liquid miscibility in finite tanks

`FiniteLayeredHydrostaticTank::from_binary_equilibrium` consumes the actual
one- or two-phase inventory from `fs-material`'s source-resolved binary liquid
equilibrium. A homogeneous solution supplies one layer; coexistence supplies two
composition-dependent liquid states, ordered by their sourced density. The
original phase owners and property receipts are borrowed directly. Their
conserved masses remain exact rather than being reconstructed by multiplying
the resolved density and derived volume. Amount-based lever fractions are never
treated as mass or volume fractions. The original finite-tank volume solver,
buoyancy/potential calculation and native body integrator remain the owners of
geometry and mechanical evolution.

The equilibrium temperature, composition and source context remain frozen over
the mechanical accounting window. Hydrostatic pressure does not re-evaluate
the coexistence law. Temperature/composition changes require a newly evaluated
equilibrium and tank; constructing these states does not account for thermal
work, finite-rate mixing, entrainment, capillarity or fluid inertia. Focused
synthetic-source regressions check a temperature-induced one/two-phase change,
unequal-molar-mass species conservation, density sorting, exact retained phase
masses, independently calculated interface heights and buoyancy, changed native
motion and cancellation before publication.

The `sourced_heat_crosses_miscibility_gap_and_changes_native_buoyancy`
regression carries an independently computed sensible-plus-mixing heat input
through `BinaryLiquidCaloricLaw`'s temperature solve, original phase transport,
finite interface heights and native body motion. Its synthetic pure-Cp source
endpoints are explicitly qualified, with no measured-pair accuracy claim. The
caloric and mechanical accounting windows remain separate snapshots; this is
not a combined thermal/gravitational energy balance during interface motion.

### Conserved finite immiscible layers

`FiniteLayeredHydrostaticTank` retains one checked source snapshot and one
positive volume per homogeneous immiscible liquid, supplied bottom-to-top.
Densities cannot increase upward. The original finite-tank solver finds every
interface from `A*h_i - V_sub(h_i) = C_i`, where `C_i` is the cumulative liquid
volume below that interface. The individual inventories and source-derived
masses stay fixed as the body moves; no prescribed interface hides an infinite
fluid reservoir. Each cumulative residual has the original absolute volume
gate; an individual layer residual is the difference of adjacent residuals.

Nonnegative density jumps combine the original displaced volumes, first moments
and finite-bath potentials. This yields density-weighted buoyancy and torque
whose pose derivatives match the actual liquid stack's gravitational-storage
change from the same empty-tank inventories. It avoids subtracting nearly equal
thin-layer cut moments. The existing native endpoint-load Verlet step consumes
that potential and recomputes moving interfaces at both endpoints. Single-body
load and step evaluation allocate nothing after construction; uniform-density stacks
reuse the exact original total-inventory load. The explicit interface query
returns at most 32 geometry records, with original volume defects and work counts.

Source refusal, unstable ordering, lost inventory, unresolved interface order,
overflow, geometry failure and late cancellation publish no proposed result.
The same fixed-tank and envelope restrictions apply. Immiscibility and source
applicability remain caller obligations; no fluid inertia, mixing, entrainment,
capillarity, phase change or compressible EOS is inferred. Focused regressions
check independent two-liquid mass/energy integrals, force and torque gradients,
native interfacial heave, uniform identity and source/rollback behavior.

`FiniteLayeredHydrostaticTank::{interfaces_at_bodies, load_bodies, step_bodies}`
retain every immiscible inventory while all body envelopes share each cumulative
interface. Nonnegative density jumps combine original per-body displaced mass
moments and one complete stack gravitational potential, including cross-body
displacement terms. Geometry admission and transforms are prepared once; one
cuts buffer is reused across all roots and final wrenches are assembled once.
The existing native batch Verlet owner advances every body against the same
endpoint interfaces and applies one complete mechanical-energy gate.
Uniform-density stacks delegate exactly to the total-inventory tank. Storage
is bounded by the existing 32-layer, 64-body and total-cell limits; overflow,
invalid geometry or cancellation publishes no partial batch. Sources stay
frozen and envelopes must remain disjoint. The quasistatic model does not
resolve mixing, waves, fluid inertia or contact. Focused native cases check
independent layer volumes, buoyancy centers and liquid energy, twelve force
and torque derivatives, density-contrast collective modes, exact singleton
and uniform parity, and atomic refusal.

`FiniteLayeredHydrostaticTank::rebind_sources_at_pose` updates one externally
supplied source state per retained liquid at a held body pose. Each individual
mass and the original total are copied exactly across repeated updates;
`layer_masses_kg` exposes those inventories without a `rho_new*V_new` round trip.
The new volumes `V_i=M_i/rho_i` feed the same cumulative interface solves.
All source snapshots are queried once. Unchanged densities retain volume bits;
an entirely unchanged density stack reuses interface records with zero
gravitational-storage change.
Density-order inversions refuse without rearranging, mixing or relabeling matter.

`FiniteLayeredTankDensityChange` adds the native displacement-potential change
to `sum_i M_i*|g|*Delta[(h_empty,i-1+h_empty,i)/2]`. This empty-stack reference
term includes lifting upper liquids when a lower liquid expands, even with a
dry displacement envelope. The sum is the complete fluid gravitational-storage
change at the fixed floor datum; the world-elevation constant cancels because
each material mass is conserved. The external source owner accounts for this
storage together with its thermal/EOS closure and caloric/ambient-pressure work;
no heat or momentum transfer is synthesized. Original and proposed sources remain
available on their respective immutable tanks. Same-liquid identity remains a
caller obligation. Count, source, ordering, volume, overflow, geometry, energy or
cancellation failure returns neither new tank nor audit. Focused cases exercise
independent two-liquid energy/interface changes, continued native motion, upper
liquid lift, repeated mass preservation, exact one-layer parity and atomic refusal.

`FiniteHydrostaticTank::rebind_source_at_bodies` and
`FiniteLayeredHydrostaticTank::rebind_sources_at_bodies` extend the same closed
inventory update to all held body envelopes. Each source is sampled once,
original total and per-liquid masses are copied exactly, and `V_i=M_i/rho_i`
drives the shared interface solves. One complete liquid gravitational change
includes empty-stack storage, upper-liquid lift and displacement cross terms.
Uniform old/new fills reuse prepared geometry; layered interface geometry and
potential are reduced together without wrench assembly or duplicate roots.
Defaulted pose/fill parameters retain the original single-pose audit API, while
batch records carry ordered original-body transforms and shared interfaces.
Same-density updates preserve geometry bits and zero work; native batch motion
continues with the proposed immutable tank. Physical identity, immiscibility,
nonoverlap and quasistatic thermal/EOS work remain caller obligations. No
expansion momentum impulse or caloric heat is inferred. G1/G3/G4 native cases
check independent bath/stack integrals, continued motion, repeated exact mass,
dry upper-layer lift, singleton/uniform parity, frozen sources and collective
or late refusal.

## Buoyancy through gas and layered liquid reservoirs

`hydrostatic::LayeredHydrostaticMedium` accepts an optional upper
`FluidTransport` owner plus at most 32 strictly ordered, finite interface depths.
Each original source supplies one retained density snapshot; density must not
decrease downward. With no upper fluid the first interface is a free surface;
with no interfaces a supplied gas or liquid fills the entire local reservoir.
The single-fluid `HydrostaticMedium` retains its original load and source semantics.

Force is `-g integral rho dV`, acting through the displaced-fluid mass centroid.
The geometric centroid and displaced mass remain separately available. Positive
density-jump combinations of the existing analytic tetrahedral clips integrate
force, torque and continuous pressure potential without subtracting nearly equal
thin-layer cut volumes. Cached whole-envelope moments make the uniform ambient
contribution O(1); load evaluation allocates nothing and polls at interfaces and
cells. Both medium types advance through the same native endpoint-load mechanics
and absolute energy-defect gate, with fresh geometry at each endpoint.

This is a frozen, piecewise constant-density, quasi-static reservoir model.
Rebuilding it after source changes is model replacement. No waves, added mass,
drag, capillarity, entrainment, unstable stratification, compressible atmospheric
profile or finite-container reaction is claimed. The `hydrostatic` G1/G3/G4
tests cover analytic three-fluid moments, gas pressure/temperature-dependent
lift, force/torque potential derivatives, native motion, interfacial heave and
transactional cancellation/source refusal.

## Continuous density stratification and neutral-depth restoring motion

`hydrostatic::LinearDensityHydrostaticMedium` retains the original surface
`FluidTransport` snapshot and an explicitly authored finite nonnegative density
gradient. Below the planar free surface its profile is `rho(d) = rho0 + beta*d`,
where downward depth is measured along the same gravity used by native mechanics.
Surface density is positive; negative gradients, invalid depth queries and
unrepresentable moments refuse. Above-surface density is neglected.

The original tetrahedral clipping owner integrates the positive `d*dV` measure
analytically. Its centroid and mean depth supply both `integral x*d dV` and
`integral d^2 dV`; evaluating density only at the geometric centroid would miss
the buoyant torque. Force, torque and `|g| integral(rho0*d + beta*d^2/2) dV`
pressure potential describe the same configuration. Loading is O(cells) without
allocations, and the extra degree-two arithmetic compiles out of the existing
uniform/layered paths. A zero gradient delegates to the original uniform load.

The shared `HydrostaticReservoir` interface supplies native endpoint-load Verlet
motion, the absolute energy-defect gate and existing thermal-expansion coupling.
A fully immersed body can now restore toward the depth where displaced-fluid
mass balances its conserved material mass. Body mass and inertia never change
with ambient density. G1/G3/G4 regressions in `tests/hydrostatic/linear_density.rs`
cover independent slab/simplex integrals, tetrahedron order, force/torque potential
derivatives, native second-order neutral-depth motion, uniform-limit parity,
retained sources and cancellation/refusal.

This is a prescribed static hydrostatic density profile, not an inferred EOS or
a transported composition/temperature field. Source/profile validity and depth
applicability remain caller obligations. Mixing, diffusion, entrainment, waves,
drag, fluid inertia, added mass and reciprocal heat remain outside this model.
Its regression evidence is numerical and does not establish empirical validity.

### Sampled continuous density profiles

`hydrostatic::DensityProfileHydrostaticMedium` binds up to 32 original
`FluidTransport` sources at strictly increasing depths, beginning at the free
surface. Each source is resolved once and retained with its actual snapshot.
Positive density must not decrease downward. Between samples it varies
linearly; below the final sample it has the explicitly declared constant
continuation. Thus the slope may flatten or steepen across several thermoclines
without pretending that one global gradient or cell-centroid density describes
the reservoir. This is a prescribed static profile, not an inferred EOS.

The original tetrahedral clipping owner now also integrates a slab directly
between two planes. Within each slab, positive volume and depth moments give
the exact affine-density mass and first moment, and the quadratic pressure
potential. The sum uses positive physical slab contributions, avoiding
subtraction of nearly equal submerged volumes or cancellation of signed slope
corrections. Force, buoyant torque and pressure potential therefore describe
the same configuration, including interface crossings. Loading allocates
nothing and performs O(cells × samples) work; cancellation is checked between
bounded cell operations. Uniform profiles delegate to the original uniform
load and native step bitwise.

The shared `HydrostaticReservoir` implementation feeds the existing native
Verlet motion and thermal-expansion coupling without replacing body mass or
inertia. G1/G3/G4 tests in `tests/hydrostatic/density_profile.rs` compare against
independent column integrals, force/torque potential derivatives, profile
refinement, original uniform behavior and second-order neutral-depth motion.
Source reuse and cancellation/refusal are also exercised. There is no claim
of transported density, moving thermoclines, mixing, drag, added fluid mass,
waves or empirical validation; source support and deep continuation remain
caller obligations.

## Source-bound creeping-flow motion of a sphere (MR57)

`VolumeMoments::sphere` supplies analytic volume and centroidal moments to the
existing material-to-inertia compiler. `creeping_flow::CreepingSphere` retains
the original `FluidTransport` source, resolving its coherent density and
dynamic viscosity once for a frozen isothermal reservoir. Its declared radius
must agree with a single uniform spherical material region's volume and full
inertia. This comparison rejects incompatible bodies but does not certify a
shape from moments alone; the spherical boundary is explicit model data.

The Stokes force is -6*pi*mu*a*(v-U), rotary torque is -8*pi*mu*a^3*omega,
and fully immersed buoyancy is -rho_fluid*V*g. Body density therefore changes
inertia and settling, fluid density changes buoyancy and regime admission,
and viscosity changes both translational and rotational response. No material
name, empirical drag multiplier, reference mass or independent damping setting
selects those quantities.

`step` closes the existing `RigidBodyIntegrator::step` midpoint force relation
algebraically and passes the resulting wrench to that original owner. It never
advances a second momentum, position or attitude state. Endpoint and midpoint
loads are evaluated from the corresponding actual velocities. Viscous heat is
dt*(6*pi*mu*a*|v-U|^2 + 8*pi*mu*a^3*|omega|^2) at the midpoint. Maintaining a
nonzero uniform background velocity supplies dt*F_drag dot U. An independent
balance checks kinetic, gravitational and buoyancy-potential change plus
viscous heat minus background-flow work; numerical residual is neither
physical heating nor source work.
The fluid is an external reservoir, so these reported transfers must not be
deposited a second time by a caller claiming the same accounting boundary.

This bounded reduction admits translational and rotational Reynolds limits
no greater than 0.1. The fluid diffusion time a^2/nu relative to the fastest
body relaxation time must fit a separate caller-declared limit no greater
than 0.1. The physical step is bounded by a declared fraction of that body
relaxation time. These are explicit approximation/admission limits, not
certified continuum errors. Time refinement is required even when energy
closure is small. The conservative timescale gate excludes, in particular,
many density-matched solid/liquid transients that need fluid inertia/history.

The model is fully immersed, unbounded, no-slip, incompressible, Newtonian and
quasi-steady. It supplies no Basset initial-layer/history force, added mass,
walls, particle interactions, free-surface forces, rarefaction, turbulence,
thermal evolution or other exterior/gap resistance. Continuum validity and
actual spherical geometry remain caller obligations. Source/geometry/regime
failure, work-budget failure or cancellation returns no proposed state.

`step_with_wrench` composes an independently held world COM force and
principal-body free couple with the Stokes load inside the same native
midpoint solve. Gravity and the fluid wrench are already included and must
not be supplied a second time. Its linear predictors include the drive, so a
driven sphere approaches the force/torque-balanced terminal rates without a
separate explicit drag kick. `applied_work_j` is dt times the applied wrench
paired with those same midpoint rates. The independent balance subtracts
that work separately from maintained-flow work; neither is relabeled as
viscous heat. A world-held couple or offset-point force needs attitude-aware
stage evaluation and is not represented by a held body-frame torque.

G1/G3/G4 synthetic tests in `tests/creeping_flow.rs` compare actual repeated
native trajectories with independent settling and rotary-decay formulae,
demonstrate source-only body/fluid substitution, check second-order time
refinement, separate maintained-flow work from heat, and exercise geometry,
regime and transactional refusals. This is a bounded MR57 capability; it does
not close the broader exterior/gap-flow bead or claim empirical validation.

### Exact held Stokes relaxation on the same material sphere

`CreepingSphere::step_exact` and `step_exact_with_wrench` explicitly select
`fs-mbd::linear_drag::IsotropicLinearDrag`, using the original body's mass and
inertia and the existing frozen source's translation/rotation resistances.
Sourced Navier slip changes those same coefficients; no alternative material
or drag formula is introduced. Body gravity, buoyancy and an optional held
world force act throughout the analytically integrated velocity/displacement
path. Spherical free-spin decay also advances its exact integrated attitude.
Nonzero applied torque and selected rotational lift refuse rather than being
omitted or advanced with an incorrect fixed-axis rotation.

`ExactCreepingStepControls` retains a positive work-defect budget and finite
duration but imposes no midpoint relaxation-fraction ceiling. Source, geometry,
Reynolds and fluid-diffusion admission remain in force. Relative velocity lies
on the straight segment between its endpoints and free spin only decreases,
so endpoint speed checks bound the whole exact held interval. Independently
integrated heat and background-flow work remain separate from external-force
work and actual kinetic/gravity/buoyancy storage. These are numerical-model
checks, not a claim that large intervals resolve changing reservoirs, fluid
history or contact. The existing midpoint and thermal APIs are unchanged.
`tests/creeping_flow/exact.rs` checks material-only substitutions, Navier-source
coefficients, long-step settling and entrainment, held drives and retained
regime/cancellation refusal.

### Source-bound Navier slip on the same native sphere

`CreepingSphere::with_navier_slip` accepts a `navier_slip::NavierSlipBoundary`
borrowed from the existing `ResolvedInterfaceStatePoint`. The canonical
`navier_slip_length` is a finite nonnegative length in metres on an ordered
solid/fluid interface, not a fitted drag multiplier. The complete source and
query receipts remain reachable. The selected claim must be constant within
its validity with only fixed external conditions; sampled temperature, rate,
stress or history dependence is not silently frozen. Surface A must match the
original solid material, and its `T` support is checked against actual solid
temperature. Both interface and solid `T` descriptors must denote absolute
kelvin (legacy untyped, dimensional temperature or static absolute-temperature
semantics); a pressure or temperature-difference axis named `T` is not kelvin.
Thermal admission uses the current configured solid, so its older mass-reference
temperature need not lie inside a newly selected interface's support.
The generic `FluidTransport` trait does not expose material
identity: assigning surface B to the actual surrounding fluid and maintaining
the other interface conditions is an explicit caller obligation, not a
verified inference from matching viscosity or density.

For radius a and physical slip length b, translation uses
6*pi*mu*a*(1+2b/a)/(1+3b/a), while rotation uses 8*pi*mu*a^3/(1+3b/a).
These are the homogeneous impermeable Navier-boundary solutions in Ichiki,
Kobryn and Kovalenko, <https://arxiv.org/abs/1302.0461>, Eqs. (44), (49), (54).
The b=0 arithmetic preserves the original no-slip load and native step exactly.
Large finite b approaches the shear-free translational resistance 4*pi*mu*a
and vanishing rotary resistance; unrepresentable finite-slip coefficients
refuse rather than inventing an exactly shear-free surface.

The corrected coefficients enter the SAME midpoint wrench, driven motion,
relaxation timestep and diffusion admission. Reynolds numbers and displaced
fluid use actual geometric radius. The heat/work receipt counts total bulk
viscous plus interfacial-friction dissipation in its external-reservoir account;
it does not infer a solid/fluid heat partition. A positive-slip sphere refuses
the existing no-slip Rubinow--Keller and unsteady/Basset/rotational-memory
entry points. Selecting slip after persistent rotational lift retains that
selection for b=0 and refuses b>0. Selecting lift after b>0 leaves the selection
explicit but makes ordinary loads, steps and thermal adapters refuse; neither
builder order silently drops a law. Thermal radius rebuilds retain both the
original interface and selected lift. The separate finite-Reynolds owner constructs its own no-slip
boundary and cannot inherit this interface implicitly. No rarefaction,
permeability, heterogeneous slip, bubble dynamics or finite-Re slip law is
claimed. Focused scalar and native-motion tests cover exact limits, source
substitution, work closure, regime admission and unsupported-law refusal.

### Rotational lift on the same material-defined sphere

`CreepingSphere::load_with_rotational_lift` and `step_with_rotational_lift`
explicitly select the leading Rubinow--Keller transverse force
`F_lift = pi*rho_fluid*a^3 * (omega_world cross (v-U))`; the latter accepts
`Wrench::ZERO` or the same held external COM force/body couple as the original
driven step. The source's fluid density, declared spherical radius, actual
native spin and relative translation determine the force. Body density still
determines inertia, not the lift coefficient. Construction remains Stokes-only.
`with_rotational_lift()` explicitly selects the same law for ordinary `load`,
`step`, driven steps and the existing heated-sphere adapters;
`rotational_lift_enabled()` exposes that selection. The one-step explicit
methods remain equivalent to the selected reservoir.

Thermal radius rebuilds preserve both this selection and the original frozen
transport snapshot. Every fixed-configuration mechanical interval uses its
current radius and native angular momentum/inertia, and the updated endpoint
is admitted again. This reaches prescribed heating, composed heat observers
and source-bound surrounding-fluid conduction without another motion or heat
integrator. Lift contributes to maintained-flow work but never to viscous heat
or solid caloric storage. The thermal owner's existing expansion-flow omissions
and refinement requirements still apply.

Unsteady-history construction explicitly refuses a reservoir with selected
quasi-steady lift, including the rotating-history entry point, before creating
history. The two physical approximations are not silently combined or dropped.
Ellipsoid and finite-Reynolds owners retain their own force laws.

The shared midpoint implementation solves drag and the transverse skew term
simultaneously through a closed-form 3-by-3 inverse, without iterative solves
or allocations. The original rigid-body integrator advances the only motion
state. `lift_force_world_n` retains the transverse contribution separately;
it does no relative translational work and adds no viscous heat. Maintaining
the uniform background flow supplies `(F_drag + F_lift) dot U`, which enters
the existing work-energy balance exactly once. A held external force/couple
remains a separate work account. The same initial, midpoint and endpoint
Reynolds checks, diffusion/relaxation limits, cancellation and transactional
energy acceptance apply.

This is a quasi-steady small-Reynolds asymptote for an unbounded uniform
Newtonian fluid, following Rubinow & Keller, JFM 11 (1961), 447--459,
<https://doi.org/10.1017/S0022112061000640>. It does not extend the empirical
finite-Reynolds sphere lane to spinning balls, infer a cylinder circulation
law, or supply shear/Saffman lift, wall corrections, resolved wake reaction
or unsteady fluid memory. G1/G3/G4 coverage in
`tests/creeping_flow/rotational_lift.rs` checks signed force and density/radius
scaling, frame/boost covariance, zero-slip/spin limits, native midpoint and
work agreement under a general drive, second-order convergence to an
independent curved trajectory with decaying spin, and regime/cancellation
refusals. Synthetic source cards establish these numerical properties, not
measured-material or high-Reynolds physical validation. The heated-motion and
heated-fluid batteries additionally check signed trajectory deflection,
current-radius/current-spin force reconstruction, fixed-configuration native
step equivalence, restart composition and the original heat/work accounts.

## Source-bound finite-Reynolds sphere drag

`creeping_flow::finite_reynolds::FiniteReynoldsSphere` reuses the original
fluid snapshot, single uniform spherical material geometry and native rigid
body. It extends translational resistance to the empirical Schiller--Naumann
law `F = -6*pi*mu*a*(1 + 0.15*Re^0.687)*(v-U)`, with diameter-based Reynolds
number and a regular zero-slip Stokes limit. `U` is the prescribed undisturbed
reservoir velocity. The declared Reynolds ceiling cannot exceed 1000.
The primary formula reference is van Wachem et al., JFM 1018 (2025), A41,
section 3.2, equations (3.5)-(3.6), DOI `10.1017/jfm.2025.10526`.

The nonlinear native midpoint relation reduces to one monotone speed equation.
A safeguarded Newton solve uses its analytic tangent, deterministic `fs-math`
power and at most 64 cancellation-aware iterations, without heap allocation.
The original `RigidBodyIntegrator::step` advances the only body state.
Both endpoints and the midpoint must satisfy the Reynolds and fluid/body
timescale limits. The existing step controls now bound `dt*c_tangent/m`,
where `c_tangent = 6*pi*mu*a*(1 + 0.15*1.687*Re^0.687)`; its upper bound of
one prevents a drag-only velocity reversal. Excessive steps refuse and need
refinement. The result retains actual native motion, solve residual/iterations,
fluid heat, maintained-flow work and an independent work-energy residual.

`step_with_wrench` supplies a separately held external world COM force to
that same nonlinear midpoint solve. It refuses nonzero applied torque as
well as nonzero initial spin. Applied-force work is evaluated at the actual
native midpoint velocity and reported separately in `applied_work_j`; the
energy residual is storage change plus fluid loss minus maintained-flow and
applied work. All endpoint, midpoint, timescale and cancellation checks remain
active with a drive. Rapidly changing forces still require time refinement
and admission of the neglected unsteady flow, not merely work closure.

This is an isolated, nonrotating, unbounded, incompressible, Newtonian,
quasi-steady sphere reduction. Nonzero spin refuses; no rotary resistance,
Magnus lift, Basset memory, added mass, free surface, particle/wall interaction,
rarefaction or compressibility law is silently combined with this correlation.
Continuum, Newtonian and incompressible applicability remains a caller/source
obligation; `FluidTransport` alone cannot enforce Mach or Knudsen limits.
Fluid diffusion over the radius relative to local tangent body relaxation
must remain below the caller's limit in (0,0.1]. This conservative screen is
not a certified error bound for neglected unsteady flow or empirical drag.
The existing creeping/unsteady owners retain their narrower physical models.

G1/G3/G4 regressions in `tests/creeping_flow/finite_reynolds.rs` check the
zero-slip and Stokes limits, second-order native velocity/position refinement
against a closed-form nonlinear decay solution, material-only source swaps,
buoyant terminal settling, Galilean invariance, maintained-flow work and
late transactional/refinement/regime refusals. They test the numerical model,
not measured sphere drag accuracy, and do not close the full MR57 bead.
`tests/creeping_flow/driven.rs` adds independent forced Stokes translation,
rotation and position convergence, accumulated drive/flow/heat balance, and
finite-Reynolds terminal motion under a prescribed force. A uniform frame
boost preserves the latter's slip and heat while changing its two work
accounts consistently. Invalid forces, applied spin and out-of-regime drives
refuse without publishing a candidate.

## Unsteady buoyant sphere with reciprocal viscous memory

`CreepingSphere::unsteady_motion` starts the original nonrotating material
sphere comoving with its uniform fluid. Body mass, displaced-fluid mass,
dynamic viscosity, geometry, gravity and the existing Reynolds cap retain
their original owners. The native rigid-body midpoint advances the only body
trajectory. Its load includes Archimedes force, steady Stokes resistance,
exact instantaneous added mass `rho*V/2`, and positive spectral Basset branches.
Each branch exchanges equal/opposite force with the body and retains its own
momentum and kinetic storage. Algebraic elimination of their common midpoint
coupling costs O(branches), without a dense solve or growing history buffer.

Branch rates and positive mass/resistance come directly from the square-root
impedance's spectral integral, without fitted poles. The log-grid and both
omitted cutoffs are explicit numerical resolution. `impedance_kg_s` exposes
the actual discrete operator; the omitted-tail bound excludes quadrature and
time error. Refine all three spectral axes and dt on the intended time window.
The steady Stokes coefficient and added mass remain exact at every resolution.
Initial native momentum must equal the authored `mass * ambient_velocity`
exactly, and spin must vanish. Endpoint slip is evaluated as `(p-mass*U)/mass`:
velocity-conversion roundoff cannot seed drag or fluid history in an exactly
comoving held flow. Rounded velocity equality alone does not admit an initial
momentum mismatch; no tolerance or clipping supplies missing prehistory.
Clones retain all accepted memory;
resuming never reconstructs it from current body velocity alone.

Each accepted step reports represented fluid storage, viscous heat, native
body storage, gravity/buoyancy potential and a separate absolute energy defect.
Generalized body-plus-spectral impulse closes against buoyant weight and the
eliminated stationary Stokes exterior. These spectral coordinates are not
pointwise fluid velocities or total finite-domain fluid momentum. Numerical
residuals are not heat. Source, regime, energy/impulse or cancellation refusal
returns neither proposed body nor memory history.

This is linear unsteady Stokes flow, not quasi-steady drag with its density
gate disabled. The diffusion-time restriction is replaced by represented
fluid inertia/history. It admits rising, neutral and sinking densities under
the same equations. It does not resolve convection or its late-time Oseen
correction, spin, compressibility, free surfaces, walls, other particles,
non-Newtonian transport, thermal evolution or a finite heat destination.
`tests/creeping_flow/unsteady.rs` supplies G1/G3/G4 analytic impedance and
inverse-Laplace settling ladders, source-density acceleration/direction,
native receipt identity, storage/heat closure and restart/late cancellation.
The quiescent force-law reference is Candelier et al., JFM 954 (2023), A25,
equation (1.1), DOI `10.1017/jfm.2022.1015`.

`step_with_flow_acceleration` advances the accepted uniform ambient velocity
with held world acceleration on this SAME native midpoint and history owner.
The slip equation is `(m_body+m_added)*w_dot = F_applied +
(m_body-m_fluid)*(g-a_ambient) - c*w - history`, with `w=v-U`.
The original displaced-fluid mass supplies the separate pressure-gradient
force `m_fluid*a_ambient`; added mass reacts to relative acceleration.
This is the uniform-flow reduction of Maxey & Riley, Physics of Fluids 26
(1983), 883–889, DOI `10.1063/1.864230`. It does not infer spatial convection,
ambient strain/vorticity, Faxen corrections or a finite-vessel fluid solution.

The accepted ambient velocity travels with the body, clock and all history;
ordinary `step`/`step_with_wrench` hold that current velocity. Initial native
momentum is authored as `mass*U` from the supplied ambient flow;
no arbitrary slipping prehistory or velocity impulse is silently inserted.
The existing spectral-velocity getter returns RELATIVE branch velocities in
world axes. Added-mass and branch energies/momenta use those same relative
coordinates; native dry-body energy remains in the inertial world frame.
The prescribed flow supplies explicit work
`dt*(m_fluid*a_ambient dot v_mid + F_disturbance dot U_mid)`.
`F_disturbance` includes drag/history/added mass and excludes pressure/buoyancy.
The linear impulse balance separately includes `m_fluid*a_ambient*dt`.
Neither background work nor a numerical defect is assigned to heat.

G1/G3/G4 additions in `tests/creeping_flow/unsteady.rs` cover the neutral
comoving limit, density-dependent startup, a continuum inverse-Laplace
acceleration-response ladder, Galilean equivalence of slip/history/heat,
native replay, and refusal/cancellation/restart of the complete flow state.
Roundoff-boundary tests check exact canonical co-motion and refusal of
momentum mismatches hidden by velocity rounding. The Galilean test also
reconstructs lab/relative endpoint storage independently and checks the
transformation of both applied and background work, including buoyancy.
The rotating wrapper exposes the same explicit flow-acceleration operation;
uniform translation leaves its world-fixed rotary memory unchanged.

### Explicit translational acceleration prehistory

`unsteady_motion_with_prehistory` admits an already moving particle only with
an explicit `SlipPrehistory`. The original constructor still requires exact
canonical comoving momentum. Both use the same source-bound branch compiler;
the accepted native body state and time-zero pose/momentum are never changed.
Endpoint slip is `(p-mass*U)/mass`, retaining the original momentum convention.

`LinearRamp { duration_s }` declares zero slip before `-duration_s`, followed
by constant relative acceleration to the current slip `w0` at time zero.
For each original rate `lambda`, exact integration of `u_dot=lambda*(w-u)`
gives `u0=w0*(1+expm1(-lambda*T)/(lambda*T))`. A convergent small-argument
series retains slow-mode history without subtracting nearly equal scalars;
the remaining range uses the existing deterministic exponential owner.
This finite preparation has finite relative continuum fluid storage.

`SteadySlip` declares the endpoint slip throughout the infinite past, so each
finite spectral branch starts at `u0=w0`, with zero history force and nonzero
storage. Its absolute storage depends on the slow cutoff and diverges in the
unbounded steady Stokes continuum. Only the explicitly resolved finite-model
reference and subsequent convergent changes are represented; this is not a
claim of finite total exterior energy. Preparation work and holding forces
precede the new accounting window. Neither option resets or fabricates future
heat, applied work, ambient work or added-mass energy. Nonrepresentable initial
spectral storage or preparation timescales refuse atomically.

`unsteady_rotating_motion_with_prehistory` seeds these same translational modes
and keeps zero spin/rotary memory. Subsequent ambient acceleration and torque
use the original coupled Cayley step, with no new solver or growing history.
Focused tests cover exact branch convolution, the continuum Basset force of
a finite ramp, independent continuum release/refinement from steady slip,
initial/final storage plus heat, original native replay under acceleration
and spin, strict original admission, bad preparation and late cancellation.

## Finite-rotation hydrostatic restoring motion

`HydrostaticMedium::step` and `LayeredHydrostaticMedium::step` share one load
callback owner. It evaluates displaced fluid mass and its centroid at both
actual endpoint poses, using the native `step_verlet_with` half-kick/free-drift/
half-kick integrator. Full material-derived inertia and each endpoint's body
frame remain with their original owners. This replaces the first-order held
buoyancy kick with second-order configuration-dependent restoring motion,
without adding another geometry pass or re-resolving the fluid source.

Both endpoint pressure moments enter the world angular impulse. Horizontal
free-surface symmetry retains yaw momentum, while roll/righting torque follows
the changing submerged geometry. The existing absolute kinetic + gravity +
pressure-potential gate still rejects under-resolved candidates; numerical
energy defects are not fluid damping. The model remains a prescribed
homogeneous or stably layered hydrostatic reservoir with no waves, drag or
added mass.

G1/G3/G4 cases in `tests/hydrostatic/motion.rs` check second-order heave and
metacentric roll against independent continuum oscillators, finite-rotation
spin/orbital impulse balance, yaw momentum, and late cancellation/refusal.
The layered tests also check second-order interfacial roll with the actual
density-contrast stiffness.
The coupled thermal/configuration transfer below remains first order even
though its fixed-configuration mechanics step is now second order.

## Continuing hydrostatics during material-resolved thermal expansion

`HeatedRigidBody::advance_hydrostatic` composes the original heat scheduler,
clipped-volume hydrostatics, native endpoint-load Verlet mechanics and
momentum-preserving thermal configuration transfer. Named `ThermalDisplacementRegion` envelopes
follow their own original integrated free strain and fixed point. Each rebuild
starts from reference vertices; closed-body mass remains unchanged. Fluid
density is the exact `FluidTransport` snapshot, and reservoir gravity must
match the original mechanical integrator.

The shared `HydrostaticReservoir` loading boundary admits both the original
uniform medium and `LayeredHydrostaticMedium`, including its optional overlying
fluid. Heating therefore changes displaced fluid mass, density-weighted buoyancy
and native motion when the expanding envelope crosses a density interface.
Both reservoirs supply their original pressure potential to the same thermal
configuration-work accounting and native endpoint energy gate. The generic
cancellation callback retains the existing per-cell execution path.
Pressure configuration work remains in the declared reservoir pressure datum.
A constant datum shift changes expansion work by that constant times the volume
change; this does not supply absolute ambient-pressure compression work or
reciprocal heat. The datum must stay fixed throughout an accounting window.

`HeatedHydrostaticAudit` includes pressure-potential storage and separately
reports its change caused by expansion as external configuration work, never
caloric heat. Absolute parameter-work sums count inertia and displacement
contributions before cancellation. The numerical budget bounds the native
kinetic-plus-gravity-plus-pressure-potential defect. Failed bindings, sources,
work limits and late cancellation publish neither proposed trajectory.

The fluid reservoir has a frozen density profile and prescribed interfaces;
the coupling uses a first-order split. It adds no waves, drag, added mass,
flooding, expansion-induced fluid kinetic energy, constrained deformation or
reciprocal thermoelastic heat. The caller owns envelope coverage, nonoverlap
and compatibility of free regional expansions. Replacing the reservoir or
envelope between calls changes the model; no exchange work is inferred.

G1/G3/G4 definitions in `tests/heated_hydrostatic_motion.rs` check material-alpha
changes reaching flotation, independent regional center of buoyancy and torque,
source-density acceleration, reference rebuilding and restart, and late
cancellation/work-budget rollback. Synthetic coefficients test the implementation;
they do not establish measured material or hydrodynamic validity.

The layered thermal regression starts with a neutrally floating cold body whose
bottom touches a denser layer. Source-driven expansion crosses that interface;
the next native mechanics step uses the changed displaced-fluid mass while specimen mass
is retained. Independent slab integrals check force, pressure potential and each
thermal configuration-work increment. The layered path also exercises restart
and late cancellation/work-budget rollback through the same thermal owner.

The existing `floating_materials` example resolves both fluid cards and accepts
optional lower density and interface depth:
`cargo run -p fs-mbd-material --example floating_materials -- 375 500 1000 0.25`.
Its CSV distinguishes displaced fluid mass from submerged geometric volume.

## Continuing creeping flow during material-resolved thermal expansion

`HeatedRigidBody::advance_creeping_sphere` composes the original thermal
timeline, source free expansion, `CreepingSphere` load/midpoint owner and
momentum-preserving configuration transfer. A single uniform spherical region
is required. Its current radius is rebuilt from the declared ORIGINAL sphere
and the same integrated strain that supplies its volume and inertia. Geometry
is never compounded and the original closed-body mass stays bit-identical.
The original fluid snapshot supplies all density and viscosity values without
another source query when radius changes; its gravity must match native gravity.

For no slip, Stokes translation, rotary resistance and displaced-fluid force
change as r, r^3 and r^3 while the body's moment of inertia changes as r^2.
A sourced Navier boundary retains the SAME physical slip length in metres
and original interface receipt; both resistance factors are recomputed using
b/r at the updated radius. Its constant source's solid-temperature support is
checked at every endpoint, and an unsupported candidate is discarded. Radius
change never scales b or freezes the previous b/r. Interfacial friction joins
the external loss account without being credited again to finite-body heat.
The original owner retains its force closure, native position/momentum/attitude
step and all Reynolds, diffusion-time and relaxation-step gates. Admission
also runs at each UPDATED thermal endpoint, even when there is no subsequent
mechanical step in that advance. `advance_creeping_sphere_with` composes an
existing heat/transport observer on these exact substeps; its generated heat,
the finite material history and continuing motion publish atomically.

The audit separates external-fluid viscous heat, maintained-background-flow
work, inertia-remap work and the change of buoyancy potential caused only by
configuration. The latter uses U_b = rho_fluid V g dot x_COM, with the native
world-origin gravitational datum; this unbounded reservoir has no declared
absolute pressure, so that parameter account is NOT a thermodynamic p dV law.
Absolute parameter-work budgets sum inertia and displacement contributions
before cancellation. The native fixed-configuration mechanical/fluid defect
remains numerical error and is never turned into heat. Neither Stokes loss nor
configuration work is silently added to the finite solid's caloric storage.

This is a first-order thermal/mechanical split with the original uniform-cell,
reference-thermal-geometry and slow free-expansion assumptions. It adds no
resolved expanding-surface fluid flow, radial viscous heating, fluid kinetic
energy, added mass/Basset history, reciprocal thermoelastic work, free surface,
phase change or constrained deformation. The original low-Reynolds and fluid
diffusion gates remain model-admission limits, not certified error bounds.
Changing the frozen reservoir between calls changes the model; its exchange
work is not inferred. Source, geometry, flow-regime, work or cancellation
refusal discards the full proposed heat, motion and optional source history.

G1/G3/G4 definitions in `tests/heated_creeping_motion.rs` compare actual
translation, spin and external heat/work against an independent midpoint
recurrence with source-only alpha, viscosity and fluid-density substitutions.
They also cover exact frozen-geometry native-step parity, reference rebuilding,
restart, shared generated-heat substeps, updated-radius regime refusal, late
rollback and retained fluid snapshots. Synthetic coefficients establish only
implementation checks; execution and physical validation are reported separately.

### Exact velocity relaxation on the same thermal timeline

`advance_creeping_sphere_exact` and `advance_creeping_sphere_exact_with` select
the existing exact source-bound Stokes owner on each actual thermal interval.
`HeatedExactCreepingControls` bounds the fixed-configuration numerical work
defect without a midpoint relaxation-fraction ceiling. They reuse the original
`CreepingExpansion` observer, current-radius source preparation and
`RigidExpansion::finish_step` momentum-preserving configuration transfer.
Midpoint entries retain their selection and public signatures. The common
thermal maximum step, source temperature support, Navier interface identity,
updated endpoint Reynolds/diffusion admission, parameter-work budgets and
atomic observer publication still apply. Selected rotational lift refuses.

Analytic velocity, displacement and spin concern each held-radius interval;
the source-thermal/geometry split remains first order and requires refinement.
Drag dissipation is still an exterior-fluid transfer, never additional heat
in the finite solid's caloric storage. The existing audit keeps that heat,
maintained-flow work, inertia/buoyancy configuration work and represented-state
numerical defects separate. `tests/heated_creeping_motion/exact.rs` supplies
independent stiff settling/spin oracles, current-radius Navier motion and work,
restart, generated-heat composition and late-refusal rollback checks.

## Material-fluid heat exchange on the continuing sphere trajectory

`advance_creeping_sphere_in_thermal_fluid` and its `_with` composition use the
original enthalpy observer and `CreepingExpansion` to close ambient heat,
temperature, source expansion, radius, inertia and fluid-loaded motion. The
steady exterior spherical-conduction limit supplies G = 4*pi*k_fluid*r and
signed heat into the body G*(T_fluid-T_body). Current expanded radius enters
every exchange; the ambient rho/Cp/k/mu tuple is identical to the motion view.
The original body card and prepared conductivity path supply the Biot check.

Admission requires a wholly exposed spherical region, no overlapping authored
Robin/contact surface, low translational/rotational/expansion Peclet, low
Rayleigh and Biot numbers, slow thermal/radius evolution and small temperature
contrast for frozen fluid properties. Gas buoyancy expansion comes from its
original ideal EOS. Unknown liquid expansion refuses nonzero gravity with
nonzero thermal contrast, including contrast generated inside a candidate.

Signed reservoir heat enters the existing external-heat account once. Fluid
viscous loss and inertia/buoyancy configuration work retain separate accounts.
The heat-exchange layer evaluates prepared solid curves and cached caloric
slope, adding no runtime material queries.
The additional explicit relaxation limit composes with the original timeline
and any generated-heat observer, whose history publishes atomically with heat
and motion. Source/regime/boundary-event/cancellation failure discards all of
those proposed histories.

`advance_creeping_sphere_in_thermal_fluid_exact` and its `_with` composition
select analytic frozen-radius drag inside this same conduction observer.
They change no caloric or heat-transfer law, and retain the thermal timestep
and Pe/Ra/Bi/diffusion restrictions. Viscous relaxation may be much faster than
thermal relaxation without forcing a midpoint mechanical step. The two
regressions in `tests/heated_creeping_heat/exact.rs` check exact stiff spin with
the original finite-cell conduction update, separate exterior viscous heat,
source-driven expansion and atomic rollback of an independent heater.

Seven focused integration definitions cover independent exponential heating
and cooling with refinement, k/Cp/expansion substitutions, shared heater work,
pressure/Rayleigh effects, high-Peclet refusal at low Reynolds, source/boundary
ownership and late rollback. Their native test target passes `cargo check`;
runtime execution remains pending. This is an established exterior conduction
field and an infinite prescribed reservoir. Initial fluid diffusion, finite
fluid storage, advective or nonlinear convection, phase change and reciprocal
thermoelastic heat are not supplied.

## Source-bound compliant articulated attachments

`attachments::MaterialBushing` integrates three original ordered per-area interface
stiffness/viscosity laws over a rectangular bonded pad and lowers them to the native
six-axis `SpatialBushing`. Original mechanism material regions, interface
selections, query coordinates, frames and geometry remain attached.

`step_bushings_implicit` advances a group of bindings in one original simultaneous
implicit solve, requiring the same mechanism and admitting each binding at the
input, exact accepted native midpoint and endpoint before returning the unchanged
native report. Refusal or cancellation publishes no updated state. Native
reciprocal force, moment, storage, dissipation and motion owners remain authoritative.
`rebind_at_state` refreshes the original complete source bundle at the actual
unchanged mechanical state, returning native U_new - U_old as signed external
parameter work under a caller budget.

Source frequency applicability remains explicit; unowned gap/strain/rate/field
restrictions refuse. This is a massless bilateral small-local-rotation layer with
independent material axes, without debonding or unilateral contact. The standalone
binding does not own a heat store; the finite thermal owner below supplies explicit
temperature feedback. Accepted-sample admission does not enclose the
continuous trajectory or establish the full excitation/modal bandwidth. Three
integration tests cover independent surface integrals, native implicit material
substitutions, frame/work balance, midpoint/endpoint refusal and atomic rebinding.
Focused formatting and whitespace checks pass; native execution remains unverified
after a single-threaded metadata-only check was SIGKILLed in unchanged asupersync.

### Finite heat and continuing bushing feedback

`attachments::thermal::HeatedBushings` connects that same implicit motion owner
to the existing finite enthalpy timeline. Shared articulated initialization checks
each original material/card, selected density, non-temperature source context,
initial temperature and reference volume before compiling the fixed mass inventory.

Every actual event/CFL-clipped thermal interval prepares one simultaneous native
bushing solve. Each binding's accepted midpoint damping loss is partitioned into
its explicitly named original A/B region cells, checked against the native loss,
and deposited exactly once. Other axial connections refuse without an explicit
heat route. The thermal endpoint supplies the actual ordered caloric temperatures
to `ThermalInterfacePoint`, then all three original stiffness/viscosity pairs
refresh through `MaterialBushing::rebind_at_state` for the next interval.

Signed elastic storage change at the unchanged endpoint is externally supplied
parameter work, separately budgeted by the sum of its absolute values. It is
never deposited as dissipation; no reciprocal thermoelastic law is invented.
The report separates authored heat from damping transfer and gates total
kinetic + elastic + caloric energy against external work and heat. Native solver
defects remain numerical error. Any source, phase, work, energy or cancellation
failure discards both candidate histories.

This is a first-order thermal/mechanical split on prescribed rigid carrier
geometry and fixed masses. Fully solid source support, original frequency
applicability and attachment bounds remain required. Expansion, latent-phase
mechanics and a time-refinement certificate are not supplied by this owner.
Two native regression groups cover independent midpoint motion/loss, unequal
finite heat capacities, external heating, actual paired/mean temperatures,
all-axis source refresh, nonzero strained-spring parameter work, continuing
histories and late rollback. Their execution remains unverified in this session.

`HeatedBushings::advance_with` composes an existing `DepositionObserver` through
the shared `CoupledObservers` owner. Generated heat, material-dependent thermal
transport, observer timestep restrictions and native bushing damping use the
same accepted intervals and caloric state. Each source is deposited once;
the supplied observer receives the accepted endpoint before all original
interface coefficients refresh. Its retained history and the complete bushing
history are returned together only after final energy and cancellation checks.

The bushing report classifies supplied-observer heat as external to its own
mechanical/caloric subsystem; any electrical, chemical or other storage and work
remain the supplying observer's responsibility. Conservative observer transfers
retain their original thermal accounting. Composition remains an explicit split,
not a strong nonlinear solve or an inferred total-energy law for arbitrary owners.
The `attachments_thermal` generated-heat regression uses the existing source-bound
uniform-conductor law at the actual cell temperature. It checks independent I²R
heat, all-axis interface feedback, changed subsequent native motion, a shared
observer step limit, restart and failure/cancellation rollback of every history.

### Jointly converged bushing temperature and damping

With `dissipative-coupling`, `attachments::thermal::coupled` adds
`HeatedBushings::step_to_coupled`. The original `BackwardEulerStep` cell-energy
residual and `NewtonKrylovState` close temperature-dependent stiffness, viscosity,
native motion and finite damping heat within one event-free interval. Every
immutable trial resolves the original endpoint source claims and runs all
bushings in one existing implicit mechanical solve from the accepted state.
Actual midpoint loss enters each declared original A/B cell exactly once.

Source stiffness updates contribute U_new(q_initial)-U_old(q_initial) as signed
external parameter work, with a separate sum-of-absolute-work budget. This work
does not enter the heat source. Independent authored/reservoir heat, native
mechanical work, physical damping loss, caloric storage and numerical defects
retain their separate accounts. Local and global joule gates, original source
applicability, trial/iteration limits and final cancellation all precede return
of either proposed history. Start/interior events refuse; target events remain
pending under the original thermal residual's semantics.

Endpoint-frozen coefficients remain first-order in time. Fixed geometry and
mass, fully solid support, frequency applicability and attachment bounds remain
required. Nonlinear convergence supplies neither a time-accuracy certificate nor
reciprocal thermoelastic free energy or entropy; arbitrary observers are outside
this closed residual. Two focused integration tests define independent oscillator
and caloric comparisons, heat-capacity substitution, continuation, deterministic
replay and source/work/budget/cancellation rollback. Syntax and whitespace checks
pass; native compilation and execution remain unverified because the existing
dependency build is resource-blocked.


## Partitioning original tetrahedral material without changing its mass model

`TetrahedralDensityBody::partition_cells` separates a nonempty selected cell
set and its nonempty retained complement. Both compact outputs preserve the
original resolved vertex source receipts, cached per-cell mass, full inertia,
density weights and orientation determinant. There is no material requery or
new cell integration. Original cell indices and ascending original vertex
indices accompany both outputs, allowing existing nodal and cell fields to
follow their actual material. Shared interface vertices are copied; every
mass-bearing cell belongs to exactly one output.

Native inertia merging supplies each resulting body. Monotone local vertex
renumbering retains canonical topology and its density/determinant convention,
so either result continues through the existing deformation, principal-frame
and native motion APIs. Selection order cannot change the output. Unused
reference vertices are omitted rather than assigned artificial mass.

The original hard cell/vertex ceilings remain binding. An explicit complete
source-cell ceiling and combined output-vertex ceiling are checked before
cloning material payloads; the latter includes interface copies in both parts.
Index scratch and copied topology are linear in source size, with bounded
O(cells log cells) source-index sorting and cancellation around every sort and
per cell/vertex. Failure publishes no partial result or source mutation.

This partitions geometry and density state. It does not authorize bond
separation, fracture, phase change, stored-history deletion or a momentum
reset. The physical transition owner must retain motion, energy and any
constitutive histories through the supplied maps. Four focused G1/G3/G4
regression definitions cover independent graded-density moments, exact source
retention, original native twist with full world momentum/kinetic accounting,
continued affine deformation, selection order, resource limits and late
cancellation/retry. Targeted Rust syntax/format and whitespace checks passed;
native compilation and test execution remain outstanding.

## Driven unsteady sphere with retained Basset history

`UnsteadySphereMotion::step_with_wrench` admits a finite world-frame
centre-of-mass drive held over one native step. Its force enters the same
midpoint elimination as steady Stokes resistance, instantaneous added mass
and every reciprocal fluid-memory branch. The immutable previous motion and
all accepted branch states survive a refusal or cancellation. Repeated calls
can change the force without resetting the viscous prehistory. The zero-drive
`step` delegates to this same path.

The receipt keeps `fluid_wrench` separate from the applied load. The original
rigid-body owner advances using their sum. `applied_work_j` uses the actual
native midpoint velocity; the work residual is stored energy change plus
viscous heat minus applied work. The impulse residual subtracts the held
applied impulse as well as effective weight. Drive work is neither fluid
kinetic storage nor viscous heat. Nonfinite/unrepresentable drive arithmetic,
nonzero torque, excess Reynolds number, work/impulse failures and cancellation
publish no body or fluid state.

This extends the excitation of the existing nonrotating, unbounded,
quiescent-start Newtonian unsteady Stokes model, not its physical domain.
Smooth forcing should be sampled at the temporal midpoint with a resolved
time ladder; discontinuous held forces belong at step boundaries. The
spectral cutoffs and branch count still require refinement over the intended
observation window. No angular Basset operator, nonlinear convection,
moving background flow, walls or unrepresented initial slip/prehistory is
inferred.

The native creeping-flow regressions add a three-axis imposed-force ladder
against an independent continuum branch-cut inversion, changing-force
storage/heat/impulse closure and native trajectory identity, zero-drive
equivalence after forcing, and late-cancellation/retry plus invalid-drive
atomicity. These are numerical model checks, not experimental validation.

## Material-bound anisotropic ellipsoid drag

`ellipsoid_flow::CreepingEllipsoid` extends exterior creeping-flow resistance to one explicitly declared, uniformly filled no-slip ellipsoid in an unbounded frozen uniform Newtonian fluid. The original fluid supplies density and viscosity once; the original material region supplies mass and full inertia. The caller declares the actual exterior: matching volume and moments alone does not prove that geometry.

All six exact Stokes resistances are prepared from positive geometric integrals with compensated accumulation, bounded composite-Gauss refinement, and an exact spherical limit. The refinement difference is an error estimate, not a certified bound. The force path performs no quadrature or allocation. Authored shape axes transform through the actual native principal frame.

The original rigid-body owner retains gyroscopic momentum and attitude updates. Bounded rotary load iteration and anisotropic translational elimination use its midpoint attitude and actual endpoint-average velocities. The receipt separates viscous heat, maintained-flow work and held external-wrench work; the actual stored-energy balance is checked before returning the candidate. Longest-semiaxis Reynolds and fluid-diffusion gates, plus step, rotation, iteration and work budgets, refuse outside scope without advancing accepted state.

Seven regressions cover reduction to the driven sphere, independent prolate/oblate formulas for all six coefficients, authored/native frame ordering and offset center of mass, driven trajectory refinement, rotating triaxial covariance and work, viscosity source swaps, and refusal/cancellation. The physical coefficients and independent spheroid formulas follow Anand and Narsimhan, Journal of Fluid Mechanics 983 (2024), Appendix B, DOI: https://doi.org/10.1017/jfm.2024.136.

This owner excludes finite Reynolds number, fluid memory or added mass, ambient strain or vorticity, walls and gaps, free surfaces, rarefaction and particle interactions. Those effects cannot be inferred from a scalar drag multiplier.

## Ellipsoid response in a rigid rotating ambient flow

`CreepingEllipsoid::with_rigid_ambient` retains the source material and prepared
shape resistances while selecting `RigidAmbientFlow`: a steady world-frame field
`u(x) = u_ref + Omega × (x - x_ref)`. `Omega` is half the fluid-velocity curl.
The actual native centre of mass supplies the sample position; authored geometry
origins and principal-axis sorting do not replace that position or frame.

Translation and rotation resist local relative velocity and relative spin.
Heat is their positive quadratic slip loss. Maintained-flow power includes both
`F_drag·u(COM)` and `torque·Omega`, with torque and angular velocity expressed in
the same frame. This includes the orbital part of the rotating reservoir's work
and is invariant to changing its reference point with the corresponding change
in reference velocity. The maintained fluid has no finite thermal state here.

Native midpoint position and velocity are coupled: the ambient sample moves
with the body during the step. A fixed-size diagonal/skew elimination solves
that coupling algebraically with a denominator at least one. Rotary load
iteration samples ambient angular velocity at each native midpoint attitude.
All work and final load residuals use actual endpoint-average states. The
original rigid-body solver remains the only trajectory owner. No quadrature,
allocation, general matrix factorization or added force-fit occurs in stepping.
Uniform flow retains its existing numerical path.

Ambient rotation participates in Reynolds, diffusion and angular-step admission;
zero relative slip cannot admit arbitrarily rapid fluid rotation. The reported
rotational Reynolds value conservatively uses
`a_max²*(|omega_body-Omega_body|+|Omega|)/nu`. Existing source/body geometry,
relaxation, iteration, work and cancellation gates remain in force.

Four regression groups cover independent triaxial load/power formulas at an
offset COM, co-moving and reference-change limits, second-order convergence to
independent spherical translation/spin solutions, world-frame covariance and
work closure, uniform-path equality, and refusal/cancellation/retry.
The relative-vorticity construction follows Stokes linearity as described in
JFM 949 (2022), A22, section 2.1, https://doi.org/10.1017/jfm.2022.704.

The fluid material and ambient field are frozen. Ambient strain needs its
stresslet and work channel and remains excluded, as do fluid inertia/memory,
centrifugal pressure, finite rotating vessels, walls, finite-Re wakes and
particle interactions. This is not a general affine-flow or finite-vessel solver.

## Simultaneous unsteady sphere translation and spin

`CreepingSphere::unsteady_rotating_motion` adds causal rotational fluid history to the existing rest-started translational Basset owner. Geometry, fluid transport, material mass/inertia and both memory channels remain bound to one native body and clock. Its explicit controls admit torque coupling, Cayley rotation increments, work, linear and angular impulse, and cancellation before any candidate publication.

For tau=a²/nu and d=8*pi*mu*a³, the exact rotary impedance is Z_r(s)=d*(1+tau*s/(3*(1+sqrt(tau*s)))). Unlike translation, spin has no instantaneous added moment of inertia. Positive logarithmic spectral branches have c_j=2*d*x_j³*delta(log x)/(3*pi*(1+x_j²)), rate x_j²/tau and inertia c_j/rate. Their world-fixed angular velocities retain fluid memory as the body's attitude changes. The finite low-frequency entrained inertia lives in these modes and must not be added again to the dry body's instantaneous inertia. Source: Fluids 9 (2024), 260, equations (10)-(11), https://www.mdpi.com/2311-5521/9/11/260.

The original native Cayley integrator advances the full body. Its finite-step Rbar torque pullback closes physical world angular impulse and power together. A fixed-size diagonal-minus-skew elimination handles rotary viscous stiffness and the pullback; bounded native closure retains the original inertia without replacing it by a spherical fit. All source coefficients are prepared once. Step work and candidate history storage are O(branch count), independent of elapsed steps; no growing convolution, repeated source lookup or quadrature is introduced.

The main receipt includes total body/fluid storage, heat and external force/couple work. Its optional rotary receipt separately exposes physical world torque, memory storage/heat, spectral fluid angular momentum, far-field angular impulse and the actual angular-balance residual. The main body-frame fluid torque is the discrete Cayley pullback, not an instantaneous rotated world torque. Heat is deposited in the prescribed fluid reservoir; no finite thermal field is inferred.

Five regression groups cover independent analytic rotary impedance and spectral tails, zero instantaneous added inertia, convergence to an independently inverted continuum spin-up response, simultaneous changing force/three-axis torque with native replay and work/impulse checks, world-frame covariance of both histories, and refusal/cancellation/retry. The original nonrotating entry point retains its existing path and rejects applied torque.

Scope remains a no-slip uniform sphere, frozen transport in an unbounded Newtonian fluid, with low relative translational and rotational Reynolds numbers. The strict original constructor still requires initially comoving translation and zero spin. Explicit prehistory constructors may instead seed a finite linear-ramp or established translational slip and, independently, a finite linear angular-acceleration ramp or established spin. Rotary modes are initialized in world axes from the actual native angular momentum; preparation changes neither pose nor momentum, and prior holding work is outside the new accounting window. The explicit uniform-flow acceleration path above can drive translation on the same clock; it does not rotate the ambient fluid. Cutoff, quadrature and physical-time refinement remain required. No ambient vorticity/strain, wall/gap interaction, arbitrary measured prehistory, finite-Re Magnus force or nonspherical history is inferred.

## Articulated buoyancy in prescribed hydrostatic reservoirs

`PreparedArticulatedHydrostatics` binds one displacement envelope per link of
the original `ResolvedArticulated`. It caches the existing principal-frame
lowering and enforces one global tetrahedron budget. Each query evaluates native
forward kinematics at the actual base pose and joint coordinates, then reuses
the existing uniform, layered, linear-gradient or sampled-profile hydrostatics.

The original coadjoint transports each pressure resultant from its principal
COM frame to the authored link origin. Returned body-axis wrenches feed native
inverse, forward and free-floating dynamics directly; body weight is excluded
and the reservoir's gravity must be supplied once to that dynamics owner.
The sum of pressure potentials remains separate from body gravitational energy,
and its generalized-coordinate derivative gives the buoyant holding effort.

The sealed prescribed-reservoir trait excludes finite tanks: separate link
queries cannot independently move one shared waterline or duplicate its liquid
energy. Displacement envelopes remain explicit, nonoverlapping caller geometry;
sealed and flooded voids are not inferred from material mass. This adds no drag,
added mass, waves, contact, or new motion integrator. Native kinematics is a
bounded traversal, followed by per-link/per-cell cancellation; failures publish
no partial collection. The query allocates O(links) storage and does not repeat
material resolution or principal eigensolves.

`tests/hydrostatic/articulated.rs` contains G0/G3 regressions for unequal mass
and displacement centroids, analytic submerged-hinge holding torque, partial
immersion virtual work in all four prescribed media, linked-body rise/neutrality/
sinking through free-floating dynamics, world-frame covariance, global budgets
and transactional cancellation.

## Articulated mechanisms in one conserved finite tank

`PreparedArticulatedHydrostatics::load_finite_tank` and
`load_finite_layered_tank` lower all link poses through native forward
kinematics and evaluate the existing shared-body tank owner once. One cumulative
inventory equation per liquid interface includes every link's displacement;
moving one link therefore changes the buoyancy on other immersed links. Cached
principal frames and the original coadjoint supply native authored-link
wrenches about the correct link origins.

`ArticulatedFiniteTankLoad` retains the original `FiniteTankBodiesLoad`:
individual displaced mass moments accompany one common surface and one complete
liquid gravitational-energy change. The liquid potential includes cross-link
displacement terms and is counted once beside body energy. Body weight remains
separate, supplied through the same tank gravity to native articulated dynamics.
The prescribed-reservoir trait remains sealed against per-link finite-tank use.

The native 64-body and global displacement-cell bounds apply. The stationary
tank, disjoint envelopes, floor/wall clearance, overflow and immiscibility
contracts are unchanged. All link states are prepared before the shared solve;
cancellation or any native refusal publishes no partial load set. No new fluid
inertia, contact law, sloshing model, material source or motion integrator is
introduced.

`tests/hydrostatic/articulated/finite.rs` adds physical regressions for analytic
shared-waterline coupling between prismatic links, actual native holding forces,
independent uniform/stratified liquid-energy integrals, hinge virtual work at
moving interfaces, free-floating density ratios, and transactional refusal.
Rustfmt parsed the changed Rust files. Native Cargo execution was unavailable
during this extension; these added regressions are not a passing qualification.

## Staged buoyancy during native articulated motion

`PreparedArticulatedHydrostatics::step_free_floating` and its finite-tank and
finite-layered-tank entries advance the original material-defined mechanism
through `step_free_floating_with_forcing`. Hydrostatics is evaluated at the
actual initial and reconstructed midpoint configurations. The native ABA,
momentum reconstruction, joint limits and free-base recoil retain one owner.
The same midpoint buoyancy supplies dynamics, impulse and work.

The returned `ArticulatedHydrostaticMotionStep` retains both force-stage
receipts and a fresh endpoint load. Each finite stage solves one shared
waterline or complete conserved layer stack across every link. Endpoint
geometry, source-domain, floor/wall and overflow admission precede publication.
Body weight uses the reservoir gravity once; supplied held joint efforts remain
internal actuators with their original midpoint work.

An absolute energy gate measures polarized kinetic change minus native
uniform-gravity work plus the single fluid-potential change minus actuator work.
Compensated reduction avoids first subtracting rounded large energy totals.
The native gravity-work receipt retains the computed relative COM displacement,
including for a distant world-coordinate datum. Fluid potential remains the
existing clipped owner's f64 endpoint quantity. No damping, heat, projection
or energy repair is invented to meet the gate.

This is the existing explicit second-order smooth free-flight method. It is
not energy-exact, stiffly stable, a supported/contact mechanism integrator, or
a resolved fluid-inertia model. Fixed sources, inventories, mass properties
and disjoint envelopes must be retained between steps. Geometry changes
between force samples still require resolved timesteps. Cancellation shares
one callback across native and hydrostatic work, and any late refusal returns
no candidate trajectory.

`tests/hydrostatic/articulated/motion.rs` defines physical regressions for
density-ratio rise/neutrality/sinking, actual midpoint immersion, analytic heave
convergence, finite-tank restoring frequency, layered-liquid motion, actuator
work and free-base recoil, and transactional energy/endpoint/cancellation
refusal. All seven changed Rust files were parsed successfully with rustfmt; the new
motion and regression modules were formatted. Native Cargo compilation and
regression execution remain outstanding because DSR/RCH are unavailable and
the shared filesystem is full.

## Fixed-attitude hydrostatic initialization

`hydrostatic::solve_heave_equilibrium` balances the source-derived body weight
against the existing `HydrostaticReservoir::load_frame` at fixed attitude and
lateral position. It uses a declared translation bracket along the direction
opposite gravity, an absolute force allowance and at most 128 load evaluations.
ITP steps (Oliveira and Takahashi 2020: a secant point truncated toward the
midpoint and projected toward it as far as needed) retain the bracket. After k
interior evaluations it is no wider than bisection's after k - 1, so a residual
with a slope kink at its root, where a face crosses a waterline or a density
interface, cannot stall the solve on one side. An accepted endpoint may
terminate immediately. No new force law or time integrator is introduced, and
frozen material snapshots are not resolved again.

Uniform, layered, continuous-density and conserved finite-tank reservoirs use
the same entry point. Finite waterlines and interfaces are solved by their
original owners at each candidate pose. Their geometry, overflow, cancellation
and convergence refusals propagate without publishing a partial initialization.

The result carries the actual load, net force, signed heave residual and
external torque required to hold the chosen attitude. Both momenta are zero;
this is not a conservative replacement of a moving state or physical damping.
Heave balance alone does not establish rotational equilibrium, uniqueness or
floating stability. Failure to bracket a root describes the supplied interval,
not every possible attitude or placement. G1/G3/G4 regressions in
`tests/hydrostatic/equilibrium.rs` cover analytic drafts, stratification,
conserved liquid inventories, heterogeneous holding torque, rigid-frame
covariance, bounded work and transactional cancellation.

## Cached hydrostatic geometry without a new clipping owner

`DisplacementMesh` retains whole-volume moments, a relative centroid and a
body-frame bounding box at admission. The same affine depth expression used
by each vertex supplies conservative dry/full/slab bounds for arbitrary
attitude. Dry queries and empty profile slabs avoid cell traversal; fully
immersed constant-density pieces reuse admitted moments only when finite
arithmetic and a well-conditioned depth sum permit it. Ill-conditioned large
origins and unrepresentable relative contributions retain the original
per-tetrahedron path and its refusals. No physical wet-volume threshold is
introduced, and degree-two gradient moments still use the original integrator.

`tests/hydrostatic_cache.rs` checks analytic thin caps and exact waterline
contacts, rotated/refined cube work counts, translated world datums, large
body-coordinate depth cancellation, original arithmetic refusal and initial/
final cancellation. The optimization changes eligible query work, not fluid
density, material identity, displaced geometry or the mechanical load owner.

## Coupled floating equilibrium and local restoring stiffness

With the `hydrostatic-equilibrium` feature, `solve_floating_equilibrium`
initializes COM heave and two gravity-horizontal tilt coordinates together.
The existing fallible finite-difference adapter and Newton-Krylov solver own
Jacobian actions, linear solves and globalization. Bounded smooth coordinates
keep every trial and difference stencil inside a caller-declared translation
and tilt domain. The solver caps both Newton attempts and actual reservoir
loads, and caches two repeated immutable load coordinates. It never resolves
material sources again or substitutes a fixed waterline for a finite tank.

Accepted results have zero momentum, retain the original source-derived mass
and load, and pass independent full world-force and COM-torque norm gates.
No holding torque is applied. Lateral COM coordinates stay fixed; yaw has no
independent unknown. This is a local initialization, not physical damping,
a conservative replacement of a moving state, a global root search or proof
of stability. Original geometry, tank, source and cancellation failures abort
without an approximate candidate. The focused regressions cover independent
heterogeneous-box integration, material substitution, all prescribed density
models, uniform/immiscible finite inventories, frame covariance and refusal.

`analyze_hydrostatic_stability` is available without the nonlinear feature.
At a static force/torque-balanced pose, it forms
`K = -d(L*F_up, torque_roll, torque_pitch)/d(heave/L, roll, pitch)`.
World rotations are centered on the material COM, and a supplied heading
defines horizontal roll independently of arbitrary principal-axis ordering.
Thirteen original reservoir evaluations give central differences at full and
half steps. Every finite inventory is re-solved at every perturbed pose.
Entrywise refinement and conservative-symmetry defects must meet combined
absolute/relative allowances before symmetrization. Unrepresentable world
heave components refuse instead of silently changing the perturbation axis.
The same samples compare extrapolated one-sided derivatives: a waterline
contact kink cannot pass merely because both central averages agree. Smooth
one-sided curvature cancels under the full/half-step extrapolation; unresolved
derivative jumps refuse the local Hessian analysis.

The existing allocation-free, bounded symmetric 3x3 eigenvalue kernel owns
the spectrum. Classification is `Restoring`, `Unstable` or `Marginal`; the
neutral margin includes the requested absolute resolution, observed matrix
defects and floating-point spectral resolution. These are local numerical
estimates, not certified derivative enclosures. Eigenvalue magnitudes depend
on the chosen positive length scale and are not oscillation frequencies.
Horizontal drift and yaw, finite-angle capsize, fluid inertia, damping,
added mass, waves and sloshing remain outside this quasistatic analysis.

`tests/hydrostatic/stability.rs` compares the actual loads with independent
waterplane/metacentric formulas, an unstable tall body, neutral submergence,
the finite-tank heave factor `A_tank/(A_tank-A_waterplane)`, and continuous
stratification. It also checks frame covariance, cancellation, source reuse
and perturbation resolution. The executable example resolves two disjoint
solid regions plus a shared liquid, computes their inclined floating pose
and stiffness, then advances the original energy-gated native motion:

```sh
cargo run -p fs-mbd-material --features hydrostatic-equilibrium --example floating_equilibrium
# Change the physical material densities (left solid, right solid, liquid):
cargo run -p fs-mbd-material --features hydrostatic-equilibrium --example floating_equilibrium -- 600 400 1000
```

Its independent regression checks both material assignments against the
inclination equation `5*tan(theta)+4*tan(theta)^3=1.2` (with reversed sign for
the reversed mass offset), and the free-heave pitch stiffness from the exact
integrated box energy. Off-diagonal heave/tilt terms therefore participate in
the comparison, rather than testing only an upright homogeneous block.

## Finite thermal feedback for full spatial viscous recoil

With `dissipative-coupling`, `thermal::heating::motion::damping::spatial`
continues the same two original thermal bodies through a complete passive
six-coordinate connector. `SpatialResistanceShape` declares a dimensionless
positive-semidefinite form S and a fixed positive rotary length ell. In the
first body's original material axes, z = [v, ell*omega] and loss power is
c(T) z^T S z. The scalar c(T), original interface area, ordered source identity,
thermal cells and heat partition remain owned by `MaterialDamper`. This is an
explicit geometric lift of that scalar law, not independently sourced tensor
viscosity. The material form is congruence-mapped into the actual principal
frame, so inertia-driven eigenframe changes cannot rotate material resistance.

`SpatialDampedRigidPair` reuses the existing finite-cell backward-Euler and
Newton-Krylov solve. Each endpoint source proposal uses the native prepared
connector's exact fixed-pose relaxation, full force/couple recoil and independent
integrated positive loss. The complete prepared decay-rate range must satisfy
original source frequency support and the explicit timestep budget. Original
contact conduction can coexist with generated heat; neither becomes an authored
persistent source. Both accepted momentum states then pass through the original
free-flight and source expansion owners, retaining mass and world momenta.
Rotational inertia changes contribute only their independently bounded parameter
work, never additional dissipative heat. Native impulse work, thermal residuals,
fixed-inertia numerical error and complete mechanical/caloric closure retain
separate gates. Late source, budget, energy or cancellation refusal publishes no
new history. Shape/area remain fixed, and this retains the existing first-order
source/free-flight/configuration split requiring independent timestep refinement;
no reciprocal thermoelastic free-energy law is supplied.

### Source-bound exact affine-force Stokes motion

`CreepingSphere::step_exact_with_affine_force` sends an authored pair of world
force endpoints through the original native affine-force drag flow. The
original material mass/inertia, fluid transport snapshot, sphere geometry,
selected Navier source, gravity and Archimedes force remain the physical
owners. Radius, uniform bath velocity and source epoch are held during the
interval. Free spin uses the native isotropic decay; applied torque,
selected lift and nonspherical inertia refuse.

`ExactCreepingAffineStepControls` requires the caller's shortest physical
force-variation timescale, independent of numerical substep duration. The
original fluid diffusion time divided by that source scale must fit the same
declared diffusion allowance; `UnsteadyDrive` refuses a fast source. The
admitted ratio is retained separately from the body's relaxation ratio.
Two force endpoints cannot certify bandwidth, so this is explicit
source-history regime admission. Refinement preserves the declared physical
scale. Equal endpoints have no varying-drive requirement and report zero for
that inactive ratio.

The whole-path native positive-convolution slip bound supplies the original
diameter-based Reynolds gate. It is reported explicitly as a conservative
bound, because changing drive can leave both endpoint speeds small while
violating the Stokes regime inside the interval. Equal force endpoints
delegate to the existing exact held entry and retain its sharper endpoint
admission and identical motion/work receipt. Existing source/geometry,
rotational Reynolds, body-relaxation diffusion, work and cancellation gates
still apply.

External applied work is the native integrated force work less the held
buoyancy contribution. Body gravity and buoyancy potential remain in the
original stored-energy account; integrated native slip/spin heat and
maintained-background work remain independent. Receipt rounding remains
visible in the existing absolute work-defect gate. Force times are authored
source boundaries; no feedback law, accelerating-fluid model, finite-bath
recoil, added mass or Basset memory is inferred. The unchanged unsteady owner
remains responsible for fluid inertia and causal history.

Focused existing-source fixtures cover original material/Navier swaps,
independent velocity/power integrals, an interior Reynolds violation between
two zero-slip endpoints, held-path parity, shared-force-endpoint composition,
late cancellation, and physical drive-scale refusal independent of subdivision.
Synthetic fixture agreement is numerical model
evidence, not measured-material validation.

### Authored force histories on the heated-sphere timeline

`HeatedRigidBody::advance_creeping_sphere_exact_affine` and its composed-observer
entry consume `HeatedCreepingAffineForce` on the actual current-to-target call
window. Each accepted thermal interval samples that immutable affine history
at its original start and accepted stop times. Authored endpoint values are
retained exactly; compensated interpolation supplies interior samples.
Subdivision and retries preserve the same physical force-variation timescale.
Continuation supplies the next real force endpoints, rather than restarting
the earlier ramp.

The existing material sphere owns the simultaneous force/drag flow, buoyancy,
complete-path Reynolds bound and source-history diffusion gate. Existing
thermal expansion and principal-frame transfer then update radius, inertia
and Navier coefficients at conserved world momentum. Updated-radius snapshots
also recheck the physical drive timescale. The same common publication path
commits thermal, mechanical and composed-observer histories together.

`HeatedCreepingAudit::applied_work_j` retains signed external-force work
separately from viscous heat, maintained-background work, configuration work
and numerical defects. The combined energy residual subtracts that work once.
The audit also reports the maximum drive-diffusion ratio and complete-path
translation Reynolds bound, including updated endpoints; its original
body-relaxation diffusion ratio keeps its meaning.

Original unforced methods retain zero external-force work. Surrounding-fluid
conduction keeps its existing unforced APIs and Peclet checks: this extension
does not infer whole-path thermal-advection admission. Exactness concerns each
frozen-radius motion interval; thermal/geometry splitting still requires
refinement. Existing source fixtures cover expanding Navier geometry with
independent velocity/work/heat integrals, thermal partition and true-endpoint
continuation, composed heat ownership, zero-force parity, and rollback after
a late source-history regime failure.

## Exact material sphere in a slowly varying uniform flow

`CreepingSphere::step_exact_with_affine_force_and_flow` supplies the native
simultaneous affine-force/bath flow with the original source-resolved Stokes
and Navier resistances, body inertia, buoyancy and geometry. Both actual ambient
endpoints are explicit inputs, and the accepted endpoint is returned for
continuation. A constructor's original bath is never silently reused for a
later interval. The original held-flow entry remains bit-identical when both
explicit endpoints equal that prepared bath.

The existing unsteady sphere's undisturbed pressure law `m_fluid*dU/dt` is now
one shared physical helper, used here and by the original unsteady motion.
The exact native drive includes that pressure and buoyancy; reported external
applied work excludes both. Pressure work is separately visible and included
once in maintained-fluid work alongside the actual `-c(v-U) dot U(t)` integral.
Instantaneous Stokes-load receipts keep pressure separate. Original represented
kinetic/gravity/buoyancy storage, positive viscous/spin heat and cancellation/
work-defect acceptance retain their common owners.

This explicit quasi-steady reduction requires the original body-relaxation
fluid-diffusion gate and separately declared shortest physical variation
scales for external force and ambient velocity. Those source scales do not
change when a history is numerically subdivided; two endpoints cannot certify
bandwidth or a sharp acceleration onset. The receipt retains force and flow
diffusion ratios separately. Fast source histories refuse with `UnsteadyDrive`;
added inertia, initial fluid layers and Basset memory remain the existing
unsteady owner's domain. The actual whole-slip-path Reynolds bound includes
fluid acceleration, rather than relying on endpoint speeds. Lift, applied
couples and nonspherical inertia retain the original exact-path refusals.

Focused existing-source fixtures cover material/Navier swaps with independent
absolute motion and all power integrals, explicit ambient continuation and
partitioned source work, cancellation, held parity, physical timescales under
refinement, refusal of light-body inertia, and an interior slip maximum.
No new finite-reservoir, thermal-advection or evolving-material claim is made.

## Complete tensor equilibrium, Maxwell and Kelvin spatial attachments

The spatial_relaxation module binds an original TensorProny or an immutable
ResolvedTensorMaterial to the existing native rigid-body material-memory graph.
TensorSpatialGeometry supplies two original body indices and attachment arms,
six tensor-shear strain columns in the first body's material axes, positive
physical quadrature volume and explicit coordinate scales. Translation columns
act on metres and rotation columns on radians. The existing material owner
performs tensor-shear/Mandel conversion and the exact original work-conjugate
factor projection; no scalar damping fit, branchwise plane-stress reduction,
mass-derived modulus or geometric coefficient is inferred.

TensorSpatialRelaxation retains the complete original projection, native
link, geometry, optional borrowed material-card source and explicit proper
material-to-first-body rotation. Native channel zero is the original projected
lossless equilibrium factor. Channel j+1 is original Maxwell branch j with its
unchanged six rows and finite time. Original projected Kelvin rows enter the
factor-preserving PassiveBushingMatrix constructor. Dependent rows, weak
directions, all cross terms and distinct spectra survive. Source density stays
provenance and does not add mass to an original rigid body.

The binding defines a small-strain corotated material rate law on the native
relative-twist port. Its equilibrium coordinates integrate that declared rate;
they are not a principal-Log rotation spring or a rest configuration recovered
from a current pose. The existing full native graph remains the sole motion,
wrench, inertia, exact held-flow and positive source-heat owner. Equilibrium
stores energy but produces zero heat; only original Kelvin/Maxwell loss feeds
the existing per-connector heat routes. Changing any stored tensor is outside
this fixed-factor binding and requires an explicit thermodynamic transfer.

Initial memory is explicit. relaxed_memory retains the total equilibrium
strain and initializes all Maxwell springs relaxed; nonzero relaxed strain
must pass the original material DC frequency admission. A zero strain remains
valid for an AC-only source. memory_from_elastic_coordinates instead requires
a distinct physical elastic displacement for every original Maxwell spring.
Both initialize the original factor amplitudes; neither may be used to reset
continuing accepted histories. Independent source strain checks are retained.

All six total material coordinates must continue alongside the complete native
memory bank. coordinates_after_source uses the accepted original integrated
relative twist with compensated accumulation; coordinates_after_motion applies
both source-half integrals and checks each half endpoint before returning.
The intervening native drift carries the declared corotated coordinates
unchanged. No factor inverse recovers an otherwise hidden strain direction,
and no Maxwell history is reconstructed from total strain or pose.

The original small-strain domain is checked at supplied coordinate endpoints.
The caller explicitly admits its application spectrum with admit_frequency_band;
a timestep is not a material-frequency certificate. Neither endpoint checking
nor the native energy gate certifies all interior strains. Source oscillations
and moving geometry require independent temporal subdivision. Failure leaves
the borrowed original material, coordinates, body and history inputs unchanged.
Projection work uses the existing TensorProjectionBudget; the native graph
separately admits every retained equilibrium/Maxwell coordinate and complete
prepared work/storage before advancing.

Verification: All four focused adapter groups passed natively. Complete
six-coordinate coupled equilibrium, Maxwell and Kelvin spectra agree with
the original material response and tensor-shear SI work; original factor rows
and channel order remain exact. Native fixed-pose and moving receipts continue
explicit source strain and full memory without history reset. Source strain,
geometry, budget, cancellation and resolved half-endpoint refusals preserve
borrowed inputs. Real original MaterialCard resolution, source rotation,
selection/provenance, frequency support and DC relaxed-preload admission are
exercised. The manufactured symmetric Kelvin fixture is authored symmetrically;
no physical passivity gate or numerical tolerance was relaxed.

The bounded isolated run uses the actual TensorProny/projection/material-source
owners, canonical evidence/matdb/quantity/math code and native MBD/time/pHS
numerics, without numerical substitutes. It is not a full workspace build or
measured-material validation. The prerequisite native equilibrium/Gram increment
also passed all eighteen focused and hereditary/kinetics regression groups.
Pinned Rust formatting passed for the new adapter and test; the final test
formatting change is whitespace only after the four-group run.

## Prescribed temperature clocks for rotor resonance

`rotor_kinetics::RotorTemperatureKinetics` binds an immutable original
`MaxwellDampingBranch` bank and one existing WLF/Arrhenius `TemperatureShift`
per branch. `try_new` evaluates prescribed absolute temperatures in original
[segment][branch] order, retaining the temperatures and derived ratios while
borrowing the original branches and calibrations. Every ratio is
`tau(T)/tau(T_ref)`, evaluated from the original reference declaration without
compounding, extrapolation, clamping or refitting. Original branch times must
belong to their associated calibration's reference temperature, including any
original constant reference multiplier.

`floquet`, `prepare_cycle` and `prepare_power_cycle` reuse that same branch
bank through the native rotor kinetics owner; `as_kinetics` exposes a borrowed,
allocation-free schedule. Every stress, stiffness, strain direction and branch
heat identity survives temperature switches. The same held effective time
governs motion and integrated `sigma^2/(k tau)` heat. A rate switch introduces
no branch storage jump or modulation work. Applied sources retain their common
cycle phase and the original physical motion/work owners.

Native segment/branch caps bound owned temperature/ratio storage before
allocation (two f64 values per sample plus row metadata). Native admission
checks positive representable effective times AND inverse times. Cancellation
is polled before work, per sample and before publication; failure preserves
borrowed inputs and publishes no partial schedule. Solver work retains its
ordinary explicit `RotorFloquetBudget`.

The rotor's segment C/K remain independently authored. Generic C can contain
Kelvin, unrelated dampers or active bearings; this adapter does not infer a
whole-material viscosity shift. It supplies prescribed Maxwell clocks, without
thermal feedback, thermal expansion or a temperature-dependent stiffness law.
Native branch heat stays separately available for an explicitly modeled thermal
destination. Calibration accuracy and the branch-to-calibration association are
caller declarations; a bare `TemperatureShift` is not a resolved material-card
receipt. Smooth temperature histories still require segment refinement.

All four new native integration groups pass: independent heterogeneous WLF/
Arrhenius reference ratios with no compounding; analytic switched memory decay
and heat with unchanged mechanical damping; hot/reference harmonic displacement,
velocity, stress, source work and heat against the original scalar Maxwell
dispersion formula; and support, shape, hard-cap, effective-clock and cancellation
refusals. Together with the native kinetics increment and affected rotor
regressions, this continuation has 33 focused passes (8 new plus 25 existing).

The local Cargo fallback executes the actual material calibration declarations,
constructor/evaluator/getters and original gas constant, plus the full new
adapter and existing rotor/pHS/linear-algebra numerical paths. Only unrelated
material/tensor/rigid/scheduler adapters are omitted from the bounded source
selection. DSR/RCH are unavailable; this is not a full workspace or DSR gate,
nor a measured-material accuracy or coupled thermal-feedback validation.

## Authored ambient velocity on the heated-sphere timeline

`HeatedRigidBody::advance_creeping_sphere_exact_affine_flow` and its composed
observer entry carry `HeatedCreepingAffineFlow` beside the original affine-force
history on the same accepted thermal clock. Each actual interval samples both
original call windows with one shared compensated interpolation, preserving
authored endpoint values. Both ambient endpoints are explicit; the common audit
returns the accepted ambient endpoint for the next continuation. The sphere's
constructor velocity cannot silently restart a later history.

The original material sphere's exact force/flow owner now also accepts an
already admitted current `PrincipalFrame`. It retains source density/viscosity,
Navier slip, native motion, positive viscous/spin heat and displaced-fluid
acceleration pressure. The thermal adapter reuses that physical owner, then
the existing source expansion and conserved-momentum transfer. It does not
introduce another ODE, heat solver, fluid property query or pressure formula.

`HeatedCreepingAudit::ambient_pressure_work_j` is a separate subaccount already
included once in `background_work_j`. External applied work, exterior viscous
heat, caloric heat, inertia/buoyancy configuration work and numerical defects
keep their original meanings. The two authored source timescales survive
subdivision and continuation. Whole-interval slip admission comes from the
native force/flow bound; updated-radius snapshots recheck actual endpoint slip,
body/fluid diffusion and both original source timescales. The audit retains
their force and flow maxima separately. Late source, regime, work or cancellation
failure publishes none of the proposed heat, motion or observer histories.

The original held-flow APIs retain their native selection and zero acceleration
pressure. Thermal/geometry splitting remains first order; each exact motion
interval holds its radius and source resistances. Existing quasi-steady and
slow-expansion restrictions remain, without radial fluid motion, added mass,
Basset memory, finite-fluid storage or reciprocal thermoelastic heat. This
entry uses the authored solid thermal boundary and generated heat; it does
not extend the separate surrounding-fluid conduction/Peclet model.

Four focused G1/G3/G4 fixture groups use independent velocity/power integration,
expanding Navier geometry, true endpoint continuation, partitioned source work,
held parity, generated-heat ownership and late rollback. Updated-radius tests
separately exercise physical source-timescale refusal and a Reynolds violation
visible only with the actual final ambient velocity. Rust execution remains
a separate verification requirement; synthetic source fixtures do not establish
experimental material accuracy.

## Rotor memory and finite thermal feedback

`rotor_thermal::advance_candidate` advances original q/v/stress and the
existing finite caloric timeline as one immutable candidate. The input binds
one explicit `CellId` to every original Maxwell branch: that cell supplies
the branch's accepted start temperature and receives ALL its independently
integrated native heat. Multiple branches may share a cell; each contribution
is streamed separately through native compensated source accumulation.
No inferred temperature averaging, heat partition or duplicate thermal solver
is introduced.

Existing WLF/Arrhenius calibrations determine original-reference clocks held
during each thermal-selected interval. The native open rotor interval preserves
the physical drive frequencies and global phase across timestep, event and
continuation cuts. Full mass, gyroscopic coupling, signed spin, C/K, branch
stiffness/strain and every stress identity remain the original fixed model.
Only Maxwell branch heat becomes thermal source work; signed bearing and
circulatory-stiffness work remains a separate mechanical port account.

The original thermal owner requests interval heat only after conduction/CFL,
user and event restrictions, then accepts the mechanical endpoint after its
thermal step. A private pending state prevents duplicate advancement. The
coupling balances the last two intervals before a target or native event when
a full step would leave a short remainder: neither step exceeds the admitted
bound, no time or heat is discarded, and no residual tolerance is relaxed.
Original final timestamps must match before accepting either state.

Endpoint temperatures and effective times/rates must remain supported. This
also covers zero-duration advances and final-time thermal events. The forcing
owner admits complete shape/frequency inputs without a dummy step. Cancellation,
unsupported receivers/calibrations, exhausted interval work, failed native
motion/thermal gates or late endpoint refusal discard both candidates.

`RotorThermalReport` retains the raw native `EnergyAudit`, original mechanical
work/storage, each branch heat, represented deposited heat and handoff defects.
Branch heat is an INTERNAL transfer and is subtracted from the reported
external thermal heat; incoming thermal inventory remains distinct. Compensated
whole-call accounting uses
`mechanical_residual + thermal.residual + (deposited_heat - branch_heat)`.
Absolute per-step mechanical and per-branch handoff defects are accumulated
separately so opposing errors cannot conceal one another. Large absolute
caloric reference energies are not subtracted to invent a stronger audit.
Separate thermal and combined joule allowances remain explicit.

The native rotor work/payload budget applies per interval; the explicit
`maximum_intervals` and original thermal budget bound complete-call work.
Only current/pending mechanics and aggregate branch totals are retained, not
an unbounded trajectory history. All sources, caloric laws, geometry,
conductances and material calibration associations remain caller declarations.

This is first-order coupling with temperature held at each interval's start.
Exact held-coefficient mechanics and energy closure do not establish exact
continuously varying thermal feedback or passivity. Independent max_dt
refinement, thermal cell-uniformity/conductance validity and material support
remain required. There is no inferred Kelvin scaling, thermoelastic expansion,
temperature-dependent modulus or rotor inertia update.

All five new native groups pass: nonlinear self-heating against an independent
original physical ODE with the original nonbinary timestep refinement;
individual/shared-cell heat routing with native conduction and birth-energy
accounting; physical harmonic phase across event/timestep/continuation cuts;
unsupported endpoints, empty-duration source admission, work exhaustion,
early/late cancellation and atomic retry; and driven self-heating resonance
against an independent seven-coordinate q/v/stress/T/work/heat RK4 reference.
The driven fixture resolves a real coupled branch near reference resonance,
checks every quantity under max_dt 0.08/0.04/0.02 refinement over 3.7 seconds,
and distinguishes the resulting motion and heating from frozen-reference clocks. The original four prescribed-material
kinetics groups also pass. Together with the open-interval increment, this
continuation passes 54 focused native tests (9 new, 45 existing).

The local Cargo fallback executes the original finite timeline, interval-source
observer, conduction/boundary admission, material temperature law and numerical
rotor/pHS/math owners. Only unrelated runtime/assembly and unused thermal entry
adapters are omitted. DSR/RCH are unavailable; no full-workspace or DSR gate,
measured-material validation or coupled passivity certificate is claimed.


## Contact-Footprint Enthalpy and Reversible Shear Transport (`contact_footprint`)

Added for bead `frankensim-m9s9n` (`crates/fs-mbd-material/src/contact_footprint.rs`,
`tests/contact_footprint_transport.rs`).

### Composition and Physics
- Attaches conserved thermal enthalpy (via `fs_thermal::enthalpy::DepositionSimulation`,
  `ContactPatchUpdate`, and `DepositionObserver`) and two-region reversible tangential
  shear strain (via `fs_tribo::partial_slip::PartialSlipLaw`) directly to material cells
  on both moving solids (`SolidSide::A` and `SolidSide::B`), supporting both
  `TrackTopology::Open` strips and `TrackTopology::PeriodicLoop` returning belts/rotors.
- Computes canonical geometric overlap maps across contact birth, translation,
  splitting, merging, periodic wrap-around, and lift-off via caller-declared
  `MaterialVelocityStationMap`s and disjoint `ContactFootprintSegment`s.
- Updates cross-body thermal contact links atomically via `replace_contact_patches`,
  preserving exact exposed-area accounting and internal longitudinal conduction.
- Evaluates temperature-dependent Coulomb friction (`FrictionTemperatureLaw`) from
  material-point `fs-thermal` temperatures and closes the global First-Law energy
  balance `(Delta H + Delta E_el + D_num) - (W_mech + Q_ext_ambient) = 0` to machine
  precision by routing exact non-negative pre-contact series-spring mismatch heat
  (`Q_mismatch >= 0`), sub-cell convex merge/remap variance heat (`Q_remap >= 0`),
  optional free-surface relaxation heat (`Q_free_relax >= 0`), and microslip friction
  heat (`Q_friction >= 0`) directly into the owning material cells while reporting
  `fs-tribo` backward-Euler numerical dissipation separately.

### Explicit No-Claim Boundaries
- One-dimensional along-track material coordinates (`s`) with uniform contact width `w`
  and declared active thermal layer depth `d` per solid; no 3-D subsurface depth mesh
  or thermoelastic normal-pressure feedback is claimed.
- First-order operator splitting within each step (start-of-step temperatures drive
  friction; `fs-thermal` handles exact CFL substepping); time and mesh accuracy require
  independent `(dt, N)` refinement.
- All caloric laws, thermal conductivities, contact resistances, compliance splits,
  heat partitions, and friction-temperature laws are caller-declared inputs; zero
  waveform/audio targets or empirical output fitting are present.
