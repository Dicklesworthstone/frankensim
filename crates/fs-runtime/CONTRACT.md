# fs-runtime Contract

## Live acoustic performance inputs (`3gc12.11.14`)

`AcousticInputSpec { name, member, dims, default_value }` and
`AssemblyRuntime::from_acoustic_spec_inputs` attach existing `LiveSource`
components before acoustic graph sealing. `set_input`/`set_input_by_name`
stage a command for the next runtime interval; the value stays latched through
all its substeps and retries. The existing checkpoint includes both pending
and live commands and the sources' work accounts. Multiple commands at one
compatible port add through the existing power junction.

Mechanical inputs are forces [N]. A fundamental string/plate uses generalized
modal force; a multimode bank uses its native p0 participation weights (the
string pluck point or plate strike point). Inertive/modal fluid inputs are
pressures [Pa]. A lumped cavity takes volume flow [m^3/s], positive into the
cavity: its flow-source junction uses ratio -1 so injected volume raises
pressure and supplied work decreases the source's signed energy account.
The source receipts retain target, default value, dimensions and orientation.

Unknown members, wrong dimensions, nonfinite defaults and duplicate/empty
channel names refuse at load. A lumped cavity port already joined to a duct
cannot simultaneously be a separate ideal-flow junction; that connection
refuses, and callers can drive the duct's pressure port. This is a linear
commanded excitation, not a bow, hammer, reed, jet or contact model.
The focused acoustic tests include analytic driven-string and Helmholtz
steps, all four modal families, flow sign/work and pending-command replay.

## Acoustic registry execution (`3gc12.11.14`)

`AssemblyRuntime::from_acoustic_spec(spec, cards, seed)` lowers the built-in
string, plate, duct and cavity families through `LoweringRegistry`, then uses
the existing runtime for stepping, snapshots, scalar `render_f32` output and
same-instance checkpoint/restore. No acoustic integrator is added here.
The declared sample interval is `1 / spec.sample_rate_hz`; callers pass it
explicitly to the existing step/render methods.

Each member contributes two `member.quantity` probes in declaration order.
Mechanical modal banks export displacement [m] and velocity [m/s] vectors;
fluid modal banks export volume displacement [m^3] and volume flow [m^3/s]
vectors. Fundamental mechanical owners and lumped ducts export the same
coordinates as scalars. A lumped cavity exports volume displacement and
pressure perturbation `q / C` [Pa]. Readers use accepted endpoint state,
including the initial state, rather than previous step-mean port output.

The loader rejects unknown/unused parameters, wrong SI dimensions, invalid
geometry, ignored outgoing couplings and unresolved material-card declarations.
Current built-in acoustic constructors consume explicit parameters; this path
does not claim that the optional material-card field is resolved. No microphone,
radiation, normalization, full legacy backend parity or spatial modal-pressure
reconstruction is implied. Vector channels remain ineligible for scalar
`render_f32`; physical scalar output retains its SI amplitude.

Focused unit cases in `src/acoustic.rs` cover all four families, endpoint
semantics, pressure/flow units, declaration refusals and checkpoint replay.
`examples/acoustic_registry.rs` describes a plucked string and a pressurized
Helmholtz pair, applies force and pressure pulses, and prints physical state
and the next interval's commands as CSV.

## Purpose and layer
`fs-runtime` (layer `L6`, HELM) is the shared runtime crate over `fs-system` for native Rust and browser WebAssembly front ends (`frankensim-rc-1109-root-3gc12.11.9`). It contains no physics or integrator of its own; every accepted substep executes the kernel's ordinary or explicitly configured hybrid driver, using its endpoint-capped entry point after a shortened step or instantaneous reset.

## Public types and semantics
- `AssemblyRuntime`: owns a sealed kernel `System`, pre-resolved `Observer` handles, pre-allocated `ArenaPool`, per-step latched `AtomicU64` interactive input slots (initialized from each `InputDescriptor::default_value`), pre-resolved probe readers, generated `SnapshotDescriptor`, and once-delivered refusal state. Entry points: `from_system`, `from_draft`, `from_draft_inputs`, `load`; exposes `block_modes()`.
- `RuntimeConfig` and precision/rung levers (bead
  `frankensim-rc-1109-root-3gc12.15.5`): `RuntimeConfig` declares `precision:
  BlockPrecision` and `fidelity_policy: FidelitySelectionPolicy`. Entry points
  `from_draft_with_config`, `from_draft_inputs_with_config`, and
  `load_with_config` configure lowering and stepping; accessors `precision()`,
  `block_precisions()`, and `chosen_rungs()` report the active configuration.
  `load()` honors any `(precision ...)` declared in the `.fsim` source, while
  `load_with_config()` lets native and `wasm32-unknown-unknown` callers override
  precision and rung selection on the same `Component`s.
  `tests/precision_and_rung_levers.rs` checks `f32`/`mixed` vs `f64` errors and
  ledger defects on `drum_strike.fsim` and a modal note, verifies time+error
  budget rung selection, and measures real-time-capable release configs for the
  drum and two second devices with disclosed discrepancies. No-claim: real-time
  ratios depend on host CPU and release build settings, not a cross-host SLA.
- `InputBinding`, `ProbeBinding`, `CustomProbeFn`: typed input and probe bindings for `AssemblyRuntime::from_system`.
- `LiveSource`, `LiveInputSpec`, `RUNTIME_INPUT_FAMILY`: lock-free interactive power source (`Component + PortTangent + StageResidual`), declarative live input channel, and power-port lowering hook.
- `SnapshotDescriptor` (`SNAPSHOT_DESCRIPTOR_SCHEMA = "frankensim.runtime.snapshot_descriptor.v1"`), `ProbeDescriptor`, `InputDescriptor`, `RuntimeRefusal`, `inputs_to_json`, `MAX_PACKS`, `UNIT_DIMS`, `dims_to_unit` (re-exported from `fs-fsim`): canonical descriptors, refusals, and JSON encoders.

## Invariants
- Lowering uses `LoweringRegistry::with_kernel_defaults()` plus `fs_system::lowering::owners::register_owner_defaults`, matching `fs-cli`.
- On the success path of `set_input`, `step`, `read_probes`, and `render_f32`, the runtime wrapper adds no heap allocation (refusal paths format diagnostics, and any allocation inside a component belongs to the sealed `System`); `tests/no_alloc.rs` measures 0 heap allocations for a 1 kg `Mass` + `ControlledSource` system after one warm-up step.
- Scalar interactive power inputs (promoted constant power `SourceDecl` matching a physical power domain on a non-driven part, or explicit `LiveInputSpec`) enter the kernel through `LiveSource` (`Component + PortTangent + StageResidual`), preserving `BlockSolveMode::MonolithicNewtonKrylov` parity with static lowering and closing first-law energy conservation in `System::ledger()`. Dimensionless `[0; 6]` constant sources stay static.
- Spatial body sources on `force_x/y/z` [N, world frame] and `torque_x/y/z`
  [N m, body frame] remain in the draft and bind their latched scalar value
  inside the selected MBD owner. This preserves native vector ports, torque
  activation, additive sources, receipts and boundary-work accounting. Explicit
  `LiveInputSpec` entries can declare these sources too. Unsupported owners and
  wrong input units/domains refuse; no source is silently discarded. Other
  histories remain prescribed. Input indices follow source declaration order,
  then explicit inputs. Checkpoints restore their pending and live values.
  `tests/runtime_core/spatial_inputs.rs` checks native viscous/relaxation parity,
  force and torque impulse, ledger closure, input changes and checkpoint replay.
- When live inputs are attached in `from_draft`/`from_draft_inputs`, the draft is re-admitted under world-frame `Scenario::new(&name, seed, environment.base)` (matching `fs-fsim::admit_assembly_source`); custom non-world frames refuse at re-admission (`admit-refused`).
- Per-step input latching: `set_input` / `set_input_by_name` writes only a `pending` `AtomicU64`; `AssemblyRuntime::step` copies `pending -> live` once before entering `System::step`, so a mid-step write cannot skew `residual` vs `accept` energy booking.
- Systems with component-declared state guards require `set_event_config`
  before stepping. Missing limits return `event-config-required` before
  changing inputs, physics or sensor state; the caller can configure and retry.
  Positive finite event tolerance and a nonzero bisection limit select the
  kernel's existing guard location, atomic resets and impulse-heat routing.
  An invalid configuration preserves the previous limits. Ordinary systems
  retain their original stepping arithmetic and allocation behavior.
- Hybrid intervals continue after a located event or a reset at the current
  time until the requested endpoint. Instantaneous resets count toward the
  4096-call bound and do not advance sensors. Kernel event trials and resets
  can allocate: the zero-allocation claim excludes guarded systems. Failed
  event trials retain only earlier accepted substeps. Lagged thermocouples use
  the kernel's pre-reset observation so post-impact heat never contributes to
  their pre-impact elapsed time.
- A runtime `step(dt)` consumes the requested duration even when events or
  component limits shorten the first kernel step. Further audited steps reach
  the requested absolute endpoint through `System::step_toward`, keeping inputs
  latched throughout and summing report counters. An unshortened first step keeps
  its existing arithmetic. `render_f32` therefore preserves its sample clock
  across scheduled events. Nonadvancing/nonfinite clocks and more than 4096
  accepted substeps in one call halt explicitly; any accepted prefix remains in
  the system and ledger. An unrepresentable endpoint refuses before stepping.
- Microphones require uniform sampling at the declared mechanical rate. They
  sample modal velocities once at each completed runtime interval, including
  intervals split by kernel events, rather than once per internal substep.
  A refused partial interval advances no microphone decimator; the accepted
  mechanical prefix remains inspectable and audio rendering silences the failed
  frame and the rest of its block.
  `microphone_clock(index)` reports the lowered receiver's step in seconds
  and intervals per output sample. `render_f32` refuses a different stride
  before consuming any intervals. Raw `read_probes` still returns the last
  pressure between emissions. Other scalar probes retain caller-selected
  strides. A separately configured history channel can hold or delay readings
  independently of the underlying receiver.
- Thermocouples with a declared positive time constant start at the actual
  target temperature and advance their first-order lag at every accepted kernel
  step, using the endpoint temperature and elapsed kernel time. This matches the
  CLI probe evaluator, including event-shortened steps. Repeated reads do not
  advance the sensor; a refused call retains its accepted prefix's sensor state.
  For guarded steps, next lag values are staged from the retained smooth
  endpoint and published only after the reset and heat-routing audits succeed.
  A reset at entry advances no lag; its temperature change affects subsequent
  positive-duration steps. `src/runtime/hybrid_tests.rs` checks impact heat
  against the first-order response, interval splitting and reset refusal.
  Omitted time constants continue to read temperature directly. No probe physics
  feeds back into the assembly. Filter state is allocated once at load time.
- Probe resolution rejects unlowered quantities (`probe-unlowered`), ambiguous parts with multiple `Motion` or scalar `f64` nodes (`probe-ambiguous`), non-translational-mechanical scalar fallback into `position` (blocking thermal, non-mechanical, and rotational `SpiralSpring` leakage), and 3D `velocity-x` probes on 1D parts.
- An `angle` probe (`:dims (0 0 0 0 0 0)`) reads a `Motion` node whose port
  `p` is rotational, its turn [rad]; `position` and `velocity` read only one
  that is not. Any other pairing is `probe-unlowered` (`tests/runtime_core.rs`).
- A rotational `Motion` also exposes `angular-velocity` (`:dims (0 0 -1 0 0 0)`)
  in rad/s along its declared axis. It does not reinterpret a translational
  velocity or choose an axis of a 3-D body.
- A lowered gas cavity exposes `temperature` [K], `pressure` [Pa], `volume`
  [m^3], and `internal-energy` [J] through the shared `Observed::Gas` reader.
  Pressure is absolute; energy is total `mass * specific_internal_energy` in
  the original material caloric datum, which need not be positive. These are
  accepted-state reads, with no reconstructed equation of state or fixed-Cv
  fit. Gas thermocouples retain the same optional lag. Wrong dimensions or a
  non-gas target refuse; each probe still has one pre-resolved scalar slot.
- A `reaction` field probe binds the unique scalar `reaction_n` output of
  its Hertz contact or rope at load. It reads the nonnegative step reaction
  in N from the last accepted outputs, including after a checkpoint restore.
  The initial read is zero before the first step, even for a preloaded rope.
  This is the force used in the discrete momentum update. Instantaneous
  substep peaks and the force vector in world coordinates are outside its scope.
- On refusal or non-finite/overflowing probe output during `render_f32`, the runtime halts, writes exact `0.0` silence for remaining frames, and returns the refusal once from `take_refusal()`.
- Canonical JSON encoders escape strings deterministically and emit `null` for non-finite `default_value`.

## Runtime checkpoints

`checkpoint()` captures a reusable `RuntimeCheckpoint` of the accepted kernel
state, compensated clock, step count, ledger and solver history together with
both pending and latched input values, thermocouple lag, microphone delay and
decimator history, event limits, and halt/refusal state. `restore(&checkpoint)`
rewinds all of them. Restoring a healthy checkpoint recovers a halted runtime;
a saved pending refusal retains once-delivery semantics. Foreign runtime
checkpoints refuse atomically, even for identical assembly descriptions.

These operations allocate outside the audio hot path. They are in-memory saves
for the originating runtime, not serialized process-restart images. External
mutable state captured by custom components, boundaries or probes remains the
caller's responsibility. `tests/runtime_core/checkpoint.rs` covers input latching,
repeatable physics and ledger replay, refusal recovery and foreign-image
atomicity, thermocouple memory, microphone histories, and impact replay.

## Error model
Every invalid binding, admission/lowering failure, unlowered/ambiguous/unsupported probe, step refusal, or buffer mismatch returns `RuntimeRefusal { code, stage, message }` with canonical JSON encoding; nothing is silently clamped or ignored.

## Determinism class
`ExecMode::Deterministic` with explicit caller `seed` and fixed `StreamKey`; identical inputs and step sizes produce bit-identical native probe outputs matching direct `LoweringRegistry::with_kernel_defaults()` + `register_owner_defaults()` stepping across all lowered `examples/assemblies/*.fsim` assemblies (`tests/runtime_core.rs`).

## Cancellation behavior
Each runtime owns a private `CancelGate::new_clock_free()` passed into `Cx` on every `System::step`; no `fs-runtime` API requests cancellation, so every step ends in completion or a refusal.

## Unsafe boundary
`#![deny(unsafe_code)]` across the crate. Zero `unsafe` blocks in library code (only the test-only `GlobalAlloc` counter in `tests/no_alloc.rs`).

## Feature flags
`performance` exposes `PluckedBank` for fixed-support score playback.
The plucked-string components accept the same wire rows and bridge table as
the worklet. Each 48 kHz stereo frame advances one kernel sample. The board
observes the bridge through a separate ideal drive, so its work is reported
apart from the string input. No live latency or moving-support claim.
Construction, key and render refusals identify the load, input and step stages.

The default build enables `fs-system/plate-slices`. Enabling
`fs-runtime/conduction-slices` also registers spatial finite-element thermal
solids and mapped trace contacts with the same lowering path as the CLI.
Thermocouples on these bodies report the capacitance-weighted mean temperature.
The FE owner may allocate solver workspace during a step.
`fs-runtime/machine-slices` registers planar four-bar linkages, cam followers
and rotating-machine monitors (`tests/planar_four_bar_linkage.rs`).

## Conformance tests
- `descriptor::tests::canonical_json_writers_pin_exact_bytes`: byte-pin JSON checks.
- `draft::tests::dimensionless_constant_source_stays_static`: dimensionless `[0; 6]` constant sources are not promoted to `LiveSource`.
- `live_source::tests`: power-port role/dimension guard, `LiveSource` vs static `Force` bit-for-bit & `BlockSolveMode::MonolithicNewtonKrylov` parity (including no-source graph mode check), and first-law work booking.
- `probes::tests::refuses_non_mechanical_and_spiral_scalar_and_multi_motion`: guards against non-mechanical/rotational scalar fallback and multi-`Motion` ambiguity (`probe-ambiguous`).
- `tests/no_alloc.rs`: atomic `GlobalAlloc` proof of 0 heap allocations on a 1 kg `Mass` + `ControlledSource` system and a lag-filtered thermocouple after warm-up, `from_system` default-cell initialization check, and `render_f32` `f32`-overflow silence halt.
- `tests/runtime_core.rs::scheduled_events_preserve_runtime_and_render_sample_clocks`:
  piecewise-constant-force position oracle across two events, complete runtime
  intervals, and uniformly timed rendered samples. Companion tests exercise the
  bounded-substep refusal, unrepresentable endpoints, and microphone parity with
  an explicitly split physics reference;
  the allocation counter also covers scheduled events within a runtime interval.
- `tests/runtime_core.rs`: full 10-example `examples/assemblies/*.fsim` 0-ULP and `block_modes()` parity sweep against the shared `fs-cli` registry (including `thermo_mech_slider` with its declared thermocouple lag and the lag-free variant), `seed_override` parity, per-step latched `set_input_by_name` two-step ledger closure and work booking, `render_f32` parity and halt/silence, inline thermal/3D probe guards, and `from_system` binding guards.
- Hybrid runtime regressions check a bouncing body's closed-form flight,
  restitution heat and first-law closure; a reset at the initial instant;
  recoverable missing configuration; atomic event-budget refusal; and rendered
  sample-clock parity and silence on refusal.
- Thermocouple regressions check a closed-form ramp response, event-substep
  parity, idempotent reads, unchanged state on invalid steps, and refusal of
  nonpositive time constants.
- `gas_state_probes_obey_the_gas_law_and_first_law` checks native registry parity,
  `pV/T`, piston-volume geometry and independent external-work balance during
  compression, gas thermocouple lag, display units and target/dimension refusals.
  The revolute-child oracle checks both turn and angular speed against the
  torsional oscillator's midpoint recurrence on three axes.
- Cross-target `wasm32-unknown-unknown` vs native `0-ULP` IEEE-754 parity on `forced_oscillator.fsim`: `crates/fs-runtime-wasm/tests/runtime.test.mjs`.

## No-claim boundaries
`fs-runtime` adds no physical model, integrator, material provenance, or audio post-processing. Scientific claims remain owned by the admitted assembly's cards and `fs-system` components.

## Landfill scene (`landfill`, `frankensim-1znst`)

`landfill::Machine` lowers a typed `Job` into `fs-system`. The display clock
accumulates finite, nonnegative seconds, caps the backlog at 100 ms and
advances whole 1/240 s ticks. Zero elapsed time leaves fractional credit
intact. The walking floor has its own 10 ms ticks. The tree stand accepts
a seed and a wind speed at 10 m. `Stand::at_site` takes the upstream
roughness length in metres. `Stand::new` uses 0.5 m. The first half of
the stand starts one display interval ahead. Each half then advances
by the sum of two accepted positive intervals. Zero and refused wind
advances leave the stagger unchanged. A gull's airspeed and beat rate are
inputs to a trim solve. The flare uses a steady equilibrium curve.

The standalone `fs-landfill` binding checks the public probes against
pre-migration browser results. Same-ISA repeatability is expected at a
fixed seed and step sequence. The typed scene can allocate. It has no
generic assembly checkpoint or field-validation claim. Compaction, drive,
flight, wind and combustion results carry Estimate authority.

## Probe history channels
- `AssemblyRuntime::set_probe_history(index, Some(spec))` attaches an
  `fs-control` `HistoryChannelSpec` (re-exported with `HistoryBuffer`,
  `HistoryInterp` and `HistoryPosition`) to one probe of the same width; `None`
  detaches it. The channel starts with the probe's raw value at the current
  time. After each completed `step`, after microphones, the raw value at the
  interval endpoint is inserted when a tick is due; `read_probes` and
  `render_f32` then report the delayed, held or interpolated readout at
  `now - delay_s`. A non-finite raw value at a due tick halts with
  `probe-history-refused`; attaching refuses an unknown probe
  (`unknown-probe`), a width mismatch (`probe-history-width`) or a non-finite
  current value, changing nothing. Checkpoints capture and restore every
  channel, detaching one attached after the capture. The snapshot descriptor is
  unchanged. `src/runtime/history.rs` tests exact whole-step delays, multi-rate
  holds, checkpoint replay and refusals; `tests/probe_history_no_alloc.rs`
  asserts 0 heap allocations for `step`, `read_probes` and `render_f32` with
  three channels attached. No claim: endpoint sampling cannot resolve a
  sensor faster than the caller's step.

## Tactile taxel and spherical touch-grid sensors (`feature = "tactile-sensors"`, `[F]` Frontier)

- Opt-in feature `tactile-sensors` (optional deps `fs-math` + `fs-rep-sdf`) exposes `fs_runtime::tactile` (`#![forbid(unsafe_code)]`, FMA-off via `fs_math::det`):
  - `TactileTaxelSensor` evaluates planar indentation depth `[m]` and optional tangential slip `[m/s]` against analytic primitives (`Plane`, `Sphere`, `Box`, `Capsule`, `Cylinder`, exact Eberly `Ellipsoid`), `ParametricSdf` (`Torus`/`Bowl`/`Bolt`/`Nut`/`InvoluteGear`), `ConvexHull` (exact 1-Lipschitz polyhedron SDF), `HeightFieldChart` (exact per-triangle column signed distance), and `fs-rep-sdf::OctreeSdf`, skipping unsupported `HeightField` placeholders and `MeshWithoutSdf` geoms with explicit `TactileEvalReceipt` diagnostics. Arrays with `>= 1_000` taxels run deterministically over disjoint slices (`1..=8` threads, `Cx::checkpoint` / `CancelGate`), bit-identical across thread counts, with zero warm heap allocations on the sequential path.
  - `TouchGridSensor` aggregates matched body/geom contact wrenches (`1..=6` channels `[N, N, N, N*m, N*m, N*m]`) into an `n_az x n_el` spherical grid around `-z` boresight with signed power-law foveal exponent `gamma > 0` (`NearestBin` or exact partition-of-unity `Bilinear`), zero heap allocations in `eval_into`, atomic validation refusals, and explicit `TouchGridReceipt` out-of-FOV and degenerate-origin wrench conservation accounting.
- **No-claim boundary**: Frontier opt-in sensor model; does not model deformable elastomer pads, cross-taxel shear coupling, or physical calibration transfer. Unbacked `HeightField` placeholders and `MeshWithoutSdf` contacts are skipped with diagnostic receipts rather than synthesized.

## Multi-robot simulation world (`feature = "robotics-world"`, `Estimate` authority)

`BatchRunner::step_robotics` advances packed batch rows using the same articulated
solver. Each selected row supplies its current state, timestep, gravity, inertial
parameters, sphere geometry, friction, clamped motor or PD effort, and external
loads. A free row retains its public world-frame `[angular, linear]` layout. Both
twists and generalized wrenches cross the solver boundary in
`[linear_world, angular_body]` order. Cartesian loads act at each body's centre
of mass. The world config determines contact impedance for sphere pairs and
ground contacts. The native ground-only penalty coefficients apply to `step`.

The bridge admits flat ground, sleep off, single-threaded inner solvers and at
most one joint per body. Free joints require uniform damping and reflected
armature, zero stiffness and zero dry friction. Each call builds fresh solver
caches per selected world and invalidates native forward stages. Per-world
contact limits and divergence guards apply before each packed substep commits.
Cancellation between substeps and failure preserve the last accepted row.
The global contact pool, persistent manifold caches across calls and native
ground-contact records for sphere pairs are outside this path's contract.

- Opt-in feature `robotics-world` exposes `fs_runtime::robotics_world` (`#![forbid(unsafe_code)]`, `wasm32`-clean) and `fs_runtime::robotics_world_batch` (plus opt-in `robotics-import` exposing `fs_runtime::robotics_import::LoadedRoboticsScene`):
  - `RoboticsWorld` wires `ArticulatedModel`, `ComFrameWorkspace` (including LCA common-ancestor-skipping `com_jac_dif_pair_world_into` for contact and grasp Jacobians, plus non-mutating operational-space / whole-body control kinematics & dynamics queries: `body_pose`, `geom_pose`, `point_jacobian`/`point_jacobian_local`, `point_jacobian_dot`/`point_jacobian_dot_local`, `body_jacobian`, `body_com_jacobian`, `geom_jacobian`, `subtree_com_jacobian`, `subtree_angmom_matrix`, `subtree_kinematics`, `apply_cartesian_wrench`, `full_mass_matrix`, `solve_mass_matrix`, `bias_forces`, `inverse_dynamics_rne` -> `SpatialJacobian`/`SubtreeKinematics`), `SapBroadPhase` + `CollisionFilter` (bitmasks, `<exclude>`, parent-child, per-body kinematic mocap `BodyFilterState::mocap`, and explicit `<pair>` overrides via `add_pair_override`), first-class MuJoCo kinematic mocap bodies (`add_mocap_body`, `mocap_count`, `mocap_pose`, `set_mocap_pose`, `reset_mocap_pose`, `WorldGeom::with_mocap_body`, `bind_equality_to_mocap` updating world-anchored `Connect`/`Weld`/`Distance` targets on exact `SO(3)` at runtime, `exclude_mocap_link_pair`, bounded moving-mocap speculative CCD, automatic sleep wake, live raycast/distance/tactile poses, and 0-ULP checkpoint/restore), unified `collide_geom_pair` (`Primitive`, `Hull`, `HeightField`, `PrimitiveSdf`, `ParametricSdf` (`Torus`/`Bowl`/`Bolt`/`Nut`/`InvoluteGear`), `OctreeSdf`, `TriangleMesh`) with strict prefix-ordered parallel narrowphase (`narrowphase_threads`, `1..=8` threads, 0-ULP bit-identical across thread counts) and per-geom-pair GJK/EPA `CcdWarmStart` caching (`enable_narrowphase_warmstart`, `narrowphase_warmstart_count()`, sleeping-pair preservation, non-mutating dry-runs, and 0-ULP checkpoint/restore), non-mutating signed geometric surface distance & witness queries (`geom_distance` / `link_distance` -> `GeomDistanceOutcome` / `ObjectDistanceOutcome`, MuJoCo `mj_geomDistance` / `mj_objectDistance`), spherical-grid accelerated raycasting across all 7 `WorldShape` variants including lazy `Hull` triangle BVHs (`raycast` -> `WorldRayHit` and `multi_raycast`, MuJoCo `mj_ray` / `mj_multiRay`), rotating-link speculative CCD fallback (`enable_speculative_ccd`, `fs_contact::speculative`), per-body-pair manifold deduplication & farthest-point culling (`max_contacts_per_pair`, `manifold_dedup_tol_m`), MuJoCo-class mass-scaled impedance (`use_mass_scaled_impedance`, `ImpedanceDiagMode::{ExactTreeFactor, InvWeight0Approx}`, `SolverRef`, 5-parameter `SolverImp`, per-constraint `ConstraintImpedance` overrides via `set_joint_limit_impedance`/`set_joint_friction_impedance`/`set_joint_actuator_frc_range`/`set_tendon_limit_params`/`set_tendon_friction_impedance`/`set_equality_impedance`, rotationally-invariant multi-row equality residual norms, and subsystem enable flags `enable_limits`/`enable_equalities`/`enable_passive_springs`/`enable_passive_dampers`/`enable_passive_fluid`/`enable_actuation`, exact `J M_eff^{-1} J^T` via `TreeSparseFactor` or `O(1)` precomputed `InvWeight0`), `ContactMaterial` combination (`priority`, `solmix`, `FrictionMix::{Max, Geometric}`, pair-level tangential `solref_friction` (`<pair solreffriction>`), `includemargin = margin_m - gap_m`, translated-cone `adhesion_n` with runtime `set_geom_adhesion`/`set_link_adhesion`, `last_total_adhesion_pull_n()`, and fail-closed `DualScalarBox` refusal), moving-surface conveyor/turntable `GeomSurfaceVelocity` (`WorldGeom::with_surface_velocity`, runtime `set_geom_surface_velocity` with automatic sleep wake & 0-ULP checkpoint replay, and relative slip dissipation in `ContactOutcome`), `invweight0`/`compute_invweight0` and inertia-normalized interactive 3D drag (`init_perturb`, `compute_perturb_wrench`, `accumulate_perturb_qfrc`, `apply_paused_perturb_pose`), wall-clock interactive pacing (`StepControl` with `12 ms` cap & divergence auto-pause) + `O(1)` branch-on-resume timeline scrubbing (`SimHistory`, `pack_state_vector_into`, `restore_state_vector`, `step_interactive_frame`, `scrub_history_to`/`scrub_history_by`), headless physics overlay generation (`fs_viz::debug_scene::DebugScene` via `populate_debug_scene` / `populate_debug_scene_with_cameras`: contact discs/arrows/3D friction cones, island/sleep-tinted principal inertia boxes, joint limits, spatial tendons, camera frustums), per-body gravity compensation (`body_gravcomp`) with per-joint `act_gravcomp` routing between `qfrc_actuator` and `qfrc_passive`, aerodynamic and hydrodynamic fluid interaction (`FluidMedium` density/viscosity/wind, `set_fluid_medium`, `add_ellipsoid_fluid_geom`, `EllipsoidFluidGeom` drag/Lamb added-mass/Kutta–Joukowski/Magnus lift + `InertiaBoxFluidBody` fallback, `enable_implicit_fluid_damping` folding diagonal dissipative fluid velocity derivatives into `M + h D` under `DiscreteMetric`/`ImplicitFast` with exact zero-double-counting `fwdinv` parity, `last_qfrc_fluid`, `last_fluid_receipt`, active-wind sleep wake, and 0-ULP checkpointing), polynomial joint stiffness (`stiffness_poly`) with elastic-plastic joint `spring_yield` return mapping (`JointPlasticState`, `PlasticReturnReceipt`), odd-polynomial joint damping (`damping_poly`), 3-DoF `Ball` cone limits (exact geodesic Jacobian & `jdot_qvel`), dry joint and tendon `frictionloss` (`enable_joint_frictionloss`), MuJoCo `EqualitySet` bilateral constraints (`Connect`, `Weld`, `Distance`, `JointPoly`, `TendonPoly`, `BodyPointNoSlip`, `PfaffianRow` with runtime `set_equality_active`), fixed & spatial `CompiledTendon`s (`TwoSided`, smooth `PullOnlyDampedCable`, unilateral length limits, elasto-plastic `spring_yield`, live reflected tendon + actuator-on-tendon `armature` inertia `a * Jᵀ J` into `DiscreteMetric`/`DenseCholesky` + spatial `Jdot_t * qvel` Coriolis bias + parity `mass`/`qacc_smooth`), coupled-cone `PrimalCoupledCones` (with cost-guarded `qacc_last` primal warmstart via `enable_primal_warmstart`, opt-in MuJoCo H3 `can_skip_qacc_smooth` pre-solve skip via `enable_skip_qacc_smooth`, and optional `primalnoslip`), coupled-cone non-associated Nesterov-shuffled `DualCoupledCones` (backed by `step_discrete_metric_coupled_islands_into` / `fs_solver::pgs_nesterov`, exposing `last_pgs_receipt` and `WorldStepReport::pgs_receipt`), automatic canonical-root DSU constraint-island decomposition and deterministic parallel per-island solve dispatch across `1..=8` threads (`enable_island_decomposition`, `island_solver_threads`, `last_island_step_receipt()` -> `CoupledIslandStepReceipt`, direct unconstrained-tree solves, 0-ULP bit-identical across thread counts), persistent retry-pure `ContactManifoldCache` minimal-rotation parallel transport (`enable_manifold_warmstart`, `manifold_cache_config`, cost-guarded dual PGS contact-force warmstarting across `Elliptic`/`Pyramidal`/adhesive cones, sleeping-pair witness preservation, `ContactOutcome::{persistence_age_steps, manifold_match}`, `manifold_cache()`, `manifold_cache_len()`, `last_manifold_query_receipt()`, `last_manifold_commit_receipt()`, non-mutating dry-runs, and 0-ULP checkpoint/restore), and two-pass frictional `DualScalarBox` solver lanes, tree sleep/wake fixpoint propagation, atomic zero-reallocation `reset_state` and deterministic `checkpoint`/`restore` (`RoboticsWorldCheckpoint`), `ContactOutcome` / `ConstraintIsland` / `last_tendon_*` / `last_eq_multipliers` / `last_qfrc_actuator` / `last_*_limit_forces` readback, `build_sensor_scene` 1:1 geom projection (including non-primitive `GeomShape::FrameOnly` geoms), live electromechanical joint drivetrains (`add_joint_drivetrain`, `set_drivetrain_spec`, `step_with_drivetrains`, `step_drivetrains`, `step2_with_drivetrains`, `step2_drivetrains`, `drivetrain_state`/`set_drivetrain_state`/`set_drivetrain_command`/`last_drivetrain_receipt`, plus coupled 2-DoF parallel/differential actuator pairs `add_differential_drivetrain_pair`/`differential_drivetrain_count`/`pair`/`state`/`links`/`set_differential_drivetrain_command`/`last_differential_drivetrain_receipt` wiring `fs_control::drivetrain::{DrivetrainSpec, DifferentialDrivetrainPair}` — harmonic drives, QDD planetary gearboxes, planetary roller/ball screws with triangle-law crank-slider linkages, cycloidal drives, Capstan-wrap unilateral antagonistic tendons, and 3D universal-joint pushrod / linear-coupling 2-DoF differential ankle/wrist/waist pairs — directly into `DiscreteMetric` via exact per-actuator Schur-complement implicit `(k_out, d_out)` tangent folding around `qd`, symplectic displacement-matched rotor reconciliation, atomic `step_with_drivetrains`/`step2_with_drivetrains` rollback on post-step geometric singularity, topology-hashed 0-ULP checkpoint/restore, optional shared DC battery pack / regenerative power bus (`set_shared_dc_bus`, `set_shared_dc_bus_state`, `clear_shared_dc_bus`, `shared_dc_bus_spec`/`state`/`last_shared_dc_bus_receipt` with self-consistent fixed-point Thevenin sag, exact BMS brownout/dead-battery first-law motoring throttling, cross-joint regen sharing, and brake-chopper clamping), `fold_drivetrains_command` (also wired through `step_with_hooks` and `step_interactive_frame`), and packed `SimHistory` state vectors), live `SensorContact` + equality + actuator + joint/tendon limit + magnetometer + tendon + full-scene `Rangefinder` and `GeomDist`/`GeomNormal`/`GeomFromTo` geometry overrides (across all 7 `WorldShape` variants and general convex primitive pairs) into both `evaluate_sensors`/`evaluate_sensors_with_geom_map` and delayed/multi-rate `RoboticsSensorBank` (`record_sensor_bank`/`record_sensor_bank_with_geom_map`), live vertex-based `TactileTaxelSensor` (`evaluate_tactile_taxels`, supporting primitives, `ConvexHull`, `HeightFieldChart`, `ParametricSdf`, `OctreeSdf`, and conveyor/turntable surface-velocity slip) + spherical foveal `TouchGridSensor` (`evaluate_touch_grid`), non-mutating six-stage GPU (`f32`) ↔ CPU (`f64`) M1 parity snapshot extraction (`extract_forward_snapshot` -> `WorldParitySnapshot` with `ForwardSnapshot`, `ParityContact`s, and CRB `ExtraRoundingBounds`), and non-mutating Lie-manifold finite-difference state-transition linearization (`transition_fd` / `transition_fd_with_sensors` -> `TransitionLinearization` `(A, B, C, D)`), analytical smooth velocity Jacobian (`smooth_vel_jacobian` -> `WorldSmoothVelJacobian`, combining `mjd_smooth_vel`, tendon damping, actuator velocity derivatives, analytical `mjd_rne_vel` bias, and `FluidJacobianMode::{None, DragOnlyDissipative, Full}`), plus unfactored contact-consistent discrete inverse dynamics (`inverse_discrete` -> `WorldInverseResult`), Lie-manifold finite-difference inverse-dynamics & sensor Jacobians (`inverse_fd` / `inverse_fd_with_sensors` -> `InverseDynamicsJacobians` `(DfDq, DfDv, DfDa, DsDq, DsDv, DsDa)`, MuJoCo `mjd_inverseFD`), and algebraic forward-vs-inverse `fwdinv` self-check oracle (`check_fwdinv` -> `WorldFwdInvAudit`, `FwdInvReceipt`) across coupled-cone (`Elliptic`/`Pyramidal` + `adhesion`) and `DualScalarBox` lanes.
  - `RoboticsWorldBatch` provides persistent worker-pool `step_all`, `prepare_all`, `finish_all`, `build_sensor_scenes_all`, `evaluate_sensors_all`, fused single-barrier `step_and_evaluate_sensors_all`, zero-clone `record_sensor_banks_all`, `checkpoint_all`, `reset_all`, and `restore_all` with 0-ULP bit-exact parity across worker counts and per-world fault quarantine.
  - `LoadedRoboticsScene` (`feature = "robotics-import"`) loads MJCF/URDF XML strings, in-memory virtual `<include>` + binary STL/OBJ/PLY asset sets (`from_mjcf_with_assets`), self-contained `STORED` `.mjz` bundles (`from_mjz_bytes`, auto-unpacking via `unpack_stored_zip`/`resolve_mjz_entry_xml`, auto-decoding embedded STL/OBJ/PLY meshes for exact mesh inertia and `ConvexHull` GJK/EPA + MultiCCD collision via `RoboticsImportOptions::hull_geoms`, falling back to `TriangleBvh` (`mesh_geoms`) for zero-volume/flat 2D meshes, auto-compiling inline and MuJoCo custom binary `.bin` `<hfield>` assets into `HeightFieldChart` (`heightfields`), and auto-compiling mesh-backed `<geom type="sdf" mesh="..."/>` without plugin overrides into crack-free `OctreeSdf` (`octree_sdfs`)), or `ImportedRobotModel`s directly into a live `RoboticsWorld` (routing MJCF `<body mocap="true">` bodies, mocap geoms/sites/cameras, mocap-bound `Connect`/`Weld`/`Distance` equalities, `<exclude>` mocap pairs, and `<keyframe mpos="..." mquat="..."/>` resets onto `mocap_count`/`mocap_index_by_name`/`mocap_pose_by_name`/`set_mocap_pose_by_name`/`reset_mocap_pose_by_name` with live `SensorScene` sync, MJCF `<option solver="PGS"/>` onto `RoboticsSolverLane::DualCoupledCones`, `Newton`/`CG` onto `RoboticsSolverLane::PrimalCoupledCones` with `ls_tolerance`/`noslip_iterations`/`noslip_tolerance`, `<flag gravity/warmstart/contact/constraint/override/sleep/refsafe/eulerdamp/multiccd/clampctrl/limit/equality/frictionloss/actuation/passive/spring/damper>` switches including contact-only `o_margin`/`o_friction`/`o_solref`/`o_solimp` overrides, pair-level `<pair solreffriction>`, per-joint `solreflimit`/`solimplimit`/`solreffriction`/`solimpfriction`/`margin`, per-tendon `solreflimit`/`solimplimit`/`solreffriction`/`solimpfriction`/`margin`, and per-equality `solref`/`solimp`, `<option density/viscosity/wind>` + `<geom fluidshape="ellipsoid" fluidcoef="..."/>` (including visual-only aerodynamic wings/fins), and `<geom surfacevel="..."/>` onto `WorldGeom::surface_vel`), retaining the pre-decoded `MjcfDocument` + referenced binary assets (`has_source_mjcf`, `bundled_assets`) for closed-loop MuJoCo `mj_copyBack` synchronization and canonical re-export (`sync_mjcf_from_live_model`, `export_mjcf_str`, `export_mjcf_with_options`, `export_mjz_bytes`, syncing `<option>`, 10-DoF `<inertial>` with joint-anchor and `fusestatic` handling, joint dynamics, live geom adhesion/surfacevel, equality activations, and optional `"live_state"` `<keyframe>`), exposing named geometric clearance queries (`geom_distance_by_name`, `body_distance`), named OSC/WBC pose, Jacobian, mass-matrix, RNE, and centroidal-momentum queries (`body_pose_by_name`, `geom_pose_by_name`, `site_pose_by_name`, `body_jacobian_by_name`, `site_jacobian_by_name`, `site_jacobian_dot_by_name`, `geom_jacobian_by_name`, `subtree_com_jacobian_by_name`, `subtree_angmom_matrix_by_name`, `subtree_kinematics`, `full_mass_matrix`, `solve_mass_matrix`, `bias_forces`, `inverse_dynamics_rne`), site rangefinder raycasting (`raycast_from_site`), single-pixel 3D viewport selection (`pick_camera_pixel` -> `CameraPickHit` with body-local grab point for `init_perturb`), and unified multi-channel VLA/RL synthetic vision camera rendering (`camera_info_by_name`, `camera_pose_by_name`, `render_camera_channels`, `render_stereo_camera`, `render_depth_camera` -> `CameraTrackingMode::{Fixed, Track, TrackCom, TargetBody, TargetBodyCom}`, `CameraOutputMask::{DEPTH, DISTANCE, NORMAL, SEGMENTATION, RGB}`, `CameraFrame`, `StereoCameraPair`, supporting perspective spherical-grid raycasting, orthographic per-pixel parallel raycasting via `RoboticsWorld::multi_raycast_per_origin`, stereo `±0.5*ipd` pairs, and `RoboticsWorld::geom_body_id` segmentation), stateless `command_from_ctrl`, named electromechanical drivetrain attachment (`add_joint_drivetrain_by_name`, `add_joint_drivetrain_preset_by_name`, `drivetrain_count`/`spec`/`state`/`last_drivetrain_receipt`/`set_drivetrain_spec`/`set_drivetrain_command`/`set_drivetrain_state`, coupled 2-DoF parallel/differential pair attachment `add_differential_drivetrain_pair_by_names`/`add_differential_drivetrain_preset_by_names`/`differential_drivetrain_count`/`pair`/`state`/`last_differential_drivetrain_receipt`/`set_differential_drivetrain_command`, declarative MJCF `<custom><text name="fs_drivetrain:<joint>[#tag]" data="<preset> [fw=<A>] [enc=<m>[,<o>]] [fric=...] [stiff=...] [vbus=...] [kt=...] [ld=...] [brake=...] [mag=...]"/>`, `<custom><text name="fs_differential_drivetrain:<joint_a>,<joint_b>[#tag]" data="<preset>"/>`, and `fs_shared_dc_bus` auto-wiring on load with lossless copyback in `sync_mjcf_from_live_model`/`export_mjcf_str`, plus shared DC pack `set_shared_dc_bus`/`set_shared_dc_bus_preset`/`set_shared_dc_bus_state`/`clear_shared_dc_bus`/`shared_dc_bus_spec`/`state`/`last_shared_dc_bus_receipt` automatically stepped inside `step_ctrl` and `step2_ctrl`, folded in `check_fwdinv`, `extract_forward_snapshot`, `transition_fd`, & `inverse_fd`, and preserved 0-ULP across `SimHistory` & `checkpoint_full`), full stateful `step_ctrl`/`step_ctrl_default`/`step_ctrl_with_ou_noise` (backed by `fs-control` `ActuatorSpec` / `DcMotorSpec` / `OuControlNoise` with exact analytical `ActuatorSpec::eval_derivatives` & `DcMotorSpec::derivatives` single-DOF implicit damping/stiffness folding into `WorldCommand::{act_damping, act_stiffness}` under `DiscreteMetric`/`ImplicitFast` with saturation drop-out and exact `fwdinv` parity, `actearly` look-ahead across `Motor`, `Position` with `timeconst`/`dampratio`, `Velocity`, `Damper`, `IntVelocity`, `Cylinder`, Millard `Muscle` with `qpos0` `acc0` scaling, full 5-state `DcMotor` (`nominal`, `motorconst`, `inductance`, `thermal`, `saturation`, `cogging`, `lugre`, `controller`, `damping`, and single-channel `input` `voltage`/`pos`/`vel`/`ff`, with winding temperature activation in absolute Kelvin `[K]`), `General`, and live `<adhesion body=.../>` contact adhesion), interactive pacing & stateful scrubbing (`step_ctrl_with_perturb`, `step_interactive_frame_ctrl`, `step_interactive_frame_ctrl_with_perturb`, `scrub_history_to`/`scrub_history_by`), headless `populate_debug_scene` (including loaded MJCF `<camera>` frustums), `<keyframe act=.../>` `reset_to_keyframe`/`reset_to_neutral`, `checkpoint`/`restore` + `checkpoint_full`/`restore_full`, instantaneous `evaluate_sensors`, `build_delayed_sensor_bank`/`record_sensor_bank` across all 47 `RoboticsSensorKind` variants (including native MJCF `<sensor><tactile geom="..." mesh="..."/>` compiled via `TactileTaxelDescriptor::from_triangle_mesh`, per-sensor native MJCF `<sensor nsample/delay/interval/interp>` automatic wiring, `Rangefinder`, `InsideSite`, `InsideSiteEnclosed` Hausdorff convex enclosure, rich `<sensor><contact>` with world-geom remapping and `None`/`MinDist`/`MaxForce`/`NetForce` reductions, and live `ActuatorPos`/`ActuatorVel`/`ActuatorFrc` readbacks), plus native MJCF `<actuator nsample/delay/interp>` `HistoryBuffer` control transport delay, `<actuator inheritrange>` resolution and asymmetric `<joint actuatorfrcrange>` clamping with `fwdinv` and `smooth_vel_jacobian` saturation parity, named-site tactile skin & spherical touch-grid evaluation (`evaluate_tactile_taxels_at_site`, `evaluate_flat_tactile_patch_at_site`, `evaluate_touch_grid_at_site`), full 15-field non-mutating M1 parity snapshot extraction (`extract_forward_snapshot`), and boundary-clamped Lie-manifold `(A, B, C, D)` finite-difference linearization (`transition_fd` over `[dq | dv | da]` and `ctrl`), non-mutating analytical smooth velocity Jacobian (`smooth_vel_jacobian` including `ActuatorSpec::eval_derivatives` & `DcMotorSpec::derivatives`), non-mutating Lie-manifold inverse-dynamics & sensor finite-difference Jacobians (`inverse_fd`, MuJoCo `mjd_inverseFD`), plus non-mutating algebraic `fwdinv` verification (`check_fwdinv`).
  - `LoadedRoboticsSceneBatch` (`feature = "robotics-import"`, `fs_runtime::robotics_scene_batch`, `#![forbid(unsafe_code)]`) runs persistent hybrid spin-before-park worker pools over `LoadedRoboticsScene` environments (`new`, `from_imported`, `from_mjcf_str`, `from_urdf_str`, `from_mjz_bytes` unpacking & building shared `Arc<ConvexHull>`/`Arc<TriangleBvh>` once across all environments), exposing `step_ctrl_all`, `step_ctrl_default_all`, `step_ctrl_with_ou_noise_all`, fused single-barrier `step_ctrl_and_observe_all`, `build_delayed_sensor_banks_all`/`step_ctrl_and_observe_delayed_all`, fused parallel mocap+control+observe `step_mocap_and_ctrl_and_observe_all` + `set_mocap_poses_by_name_all`/`reset_mocap_poses_by_name_all`/`mocap_poses_by_name_all`, `evaluate_sensors_all`, `evaluate_flat_tactile_patch_at_site_all`, parallel multi-channel VLA vision & rectified stereo rendering (`render_camera_channels_all`, `render_stereo_camera_all`, fused single-barrier `step_ctrl_observe_and_render_all`), parallel OSC/WBC queries (`body_poses_by_name_all`, `site_poses_by_name_all`, `site_jacobians_by_name_all`, `full_mass_matrices_all`, `bias_forces_all`, `inverse_dynamics_rne_all`), `reset_to_neutral_all`, `reset_to_keyframe_all`, targeted vectorized-RL `reset_subset_to_neutral`/`reset_subset_to_keyframe`, `checkpoint_full_all`/`restore_full_all`, `DomainRandomizationSpec` (`apply_domain_randomization_all`, `set_gravity_all`, `set_fluid_medium_all`, plus atomic per-drivetrain `drivetrain_specs`/`drivetrain_bus_voltages`/`drivetrain_friction_scales`/`drivetrain_stiffness_scales` and `shared_dc_bus_soc`), parallel drivetrain & shared-bus attachment & telemetry (`add_joint_drivetrain_by_name_all`, `add_joint_drivetrain_preset_by_name_all`, `set_drivetrain_command_all`, `set_drivetrain_commands_all`, `drivetrain_states_all`, `last_drivetrain_receipts_all`, `set_shared_dc_bus_all`, `set_shared_dc_bus_preset_all`, `shared_dc_bus_states_all`, `last_shared_dc_bus_receipts_all`), and per-env error/panic quarantine + recovery with 0-ULP bit-exact parity across worker counts.
  - `robotics_sysid` (`feature = "robotics-sysid"`, `#![forbid(unsafe_code)]`) wires `fs_opt::sysid` (`TimeSeries`, `apply_delayed_ts_window`, box-constrained Levenberg–Marquardt with Huber/Cauchy robust norms, `parameter_confidence_intervals`) and `fs_opt::pseudo_inertia::LogCholeskyInertia` directly onto `LoadedRoboticsScene` via `RoboticsWorld::replace_model_preserving_topology`, live geom friction mutators (`geom_friction`, `set_geom_sliding_friction`, `set_geom_friction_tuple`), and live actuator gain/`kv` mutators (`actuator_index_by_name`, `actuator_gain`, `actuator_kv`, `set_actuator_gain`, `set_actuator_kv`, with `sync_mjcf_from_live_model` copyback) (`identify_robotics_scene`, `simulate_scene_timeseries`, `SysidTarget::{JointDamping, JointStiffness, JointArmature, JointFrictionLoss, JointSpringRef, LinkMass, LinkPseudoInertia, ControlDelayS, GeomSlidingFriction, ActuatorGain, ActuatorKv, DrivetrainFrictionScale, DrivetrainStiffnessScale, DrivetrainBusVoltage, DrivetrainMotorKt}`, `RoboticsSysidResult::{identified_drivetrain_specs, apply_to}`), always restoring the caller's original model, geom frictions, actuator specs, drivetrain specs, and checkpoint state before returning `RoboticsSysidResult`.
  - `robotics_flex` (`feature = "robotics-flex"`, `#![forbid(unsafe_code)]`, `LoadedFlexRoboticsScene`) wires mixed 1D Bergou/Bishop-frame DER rods (`CompiledFlexCompRod`, `flex_dim`/`flex_is_rod`), 2D curved-rest $CR_1$ + `EdgeTriMesh` shells (`CompiledFlexCompShell` with L8 dynamic BVH refit & 3-way self-collision midphase and K7 Sherman-Morrison closed-cavity polytropic gas via `attach_flex_cavity_gas`, `attach_flex_cavity_gas_at_current_volume`, `set_flex_cavity_gas_card`, `detach_flex_cavity_gas`, `flex_cavity_gas_card`, `flex_cavity_gas_state`), and 3D hyperelastic tetrahedral solids (`CompiledFlexCompSolid`, via `compile_mjcf_document_flexcomps_any`, including inline and bundled `.stl`/`.obj`/`.ply` `<flexcomp type="mesh">` auto-welding) directly onto `LoadedRoboticsScene`, colliding unpinned flex nodes against all live static/mocap/articulated `WorldGeom`s (all 7 `WorldShape` variants) via K6 metric-carried augmented-Lagrangian normal + lagged Coulomb friction contacts with MuJoCo `(contype, conaffinity)` bitmask filtering (`flex_contact_mask`/`set_flex_contact_mask`, `last_flex_contacts`), resolving L8 dynamic-BVH 2D-shell implicit vertex-triangle self-collision and non-adjacent 1D DER rod segment-segment self-collision (`enable_self_collision`), plus symmetric watertight multi-flex deformable-to-deformable contacts across 3D-3D, 2D-3D, 2D-2D, 1D-1D rod-rod, and 2D/3D-vs-1D rod capsule pairs (`enable_flex_to_flex_contact`, exposing `flex_surface_triangles` and `active_self_contacts`/`active_flex_flex_contacts`), compositing live 1D/2D/3D deformables (capsules + surface meshes) into Z-buffered multi-channel and rectified stereo VLA camera frames (`render_camera_channels`, `render_stereo_camera`, `render_depth_camera`, `FLEX_SEGMENTATION_ID_OFFSET`, `flex_rgba`/`set_flex_rgba`), emitting backend-neutral `DebugScene` viridis strain heatmaps (`DebugCategory::SolidStress` `StressTriangle`s & 1D rod `Capsule`s), contact friction cones, pin markers, and drag arrows (`populate_debug_scene`, `FlexDebugOverlayOptions`), synchronizing runtime gravity (`set_gravity`) and live deformable Coulomb friction (`flex_friction`/`set_flex_friction`, preserved across episode resets, 0-ULP checkpoints, and `sync_mjcf_from_live_model`/`export_mjcf_str`/`export_mjz_bytes` copyback alongside `flex_rgba` and `flex_contact_mask`), correlated OU exploration stepping (`step_ctrl_with_ou_noise`), deformable-aware MJCF `<touch>` / `<rangefinder>` / `<tactile>` (1D DER rods, 2D shells, and 3D tetrahedral solids with interior containment and barycentric slip velocity) sensor evaluation (`evaluate_sensors`, `build_delayed_sensor_bank`/`record_sensor_bank`, `evaluate_flat_tactile_patch_at_site`) and combined rigid+deformable spherical foveal `TouchGridSensor` evaluation (`evaluate_touch_grid_at_site`), supporting interactive 3D picking & spring-damper nodal manipulation (`raycast_flex`, `pick_flex_camera_pixel`, `set_flex_spring_drag`, `set_flex_node_external_force`), applying both K4 3D isochoric stretch plasticity (`stretch_yield_strain`) and K2 2D crease plasticity (`total_plastic_dissipated_j`/`total_yielded_elements`), applying equal-and-opposite two-way reaction wrenches onto dynamic links via `apply_cartesian_wrench`, locking nested body/mocap `<pin>` nodes rigidly to their owning body, exposing full electromechanical joint drivetrain & shared DC battery bus controls (`add_joint_drivetrain[_preset]_by_name`, `drivetrain_*`, `set_shared_dc_bus*`, `shared_dc_bus_*`), and providing 0-ULP `checkpoint_full`/`restore_full` replay.
  - `LoadedFlexRoboticsSceneBatch` (`feature = "robotics-flex"`, `fs_runtime::robotics_flex_batch`, `#![forbid(unsafe_code)]`) runs persistent hybrid spin-before-park worker pools over independent `LoadedFlexRoboticsScene` environments (`new`, `from_mjcf_str`, `from_mjcf_with_assets`, `from_mjz_bytes`), exposing `step_ctrl_all`, `step_ctrl_default_all`, `step_ctrl_with_ou_noise_all`, fused `step_ctrl_and_observe_all`, `build_delayed_sensor_banks_all`/`step_ctrl_and_observe_delayed_all`, fused single-barrier deformable VLA `step_mocap_ctrl_observe_and_render_all`, `evaluate_sensors_all`, `evaluate_flat_tactile_patch_at_site_all`, parallel OSC/WBC queries (`body_poses_by_name_all`, `site_poses_by_name_all`, `site_jacobians_by_name_all`, `full_mass_matrices_all`, `bias_forces_all`, `inverse_dynamics_rne_all`), parallel `render_camera_channels_all`/`render_stereo_camera_all`, `flex_centers_of_mass_all`, `reset_to_neutral_all`/`reset_to_keyframe_all`/`reset_subset_to_neutral`/`reset_subset_to_keyframe`, `checkpoint_full_all`/`restore_full_all`, `apply_domain_randomization_all` (including `DomainRandomizationSpec::flex_frictions`, drivetrain overrides, and `shared_dc_bus_soc`)/`set_gravity_all`/`set_fluid_medium_all`, parallel drivetrain & shared-bus attachment/command/telemetry APIs (`add_joint_drivetrain[_preset]_by_name_all`, `set_drivetrain_command[s]_all`, `drivetrain_states_all`, `last_drivetrain_receipts_all`, `set_shared_dc_bus[_preset]_all`, `shared_dc_bus_states_all`, `last_shared_dc_bus_receipts_all`), and per-env fault/panic quarantine with 0-ULP parity across worker counts.
  - Contact and speed laws (`FD-FSIM-44`, `RC2-48`, `tests/rc2_48_contact_and_speed_laws.rs`):
    `RoboticsImportOptions::non_associated_primal_normal` (default `true`; applied with
    `apply_mjcf_options`) evaluates elliptic contacts on the `PrimalCoupledCones` lane under the
    non-associated Signorini–Coulomb normal law
    (`fs_contact::primal_proximal::PrimalSolverConfig::enable_non_associated_normal`), in the
    forward step and in the discrete inverse, so a sliding contact gains no normal dilation;
    `false` restores the associated cone. `enforce_actuator_velocity_limits` (default `true`, on
    the import options and on `RoboticsWorldConfig`) keeps actuators from driving a scalar joint
    past `JointLimits::velocity()`; gravity, contact and braking may still back-drive it faster.
    `fs_mbd::articulated::ArticulatedModel::validate_velocity` refuses a speed above the rating
    only on `JointLimitPolicy::Refuse` joints unless `with_strict_state_velocity_limits(true)`.
- **No-claim boundary**: `RoboticsWorld` runs regularized soft-constraint `Estimate`-authority contact dynamics (associated- or non-associated-cone primal, non-associated dual-PGS, or two-pass box-friction dual) and `Estimate`-authority speculative CCD; it does not mint `Verified` contact separation or exact hard-contact Signorini-Coulomb complementarity certificates.
