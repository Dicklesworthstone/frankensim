# fs-flyer-wasm — CONTRACT

Layer: L6. Bead: frankensim-wf-root-guzez.1.3 (E0.3, Wright Flyer program).
Spec: COMPREHENSIVE_PLAN_FOR_REAL_TIME_WRIGHT_FLYER_SIM_WITH_FRANKENSIM.md
(ROUND 6 steady state), §7.1.

## Purpose and layer

Layer L6 (boundary crate). What this crate IS:

The single boundary between the Wright Flyer presentation plane (three.js)
and the simulation plane (FrankenSim physics), compiled to
`wasm32-unknown-unknown`. It follows the `fs-wasm` pattern exactly:

- **Own `[workspace]`** with a nested `Cargo.lock`: browser builds never
  depend on the state of unrelated in-progress native crates. The lock is
  reviewed; CI must fail if a build mutates it (lock-drift gate).
- **`cdylib` + `rlib`**: the same pure functions compile natively (tests,
  goldens) and to wasm (the shipped boundary).
- **wasm-bindgen confined to wasm32** (`[target.'cfg(target_arch =
  "wasm32")'.dependencies]`): native builds stay dependency-clean.
- **asupersync canonical browser profile pinned** (`wasm-browser-prod`):
  the fs-exec cone requires exactly one canonical wasm profile feature;
  this workspace pins it so downstream flyer crates inherit a working
  wasm32 build (plan §11.3 standing caveat).

## Invariants

Boundary contracts, inherited by every future API entry:

1. **Typed-refusal JS envelope.** Every fallible entry returns
   `{"ok": ...}` or `{"refusal": {"code", "message", "ranked_repairs"}}`.
   Codes are stable machine-readable strings; repairs are ranked, most
   likely fix first. No silent clamping; no runtime traps.
2. **Determinism digests.** Trajectory-bearing entries expose an
   `fs-blake3` content digest under a versioned domain
   (`org.frankensim.fs-flyer-wasm.hello-trajectory.v1` for the hello
   kernel). Bit-identical runs produce identical digests; the pinned
   canonical golden seeds the six-lane golden program (E6.2). The
   golden-bump protocol applies to any change.
3. **Admission caps are exact.** Refusal boundaries are tested at cap AND
   cap+1 (workspace law), and every trajectory-bearing entry performs the
   admission before allocating or stepping.
4. **Canonical rotation ownership.** Quaternion arrays exist only at the
   browser ABI. They are admitted into `fs_ga::So3` without silent
   normalization, and all stepping thereafter uses `fs_ga::{So3, Vec3}`
   through `fs_time`'s group integrators.

## Public types and semantics

### v0 surface (E0.3 scaffold)

| Entry | Kind | Contract |
|---|---|---|
| `hello_spin` / `flyer_hello_spin` | pure / wasm | deterministic free rigid-body symmetric-split spin over canonical `fs_ga::So3` state (`fs_time::lie::compensated::rigid_body_momentum_step`, eliminating secular scalar-trig norm drift without renormalization); refuses non-finite input, non-positive inertia, orientation outside SO(3), out-of-domain dt, steps > 1,000,000 |
| `hello_digest` / `flyer_hello_digest` | pure / wasm | full-trajectory bit-exact content digest (hex) under the versioned domain; performs the same admission, including the exact step cap, before allocation |
| `hello_spin_json`, `refusal_envelope`, `hello_envelope` | pure | the JS envelope renderers (shared by native tests and the boundary) |
| `aero_step` / `flyer_aero_step` | pure / wasm | second-order symmetric momentum kick–drift–kick rotation through `fs_time::lie::rigid_body_torque_step`; torque is held in the principal body frame over each tick, with the same state/step admission as `hello_spin` |

The driven rotation uses half of the applied angular impulse on each side of
the free Lie-group step. Its G1 regression checks both the analytic attitude
and angular momentum for constant principal-axis torque, including a single
tick. Free-spin replay is unchanged. General state-dependent aerodynamic
torques need endpoint coupling; freezing such a load does not inherit the
held-torque integrator's second-order claim.

### Archive-loader surface (E0.9c slice, bead guzez.1.9.3)

`archive::` implements the verifying-loader mechanics of the frozen E0.9a
contract (`data/wright-flyer/replay-identity-schema-v1.json`) against a
LOCAL content-addressed store (`data/wright-flyer/archive-fixture/`):

| Entry | Contract |
|---|---|
| `verify_target_bytes` | size check BEFORE hashing, then BLAKE3 content identity vs the targets manifest |
| `verify_dual_publication` | both copies verified independently + byte equality (the read-back rule; never provider-native replication) |
| `publish_dual_with_verification` | caller-supplied immutable primary and mirror writes, independent read-back verification, then caller-supplied TUF targets publication; shared/blank endpoint identities and every failed verification refuse before metadata publication |
| `parse_hello_envelope` | STRICT fail-closed v1 parser — exact nine keys in canonical order; any deviation refuses (a tolerant line reader is how a gate dies silently) |
| `replay_generation` | backward playback: re-executes the archived generation, compares trajectory digests; divergence is a typed refusal, the "old-exact" contract's teeth |

The fixture archives generation 0 (the canonical hello scenario, dt as the
integer ratio 1/120) with its pinned trajectory digest; the battery drives
corruption, truncation, mirror-divergence, malformed-envelope, and
wrong-kernel-replay twins.

`ArchivePublicationStore` and `TufTargetsPublisher` are deliberately injected
capabilities. They do not configure R2/S3, establish retention locks, hold
credentials or TUF keys, sign metadata, or mint provider receipts; those are
external E0.9b authorities. The coordinator only prevents target metadata
publication until two distinct endpoint identities have independently uploaded
and read back the exact immutable bytes.

### Engine surface v1 (E5.1, bead guzez.6.2)

`engine::EngineSlot` wraps the REAL `fs_flyer::simloop::SimLoop` (the
E4-certified physics: equilibrated tick-0 closure, coupled prop–airframe
force build-up per tick, canard mechanism, perception/pilot family, OU
gust). Scalars in, envelopes out — no JSON parsing at the boundary, no
serde, no mocks. The wasm exports are 1:1 wrappers over a thread-local
slot; the SAME functions are battle-tested natively (`engine_battery`)
and from node against the actual wasm binary
(`node-harness/engine_harness.mjs`).

| Entry | Contract |
|---|---|
| `flyer_engine_init(seed, rho, headwind, mode, member, rail_m, max_ticks)` | invalidates any prior lifecycle BEFORE admission, then equilibrates and mints RunIntentId after the tick-0 digest; a failed replacement leaves no prior run available to step, digest, or checkpoint |
| `flyer_engine_step(has_input, lever_n, warp_rad)` | one 120 Hz step; mode words: 0=fixed, 1=historical(member), 2=human (input REQUIRED every tick — absent or non-finite input is a typed refusal, never a silent zero-hold); the success envelope carries reduced lateral `p/phi/r/psi` as real engine state |
| `flyer_engine_digest()` | chained per-tick blake3 digest (`org.frankensim.wf.sim-digest.v1`) — bit-identical lifecycles are checkable |
| `flyer_engine_checkpoint()` | exact live checkpoint bytes bound to the active `run_intent_id`; browser transport additionally binds each request/reply/refusal to a monotonic request id and discards a reply that is stale for either identity |

Terminal events arrive IN-BAND as `phase` words (`ended:ground-contact`,
`ended:rail-end-without-lift`, `ended:max-ticks`,
`ended:envelope-exceeded`); a mid-flight aero refusal ENDS the run as
`ended:envelope-exceeded` with `envelope_refusal_code` carried in the
same envelope — the UI gets a receipted flight ending, never a trap.

### Explicit spatial wind in browser physics and recordings

`EngineSlot::init_with_spatial_wind` and
`flyer_engine_init_spatial_wind` take the existing scenario inputs, an explicit
CG/distributed flag, roughness/displacement/reference heights, spatial strength,
length scale, phase-advection speed and one correlation time per spatial mode.
The scenario headwind is the log-law speed at the supplied reference height.
The borrowed mode count is admitted before copying the array. Failed admission
invalidates the previous slot and returns the native refusal; it never selects
legacy wind. CG sampling produces V3 checkpoints; distributed strip/disk
sampling produces V4. Existing initialization retains its previous behavior.

The browser worker selects this entry when `ScenarioInit.spatialWind` is
present. An older WASM bundle without the entry refuses the request. The
recording stores every declared wind parameter and sampling choice, with copied
correlation times. Spatial recordings use `flight-recording.v3`, which older
readers reject before dropping the wind model; legacy v1/v2 payloads retain
their existing meanings and frame strides. Missing or invalid v3 wind data
refuses. The scene's atmospheric visualization remains a separate field model.

For example, an explicitly exploratory distributed scenario can use:

```ts
const scenario = {
  ...dec17Scenario(1903n, MODE_FIXED),
  spatialWind: {
    sampling: "distributed" as const,
    roughnessLengthM: 0.003,
    displacementHeightM: 0,
    referenceHeightM: 2.4,
    sigmaMps: 0.3,
    lengthM: 20,
    advectionMps: 11,
    correlationTimesS: Array(8).fill(1.8),
  },
};
```

These are supplied synthetic-field parameters, not calibrated historical
weather or a new default. Native boundary tests compare both selected modes
against independently initialized `SimLoop` states, digests and complete live
checkpoints. Browser adapter/recording tests cover parameter routing, mode
preservation and refusal without fallback.

### Material atmosphere through the same browser lifecycle

`EngineSlot::init_with_material_air` and `flyer_engine_init_material_air` accept
temperature in kelvin, absolute pressure in pascals and relative humidity as a
fraction referenced to liquid water. They call the original shared moist-air
owner once and initialize native material-bound spatial flight. Density is
derived before trim; there is no independently authored density input on this
entry. Gas/source-domain and flight-envelope refusals invalidate the old slot.
The original native V5 checkpoint retains every gas coefficient and sampling
mode, and the normal snapshot/digest/checkpoint interfaces continue to work.

The existing worker selects this path when `ScenarioInit.materialAir` is present,
together with `spatialWind`. For the example above, add:

```ts
materialAir: { temperatureK: 293.15, pressurePa: 98000, relativeHumidity: 0.6 }
```

The legacy `rhoKgM3` field is ignored by this explicit material entry. Recordings
retain the three defining gas inputs and complete wind configuration under
`flight-recording.v4`. Older readers refuse that schema. Missing gas/wind data,
invalid basic inputs or a loaded engine without the material entry refuse
without substituting legacy density. Configuration identities include both
physical inputs, so changed weather cannot inherit a challenge's reference
configuration. Native tests compare actual stepped checkpoints with `SimLoop`;
browser tests cover dispatch, copying, replay admission and configuration identity.

This remains a prescribed homogeneous gas with the existing incompressible,
Reynolds-independent force laws. It does not add thermodynamic evolution,
source-backed historical weather, Reynolds corrections or acoustic propagation.

### Convergence 6-DOF surface (`system::FlyerFlightSystem`, `FlyerDynamicAircraft`)

`system::FlyerFlightSystem` (and its `wasm32` wrapper `FlyerDynamicAircraft`)
implements Bead `frankensim-rc-1109-root-3gc12.13.3` Do Item 1 on the shared
composition kernel (`fs_ports::component::Component` + `fs_system::System` +
`fs_system::Ledger`):

- **`airframe`** (`fs_mbd::component::RigidBody`, reused verbatim): full 6-DOF
  energy-momentum midpoint rigid body under world NED gravity, with the published
  principal inertias (`Ixx = 1787`, `Iyy = 367`, `Izz = 1821` kg·m²: 1318, 271 and
  1343 slug·ft², Jex and Culick, AIAA 85-1804; until 2026-12-23 the engine flew with
  a rule of thumb, 803, and an unsourced 1040). Roll, pitch, and yaw dynamics evolve directly on
  this single body with no separate lateral integrator.
- **`aero_propulsion`** (`FlyerAeroPropulsionComponent`): six-degree-of-freedom
  wing, canard, twin vertical rudder, parasite and propeller loads come from the
  framed spatial owner
  `fs_flyer::spine::rotors::propulsion::GearedPropulsion::new_spatial` with
  `LiftingSurfaces` (coupled multisurface Weissinger lattice over `fs-wing`,
  3-D blade-element propellers over `fs-airscrew`, the parasite drag ledger and
  `ShaftDrive`). Wing warp enters the 16 wing strips' `StripSpec::twist_rad`
  directly via `ReducedAeroelasticWarp` (antisymmetric command-driven loaded
  twist); roll moment, roll damping, side force, weathercock yaw, yaw damping
  and linked twin-rudder yaw (`SurfaceId::Vertical` panels at `arm_m = -3.35 m`,
  area `1.86 m^2`, chord `0.4572 m`, slaved twist `2.5 * delta_w` when
  `rudder_linked`) are solved by the lattice and parasite ledger. No source
  states where the rudders and the propellers stood; both are read off the
  three-views in AIAA 2004-0211. One differential induced-drag yaw bundle not
  resolved by CG-lumped `InducedDragGroup`
  (`induced_yaw_nm_per_rad_at_ref_q = -42.0` from `fs_flyer::lateral`), and the
  low-speed / post-stall rotational damping triple (`low_speed_rot_damping_m4 =
  [45.0, 22.0, 55.0]`) are explicitly declared as estimated fields on
  `FlyerDynamicCard`.
  - **Ground effect (`frankensim-rc-1109-root-3gc12.13.3.2`):** when
    `FlyerDynamicCard::ground_effect` is `true` (default on all flight cards),
    the flat world sand plane `z_world = 0` is expressed in body FRD coordinates
    as a certified `fs_wing::images::GroundPlane` (`dot(n_body, p) = offset_m`,
    where `n_body = R(q_mid)^T * [0, 0, 1]`) and bound through
    `GearedPropulsion::with_ground_plane`, activating exact mirror-horseshoe
    images in `fs_wing::nonlinear::InfluenceOperator::build_with_ground` and
    propeller disk inflow (`fs_wing::images::induced_velocity_with_ground_plane`)
    — no scalar ground-effect multiplier anywhere. With `0.25 m` or more under
    the lowest panel the plane is bit-identical to `z_world = 0`; when a wing
    tip comes nearer, as it does with the skids in the sand, a C^1 clearance
    floor (`0.15 m`, blended over `[0.05, 0.25] m`) keeps the vortices clear of
    their own images. The launch truck holds the skids 8 in off the ground
    (National Park Service, Historical Handbook 34), so the lower wing starts
    `0.68 m` above the sand, a third of its chord. No claim is made for the
    pressure under a wing that near: one bound vortex per strip does not
    resolve it.
  - **Wind and seeded gusts (`frankensim-rc-1109-root-3gc12.13.3.2`):** a
    declared 3-D NED wind enters on `wind_inflow`. When `FlyerDynamicCard::gusts`
    (or `FlyerFlightSystem::set_gusts` / `FlyerDynamicAircraft::set_gusts`) is
    set to a validated `FlyerGustSpec { seed, sigma_mps, tau_s }`, three
    independent exact-discrete Ornstein-Uhlenbeck modes owned by
    `fs_atmo::ou::StationaryOuPath` advance on the 120 Hz clock from
    `STATIONARY_ANCHOR_TICK` with counter-addressed Philox innovations (committed
    only on accepted steps so step shortenings and retries never rewind the
    path), adding a bounded gust perturbation onto the mean wind (`<= MAX_WIND_MPS`)
    that replays bit-for-bit across runs at a fixed seed. `FlyerGustSpec::kitty_hawk_dec17_estimated`
    (`sigma = [1.8, 1.2, 0.4]` m/s, `tau = [2.5, 2.0, 1.0]` s) is explicitly
    `Estimated` (no 1903 high-frequency anemometer time series exists).
  Twin-propeller shaft kinetic energy is `0.5 * I_rot * omega_prop^2`. Wake
  drag, slipstream losses and aerodynamic damping route to `atmosphere_ambient`.
- **`rail_skid_contact`** (`FlyerRailSkidContactComponent`): geometric
  variational 6-DOF unilateral contact for the 4-point launch monorail truck
  (a flat rail of declared length, `RAIL_MU = 0.05`) and the 4-point ash-skid
  landing gear on Kitty Hawk sand (non-adhesive unilateral normal spring,
  compaction damping, regularized isotropic Coulomb friction), plus optional
  conservative gravitational potential for the 1904 Huffman Prairie catapult
  derrick weight. There is no terminate-on-contact
  (`if h <= 0 -> Ended`) and no velocity or position clamping; friction and
  impact losses route to `ground_skid_ambient`.
- **Analytic `PortTangent` on all three components (`frankensim-bzjxt`):**
  `FlyerFlightSystem::new` registers `airframe`, `aero_propulsion`, and
  `rail_skid_contact` with `SystemBuilder::add_with_tangent`, eliminating
  `fs-system`'s per-column finite differencing and `resolve_column` retries
  without changing the accepted nonlinear physics or energy ledger:
  - `fs_mbd::component::RigidBody` differentiates the midpoint translation
    (`dt / (2 m) * I_3`) and principal-frame implicit angular-momentum equation
    analytically;
  - `FlyerRailSkidContactComponent` differentiates the active unilateral
    contact, friction, catapult, and heat map with exact first-order dual
    arithmetic (smooth across zero velocity and zero rotation);
  - `FlyerAeroPropulsionComponent` retains a pure single-slot cache keyed on
    the exact bitwise `(old, dt_s, inputs)` of the converged evaluation and
    lazily factors the exact implicit-function-theorem linearization of the
    coupled 28-strip nonlinear lifting-line + 2-disk BEMT system (including
    exact `d(ratios)/d(stream, ground)` of the 44-panel linear chord-row split,
    trailing-leg wake-direction gradients, and 5-direction `Dual5` image-vortex
    gradients w.r.t. `(stream_e1, stream_e2, ground_g1, ground_g2, offset_m)`
    when ground effect is active), verified against central finite differences
    to `<= 5e-4` across all 6 coupled unknowns (both airborne and at rail height
    `h = 2.4 m` with tilted ground plane) and exact adjoint consistency
    (`64 * f64::EPSILON`) via `check_port_tangent`.
- **Events cut the step** (`Proposal::Shorten`), so a support changes between
  steps and never under a Newton iteration: a loaded truck pad about to run off
  the rail's end ends the step inside `RAIL_END_BAND_M` of it and leaves with
  the next step, its start-of-step elastic energy booked as heat in the dolly; a
  skid point's first touch ends the step just above the sand
  (`SKID_TOUCH_BAND_M`). A truck pad past the rail's end has no support, and gets none again when the wind blows
  the aircraft back over the rail: the end is a step down (`RailSkidContactState::pads_past_end`).
- **Step retries.** A step that an interface's energy check refuses is solved again at the
  kernel's default relative tolerance of 1e-12 in place of 1e-9 (`solve_to`); the check stays the same. With
  the engine shut the power through the propeller shaft is small, and the share of the largest torque that the
  first solve may leave is more than that check allows, at any step length. A step the kernel cannot close at
  the asked length is retried at half its length, and so on down to 1/256 (`STEP_RETRIES`): the same model
  and the same tolerances on a shorter step. The report carries the length taken, and a
  step cut at an event is shorter than asked: `n` steps advance no more than
  `n * dt_s`, and `dt_accepted_s` says how much they did. A refusal that does not
  depend on the step's length (a non-finite port input, a non-physical
  temperature, a cancellation) is returned as itself at once, not retried.
- **Pitch damper** (`PitchDamper`, optional): `command - k_theta * (pitch -
  pitch_ref) - k_q * pitch_rate`, held within `authority_rad`, applied to the
  canard before each step once the rail has released, never with the skids on
  the sand or below the lattice's flying speed. The pitch term acts only within
  60 deg of level wings; past that bank only the rate term does. Its gains are
  the kernel emergence tests'. They were tuned by hand for this model and are
  not a historical pilot, and the damper does not fly the launch: with the
  lever left alone the recorded launch ends the same way with it on or off.
- **Wing leveller** (`WingLeveler`, optional, off by default): `command - k_phi *
  bank - k_p * roll_rate` on the warping, held at its stop, silent on the rail
  and the sand as the damper is. The cradle then asks for a bank. Its gains are
  tuned by hand for this model. With the damper it is a modern stabilizer; the
  brothers had nothing like it, and the page says so.
- **Page surface** (`wasm32`): `FlyerDynamicAircraft::new(scenario, headwind_mps)`
  with `FlyerScenario::{KittyHawkDec17, Huffman1904Catapult, AirborneTrim}`. The
  aircraft is the scenario's card in that steady headwind, which is its own
  before the first step (a headwind blows along `-x`), so the first snapshot
  already carries it; `AirborneTrim` starts at the trim airspeed in whatever
  wind it is given. The aircraft flies with `SlipstreamCoupling::Reciprocal`
  (below), so a launch can start in still air. Its card JSON carries
  `stall_start_rad`, the angle of attack where the sections begin to separate;
  past it the loads are a rougher estimate and the page says so. `Huffman1904Catapult` is the registered `huffman_scenario`'s
  conditions: a 30 m rail, a near-calm 2 m/s wind and summer air at 1.17 kg/m^3
  (294 K), each a declared choice where no source publishes it.
  `set_controls(canard_offset_rad, warp_cmd_rad, throttle, wind)`, the canard as
  an offset from the trim deflection and held at the dossier's +/-30 deg stop
  (`CANARD_STOP_RAD`); `set_wind`; both refuse a non-finite wind or one faster
  than `MAX_WIND_MPS` (40 m/s); `set_gusts(seed, sigma_x, sigma_y, sigma_z,
  tau_x, tau_y, tau_z)` and `clear_gusts()` for seeded reproducible `fs-atmo`
  OU wind gusts; `set_assist`; `set_wing_leveler`; `advance(dt_s, steps)`, which
  returns the steps accepted and ends with the kernel's typed message on a
  refusal; `snapshot_json`; `snapshot_into(out)`, `SNAPSHOT_F64S` words in the
  layout documented on `FlyerFlightSystem::snapshot_into`, refusing a buffer of
  another length with `InvalidSnapshotBuffer`; `card_json`; `trim_canard_rad`.
  The snapshot carries the outcome (`Outcome::{OnRail, Airborne, OnSkids,
  Stopped}`; at rest on the sand is `Stopped` even with the truck still under
  the tail), the lattice weight, the applied and commanded canard, the warp
  command, the wind, the propeller load torque, mass and weight, the Newton
  iterations, the accepted step length and its shortenings. The page shows
  these and computes no physics of its own.

### Two aircraft and what may be changed about them (`Flyer`, `FlyerDesign`)

`Flyer::Of1903` is the aircraft of 17 December 1903 and `Flyer::Of1905` the
Flyer III of October 1905. `FlyerDynamicCard::with_design` changes five values of
either; over wasm a design is six numbers, the year and those five.

- **The five values** (`FlyerDesign::ranges` gives each one's unit, limits, the
  Wrights' own value and its source): the centre of gravity (0.5 m either way
  along the chord), the elevator's area (2 to 9 m²), the droop of the wing tips
  (0.6 m either way), the engine's power (5,000 to 18,642 W) and the stop of the
  warping (0 to 0.26 rad). A design equal to the card's returns the card
  unchanged, to the last bit.
- **Refusals.** A value outside its limits is refused by name with the limits. A
  design inside them that holds no level flight is refused by the level-flight
  solve. The solve walks from the Wrights' aircraft in short steps, so a design's
  trim does not depend on the design tried before it.
- **What follows a change:** the canard's rest, the pitch the damper holds, the
  propeller speed and a start in the air are trimmed again. The weight moves
  along the chord, and the skids and the height on the rail move with it.
- **What does not:** mass and inertia stay the card's. The weight of a larger
  engine or elevator and the ballast that would move the centre of gravity are
  not counted.
- **Droop.** The lattice hangs with the tips, 10 in on the aircraft of 1903 and
  none on that of 1905.
- **Pitch stability** (`pitch_stability`, `flyer_pitch_stability`): central
  differences of the rates of the system that flies, about its own level flight,
  with the elevator and the propeller speed held and out of ground effect. It
  gives the static margin, the growth rate of the fastest-growing motion and how
  fast that swings. It speaks for small motions about level flight only.
- **What is not known of 1905.** The height of its centre of gravity and its
  blades' widths and angles are not published; those of 1903 stand in. Its rudder
  had a control of its own by then and is linked to the warping here.

### The air around the aircraft (`air::FlyerAir`, `FlyerAirView`)

`FlyerFlightSystem::air_into(out)` (`air_len` words, layout on `air::AIR_HEAD`)
writes what the last accepted step left behind: pose, wind, propeller induction
and thrust, the circulation of every strip and the force on it. `air::FlyerAir`
turns such a record into the velocity of the air at any point. It flies nothing,
so it runs in another worker than the engine and on a recorded step.

- **One definition.** The velocity is the wind, plus the lattice's bound and
  trailing vortices with their images in the ground
  (`fs_wing::component::LatticeAir`, the influence the solve itself sums), plus
  the two propeller streams (`DiskAxes::wash_factors`, the wash the wing strips
  meet). `probe` returns the three apart.
- **Closed against the loads.** `wing_check` sums air density times drawn
  circulation times the drawn air at every bound vortex of the two wings, and
  returns it beside the lift and induced drag the solve put there. The test
  `the_drawn_vortices_carry_the_wings` holds them to 2 %. Section (profile) drag
  is no circulation and is left out of both.
- **Volume.** `probe` also returns the divergence of the wings' part, by central
  differences. A Biot–Savart field has none away from its lines.
- `streamlines` are lines of the air past the aircraft at one moment; `carry`
  moves smoke from the record shown before to the one shown now and returns
  `false`, moving nothing, when they are not consecutive steps. Both weaken the
  swirl within `TRACE_CORE_M` of a vortex line, so that a path does not wind
  round it for ever; `probe`, `velocities`, `wing_check` and `forces` do not.
- `forces` gives each strip's force split into lift and drag about the wind at
  that strip, the thrusts, struts, weight, ground reaction, their sum and the
  moment about the centre of gravity.
- A record of another length, or one that holds a non-finite number, is refused.

It claims no more than the solve: the wake is **prescribed**, straight legs
trailing aft of the wings, so it does not roll up, sink or remember earlier
steps. A propeller's stream ends two radii from its disk and does not narrow, so
it does not by itself keep the air's volume, and the divergence above leaves it
out. There is no pressure, turbulence, boundary layer or separated flow in the
picture.

### Effects a flight may switch on (`flight_effects`, `flight_physics_2980`)

All are off unless asked for. With all of them off a flight is bit for bit the
flight without them; `switched_off_2980_options_reproduce_baseline_bit_for_bit`
holds that. The physics belongs to `fs-wing`, `fs-atmo`, `fs-airscrew`,
`fs-flyer` and `fs-mbd`; this crate connects it.

- **The elevator on its hinge** (`CanardLinkageSpec`): the lever holds the canard
  through a springy cable against the air's moment about the hinge, and can be
  let go. Cable stiffness (350 N m/rad) and damping are estimates.
- **Wind that grows with height** (`BoundaryLayerWindSpec`): the logarithmic law
  over sand (roughness 3 mm, reference height 3 m) and, if asked for, Mann
  turbulence that does not blow through the ground. The whole aircraft meets the
  wind at its centre of gravity.
- **Wing tips, canard and propellers on the sand** (`airframe_strikes`): tips and
  canard push and drag as the skids do. A propeller that reaches the sand is
  reported (`AirframeImpactReport`); what then breaks is not modelled, and
  nothing ever breaks off.
- **The engine's torque over its speed** (`EngineCurveSpec`), with losses in
  chains and bearings (95 percent and 0.08 N m s/rad, both estimates), and an
  engine that loses power or stops at a chosen time.
- **Settling on the rail** (`prelaunch_settle`), **the air a wing carries along**
  (`added_mass`) and **the wake's memory** (`unsteady_wake`).

None of them is tuned to the flights of 17 December 1903, and the page's table
of those flights is flown without them.

### Augmented-engine poles for the eigenmode tile

`modes_json` and its export `flyer_modes_json` trim `wright_openloop_v1` at
`MODES_RHO_KG_M3` (1.294 kg/m³) from the trim battery's start. They then build
fs-flyer's 7-state augmented linearization without a pilot (`linearize`,
`augmented::canard_control_column`, `augmented::build_engine`). They return
`augmented::attribute_modes`'s poles, each with its structural family and
attribution shift, together with the trim, the state labels and the declared
approximations.

A refusal anywhere in that chain returns the refusal envelope; a trim refusal
is first wrapped by `wrap_trim_refusal` to name its subsystem. A non-finite pole
or shift refuses as `modes-nonfinite`. The page's eigenmode tile computes this
once on the main thread and shows the poles. They belong to the trim, not to
the live flight state. `engine_battery` compares every pole, family and shift
in the envelope with a direct fs-flyer computation, and asserts that the
open-loop pitch instability (a pole with positive real part) persists.

## No-claim boundaries

- The hello kernel is a torque-free rigid body. It makes **no aerodynamic,
  historical, or Flyer-specific claim**; it exists to prove the toolchain,
  the refusal envelope, and the determinism discipline end to end.
- Native-vs-wasm digest identity is a **goal enforced by E6.2's six-lane
  golden program**, not a claim this crate can certify alone; until those
  lanes run in CI, cross-platform identity is `Estimated`.
- Nothing here allocates authority over the FlyerScenario/ModelId identity
  machinery (E0.9); the envelope carries no identity claims yet.
- The lateral envelope fields inherit `fs-flyer`'s Estimated reduced-model
  ceiling. Transporting them to the scene does not promote them to calibrated
  historical or structural authority.
- The 6-DOF surface makes **no claim of reproducing the 17 December 1903
  flights** as a calibrated historical reconstruction. `comparison::comparisons` returns what it makes of 29
  published quantities (wind tunnel, propeller test, the day's log, two calculations by others), with the limit
  each is held to by the tests; the page's README prints the table. Three numbers in the card are fitted to the
  tunnel measurements and named so: the crest of the mean line and the turn past the stall (`FLYER_SECTION`) and
  the drag area of the parts nobody lists (`UNLISTED_DRAG_AREA_M2`). In a steady wind the launch needs the whole
  rail where the record says about 40 ft, and on 12 hp level flight is 17 % slower than the brothers reckoned.
- Hands off, the 17 December launch does not fly. In the steady 21 mph the brothers read at the camp the aircraft
  runs the whole rail, leaves its end after `10.3 s` at `12.3 m/s` through the air with `3,121 N` of lift for
  `3,336 N` of weight, and settles on the sand, with the pitch damper or without it
  (`sourced_december_17_launch_with_ground_effect_and_gusts_is_recorded`). It flies when somebody raises its nose:
  on the rail it sits `2.7°` below the pitch of level flight. Gusts of three seeds lift it off after `1.7` to
  `12.1 s` for half a second, and a fixed seed repeats bit for bit.
- The vortex images of the sand add `631 N` (`11.5 %`) to the lift at `15.0 m/s` and `h = 2.4 m`; an independent
  estimate with one image pair gives `622 N`
  (`ground_effect_at_rail_exit_matches_independent_image_vortex_estimate`). Without them (`ground_effect = false`)
  the steady launch reaches `2,736 N` on the rail.
- Where each launch ends with the lever left alone, on a 1/30 s step, is printed
  by `page_launches_report_their_outcomes` (run by hand: `--ignored
  --nocapture`). Winds up to 35 mph (15.6 m/s), the page's largest, with gusts and
  the controls alone or at full travel, are flown by
  `two_hundred_visitors_fly_in_five_winds` (by hand as well). On 22 December 2026
  878 of its 2,406 flights of 12 s were flown, gust seeds 0 to 79 in four winds and
  six flights in calm air: no step was refused, and the largest energy defect was
  `3.0e-11 J`. The rest was left out for its length. Stronger winds are barely tried.
- Side force, roll from warp and rudder yaw are solved by the framed 3-D spatial
  lattice and parasite ledger; the two unmeasured rudder offsets, the
  differential induced-drag yaw coefficient (`-42.0 N*m/rad` at `76.8 Pa`), and
  the low-speed rotational damping triple are `Estimated`. Classical CG-lumped
  `InducedDragGroup` does not yet apply the ground-effect induced-drag reduction
  factor (`D_i` scales with free-air `|F_perp|^2`).
- A stalled strip and a propeller blown from behind follow mean laws for flows
  that are unsteady: a separated flat plate, and the curve through measured
  rotors in axial descent (`AxialFlow::Any`). Neither gives the shaking, and
  neither was compared with a Wright propeller or wing in that state. The older
  blend by airspeed and advance ratio lives only in `legacy.rs`.
- The energy check of the skids and the launch truck allows the rounding of the
  coordinates a compression is taken from (32 machine precisions times force
  times length), besides that of the energies themselves.
- The regularized sand friction (0.05 m/s slip scale) has no static regime: a
  parked aircraft creeps downwind at a few centimetres per second.
- One kernel step with exact `PortTangent` and vortex-image ground effect costs
  about `2.0–3.1 ms` natively and `7.4–8.1 ms` in V8 (aarch64-macos,
  2026-11-29; `examples/kernel_step_cost.rs` prints the native sweep), inside
  the `33.3 ms` 30 Hz frame budget on that host. The page status chip still
  measures actual device wall-clock pacing.
- The pitch damper's gains are hand-tuned for this model. A flight held by them
  is a flight of the model under a controller, not a record of the Wrights'
  piloting.
- The dolly's pads are declared at +/-1.2 m about the CG and the rail's height at
  2.4 m under the CG; both are estimates, and the nose drop at the rail's end
  follows from them.

## Error model

Every fallible entry returns the typed-refusal JS envelope
(`{"refusal": {"code", "message", "ranked_repairs"}}`); codes are
stable machine-readable strings tested at cap AND cap+1. Vocabulary:

`non-finite-input`, `non-positive-inertia`, `non-unit-quaternion`,
`timestep-outside-domain`, `step-budget-exceeded`, `lie-step-refused`;
archive loader:
`archive-size-mismatch`, `archive-content-digest-mismatch`,
`archive-mirror-divergence`, `archive-envelope-malformed`,
`archive-replay-digest-mismatch`, `archive-publication-topology-invalid`; ring (E5.0): `ring-config-invalid`,
`ring-abi-mismatch`, `ring-publish-invalid`, `ring-lease-torn`,
`ring-epoch-stale`; engine (E5.1): `engine-not-initialized`,
`mode-invalid`, `scenario-invalid`, `control-input-missing`,
`run-ended` (+ native physics refusals pass through verbatim at init;
mid-flight aero refusals become the `ended:envelope-exceeded`
terminal).

## Determinism class

Bit-exact within a lane: identical inputs produce identical trajectories
and identical `fs-blake3` digests under versioned domains (per-lane
SELFTEST goldens: native aarch64 debug+release, wasm-node dev+release).
Cross-lane identity is enforced by the E6.2 six-lane golden program;
the tracked cross-lane divergence class is bead guzez.7.2.1. All
transcendentals route through `fs-math det::`; randomness is philox
counter-addressed (no wall-clock, no thread order).

## Cancellation behavior

The boundary is synchronous and single-shot per call: no entry blocks,
polls, or spawns. Cancellation is the CALLER's concern (the worker drops
the slot; a new `flyer_engine_init` replaces any prior run, with the
E5.0 ring epoch bump as the consumer-side stale-guard). Long-running
loops live sim-side under `fs-exec` checkpoints, not here.

## Unsafe boundary

No `unsafe` in this crate. The wasm ABI surface is wasm-bindgen-generated;
shared-memory transport (SAB seqlock) lives in the JS worker against the
protocol invariants tested by `ring_battery` and the node harness.

## Feature flags

None. The wasm32 target gates wasm-bindgen via
`[target.'cfg(target_arch = "wasm32")'.dependencies]`; native builds are
dependency-clean. No cargo features alter semantics.

## Conformance tests

`tests/engine_battery.rs` (lifecycle vs native goldens),
`tests/ring_battery.rs` (E5.0 seqlock/lease/epoch laws),
`tests/archive_fixture.rs` (verifying-loader twins),
`tests/fieldlease_battery.rs` (E7.1-ii lease/staleness/claims), and
`node-harness/engine_harness.mjs` (the SAME exports exercised against
the actual wasm binary). Repro: `cd crates/fs-flyer-wasm && cargo test`.

## Opt-in reciprocal propeller wash

The active composed `system::FlyerFlightSystem` accepts
`new_with_slipstream_coupling(card, SlipstreamCoupling::Reciprocal)`.
`SlipstreamCoupling` also exposes `Prescribed` and `Disabled`; the existing
`new` and boolean `new_with_slipstream` constructors retain their prescribed
signal behavior. `slipstream_coupling()` reports the selected mode, and
`slipstream_enabled()` is true for either active connection.

Reciprocal mode constructs both rotors with
`RotorComponent::dynamic_inflow_with_wake` and the lifting surfaces with
`LiftingSurfaceConfig::enable_incident_power_port`. The same fixed body-frame
disk-to-strip matrix `A` used by the prescribed path supplies the columns of
`-A` to `SystemBuilder::power_map_members`. Each rotor returns its solved
midpoint induction, the wing receives `incident = A*v_i_mid`, and its strip
forces return `e = A^T*F_strip` to the native wake momentum equations. The two
rotors and wing therefore exchange opposite mapped power during the same
physical step. This mode uses no `SlipstreamJoiner` or diagnostic endpoint
induction as its power-coordinate velocity.

Initialization prepares each isolated wake through the rotor component with
zero receiver force. Input and output storage follow its actual `PortLayout`,
so the optional wake port is initialized explicitly without a slice-length
refusal. Native initialization errors propagate as `FlyerSystemError` instead
of silently replacing the wake by zero. A stationary shaft starts with
undeveloped wake. The bounded isolated preparation is an initial condition,
not a coupled wing/rotor or full-aircraft trim; the first system step resolves
the receiver reaction. The fixed spatial wash geometry and the native
normal-flow/section domains remain the model's scope.

Focused `system::tests` cases cover isolated initialization through both rotor
layouts, the prescribed and power-incident lifting-surface layouts, short
reciprocal airborne stepping with changed rotor loads and a closed ledger,
and deterministic replay of the sealed kernel checkpoint with external
control/wind cells held fixed. That replay exercises the physical component
states and power-map ports; it does not provide a full driver checkpoint.

## Low-speed separated flat-plate wing closure (`3gc12.11.20.10`)

`build_flyer_lifting_surface_for_coupling` configures `LiftingSurfaceComponent<FlyerSectionMux>`
with `LowSpeedClosure::SeparatedFlatPlate` (Rayleigh–Kirchhoff normal separated
pressure + Blasius double-sided laminar tangential skin friction, zero fitted
constants) and delegates `FlyerSectionMux::re_min` to the attached lifting-line
lower bound `Re_c >= 1.0e4` (Lissaman 1983, *Annu. Rev. Fluid Mech.* 15:223;
matching the SAND80-2114 airfoil pack). Forward flight states (`V >= ~0.3 m/s`
where every strip satisfies `Re_c >= 1.0e4`) remain bit-identical to
`LowSpeedClosure::Refuse`. Under dead-calm (`V_air = 0.0 m/s`) 1903 Kitty Hawk
rail launch, both `SlipstreamCoupling::Disabled` and `SlipstreamCoupling::Reciprocal`
accelerate down the 60-ft rail, settle on sand, and reach `Outcome::Stopped`
with `< 1e-9 J` energy ledger closure. The default one-way
`SlipstreamCoupling::Prescribed` constructor remains unchanged and refuses
dead-calm starts with `NegativeDissipation` when un-bonded signal wash performs
work on the stationary airframe without carrying reciprocal wake power.
