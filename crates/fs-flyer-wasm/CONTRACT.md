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
  energy-momentum midpoint rigid body under world NED gravity, with physically
  consistent principal inertias (`Ixx ≈ 802.8`, `Iyy = 392.0`, `Izz = 1040.0`
  kg·m², satisfying the 3-D triangle inequality rejected by the legacy `4 * Ixx`
  reduced lateral constant). Roll, pitch, and yaw dynamics evolve directly on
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
  `rudder_linked`) are solved by the lattice and parasite ledger. Two
  twin-rudder layout parameters absent from primary sources (`rudder_z_center_m`
  and `rudder_half_spacing_m`), one differential induced-drag yaw bundle not
  resolved by CG-lumped `InducedDragGroup`
  (`induced_yaw_nm_per_rad_at_ref_q = -42.0` from `fs_flyer::lateral`), and the
  low-speed / post-stall rotational damping triple (`low_speed_rot_damping_m4 =
  [45.0, 22.0, 55.0]`) are explicitly declared as estimated fields on
  `FlyerDynamicCard`. A steady 3-D NED wind enters on `wind_inflow`;
  twin-propeller shaft kinetic energy is `0.5 * I_rot * omega_prop^2`. Wake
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
    exact `d(ratios)/d(stream)` of the 44-panel linear chord-row split and
    trailing-leg wake-direction gradients), verified against central finite
    differences to `<= 5e-4` across all 6 coupled unknowns and exact adjoint
    consistency (`64 * f64::EPSILON`) via `check_port_tangent`.
- **Events cut the step** (`Proposal::Shorten`), so a support changes between
  steps and never under a Newton iteration: a loaded truck pad about to run off
  the rail's end ends the step inside `RAIL_END_BAND_M` of it and leaves with
  the next step, its start-of-step elastic energy booked as heat in the dolly; a
  skid point's first touch ends the step just above the sand
  (`SKID_TOUCH_BAND_M`). A truck pad past the rail's end has no support.
- **Step retries.** A step the kernel cannot close at the asked length is retried
  at half, quarter and eighth length (`STEP_RETRIES`): the same model and the
  same tolerances on a shorter step. The report carries the length taken, and a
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
- **Page surface** (`wasm32`): `FlyerDynamicAircraft::new(scenario, headwind_mps)`
  with `FlyerScenario::{KittyHawkDec17, Huffman1904Catapult, AirborneTrim}`. The
  aircraft is the scenario's card in that steady headwind, which is its own
  before the first step (a headwind blows along `-x`), so the first snapshot
  already carries it; `AirborneTrim` starts at the trim airspeed in whatever
  wind it is given. `Huffman1904Catapult` is the registered `huffman_scenario`'s
  conditions: a 30 m rail, a near-calm 2 m/s wind and summer air at 1.17 kg/m^3
  (294 K), each a declared choice where no source publishes it.
  `set_controls(canard_offset_rad, warp_cmd_rad, throttle, wind)`, the canard as
  an offset from the trim deflection and held at the dossier's +/-30 deg stop
  (`CANARD_STOP_RAD`); `set_wind`; both refuse a non-finite wind or one faster
  than `MAX_WIND_MPS` (40 m/s); `set_assist`; `advance(dt_s, steps)`, which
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
  flights**. On its own numbers the sourced launch (60 ft rail, 27 mph headwind,
  `rho = 1.294`) does not lift off: under the declared damper it leaves the rail's
  end at 10.7 s and about 15.0 m/s with 3,176 N of lift against its 3,336 N of
  weight, about 160 N short on a 1/30 s step (157 N on 1/40 s), drops its nose as
  the launch truck runs off the rail and comes to rest on its skids at 12.5 s,
  20 m (66 ft) from the rail head, the damper on or off.
  `sourced_december_17_launch_under_the_declared_damper_is_recorded` prints
  these numbers. Ground effect is not modelled and is the first candidate for
  the difference; a steady wind instead of the morning's gusts is the second.
- Where each launch ends with the lever left alone, on a 1/30 s step, is printed
  by `page_launches_report_their_outcomes` (run by hand: `--ignored
  --nocapture`). Past about 17 m/s of headwind the coupled step can refuse once
  the aircraft is on the sand (a contact contract violation or a
  non-convergence); the model makes no claim there.
- Side force, roll from warp and every yaw term are fixed formulas (see
  `aero_propulsion` above) and are `Estimated`.
- The fixed low-speed closure carries no canard or warp term, and the blend into
  it is switched by airspeed, angle of attack and propeller speed: below about
  2.4 m/s, past about 31 deg of angle of attack, or with the propellers below
  about 11 rad/s, control authority and lateral loads vanish and lift depends on
  engine state. An engine-off glide is outside the model.
- The regularized sand friction (0.05 m/s slip scale) has no static regime: a
  parked aircraft creeps downwind at a few centimetres per second.
- One kernel step costs about 10 ms natively and about 35 ms in V8 while the
  lattice runs (one machine, 2026-11-26; `examples/kernel_step_cost.rs` prints
  it). The page runs slower than real time on most devices and says so.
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
