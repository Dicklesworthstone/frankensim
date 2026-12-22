# First Flight (`apps/wright-flyer`)

A browser page (TypeScript, three.js) that flies the 1903 Wright Flyer on
FrankenSim's convergence kernel. [`crates/fs-flyer-wasm`](../../crates/fs-flyer-wasm)
seals the aircraft into one `fs_system::System` and compiles it to WebAssembly; a
Worker steps it, and the page draws what the engine reports. The page computes no
physics of its own.

Live at `https://frankensim.org/wright-flyer/`, served the way the chronometer is
served at `/chronometer`. The page served there was built on 2026-11-27
(`/wright-flyer/build.json`), before ground effect and gusts reached the engine
(2026-11-29): what this file says of either holds for a local build only.

## Running it

```bash
cd apps/wright-flyer
npm run wasm        # builds crates/fs-flyer-wasm for wasm32 into src/wasm-pkg (not committed)
npm run dev         # Vite dev server
npm test            # the page's unit tests (node --test test/*.test.ts)
npm run lint        # tsc --noEmit
npm run build       # tsc --noEmit, then the production bundle in dist/
npm run test:kernel # the engine's unit tests, natively (cargo ltest --release --lib system::)
npm run test:e2e    # build, then the built page in a headless Chrome (e2e/page.mjs)
```

`npm run wasm` and `npm run test:kernel` use the documented local cargo aliases
(`lbuild`, `ltest`) with four jobs and `wasm-bindgen` 0.2.128, which
`crates/fs-flyer-wasm/Cargo.toml` pins. They build into `$CARGO_TARGET_DIR` when
it is set, else `$RCH_TARGET_BASE/rch_target_frankensim_flyer` (the build SSD),
else the temp directory.

The people are the kitchen lab's people (`apps/kitchen-web/src/three/models/people.ts`).
Their detailed bodies load from `staff/`: `vite.config.ts` serves those files from
`apps/kitchen-web/public/staff` to the dev server and ships them with every build, so
git holds one copy. Both apps' sources resolve `three` to this page's copy
(`vite.config.ts`, `tsconfig.json`).

`src/wasm-pkg` is a local build and is not in git. A package built from an older
engine has no `FlyerDynamicAircraft`; the Worker then posts a typed message that
names the stale package instead of showing anything else.

## Deploying it

The page is an assets-only Cloudflare Worker with two zone routes, exactly as
`apps/pocket-watch` is deployed:

```bash
cd apps/wright-flyer
npm run deploy:cf   # gate, wasm engine, kernel tests, web bundle under /wright-flyer/, gate, wrangler deploy
```

`deploy:cf` runs six steps and stops at the first that fails:

1. `node scripts/deploy-gate.mjs begin` records a digest of the kernel: every
   crate `crates/fs-flyer-wasm` reaches through path dependencies (its
   `Cargo.toml`, build script and `src/`), plus the flyer's `Cargo.lock`.
2. `npm run wasm` builds the engine from that kernel.
3. `npm run test:kernel` runs the engine's unit tests natively in release
   (`cargo ltest --release --lib system::`, twenty-seven tests plus one ignored today); its log is
   `wright-flyer-kernel-test.log` under `$BIG_SCRATCH` (or the temp directory).
   The crate's six other unit tests wrap the earlier JSON path's hello-kernel
   calls (all six pass since `frankensim-zjdcm`), and the page does not call that path.
   `page_launches_report_their_outcomes` is ignored by default: it flies
   twenty-four launches and prints where each ends. Run it by hand with
   `cargo ltest --release --lib page_launches_report -- --ignored --nocapture`.
4. `npm run build:cf` builds the bundle.
5. `node scripts/deploy-gate.mjs check` refuses if any kernel file changed
   between steps 1 and 4, naming the files, so an engine is never shipped from
   sources that moved under its build. Otherwise it writes
   `dist-cf/wright-flyer/build.json`: the kernel digest and per-crate digests,
   the wasm and entry bundle names with the wasm's SHA-256. The page serves it
   at `/wright-flyer/build.json`.
6. `npx wrangler deploy` uploads `dist-cf/`.

- `cloudflare/wrangler.jsonc`: Worker `frankensim-wright-flyer`, routes
  `frankensim.org/wright-flyer` and `frankensim.org/wright-flyer/*`, assets in
  `dist-cf/`.
- `npm run build:cf` builds with `--base /wright-flyer/` into
  `dist-cf/wright-flyer/` and copies `cloudflare/_headers` and
  `cloudflare/.assetsignore` beside it. The build does not empty its output
  directory, so a deploy never deletes a file; stale hashed assets can be removed
  by hand.
- `vercel.json` and `.vercel/` are the earlier hosting and are no longer used.

## What the page runs

- The engine is `FlyerDynamicAircraft`, the `wasm32` wrapper of
  `FlyerFlightSystem` in `crates/fs-flyer-wasm/src/system.rs`: three conformant
  `fs_ports::Component`s sealed into one `fs_system::System` (details in the
  crate's `CONTRACT.md`, section "Convergence 6-DOF surface").
- The page steps it at 1/30 s in a Worker (`src/kernel/engineWorker.ts`) and reads
  a 48-word snapshot each step (`src/kernel/protocol.ts` mirrors
  `FlyerFlightSystem::snapshot_into`). On the kernel's own runs a 1/30 s step lands
  within about 1% of a 1/120 s step over 14 s.
- One step with exact `PortTangent` and vortex-image ground effect costs about
  `2.0–3.1 ms` natively and `7.4–8.1 ms` in V8 (`aarch64-macos`, 2026-11-29),
  inside the `33.3 ms` 30 Hz frame budget on that host. The status chip still
  measures actual device pacing and says when a slower device falls behind real
  time (e.g. `Running at 0.80× real time on this device`).
- Before the first step the Flyer stands on its dolly and nothing moves. There is
  no scripted attract loop.
- Each flight ends with a console receipt, `stage: "flight-ended"`: the outcome,
  the time and place, and a digest of the bits of every snapshot the engine sent
  (`SnapshotDigest` in `src/kernel/engineClient.ts`). The same launch on the
  same engine gives the same digest on every device, which is how `e2e/page.mjs`
  compares two boots.

## Controls

The 1903 aircraft had two pilot controls and the page has two.

| Control | Keyboard | Touch pad |
|---|---|---|
| Canard (elevator): pull = nose up | `S` or `↓` pulls, `W` or `↑` pushes; it stays where the keys left it | right pad: drag down to pull; springs back on release |
| Wing warp (hip cradle): bank and turn | `A`/`D` or `←`/`→` | left pad: drag right for right wing down |
| Recentre both | `Space` | release |

A deflected gamepad stick sets both. The lever's full travel moves the canard
11.5° about its trim setting; the cradle's full travel is the dossier's 8.5° of
warp. Those two numbers are control mappings, not physics. The engine holds the
canard at the dossier's ±30° travel stop.

The pads take a mouse as well as a finger. The arrow keys and `Space` belong to
a focused slider, radio button or button for as long as it has the focus, so the
wind can be changed by keyboard mid-flight without moving the aircraft.

Other keys: `1` `2` `3` cameras (chase, pilot's eyes, ground), `P` pause, `R`
restart, `M` sound, `Esc` closes panels.

## Scenarios

`?launch=<scenario>&wind=<mph>&assist=0` shares a launch.

| Scenario | Engine card |
|---|---|
| 60 ft rail, 1903 (default) | `FlyerDynamicCard::kitty_hawk_dec17_1903`: 60 ft rail, cold sea-level air, full throttle |
| Derrick catapult, 1904 | `FlyerDynamicCard::huffman_1904_catapult`: the 1,400 lb derrick weight, a 30 m rail and a near-calm 2 m/s wind, on the conditions the registered `huffman_scenario` declares (summer air at 1.17 kg/m³, estimated) |
| Already flying | `FlyerDynamicCard::airborne_trim_cruise`: the design's trim point, 15 m up, at the trim airspeed in whatever wind the link gives |

The mean headwind blows along the rail; the page passes it to the engine and the
engine owns it. With a gust seed the engine adds its gusts, and every snapshot
carries the wind at the aircraft. The flag, sand, grass, smoke, far birds and sea
are drawn from that wind, and the airframe's creaks from its departure from the mean.
In calm air the flag hangs and the smoke rises straight.

## The assist

On by default. It is a pitch damper the engine applies to the canard command once
the rail has released (`PitchDamper::emergence_test`): the same gains the kernel's
own emergence tests use. They were tuned by hand for this model and are not a
historical pilot. Within 60° of level wings it holds a pitch reference 0.02 rad
above the launch pitch and damps the pitch rate; in a steeper bank only the rate
term acts. It is off while the sand or rail holds the aircraft and below the
lattice's flying speed, so the recorded launch lifts off at the same time and
airspeed with the damper on or off; once airborne, the damper stabilizes pitch
rather than letting the unassisted short-period mode pitch up and stall. The Lab
shows the deflection the engine applied, damper included, and the brass mark on
the canard pad shows the same.

## What the model says about 17 December 1903

With exact `fs-wing` vortex-image ground effect active (`FlyerDynamicCard::ground_effect = true`,
the default on all cards since `frankensim-rc-1109-root-3gc12.13.3.2`), the
sourced 17 December 1903 launch **lifts off the rail**. At rail-exit speed
(`15.0 m/s`, `h = 2.40 m`), mirror horseshoe images across the certified flat
sand plane add `+613.1 N` (`+18.9%`) over the free-air lattice (`3,857.5 N` vs
`3,244.4 N` against `3,336.2 N` of weight), without any scalar ground-effect
multiplier.

At a `1/30 s` step with the lever left at trim and the 27 mph steady headwind:

- **With ground effect (default):** the aircraft unloads the launch truck at
  `4.97 s` (`x ≈ 6.3 m`) and clears the rail release at `5.37 s` and
  `13.96 m/s` (`31 mph`) with `3,412.6 N` peak on-rail lift (`+76.4 N` above
  weight). Under the declared pitch damper (`assist = true`), it climbs airborne
  to `h = 5.14 m, x = 22.85 m` at `14.0 s` and remains airborne through `30.0 s`
  (`x = 55.0 m`, peak `9.5 m`). Hands-off (`assist = false`), it still lifts off
  at `5.37 s` and flies for `3.13 s` up to `12.08 m` (`40 ft`) before the
  unassisted pitch instability pitches up and the 27 mph headwind carries it
  back onto the sand at `14.12 s` (`x = -24.5 m`).
- **Free-air baseline (`ground_effect = false`):** reproduces the earlier
  shortfall — leaves the rail end at `10.80 s` and `14.97 m/s` (`34 mph`) with
  `3,160.4 N` peak lift (`-175.8 N` short) and settles on its skids at `x = 20.0 m`.
- **Seeded gusts (`fs-atmo` `StationaryOuPath`):** opt-in 120 Hz exact-discrete
  Ornstein-Uhlenbeck gusts (`FlyerGustSpec::kitty_hawk_dec17_estimated`,
  explicitly `Estimated`) are wired into `FlyerFlightSystem` and `FlyerDynamicAircraft`
  (`set_gusts` / `clear_gusts`), lift off across tested seeds (`1.37–7.00 s`),
  and replay bit-for-bit. The kernel test
  `sourced_december_17_launch_with_ground_effect_and_gusts_is_recorded` prints
  the free-air, ground-effect, and gusted comparison.
- In **Conditions**, leave the coastal gust seed empty for steady wind, or
  enter an unsigned 64-bit seed to apply the estimated coastal preset to
  the selected launch. The launch URL retains the seed (e.g. `?gust=19031217`).
  **Lab** shows the engine's effective north/east/down wind and its card's
  ground-effect setting. A gusted launch requires a WASM build with `set_gusts`.

The launches flown the way the page flies them when nothing is touched, the
assist off (`page_launches_report_their_outcomes`, with ground effect active).
"Flies" below is the longest stretch off the rail and off the sand with the lift
carrying the weight:

| Launch | Wind | Off the rail | Then |
|---|---|---|---|
| 60 ft rail, 1903 | 27 mph (as recorded) | 5.37 s, 31 mph | flies 3.13 s, 40 ft at the highest; pitches up and settles on the sand at 14.1 s, -80 ft from rail head |
| 60 ft rail, 1903 | calm | 4.74 s, 18 mph | never flies; on the sand at 9.15 s, 118 ft out |
| Derrick catapult, 1904 | 4.5 mph (as registered) | 2.10 s, 34 mph | flies 4.80 s, 47 ft at the highest; on the sand at 11.4 s, 242 ft out |
| Derrick catapult, 1904 | 16 mph | 1.43 s, 34 mph | flies 0.77 s, 10 ft at the highest; on the sand at 6.00 s, 95 ft out |
| Already flying | calm | at once | flies 4.37 s, 86 ft at the highest; on the sand at 9.78 s, 232 ft out |

With the assist on, all rail launches end the same way up to rail release; once
off it the damper holds the nose and every flying launch stays airborne through
the test's `30 s` horizon (`23/24` launches in `page_launches_report_their_outcomes`
close with zero refusals; only the unassisted 40 mph gale catapult at `17.9 m/s`,
above the page's 35 mph wind slider cap, still hits a coupled-step
non-convergence at `t = 4.01 s`).

In a browser the calm 1903 launch does not finish: with the assist on, the engine
package of 2026-12-03 stops at 4.67 s with a coupled-step non-convergence, and the
page says so (`frankensim-rc-1109-root-3gc12.29.49`).

## The page

Every number on the page is Estimated, and the result card, the Lab and About say
so. When the engine's card reports where its wing sections begin to stall
(`stall_start_rad`), the page warns while the aircraft flies past that angle and the
result repeats it.

The invitation names the launch and says what the model's numbers give for it.
The bar holds five readouts with their units, the state of the flight, and the
toolbar: three cameras, the assist, pause, restart, sound, and Lab, Conditions
and About. On a phone the last four fold into a menu, and the cameras, pause and
restart show icons whose names stay for assistive technology. The two controls
sit at the lower corners; the brass mark on each is the deflection the engine
applied. When the flight is over the camera settles into a slow look round the
machine where it stopped, and the card shows the distance, the highest point and
the air time, then what the engine's facts say about the flight.

- The pilot camera is Wilbur's own eyes: the head joint of his body's rig, with
  the head not drawn from inside. Clicking the view locks the pointer and turns
  the head.
- `prefers-reduced-motion` keeps the camera still and takes away the release's
  kick and the flash.
- The aircraft is laid out as the 1903 machine was: the pilot left of the
  centreline, the engine to his right, the elevator lever in his left hand, and
  no bracing wire across the front of the centre bay, which is his window.

## Testing the page end to end

`npm run test:e2e` builds the page and runs `e2e/page.mjs`: the built page in a
real headless Chrome, driven through its own controls. Every step logs one JSON
line; screenshots and the console of every boot go to a directory under the temp
directory; the last line is the verdict. Exit 0 passes, 3 a check failed, 4 the
falsifier failed, 5 the setup was refused.

| Row | What it proves |
|---|---|
| `welcome` | the page opens on its invitation with the button focused, the engine not started, the readouts waiting with their units |
| `recorded` | the recorded launch lifts off under ground effect, touches down on the sand with its air time after leaving the rail, and emits a receipt of every snapshot |
| `determinism` | two fresh boots of one launch give the same receipt; another wind or a seeded coastal gust (`?gust=19031217`) gives another |
| `restart` | a restart from the pilot's seat rewinds the clock, the page keeps drawing, and the flight repeats to the same receipt |
| `conditions` | the catapult launch chosen on the panel is built, named and flown |
| `keyboard` | `S` pulls, the lever stays, `Space` recentres, and a focused slider keeps its arrows |
| `mobile` | by touch, upright and on its side: a bar that leaves the view to the scene, a named menu, Conditions in reach |
| `instruments` | About names nothing the page lacks, and every control its table names is on the page |

One row: `node e2e/page.mjs --row=recorded`. The falsifier alone:
`npm run test:e2e:falsifier`.

## Origin of each part

The classes match the other demos:

- **core solve**: a FrankenSim crate advances or composes the part.
- **component model**: an `fs_ports` `Component` in `crates/fs-flyer-wasm` advances
  the state inside `fs_system::System`, calling the listed crates for leaf physics.
- **scripted**: fixed constants or formulas set it.
- **display only**: it takes no part in the dynamics.

| Part | Origin | Where | FrankenSim crates |
|---|---|---|---|
| Coupled stepping, energy ledger | **core solve** | `FlyerFlightSystem::step` | `fs-system`, `fs-ports` |
| Six-degree-of-freedom airframe | **core solve** | `fs_mbd::component::RigidBody` | `fs-mbd` |
| Wing, canard, and twin vertical rudder lift, pitch/roll/yaw moments, profile drag, and 3-D induced drag | **core solve** directly through `fs_wing::component::LiftingSurfaceComponent<FlyerSectionMux>` (`ThinAirfoilSection`, per-panel Kutta–Joukowski `v_tot × seg`, zero hard-coded `-42.0` induced-drag yaw term); aeroelastic wing warp (`ReducedAeroelasticWarp`) enters as per-strip control channels (`warp_0..warp_15`), twin vertical rudders are `SurfaceId::Vertical` panels (`rudder_z_center_m` and `rudder_half_spacing_m` declared Estimated on `FlyerDynamicCard`) | `system.rs`, `build_flyer_lifting_surface` | `fs-wing` (nonlinear Weissinger lattice), `fs-flyer` |
| Twin counter-rotating propellers, dynamic inflow wake, shared chain shaft, engine drive | **core solve**: two `fs_airscrew::component::RotorComponent<Rotor>` instances (Carpenter–Fridovich `DynamicInflow`) bonded to a shared `fs_system::elements::Mass` rotational inertia through lossless `TwinRotorMountCoupler`, driven by sourced `ShaftDrive` torque boundary | `system.rs`, `FlyerFlightSystem::new` | `fs-airscrew`, `fs-system`, `fs-flyer` |
| One-way propeller slipstream on wing strips | **core solve** signal coupling: `SlipstreamJoiner` reads `[v_i_left, v_i_right]` from the two rotors' `loads` ports and maps axial wash onto `surfaces.incident` via `SystemBuilder::signal_map` (`DiskAxes::wash_factors`; `+28.0 N` lift at `15.0 m/s`, `+37.3 N` at `12.07 m/s`, `-0.10 s` Dec-17 liftoff; one-way — wing downwash back onto rotor disks is not fed back in the composed graph) | `system.rs`, `build_slipstream_signal_map` | `fs-system`, `fs-wing`, `fs-airscrew`, `fs-flyer` |
| Airframe parasite drag | **component model**: passive quadratic drag from `OpenLoopDesign::ledger` (`CdA_eff` at `drag_z_m`), strictly dissipative into `atmosphere_ambient` | `system.rs`, `AirframeParasiteDrag` | `fs-ports`, `fs-flyer` |
| Launch rail and sand contact | **component model**: unilateral springs, damping and regularized Coulomb friction that exert force; first touch and the rail's end are events that cut the step | `FlyerRailSkidContactComponent::propose` | `fs-ports` |
| Ground effect (mirror horseshoe vortex images across flat world sand `z = 0`) | **core solve** through `fs_wing::component::WorldGroundPlane` + `GroundPlane::image_horseshoe_velocity` (exact mirror images re-posed dynamically in both downwash and panel midpoint velocity, capturing both lift gain `+509.8 N` and induced-drag reduction `-27.8 N` at `15.0 m/s, h = 2.40 m`; C¹ clearance floor `0.60 m` blended over `[0.40, 0.80] m` protects skid-landing canard clearance without altering rail or flight poses) | `fs-wing/src/component.rs`, `fs-wing/src/images.rs` | `fs-wing` |
| Stopped rotor (`Omega = 0`) in nonzero forward axial flow | **core solve** exact axial-only blade-element momentum limit (`phi = pi/2`, axial drag + windmilling start-up torque; closed in `frankensim-rc-1109-root-3gc12.11.20.11`, commits `aca4aeecae`/`a1eeaf9504`/`0e5af16f98`) | `fs-airscrew/src/dynamic_inflow.rs`, `system.rs` | `fs-airscrew` |
| Zero-airspeed calm-wind launch (`V_air = 0`) and high-induction wake reversal near rest (`a > 0.4`) | **refused honestly** (legacy 7-smoothstep `eval_low_speed` closure removed from active `FlyerFlightSystem` and retained solely in `legacy.rs` as the same-binary regression oracle; calm-wind gap tracked in `frankensim-rc-1109-root-3gc12.11.20.10`) | `system.rs` (`legacy.rs` oracle only) | `fs-wing`, `fs-airscrew` |
| Air density and dynamic viscosity | **core solve** thermodynamic state via `fs_material::gas::GasState::try_new_moist_air(ambient_temp_k, ambient_pressure_pa, relative_humidity)` (Dec-17 `274.3 K`, `101,900 Pa`, `RH = 0.0` per `data/wright-flyer/air-state-v1.json` → `1.2942 kg/m³`, `1.721e-5 Pa·s`; Huffman `294.0 K`, `98,376 Pa`, `RH = 0.0` → `1.1657 kg/m³`) | `system.rs`, `FlyerDynamicCard::air_state` | `fs-material` |
| Inertia tensor, rail and sand stiffness, damping and friction, propeller inertia | declared in `FlyerDynamicCard` | `system.rs` | — |
| Mean wind and opt-in seeded gusts | Mean wind declared in `FlyerControls::wind_world_mps`; opt-in gusts **core solve** via 120 Hz exact-discrete Ornstein-Uhlenbeck (`fs_atmo::ou::StationaryOuPath`, `FlyerGustSpec::kitty_hawk_dec17_estimated` declared Estimated) | `system.rs`, `FlyerDynamicAircraft::set_gusts` | `fs-atmo` |
| Assist | **scripted**: a pitch damper with hand-tuned gains | `PitchDamper` | — |
| Air density with altitude, two-way wing-to-disk downwash feedback, zero-airspeed bluff drag, high-induction vortex-ring wake (`a > 0.4`), engine compression/clutch braking torque, added mass, structural impact, wingtip or canard strike | not modelled (`V_air = 0` and `a > 0.4` wake reversal return typed refusals) | — | — |
| Readouts, Lab panel, flight card | **display only**: every number is a snapshot field or a fact read off snapshots | `src/hud.ts`, `src/kernel/engineClient.ts` | — |
| Diorama, airframe, sound, cameras | **display only**. The flag, sand, grass, smoke, far birds and sea take the engine's wind at the aircraft; how far each one moves in it is an illustration. The two propellers share the engine's one shaft speed, so they sound one tone with no beat | `src/flyerScene.ts`, `src/dressing3d.ts`, `src/audio.ts` | — |
| The five men | **display only**. The kitchen lab's people system: skinned bodies with two-bone IK, drawn procedurally until each cohort's detailed body has loaded, dressed for 1903 in `src/people.ts`. Orville's stride places his feet by `src/gait.ts`; where he goes and when he lets go come from `src/dressing.ts`; the pilot's hands follow the canard deflection and the warp the engine applied | `src/people.ts`, `src/gait.ts` | `apps/kitchen-web/src/three/models/people.ts` |

## Not modelled, and what the page does about it

- **Low-speed / wake-reversal domains.** With the legacy 7-smoothstep
  `eval_low_speed` closure moved to `legacy.rs` (bead `3gc12.11.20.9`), starting
  at `V_air = 0` (dead-calm rail, tracked in `3gc12.11.20.10`) or entering high-induction
  wake reversal near rest (`a > 0.4`, `dynamic-inflow-wake-domain`) returns an honest
  typed refusal instead of falling back to fitted drag constants. Ground-effect
  induced-drag reduction IS now computed directly from per-panel Kutta–Joukowski
  velocities with mirror vortex images (`-27.8 N` at `15.0 m/s, h = 2.40 m`).
- **Structural impact.** An arrival on the canard or a wingtip is not caught; the
  skids' contact is the only ground contact. A touchdown faster than 2 m/s of sink
  is reported as a hard arrival, with its sink rate and this limit. The 2 m/s is a
  wording threshold (a 20 cm free fall), not a law.
- **Flight is a criterion the page states.** A run counts as flown when, off the
  rail and off the sand, the lift once carried the weight. The card shows both
  numbers.
- **Range.** The engine has none; the page ends a run that leaves the ground the
  diorama covers (`OUT_OF_SITE_M`) and says so.
- **Engine-off flight.** Both spinning coast-down (`Omega > 0`) and stopped-rotor
  forward flow (`Omega = 0`, closed in `3gc12.11.20.11`) run directly on
  `RotorComponent` (axial drag + windmilling start-up torque; unpowered engine
  compression/clutch braking is omitted, and near-rest deceleration stops at the
  honest `a > 0.4` wake-domain boundary around `0.12 m/s`). The page holds full throttle.
- **The sand has no static friction.** The regularized friction creeps: a parked
  aircraft drifts downwind at a few centimetres per second.
- **Engine speed.** The drive card's flat torque curve lets the engine rise to
  about 1,430 rpm as airspeed builds, against the record's 1,025.

## Retired modules

The modules below are no longer imported by `src/main.ts`. They served the earlier
3-DOF page (`fs_flyer::simloop::SimLoop`), its JSON envelope, its field
instruments and its menu. Their tests still run. They await the owner's approval
to delete.

`src/sim/` (10 files), `src/transport/leasedRing.ts`, `pool.ts`, `schedule.ts`,
`seqlock.ts`, `src/menu.ts`, `journey.ts`, `lessons.ts`, `challenges.ts`,
`landingScore.ts`, `missions/flights.ts`, `instruments.ts`, `eigenView.ts`,
`lateralView.ts`, `porpoisesView.ts`, `sweeps.ts`, `tracers.ts`, `fieldViz.ts`,
`forceOverlay.ts`, `evidenceBadges.ts`, `applicability.ts`, `scorecardBridge.ts`,
`gauges.ts`, `hudDials.ts`, `photoMode.ts`, `renderer.ts`, `capability.ts`,
`bench/`, and `e2e/run.mjs`, `bench.mjs`, `photoExport.mjs`, `boot.mjs`, which bind
that page's console stages.

The earlier page's built figures, `src/figure.ts` and `src/figure3d.ts`, joined them when
the kitchen lab's people replaced them.
