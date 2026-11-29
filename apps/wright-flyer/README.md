# First Flight (`apps/wright-flyer`)

A browser page (TypeScript, three.js) that flies the 1903 Wright Flyer on
FrankenSim's convergence kernel. [`crates/fs-flyer-wasm`](../../crates/fs-flyer-wasm)
seals the aircraft into one `fs_system::System` and compiles it to WebAssembly; a
Worker steps it, and the page draws what the engine reports. The page computes no
physics of its own.

Live at `https://frankensim.org/wright-flyer/`, served the way the chronometer is
served at `/chronometer`.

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
   (`cargo ltest --release --lib system::`, fourteen tests today); its log is
   `wright-flyer-kernel-test.log` under `$BIG_SCRATCH` (or the temp directory).
   The crate's six other unit tests wrap the earlier JSON path's hello-kernel
   calls and are not part of the gate: two of them fail on `main`
   (`hello_digest_is_stable_and_input_sensitive` and
   `refusals_are_typed_ranked_and_cap_exact`; bead `frankensim-zjdcm` has the
   numbers), and the page does not call that path.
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
- One step costs about 10 ms natively and about 35 ms in V8 while the lattice
runs, so the engine is slower than real time on most devices. The status chip
says so when it is: `Running at 0.80× real time on this device`.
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

The headwind is steady and blows along the rail; the page passes it to the engine
and the engine owns it.

## The assist

On by default. It is a pitch damper the engine applies to the canard command once
the rail has released (`PitchDamper::emergence_test`): the same gains the kernel's
own emergence tests use. They were tuned by hand for this model and are not a
historical pilot. Within 60° of level wings it holds a pitch reference 0.02 rad
above the launch pitch and damps the pitch rate; in a steeper bank only the rate
term acts. It is off while the sand holds the aircraft and below the lattice's
flying speed, and it does not fly the launch: with the lever left alone the
recorded launch ends the same way with the damper on or off. The Lab shows the
deflection the engine applied, damper included, and the brass mark on the canard
pad shows the same.

## What the model says about 17 December 1903

On the engine's own numbers the sourced launch does not fly. At a 1/30 s step
with the lever left at its trim, it leaves the end of the 60 ft rail at 10.7 s
and 15.0 m/s (34 mph) through the air with 3,176 N of lift against its 3,336 N of
weight (160 N short), drops its nose as the launch truck runs off the rail, and
comes to rest on its skids at 12.5 s, 20 m (66 ft) from the rail head. The kernel
test `sourced_december_17_launch_under_the_declared_damper_is_recorded` prints
these numbers. The page reports the same facts from its own run.

The other launches, flown the way the page flies them when nothing is touched,
the assist off (`page_launches_report_their_outcomes`). "Flies" below is the
longest stretch off the rail and off the sand with the lift carrying the weight:

| Launch | Wind | Off the rail | Then |
|---|---|---|---|
| 60 ft rail, 1903 | 27 mph (as recorded) | 10.7 s, 34 mph | never flies; on the sand at 12.5 s, 66 ft out |
| 60 ft rail, 1903 | calm | 4.5 s, 19 mph | never flies; on the sand at 8.9 s, 115 ft out |
| Derrick catapult, 1904 | 4.5 mph (as registered) | 3.1 s, 36 mph | flies 3.6 s, 46 ft at the highest; on the sand at 10.8 s, 222 ft out |
| Derrick catapult, 1904 | 16 mph | 1.6 s, 37 mph | flies 2.4 s, 37 ft at the highest; on the sand at 10.0 s, 97 ft out |
| Already flying | calm | at once | flies 5.4 s, 86 ft at the highest; on the sand at 10.7 s, 284 ft out |

With the assist on the two rail launches end the same way up to the rail; once
off it the damper holds the nose, and a launch that got away skimmed on for the
test's 30 s. A headwind past about 38 mph lifts the Flyer off at once and can
take the coupled step past where it closes (a contact contract violation on the
sand, or a non-convergence); the page then reports the engine stopping. The wind
slider stops at 35 mph.

The first candidate for the difference from the record is ground effect, which
this model does not have: the real aircraft was 2.4 m over the sand under a
40 ft span. A steady wind instead of the morning's gusts is the second. Neither is
modelled here; both are open work under bead
`frankensim-rc-1109-root-3gc12.13.3`.

What the page offers instead of a reconstruction: fly the sourced launch and read
the measured shortfall, then change the wind or the launch under Conditions.

## The page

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
| `recorded` | the recorded launch ends in "No launch" with the measured shortfall, and a receipt of every snapshot |
| `determinism` | two fresh boots of one launch give the same receipt; another wind gives another |
| `restart` | a restart from the pilot's seat rewinds the clock, the page keeps drawing, and the flight repeats to the same receipt |
| `conditions` | the catapult launch chosen on the panel is built, named and flown |
| `keyboard` | `S` pulls, the lever stays, `Space` recentres, and a focused slider keeps its arrows |
| `mobile` | by touch, upright and on its side: a bar that leaves the view to the scene, a named menu, Conditions in reach |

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
| Wing and canard lift, pitch moment, profile and induced drag | **core solve** through `GearedPropulsion::new_spatial` + `LiftingSurfaces` | `FlyerAeroPropulsionComponent::propose` | `fs-wing` (nonlinear Weissinger lattice), `fs-flyer` |
| Propeller thrust and load torque, engine drive | **core solve**: 3-D blade-element momentum and the shaft drive | same | `fs-airscrew`, `fs-flyer` |
| Launch rail and sand contact | **component model**: unilateral springs, damping and regularized Coulomb friction that exert force; first touch and the rail's end are events that cut the step | `FlyerRailSkidContactComponent::propose` | `fs-ports` |
| Side force, roll from wing warp, roll damping, weathercock yaw, yaw damping and linked twin-rudder yaw | **core solve** through `GearedPropulsion::new_spatial` + `LiftingSurfaces`: aeroelastic wing warp (`ReducedAeroelasticWarp`) enters wing `StripSpec::twist_rad`, twin vertical rudders are `SurfaceId::Vertical` panels (`rudder_z_center_m` and `rudder_half_spacing_m` declared Estimated on `FlyerDynamicCard`), and parasite sideforce comes from the drag ledger. One declared differential induced-drag yaw field (`induced_yaw_nm_per_rad_at_ref_q = -42.0` from `fs_flyer::lateral`) remains where CG-lumped `InducedDragGroup` does not resolve left/right induced-drag asymmetry | `system.rs`, `eval_weissinger` | `fs-wing`, `fs-flyer` |
| Loads below about 2.4 m/s or past 31° angle of attack, or with the propellers below 11 rad/s | **scripted**: a fixed low-speed closure with no canard or warp term (rotational damping `[45, 22, 55]` declared on `FlyerDynamicCard::low_speed_rot_damping_m4`) | `system.rs`, `eval_low_speed` | — |
| Air density, inertia tensor, rail and sand stiffness, damping and friction, propeller inertia | declared in `FlyerDynamicCard` | `system.rs` | — |
| Wind | declared, steady, along the rail | `FlyerControls::wind_world_mps` | — |
| Assist | **scripted**: a pitch damper with hand-tuned gains | `PitchDamper` | — |
| Air density with altitude, gusts | not modelled | — | — |
| Ground effect, added mass, structural impact, wingtip or canard strike | not modelled | — | — |
| Readouts, Lab panel, flight card | **display only**: every number is a snapshot field or a fact read off snapshots | `src/hud.ts`, `src/kernel/engineClient.ts` | — |
| Diorama, airframe, sound, cameras | **display only**. The wind-made-visible systems are driven at a fixed 10.7 m/s; the engine's wind is not given to them | `src/flyerScene.ts`, `src/dressing3d.ts`, `src/audio.ts` | — |
| The five men | **display only**. The kitchen lab's people system: skinned bodies with two-bone IK, drawn procedurally until each cohort's detailed body has loaded, dressed for 1903 in `src/people.ts`. Orville's stride places his feet by `src/gait.ts`; where he goes and when he lets go come from `src/dressing.ts`; the pilot's hands follow the canard deflection and the warp the engine applied | `src/people.ts`, `src/gait.ts` | `apps/kitchen-web/src/three/models/people.ts` |

## Not modelled, and what the page does about it

- **Ground effect and gusts.** Stated on the flight card after a no-launch.
- **Structural impact.** An arrival on the canard or a wingtip is not caught; the
  skids' contact is the only ground contact. A touchdown faster than 2 m/s of sink
  is reported as a hard arrival, with its sink rate and this limit. The 2 m/s is a
  wording threshold (a 20 cm free fall), not a law.
- **Flight is a criterion the page states.** A run counts as flown when, off the
  rail and off the sand, the lift once carried the weight. The card shows both
  numbers.
- **Range.** The engine has none; the page ends a run that leaves the ground the
  diorama covers (`OUT_OF_SITE_M`) and says so.
- **Engine-off flight.** Below about 11 rad/s of propeller speed the fixed closure
  replaces the lattice and carries no canard term. The page holds full throttle.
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
