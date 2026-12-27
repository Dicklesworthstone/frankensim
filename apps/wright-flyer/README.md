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
  `2.0–3.1 ms` natively and `3.69–4.07 ms` CPU in V8 (`aarch64-macos`, 2026-12-26),
  well inside the `33.3 ms` 30 Hz frame budget on that host. The status chip still
  measures actual device pacing and says when a slower device falls behind real
  time (e.g. `Running at 0.80× real time on this device`).
- **Two WebAssembly builds (SIMD128 + plain fallback):** `npm run wasm` builds
  both `src/wasm-pkg/fs_flyer_wasm_bg.wasm` (scalar fallback, `2,239 KiB`) and
  `src/wasm-pkg/fs_flyer_wasm_simd_bg.wasm` (`-C target-feature=+simd128`,
  `2,209 KiB`, `802 kB` gzip) from the same `crates/fs-flyer-wasm` source with
  byte-identical `wasm-bindgen` glue. All three workers (`engineWorker.ts`,
  `airWorker.ts`, `designWorker.ts`) probe host SIMD128 via
  `WebAssembly.validate` (`src/kernel/wasmVariant.ts`), load SIMD automatically
  when supported, and fall back to the plain scalar binary on hosts without SIMD
  or when `?wasm=plain` is passed. Both builds fly the 1903 launch to the exact
  same bit-for-bit flight digest (`609dc6e5c6d75413` over 90 steps in Node;
  `10e65396e8e68979` over 389 snapshots in Chrome).
- **Threads / SharedArrayBuffer decision:** Not added. Because single-thread
  SIMD128 already steps at `3.69–3.87 ms/step` CPU (~9× faster than the `33.3 ms`
  frame budget) and keeps up in real time even under 4× mobile CPU throttling,
  multi-threaded WASM workers would add complexity without solving a bottleneck.
  `cloudflare/_headers` still sets `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: require-corp` on `/wright-flyer` and
  `/wright-flyer/*` (matching `vite.config.ts`) so cross-origin isolation is
  present on the live host.
- **Renderer decision (WebGL2 kept over WebGPU):** The page keeps Three.js
  WebGL2. Every air visualization in `frankensim-rc-1109-root-3gc12.29.51`
  (forces, streamlines, smoke, vortex lines, wind arrows, probe) already runs at
  16.3–17.0 ms/frame (60 fps) in WebGL2 with field evaluation offloaded to
  `airWorker.ts`; moving to WebGPU is unnecessary and would drop compatibility on
  ordinary mobile/Safari browsers.
- **Museum wing scan (`flyer-smithsonian.glb`, 630 kB Draco glTF):** Measured at
  `1.06–1.44 s` total load (< 2 s) with zero FPS impact on desktop, so it is
  enabled by default on desktop for the 1903 Flyer (`?hero=0` disables it) and
  offered as a live setting under **Conditions** ("Museum wing scan"). On compact
  touch devices it defaults off to avoid multi-second Draco decode startup stalls
  and remains one toggle away (or `?hero=1`).
- **Measured before / after (2026-12-26, Apple M5 Ultra `arm64/darwin`, headless
  Chrome via `puppeteer-core`, shared host load avg `170–319`, silent console `0`
  errors/warnings, identical 389-snapshot digest `10e65396e8e68979` across all runs):**

| Profile | Build & presentation | Load [ms] | Engine ready [ms] | Flight step wall [ms] | Render p50 / p95 [ms] | Rendered frames |
|---|---|---:|---:|---:|---:|---:|
| Desktop 1400×1000 (before) | Plain WASM, procedural wings | 3,214 / 1,176 | 2,469 | 34.70 | 16.67 / 16.67 | 839 |
| Desktop 1400×1000 (after, default) | SIMD128 WASM, museum wings ON (1.1 s) | 959 | 912 | 35.70 (3.87 CPU) | 16.67 / 49.99 | 705 |
| Desktop 1400×1000 (after, `?wasm=plain`) | Plain fallback, museum wings ON (1.1 s) | 945 | 2,252 | 35.32 (4.06 CPU) | 16.67 / 16.67 | 806 |
| Desktop 1400×1000 (after, `?hero=0`) | SIMD128 WASM, museum wings OFF | 926 | 1,657 | 35.33 | 16.67 / 16.67 | 814 |
| Mobile 390×844 touch + 4× CPU (before) | Plain WASM, 256 terrain, 2048 shadow, DPR 2, full post | 3,731 | 4,982 | 34.58 | 83.33 / 166.66 | 116 |
| Mobile 390×844 touch + 4× CPU (after) | SIMD128 WASM, 128 terrain, direct WebGL tier 2, DPR 1 | 3,400 | 2,532 | 35.29 | 66.66 / 83.34 | 262 |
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

`?launch=<scenario>&wind=<mph>&assist=0` shares a launch. What else is set under **Conditions** can stand in the
address too:

| In the address | What it sets |
|---|---|
| `launch=kittyHawkDec17`, `huffman1904Catapult` or `airborneTrim` | the launch, in the order of the table below |
| `wind=0` to `35` | the headwind in mph |
| `assist=0` | the assist off |
| `gust=<number>` | gusts from that seed |
| `throttle=0` to `100` | the throttle in percent |
| `aircraft=1905`, `stabilizer=1` | the machine of 1905; a modern stabilizer |
| `cg=-20` to `12`, `elevator=2.5` to `8`, `droop=-50` to `50`, `power=9` to `24`, `warp=0` to `14.5` | the five sliders: cm forward, m², cm that the tips hang down, hp, degrees |
| `wash=prescribed` or `disabled` | the propellers' wash on the wings in one direction only, or none; both directions is the default |
| `canardMech=1` | the overbalanced elevator on its hinge, with the stretch and friction of its cable |
| `blWind=1` | less wind near the sand, with turbulence |
| `strikes=1` | the sand's push on wing tips, canard and propellers |
| `realEng=1` | the 1903 engine's torque curve and the losses of the chains |
| `addedMass=1` | the air that moves with the aircraft |
| `hero=0` or `1` | the 1903 wings drawn from the parts list, or from the museum's scan; without it a desktop shows the scan and a phone does not |
| `wasm=plain` or `simd` | which build of the engine runs |

A value that no control has is passed over.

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
the rail has released (`PitchDamper::emergence_test`). Its gains were tuned by hand
for this model and are not a historical pilot. Within 60° of level wings it holds
the pitch of level flight and damps the pitch rate; in a steeper bank only the rate
term acts. It is off while the sand or rail holds the aircraft and below the
lattice's flying speed, so it cannot raise the nose for the launch: left alone, the
machine runs off the end of the 1903 rail with the assist on or off. Once it is in the
air the assist keeps the nose from running away. The bank is left to the visitor, and
a hands-off flight ends with a wing in the sand after about 45 s. The Lab shows the deflection
the engine applied, damper included, and the brass mark on the canard pad shows the
same.

## The aircraft

**Conditions** offers the brothers' two machines and five things to change about each. The engine takes
them as six numbers (`FlyerDynamicAircraft::with_design`), says in which limits (`flyer_design_ranges`),
and refuses an aircraft it cannot hold in level flight, with the reason. The panel shows that reason.

| Slider | 1903 | 1905 | What it changes in the engine |
|---|---|---|---|
| Centre of gravity | — | — | the weight, along the wing chord; every part is measured from it |
| Elevator area | 4.47 m² | 7.71 m² | span and chord of the two planes alike, about their quarter chord |
| Wing tips | 25.4 cm down | level | the vortex lattice hangs with them |
| Engine | 12 hp | 21 hp | the drive's torque. The weight of a larger engine is not counted |
| Wing warping | 8.5° | 8.5° | the stop of the warping, and the rudder that turns with it |

Beside the sliders the page says how the nose behaves with nobody at the lever. A second Worker
(`src/kernel/designWorker.ts`) asks the engine, which linearizes its own flight at level trim
(`flyer_pitch_stability`): the static margin and the fastest-growing motion.

**The 1905 machine** is the Flyer III as it flew that October. Its shape, weight and inertia are those of
Deters, Broughton and Selig (AIAA 2004-0211), with a pilot of 145 lb; its engine and propellers are those of
wright-brothers.org.
Three things about it are not the brothers' own: its rudder had a handle by then and turns with the warping
here, and how high the weight sat and the shape of the propeller blades are not on record, so those of
1903 stand in.

**A modern stabilizer** can be fitted to either. It is not historical. Fitting it switches the assist on. While the assist is on it also holds
the wings level through the warping (`WingLeveler`, gains tuned by hand), and the cradle asks for a bank.

`src/airframe/machines.ts` holds the dimensions the page draws from, and `test/machines.test.ts` compares the
drawn aircraft with the engine's: every bound vortex lies in a drawn surface, the thrust acts at the drawn hubs,
the sand pushes at the drawn soles, and the elevator and the warping turn the way they do in the engine.

## What the model says about 17 December 1903

**Left alone, the simulated machine does not fly from the 1903 rail.** In the steady
21 mph that the brothers read at the camp it runs the whole 60 ft, leaves the end after
10.4 s at 28 mph through the air with 3,120 N of lift for 3,336 N of weight, and
settles on the sand. On the rail its nose points 2.7° lower than in level flight, so
somebody has to raise it, as the brothers did:

| Lever, 21 mph, assist on | Off the rail | Then |
|---|---|---|
| left alone, or up to 15 % back | at the end, 10.4 s | on the sand within 0.2 s |
| 30 % back, held there | 10.3 s, 64 ft | 29.1 s in the air, 144 ft out, 33 ft high; a wing in the sand |
| 40 % | 9.9 s, 60 ft | 14.5 s in the air, 97 ft out |
| 50 % | 8.4 s, 47 ft | 9.8 s in the air; it climbs too steeply and falls back on its rudder |
| 80 % | 6.1 s, 28 ft | 2.1 s in the air, the same way |

The page therefore tells a visitor whose launch came to nothing to pull the canard
about a third of the way.

**In the 27 mph wind of the record it all but stands still.** The engine gives 12 hp
once it is hot, and on that the simulated aircraft flies 17 % slower than the brothers
reckoned (the table below). Into 27 mph that leaves it creeping along the rail: 41 ft
after a minute. The record says that it moved over the ground at 7 to 8 mph and lifted off after
about 40 ft. The model does not explain that difference.

- **The sand's effect** (`FlyerDynamicCard::ground_effect`, on by default) is solved with
  mirror images of the vortices, without a lift multiplier. At 15 m/s and 2.4 m up it
  adds 631 N (11.5 %) of lift; an independent estimate with one image pair gives
  622 N. Without it the steady launch reaches 2,736 N on the rail.
- **Gusts** are optional. An unsigned 64-bit seed under **Conditions** (or
  `?gust=19031217`) adds seeded Ornstein-Uhlenbeck gusts (`fs-atmo`
  `StationaryOuPath`, `FlyerGustSpec::kitty_hawk_dec17_estimated`, Estimated) in
  proportion to the launch's wind; calm air has none. The same seed gives the same
  gusts, bit for bit. Gusts of three seeds lift the unattended machine after 1.7 to
  12.1 s for about half a second. **Lab** shows the wind at the aircraft.

The launches as the page flies and ends them, on engine 8054f179 of 22 December 2026,
with the lever and the cradle left alone for up to a minute:

| Launch | Wind | Off the rail | Assist off | Assist on |
|---|---|---|---|---|
| 60 ft rail, 1903 | 21 mph (default) | 10.4 s, 28 mph | on the sand at once; at rest at 12.2 s, 66 ft out | the same; at rest at 12.3 s, 67 ft out |
| 60 ft rail, 1903 | 21 mph, gusts 19031217 | 10.5 s, 23 mph | 0.5 s in the air; at rest at 14.4 s, 95 ft out | touches the sand once at 11.6 s and flies on to 359 ft, 23 ft at the highest; left wing in the sand at 45.0 s |
| 60 ft rail, 1903 | 27 mph (recorded) | never: 41 ft along the rail after a minute | — | the same |
| 60 ft rail, 1903 | calm | 4.7 s, 17 mph | never flies; at rest at 8.0 s, 101 ft out | the same |
| Derrick catapult, 1904 | 4.5 mph (as registered) | 3.1 s, 33 mph | 0.6 s in the air; at rest at 9.6 s, 247 ft out | 43.9 s in the air, 1,496 ft out, 19 ft at the highest; right wing in the sand |
| Derrick catapult, 1904 | 16 mph | 3.5 s, 38 mph | 0.4 s in the air; at rest at 9.1 s, 175 ft out | 44.0 s in the air, 789 ft out, 19 ft at the highest; right wing in the sand |
| Derrick catapult, 1904 | 35 mph (the slider's end) | 0.2 s, 36 mph | 0.6 s in the air; at rest at 16.1 s, 57 ft out | in the air after a minute, 93 ft out, 64 ft at the highest |
| Already flying | calm | — | noses down; rudder in the sand at 7.4 s, 211 ft out | right wing in the sand at 38.5 s, 1,253 ft out, 50 ft at the highest |

The 1903 machine is unstable in pitch: with nobody at the elevator the smallest
imbalance about doubles every half second, up or down.

### The engine beside published measurements

`npm run comparisons` runs the page's engine through what others published about this aircraft: a wind tunnel
with a full-size Flyer, one with a steel model, a propeller on a test stand, the log of the day and two
calculations. `-- --write` writes the table here and the one the page shows under **About**
(`src/missions/comparisons.json`). *Held to* is the greatest difference the engine's tests allow; a dash means that
the row is only reported. *Fitted* rows say little: a number in the engine was set to meet them.

<!-- comparisons: written by npm run comparisons -- --write -->

Engine 8054f179.

| Quantity | Published | Engine | Difference | Held to | Source | Remark |
|---|---|---|---|---|---|---|
| Lift gained for each degree, full-size aircraft | 0.0662 per degree | 0.0703 per degree | +6.2 % | 8 % | 1 |  |
| Lift coefficient, skids 1.5° nose down, full-size aircraft | 0.469 | 0.482 | +2.9 % | 8 % | 1 | Fitted: the engine was set to meet it. The place of the camber's deepest point was set from this lift. |
| Lift coefficient, skids 2.9° nose up, full-size aircraft | 0.773 | 0.821 | +6.2 % | 8 % | 1 | Fitted: the engine was set to meet it. The place of the camber's deepest point was set from this lift. |
| Lift coefficient, skids 7.3° nose up, full-size aircraft | 1.04 | 1.06 | +1.7 % | 8 % | 1 | Fitted: the engine was set to meet it. The place of the camber's deepest point was set from this lift. |
| Lift gained for each degree, steel model | 0.0643 per degree | 0.0770 per degree | +20 % | — | 2 | The steel model lifts less than the full-size aircraft; the engine is set to the full-size one. |
| Greatest lift coefficient, steel model | 1.12 | 1.12 | −0.5 % | 5 % | 2 | Fitted: the engine was set to meet it. How fast the wing stalls was set from this lift. |
| Drag coefficient at a lift coefficient of 0.47, full-size aircraft | 0.107 | 0.114 | +6.1 % | 10 % | 1 | Fitted: the engine was set to meet it. 2.25 m² of drag area that no part of the aircraft accounts for was added to meet the mean of these. |
| Drag coefficient at a lift coefficient of 0.77, full-size aircraft | 0.137 | 0.139 | +1.5 % | 10 % | 1 | Fitted: the engine was set to meet it. 2.25 m² of drag area that no part of the aircraft accounts for was added to meet the mean of these. |
| Drag coefficient at a lift coefficient of 1.04, full-size aircraft | 0.191 | 0.178 | −6.9 % | 10 % | 1 | Fitted: the engine was set to meet it. 2.25 m² of drag area that no part of the aircraft accounts for was added to meet the mean of these. |
| Nose-up moment gained with lift (the pitch instability), steel model | 0.182 | 0.172 | −5.6 % | 10 % | 2 |  |
| Nose-up moment gained with lift (the pitch instability), full-size aircraft | 0.240 | 0.190 | −21 % | — | 1 | The two tunnels differ by a third here; the engine lies by the steel model. |
| Moment for each degree of canard, nose up, steel model | 0.00531 per degree | 0.00829 per degree | +56 % | — | 2 | The engine has what thin-wing theory gives for two planes of this size. The model's canard did a third less. |
| Moment for each degree of canard, nose down, steel model | 0.00568 per degree | 0.00840 per degree | +48 % | — | 2 | The engine has what thin-wing theory gives for two planes of this size. The model's canard did a third less. |
| Efficiency of the 1911 propeller at an advance ratio of 0.6 | 0.630 | 0.645 | +2.4 % | 3.5 % | 3 |  |
| Power coefficient of the 1911 propeller at 0.6 | 0.175 | 0.210 | +20 % | — | 3 | The blades' published sections are drawings; the engine takes them as 4 % camber. |
| Efficiency of the 1911 propeller at an advance ratio of 0.8 | 0.752 | 0.761 | +1.2 % | 3.5 % | 3 |  |
| Power coefficient of the 1911 propeller at 0.8 | 0.163 | 0.189 | +16 % | — | 3 | The blades' published sections are drawings; the engine takes them as 4 % camber. |
| Efficiency of the 1911 propeller at an advance ratio of 1.0 | 0.830 | 0.841 | +1.3 % | 3.5 % | 3 |  |
| Power coefficient of the 1911 propeller at 1.0 | 0.143 | 0.156 | +8.8 % | — | 3 | The blades' published sections are drawings; the engine takes them as 4 % camber. |
| Efficiency of the 1911 propeller at an advance ratio of 1.1 | 0.859 | 0.866 | +0.9 % | 3.5 % | 3 |  |
| Power coefficient of the 1911 propeller at 1.1 | 0.130 | 0.134 | +2.9 % | — | 3 | The blades' published sections are drawings; the engine takes them as 4 % camber. |
| Pull of one 1903 propeller standing still | 286 N | 349 N | +22 % | — | 4 | The blade is rebuilt from Wilbur's design rule. It pulls too hard standing still, where part of the real blade is stalled. |
| Density of dry air at 15 °C and 1013.25 hPa | 1.23 kg/m³ | 1.22 kg/m³ | 0.0 % | 0.5 % | 5 | Calculated by others, not measured. |
| Speed over the ground at the start of the first flight (120 ft in 12 s) | 3.05 m/s | 2.87 m/s | −5.7 % | 12 % | 6 |  |
| Airspeed through the air (31 mph), engine cold and giving 16 hp | 13.9 m/s | 13.5 m/s | −2.9 % | 10 % | 6 | Ours is the speed of level flight on that power. The engine gave it for its first seconds only. |
| Airspeed through the air (31 mph), engine hot and giving 12 hp | 13.9 m/s | 11.5 m/s | −17 % | — | 6 | On 12 hp the simulated aircraft cannot fly as fast as the brothers reckoned they flew. |
| Run along the rail before it lifts off (about 40 ft) | 12.2 m | 18.3 m | +50 % | — | 6 | In a steady wind the simulated aircraft needs the whole rail; gusts lift it sooner. |
| Time in which a pitch error doubles, hands off | 0.500 s | 0.524 s | +4.8 % | 15 % | 7 | Calculated by others, not measured. Published as roughly half a second. |
| Time in which a bank doubles, hands off the warp | 2.00 s | 2.90 s | +45 % | — | 7 | Calculated by others, not measured. |

1. Papachristodoulou and Culick, AIAA 2003-0097, Fig. 22 (NASA Ames 40 by 80 ft tunnel, 1999)
2. Culick and Jex 1984, Figs. 12 and 13 (1/8-scale steel model, Northrop tunnel)
3. Wang, Ash and Bobbitt, NTRS 20020080869, Tables 3.01 to 3.03 (NASA Langley)
4. AIAA 2001-0309 (Langley Full Scale Tunnel, 1903 reproduction, 350.1 rpm)
5. U.S. Standard Atmosphere, 1976
6. Orville Wright's diary, 17 December 1903, and the brothers' telegram
7. Papachristodoulou and Culick, AIAA 2003-0097, section 4

<!-- /comparisons -->

### The four flights, scored

`npm run december17` flies each of the four flights on 32 days drawn from what is not known about that
day, on the page's own engine and without the assist, and scores the distances and times against the
recorded ones. `src/missions/december17.ts` holds every range with its source, and the score. They were
written down before the first run. `-- --write` stores the table that the page shows under **Conditions**
(`src/missions/december17.json`); the same engine writes the same file.

Distances are measured as the brothers measured theirs, from where the machine rose to where it first
touched. Each cell has the middle of the 32 flights and, in brackets, the tenth and the ninetieth percentile.

| Flight | That day | Textbook pilots | Practised pilots | Still flying after 120 s, practised | Energy score (0 is perfect): practised | textbook |
|---|---|---|---|---|---|---|
| 1 | 120 ft, 12 s | 16 ft (2 to 79), 7.9 s | 18 ft (3 to 58), 9.9 s | 1 of 32 | 0.597 ± 0.044 | 0.612 ± 0.064 |
| 2 | 175 ft, 12 s | 16 ft (2 to 94), 6.3 s | 17 ft (3 to 128), 6.3 s | 0 of 32 | 0.676 ± 0.064 | 0.662 ± 0.072 |
| 3 | 200 ft, 15 s | 31 ft (2 to 136), 7.6 s | 35 ft (2 to 187), 8.1 s | 1 of 32 | 0.600 ± 0.062 | 0.613 ± 0.072 |
| 4 | 852 ft, 59 s | 38 ft (0 to 151), 7.3 s | 41 ft (0 to 676), 9.5 s | 3 of 32 | 0.911 ± 0.114 | 1.121 ± 0.051 |

- **The simulated flights are too short.** Of the 128 practised ones, 117 cover less ground than the real one.
  Against winds of 18 to 27 mph on 12 hp or less, the simulated aircraft gets forward more slowly than the Flyer
  did. The comparison does not show that the model has the aircraft right.
- **Textbook pilots** are the first three of `fs-mbd`'s registered crossover pilots. None of them stays up longer
  than 41 s, and none matches the 59 s of flight 4.
- **Practised pilots** were added after the textbook ones had flown an earlier engine and come down within
  seconds. They have the same reaction times and the elevator gains that keep this model up longest on other
  days. Nothing was fitted to the record. When the engine changed they practised again by the same rule.
- **One thing was corrected after the first run.** Both kinds of pilot used to aim from the pitch on the rail,
  4.07°, as if that were level flight, which is 6.73°. The ranges, the score and the rule for practising are
  as they were written down; the table above is from the corrected pilots on the present engine.
- Nobody recorded the pitch the pilots held, so it varies too. Held 0.7° to 2° below trim, 0 of 45 practised
  flights were still flying after 120 s; within 0.7° of it, 4 of 43; held 0.7° to 2° above, 1 of 40. Five
  flights are too few to say how much the pitch matters. These pilots do not watch their height, as a person would.
- **The score can tell a wrong aircraft from the right one, though barely on days like the first flight.**
  `-- --check` lets the page's own aircraft fly 48 flights on days like flight 1 and 48 on days like flight 4, and
  scores them against that aircraft and two wrong ones. It prefers the right one each time. Balanced 10 % of the
  chord farther back scores worse by 0.123 ± 0.080 and 0.047 ± 0.016; 20 % less power by 0.129 ± 0.081 and
  0.067 ± 0.019 (one standard error).

How far the engine can be pushed: 200 gust seeds, four winds from 16 to 35 mph and
calm air, with the controls alone and at full travel, make 2,406 flights of 12 s. Of
these 878 (seeds 0 to 79) were flown on 22 December 2026 before the hour allowed for a
run was over. No step was refused, and the energy ledger never missed by more than
3.0e-11 J (`two_hundred_visitors_fly_in_five_winds`,
`frankensim-rc-1109-root-3gc12.29.49`).

## The page

Every number on the page is Estimated, and the result card, the Lab and About say
so. When the engine's card reports where its wing sections begin to stall
(`stall_start_rad`), the page warns while the aircraft flies past that angle and the
result repeats it.

The invitation names the launch and says what the model's numbers give for it.
The bar holds five readouts with their units, the state of the flight, and the
toolbar: three cameras, the assist, pause, restart, sound, and Air, Lab, Conditions
and About. On a phone the last five fold into a menu, and the cameras, pause and
restart show icons whose names stay for assistive technology. The two controls
sit at the lower corners; the brass mark on each is the deflection the engine
applied. When the flight is over the camera settles into a slow look round the
machine where it stopped, and the card shows the distance, the highest point and
the air time, then what the engine's facts say about the flight.

- **Watch it again** plays the flight back from its recorded snapshots, at any
  speed and from any camera. **Copy a link to this flight** puts the launch and
  every input into the address; the link flies the same flight, and the page says
  whether every number came out the same.
- **Why it porpoised** plots the nose and the elevator and measures, on that
  flight, how late the elevator answered the nose, how long the swings took to
  double, and when the elevator pushed the way the nose was already turning
  (`src/porpoise.ts`). It reads the swings up to the moment the nose goes past the
  vertical, if it does. The centre of gravity can be moved there, and the next
  launch flies with it.
- The pilot camera is Wilbur's own eyes: the head joint of his body's rig, with
  the head not drawn from inside. Clicking the view locks the pointer and turns
  the head.
- `prefers-reduced-motion` keeps the camera still and takes away the release's
  kick and the flash.
- The aircraft is laid out as the brothers' machines were: the pilot left of the
  centreline, the engine to his right, the elevator lever in his left hand, and
  no bracing wire across the front of the centre bay, which is his window.

## The air

**Air** in the toolbar draws the air the aircraft flies in. It works in flight, in a
pause and in a replay, and the pictures stay on when the panel is closed.

| Picture | What it shows |
|---|---|
| Forces | lift and drag of every strip, the thrusts, struts, weight, rail and sand, their sum, and the moment as an arc |
| Streamlines past the wings | the way of the air past the machine at one moment, coloured by speed |
| Smoke | puffs let go ahead of the wings over the last 1.2 s, carried by the engine's air |
| Vortex lines | the lattice's own vortices with their strength and sense of turning |
| Wind arrows | the air in a box that can be moved and sized, as seen from the sand, from on board, or only what the Flyer adds |
| Probe | the air at one point, split into wind, wings and propellers, with its last seconds as two plots and a table. Drag the yellow ball, let it ride along or stay over the sand, and let a puff go from it |

Every step the engine writes a record of its air: pose, wind, circulation and force
of each strip. A second Worker (`src/air/airWorker.ts`) gives those records to
`FlyerAirView` in `crates/fs-flyer-wasm/src/air.rs`, which sums the wind, the wings'
vortices with their images in the sand, and the propellers' streams. The loads come
from the same sum, so the panel can check the picture against the flight: air density
times the drawn circulation times the drawn air has to give the lift and induced drag
the engine put on the wings. The page adds up no air of its own.

What it leaves out: the wake goes straight back from the wings, as the solve assumes,
and does not roll up; a propeller's stream ends two radii behind it; there is no
turbulence, boundary layer, separated flow or pressure. Colour never stands for
pressure.

## Testing the page end to end

`npm run test:e2e` builds the page and runs `e2e/page.mjs`: the built page in a
real headless Chrome, driven through its own controls. Every step logs one JSON
line; screenshots and the console of every boot go to a directory under the temp
directory; the last line is the verdict. Exit 0 passes, 3 a check failed, 4 the
falsifier failed, 5 the setup was refused.

| Row | What it proves |
|---|---|
| `welcome` | the page opens on its invitation with the button focused, the engine not started, the readouts waiting with their units |
| `recorded` | the default launch, hands off, is flown to its rest on the sand; the card says how much lift was missing and what to try, with a receipt of every snapshot |
| `winds` | the same launch in calm air and with two sets of gusts is flown from loading the page to its end without a refused step |
| `determinism` | two fresh boots of one launch give the same receipt; another wind or a seeded coastal gust (`?gust=19031217`) gives another |
| `restart` | a restart from the pilot's seat rewinds the clock, the page keeps drawing, and the flight repeats to the same receipt |
| `replay` | a flown flight plays back at a quarter of the speed, explains its pitching, and flies again to the same receipt from its link in a fresh browser |
| `air` | each picture of the air comes on in a pause, in flight and in a replay; the probe's numbers are, bit for bit, those of the same launch flown in Node; the probe can be dragged |
| `conditions` | the catapult launch chosen on the panel is built, named and flown; so are a changed aircraft and the machine of 1905 with a stabilizer, and the panel says what each does to the nose |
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
| Propeller slipstream on the wing strips, and the strips' force on the slipstream | **core solve** power coupling (`SlipstreamCoupling::Reciprocal`): `SystemBuilder::power_map_members` carries each rotor's wake velocity to the wing strips by `DiskAxes::wash_factors` and the strips' force back into the wake's momentum, so the wash is paid for and a launch can start in still air. The wing's own downwash at the disks is not fed back | `system.rs`, `FlyerFlightSystem::new_with_slipstream_coupling` | `fs-system`, `fs-wing`, `fs-airscrew`, `fs-flyer` |
| The air around the aircraft: forces, streamlines, smoke, vortex lines, wind arrows, probe | **core solve**: the lattice's own vortices, images and circulation of the drawn step, and the propellers' streams. The wake is prescribed straight | `air.rs`, `src/air/` | `fs-wing`, `fs-airscrew`, `fs-flyer` |
| Airframe parasite drag | **component model**: passive quadratic drag from `OpenLoopDesign::ledger` (`CdA_eff` at `drag_z_m`), strictly dissipative into `atmosphere_ambient` | `system.rs`, `AirframeParasiteDrag` | `fs-ports`, `fs-flyer` |
| Launch rail and sand contact | **component model**: unilateral springs, damping and regularized Coulomb friction that exert force; first touch and the rail's end are events that cut the step | `FlyerRailSkidContactComponent::propose` | `fs-ports` |
| Ground effect (mirror horseshoe vortex images across flat world sand `z = 0`) | **core solve** through `fs_wing::component::WorldGroundPlane` + `GroundPlane::image_horseshoe_velocity` (exact mirror images re-posed dynamically in both downwash and panel midpoint velocity, which gives both the lift gain, `+631 N` at `15.0 m/s, h = 2.40 m`, and the reduction of the induced drag; C¹ clearance floor `0.60 m` blended over `[0.40, 0.80] m` protects skid-landing canard clearance without altering rail or flight poses) | `fs-wing/src/component.rs`, `fs-wing/src/images.rs` | `fs-wing` |
| Stopped rotor (`Omega = 0`) in nonzero forward axial flow | **core solve** exact axial-only blade-element momentum limit (`phi = pi/2`, axial drag + windmilling start-up torque; closed in `frankensim-rc-1109-root-3gc12.11.20.11`, commits `aca4aeecae`/`a1eeaf9504`/`0e5af16f98`) | `fs-airscrew/src/dynamic_inflow.rs`, `system.rs` | `fs-airscrew` |
| Still air, a stalled wing, and wind from behind the propellers | **core solve** outside the usual range: strips below `Re = 1e4` and past the stall are separated flat plates (`LowSpeedClosure::SeparatedFlatPlate`); a propeller between its normal and its windmill state uses the mean curve through measured rotors in axial descent (`AxialFlow::Any`, NASA/TP-2005-213477). Both flows are unsteady and only their mean is modelled | `system.rs` | `fs-wing`, `fs-airscrew` |
| Air density and dynamic viscosity | **core solve** thermodynamic state via `fs_material::gas::GasState::try_new_moist_air(ambient_temp_k, ambient_pressure_pa, relative_humidity)` (Dec-17 `274.3 K`, `101,900 Pa`, `RH = 0.0` per `data/wright-flyer/air-state-v1.json` → `1.2942 kg/m³`, `1.721e-5 Pa·s`; Huffman `294.0 K`, `98,376 Pa`, `RH = 0.0` → `1.1657 kg/m³`) | `system.rs`, `FlyerDynamicCard::air_state` | `fs-material` |
| Inertia tensor, rail and sand stiffness, damping and friction, propeller inertia | declared in `FlyerDynamicCard` | `system.rs` | — |
| Mean wind and opt-in seeded gusts | Mean wind declared in `FlyerControls::wind_world_mps`; opt-in gusts **core solve** via 120 Hz exact-discrete Ornstein-Uhlenbeck (`fs_atmo::ou::StationaryOuPath`, `FlyerGustSpec::kitty_hawk_dec17_estimated` declared Estimated) | `system.rs`, `FlyerDynamicAircraft::set_gusts` | `fs-atmo` |
| Assist | **scripted**: a pitch damper with hand-tuned gains, and with a stabilizer fitted a wing leveller | `PitchDamper`, `WingLeveler` | — |
| Air density with altitude, the wing's downwash at the propeller disks, the unsteady part of a stalled wing's and a descending propeller's flow, engine compression/clutch braking torque, structural damage: nothing on the aircraft breaks | not modelled | — | — |
| Effects switched on under Conditions, all off by default: elevator on its hinge, wind that grows with height, wing tips, canard and propellers on the sand, the engine's torque over its speed, added mass | **component model**: the crate's `CONTRACT.md`, section "Effects a flight may switch on", names the estimates in each. A propeller that reaches the sand is reported, not broken. The table of 17 December is flown without them | `flight_effects.rs`, `flight_physics_2980.rs` | `fs-wing`, `fs-atmo`, `fs-airscrew`, `fs-flyer`, `fs-mbd` |
| Readouts, Lab panel, flight card | **display only**: every number is a snapshot field or a fact read off snapshots | `src/hud.ts`, `src/kernel/engineClient.ts` | — |
| Diorama, airframe, sound, cameras | **display only**. The flag, sand, grass, smoke, far birds and sea take the engine's wind at the aircraft; how far each one moves in it is an illustration. The two propellers share the engine's one shaft speed, so they sound one tone with no beat | `src/flyerScene.ts`, `src/dressing3d.ts`, `src/audio.ts` | — |
| The five men | **display only**. The kitchen lab's people system: skinned bodies with two-bone IK, drawn procedurally until each cohort's detailed body has loaded, dressed for 1903 in `src/people.ts`. Orville's stride places his feet by `src/gait.ts`; where he goes and when he lets go come from `src/dressing.ts`; the pilot's hands follow the canard deflection and the warp the engine applied | `src/people.ts`, `src/gait.ts` | `apps/kitchen-web/src/three/models/people.ts` |

## Not modelled, and what the page does about it

- **Stalled wings and propellers blown from behind.** Both have a law now, so the
  engine flies on, but both flows are unsteady and only their mean is modelled:
  the page says when the wing has stalled. A step that does not close at its full
  length is taken shorter, down to 1/256, and the page says that the flight runs
  slowly and why. If none closed, the run would end with the engine's own message.
- **Structural impact.** The skids' contact is the only ground contact: the engine
  does not push back on a wing, the elevator or the rudder. When one of them is half
  a metre into the sand the page ends the run and names it (`struckPart`). The half
  metre is a display limit, not a law. A touchdown faster than 2 m/s of sink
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
  compression/clutch braking is omitted). The page holds full throttle until one second
  after the skids stay on the sand.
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
