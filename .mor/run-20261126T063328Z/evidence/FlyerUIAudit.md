# `apps/wright-flyer` app audit (read-only)

Paths are relative to `apps/wright-flyer/`; bare `x.ts:N` means `src/x.ts`. Nothing was executed; `[INFERENCE]` marks reasoning beyond the source text.

## Summary
- **Real physics only behind query flags.** It runs only at `?sim=1`, and is flyable only with `&mode=human`. The default URL is a menu over a parked, scripted airframe.
- **One engine scenario shape.** 3 pilot modes × 2 sites × assist × gust seed; every page scenario uses scalar wind and air. Spatial wind and material air are plumbed (`protocol.ts:69-146`, `sim/engineFacade.ts:48-104`) but unreachable from the UI.
- **Most instrument tiles are fabricated in the page.** 5 of 11 take no engine input; the other 6 take live state and invent the physics quantity.

## 1. Module map (≈16.3k lines)

| File | Lines | Purpose |
|---|---|---|
| `main.ts` | 735 | Entry: capability probe, URL→scenario, landing menu, control pump, R/N/P/I keys, results card, journey overlay, rAF loop |
| `flyerScene.ts` | 814 | three.js scene; scripted attract vs sim-driven pose/camera; builds HUD DOM |
| `instruments.ts` | 687 | FIELD INSTRUMENTS panel, 11 opt-in lazy tiles |
| `dressing3d.ts` | 2031 | Diorama meshes, `buildDressing` (:1605), dolly, rail, sky |
| `dressing.ts` | 580 | Pure diorama math: gulls, Orville, camp layout, puffs |
| `audio.ts` | 500 | WebAudio soundscape |
| `figure3d.ts` | 459 | Brother figure meshes |
| `fieldViz.ts` | 340 | Glyph/streamline/divergence logic |
| `hudDials.ts` | 304 | SVG dial + lever panel, phase banner |
| `terrainMesh.ts` | 293 | Heightfield, dune relief, `arrivalCamera` (:281) |
| `gauges.ts` | 276 | Dial specs, needle math, `phaseDisplay` |
| `tracers.ts` | 263 | Tracer service |
| `lessons.ts` | 246 | Lesson scripts, validator |
| `porpoisesView.ts` | 240 | Pole/lag/attribution logic |
| `photoMode.ts` | 253 | Plate mode and PNG export |
| `applicability.ts` † | 255 | Applicability/badge plumbing |
| `sweeps.ts` | 217 | Sweep engine |
| `postfx.ts` | 206 | Bloom/vignette/SMAA composer |
| `qos.ts` | 189 | QoS governor |
| `forceOverlay.ts` | 189 | Force overlay pass-through |
| `figure.ts` | 204 | Figure anthropometry/gait |
| `lateralView.ts` | 193 | Roll/yaw view logic |
| `menu.ts` | 175 | Selection→URL, `scenarioFromQuery`, cards, origin table |
| `input.ts` | 157 | Key slew, pointer cradle, gamepad |
| `ceremony.ts` | 157 | Glance/release-kick/flash envelopes |
| `camera.ts` | 139 | Six presets, easing, FOV |
| `heroModel.ts` | 114 | `?hero=1` GLB skin loader |
| `scorecardBridge.ts` † | 113 | Scorecard rows→badges |
| `renderer.ts` | 90 | `FlyerRenderer` interface (`createPlaceholderRenderer` :42 unused) |
| `landingScore.ts` | 82 | Touchdown grade |
| `journey.ts` | 73 | Four journey stages |
| `hud.ts` | 42 | Telemetry lines |
| `capability.ts` | 49 | Probe and banner text |
| `challenges.ts` | 99 | Four presets |
| `evidenceBadges.ts` † | 103 | Badge builder |
| `eigenView.ts` | 237 | Eigenmode grouping/projection |

- **`sim/` (11 files):** `simWorker.ts` 391, `simClient.ts` 388, `engineFacade.ts` 364, `protocol.ts` 356, `replay.ts` 331, `humanControls.ts` 214, `snapshotView.ts` 211, `resultsCard.ts` 170, `captions.ts` 115, `appliedControls.ts` 108, `wasmPkg.d.ts` 50.
- **`transport/` (5 files):** `seqlock.ts` 186, `leasedRing.ts` 160 †, `inputClock.ts` 140 (`InputScheduler` :79 unused in app), `schedule.ts` 91, `pool.ts` 77 (only via `?bench=1`).
- **`airframe/` (3 files):** `parametricAirframe.ts` 1078, `pose.ts` 99, `applyPose.ts` 50.
- **Other:** `sky/atmosphere.ts` 309, `missions/flights.ts` 127, `bench/kernels.ts` 262 and `bench/harness.ts` 60 (`?bench=1` only), `assets/` 2 JPEG faces, `wasm-pkg/` built artifact.

† Not reachable from `main.ts`; tests only.

## 2. First visit
- **README confirmed** (`README.md:23-32`). Without `?sim=1` there is no simulation. `scriptedState` is `t % 12`: canard doublet 0–3 s, warp sine 4–9 s, props ≤350 rpm (`airframe/applyPose.ts:30-43`). The airframe never translates (`flyerScene.ts:695-697`).
- **Boot to first frame:** `main()` `main.ts:212` → `probeCapabilities`/`describeCapabilities` `capability.ts:13,29` → `scenarioFromQuery` `menu.ts:69` → `createFlyerSceneRenderer` `flyerScene.ts:67` → `buildMenu` `main.ts:582` → `createInstrumentsPanel` `main.ts:620` → `requestAnimationFrame(frame)` `main.ts:732` → `frame` `main.ts:640` → `renderFrame` `flyerScene.ts:477` → `driveScripted`, `cameraFor`, `easeCameraToward`, `dials.update`, `phaseEl.set`, `dressing.animate`, `post.render`.
- **What is seen:** a dimmed, blurred scene behind a centred card (`index.html:181-200`), on a 14 s arrival dolly (`terrainMesh.ts:281-293`). The Flyer is parked at the rail head.
- **What moves:** canard, warp, props, idle sway, Orville, gulls, smoke. Dials show a scripted 24 mph and an rpm ramp (`flyerScene.ts:723-728`).
- **To fly:** click LAUNCH with TAKE THE CONTROLS selected → `?sim=1&mode=human` (`menu.ts:27`, `main.ts:154-156`). `?sim=1` alone is fixed controls (`main.ts:272-274`).

## 3. Controls (human mode only; `pumpHuman` guard `main.ts:449-452`)

| Input | Effect | Source |
|---|---|---|
| S / ↓ | Pull, nose up | `input.ts:74` |
| W / ↑ | Push, nose down | `input.ts:75` |
| A / ←, D / → | Warp left / right | `input.ts:76-77` |
| Space | Recenter, spring 3.0/s | `input.ts:41,78` |
| Pointer drag on `#app` | Hip cradle: dy→canard, dx→warp, 90 px = full travel; springs back on release | `input.ts:85-115`, `main.ts:497-516` |
| Gamepad left stick | Position command, deadzone 0.12, y+ = pull | `input.ts:135-157`, `main.ts:453-462` |
| 1–6, V | Orbit, Chase, Wingtip, 1903 Photo, Pilot Eyes, Field Glasses; V = Chase↔Pilot Eyes | `camera.ts:132`, `flyerScene.ts:313-320,399` |
| T / H / M | Telemetry / help card / mute | `flyerScene.ts:387-405` |
| I | Instruments toggle **and** PNG download | `instruments.ts:674`, `main.ts:595` |
| P, R, N | Photo mode; replay with ghost after run end; fresh relaunch | `main.ts:589,531-557,564-578` |

- **Mapping:** command on a 1/4096 grid → ×220 N lever, ×0.148 rad warp (`sim/humanControls.ts:13-31`).
- **Slew:** canard 1.4/s, warp 1.1/s (`input.ts:37-39`), so 0.71 s and 0.91 s to full stop.
- **Send policy:** on change or 100 ms heartbeat (`main.ts:480`); applied at the next eligible tick, then held (`sim/humanControls.ts:68-86`, `sim/simWorker.ts:344-363`). Priority is cradle > gamepad > keyboard (`main.ts:466-475`).
- **Pointer-only flight is possible:** drag gives both axes and the camera toolbar is clickable. The on-screen levers are indicators only (`hudDials.ts:229-247`).
- **Missing:** pause (protocol has `pause`/`resume` at `protocol.ts:255-256`, worker handles them at `simWorker.ts:381-385`, no sender or key), time-scale, any on-screen flight control, sound button.
- **Mobile layout:** one `@media (max-width: 900px)` rule (`index.html:319-327`). No `touch-action` anywhere.

## 4. Menu (`buildMenu`, `main.ts:45-208`)
Rendered as `#wf-menu` on `document.body`, z-index 20, over the attract scene (`main.ts:48,206`, `index.html:181-200`).

| Item | Builds |
|---|---|
| TAKE THE CONTROLS / 1903 PILOT MODEL / FIXED CONTROLS (`main.ts:78-90`) | `mode=human` / `mode=historical` (pilot member 3) / no `mode` (`menu.ts:96-118`) |
| SITE toggle (`main.ts:93-99,77-80`) | KDH: ρ 1.294, 11 m/s, 18.3 m rail (`protocol.ts:168-183`); Huffman: ρ 1.17, 2 m/s, 30 m rail, catapult (`protocol.ts:192-202`) |
| TRAINING ASSIST (`main.ts:101-107`) | `assist=1`, human + KDH only (`menu.ts:33-37`) |
| FREE ENSEMBLE, F1–F4 chips (`main.ts:110-135`) | Gust seed only: 1903 or 1903+7919·id (`menu.ts:75-78`, `missions/flights.ts:83`) |
| 4 challenge buttons (`main.ts:136-149`) | Preset selections; they do not launch. Descriptions are `title` tooltips (`main.ts:143`) |
| LAUNCH (`main.ts:154-156`) | `window.location.search = menuQuery(sel)` |
| Key card, demo link, GUIDED JOURNEY, origin `<details>` (`main.ts:159-205`) | Text, `?demo=1`, stage 1 URL, 7-row table |

- **How many scenarios:** 3 pilot modes × 2 sites × assist × seed. All share `maxTicks` 2400 = 20 s (`protocol.ts:181,200`).
- **How they differ:** human is driven by your input; historical by pilot member 3; fixed sends zero input (`simWorker.ts:88-89`). The "missions" differ only by gust seed (`README.md:86-87`).

## 5. Journey, lessons, challenges, score, missions
- **Journey** (`journey.ts:27-56`): four URLs: watch pilot → assisted human → raw human → human with `inst=porpoises`. Caption overlay and CONTINUE link at run end (`main.ts:288-300,393-401`). The flights are real engine runs; the copy is scripted. The comment says "J advances early" (`main.ts:286`) but no `KeyJ` handler exists.
- **Lessons** (`lessons.ts:116-205`): three scripted text lessons. All invented in the page; no engine input. Step and claim text is never shown (`instruments.ts:385-395`).
- **Challenges** (`challenges.ts:21-46`): four typed presets. No goal, score or pass/fail.
- **Landing score** (`landingScore.ts:22-84`): real is the final-frame sink rate sinθ·u − cosθ·w. Invented are the bands ≤1.2 BUTTERY, ≤2.5 FIRM, else HARD, unsourced (`README.md:84-85`).
- **Missions** (`missions/flights.ts:31-127`): real are downrange and airborne time. Scripted are the historical bands and verdict wording, shown only on the results card (`main.ts:354-366`).

## 6. Instruments (`ADAPTERS`, `instruments.ts:93-524`)

| Tile | Draws | Label | Engine input |
|---|---|---|---|
| Force overlay | Lift/drag from hardcoded Cl 0.9, Cd 0.08, 338 kg | "APPROX … NOT sim forces" (:127) | u only |
| Flow tracers | Particles in a uniform "wind" = aircraft velocity | ILLUSTRATION (:170) | u, w, gust |
| Why it porpoises | Heuristic pole, lag, attribution | "ILLUSTRATIVE pole" (:200) | q, θ, dc, ω |
| Eigenmodes | Fixed poles −0.45±1.1i, −2.8 | ILLUSTRATION (:272) | magnitudes only |
| Field glyphs | Aircraft velocity with 2 % shear | ILLUSTRATION (:347) | u, w, gust |
| Lateral view | Yaw moments from fixed coefficients | ILLUSTRATION (:494) | warp, dc, ω |
| Lessons | Counter cycling per frame | none | **none** |
| Sweeps | Placeholder u/h | ILLUSTRATION (:454) | **none** |
| Evidence badges, Scorecard, Applicability | One "unavailable: no receipt source" line | NO_RECEIPT_SOURCE (:79) | **none** |

- **Origin labels:** no tile is labelled "core" or computed by the engine.
- **Dials are real in sim mode:** `snapshotView.ts:177`.

## 7. HUD and banner
- **Telemetry** (`hud.ts:24-40`): hidden until T (`flyerScene.ts:250`). Anemometer, stopwatch, engine rpm, camera; in sim also phase/h/x, captions (`flyerScene.ts:662`).
- **Dial panel:** 5 dials (2 stamped MODERN) + 2 levers (`gauges.ts:164-256`).
- **Phase banner:** "RAIL RUN — hold her steady" / AIRBORNE / terminal text (`gauges.ts:260-276`, `snapshotView.ts:192-210`).
- **Capability banner** (`index.html:21-37,455-458`): bottom strip with isolation/cores text (`capability.ts:29-49`) and fps. It is reused for refusals, "REPLAY IDENTICAL…" (`main.ts:391`) and the watchdog (`main.ts:705`).

## 8. Sim bridge
- **Main→worker** (`protocol.ts:213-256`): `init`, `control`, `ping`, `checkpoint`, `pause`, `resume`.
- **Worker→main** (`protocol.ts:265-356`): `ready`, `snapshot`, `terminal`, `refusal`, `control-ack`, `pong`, `checkpoint[-refusal]`, `metrics`.
- **Payload:** 14 f64 words (`protocol.ts:13-26`).
- **Coupling:** none on the main thread; zero sim steps per rAF. The worker steps at 120 Hz on `setTimeout(TICK_MS/2)` (`simWorker.ts:33,153-159`), with catch-up ≤3 ticks then re-anchor (`schedule.ts:28,57,75`). `[INFERENCE]` a backgrounded tab loses sim time.
- **SAB path:** used when `crossOriginIsolated` (`simClient.ts:254`); 4-slot seqlock ring (`simClient.ts:22`, `seqlock.ts:56-113`), identity-checked header (`seqlock.ts:144-179`). `vercel.json:2-14` sets COOP/COEP.
- **Fallback:** one transferred `Float64Array` per tick (`simWorker.ts:109-120`).
- **To the scene:** `sample()` reads the ring and interpolates prev→latest by arrival time (`simClient.ts:346-364`) → `advanceProp`, `computePose`, `applyPose`, `worldTransformFrom` (`flyerScene.ts:479-501`).

## 9. Scene, tokens, DOM
- **Model:** the procedural rig always renders (`flyerScene.ts:162`, `parametricAirframe.ts:451`). `?hero=1` loads `/models/flyer-smithsonian.glb` with DRACOLoader at `/draco/` (`heroModel.ts:37-45`) and replaces only the wing surfaces (`flyerScene.ts:169-182`). `[INFERENCE]` the absolute URLs need base-path handling under `/wright-flyer`.
- **Camera:** six presets (`camera.ts:16-95`), k = 5.5 easing (`camera.ts:102`), pointer-lock head-look (`flyerScene.ts:290-305`). Default is chase in human mode, else the arrival shot (`flyerScene.ts:230`).
- **Environment** (`dressing3d.ts:1605-1690`): sky dome, clouds, terrain plus ocean, rail, camp of 11 prop kinds, Orville, 14 gulls plus 4 flybys, smoke/embers, streamers, flag, dolly, particle pools. Post chain at `postfx.ts:123`.
- **Tokens:** zero CSS custom properties. Fonts are system-ui (`index.html:15`), Georgia, system monospace, "Courier New" (`index.html:156,402`).
- **Palette:** page `#0b0e12`/`#d8dce2`; brass `#8a6a38 #b08d3f #6b4a26`; cream `#eed9a4 #d9c294 #f3e9d2`; accent `#e8c76a`; danger `#d4553a #a4321f`; good `#cfe8b8 #7ea35c`; paper `#f4ead0→#eddfbc`; dial constants `hudDials.ts:18-22`.
- **Static DOM** (`index.html:454-458`): `#app`, `#capability-banner`.
- **Overlays:** on `#app`: canvas, telemetry, dial panel, phase banner, help card, flashcard, cam toolbar, binoculars. On `body`: results card, journey, menu, QoS badge, instruments panel.

## 10. Tests

| Files | Pin |
|---|---|
| `test/menu.test.ts`, `input.test.ts`, `humanControls.test.ts` | Exact query strings; default `?sim=1&mode=human`; 3 mode cards; S/↓ = pull; slew on the 1/4096 grid; 220 N / 0.148 rad; `hudLines` text; cradle 90 px |
| `test/gauges.test.ts`, `camera.test.ts`, `terrainMesh.test.ts`, `photoMode.test.ts` | Dial specs, 1250 rpm and 15° redlines, phase tones; easing/FOV; arrival camera; 4K cap and filename |
| `test/challenges.test.ts`, `missions.test.ts`, `landingScore.test.ts`, `lessons.test.ts` | Preset catalog; bands/seeds/wording; sink bands; 3 lessons |
| `test/captions.test.ts`, `ceremony.test.ts`, `resultsCard.test.ts`, `snapshotView.test.ts`, `pose.test.ts`, `dressing.test.ts`, `figure.test.ts`, `audio.test.ts`, `atmosphere.test.ts`, `qos.test.ts` | Respective pure-module laws (labels, envelopes, KPI wording, no early phase crossing, rig limits, gulls/Orville, mix, sky, governor) |
| `test/eigenView`, `lateralView`, `porpoisesView`, `sweeps`, `tracers`, `fieldViz`, `forceOverlay`, `fieldBudget`, `evidenceBadges`, `applicability`, `scorecardBridge` (`.test.ts`) | Instrument logic |
| `test/simFacade.test.ts`, `replay.test.ts`, `appliedControls.test.ts`, `timing.test.ts`, `transport.test.ts`, `e2eLib.test.mjs` | Envelope parsing, pinned layout hash, recording/ghost, hold law, scheduler, seqlock |
| `test/air`, `canard`, `conventions`, `dossier`, `identitySchema`, `prop`, `reference`, `terrain`, `asset` (`.test.ts`) | Data artifacts, UI-independent. `asset` pins the GLB bytes |
| `test/bench.test.ts`, `benchKernels.test.ts`, `benchSuite.ts`, `soak.ts`, `timingSoak.ts` | Bench and soak scripts |

- **e2e:** `run.mjs` (digest identity, human-key, QoS rows; needs console stages `sim-ready`/`sim-terminal`, `run.mjs:83-108`), `boot.mjs`, `serve.mjs`, `lib.mjs`, `bench.mjs`, `photoExport.mjs` (pins I → PNG at `?demo=1`).
- **Need wasm:** the `WF_PKG` LIVE blocks in `simFacade.test.ts:560-620`, `replay.test.ts:268-331`, `resultsCard.test.ts:111-143`. `[INFERENCE]` they need a Node/CJS build, not `npm run wasm`'s web target. `e2e/run.mjs` and `e2e/bench.mjs` need the built `dist/` plus Chrome.

## UX defect table

| Defect | Evidence | User impact |
|---|---|---|
| Default view not flyable; attract shows a parked Flyer | `applyPose.ts:30-43`, `flyerScene.ts:695-697`, `main.ts:521,582` | First impression is a menu over a static scene |
| Real sim needs `?sim=1&mode=human` | `main.ts:272-274,521` | Shared or typed `?sim=1` gives an unflyable mode |
| No pause, time-scale, or on-screen flight control; restart and sound are keys only | `protocol.ts:255-256`, `hudDials.ts:229-247`, `flyerScene.ts:387-418`, `main.ts:566` | Touch users can fly but cannot restart |
| `I` is double-bound | `main.ts:595` vs `instruments.ts:674`; `flyerScene.ts:271` vs `menu.ts:126` | Toggling instruments downloads a PNG |
| `J` is advertised but unbound | `menu.ts:128`; no `KeyJ` in `src` | Dead instruction |
| 11 instrument rows always on screen; header looks clickable but is not | `instruments.ts:530-543,625-642`, `index.html:367-376` | Clutter and a false affordance |
| Clutter: 7 dials/levers + 11 rows + 8-line help + 6 camera buttons + 2 banners; up to 29 readouts | `hudDials.ts:216-250`, `flyerScene.ts:263-273` | Scene is small in the frame |
| Most instrument tiles are fabricated | `instruments.ts:127,200,272,347,494` | Misleading "instruments" |
| Lessons and Sweeps advance per frame; Lessons shows no lesson text | `instruments.ts:361-403,447-448` | Flicker, no teaching value |
| Attract dials read 24 mph and 1025 rpm on a parked aircraft with 350 rpm props | `flyerScene.ts:723-728` vs `applyPose.ts:34` | Contradictory readings |
| QoS badge never visible; `#wf-qos-badge` id never assigned | `main.ts:635-639`, `index.html:358-363,424` | Degradation is silent; photo CSS is dead |
| Photo mode keeps help card, cam toolbar, instruments | `index.html:418-426` | "HUD-free" plate is not HUD-free |
| Overlaps: journey caption over the dial panel; instrument view over the results card | `index.html:43-61,152-175,329-337,386-391` | Dials and results partly hidden |
| Watch modes show pilot instructions | `flyerScene.ts:263-272`, `gauges.ts:264-265`, `main.ts:449-452` | "hold her steady" with no control |
| Menu offers known non-flying runs | `protocol.ts:186-191`, `menu.ts:107-117`, `README.md:70-74` | Most choices end on the rail |
| Flight-4 mission capped at 20 s vs 59 s history; target shown only after the run | `protocol.ts:181`, `flights.ts:31-66`, `main.ts:354-366` | Goal is unreachable and invisible in flight |
| After a crash: frozen frame, jargon, no restart or menu button | `simClient.ts:359`, `main.ts:369-391`, `resultsCard.ts:136-157` | Dead end |
| Challenge buttons do not launch; descriptions are hover-only | `main.ts:136-149` | Two-step and invisible on touch |
| Human flight starts on wasm load | `main.ts:325-328` | No ready gate |
| Pilot Eyes pointer lock freezes `clientX/Y`, so drag steering dies `[INFERENCE]` | `flyerScene.ts:300-305`, `main.ts:497-510` | Cockpit view cannot be steered by mouse |
| Mobile: dial panel ≈824 px, scaled 0.72 at ≤900 px; no `touch-action` | `hudDials.ts:223`, `index.html:43-61,319-327` | `[INFERENCE]` overflows phones; touch drags may be hijacked |
| Scene built twice at boot in sim mode; debug global left in | `main.ts:311,527-528`, `flyerScene.ts:106-111` | Slower load, leftover debug handle |