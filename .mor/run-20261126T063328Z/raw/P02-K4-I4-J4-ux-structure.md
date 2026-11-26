RESULT_STATUS: MATERIAL_INCREMENT

## WHAT I CHECKED
Path prefixes: `W` = `apps/wright-flyer`, `P` = `apps/pocket-watch`, `K` = `crates/fs-flyer-wasm/src`. Nothing was executed.

- **Flyer page:** read `W/src/{main,menu,input,flyerScene,hudDials,gauges,camera,capability,hud,journey,challenges,landingScore}.ts`, `W/src/sim/{protocol,humanControls,snapshotView,resultsCard,appliedControls}.ts`, `W/src/sim/{engineFacade,simWorker,simClient}.ts:1-300`, `W/src/airframe/{pose,applyPose}.ts`, `W/src/instruments.ts:1-133`, `W/src/lessons.ts:1-128`, `W/src/missions/flights.ts`, `W/index.html`, `W/test/menu.test.ts`, `W/{package.json,vite.config.ts,vercel.json,tsconfig.json}`.
- **Kernel:** read `K/system.rs:1-63,296-473,1379-1843,2151-2242` and `K/lib.rs:484-883`.
- **Chronometer:** read `P/index.html`, `P/README.md`, `P/cloudflare/*`, `P/package.json`, `P/src/main.ts:1-333,995-1081,1547-1573`.
- **Greps:** test and e2e imports and pinned symbols; `touch-action`, `pointer: coarse`, `isPrimary`, `KeyJ` in the flyer; control terms in `data/wright-flyer` and `crates/fs-flyer`.

## CANDIDATE CLAIMS

**UX-1 · observation — the kernel takes surface positions; the page sends lever force, and "neutral" is undefined for the page.**
- Statement: `set_controls` clamps canard to ±0.55 rad and warp to ±0.148 rad (`K/lib.rs:829-852`); the boundary copies both to the aero port (`K/system.rs:723-724`, `:1627-1628`). The page's `toPhysical` emits ±220 N (`W/src/sim/humanControls.ts:13,26-31`, pinned `W/test/humanControls.test.ts:24-53`). The card starts the canard at a trim deflection (`K/system.rs:381`) that the snapshot does not echo, and the page opens runs by sending zero (`W/src/main.ts:325-328`).
- Scope: the `FlyerDynamicAircraft` path only. Inference: 220 N read as radians clamps to full deflection; a zero command is a step away from trim.
- Assumptions: none.
- Defeater check: an actuator accepting force, or a delta-about-trim input. Not in `K/lib.rs:785-877`. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Reversal: such an export appears. Materiality: high. Uncertainty: low (static reading).

**UX-2 · observation — the kernel snapshot carries no outcome, no control echo and no tick.**
- Statement: `FlyerDynamicSnapshot` has no phase word, applied canard or warp, gust, mass or damage (`K/system.rs:1428-1483`, JSON `:1793`), and the module declares zero terminate-on-contact (`:27`). Time is `time_s`; the page derives `tick/120` (`W/src/sim/snapshotView.ts:185`, `captions.ts:72,96,100`, `resultsCard.ts` `computeKpis`). `advance` throws on solver refusal (`K/lib.rs:860-870`). The class has no reset (`:785-877`).
- Inference: end-of-run classification is a page rule unless the engine exports one.
- Defeater check: a terminal flag elsewhere in the export. Not found in `K/lib.rs:785-877`. NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Reversal: an exported classification. Materiality: high. Uncertainty: low.

**UX-3 · observation — the kernel path has one fixed launch scenario and no exported pilot.**
- Statement: the card starts at rest, props at trim speed, throttle 1.0, 12.07 m/s wind, 18.288 m rail (`K/system.rs:344-383`). `new()` takes no arguments (`K/lib.rs:793`); the page scenario uses 11 m/s and 18.3 m (`W/src/sim/protocol.ts:168-183`). Site is `new()` or `huffman_catapult()` (`K/lib.rs:802`).
- Inference: gust-seed missions, assist and the historical pilot have no kernel counterpart. The December 17 test steers pitch with a fixed-gain damper that is not exported (`K/system.rs:2176-2183`).
- Defeater check: other constructors. Only `skid_landing_sandbox` (`K/lib.rs:811`). NONE_IDENTIFIED_AFTER_BOUNDED_CHECK.
- Reversal: new constructors or a pilot export. Materiality: high. Uncertainty: low.

**UX-4 · design_option — fly-first page with two single-axis controls (recommended).**
- Need: fly within one tap, without a manual (success criterion; E029).
- Mechanism: the entry constructs the engine and draws its step-0 state as the opening scene; nothing steps until FLY. Two always-visible spring-centred position controls: LEFT is the hip cradle (warp, rudder drawn at 2.5×; `data/wright-flyer/flyer-reference.json:191-199`); RIGHT is the canard lever. Each accepts thumb, mouse and the existing key slew (`W/src/input.ts:44-67`).
- Constraints: two axes only; no throttle, brake or independent rudder (same reference; card holds throttle 1.0). Both pointers must be admitted (drop `isPrimary`, `W/src/main.ts:498,509`). `touch-action` belongs on the pads only; the flyer has none today (grep). The lever indicator should show the engine clamp (0.55 rad), not the rig's 30° stop (`W/src/gauges.ts` `CANARD_STOP_RAD`).
- Cheapest prototype: two pure functions and a pointer adapter, driven headless with touch emulation.
- Breakpoints: kernel slower than the display rate → labelled slow motion (precedent `P/index.html:604`); pads cover the aircraft in short landscape → shrink.
- Promotion threshold: automated first visit at 1366×768 and 390×844 reaches a first step in one tap, with both thumbs in the applied trace.
- Retirement threshold: touch traces show dropped simultaneous pointers or an occluded aircraft.
- HYPOTHESIS (visitor who has not read the README, E022): two labelled controls explain themselves. HYPOTHESIS: one sentence plus the controls is enough (A3).

**UX-5 · design_option — same page, one drag anywhere (fallback).**
- Mechanism: the existing relative 2-D drag, dx → warp, dy → canard, springing back (`W/src/input.ts:86-131`), made touch-safe.
- Constraint (deductive): one pointer couples both axes on any diagonal drag.
- Cheapest prototype: smallest change; `cradleFromPointer` is already pinned (`W/test/input.test.ts:132-164`).
- Promotion: one-thumb first-visit pass passes. Retirement: prototype traces show warp drifting during pitch corrections.
- HYPOTHESIS: fine with a mouse, poor with a thumb. The tree holds no data to decide (E022), so UX-4 versus UX-5 rests only on the coupling argument.

**UX-6 · design_option — chronometer workbench (top bar, tool rail, tabbed inspector, coach). Not recommended.**
- Mechanism: copy the chronometer layout (E023; `P/index.html:170`, `:733-743`).
- Need and constraints: the chronometer rail holds 8 tools and 3 actions; the Flyer has one verb, and the kernel supplies no flow field, eigenmodes or strip loads.
- Cheapest prototype: static markup over the scene.
- Promotion: more than two disclosure groups are needed on first visit. Retirement: fewer than three panels of engine content.
- The owner asked for deploy parity, not layout parity (E029); reading the layout as evidence of fit would be overreach.

**UX-7 · design_option — watch a computed pilot, then take over. Defer.**
- Mechanism: the opening scene flies under an engine controller; a button swaps to human input.
- Constraints: needs an exported controller with declared gains (rule 2, E001). The SimLoop pilot is out of scope and ends on the rail (E003).
- Cheapest prototype: export the test damper behind a flag, 12 s headless.
- Promotion: ten seconds of stable computed flight and a flyable handoff state. Retirement: the damper cannot fly the sourced configuration; the honest opening is then UX-4 with a no-launch card.

**UX-8 · recommendation — first five seconds.**
- Statement: show the Flyer in its step-0 pose (replaces the keyframe loop, E009), one sentence naming the two controls, and FLY.
- Hidden until asked: modes, key list, origin table, telemetry, instruments, other cameras, replay, photo, ledger.
- Supporting: the current first frame is a 12-button modal over a parked airframe (E024; `W/src/main.ts:45-208`). The chronometer shows three steps and two buttons (`P/index.html:733-743`).
- Attributed value: the honesty rule (E013) binds displayed values, so the origin disclosure may sit behind a control.
- Cost and reversibility: low; reversible. Alternatives: UX-6. Reversal: visitors cannot find the model disclosure.
- Acceptance: at most one button and two controls are visible before the first step. HYPOTHESIS: airspeed, height and time suffice as readouts.

**UX-9 · recommendation — honest ending in one action.**
- Statement: the end card shows engine-supplied facts and one button, FLY AGAIN (a new instance, since there is no reset).
- Engine can supply: distance, time, rail-exit airspeed, peak lift and thrust, skid contact and slide distance, and `used_weissinger_bemt` (shows whether the lattice or the fixed-coefficient closure ran, F2).
- Readouts: airspeed, altitude, time, prop speed (rpm via the 23:8 ratio), attitude, lift/drag/thrust totals, contact forces, ledger residual and entropy. Every tile in E008 can go.
- Not computable in the page: lift shortfall against weight, because mass is card-only (`K/system.rs:2156-2157`).
- Crashes: the page must declare its stop rule as display-only (the kernel models no wing strike, F3). Boot or solver failure: one sentence, as the chronometer does (`P/src/main.ts:125`), replacing the silent attract fallback (E024; `W/src/main.ts:705`).
- Alternatives: today's jargon cards (`W/src/sim/snapshotView.ts` `phaseBanner`). Reversal: an exported shortfall or classification.
- Acceptance: every number on the card traces to a snapshot field.

**UX-10 · recommendation — module map.**
- Keep (engine-agnostic): `airframe/{parametricAirframe,pose}.ts`, `camera.ts`, `terrainMesh.ts`, `sky/atmosphere.ts`, `dressing*.ts`, `figure*.ts`, `postfx.ts`, `qos.ts`, `audio.ts`, and the quantiser half of `input.ts`.
- Rewrite: `sim/*` (SimLoop payload, digest, 220 N), `flyerScene.ts` (scene glued to HUD and `SimSnapshot`), `gauges.ts`/`hudDials.ts` (five dials, `PhaseWord` coupling), `main.ts`, `index.html`, `menu.ts`.
- Retire: `instruments.ts`, its eight view modules, three evidence modules, `lessons.ts`, `journey.ts`, `challenges.ts`, mission seeds, landing bands (`W/README.md:84-85`), `scriptedState` (`W/src/airframe/applyPose.ts:30-43`).
- Tests that exercise retirement (15 files): eigenView, lateralView, porpoisesView, sweeps, tracers, fieldViz, forceOverlay, evidenceBadges, applicability, scorecardBridge, lessons, menu, challenges, missions, landingScore.
- Tests pinning the rewrite (about 8): simFacade, replay, resultsCard, snapshotView, captions, appliedControls, humanControls, gauges.
- Cost: under RULE 1 (E001), retiring means unreachable first; deletion needs the owner's list. Acceptance: no retired module is imported.

**UX-11 · recommendation — new entry, not in-place edits.**
- Supporting: no unit test imports `main.ts`, `flyerScene.ts`, `instruments.ts` or `applyPose.ts` (grep), and `tsc` covers `src` only (`W/tsconfig.json:15`).
- Cost in place: `W/test/menu.test.ts:157-162` pins copy that is false on the kernel path (`W/src/menu.ts:174-175`: "skid contact on landing" not modelled; the attract row), and `humanControls.test.ts` pins 220 N.
- Cost either way: the live e2e scripts bind old console stages and flags (`W/e2e/lib.mjs:100-128`, `photoExport.mjs:109`, `bench.mjs:10`).
- Reversible: yes. Reversal: none foreseen.

**UX-12 · question.** If U2 resolves to a no-launch, which start does the visitor fly: `skid_landing_sandbox` (exported) or an airborne-trim card (native only, `K/system.rs:421-440`)?
- Resolution: U2. Materiality: high.

**UX-13 · question.** Should the engine export applied control positions including trim, and a stop classification, rather than the page declaring them?
- Resolution: a lead decision on the wasm export. Materiality: high.

## NEW EVIDENCE
- `K/lib.rs:785-877`: `FlyerDynamicAircraft` has three constructors, no reset, `dt_s` limited to (0, 0.05] and at most 10,000 steps per call.
- `K/system.rs:27`, `:344-383`, `:421-440`, `:723-724`, `:1627-1628`, `:1793`, `:2156-2157`, `:2176-2183`.
- `P/index.html:102` (boot splash), `:170`, `:604`, `:733-743`.
- `P/src/main.ts:21` (compact breakpoint), `:23` and `:1553-1560` (coach shown once), `:119-129`, `:1001-1010` (pause), `:1050-1060` (reset).
- `P/cloudflare/_headers:1-2`: cache rule only, no COOP/COEP; wasm boots on the main thread (`P/src/main.ts:123`).
- `data/wright-flyer/flyer-reference.json:156-161` (±30° canard is photo-inferred), `:191-199`.
- Greps: no `touch-action`, `pointer: coarse` or `KeyJ` in the flyer; `isPrimary` guards at `W/src/main.ts:498,509`.
- "No throttle in flight, no brakes" appears nowhere in the tree as a historical fact; it rests on the assignment text and the card's constant throttle (`K/system.rs:382`).

## NULL OR BLOCKED RESULT
Competent null checked and refuted for structure. The default URL runs no simulation (E007, E009), the bridge speaks only the SimLoop ABI (UX-1, UX-3), and all 11 instrument tiles lack engine input or invent their quantity (E008). The defects are local only in the pure scene modules, which UX-10 keeps.