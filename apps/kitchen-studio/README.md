# Kitchen Studio

Interactive 3D commercial kitchen digital twin across five canonical
archetypes (`mall-qsr-v1`, `freestanding-qsr-v1`, `fast-casual-v1`,
`michelin-brigade-v1`, `catering-commissary-v1`), backed by the
clock-free 21-crate FrankenSim WASM kernel (`StudioKitchenKernel`) with
What-If scenario controls, split-screen trajectory diffing, heat map
(thermal infrared) / air flow / collision overlays, and 48 kHz psychoacoustic
synthesis.

## Regulatory Scope (Non-Waivable)

> **PreOperationalDesignScreen / NoRegulatoryCertification**
>
> All thermal, cooling, ventilation, demand, and ergonomic outputs are
> pre-operational engineering design screens computed from first-principles
> physics. They are not regulatory HACCP certification, health-department
> variance approval, NSF/UL certification, or a substitute for calibrated
> physical probe verification.

## Origin of Each Subsystem

Each subsystem is classed as **core solve** (a FrankenSim crate advances or
solves it), **in-app model** (app TypeScript equations advance it), or
**scripted** (geometry placement, camera presets, or UI chrome):

| Subsystem | Origin | Where | FrankenSim crates called |
| --- | --- | --- | --- |
| Live full-kitchen coupled thermodynamics, GRI-Mech 3.0 gas vs 25 kHz induction, Heskestad/MUA capture, Gosney-Olama walk-in infiltration, Peng-Robinson R-448A/R-744 cycles, ISO 7243 WBGT, Q32 i128 walk-in estimate for one load (see below), betting e-process, Planck blackbody RGB & 48 kHz ISO 532-1 sound (`Core Solve [WASM]`) | **core solve** (`StudioKitchenKernel` in `public/wasm-pkg/fs_kitchen_engine_bg.wasm`) | `../kitchen-lab/engine-kitchen/src/studio_kernel.rs`, `src/sim/StudioWasmBridge.ts`, `src/sim/PhysicsModel.ts` | `fs-gas`, `fs-em`, `fs-airflow`, `fs-porous`, `fs-multiphase`, `fs-ports`, `fs-thermochem`, `fs-matdb`, `fs-material`, `fs-surrogate`, `fs-eproc`, `fs-render`, `fs-modal`, `fs-aeroac`, `fs-psycho`, `fs-blake3`, `fs-qty`, `fs-math` |
| Split-screen What-If comparison | **core solve** when `StudioWasmBridge` is ready; **in-app model** (`SurrogatePackEvaluator.ts`) when WASM is unavailable (the HUD then shows `Page Model [Not Validated]`) | `src/controls/ComparisonEngine.ts`, `src/controls/WhatIfPanel.ts`, `src/controls/SurrogatePackEvaluator.ts` | same as above via `StudioKitchenKernel` |
| Crew aisle kinematics, clearance sampling & replay interpolation | **in-app model** (station-to-station paths + shortest-arc quaternion SLERP over `fldt.catering.sim_replay.v2`) | `src/sim/PhysicsModel.ts`, `src/sim/ReplaySchema.ts`, `src/three/StaffAnimator.ts` | — |
| Canonical 3D Blender glTF 2.0 scenes, GPU instancing, overlays & HUD | **scripted** presentation driven by live WASM hot/cold/hood temperatures, `fs-render` Planck `hot_glow_rgb`, and `fs-airflow` plume velocity / MUA backdraft state | `loaders/kitchenAssetLoader.mjs`, `src/three/ThreeStudioScene.ts`, `src/three/Overlays.ts`, `src/ui/InspectorPanel.ts` | — |

### Floor plan and clearance

Studio reads each GLB's `.scene3d.v1.json` for fixture poses, bounds,
door sweeps and standing positions. The matching `.fsim.json` supplies
nameplate loads and fuel types. The crew follows scripted routes between
those stations. Speed racks stay where the scene places them.

**MIN CLEAR** is the smallest current gap between a cook's torso and a
wall, another cook or equipment spanning the 0.3–1.2 m height band.
It uses axis-aligned world bounds and estimates the reach of opening
doors from the full swept areas shown in Collision mode. A negative
number indicates overlap in this model. Hands and carried items can
extend beyond the torso. This estimate cannot establish safe egress.

### Walk-in estimate

The page gives no pass or fail for food safety and no verdict on a cooling
schedule. An estimate covers one isolated load of pans, and the page shows the
pan count, depth, entry temperature, door time and evaporator capacity it
belongs to. The packaged engine (snapshot schema 2) does not report those inputs
or whether a cooling stage ended, so with it the page says that the estimate is
unavailable. Without the engine the page draws an illustration from its own
formulas, which nobody compared with a measurement.

### Cookline and upper-zone heat stress

In the live WASM engine, the cookline and upper-zone sensors share the
inlet vapor pressure during sensible heating. Each solves for its own
globe and natural wet-bulb temperatures using the local airflow, air
temperature and radiation estimates. The two WBGT readings can be less
than 1.2 °C apart. What-If uses the same calculation without advancing
the live kitchen. The zone estimates omit added moisture from cooking.
The TypeScript fallback still uses a reduced heat estimate.

### Browser engine

Studio and Kitchen Lab share the Rust crate in `../kitchen-lab/engine-kitchen`.
For Studio, build that crate using `--release --locked --lib --no-default-features
--target wasm32-unknown-unknown`. This omits the four interactive Lab rigs
from the JavaScript exports. Generate the web bindings with `wasm-bindgen`
0.2.128 and optimize the resulting WASM with Binaryen 125 using
`-Oz --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext
--enable-mutable-globals --enable-reference-types`. Vite serves and copies
`public/wasm-pkg/` directly. The default build still exports `KitchenTwinSim`
for Lab.

## Commands

```bash
cd apps/kitchen-studio
npm run lint          # tsc --noEmit
npm test              # unit, replay and What-If tests
npm run test:wasm     # live StudioKitchenKernel WASM tests
npm run build         # production Vite bundle
npm run serve:native  # serve this build and the local validator together
npm run test:e2e      # desktop / tablet / mobile Chromium verification
npm run test:whatif   # 5x2 canonical GLB memory + What-If + Comparison + OOD E2E
```

## Timeline and local validation

The 180-second rush runs at 60 Hz. Each display frame advances at most
50 ms of elapsed time at the selected speed, so playback can slow down
on a busy device. Seeking backward replays the elapsed steps using their
original controls. Playback continues from that point with the controls
currently selected. Stepping past 03:00 starts a fresh rush. Audio
playback is independent of the timeline.

If a walk-in scenario falls outside the model range, Compare shows
**Unavailable** for its peak and the difference. The comparison API
returns `null` for that peak, its pass/fail verdict and the difference.
Independent estimates such as cooling demand remain visible.

In What-If, **Download .fsim** saves the proposed cookline thermal study
for the selected fuel, firing level and climate. It uses illustrative
geometry and material references. To check its structure, run
`npm run build` and `npm run serve:native`, open the printed local URL
and choose **Validate cookline project**. Set `FSIM_NATIVE_BIN` to the
frankensim executable if it is outside the workspace target directories.
This invokes `frankensim --json validate`. It checks project structure
only. The live simulation continues to display its own source.
