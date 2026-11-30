# Kitchen Studio

Interactive 3D commercial kitchen digital twin across five canonical
archetypes (`mall-qsr-v1`, `freestanding-qsr-v1`, `fast-casual-v1`,
`michelin-brigade-v1`, `catering-commissary-v1`), backed by the shared
clock-free 21-crate FrankenSim WASM kernel (`StudioKitchenKernel`) with
What-If scenario controls, split-screen trajectory diffing, Thermal IR /
Airflow / Collision overlays, and 48 kHz psychoacoustic synthesis.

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
| Live full-kitchen coupled thermodynamics, GRI-Mech 3.0 gas vs 25 kHz induction, Heskestad/MUA capture, Gosney-Olama walk-in infiltration, Peng-Robinson R-448A/R-744 cycles, ISO 7243 WBGT, Q32 i128 conformal walk-in bounds, betting e-process, Planck blackbody RGB & 48 kHz ISO 532-1 sound (`Core Solve [WASM]`) | **core solve** (`StudioKitchenKernel` in shared `../kitchen-lab/public/live/wasm-pkg/fs_kitchen_engine_bg.wasm`, verified `TIME_CALLS=NONE`, `fallback_mask() == 0`) | `../kitchen-lab/engine-kitchen/src/studio_kernel.rs`, `src/sim/StudioWasmBridge.ts`, `src/sim/PhysicsModel.ts` | `fs-gas`, `fs-em`, `fs-airflow`, `fs-porous`, `fs-multiphase`, `fs-ports`, `fs-thermochem`, `fs-matdb`, `fs-material`, `fs-surrogate`, `fs-eproc`, `fs-render`, `fs-modal`, `fs-aeroac`, `fs-psycho`, `fs-blake3`, `fs-qty`, `fs-math` |
| Split-screen What-If comparison & OOD escalation | **core solve** when `StudioWasmBridge` is ready; **in-app model** (`SurrogatePackEvaluator.ts`) when WASM is unavailable (honestly badged in HUD) | `src/controls/ComparisonEngine.ts`, `src/controls/WhatIfPanel.ts`, `src/controls/SurrogatePackEvaluator.ts` | same as above via `StudioKitchenKernel` |
| Crew aisle kinematics, clearance sampling & replay interpolation | **in-app model** (deterministic seeded LCG + shortest-arc quaternion SLERP over `fldt.catering.sim_replay.v2`) | `src/sim/PhysicsModel.ts`, `src/sim/ReplaySchema.ts`, `src/three/StaffAnimator.ts` | — |
| Canonical 3D Blender glTF 2.0 scenes, GPU instancing, overlays & HUD | **scripted** presentation driven by live WASM hot/cold/hood temperatures, `fs-render` Planck `hot_glow_rgb`, and `fs-airflow` plume velocity / MUA backdraft state | `loaders/kitchenAssetLoader.mjs`, `src/three/ThreeStudioScene.ts`, `src/three/Overlays.ts`, `src/ui/InspectorPanel.ts` | — |

## Commands

```bash
cd apps/kitchen-studio
npm run lint          # tsc --noEmit
npm test              # 16 unit + replay + What-If + Law V-L16 tests
npm run test:wasm     # 3 live 21-crate StudioKitchenKernel WASM tests
npm run build         # production Vite bundle
npm run test:e2e      # desktop / tablet / mobile Chromium verification
npm run test:whatif   # 5x2 canonical GLB memory + What-If + Comparison + OOD E2E
```
