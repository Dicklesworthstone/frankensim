# Kitchen Lab

Interactive browser workbench for four commercial kitchen physics laboratories
(Stovetop Sear & Boiling, Combi Oven & Yeast Baking, Walk-In Cooler BTU Wall &
Refrigeration, and Insulated Carrier & Knife Cutting), backed by a live
clock-free Rust/WASM kernel (`fs-kitchen-engine`) compiled from 21 FrankenSim
crates with an optional native `frankensim` loopback bridge.

## Regulatory Scope (Non-Waivable)

> **PreOperationalDesignScreen / NoRegulatoryCertification**
>
> All thermal, cooling, pasteurization, holding, ventilation, and energy
> outputs are pre-operational engineering design screens computed from
> first-principles models. They are not regulatory HACCP certification,
> health-department variance approval, NSF/UL certification, or a substitute
> for calibrated physical probes.

## Origin of Each Subsystem

Each subsystem is classed as **core solve** (a FrankenSim crate advances or
solves it), **in-app model** (app TypeScript/JS equations advance it), or
**scripted** (presets, camera/lighting, or UI chrome):

| Subsystem | Origin | Where | FrankenSim crates called |
| --- | --- | --- | --- |
| Live 4-lab thermal, EM, combustion, porous baking, refrigeration, airflow, cutting & 48 kHz acoustics (`Core Solve [WASM]`) | **core solve** (clock-free `wasm32-unknown-unknown` binary `public/live/wasm-pkg/fs_kitchen_engine_bg.wasm`, verified `TIME_CALLS=NONE`, `fallback_mask() == 0`) | `engine-kitchen/src/lib.rs`, `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | `fs-system`, `fs-ports`, `fs-matdb`, `fs-material`, `fs-thermochem`, `fs-porous`, `fs-multiphase`, `fs-conduction`, `fs-convection`, `fs-airflow`, `fs-em`, `fs-gas`, `fs-solid`, `fs-mbd`, `fs-surrogate`, `fs-eproc`, `fs-render`, `fs-modal`, `fs-aeroac`, `fs-psycho`, `fs-blake3` |
| Lab 4 insulated carrier 4D fast-estimate table & full-model fallback | **in-app model** (2,464-node 4D multilinear table over vent/mass/ambient/food-T with range & 16-corner horizon-cliff refusal delegating to the full ODE; error bound empirically measured over 3,000 unseen draws) | `public/live/physics-kernels.mjs` (Rust parity mirror in `engine-carrier/src/lib.rs`) | — |
| Worker JS fallback when WASM fails to instantiate (`In-App Worker [Fallback]`) | **in-app model** (explicitly badged in HUD; never labeled `Core Solve [WASM]` unless a callable `step_frame()` export is probed) | `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | — |
| Optional native `.fsim` validation loopback | **core solve** when a compiled `frankensim` binary is present; honest HTTP `503` otherwise | `tools/serve-native-kitchen.mjs` | `fs-cli` (`frankensim`) |
| 3D lab props, camera presets, HUD layout, and WebGL presentation | **scripted** (emissive glow and vapor plume velocity/spillage curl are driven by live `fs-render` Planck RGB and `fs-airflow` plume telemetry) | `src/three/LabStudioScene.ts`, `src/ui/LabHud.ts` | — |

## Commands

```bash
cd apps/kitchen-lab
npm run lint          # tsc --noEmit
npm test              # 10 unit + kernel parity + loopback server tests
npm run test:wasm     # 5 live 21-crate WASM physics & BLAKE3 determinism tests
npm run build         # production Vite bundle + fingerprinted live/ worker dir
npm run test:e2e      # desktop / tablet / mobile Chromium verification
npm run serve:native  # optional local loopback server on 127.0.0.1:4199
```
