# FrankenSim Kitchen Web (`apps/kitchen-web`)

Interactive 3D commercial-kitchen explainer and pre-operational design-screen web app (`frankensim.org/kitchen-lab`).

> **Scope & Origin Disclosure (Operating Rule 2 / Bead `.4`)**
>
> All live interactive widgets in `apps/kitchen-web` execute **deterministic in-app TypeScript models** (`src/sim/*.ts`) in the browser and Web Workers — this app does **not** load a Rust WebAssembly physics crate at runtime. `src/sim/physicsKernels.ts` ports the four standalone Rust WASM engines from `apps/kitchen-lab` (`engine-stove`, `engine-oven`, `engine-walkin`, `engine-carrier`) and is tested for parity against them. Outputs are pre-operational design screens, not regulatory HACCP certification.

## Where each part comes from

| Subsystem | Origin | Where |
| --- | --- | --- |
| Pan searing, combi oven, walk-in cooler & delivery carrier kernels | `in-app model` (TypeScript port parity-checked against `apps/kitchen-lab` WASM engines; fitted `GORDON_TAYLOR_K_FITTED = 4.6` and `FAT_PROPS` explicitly marked fitted) | `src/sim/physicsKernels.ts`, `src/sim/carrierFastEstimate.ts` |
| Service rush, catering morning, commissary week, cool-down, hot-hold, pot boil, hood capture & crew crowding simulations | `in-app model` (deterministic TypeScript + Web Workers, zero `Math.random`) | `src/sim/*.ts`, `src/sim/*.worker.ts` |
| 3D kitchen architecture, equipment, brigade figures & charts | `display only` (Three.js scene & SVG/Canvas charts driven by `src/sim/` state) | `src/three/*.ts`, `src/main.ts` |
| Presets & exemplar kitchen plans | `scripted` (data & scenario inputs) | `src/sim/exemplars.ts` |

## Commands

```bash
cd apps/kitchen-web
npm run typecheck   # tsc --noEmit
npm run test        # tsc --noEmit && bun test src/sim/*.test.ts src/three/**/*.test.ts
npm run build       # tsc --noEmit && vite build
```
