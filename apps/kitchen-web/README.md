# FrankenSim Kitchen Web (`apps/kitchen-web`)

Interactive 3D commercial-kitchen explainer and pre-operational design-screen web app (`frankensim.org/kitchen-lab`).

> **Scope & Origin Disclosure (Operating Rule 2 / Bead `.4`)**
>
> `apps/kitchen-web` loads the compiled 21-crate FrankenSim Rust/WASM physics runtime (`public/wasm/kitchen-engine/fs_kitchen_engine_bg.wasm`: `KitchenTwinSim` + `StudioKitchenKernel`, plus `public/wasm/kitchen-run/fs_kitchen_run_bg.wasm`) at startup and routes the **Stove** (`#stove`), **Oven** (`#oven`), **Cold Chain** (`#cold`: walk-in cooler + insulated delivery carrier), and **5-kitchen Fleet Matrix** (`[data-fleet-body]`) through compiled Rust/WASM (`data-engine="rust-wasm"`), with deterministic TypeScript models (`src/sim/physicsKernels.ts`) serving as immediate initializers / fallback if WebAssembly is unavailable. The tomato sauce comparison sends each trial to `kitchen-run` in a worker. The other interactive chapters (walk-in week, chili cool-down, hot-hold, pot boil, hood capture, service rush, catering morning, commissary week, crew crowd) run deterministic in-app TypeScript models (`src/sim/*.ts`) in the browser and Web Workers. Outputs are pre-operational design screens, not regulatory HACCP certification.

## Where each part comes from

| Subsystem | Origin | Where |
| --- | --- | --- |
| Pan searing (`#stove`), combi oven (`#oven`), cold chain (`#cold`: walk-in cooler + delivery carrier), and 5-kitchen fleet comparison matrix | `core solve` (compiled 21-crate FrankenSim Rust/WASM `KitchenTwinSim` + `StudioKitchenKernel` loaded from `public/wasm/kitchen-engine/`, with deterministic TypeScript fallback in `src/sim/physicsKernels.ts` & `src/sim/exemplars.ts` before WASM resolves) | `src/sim/wasmBridge.ts`, `src/sim/wasmLiveDrivers.ts`, `src/three/stoveLab.ts`, `src/three/ovenLab.ts`, `src/three/coldChainLab.ts`, `src/main.ts` |
| Stove, oven, walk-in & carrier fallback kernels + fast-estimate table | `in-app model` (separate TypeScript models with fitted `GORDON_TAYLOR_K_FITTED = 4.6` and `FAT_PROPS`) | `src/sim/physicsKernels.ts`, `src/sim/carrierFastEstimate.ts` |
| Tomato sauce cooling (`#pan-study`) | `core solve` via `kitchen-run` WASM, one pan per request | `src/sim/panStudy.worker.ts` and `crates/fs-cli/src/kitchen_cooling.rs` |
| Service rush, catering morning, commissary week, chili cool-down, hot-hold, pot boil, hood capture & crew crowding simulations | `in-app model` (deterministic TypeScript + Web Workers, zero `Math.random`) | `src/sim/*.ts`, `src/sim/*.worker.ts` |
| 3D kitchen architecture, equipment, brigade figures & charts | `display only` (Three.js scene & SVG/Canvas charts driven by Rust/WASM and `src/sim/` state) | `src/three/*.ts`, `src/main.ts` |
| Presets & exemplar kitchen plans | `scripted` (data & scenario inputs) | `src/sim/exemplars.ts` |

## Compare two cold-chain trials

Open **Cold chain** and choose **Pause**, then **Reset the cooler**. At the
first 15-second sample, note the heat entering at the door. Switch on the
strip curtain. The clock restarts at the same sample with the other inputs
held fixed. Use **+15 s** to follow a paused trial. The door setting is the
fraction of each hour open, from 0 to 33 minutes. Each refrigeration system
uses its own compressor displacement. Cycle COP precedes frost and thermostat
derating. The air peak and the pan centre are separate readings.

Switch to **Delivery box** to follow an independent load packed at 84 °C.
The times mark the first observations of crispness at or below 35% and food
temperature below 135 °F. An unseen event has no elapsed time. **Fast estimate**
compares against a separate TypeScript table from packing. The displayed
errors compare the table with its own model. Its range checks and three-hour
horizon also apply when the live run uses Rust.

The chapter runs the Rust engine in `src/sim/coldChain.worker.ts`. Without
WebGL, the chart and controls still work. Without the worker or its engine,
both trials restart in the labelled TypeScript fallback. It uses 85 °C pans
in 3.3 °C air, while the Rust model starts at 65 °C and 2.5 °C. Only Rust
offers the curtain and refrigeration choices. The billing module loads
independently. Treat all results as design comparisons.

The chili cooling (`#cool`) and hot holding (`#hold`) chapters use their
own TypeScript workers. Their charts, controls and readings still work
when the browser cannot start the 3D view. The same applies to the weekly
schedule (`#week`), lunch rush (`#rush`), catering morning (`#morning`),
crew size (`#crowd`), two kitchens (`#pair`), equipment purchases (`#kit`)
and oven outages (`#trip`). The animation and camera feeds need WebGL.

## Replay a tomato sauce cooling trial

At `#pan-study` choose a pan and one of the three setups, then **Run this pan**.
The [measured values](../../data/kitchens/references/fpt-2013-pan-cooling/fpt2013-tomato-sauce-pans.json)
come from [Roberts et al., Table 2](https://www.foodprotection.org/publications/food-protection-trends/archive/2013-01cooling-of-foods-in-retail-foodservice-operations/).
Compare the probe with the simulated centre. The engine applies the two
time limits to the warmest point. Each clock starts at its own 57.2 °C
crossing. A missing time means the model did not reach a threshold in
24 hours after loading. The displayed basis comes from the current run.
The checked-in browser engine and a freshly built CLI can differ. Keep
the report along with its request when comparing builds. The historical
grade files supply setup values only.

The [reference inputs](../../crates/fs-cli/tests/kitchen_cooling_grade.rs)
assume 85 °C sauce, 80% humidity and fixed room temperatures. The air
speeds were fitted to the 2-inch pans. For the ice bath the insert
contains 7.6 L of ice at an assumed 0.55 kg/L and 3.8 L of water.
The download uses the public mall kitchen for the surrounding schedule.
Run `frankensim kitchen-run <request.json> <output-directory>` and compare
`cooling.runs[0]` in `kitchen_run.json` with the downloaded report.

## Compare monthly bills

In **All five kitchens**, enter a monthly demand charge in USD per kW and
choose **Compare bills**. The browser runs `kitchen-run` and `kitchen-whatif`
on the five public reference schedules. The demand charge changes, while
the equipment, operating days and other rates stay fixed. The gas, induction
and summer scenarios control the heat-load table separately.

The page fetches the reference requests on the first comparison. The rate
stays on the device. Download a row's request and changes to repeat the
comparison in Kitchen Lab, or open its HTML report. A missing schedule or
unavailable solver leaves the bill unavailable.

For a private preview, place the [Lab's offline download](../kitchen-lab/README.md)
named `kitchen-offline.html` beside the built `index.html`. Serve the directory
on `127.0.0.1` and add `?local-lab` before the address fragment. **Open in Lab**
then loads the selected request and rate change in a separate tab. Choose
**Run** there to repeat the comparison. The link uses the current tab's
in-memory files. Changing the demand charge invalidates earlier links.
Downloaded requests and changes still work independently.

## Commands

```bash
cd apps/kitchen-web
npm run typecheck   # tsc --noEmit
npm run test        # tsc --noEmit && bun test src/sim/*.test.ts src/three/**/*.test.ts
npm run build       # tsc --noEmit && vite build
```
