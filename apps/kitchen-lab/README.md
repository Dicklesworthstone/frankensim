# Kitchen Lab

Interactive browser workbench for four commercial kitchen physics laboratories
(Stovetop Sear & Boiling, Combi Oven & Yeast Baking, Walk-In Cooler BTU Wall,
Refrigeration & Insulated Carrier, and Knife Cutting & Corridor Aisle MBD),
backed by a live clock-free Rust/WASM kernel (`fs-kitchen-engine`) compiled from
21 FrankenSim crates with an optional native `frankensim` loopback bridge.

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
| Live 4-lab thermal, EM, combustion, porous baking, refrigeration, airflow, cutting & 48 kHz acoustics (`Core Solve [WASM]`) | **core solve** (clock-free `wasm32-unknown-unknown` binary `public/live/wasm-pkg/fs_kitchen_engine_bg.wasm`, verified `TIME_CALLS=NONE`) | `engine-kitchen/src/lib.rs`, `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | `fs-system`, `fs-ports`, `fs-matdb`, `fs-material`, `fs-thermochem`, `fs-porous`, `fs-multiphase`, `fs-conduction`, `fs-convection`, `fs-airflow`, `fs-em`, `fs-gas`, `fs-solid`, `fs-mbd`, `fs-surrogate`, `fs-eproc`, `fs-render`, `fs-modal`, `fs-aeroac`, `fs-psycho`, `fs-blake3` |
| Lab 3 insulated carrier 4D fast-estimate table & full-model fallback | **in-app model** (2,464-node 4D multilinear table over vent/mass/ambient/food-T with range & 16-corner horizon-cliff refusal delegating to the full ODE; error bound empirically measured over 3,000 unseen draws) | `public/live/physics-kernels.mjs` (Rust parity mirror in `engine-carrier/src/lib.rs`) | — |
| Worker JS fallback when WASM fails to instantiate (`JS Conservation Mirror`) | **in-app model** (explicitly badged in HUD; never labeled `Core Solve [WASM]` unless a callable `step_frame()` export is probed) | `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | — |
| Optional native `.fsim` validation loopback | **core solve** when a compiled `frankensim` binary is present; honest HTTP `503` otherwise | `tools/serve-native-kitchen.mjs` | `fs-cli` (`frankensim`) |
| 3D lab props, camera presets, HUD layout, and WebGL presentation | **scripted** (emissive glow and vapor plume velocity/spillage curl are driven by live `fs-render` Planck RGB and `fs-airflow` plume telemetry) | `src/three/LabStudioScene.ts`, `src/ui/LabHud.ts` | — |

## Walk-in frost in kitchen-run

Set `operation.cold_rooms.rooms[room_id].refrigeration.frosting_evaporator`
to `true` for a cycle-driven room. Use a subfreezing evaporating temperature
below the set point, exclude the coil from `structure_heat_capacity_j_k`,
and use a `step_s` of at most 60 seconds that divides the hour and resolves
each defrost start and duration. The heater sends `heat_to_box_fraction`
directly to the room and the rest to the coil.

Each `door_discipline.days[]` variant starts clean, warms up for one day,
then reports the next day under `frost`. Compare clean and minimum air-side
capacity with the readings before and after the last completed electric
defrost. The pair is null without such a window. All use the same temperature difference. These
are heat exchanger limits. The room exchanges the actual heat calculated
at the air port. The report also tracks captured water, meltwater drainage
and the change in stored water. These estimates are ungraded. Summer
ratings and outage calculations keep their existing assumptions.

The [freezer request](../../crates/fs-cli/tests/kitchen_wasm_parity/commissary_frost_3200.request.json)
and [shorter door openings](../../crates/fs-cli/tests/kitchen_wasm_parity/commissary_frost_3200.changes.json)
work together in `kitchen-whatif`. Omit the switch for rated-COP rooms
and for rooms used by `kitchen-coldwatch` or pan cooling. Both use the
steady model.

## Screen a kitchen locally

Run `npm run try` from `apps/kitchen-lab`. A fresh checkout uses the
[Kitchen Web package](../kitchen-web/public/wasm/kitchen-run). A Lab build in
`public/live/wasm-pkg-run` takes precedence. If either Lab file is present or
the Lab manifest lists the engine, both files must be present.
Run `npm run test:run-wasm` to check the Lab manifest and compare the selected
engine's reports with the native fixtures. The run module must stay smaller
than the twin and below its original 1,942,402-byte download budget.

To preview a different trusted build, point the server at its matching
`fs_kitchen_run.js` and `fs_kitchen_run_bg.wasm` files.

```bash
KITCHEN_RUN_WASM_DIR=/absolute/path/to/package npm run try
```

Open the printed loopback URL. Choose **Load commissary example** and **Run**
to compare two tariff and schedule changes, or choose your own request and
optional change set. Remove the change set to see just the base case. The
worker reads your files in the browser. This preview serves only the panel,
worker, engine and four example files. Restart it after changing packages.
After loading an example, use its download links to save the original
JSON files. Edit a copy and drop it into the corresponding input.
**Cancel run** stops a calculation and keeps both selected files. Replacing
a file or opening a saved report also stops the previous calculation. After
the first load, the engine can restart even if you disconnect.

Choose **Load fryer example** and **Run**, then expand **Appliances · production**.
The four phases break down the day's energy for all units together, including
gas converted to kWh. The steam, oil and burner CO₂ figures carry separate
evidence labels. The same readings are available in saved kitchen reports.

To try your own rates, choose **Remove change set** and **Run**. A scheduled
kitchen shows monthly usage and the 15-minute peak. Expand **What drove
peak demand?** to see the day, interval end and each appliance's contribution
in kW, largest first. Each row includes the basis reported by the engine.

Open **Electrical service, circuits and gas** in a live or saved estimate.
The summary shows service headroom in watts when the request supplies
service data. A negative value means estimated demand exceeds the stated
capacity. Expand the panel to see kitchen and other site demand, then each
circuit and gas header with its fixtures, load and limit. These are design
screening results. The 15-minute peak comes from the operating schedule.

If the schedule lacks a tariff, use **Schedule action** to compare plans by
15-minute peak or monthly CO₂. The list includes only measures the engine
computed for the original schedule. Try moving a peak load, keep that plan,
then change the number of operating days in the second plan. Switch the
measure and compare again to see whether the same plan still ranks first.
These comparisons leave prices out of the change set.

To price the schedule, select **Enter rates** and supply a three-letter
currency code and all four rates. Enter zero for a charge that
doesn't apply. **Calculate bill** selects a new local `priced_request.json`
and runs it through the same engine. Save this file to reuse your rates.
Your uploaded file stays unchanged.

Open **Appliances** for a scheduled day to see each fixture’s electricity,
gas, and share of that day’s 15-minute peak. Readings cover all units of the
fixture for one day. With a tariff, the daily energy cost includes electricity
and gas. Demand and fixed charges appear separately on the monthly bill.
The same breakdown works in saved reports.

**Start times** appears for requests with `operation.startup`. It shows
switch-on times, projected readiness and deadlines. The monthly comparison
assumes the listed appliances would otherwise start when staff arrive.
**Idle time and annual costs** shows the results of `operation.setback`.
Check the longest extra recovery time and the annual cost change for each
option. A lower energy use can still raise electric demand charges. Each
option starts from the original schedule. The comparison covers energy and
electric demand. With no tariff, the physical readings remain available.

The priced estimate itemizes the charges. Edit a rate or the number of days
on a schedule and choose **Compare bill**. Existing time-of-use prices and
gas demand rates are editable. Their windows and day restrictions stay fixed.
Each comparison starts from the selected request. Save `kitchen_changes.json`
and load it alongside that request to reproduce the comparison. The other
downloads contain the base estimate and the JSON and HTML comparison reports.

To compare two plans, give the first an **Option name** and choose **Compare
bill**. Select **Keep this option and compare another**. The editor returns to
the original rates, days and equipment. Enter the second plan, use a different
name and choose **Compare both bills**. **Rank by lowest** defaults to
monthly cost. Select the 15-minute peak to compare demand in kW, or monthly
CO₂ to compare emissions in kg when the request supplies `operation.carbon`.
Emissions cover metered electricity and gas. They exclude fans and make-up air.
Change the ranking and compare again to run both plans against the original
kitchen. Check the flags under each name. Download `kitchen_changes.json`
to keep both plans and the ranking choice. Resetting the form or loading a
request clears them.

Choose **Service demand** to rank equipment options by the modeled electrical
load on the site. This choice requires a service estimate. **Utility changes**
shows each option’s reported changes in watts alongside the original values.
**New** marks a reading added by the option. **No longer reported** marks a
reading that disappeared. A missing reading tells you nothing about the load.

To try a different start time, expand **Shift peak loads**. For example, in
the priced commissary enter `120` for `combi-rollin-1` and choose **Compare
bill**. This moves the whole profile two hours later on production days.
Negative offsets move it earlier. The editor lists only appliances at the
monthly peak with an entered duty profile and enough idle time at either
end of the day. It preserves the time grid and every active interval.
Check readiness and staffing separately. A changed 15-minute peak appears
above the downloads. **Reset to original** clears all comparison edits.

**Compare an electric replacement** uses the same duty fractions for one
gas appliance at the replacement's rated power. Select the appliance and
enter the replacement type, archetype ID, watts, voltage and phase count.
The engine compares monthly bills and reports changes in consumption,
peak demand and, when supplied, carbon and service estimates. Review new
flags before interpreting a saving. The comparison assumes equivalent
production and excludes equipment and installation costs. Use a change set
for modeled burners or replacements that need heat release or setback data.

To compare one replacement against two together, keep the first option and
select a different gas appliance. Check **Also replace** to include the
first replacement at its entered rating and supply. The second plan uses
its own rates and schedule. Leave the box clear to compare the two appliances
separately. The engine recalculates service demand for the whole plan.

For offline review, open [try-your-kitchen.html](public/live/try-your-kitchen.html)
directly from disk. That single file works without a server or a WASM package.
**Open saved report** reads a `kitchen_run.json` or `kitchen_whatif.json`
export from the CLI or browser, up to 8 MiB. The page marks the estimate
unverified and keeps your selected inputs. It displays the saved values
without running the solver. The JSON download preserves the original file.
In the local preview, choose **Run** to calculate from the selected inputs
and edit a bill again.

The comparison shows the engine's rank when the option has a computed
objective. An unavailable result gets no displayed rank. If the option
lost an analysis, the page shows the reason recorded in the report.
Changed ventilation readings appear under each option.
Check the original design flags first. Each option lists the flags it
adds or clears. An original flag stays in effect unless that option clears it.
Read the change in electrical input alongside installed airflow and the
current layout's shortfall. For example, a loaded filter can reduce fan
power while leaving the hood short of air. Omitted readings have no
reported change in this table. Check the full report for missing inputs.

Choose **Load hood example** and **Run**, or open the
[exhaust fan request](../../crates/fs-cli/tests/kitchen_wasm_parity/mall_fan_400.request.json)
by itself. The base case shows rated and installed airflow, full-speed
electrical demand and the current layout's airflow shortfall. A fan can
still deliver a computed flow when missing appliance heat inputs leave the
shortfall unknown.

Under the hood, change **Filter resistance** from 10 to 2000 Pa·s²/m⁶
and **Exhaust temperature** from 320 to 352 K. Choose **Compare fan**.
This reproduces the [two independent options](../../crates/fs-cli/tests/kitchen_wasm_parity/mall_fan_400.changes.json).
Select **Apply both in one option** to see their combined effect instead.
Enter the filter's quadratic loss coefficient in Pa·s²/m⁶.
The engine compares current airflow shortfalls when it has enough data.
Without heat inputs, compare flow and power without a shortfall ranking.
Save `kitchen_changes.json` from this comparison and load it with the original
request to replay it. Fan and bill edits each start from the original request.

This synthetic example uses
an ungraded fan curve and requires an engine built with exhaust fan support.
When an option introduces a fan, the panel checks for that hood's electrical
power in the option report before offering the comparison for download.

Use `npm run test:try` to exercise this same preview in Chrome and
`npm run test:run-wasm` to compare the package against the native fixtures.
The latter also checks the public manifest and byte budget. A local preview
does not establish that an engine is current or ready to publish.

## Commands

```bash
cd apps/kitchen-lab
npm run lint          # tsc --noEmit
npm test              # 10 unit + kernel parity + loopback server tests
npm run test:wasm     # 5 live 21-crate WASM physics & BLAKE3 determinism tests
npm run build         # production Vite bundle + fingerprinted live/ worker dir
npm run test:e2e      # desktop / tablet / mobile Chromium verification
npm run serve:native  # optional local loopback server on 127.0.0.1:4177
```
