# Kitchen Lab

Interactive browser workbench for four commercial kitchen physics laboratories
(Stovetop Sear & Boiling, Combi Oven & Yeast Baking, Walk-In Cooler BTU Wall,
Refrigeration & Insulated Carrier, and Knife Cutting & Corridor Aisle MBD),
backed by a live Rust/WASM kernel (`fs-kitchen-engine`) compiled from
21 FrankenSim crates with an optional native `frankensim` loopback bridge.
The host supplies elapsed simulation time. The kernel uses a clock-free
execution context, but the bundled module imports `Date.now()`. The manifest
therefore makes no clock-free guarantee for the whole binary.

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
| Live 4-lab thermal, EM, combustion, porous baking, refrigeration, airflow, cutting & 48 kHz acoustics (`Core Solve [WASM]`) | **core solve** (`wasm32-unknown-unknown` binary `public/live/wasm-pkg/fs_kitchen_engine_bg.wasm`) | `engine-kitchen/src/lib.rs`, `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | `fs-system`, `fs-ports`, `fs-matdb`, `fs-material`, `fs-thermochem`, `fs-porous`, `fs-multiphase`, `fs-conduction`, `fs-convection`, `fs-airflow`, `fs-em`, `fs-gas`, `fs-solid`, `fs-mbd`, `fs-surrogate`, `fs-eproc`, `fs-render`, `fs-modal`, `fs-aeroac`, `fs-psycho`, `fs-blake3` |
| Lab 3 insulated carrier 4D fast-estimate table & full-model fallback | **in-app model** (2,464-node 4D multilinear table over vent/mass/ambient/food-T with range & 16-corner horizon-cliff refusal delegating to the full ODE; error bound empirically measured over 3,000 unseen draws) | `public/live/physics-kernels.mjs` (Rust parity mirror in `engine-carrier/src/lib.rs`) | — |
| Worker JS fallback when WASM fails to instantiate (`JS Conservation Mirror`) | **in-app model** (explicitly badged in HUD; never labeled `Core Solve [WASM]` unless a callable `step_frame()` export is probed) | `public/live/kitchen-worker.mjs`, `src/sim/LabBridge.ts` | — |
| Optional native `.fsim` validation loopback | **core solve** when a compiled `frankensim` binary is present; honest HTTP `503` otherwise | `tools/serve-native-kitchen.mjs` | `fs-cli` (`frankensim`) |
| 3D lab props, camera presets, HUD layout, and WebGL presentation | **scripted** (emissive glow and vapor plume velocity/spillage curl are driven by live `fs-render` Planck RGB and `fs-airflow` plume telemetry) | `src/three/LabStudioScene.ts`, `src/ui/LabHud.ts` | — |

## Walk-in frost in kitchen-run

Choose **Walk-in freezer and defrost**, **Load kitchen**, then **Run**.
Under **Cold room**, change the seconds per opening and choose **Compare
door time**. The new plan keeps the number of visits and the original
tariff. Compare electricity, warmest room air and the lowest air-side
capacity during the second day. Daily energy cost covers this room only.
Save `kitchen_changes.json` to replay the change with the same request.
Opening a saved `kitchen_run.json` displays the original readings offline.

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
worker, engine and the reference example pairs. Restart it after changing packages.
After loading an example, use its download links to save the original
JSON files. Edit a copy and drop it into the corresponding input.
**Cancel run** stops a calculation and keeps both selected files. Replacing
a file or opening a saved report also stops the previous calculation. After
the first load, the engine can restart even if you disconnect.

Choose **Save offline copy** in the local preview to download
`kitchen-offline.html`. Open it directly in Chrome, even on a device that
has never connected to the preview. It includes the page, worker, selected
engine and the reference example pairs. Save your own requests, changes and results
separately. You can still cancel a run and start another while offline.

Open **All kitchens and equipment examples** to choose among five kitchens
and ten equipment examples. **Load kitchen** clears any selected changes.
**Load kitchen and changes** also selects that example's comparison file.
Then choose **Run**. For example, try a different pan on the induction
range or change the time the freezer door stays open. A long equipment
schedule can take several minutes. The preview includes only example files
that match the reference inputs in `kitchen_wasm_parity/parity.json`.
Use the file picker to try a modified copy.

You can also drop a standalone appliance assembly such as
[`kx_fryer_01_commercial_fryers.fsim.json`](../../data/kitchens/appliances/wave2a/kx_fryer_01_commercial_fryers.fsim.json)
into **Request**. The worker wraps the room as a request. For each appliance
without a front direction it uses the CLI's convention, facing the side
with more free floor along the room depth. The saved report lists these
assumptions. Download `kitchen_request.json` to review the completed file
or change a direction. The connected electrical load in kW is a ceiling.
Daily energy in kWh requires an operating schedule. For a text assembly
ending in `.fsim`, open the file in [Observatory](../observatory/README.md#compare-appliance-temperatures)
or use `frankensim run` with the installed material packs. Observatory can run
the fryer, oven, gas range and holding cabinet in the browser, with a
temperature trace for each probe.

Choose **Load fryer example** and **Run**, then expand **Appliances · production**.
The four phases break down the day's energy for all units together, including
gas converted to kWh. The steam, oil and burner CO₂ figures carry separate
evidence labels. The same readings are available in saved kitchen reports.

Choose **Load pan cooling example** and **Run** to compare three pans of
marinara in 2 °C air. The two deeper pans have the same fill depth. One
has a lid. The shallow pan holds less food. Compare the centre with the
warmest point, which determines the margins against the two time targets
in the request. A missing crossing has no estimated time. Expand **Batch**
for a shared load and scroll to **Hot holding** for the coldest point in
the carrier. Fixed air temperature assumes unlimited cooling capacity.
These ungraded estimates cannot establish food safety.

When a report includes individual batches, rinses, plates or food loads, expand
the count under the appliance. For example, a kettle shows time and energy
to heat each batch. A booster shows the lowest **average** over a rinse and
the number of rinses below 180 °F. The counts and food readings describe
one unit. Energy and cost cover the whole fixture. These are estimates.

The bundled browser engine predates the dish booster and air fryer. To use
the models in your installed CLI, start a **Native preview** from `apps/kitchen-lab`.

```bash
FSIM_NATIVE_BIN=/absolute/path/to/frankensim npm run try -- --native-results "$HOME/Kitchen Results"
```

Open the printed address and select the [warm-side kitchen](../../crates/fs-cli/tests/kitchen_warm/fast_casual_warm_side.json)
or the [sandwich counter](../../crates/fs-cli/tests/kitchen_warm/sandwich_counter.json).
Choose **Run**. A build that supports the rinse objective can also compare the
[6 kW and 12 kW heater limits](../../crates/fs-cli/tests/kitchen_warm/rinse_capacity.changes.json)
using the [native comparison command](../../crates/fs-cli/CONTRACT.md#kettles-dish-boosters-and-heat-lamps-kitchen-run-3gc122940).

To build both options in the page, run the warm-side request on its own.
Under **Compare heater power**, set the booster to 6000 W, name the option
and choose **Compare bill**. Choose **Keep this option and compare another**
and enter 12000 W for the second option. The two plans start from the same
kitchen. The wattage applies to one unit and the upper limit accounts for
the fixture rating shared by all units. The circuit and the nameplate
stay fixed. Check both the monthly ranking and the per-unit rinse outcomes.
The same controls appear for modeled kettles, lamps, baths, toasters and
air fryers with an explicit element power.

For the sandwich counter, allow up to 600 seconds and run the request
without a change file. Under **Compare bath cover and toaster standby**,
set **Water exposed** to 100% and name this plan **Open bath**. Compare
the bill and keep the option. Leave the bath covered for the second plan
and choose **Only with bread**. Compare both plans. The toaster still
has the same service hours and slices. Expand the toaster to check
the first slice temperatures against the baseline, then compare the
bath's daily kWh and the time for each load to heat. These readings
are model estimates. Toast is ungraded and the bath has a documented
centre temperature error. They cannot establish food safety.

In **Compare microwave heating**, set the open day's power to 75%.
The [counter](../../crates/fs-cli/tests/kitchen_warm/sandwich_counter.json)
loads the oven for eight minutes. At 1,500 W input that changes the
oven's use from 0.20 to 0.15 kWh per day. Keep the option. With power back
at 100%, change **Waves from below** to 100% and compare the three loads.
The settings change the power delivered to food and its distribution.
They leave the fixture rating and load times alone. Each day keeps its
own scheduled changes. Full power applies before the first setting.

The rice trays have modeled cold and hot regions. The sauce uses uniform
heating and reports no extrema. A missing reading is unknown. The
[microwave model](../../crates/fs-cli/CONTRACT.md#microwave-ovens-kitchen-run-3gc122941)
is ungraded and can overestimate water loss. Read the limit beside each load.

In this mode the browser sends inputs to the local companion at `127.0.0.1`.
Each calculation saves its inputs and any reports in a new `run-…` folder
under the chosen directory. Canceling leaves files already written in place.
The companion accepts one calculation at a time, up to 256 KiB per request
including the change set and JSON envelope. The default limit is 180 seconds.
Choose 1 to 1200 seconds for crew and ticket studies or 1 to 600 seconds
for the other studies. A long appliance day on a debug build may
need more. The page shows elapsed time and the limit you submitted.
When the CLI estimates time left, the page also shows the appliance and
how many appliance days finished. Crew, ticket, wiring and log studies show
elapsed time only. When the CLI returns a partial report, the page shows what it
completed and names the missing sections or plans. You can download the
partial JSON or reopen it as a saved report. Only a complete result can
become the next plan. A timeout before any results exist gives an error.
Use the CLI directly for files beyond the upload limit, external inputs
without a file picker, or longer studies.
Choose **Open saved report** to inspect a result offline. For an in-browser
engine and **Save offline copy**, start `npm run try` without `--native-results`.

After a native comparison, open **Compare any two plans or reuse one**.
Choose the original kitchen or either option in each column. The table
uses the CLI's individual reports. Selecting a different pair keeps the
original ranking. For another study, choose **Use second plan as new request**,
then **Run**. This loads the exact request for the selected plan and clears
the previous change set. You can also download each plan and its report.
If your CLI omits those files or they exceed 8 MiB combined, check the
run folder. After any single run with a bill, choose **Compare with another
run** to bring in an earlier result for the same kitchen.

Choose **Panel voltages** with the [electric fryer kitchen](../../crates/fs-cli/tests/kitchen_wasm_parity/commissary_models_3200.request.json)
and [its wiring](../../crates/fs-cli/tests/kitchen_service/commissary_models_3200.wiring.json).
Run the study to see each circuit alone and with all circuits on. The page
lists the appliance supplies that `kitchen-service` updated. Choose **Use
adjusted voltages in a new request**, then **Run**. This uses the exact
`request_at_terminal_voltage.json`, clears any earlier change set and holds
those all-on voltages fixed throughout the schedule. Compare the new bill
with a saved run of the original kitchen. The model does not solve the
electrical network at each time step. Opening a saved `kitchen_service.json`
displays the study without changing the request.

Choose **Switch-on times** with the [quick-service day](../../crates/fs-cli/tests/kitchen_capex/quick_service_day.json).
This uses the kitchen's own schedule, staff arrival and readiness targets
as the baseline. The report separates energy and demand savings and shows
both start and ready times. You can also reach this study from **Start
times** after an equipment run. Without a tariff, compare peak and timing.

Choose **Purchase payback** with the [mall kitchen](../../crates/fs-cli/tests/kitchen_wasm_parity/mall_qsr_400.request.json)
and [appliance changes](../../crates/fs-cli/tests/kitchen_capex/changes.json).
Or choose **Enter purchase prices for these options** after a priced
comparison to bring over the exact kitchen and changes. Enter the period in
months and a price for each option, including zero for a free change. An
optional useful life can shorten the comparison. Each option starts from
the submitted kitchen and tariff. The estimate covers the bill and any
extra monthly cost you enter. Review unbilled equipment and design flags.
Keep `purchase.json`, `request.json` and `changes.json` together for the
CLI. Reopen `capex_audit_report.json` or `demand_shaver_report.json`
in **Open saved report** to read the estimate offline.

Choose **Appliance checkup** with the [fryer spec](../../crates/fs-cli/tests/kitchen_checkup/fryer-240v-elements.spec.json)
and [probe readings](../../crates/fs-cli/tests/kitchen_checkup/fryer-240v-elements.readings.json).
The CLI fits delivered input to the measured heating curve. Compare the fit
with the predicted effect of a 208 V supply on elements rated at 240 V.
Download `observations.json` to reuse the fitted observations.

Choose **Cold-room log** with the [walk-in request](../../crates/fs-cli/tests/kitchen_coldwatch/walk_in_cooler.request.json)
and [synthetic log](../../crates/fs-cli/tests/kitchen_coldwatch/walk_in_cooler.made_up_log.csv).
Select the [climate CSV](../../crates/fs-cli/tests/kitchen_vent/climate_two_season.csv)
named in this request. The Lab matches the filename, saves its contents as
`climate.csv` and updates the reference in a new request. Keep the two
downloads together to repeat the study. Both studies display the CLI report.
Save `report.html` to open the full report directly in a browser later.
To review a summary in the offline Lab, open `kitchen_checkup.json` or
`kitchen_coldwatch.json`. The summary separates probes from predictions,
and learned room performance from subsequent changes. A missing baseline
leaves the drift estimate unavailable.

Choose **Delivery containers** with [fries and drumsticks](../../crates/fs-cli/tests/kitchen_delivery/fries_and_drumsticks.json).
Open a container and move its slider to see the recorded temperatures
and crust readings. Time starts when the food leaves the oil. Driving
distance accounts for both packing and handover. Try changing
`trip.handover_min` from 2 to 1. The drive allowance can change even
when the temperatures stay the same. The food and container models
give design estimates only and cannot establish food safety.

Choose **Oven yield and batch cost** with the [batch example](../../crates/fs-cli/tests/kitchen_cook_yield/chicken_breasts.json).
The native search compares the current program with alternatives under
the request's constraints. Check which costs have prices and which
equipment the selected program needs. If a browning target is set and
the request omits `search.finish`, the search can include a broiler.
**Modeled stages** shows each reported duration, cavity or plate temperature,
steam fraction and finish conditions. Core readings distinguish stage changes
from the final pull. Rest time is separate from oven time. These model outputs
are for comparing designs and cannot serve as cooking instructions.
Choose **Exclude optional finishing steps from the search** to set
`search.finish` to `[]` without changing the current program. If no
alternative qualifies, the view leaves out the savings estimate.
Allow up to 600 seconds on a busy debug build. Save `batch.request.json`
to repeat that search and `kitchen_cook_yield.json` for offline review.
These ungraded estimates cannot establish food safety.

Choose **Appliance tolerances** with the [fryer](../../crates/fs-cli/tests/kitchen_uq/fryer.spec.json)
or [holding cabinet](../../crates/fs-cli/tests/kitchen_uq/cabinet.spec.json).
The time at the stated inputs and the sampled median can differ. Add
`"limits": {"preheat_s": 900, "recovery_s": 180}` to the top level of the
cabinet specification to see the share within each limit. Even when
every sample meets a limit, unknown model error can leave the decision
undecided. Save `kitchen_uq.json` or `kitchen_delivery.json` for offline review.

Choose **Staff and rack motion** for a short `kitchen-motion` scene such as
[moving a speed rack](../../crates/fs-cli/tests/kitchen_motion/speed_rack.json).
Use anonymous staff IDs. The map marks people with circles and racks with
squares. Slide through the recording to see task names, rack loads and the
recorded centres. Small dots mark a selection of the rack samples. The
scene's fixture bounds are in metres and the recorded positions in mm.
Changing `staff[0].actions[0].target_xy[0]` from 5.6 to 4.2 shortens this trip.
The last sample can occur before a task finishes. Clearance estimates do
not certify workplace safety.

Save `sim_replay.v2.json` and reopen it with the original scene to include
fixture outlines. This viewer reads the CLI motion format. Studio's archive
uses the same identifier with a different frame layout. For local runs the
Lab limits the requested ticks times the total number of staff, racks and
doors to 32,768 samples. Longer scenes can run directly with `kitchen-motion`.

Choose **Crew movement** to run a request containing `operation.crew`.
The [morning prep kitchen](../../crates/fs-cli/tests/kitchen_spatial/morning_prep.json)
has its own work list. Run it without ticket files. Inspect the alternative
crews and scrub the recorded positions over the submitted layout. The whole
shift overlay shows total time waiting or occupancy in person-seconds per
square metre. Tap a shaded cell to see its value. Waiting adds the time
spent by each person, including simultaneous delays. Occupancy includes
working at a station. Use **Open saved report or crew replay** to select
the replay, its `congestion_contour.v1.json` and the original request
together in any order. You can also load the overlays below the replay.
Verify the run folder, since two runs can share a room and wait total.

Choose **Ticket rush** for the [mall lunch request](../../crates/fs-cli/tests/kitchen_rush/mall_lunch.request.json).
Supply the [tickets](../../crates/fs-cli/tests/kitchen_rush/mall_lunch.tickets.csv)
and [menu routes](../../crates/fs-cli/tests/kitchen_rush/menu_routes.json).
To study the same tickets on the floor, choose **Crew movement** and **Run**.
If the request has no `operation.crew`, the Lab links the two selected files
in a new `crew.request.json` and the solver takes staffing from
`operation.rush.cooks`. Download the new request to edit it. An existing
crew plan takes precedence. Comparing the two models includes differences in
scheduling. The mall example reports zero metres walked. Ticket and route names must match the selected
files and cannot contain directory paths. Change sets only apply to **Equipment
and bill**.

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

**Incomplete gas load** means a rated gas fixture has no assigned line.
The header totals leave that fixture out. In a live run, select an
existing header beside the fixture and choose **Connect and recalculate**.
The new `gas_request.json` retains the other settings. Check the resulting
header load against capacity. An imported report shows the gap without
changing a request or running the engine. Older browser engines omit the
list of unassigned burners. For those runs, the page checks the submitted
request and labels that warning separately. The exported report is unchanged.

**Incomplete circuit loads** identifies powered appliances counted in
equipment demand but missing from every branch total. Select the intended
circuit to recalculate and save `circuit_request.json`. If both types of
connection are missing, you can select both in one run and save
`utilities_request.json`. The menu shows each circuit's voltage, phase
count and continuous limit. It does not assess appliance compatibility.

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

**Gas hob exhaust** is available in Native Kitchen Lab. Under **All kitchens
and equipment examples**, choose **Electric fryer and gas range**, then
**Load kitchen**. Select **Estimate one gas hob’s NOx and CO in the exhaust**.
Set the fuel–air equivalence ratio to 0.78 and the dry reference oxygen to
3%. Run, then save `burner_request.json` and `kitchen_run.json`. Repeat at
0.93 and open both report files together. The ratios are example inputs.
Changing them here leaves the cooking schedule and monthly bill alone.

To change a saved point, load `burner_request.json` as the request. Run it
as supplied or select **Edit saved exhaust settings**. For a file with
explicit fixture entries, choose each gas fixture and set its own ratio.
Switching fixtures keeps your edits. The dry reference oxygen applies to
every burner. Inlet temperature, residence time and rating overrides stay
in the request. Clear the checkbox to run the original file again.

The selector uses gas hobs from `operation.schedule.models`. The exhaust
solver supports the example’s natural gas and explicit methane (`methane`
or `ch4`) in saved exhaust points. It refuses propane. Open a
fixture summary to see why a gas appliance has no estimate. NOx combines
NO and NO₂. The mass figures use NO₂ equivalent and give milligrams per
kilowatt-hour of fuel on both the higher and lower heating value bases.
Check site pressure, inlet temperature and flame residence time when
comparing runs. A sea-level rating, when reported, is for one burner
on a lower heating value basis. The schedule uses higher heating value
at the site. A specified residence time bypasses the rating calculation.
The viewer omits corrected ppm comparisons when the oxygen references
differ. These ungraded burner estimates omit soot and room air transport
and cannot establish exposure, safety or compliance. A saved pair can be
reviewed offline. Run each kitchen separately to compute exhaust, since
a bill change set only compares operating costs and loads.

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
**Open saved report or crew replay** reads a run, bill comparison, rush,
staffing, panel, purchase, switch-on, delivery, oven batch, tolerance, checkup or
cold-room report in JSON, a crew replay or a staff and rack recording.
The limit is 8 MiB per file.
The page marks the estimate
unverified and keeps your selected inputs. It displays the saved values
without running the solver. The JSON download preserves the original file.
In the local preview, choose **Run** to calculate from the selected inputs
and edit a bill again.

For two saved runs with bills, select both files at once. Check which
filename appears first. To control the order, open the first and choose
**Compare with another run**. Choose a second `kitchen_run.json` for the same assembly ID.
The page pairs days and appliances by name and loads by their position in
the schedule. Expand a fixture to check its readings. Fill, placement and
removal times use a 24-hour clock. Heat-up and holding times are durations.
Missing observations
show as unavailable. Costs require the same currency in both files.
**Clear comparison** keeps the first report. This view compares stored
readings only. Use `kitchen-whatif` to run and rank new options.

For a recipe, **From prep to plate** follows each batch through the steps
in the report. Open a step to compare starting and ending temperature,
water, mass and volume. Recipe time includes preheating. A batch's time in
process starts at its first step. The serving weight includes any surface oil.
The model limits travel with the results. These estimates cannot establish
food safety. The comparison shows yield, temperature, weight, crispness
margin and appliance electricity when those values change.

Some older browser engines ignore `operation.recipe`. The page checks for a
batch result before accepting the run. If you see a missing recipe warning,
run a current native build from the repository root, then open the resulting
`kitchen_run.json` on this page. The same command works with `loaf.json`.

```sh
frankensim kitchen-run crates/fs-cli/tests/kitchen_recipe/fries.json fries-out
```

For lunch service, run this example from the repository root.

```sh
lunch=crates/fs-cli/tests/kitchen_rush
frankensim kitchen-rush "$lunch/mall_lunch.request.json" "$lunch/mall_lunch.tickets.csv" "$lunch/menu_routes.json" rush-out
```

Open `rush-out/kitchen_rush.json` to see which station kept the most portions
waiting in each 15-minute interval. Portion-minutes add up across orders.
Check for open tickets even if P90 meets the target. The arrival rates apply
only to this replay. To include walking, save a copy of the request beside
the CSV with `"crew": {"tickets":"mall_lunch.tickets.csv","routes":"menu_routes.json"}`
inside `operation`, alongside `rush`. Run `kitchen-spatial` on that copy.
Each crew estimate compares the same completed tickets with and without walking.

For a prep shift, run this example from the repository root.

```sh
frankensim kitchen-spatial run crates/fs-cli/tests/kitchen_spatial/morning_prep.json prep-out
```

Open `prep-out/crew_report.json` to compare completion times and waits when
adding a worker. Expand any run to find the places where people waited.
The finish comparison requires both runs to complete the same number of jobs.
Open `prep-out/fast_casual_1100.sim_replay.v1.json` separately and use **Jump
to a delay** to locate a conflict. The ring marks the event. Numbered positions
come from the displayed sample, which can precede the event. Move the slider
to step through the recorded samples. To see equipment outlines, select the
original `morning_prep.json` under **Overlay fixtures**. The replay stores
room dimensions and a scenario name, so check that the layout version matches.

The comparison shows the engine's rank when the option has a computed
objective. An unavailable result gets no displayed rank. If the option
lost an analysis, the page shows the reason recorded in the report.
Changed ventilation and appliance readings appear under each option.
For the same rinse schedule, compare **Rinses below 180 °F** alongside
**Coldest draw mean**. Each batch, plate or load is numbered from one
in schedule order. Check that the two schedules describe the same food
and quantities before comparing two numbered loads.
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
