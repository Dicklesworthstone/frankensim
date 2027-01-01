# FrankenSim Observatory

A local browser workspace for physical results. Native experiments run `fs-couple`'s
existing `heated_section_sound` executable, `fs-cli` system scenes with bundled or authored inputs,
tracked cooling projects or canonical `.fsim` gallery assemblies.
An optional WebAssembly bundle runs gallery transients in the browser without
either native executable. JSON/CSV visualization also works without a Rust toolchain.

## Where each part comes from

| Part | Origin | Where |
|---|---|---|
| Layer temperatures and stresses, the receiver pressure | core solve: fs-couple's `heated_section_sound` example, run as one native child process | `server.mjs` (runs it), `protocol.mjs` (parses its output) |
| Native system channels and full report | core solve: `fs-cli` executes the authored system scene; the report is retained unchanged while selected channels are plotted | `server.mjs`, `system-scene.mjs`, `import-files.mjs` |
| Cooling examples | `fs-cli import` and `run` on the tracked plate or heatsink and AA6061 fixture pack | `server.mjs`, `mesh-data.mjs`, `import-vtu.mjs` |
| 3D airflow and heat | `frankensim cooling-cht` solves the steady duct, tracks chip junctions, ranks fin designs or advances a heated wake | `server.mjs`, `mesh-data.mjs`, `mesh-ui.mjs` |
| Thermal sizing | `frankensim study` selects a project. The companion solves that project again and opens its temperature field. | `server.mjs`, `mesh-data.mjs`, `mesh-ui.mjs` |
| Plate sensitivity | `frankensim study` and `report` give the changes in maximum temperature when heat input or ambient air changes. | `server.mjs`, `analysis-data.mjs`, `app.mjs` |
| Heatsink probability study | `fs-cli study` samples the fan model. `report` exports the retained observations and decision. | `server.mjs`, `analysis-data.mjs`, `import-files.mjs`, `app.mjs` |
| Canonical `.fsim` gallery runs | `fs-cli run` and `explain` execute models from `examples/assemblies` and `data/kitchens/descriptions` locally with server-selected card packs | `server.mjs`, `assembly-gallery.mjs`, `analysis-data.mjs` |
| Browser transients | core solve via the Rust `AssemblyRuntime` and the same gallery packs, sampled at runtime timestamps | `assembly-worker.mjs`, `assembly-runtime.mjs`, `fs-runtime-wasm` |
| Source optimization | `frankensim study` selects one constant input. The browser runs that input again through `AssemblyRuntime`. | `server.mjs`, `assembly-gallery.mjs`, `app.mjs` |
| Geometry optimization | The native CLI selects slab thickness, cavity height, hairspring blade thickness or fin spacing and replays the selected assembly with `run` and `explain`. | `examples/studies`, `server.mjs`, `assembly-gallery.mjs`, `app.mjs` |
| Assembly uncertainty | The native CLI runs the tracked slab or piston study with the selected upper limit. | `examples/studies`, `server.mjs`, `assembly-gallery.mjs`, `app.mjs` |
| Generic assembly analysis | local or imported native `explain` or probe-series output, preserving every probe value and the original report | `analysis-data.mjs`, `analysis-ui.mjs` |
| Imported mesh fields | ASCII VTU/VTR values and explicitly timed PVD collections, displayed as recorded | `import-vtu.mjs`, `import-files.mjs`, `MESH_FIELDS.md` |
| Cutaway, traces, spectrum, listening | display and signal analysis only. The cutaway's cross-section is exaggerated and each layer shows one uniform value | `app.mjs`, `visuals.mjs` |
| Test fixtures | test doubles, not physics evidence | `tests/` |

## Start locally

Requires Node.js 22 or newer. No npm install, bundler, CDN, account or cloud service.
From the repository root:

```sh
node apps/observatory/server.mjs --open
```

The server binds **127.0.0.1:7070 only**. `--port 7171` changes the port.
Build the optional native engine using the repository's normal pinned-sibling setup:

```sh
cargo build --release -p fs-couple --example heated_section_sound
```

Click the engine indicator to refresh after building. An alternative binary can be
selected with `--engine /absolute/path/to/heated_section_sound`. The browser cannot
select executables, issue shell commands, or browse the filesystem.

For your own material data, start with both `--core-pack PATH --sleeve-pack PATH`.
These are canonical packs already accepted by the example, not invented presets.
Both need expansion data for fixed-end mode. Resistivity scaling is disabled for
packs; material substitution stays data-only.

## Check a material at a particular temperature or load

Open **Materials**, or choose **Look up a material** in the command palette.
This uses the local `frankensim` CLI. Point the server at the executable with
`--cli PATH`. Add `--results DIR` to keep the requests, packs and native reports.

1. Search for `Jinshan N42`. Choose **View source** and expand a property
   to see the reported conditions. Choose **Check conditions** to query
   the pristine sintered specimen at `25degC`. Its remanence is 1.275 T.
2. Change **temperature** to `120degC` and check again for 1.118 T. At
   `150degC` this source has no value. **Reset** restores the example.
3. Download the request to repeat it, or the report to keep the result.
   Try `Zhao M1` for rebar strength, `Hsu shear` for SAC305 solder creep or
   `Sn63 Mei` for [measured Sn63Pb37 stress and temperature pairs](../../docs/MATERIAL_DATA_INVENTORY.md#steady-shear-creep-in-sn63pb37-joints).

Search **A36 Ribeiro** for a [12 mm plate](../../examples/material-discovery/steel-a36-plate-12mm-ribeiro2023.json).
**Check conditions** gives the four-coupon mean. Open **View source** to compare
the mill certificate and specification minimum. Each record has its own
**Use these conditions** button. **A36 Arbogast** is a separate 9.5 mm
baseplate tested for thermal expansion.

Search **1018 12mm** for [free expansion](../../examples/material-discovery/steel-1018-cold-drawn-12mm-expansion-badaruddin2020.json).
After the first check choose 400, 650 or 800 °C. Multiply the displayed
coefficient by the rise from 25 °C to get the axial length change in µm
per metre. The [10 mm tensile stock](../../examples/material-discovery/steel-1018-cold-drawn-bar-badaruddin2020.json)
is a separate test. Search **1018 bar** for that example.

For a private measurement, choose **Use my conductivity**. Give the solid
a short ID, condition and source. Enter a positive constant in W/(m·K)
and its temperature interval in kelvin. Leave an unknown uncertainty or
product tolerance blank. A tolerance needs a CLI with v10 support. The
companion builds the [two source files](../../examples/material-discovery/README.md)
locally. Save them, the private `.fsmcdpk`, the request and the report.
Keep private packs out of public catalogs.

For example, try 0.04 W/(m·K) from 280 to 320 K. At 321 K there is no
usable value. At 300 K choose **Use in a steady section…**, apply the
reading to `board` in the insulation slab and run it. **Pin section**,
then use **Look up conductivity…** to repeat at 0.06 W/(m·K). Cold-side
heat flow goes from 14.892 to 22.338 W/m at the same 20 K drop. Both
conductivities are illustrative. The section stores the card and claim
hashes and holds the value fixed. Check that the entire part stays in
the stated range. The lookup checks one temperature.

Search **Kowalski bronze**. Check the dry and GL-5 sources separately.
Expand the pair to see the rotating gray cast iron ring first and the polished
GBZ12 bronze block second. At 120 N and 0.5 m/s, the mean kinetic friction
coefficients are 0.186 [dry](../../examples/material-discovery/kowalski-2025-engjl250-gbz12-bronze-dry-interface.json)
and about 0.06433 [with 30 mg of oil](../../examples/material-discovery/kowalski-2025-engjl250-gbz12-bronze-gl5-oil-interface.json).
The tests lasted 1,200 and 3,600 seconds respectively. Neither measurement
predicts bearing life. Try 121 N to see a gap. The legacy coordinates keep
the reported SI values, including a flag for unknown ambient temperature.

Choose **Use μ** on a supported result, then run **Sliding work**.
The coefficient, normal force and speed travel together. Plot `slide.work_j`
and `receiver.temperature_k`. The solver sends all dissipated work to an
ideal receiver. Over ten seconds the two fixed coefficients give 111.6 J
and 38.6 J respectively. These are constant-slip estimates. They ignore
warm-up of the actual test rig, lubricant dynamics and wear. **Choose
sliding coefficient** returns to the two source tests.

Search **Jinshan curves** to see the [three field sweeps](../../examples/material-discovery/jinshan-n42-pristine-temperature-curves.json)
separately from those endpoints. At −350000 A/m and 353.15 K, the
plotted polarization J is about 1.167 T. Choose the derived flux density
at that temperature to see B ≈ 0.727 T. The signed field lowers B here.
The energy product uses B. All three temperatures share this field,
but the 120 °C curve has no entry at −500000 A/m.

For curves, **Change source temperature only…** keeps the field and all
other inputs unchanged. Check again to see whether that field is available.
This also avoids an exact-coordinate trap. A typed `-40degC` can convert to
233.14999999999998 K in binary arithmetic. Selecting the source's 233.15 K
uses its exact coordinate without expanding the allowed field or temperature.

After viewing a source or checking a request, **Use reported conditions**
lets you change several inputs together. For `Sn63 Mei`, choose 90 °C and
1.71 MPa, then **Check conditions** for 1.1 × 10⁻⁶ s⁻¹. The selector only
appears for examples with multiple exact points covering all requested
properties. It keeps the original SI coordinates in the request. Editing
the JSON switches to manual input until you reset or select another source.

For `Sn63 Mei` or `Hsu shear`, check a single rate and select **Calculate
creep**. The dimensions and hold time are editable assumptions. With the
Sn63 example at 65 °C and 5.39 MPa, 100 s across a 0.2 mm gap gives
0.2 µm of slip. Doubling the area from 1 to 2 mm² doubles the dissipated
work from 1.078 to 2.156 µJ at the same slip. **Download hold** saves the
native inputs and outputs. The estimate assumes constant stress and rate.

Search for `gold McPeak` or `silver McPeak` and choose **Check conditions**
to see [optical constants by wavelength](../../docs/MATERIAL_DATA_INVENTORY.md#visible-optical-constants-of-fresh-gold-and-silver-films).
The table pairs the refractive index `n` and extinction coefficient `k`
of a 300 nm film. Change **source fresh surface** to `0` to see which
measurements are available after aging. Both sources cover fresh films only.

When `fs-cli` includes `--features material-optics`, **Compute reflectance
by angle** calls the native renderer on those nine pairs. At 530 nm and
normal incidence, 76.11% of the incident power is reflected for gold and
98.69% for silver. Change the angle or download the spectrum to see all
81 results for one surface. This treats the metal as smooth and opaque.
The source gives no coating or scattering model.

Choose **Pin spectrum** for gold. In the same Materials dialog, look up
silver and compute its reflectance. Change the angle once for both
surfaces. The table compares matching wavelengths and reports the
change in percentage points. **Unpin spectrum** restores the power bars.

Try `A572 mill` and `A500 HSS` for specified minimum strengths, then
`Murray A572` for [coupon tests at different strain rates](../../docs/MATERIAL_DATA_INVENTORY.md#structural-steel-strengths).
Search for `A572 Lee` and enter `873.15K` in the temperature field for
the 600 °C reading. Under **Run assembly**, choose **A572 steel · stiffness
at two temperatures** and run the native comparison. Compare `room_extension`
with `hot_extension`. The slider on the warmer specimen takes longer to
complete a cycle. Replace `873.15K` with `473.15K` and check which is faster.
The [tabulated moduli](../../docs/MATERIAL_DATA_INVENTORY.md#stiffness-and-strength-of-two-structural-steels)
explain the reversal. Search for `Sarmanho` to compare the two tested A500
tube widths. The strengths are measurements and the modulus is an assumption.

For [Grade 60 reinforcing bars](../../docs/MATERIAL_DATA_INVENTORY.md#tension-in-two-sizes-of-grade-60-rebar)
search for `Gerdau`. Size 3 and size 5 came from the same heat. Size 4
returns no measurement. In **Run assembly**, select **A615 rebar · two
sizes from one heat**. Compare `extension_3` and `extension_5`, then change
both speeds to `0.12m/s`. Each peak extension halves in this elastic model.

For [A500 round tubes](../../docs/MATERIAL_DATA_INVENTORY.md#bending-two-a500-grade-c-round-tubes),
search for `Tousignant`. Try `0.325m` for the outside diameter, then set
the wall to `0.0093m`. The two dimensions must come from the same tube.
In **Run assembly**, choose **A500 steel · bending two round tubes**.
Compare `branch_tip` and `chord_tip`, then change each `250N` to `125N`.
The peak stress halves and the peak strain energy falls to a quarter.

For a comparison at 250 N, pin the original run. Open the same example,
choose **Use static equilibrium** and run again. The 6 m tubes now hold
about 15.624 and 0.921 mm of tip displacement. The sample clock indexes
load steps. Only the dynamic version predicts vibration.

To size a structure, open **Run assembly → Design a cantilever truss…**.
The [tracked study](../../examples/marquee/truss-cantilever-2d.fsim)
uses two pinned supports on the left, a 2 m span, 1 m depth and a half-metre
grid. Try 50 and 100 kN downward. The ideal estimate doubles. Rounding up
to available tubes and checking elastic redistribution gives about 28.01
and 38.94 kg. The ideal grid bounds do not apply to the cut list.

Try 50 kN down **or** 200 kN pull. The solver sizes one layout to carry
each load separately. The 27 tubes weigh about 44.16 kg. The drawing
shows the downward arrow and colours each bar by its largest absolute
force. The generated frame replays the pull case, which governs axial
stress here. Look for that separate report or its failure message. An
older companion can finish the study and still fail the frame energy
check. Save the study and sized frame as separate `.fsim` files. Run the
frame from the repository root with the A36 pack in the
[CLI contract](../../crates/fs-cli/CONTRACT.md). Tube lengths run between
nodes. The frame and buckling calculations use catalogue areas and the
study’s common inner-to-outer diameter ratio of 0.85. The section names
are labels. This estimate omits joints, bracing, local buckling and self-weight.

The frame report shows peak axial stress, combined stress and displacement.
Only axial stress enters the stated requirement. At 100 kN the combined
stress reaches about 198 MPa and displacement reaches 6.00 mm. The axial
stress is below the nominal limit, but the requirement remains indeterminate
because the example leaves six uncertainty terms unmeasured.

The [NASA M19 steel and Y30 motor examples](../../docs/MATERIAL_DATA_INVENTORY.md#electrical-steel-and-magnet-conditions)
distinguish tabulated magnetic data from a motor simulation.
For the magnet model inputs, search **ferrite Y30**, open **View source**
and select −100000 A/m. Switching between 293.15 K and 233.15 K keeps
that field selected. Read about 0.259 T and 0.300 T respectively. The
pointwise energy product −BH is in kJ/m³. A point on either descending
curve gives no return path after the field changes. **Use selected point**
passes the field, temperature and source conditions to native discovery.
The comparison below the curve shows each temperature at that exact field.
**No sample** means the source omits that coordinate. Choose a **Peak** button
to jump to the largest recorded −BH on one branch. For example, **Jinshan N42**
at 353.15 K reaches 268.65 kJ/m³ at −450000 A/m among the listed points.
The graph makes no claim between samples or about safe operating limits.

In **Run system scene**, choose **M19 coil · discharge and resistor heating**.
Run the [scene](../../examples/system/m19_discharge.json), inspect
`coil.current_a`, and pin the result. Change `coil · flux_wb` from
`0.016` to `0.008` and run again. Halving the initial flux linkage reduces
the initial current by a factor of about 30.5. Inspect `case.temperature_k`
for the heat dissipated in the load. The coil uses a reversible approximation
to the 14 NASA points. The load is the only heat source.

For a measured heat input, choose **Electrical steel · heat from measured
core loss** and **Choose measured loss…**. The [50PN-470 request](../../examples/material-discovery/steel-50pn470-kang-ahn-2026.json)
starts at 60 Hz and 0.6 T. Check it, choose **Set calorimeter to 0.9876 mW**
and run the scene. Pin `fixture.temperature_k`. Repeat at 400 Hz to put
14.603 mW into the same fixture. Over 300 s the two runs warm it by
0.345 K and 5.102 K. Changing the fixture capacity leaves the measured
power fixed. Typing your own power removes the measurement label.
At 150 Hz there is no measured point to apply.

At 60 Hz and a 0.6 T setpoint, choose **Replay fitted magnetic cycle**.
The 257 recorded field samples drive the three-branch magnetic model.
Select a point to compare its measured B with the prediction. The
preparation ramp is excluded from the closed loop. The model dissipates
about 165 J/m³ per cycle, or 9,895 W/m³ at 60 Hz. Compare this with the
analyzer's 9,926 W/m³. **Download cycle** saves both traces and the
energy balance. **Measured and fitted · CSV** keeps the sample index, H
in A/m and both B readings in tesla in their original order. A field can
occur more than once on different parts of the loop.
**View measured loss** returns to the measured heat input.

The [source and fit limits](../../docs/MATERIAL_DATA_INVENTORY.md#electrical-steel-and-magnet-conditions)
matter here. The heater uses the whole specimen's measured watts. The
illustrative fixture and bath are independent of the sheet test. Changing
their temperatures cannot change this constant heat input.

For a source without an example, search for **aluminum 1100 nist** and
choose **View source**. Open the conductivity at 77 K, select **Use these
conditions** and **Check conditions**. The NIST fit at this point gives
290.174 W/(m K). Change the temperature to 100 K. The pack carries only
the 77 and 293 K evaluations, so the request has no answer.

On a curve, drag the slider or click a point. **Use selected point** puts
the recorded coordinate into the request. **Download points · CSV** saves
the coordinates. For **50pn470**, select either B–H cycle to take both
field and flux from the same sample. On surfaces, the starting coordinates
come from one recorded pair. Other validity ranges start at their lower
bounds. Check these conditions before using the value.

Open **Discovery request · JSON** to inspect, edit or paste a
`frankensim.discovery.v1` request. Use `target` set to `properties` for
property packs or `materials` for a named material card. Older
axes marked `legacy` retain the SI number without a quantity type. The
browser uses the selected source folder only. A complete result means
that the requested properties are covered at those conditions.

To repeat the initial query from the repository root, choose a fresh output
path for the pack and run

```sh
frankensim material compile data/matdb/seed-v1/jinshan-n42-pristine-temperature n42.fsmcdpk
frankensim --json discover examples/material-discovery/jinshan-n42-pristine-temperature.json n42.fsmcdpk
```

## Run system scenes

Build the native system engine with the normal repository setup:

```sh
cargo build --release -p fs-cli --bin frankensim
```

Choose **Run system scene** above the workspace or in the command palette.
Pick a tracked model under **System example**, open a file or paste a
`frankensim.system.v1`, `frankensim.system.v0`, `frankensim.pipe-wave.v1`,
`frankensim.system.plane-section.v1` or `frankensim.electrothermal.layers.v1` scene. Each example keeps
its own edits for the page session. **My scene** returns to your local draft.
You can browse the examples and **Save draft** without a native executable.
The dialog shows the build command when the executable is unavailable; refresh its
status after building. The server normally uses `target/release/frankensim`.
Set `OBSERVATORY_CLI=/absolute/path/to/frankensim` for both the server and
the live Node test to use an existing binary. An explicit server `--cli PATH`
takes precedence. A missing explicit path makes the live test fail.

Choose **Physical input** to edit a scalar without searching the JSON.
Enter a value in the displayed unit and choose **Apply to draft** or press
Enter. **Save draft** and **Run scene locally** also apply the current field.
Other numbers, labels, units and tables keep their original spelling.
The picker covers recognized SI fields and explicit quantities on elements
and prescribed boundaries. It can change individual amplitudes in held
tables with up to 64 entries. Use the JSON editor to edit times and curves.

To compare insulation, open **Insulation specimen** and **Look up
conductivity**. Search for `eps nist` and **Check conditions**. This
[SRM 1453 query](../../examples/material-discovery/eps-nist-srm1453-2013.json)
assumes the specified lot and conditioning at 41 kg/m³, a mean of 297.15 K
and a 20 K difference. Choose **Use in a steady section**, **Apply to
material** and **Run scene locally**. The [specimen](../../examples/system/steady/insulation_slab.json)
passes 12.4884 W/m. Across 0.25 m of depth this gives the same 3.1221 W as
[the corresponding assembly](../../examples/assemblies/srm1453_slab.fsim).
Pin the section and try 46 kg/m³, then 47 kg/m³. Only the first lies within
the density range.

Transfers require a complete single-point result. The solver uses one
constant in every region assigned that material. The scene records the
chosen conditions and the pack and claim hashes in **Conductivity sources**.
The solver does not check whether the region matches the test conditions
or propagate the source uncertainty. Check the geometry, temperatures,
material state and direction before interpreting the result. Editing the
value via **Physical input** marks it as a manual override.

Try **Steady wall** and choose **Run scene locally**. The
[layered wall](../../examples/system-study/wall.json) loses 13.38 W per metre
of depth through the cold face. Choose **Pin section**, change
`foam · conductivity_w_m_k` from 0.04 to 0.08 W/(m K) and run again. The
loss rises to 22.99 W/m and the interface warms by 2.35 K. Check the
source notes if you change a conductivity. The values here are assumptions.

Open **What drives heat loss?** and run the [sensitivity study](../../examples/system-study/README.md).
The native CLI runs 2,560 solves of the current wall in at most 50 seconds.
The three displayed ranges replace foam conductivity, cold film resistance
and the sensor's horizontal position. For the original wall, insulation
has the largest estimated effect on cold-face heat flow. Switch to the
sensor temperature to see why its position matters for that reading.
The total includes interactions. The reported standard errors measure
variation between four independent designs.

Try narrowing the foam range to 0.039–0.041 W/(m K). The same wall should
now be most sensitive to the cold film. **Reset ranges** restores the
original intervals. Edits leave the previous results and downloads intact
until a new study completes. **Samples CSV** exports the numbered trials,
three sampled inputs and three probe values without display rounding.

Select **Lowest** or **Highest** to jump to the first trial with that
reading. Those extremes apply only to the sampled cases. **Replay trial**
runs the selected scene once and compares all three unrounded readings.
It uses the wall saved with the study and leaves your draft intact.
Use **Save trial scene** to take that case elsewhere. **All samples**
downloads the native response. Save **Study** and **Wall** together as
`study.json` and `wall.json` for a CLI replay. A cancelled, refused or
incomplete run leaves the last completed result available.

The [thermal bridge](../../examples/system/steady/plane_section.json) uses the
ISO 10211 case 2 geometry. Select a probe or boundary in the table to
locate it. Colours identify materials. Probe temperatures, signed exterior
flows and internal contact flows come directly from `frankensim --json system`.
**Show true proportions** uses the same scale on both axes. Positive exterior flow leaves the section.
Positive contact flow points towards increasing x or y, normal to the joint.
The exterior balance excludes internal transfers.

The pin lasts for the page session. Differences require matching geometry,
named regions, probes and boundary kinds. **Save solved scene** and
**Export full native report** keep the exact pair even after a draft edit.
The runner allows 64 materials, 64 regions, 256 boundaries and contacts
combined, 256 probes, 32,768 cells, 5,000 iterations and 60 seconds.
On a slow machine choose **Use 4 mm preview mesh** for the bridge.
It changes only the spacing in the draft. Outward flow through the outside
face is 9.5233 W/m in this preview and 9.4965 W/m at the original 1 mm.
Use **Mesh · maximum spacing** to set other values in metres.

Choose **Circuit board · copper trace pulse and cooldown**. Plot
`trace.temperature_k` from 0 s. At 3.5 A it reaches 298.445 K by the
time the current stops at 2.5 s. Change the first `drive` current to
1.75 or 4.5 A for peaks of 294.453 or 302.023 K. In the interval starting
at 0.015625 s compare `copper.heat_w`, `joint.heat_w` and `stack.heat_rate_w`.
The stack keeps carrying heat after switch-off. Only the copper stores heat.
The [transient scene](../../examples/system/copper_trace.json) uses the
PC1 board and constant solder, bond and board properties.

For steady operation choose **Circuit board · trace and solder heating**.
Run the [scene](../../examples/electrothermal/circuit_board.json) at
3.5 A, choose **Pin board**, then choose **Board construction** under
**Physical input** and select PC2. Run again to compare trace temperature
and Joule heat against the pinned solve. The trace runs about 0.431 K
cooler on PC2 in this example. **Drop** gives the temperature difference
across each layer. The solidus comparison uses the trace temperature.
It cannot establish a safe operating current.
This changes the plane count, total copper thickness, board thickness
and conduction distance together. Compare the face temperatures and
voltage drops. Choose **Solder alloy** to switch between Indium SAC305
and Array Sn63Pb37 at the same joint geometry. The command reads the
four selected cards. Use
`frankensim electrothermal <scene.json> --layers` for other cards.
[Sources and model limits](../../docs/MATERIAL_DATA_INVENTORY.md#current-through-a-copper-trace-and-a-sac305-joint)
apply to both examples.

Try **Resistor on silicon and alumina**. Run it, choose **K** for the case
temperature, then reopen the scene and change `load.a · current_a` from
4 to 2 A. After 30 s the case reaches 513.18 K and 360.08 K respectively.
In **W**, look for the 5 Ω resistor's 80 W or 20 W and the increasing heat
flow through the layers. Only the 1 J/K fixture stores heat. See the
[conductivity ranges and assumptions](../../docs/MATERIAL_DATA_INVENTORY.md#electrical-heating-through-silicon-and-alumina).

To use a material table, try **Nickel 200 wire**. Choose **Use step as
recording interval**, then run the scene. The interval starting at zero
includes `body.temperature_k`. The interval starting at 0.5 s includes
`wire.current_a` and `wire.resistance_ohm`. These are step readings, so
the first value is available only after the solver advances. At 1 V, the
1.778 g wire reaches 413.94 K in 60 s. Change `wire.a · voltage_v` to
0.5 V and it reaches 328.87 K.

**Nitrogen exchange between tanks** starts at 90 and 80 kPa. Supply
40 W to the second tank for a second and watch the pressure difference
change sign. Choose both pressure channels in the interval starting at
zero. The adaptive example takes smaller steps while keeping the same
recording times.

For steel and hot glass flywheels, try changing the cylinder radius.
At the same torque and duration a wider disc spins more slowly. The
glass example applies free thermal expansion at constant mass.
**Four-layer wall** compares two wallboard conditions on the same
[10 m² wall](../../docs/MATERIAL_DATA_INVENTORY.md#four-layer-wall).

In **Graded lumber**, compare `fir_rh15.x_min.temperature_k` to
`fir_rh65.x_min.temperature_k`. Both faces receive 50 W/m². After
ten minutes the first warms by 4.94 K and the second by 4.38 K.
The labels identify conditioning humidity. Each board keeps its
initial moisture during heating. The [lumber cards](../../docs/MATERIAL_DATA_INVENTORY.md#graded-lumber)
combine measured bending data with estimated thermal properties.

Some examples were written to report only a final state. Open **RLC discharge
and resistor heating** and choose **Use step as recording interval** to add
`sample_every_s` to your draft. For v1 this copies the step and its unit into
`sample_every`. The option appears only when the field is absent and the
recording fits the limits below. You can enter a longer interval yourself.
The file on disk stays unchanged. Run the draft, choose **C** and put the
capacitor's charge on the X axis, then choose **A** to see the current spiral
inward as the resistor heats the air.

In **Battery discharge and heating under load**, use the step as the recording
interval. Choose **K** and set **X axis** to `cell.remaining_charge_c`. Watch
the load and the cell's two internal heat stores warm as charge falls. Choose
the second recorded interval to see terminal voltage, current and heating
power. The example uses an illustrative flat 12 V open-circuit curve.

For **Battery and buck converter**, record each step and compare
`d.motor_current_a` with `d.converter_current_a`. Switch to the interval
after the first step for the individual heat rates. The two shafts are
free. Their angular momenta sum to 13.6 N·m·s throughout the run. You can
change the initial charge fraction in `d.start · soc` before running.

**Synchronous motor · geared startup** opens the original three-second
drive. Choose **Use first 100 ms** to change only the duration in the
editor. The 200 µs step gives 500 controller samples and a recording every
10 ms. Compare the three `phase_*_current_a` traces. Select the interval
beginning at 10 ms to inspect gear torques and tooth force. The 20-tooth
driver turns the 40-tooth gear in the opposite direction. The torques
have a 2:1 magnitude ratio. Run the full scene from the repository root
with `frankensim --json system examples/system/synchronous_drive_gears.json`.
Keep its sibling `assemblies/packs` folder in place if moving the file.

In **Transformer and two magnetically coupled loops**, record each step.
Compare `k.flux2_wb` with `k.flux3_wb`. In the later interval, heat
appears in both resistors. For **Capacitive fingertip**, compare the
contact reaction during each current pulse with the open gap between
pulses. The simulated pad has a return spring and a variable capacitor.
To change the second pulse from 5 to 4 mA, apply `-4` to
`film.field · current [5] at 100 ms` and `4` to `[7] at 125 ms`.
Edit both so the capacitor discharges fully. The menu preserves the
times and units of each hold.

Pin the run at the original currents, then load **Expanding dielectric
fingertip**. Plot `load.position_m` and `film.charge_c` on each run.
The negative of the load position gives travel. At the same charge, the
expanding film exerts twice the electrical pull at the initial gap.
To compare at equal initial pull, set **Scale all current holds · film.field**
to `0.7071067811865476` (1/√2) in the expanding scene. This multiplies the
currents in the current draft, preserving times and signs for both pulses.
The multiplier resets to one after each edit. Look for the change in travel
and compare `film.net_force_n`, which includes the film's own elastic return,
with `tip.reaction_n` at release. These idealized films have no voltage rating.

For saved files named `observatory-report.json`, the run library shows
the first selected channel, any additional channel count and the recorded
time interval. Focus a signal plot and use Home or End to inspect its
first or last sample. The left and right arrows move by one recorded row.

**Two moving bodies heat a three-cell lining** routes the damper's heat
into cell 0. At 4 s, cells 0 and 2 have warmed by 0.247 K and 0.038 K.
Vary `lining.cells[0] · mass_kg` to explore the thermal inertia of this
illustrative cell. The volume stays fixed. In **Sliding and spinning
puck**, compare translation, spin and ice temperature. The contact patch
turns both kinds of kinetic energy into heat.

The capacitor and inductor examples with a moving gap report attraction and
the gap speed alongside charge or flux linkage. Try **A sliding block heats
the lining and stops** or **A moving bow catches a vibrating string** to see
how slip ends. The bow example uses a single mode. **Oil thins as it flows
through a pipe** uses an illustrative Carreau–Yasuda viscosity law.

Try **Phase change · heated store**. The 1 kg store begins at 290 K. Change
`power_w` from 10000 to 5000 and choose **Run scene locally**, then
**View native channels**. At 24 s the heater has supplied 120 kJ. Warming to
300 K takes 20 kJ and melting the whole store takes another 200 kJ. The
reported liquid mass fraction should reach 0.5 while the temperature stays
at 300 K. The curve in the scene is an authored example. It gives no measured
material properties or phase kinetics.

In **Heat flow · 2 mm coupon and solder states**, run the scene and plot
`coupon.x_min.temperature_k` and `coupon.x_max.temperature_k`. These
area means begin after the first step. The hot face receives 30 mW and
the back face is insulated. To change the [measured state](../../docs/MATERIAL_DATA_INVENTORY.md#heat-flow-through-solid-and-liquid-sn63pb37),
choose **Choose thermal properties…**, check the conditions, select
**467.85 K · molten**, and check again. Set the coupon properties and run.
The back face rises about 0.192 K in 3 s, compared with 0.241 K for the
solid. This compares separate constant-property experiments. The molten
sample stays still. Use the reflow scene below for a phase transition.

In **Solder · SAC305 and two Sn63Pb37 heat capacities**, plot the three
`liquid_mass_fraction` channels. Each 14 mg sample starts at 440 K
and receives 0.25 W. At 2 s SAC305 is 36.57% liquid. Sn63Pb37 is
77.16% liquid with the assumed solid heat capacity and 78.15% with
the Coining bulk value. Both are at 456.15 K.

Set `sn63pb37_heater` and `sn63_coining_heater` to 0.325 W, leave
SAC305 unchanged, run again and select all three temperatures. The
Sn63Pb37 samples leave the plateau and reach 461.08 K and 463.18 K
respectively. SAC305 still reaches 491.25 K.
The [enthalpy inputs](../../docs/MATERIAL_DATA_INVENTORY.md#solder-heating-comparison)
include assumed heat capacities. This illustrates an energy balance in
isolated samples. It does not prescribe a soldering process.

In **Solder · three molten samples cooling on one block**, choose
all three liquid fractions. The two Sn63Pb37 curves coincide during
freezing. Select their temperatures to see how they separate after
freezing. Increase **block · capacity_j_k** from 0.1 to 0.5 J/K and
run again. At 4 s the block reaches 299.57 K instead of 323.69 K.
Under **Materials**, search for `Fros` to inspect the
[cooling measurements](../../docs/MATERIAL_DATA_INVENTORY.md#solder-solidification).
Try `7mg`, `14mg` or `21mg` for the specimen mass.
The cards refuse intermediate masses.

In **Flexible PVC · pull and release five blends**, choose all five
`energy_in_j` channels. At 0.6 s, the negative values show work leaving
each grip. The center blend needs 15.16 µJ. Change `pvc3 · stiffness` from
3032 to 6064 N/m to represent a second identical strip in parallel. The
required work doubles. See [the active length assumption and source](../../docs/MATERIAL_DATA_INVENTORY.md#flexible-pvc-and-polyethylene-films).

In **Stick, slip and heating on a moving belt**, plot `friction.stuck`,
`friction.slip_m_s` and `lining.temperature_k`. The block slips when it can no
longer follow the belt's acceleration. The lining warms until the block catches
up. **A stick strikes a vibrating surface** shows another distinction. The
head's modal velocity is mass-normalized (m·√kg/s). Select
`head.strike.velocity_m_s` for the physical velocity where the stick hits.

**Stored energy in a relaxing mount** starts with two bodies at rest. Compare
the opposite x velocities with `mount.connector0.branch0.energy_j` and
`casing.temperature_k` as the stretched branch unloads. The body networks
accept explicit masses and principal inertias. Solid cards require the CLI.
For intervals with over twelve channels, the chooser preselects the changing
ones if they fit. You can still select any constant, including a fixed orientation.

In **Roof drainage during and after rain**, compare `roof.drain.depth_m` and
`roof.corner.depth_m` across the three-by-three grid. The inlet shuts at 3 s
and the rain stops at 5 s. Plot `roof.outlet_m3_s` and `roof.volume_m3` to see
why the roof still holds water at 10 s. The example supplies 3.75 litres in all.

**Four-stroke engine driving a generator** records cylinder pressure, effective gas
volume and shaft speed. The open-valve strokes hold the model volume at its
maximum. Choose the interval starting after the first cycle to inspect cycle
work, fuel heat and efficiency. The optional closed-cycle calculation in the
full report is a separate model evaluated at the last cycle's mean speed.

Choose **Engine NOx · fixed speed and specified mixture**. Run the scene,
choose **View native channels**, then **Final readings → cylinder ·
4-zone NO by crank angle**. Scrub the expansion to compare the finite-rate
and equilibrium NO concentrations. The readout gives pressure, burned fraction,
NO₂ and each zone's temperature. These are ungraded, pre-catalyst estimates.
The composition calculation uses its own heat release and leaves shaft work
unchanged. To compare spark timings, pin the run. Reopen the same example
and change `burn_start` from `-20 deg` to `-5 deg`. Run again. The current
cylinder's plot overlays the reference NO curve for the same cylinder name.
Each point uses its own recorded angle relative to compression top dead centre.
The slider follows the current run and shows the change only at angles
recorded in both runs. Swap runs to follow the other samples. Compare the
mixture heat and shaft model fuel heat above the plot, then search for
`last_cycle_work_j` in the final readings.

**Engine NOx · generator and heat-derived mixture** derives the
lean mixture from the heat supplied in the last complete cycle. Compare
the two heat readings, change the zone count and check the change in NO.
To work offline, save two JSON reports and drop them together. The CLI
also produces these files with `frankensim --json system` and
`examples/system/engine_methane_nox.json` or
`examples/system/engine_methane_emissions.json`.

Set `equivalence_ratio` to `1.05` and compare a cold and hot catalyst
by changing `pt_rh_temperature` from `350 K` to `750 K`. The card estimates
conversion at a specified temperature. It does not predict warm-up. The
chart shows NO during expansion. The outlet reading below it is NO plus
NO₂ at the model's assumed exhaust opening, after treatment.

In **A compressed-air tank drives a piston**, compare the falling tank pressure
with chamber pressure and piston travel. The valve's mass and enthalpy rates
start after the first step. In **Frictional heating between a pad and a disc**,
the two bodies share a 30 W input. The contact plane has no thermal storage,
so its temperature first appears after the solver balances the heat flows.

In **Water hammer · closing a valve**, open **Compare valve closing times**.
Enter `0.5, 1, 1.35, 1.5, 2`. The [600 m pipe](../../examples/scenes/water_hammer_pipe.json)
already specifies a 0.25 s closure. All six runs use the same 2.4 s window.
At 1.35 s the peak falls below 1.6 MPa but the solver still flags cavitation.
At 1.5 s the peak is about 1.458 MPa and there is no flag. This single-phase
model can report negative pressures. It flags a vapour threshold crossing
without simulating cavity growth or collapse. These trials give no operating
approval or continuous threshold.

Select a row to plot its pressure histories. Pin the run and open another
row for the change in whole-pipe peak. **Download comparison · CSV** keeps
the extremes and both flags. The chart uses the actual probe positions
and retained samples. Long runs can omit intermediate times from the chart.
The peak covers all positions and time steps. The liquid solver completes
its last characteristic step, which can end just past the requested time.

In **Gas shock tube · pressure across a diaphragm**, run the [air example](../../examples/scenes/gas_shock_tube.json)
and choose **View native channels**. The 0.25 m request samples the cell
centred at 0.2525 m. **Final gas profile** shows pressure, density, velocity
and temperature along the tube at 0.6 ms. Pin this run, change the left
pressure from 100000 to 120000 Pa, and run again. The dashed profile uses
the same gas card and final time. The cursor compares matching cell positions.
Download the profile in SI units or reopen a native report with **Import**.

The pipe examples use `frankensim --json system <scene.json>`. The viewer
admits 4 to 4096 cells and up to 64 probes. The solver selects the time step.
One comparison runs its cases sequentially under the dialog's shared timeout.

Closing the dialog preserves the edited draft. For element scenes, the viewer sends the selected
interval to the native solver and plots its sample times unchanged. Set
the sample interval to request recorded channels. In v1, use `duration`, `step`
and `sample_every` with explicit clocks such as `"100 ms"` or
`{"value": 0.01, "unit": "s"}`. The local runner accepts native time symbols `s`, `min`, `h` and their SI-prefixed forms, including `ms`, `us` and `µs`, to bound the requested work. Physical parameters retain
their authored units. Use an array of elements with unique `id` fields or an
ID-keyed object. The v1 report carries the native digest of the submitted source
text and the element IDs. In v0 the clock fields remain `duration_s`, `step_s`
and `sample_every_s`. The browser and companion validate
the scene before the native kernel checks and solves the physical model. Native
execution shares the existing single-job slot, cancellation and 60-second limit.
Errors and cancellation preserve the previous accepted result and the scene draft.

This route supports mechanical, electrical, thermal, control, gas and
hydraulic models. In v0 the companion can stage the tracked nickel, oil,
steel, glass, aluminum contact and nitrogen files used by the examples.
The dialog names the files needed by the current draft. **Save draft**
downloads JSON. To replay it with the standalone CLI, keep the referenced
subdirectories of `examples/system` next to the JSON. Launch the server
with `--results DIR` to keep each run's inputs together with its report.
Use the standalone CLI for other pack paths and stores. Tracked `.fsim`
assemblies run through **Run assembly**. Element scenes are bounded to a 1 MiB scene,
64 elements, 256 connections, 100,000 planned steps, 32,768 samples and a conservative
200,000 recorded-value forecast. The planned-step budget also accounts for
controller events between physical steps. Each runoff or conduction cell, rigid body, connector
and relaxation branch counts as one element for the combined limit of 6.4 million
planned element steps. A conduction grid accepts up to 64 cells per axis
and 4,096 total. A runoff grid supports up to 16 named depth and speed
probes. Circuit branches, matrix dimensions, timeline cells and links,
and switch substeps also count toward the work or recording limits.
The companion admits up to 2,000 synchronous drive steps across all
drives and stages the one bundled spur gear pack in the saved folder.
The complete native report is limited to 8 MiB.

After execution, choose up to twelve channels sharing the same recorded interval.
The resulting run is labeled **Local engine**. Channel values and source times are
preserved exactly, with separate unit tabs and no trimming, filling or interpolation.
The inspector shows the energy residual and available accounting terms for the
whole scene. **Change channels** creates another view of the same report without
running the solver. **Download scene JSON** saves the input of that local run,
even after the editor changes. Save it before refreshing the page. Imported and
restored reports have no associated local scene and are marked unverified.

**Final readings** shows the values at the reported end time, including
quantities that never appear in the recorded channels. Try `closed_cycle`
on the four-stroke engine. Pin a system run before opening a second one
to compare fields with matching element names, kinds and coordinate names.
The change is current minus reference where both readings have a known unit.
Check both end times before comparing.
**Unavailable** means a null reading. **Absent** means the other report
has no matching coordinate.

Drop two native system JSON reports together to compare them directly.
The first is the reference. **Swap runs** reverses the comparison. A single
system report with fewer than two samples opens its final readings directly.
These views preserve the original reports and leave the current plot alone.

**Export native report** saves the complete original report from a local run or an imported system result, including its ledger,
final states and channels outside the current plot. Snapshot and CSV exports contain
the selected channels only. Dismissing channel selection retains the completed
report: reopen **Run system scene** to select again or export it. Editing or running
another draft does not replace this report unless execution completes successfully.
The completed report and draft remain available for the page session. Accepted runs
also retain their full report within the existing 3 MiB browser-storage budget;
restored reports are validated and remain labeled **Restored**, not authenticated
native results. Export the full report for durable retention.

## Run and inspect canonical `.fsim` assemblies

Choose **Run assembly** above the workspace or in the command palette. Pick a
tracked model and inspect or edit the `.fsim` source. Both execution paths leave
the gallery files unchanged.

Try **Cross-laminated timber · three or five layers** to see how the same
100 mm thickness can give very different deflections across the face grain.
Compare `l3s_across_tip` with `l5s_across_tip`, then try the `along` cuts.
In **Red pine · pressure treatment and bending**, compare `control_midspan`
with the three pressure groups. The [material notes](../../docs/MATERIAL_DATA_INVENTORY.md#pressure-treated-red-pine)
explain why those small differences cannot establish a pressure trend.

For **Tungsten · bending and heating**, run the transient and inspect
**tip_position**. Select K under **Quantity unit** and press End on
the plot. The beam warms by 20.39 µK. Change all three `300K` entries
to `500K` and run again for 32.05 µK. The readout keeps the reported
temperature and shows the change from the first timestamped reading.
The [handbook reference](../../docs/MATERIAL_DATA_INVENTORY.md#bending-and-heating-of-fully-dense-tungsten)
describes fully dense material. In **Materials**, search for `tungsten fully`
to inspect the two sets of properties.

For **Metals · heat flow through five cubes**, run the stationary analysis
at 300 K. A 1 K difference across 10 mm gives 0.073 W through Ti-6Al-4V,
0.76 W through AZ31B, 1.74 W through tungsten, 4.29 W through silver and
3.17 W through gold. In the titanium part change the first box dimension
from `0.01m` to `0.02m`. Only its heat flow halves, to 0.0365 W. Each
conductivity is held at its 300 K value. The [source notes](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-five-metals)
distinguish the alloys, pure metals and additional test conditions.

For **Firepanel A1 · density tolerance and travel**, open the speed
requirement after the transient run. The nominal 15 kg board ends at
0.400 m/s, below the illustrative 0.410 m/s limit. At the low end of
the [stated density range](../../docs/MATERIAL_DATA_INVENTORY.md#a-board-with-a-declared-density-tolerance)
the same 12 N push gives about 0.417 m/s. Inspect **Product tolerance**
and **Source uncertainty** separately. The measurement uncertainty
is unknown, so the overall decision stays indeterminate.

For **Soil · moisture and heat flow**, run the stationary analysis and pin
the result. Double the thickness of `gravel_saturated` from `0.1m` to
`0.2m`. Its heat flow drops from 28.583 to 14.292 W. The other five
layers stay unchanged. In **Materials**, search for `PS6 clay` and choose
**Check conditions**. Switch among the four preparations. The dry sample
has less than 2% water. Selecting 2 as an exact value is unsupported.

For **Limestone · heat flow at four core depths**, keep the geometry
fixed to compare vertical heat flow through four samples. In **Materials**
search for `Madera`, choose **Check conditions**, then change depth using
the menu of measured intervals and porosities. The [source notes](../../docs/MATERIAL_DATA_INVENTORY.md#soil-moisture-and-rock-cores)
describe which moisture and bedding conditions the authors reported.

For **Asphalt · binder and compacted hot mix**, run and pin the stationary
solution. In `hot_mix` change the first box dimension from `0.05m` to
`0.1m`. Its heat rate falls from 3.5525 to 1.77625 W. The independent
bitumen sample still carries 0.336 W. To see how the mix was compacted,
open **Materials**, search for `Doruk` and choose **Check conditions**.
The [pavement notes](../../docs/MATERIAL_DATA_INVENTORY.md#heat-through-bitumen-and-compacted-asphalt)
also explain how the probe position affects a separate limestone mix.

For **Adhesives · epoxy and silicone heat flow**, run the stationary
comparison and pin it. In the `tcf` part, change the first box dimension
from `0.0005m` to `0.001m`. Heat flow through the thicker epoxy falls from
0.8 to 0.4 W. The other rates stay fixed. The [material notes](../../docs/MATERIAL_DATA_INVENTORY.md#adhesive-and-sealant-layers)
explain the cure conditions and the limits of a bulk heat estimate.

To reopen a download, drop one `.fsim` on the page or choose **Open .fsim…**
in the assembly editor. The opening assembly ID selects the gallery's pinned
card packs even if you renamed the file. Keep that ID when editing. The source
must be UTF-8 and at most 256 KiB. Opening a file does not run it. You can
review it, use **Save draft .fsim** before solving, or reset to the tracked
example. Reset pending edits before opening a different source. A source file
does not include the selected analysis mode, results or external packs.

**Run in browser** sends a transient draft to a dedicated local worker. Try the
forced oscillator, pin the run, choose **Edit this run**, and change
`(constant 10N)` to `(constant 20N)`. Run again and compare the displacement
with the dashed baseline. Select the velocity tab for the other probe. Snapshot
JSON retains the exact source and recorded values. **Download .fsim** saves just
the source. Expand **Energy breakdown** to inspect the window's energy terms.
**Download window ledger** saves the original JSON returned by the Rust
solver, including per-component balances. Snapshots keep that text through
export and restore. Older snapshots with only a residual remain readable.
Imported and restored results are unverified. The residual measures energy
accounting and gives no bound on the physical error.
Use **Run native analysis** for requirement verdicts and full reports.

### Compare appliance temperatures

In **Run assembly** choose **Kitchen · Electric fryer** and **Run in browser**.
Pin the result, choose **Edit this run** and change `(constant 17400W)` to
`(constant 8700W)`. Run again. At 400 s the predicted oil temperature drops
from about 423 K to 359 K. Switch to the shell probe to see how much of that
change reaches the outside. This full-box example contains 25.58 kg of
heat-transfer oil. It uses aluminum and a large water reservoir as thermal
stores.

For the nominal fill, choose **Kitchen · Electric fryer · 50 lb charge**.
The [assembly](../../examples/assemblies/fryer_charge.fsim) uses the
[reference](../../data/kitchens/references/astm-f1361/f1361-electric-fryer-17kw-50lb.json)
vat dimensions and measured full power. The 22.68 kg charge occupies
168.9 mm of the 190.5 mm depth at the card's reference density. The wetted
area follows from that depth. A 2 mm Type 316 sheet represents the floor
and sides. The room is a fixed thermal bath. The oil card, steel grade,
thickness and interface resistances are modeling choices. With the same
power edit, oil temperature at 400 s moves from 439.32 K to 367.48 K.
Both examples use constant power with no food or thermostat. Neither
establishes an ASTM grade.

The oven, gas range and holding cabinet also support browser runs. Use a
current assembly runtime that reads the water card. For example, if Instrument
Lab has a compatible build, set `OBSERVATORY_WASM_DIR` to
`apps/instrument-lab/public/live/assembly` when starting the server from the
repository root. The induction hob, griddle, idle hot top and two
walk-in pans use **Run native analysis**. The pans model water during the
initial cooling window. Neither model predicts freezing or establishes food
safety. The companion's 60 s deadline can stop a large solve early. You can
also import `frankensim --json explain` output from the CLI. If the recorded
stages include probes and lack a final report, the viewer labels the result
**Partial run**. You can inspect and pin the readings. A successful `explain`
means the ledger could be read.

For a shorter native run, select a walk-in pan and choose **Open separate
pan cooling scene**. You can also find both pans in **Run system scene**.
The [refrigerator](../../examples/system/refrigerated_pan.json) runs for
3,000 s at 277.05 K. The [freezer](../../examples/system/freezer_pan.json)
runs for 1,600 s at 255.35 K. Each has its own draft. The shortcut opens
the system example with any saved edits to that example. It does not copy
edits from the assembly.

Select the interval starting at 0 s and plot `pan.max_temperature_k`.
The warmest node starts at 330.35 K and ends near 326.37 K in the refrigerator.
Change **All 3 prescribed temperatures** to 293.15 K and repeat. The warmest
node now ends near 327.57 K. To see the face means, choose **Choose recorded
channels** and the interval starting at 200 s. The mean on the broad face is
`pan.z_max.temperature_k`. The three heat rates measure heat leaving **one
eighth** of the pan. Multiply their sum by eight for the whole pan under the
same symmetry assumptions.

The model uses three insulated symmetry planes and a 4 × 7 × 2 grid.
Each exposed face exchanges heat with the air at an assumed 10 W/(m² K)
using its mean temperature. The water card supplies conductivity and heat
capacity as functions of temperature and fixes density at 300 K. The warmest
node is distinct from the assembly's centre thermocouple. The coldest node
is particularly sensitive to the mesh. In the refrigerator, changing the
grid to 6 × 8 × 4 moves that final reading from 298.84 K to 294.50 K.
The model omits fluid motion, evaporation and freezing. It cannot determine
food safety.

For **Cement paste, mortar, brick and wallboard**, pin the original, then
change the first brick length from `0.1m` to `0.2m`. Only its heat rate
should halve. For the same brick in a two-layer wall, choose **Run system
scene** and **Brick and wallboard · five two-layer walls**. Each wall has
one brick layer and one board. The system scene uses explicit conductivity
tables. [Materials, conditions and expected rates](../../docs/MATERIAL_DATA_INVENTORY.md#brick-and-wallboard)
explain which values come from tests and which are CFAST inputs.

For **Insulation before and after conditioning** run and pin the original.
Reopen **Run assembly**, choose **Apply exposure tests**, then run the
edited model. Check the **Current − pinned** column. Rigid polyurethane
and XPS use different aging procedures. Cellulose changes both moisture
conditioning and packing density. Glass fiber, EPS and mineral wool stay
fixed. [Test conditions and sources](../../docs/MATERIAL_DATA_INVENTORY.md#insulation-before-and-after-conditioning)
give the expected rates and limits for each comparison.

For a steady heat flow comparison choose **Nylon and acetal slabs** or
**PET and cast acrylic slabs**. Run the stationary analysis and compare heat
rates in watts. Both require the grade-specific packs listed in the
[material inventory](../../docs/MATERIAL_DATA_INVENTORY.md). That page gives
the pack commands if they are missing.

Choose **Kraft liner and corrugated board** to compare a single liner with
the B-flute wall made with that grade on both sides. Run the stationary
case and pin it. Change both hot faces from `296.65K` to `297.65K` and run
again. With the material properties fixed, both heat rates double. In
**Reported quantities**, **Current − pinned** is the change in the row's
unit. A dash means there is no unique pair of single readings with the
same name, kind and declared unit. The comparison columns appear only
when at least one pair qualifies and neither report is flagged as partial.

To measure the effect of arithmetic precision, run the forced oscillator in
the browser. Expand **Block precision** to see the solver's setting and the
model selected for each part. Choose `f32` or `mixed`, select **Pin run &
review precision**, then **Run in browser**. The editor changes the
`(precision …)` clause in the source, so a downloaded assembly replays that
choice. Mixed precision uses single-precision wires and double-precision
accounting. Components vary in which operations use the selected precision.

**Largest absolute differences** compares the selected and pinned runs of
the same gallery assembly. Choose a probe to move the chart to the first
sample with the largest difference. This compares recorded values, including
the effects of any other edits. It gives no bound on physical error. Probe
names and units must match uniquely, and all sample times must coincide
exactly. Different time grids still appear as overlays. To change precision
on a restored or imported snapshot, run its source in the browser first.

### Select a spring for two loads

Choose **Run assembly**, **Forced damped oscillator** and **Transient**.
In **Spring stiffness · two loads**, enter `0.005` m for the position at
50 ms. **Size and replay** runs the [spring study](../../examples/studies/spring_two_loads.fsim)
on the local engine. A Latin hypercube gives eight stiffnesses from 100 to
12,000 N/m. The study tries each at 10 and 25 N. It ranks designs that
keep the maximum sampled velocity at or below 0.4 m/s under both loads
first, then favors the smaller worst position error.

At the 5 mm target, the best sampled spring is about 7,030 N/m. Its two
positions are 2.757 and 6.894 mm. The 10 N case misses by more and opens
in **View 10 N replay**. Try `0.001` m to see the binding load change.
The limit applies only at the 1 ms sampling times.
Uncertainty is indeterminate. The search cannot establish that any spring
is optimal over the full range.

To inspect an alternative, choose its rank, then **Open at 10 N** or
**Open at 25 N**. Run or save that assembly. Reset it to return to the
ranking. **Download study** saves the plan with its target, while
**Download design receipt** saves the ranking and the two selected results.
Use **Import a run** to read that receipt offline.

### Compare load inputs

To compare several loads, run **Forced damped oscillator** in the browser
and open **Compare input trials**. Try the target and limit from the
[oscillator study](../../examples/studies/forced_oscillator_adjoint.fsim).
Enter `13, 14, 15` in N, set the final `mass_pos` target to `0.009` m and
set a final `mass_vel` upper limit of `0.32` m/s. The current 10 N load
is included. At 50 ms, 15 N comes closest to the target but exceeds the
velocity limit. The closest listed load within the limit is 13 N.

Select any row to inspect its trace or download its exact assembly. The
original stays pinned. Try lowering the limit to `0.2` m/s and choose
**Compare trials** again. None of the four loads qualifies. Changing the
goal reuses the same samples while the full group is in the current
session's run library. Changing one load runs only the new case.

Each comparison accepts up to five distinct alternatives for a constant
source, applied from time zero. The trials share a 60-second deadline.
The limit is inclusive and applies only at the final sample. Ties favor
the original, then entry order. The result describes the entered candidates
only.

**Optimize between values** uses the local native CLI and the browser runtime.
For the oscillator, enter `2, 25` in N, target `mass_pos` at `0.009` m and
limit `mass_vel` to `0.32` m/s. The search starts at the original 10 N.
It may choose any value between the smallest and largest inputs, including
the original. Intermediate entries are used only by **Compare trials**.

The local server runs `frankensim study` with the exact assembly from the
original run and the gallery's pinned packs. The CLI chooses the solver
automatically. The study allows 60 evaluations, 30 iterations and 64 MiB.
The study and a fresh browser replay share a 60-second deadline. The plot
shows the replay with the original pinned. A refusal, exhausted budget or
cancellation leaves the previous runs and unsaved draft in place.

In one run the solver selected 13.3438 N. Displacement reached 8.0945 mm
and velocity reached 0.31147 m/s at 50 ms. This point cleared the nominal
velocity limit. Its robustness was indeterminate. Neither the target nor a
global optimum is guaranteed. Use **Download study receipt** during the
session to keep the CLI's original JSON, including the stopping reason and
any gradient checks. The selected assembly and trace can be saved separately.
For multiple design variables, custom studies or a durable design ledger, use
[`frankensim study`](../../examples/studies/README.md) directly.

**Size and replay** in **Run assembly** changes one dimension of a tracked
model. Enter a positive target under the editor. Reset any edits first.

- In stationary mode, select **NIST SRM 1453 insulation slab**. The
  [adjoint study](../../examples/studies/srm1453_slab_adjoint.fsim)
  searches thicknesses from 12.86 to 13.88 mm for the requested heat flow.
  Try 3.16 W. The solve checks the objective gradient and allows 40 evaluations.
- Select **Single-acting N₂ gas piston** and switch to modal analysis. The
  [Nelder–Mead study](../../examples/studies/gas_cavity_modal_tuning.fsim)
  varies cavity height from 120 to 300 mm for up to 20 evaluations.
  Compare 13.5 Hz with 30 Hz. The latter drove the search to the lower
  height bound at about 15.52 Hz in a local run.
- Select **Free balance on spiral hairspring** in transient mode. The
  [rate study](../../examples/studies/hairspring_rate_study.fsim) searches
  blade thicknesses from 40 to 65 µm. Try 4 Hz, or 28,800 beats per hour
  at two beats per cycle. The companion measures frequency from zero
  crossings of the replayed angle and checks it against the study result.
  The 4.5 rad swing limit is a separate requirement. Try 8 Hz to see
  the gap at the upper thickness bound. This model omits the escapement.
- Choose **L4 laminar flat-strip fin conjugate heat transfer**. Try both
  spacing searches. One minimizes the hottest cell temperature at 20 s.
  The other maximizes heat drawn from the base at 20 s, including heat
  stored during warm-up. Each result shows both readings for one half-pitch.
  The temperature cap applies to the maximum over the whole run.
  Wider channels leave thinner fins. The [grid comparison](../../examples/studies/README.md#interpreting-the-fin-search)
  shows why small differences on this mesh cannot establish a preferred
  spacing. Neither study evaluates fan power or pressure drop.

The target only guides the search. The server checks that a fresh solve
reproduces the selected result using the same material packs. All stages
share a 60-second deadline. The panel shows the remaining gap and the
original assembly requirement separately. A small gap can still leave
the engineering verdict indeterminate. **View replay** opens the probes
and uncertainty terms. **Download selected .fsim** saves a runnable copy
without changing the editor. Choose modal analysis again when reopening
the piston. **Download design receipt** saves the solver's original JSON
including the stopping reason and references to the search history.

Drop the JSON back onto Observatory to inspect the selected inputs, their
bounds, the objective and nominal limits offline. The last trial can differ
from this selection. The viewer shows the solver's robustness assessment
separately. For multiple operating scenarios, the table marks the binding
case. The greatest constraint violation takes priority over the worst
objective. **Original receipt** returns the imported JSON unchanged.

This also works for **source-study.json** and completed native
`frankensim --json study` assembly design estimates with a selected point
(up to 8 MiB and 256 entries each for continuous inputs, cards, constraints
and scenarios). The view treats claims as unverified, leaves your current
run in place and never opens a path from the receipt.

**Download study** saves the search that produced that result, even if
you have since changed the target. Drop the study on the page or use
**Open .fsim…** to restore the original model, analysis and target. For a
fin study, the editor highlights the matching objective. Review the settings,
then choose **Size and replay** or the fin objective to run the search again
using the current gallery files. Opening the study never starts a solve.

**Estimate probability** runs either of two tracked uncertainty studies
from **Run assembly**. Enter an upper limit below the source editor.
Changing this limit leaves the assembly's requirements intact. Reset an
edited assembly to use its original study. The marker shows the estimated
chance of meeting the limit under the study's input assumptions.

- Choose **NIST SRM 1453 insulation slab** in stationary mode. Compare
  `3.35` W and `3.13` W. The study varies thickness, face temperatures and
  conductivity with a fixed seed. The band shows the 95% anytime confidence
  interval for the pass probability. All 108 samples can pass while the
  lower bound is only about 85%.
  **Estimate probability** uses the original 13.43 mm board. After sizing,
  choose **Compare selected board** to run both thicknesses at the same
  upper limit. Each board has its own interval. These intervals do not
  measure uncertainty in the difference. The study and receipt downloads
  still refer to the original board. Comparison requires the entire
  ±0.25 mm tolerance to fit within the 12.86–13.88 mm production range.
  Try a 3.16 W design target and a 3.13 W upper limit.
- Choose **Single-acting N₂ gas piston** in transient mode. Try `300` K
  and `300.25` K. A first-order approximation propagates a uniform ±60 N
  force tolerance to the temperature at 20 ms. The estimate applies only
  at that instant. It has no sampling interval.

**Download receipt** saves the original CLI result. Drop the JSON on the page
to inspect the reported estimate without a solver. The viewer labels it as an
unverified import and keeps it separate from local results.

**Download study** saves the exact study input. Drop it on the page or choose
**Open .fsim…** to restore the model, analysis and upper limit for review.
Select **Estimate probability** to run again with the current gallery files.
The viewer accepts the two tracked templates with the downloaded limit. It
never opens paths supplied by the file. For a custom study, place the source
under `examples/studies/` with a distinct filename and use the CLI directly.

To check time resolution, open **Step size sensitivity** on a browser run and
choose **Check step size**. Observatory runs the same assembly twice more,
with half and then a quarter of the original time step. The horizon and probe
rate stay fixed. For each probe the inspector shows the largest absolute
change at recorded times for each successive halving. A smaller second change
suggests less sensitivity on this grid. It gives no error bound or verdict.

The quarter-step run opens with the half step pinned. All three runs have
their own downloadable sources and traces. The comparison summary lasts for
this session. The check requires an initial sample at zero, at most 12,500
original steps and identical timestamps, probe names, units and solver
choices across runs. Both solves share one 60-second limit. Cancelling
either leaves your runs, baseline and unsaved draft intact.

To change a load during a run, solve the forced oscillator in the browser and
move the chart cursor to 0.025 s. Expand **Change an input at the cursor**,
enter `-5` for the 10 N load and choose **Pin run & review change**. The
editor now shows `(step :t 0.025s :before 10N :after -5N)`. Save this draft
or run it to compare the new trace against the dashed original. At time zero
the edit changes the constant for the whole run. The last sample leaves no
time to apply a change.

The control uses the Rust runtime's list of live scalar inputs. It handles
unambiguous constant sources in the gallery's SI spelling. For a prescribed
history, use **Edit this run**. To enable controls on an imported or restored
snapshot, run its source again in the browser. The saved `.fsim` contains the
change and needs no browser state to replay.

The browser accepts fixed time plans with the keywords in any order.
Use seconds and hertz, including SI prefixes such as `ms`, `us`, `µs` and
`kHz`. For example, `(time-plan :dt 1000us :horizon 50ms :sample-rate 1kHz)`
gives 50 intervals and matches probes declared at `1000Hz`. The original source
is preserved. Up to 12 scalar probes can share a solve. Field probes follow
the time plan. Microphones can use their own common rate with 1–16 steps per
audio frame. Both sample intervals must span whole steps and the horizon must
end on a sample of each clock. Microphones and step reactions start at the
first completed interval. Instantaneous field readings start at time zero.
Runs are limited to 50,000 steps, 32,768 samples per channel and 60 seconds.
Cancellation, missing components and solver refusals publish no partial trace.
Stationary, modal and harmonic analyses require the CLI.

Try **Diaphragm over sealed nitrogen**. One 32 ms run produces two entries
in the run library. **Microphones** has 1,536 pressure frames at 48 kHz.
**Fields** has 6,145 chamber readings including the initial state at 192 kHz.
Both retain the same source and window ledger. Choose chamber volume as the
X axis to track pressure against volume. The chamber pressure stays out of
playback and the audio spectrum, including after CSV import (`_field-pa`).
In **Directional diaphragm pickups**, use **Compare with** to listen to each
of the four other pickups at the same gain as the front cardioid.

- The server owns a static allow-list (`assembly-gallery.mjs`) mapping each gallery ID
  to its tracked `.fsim` file, allowed analysis modes (`transient`, `modal`, `harmonic`,
  `stationary`), and server-pinned card packs (`.fsmcdpk`, `.fsintpk`, `.fsmatpk`).
  The browser never supplies filesystem or pack paths.
- Browser drafts stay in memory during execution. Native runs use a private
  temporary directory by default. Accepted browser snapshots may persist in the run library.
- To keep the files after the server exits, start it with
  `node apps/observatory/server.mjs --results "$HOME/Observatory runs"`.
  Each native job gets a fresh folder under that directory. Only the person
  starting the server chooses the location. Choose a private volume with room
  for ledgers. Cancelled and failed jobs can leave incomplete files.
  **Run native analysis** on a gallery assembly saves the `.fsim`, the exact
  card packs used, `ledger.db`, the CLI receipt in `run.json` and the full
  explanation in `observatory-report.json`. Drop the explanation into the
  workspace later or run `frankensim --json explain RUN_ID ledger.db` in that
  folder using the `run` value from `run.json`. Browser-only solves stay in the browser.
- Run **NIST SRM 1453 insulation slab** with the CLI and pin the result.
  Each face can vary by ±0.05 K, so the temperature difference can range from
  19.9 to 20.1 K, while NIST measured the board at 20 K only. The model-form
  term covers the difference with 0.0018 W, assuming the board never conducts
  less as it gets warmer. Nominal heat flow is 3.1221 W and the 3.35 W
  requirement reads **pass**.
  Reopen **Run assembly**, choose **Fix face temperatures** and run again.
  This control varies ambient temperature alone among the boundary inputs.
  The model-form term then drops to zero at the same nominal margin.
  **Reset to tracked file** restores both independent face tolerances.
- For **Otis pawl-and-rack safety catch**, run the tracked assembly first. Choose
  **Remove leaf spring** or **Remove pawl**, run again and compare the peak `fall`
  probe against the same 1.9 mm limit. Removing the pawl keeps the rope tied at
  its original position on the platform. Use **Reset to tracked file** between
  edits. Both buttons stay disabled while the draft contains changes.
- **3D catch replay** runs the tracked Otis assembly or either button edit in a
  local WASM worker, even when the CLI is unavailable. Scrub the solver steps,
  rotate the cutaway or jump to the peak loaded plate. The worker adds rope
  and plate reaction probes to its own copy. A dash in the first frame means
  no step has completed. The replay is unavailable for free-form edits.
- `POST /api/assembly/run` executes `frankensim --json run` followed by
  `frankensim --json explain` under the shared single-job slot, cancellation handler,
  and 60-second execution budget, validates the returned explanation, and opens it
  directly in the Analysis Workspace (labeled **Local engine**) with full probe charts,
  8-term requirement verdicts, baseline pinning, and raw report export.
- Check **Include engineering report** before **Run native analysis** to
  request the HTML page and its JSON twin. Select **Engineering report** beside
  the probe exports to **View summary** or download them before reloading. With `--results` both files also
  stay beside the ledger. The optional `includeReport: true` request runs
  `frankensim --json report` within the same deadline and checks the run
  and report identities against the solve. The files share an 8 MiB limit.
  If export fails, Evidence shows why and the probe analysis stays available.
  Imported and restored snapshots never supply these downloads.

To build the optional browser and replay bundle from the repository root, use a worker with
the `wasm32-unknown-unknown` target and a local `wasm-bindgen` CLI matching
`crates/fs-runtime-wasm/Cargo.lock`. Rebuild after changes to the Rust runtime.
The local server reads the generated files from the crate's ignored target directory.

```sh
(
  cd crates/fs-runtime-wasm &&
  timeout 1500 env RCH_REQUIRE_REMOTE=1 RCH_BUILD_SLOTS=2 \
    CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_INCREMENTAL=false \
    RCH_ENV_ALLOWLIST=CARGO_PROFILE_DEV_DEBUG,CARGO_PROFILE_DEV_INCREMENTAL rch exec -- \
    cargo +nightly-2026-07-06 build --locked -j 2 --lib --features gallery --target wasm32-unknown-unknown &&
  timeout 90 env RAYON_NUM_THREADS=2 wasm-bindgen --target web --out-dir target/observatory-web --out-name fs_runtime_wasm \
    target/wasm32-unknown-unknown/debug/fs_runtime_wasm.wasm
)
```

Refresh the engine indicator after building. Omitting `--features gallery` keeps
the smaller default set of owners. Models requiring spatial conduction, voxel
heat transfer, lattice fluid–structure coupling, aerodynamics or nuclear components
then refuse during loading.

Exercise the generated gallery bundle with the oscillator load reversal, closed-form
step refinement, precision comparisons, equivalent time units and each gallery
transient that offers **Run in browser**, including the optional physics owners.
If you used a different `wasm-bindgen --out-dir`, set `OBSERVATORY_WASM_DIR`
to that directory for the local server and the Node tests. They load the
JavaScript and WASM together from that directory. A missing bundle disables
browser solves and fails the explicit bundle tests. If Instrument Lab has a
current web build of the assembly runtime, you can use it for the microphone
examples from the repository root.

```sh
OBSERVATORY_WASM_DIR="$PWD/apps/instrument-lab/public/live/assembly" node apps/observatory/server.mjs
```

```sh
timeout 180 env FS_RUNTIME_WASM_GALLERY=1 node --test --test-name-pattern='browser G|gallery G0' apps/observatory/tests/assembly-runner.test.mjs
```

You can also run an assembly manually with the native CLI and save its explanation:

```sh
frankensim --json run examples/assemblies/forced_oscillator.fsim assembly.db
frankensim --json explain RUN_ID assembly.db > assembly-analysis.json
```

Replace `RUN_ID` with the ID returned by the first command and use an assembly file appropriate to
your model. **Import a run** opens the explanation in a dedicated analysis
workspace. A direct `frankensim.cli.assembly-probe-series.v1` JSON artifact also
works. The completion metadata returned by `run` does not contain probe values;
importing it gives instructions to obtain the explanation instead.

The workspace keeps each probe's name, kind, declared unit and original value
order. Choose a probe, inspect an exact source value, or page through the full
record. Empty probes remain explicitly empty. Reported `peak` is the algebraic
maximum, which can be negative; it is not an absolute amplitude. Units declared
as `SI` remain unspecified in dimension and are never guessed from a name.

| Analysis | What can be inspected from the current native report |
|---|---|
| Modal | Recorded angular frequencies, frequencies in Hz and damping ratios, together by their original mode order when the canonical arrays agree in length. Mode shapes and physical mode identity are not supplied. |
| Stationary | Named equilibrium quantities and the reported residual, with the exact declared units. A residual alone does not certify physical accuracy. |
| Transient | Click a curve to inspect the nearest recorded sample. Each field probe, thermocouple and microphone can have its own `time_s` array. The table shows seconds even when a short plot uses milliseconds. Timing probes report crossing times as values. Older series without timestamps keep their recorded row order. |
| Harmonic | **Show phase** switches between magnitude and wrapped phase in radians at each recorded excitation frequency in Hz. **Jump to peak** selects the first largest sampled magnitude. A maximum between samples can be higher. Older reports with magnitudes alone use recorded row order. |

For a timed thermocouple or field quantity, **Jump to high** and **Jump to
low** select the first reading at each extreme. **Time report** downloads
a printable HTML page with the start, low, high and end on each probe's
own clock. Each curve keeps all samples. A constant series gets values
without a curve. The report includes up to 512 recorded inputs when present
and marks partial runs. Choose **Show full precision** before downloading
for the original numeric precision. **Highs and lows JSON** records the
same samples and zero-based indices in `over_time`.

Pin a run to put matching probes side by side. A dashed line uses the
pinned probe's actual times, even when the new run took smaller steps.
Only unique names with the same kind and stated unit are paired. A
sampled maximum can miss an excursion between samples. No clock is
inferred for untimed data. Microphones and timing events stay available
in the original report and CSV.

For a timed transient, select a reading and click **Open signals on this clock**.
The signal view opens at that sample with the selected probe first. It groups
probes only when every timestamp matches. For more than twelve matching
probes, choose which channels to view. Try plotting oscillator velocity
against position using **X axis**, or listen to a uniformly sampled microphone.
The library keeps the source report beside the signals. Select it to inspect
requirements or switch clocks. Opening signals runs no solver.

**Model inputs** lists the parameters recorded when the CLI built the
assembly. Choose a part, source or interface to inspect the reported SI
value, geometry formula or material card. A matching property receipt adds
the conditions supplied to the card. These numbers describe inputs to the
solve. They carry the same verification limits as the imported report.

Pin a run, change an input and run again. The selector puts changed numeric
values first. It compares unique parameters with matching names, owners,
origins and dimensions in the same named assembly and analysis type. Partial
runs keep their own inputs. For example, doubling the control brick length
in **Cement paste, mortar, brick and wallboard** changes area divided by
length from 10 m to 5 m. Its conductivity stays fixed. **Show full precision**
expands the input and stationary summary values. Both CSV and JSON always
retain the recorded numbers. For large graphs the selector shows up to
512 parameters. The original report includes the full list.

Pin one analysis and open another to inspect matching probes. Matching requires
the same analysis type and an exact, unique probe name, kind and declared unit;
`SI`, unknown and unspecified units do not establish correspondence. Each curve
keeps its own recorded indices and values. Timed curves share an axis in
physical time while retaining their individual sample grids. The dashed
baseline can end earlier or later than the current run. When only one curve
has times, the baseline stays in its own table. Equal row numbers alone do
not establish equal times, frequencies or modes. When both transfer responses include
`frequency_hz` and `phase_rad`, open squares show the baseline at its own
frequencies. If only one has coordinates, the baseline remains in its own
table. Select a point or use the arrow keys to walk the original rows, including
repeated frequencies. The viewer never interpolates across phase wraps.

**CSV** exports every value from every probe in a long table with `analysis`,
`probe`, `kind`, `unit`, `sample_index` and `value` columns. Timed reports add
`time_s`, left blank on rows without a sample clock. Harmonic sweeps
with coordinates also include `frequency_hz` and `phase_rad`. These analysis tables
are distinct from the time-series CSV import format. **Export snapshot** retains
the title and original report for reopening; parsed probe values are derived again
when it is imported or restored. **Export source report** saves the original input
text unchanged, including any ledger, stage, uncertainty-budget and other fields
that are outside the plots. Source claims and hashes are not authenticated by the
viewer, and imported or restored analyses retain those origin labels.

Admission allows an 8 MiB source report, 256 probes, 32,768 values per probe and
200,000 values in total. A snapshot's JSON-escaped report wrapper can be larger;
the existing 32 MiB aggregate import budget still applies. The existing eight-run
library and 3 MiB browser-storage budget also apply. Export large analyses to keep
them durably. Opening an explanation does not execute the assembly in JavaScript
or start a native process.

### Design requirements and uncertainty

When an explanation includes `frankensim.cli.assembly-qoi-budget.v1`, the analysis
workspace also shows the native solver's numerical requirement assessments. Each
row identifies the requirement, probe statistic, declared unit, nominal value,
limit, nominal margin and recorded **pass**, **fail** or **indeterminate** outcome.
Select a requirement to inspect its reported decision headroom and all eight
uncertainty contributions: roundoff, solver algebra, discretization, geometry,
parameters, boundary conditions, model form and measurement.

When the assembly requests a [product tolerance](../../docs/MATERIAL_DATA_INVENTORY.md#a-board-with-a-declared-density-tolerance),
the detail view separates its effect from source uncertainty. Both use
the probe's units. **Requirement terms CSV** adds their states, values
and reasons on the parameters row. An empty value can mean unknown.
Use the state column to distinguish it from a measured zero.

Pin an assembly run, then open another to compare their requirement assessments.
The comparison shows both reported outcomes for each identifier. A change in
nominal margin is available when the analysis, probe, statistic, quantity of
interest, declared unit, comparison relation and limit agree. An edited limit
appears with its old and new values. Selecting a comparable requirement also
shows the pinned state and value for each of the eight uncertainty terms.
Identifiers present on one side only, repeated identifiers, and unspecified
units have their own rows.

The viewer preserves these assessments rather than recalculating them. A positive
nominal margin can coexist with an indeterminate outcome. Missing contributions
remain **no-data** with null values and their native reasons; they are never
replaced with zero. A negligible contribution is separately identified as the
reported zero allowance. Numeric contributions keep the requirement's unit. No
total uncertainty or confidence level is inferred from the table.

Supporting reruns expose their numerical settings and recorded success, refusal
or exhausted-budget status. A refused supporting run does not erase a usable
nominal result. Likewise, `explain` returning `status: "ok"` only means that the
lookup succeeded; it does not mean that every requirement passed or that every
execution stage completed. All requirement outcomes retain **Estimate** authority
and the result's imported/restored origin. Even a reported pass is not experimental
validation or an authenticated certificate.

Absent or empty requirement budgets do not imply a pass. An unsupported or
malformed optional budget shows an explicit unavailable reason while the valid
probe values remain inspectable. A pass or fail with unmeasured terms is
inconsistent with the native format. The viewer withholds that budget from
comparison and export. **Requirements CSV** exports one row per
requirement and uncertainty term, including the native outcome, values, missing
data states, reasons and owners. The full source report remains available unchanged.
The viewer admits up to 256 requirements and 1,024 supporting rerun records within
the existing source-report byte limit.

## Boundaries

The adapter consumes the example's existing CSV and structured diagnostic fields.
It fails closed when required fields or the 800-sample/16 kHz layout change. Geometry
is the example's fixed 0.65 m length and 0.25/0.5 mm layer radii. A future geometry
change must update this adapter. It never fabricates intermediate thermal frames.

Snapshots are visualization data, **not authenticated Design Ledger certificates**.
Synthetic material cards, supplied packs, imported data and locally executed runs
remain distinguishable. Thermal residual is accounting, not an accuracy certificate.

The HTTP companion admits one bounded native child at a time, kills it on cancel,
disconnect or timeout, and never publishes partial results. It restricts Host and
Origin, requires a per-session token for execution, and serves only an asset allowlist.
This is a single-user loopback tool, not an Internet-facing service.

```sh
node --test apps/observatory/tests/*.test.mjs
```

Process-adapter tests use an explicitly synthetic executable fixture; they are not
native Rust integration or physical validation. Frontend usage and browser checks
are documented alongside the visual workspace implementation.

## The workspace

The left inspector edits the **next** native experiment; changing a slider never
alters a previously accepted result. Fixed ends expose engineering strain and its
limit. Solver refusals, cancellations and bad imports leave the accepted run intact.
Only completed native results enter the run library. The native example currently
returns 50 ms of acoustic data: playback is intentionally short, not looped into a
fabricated performance.

The central cutaway supports drag-to-orbit, wheel/button zoom, keyboard rotation,
layer picking, and temperature or signed-stress coloring. Cold and heated are
separate physical states, not interpolation through an invented heating history.
Cross-sectional size is exaggerated and explicitly labeled. Each layer has a
uniform field value; lighting and wire lines are visual aids, not additional
simulation samples. Missing geometry remains a labeled reference diagram.

Traces retain explicit units, separate incompatible-unit channels, and expose
nearest-sample inspection and window zoom. Pixel-bin min/max envelopes keep narrow
peaks visible without changing exported data. Pin a run, then select or execute
another to compare every visible channel with its uniquely named counterpart.
Names and declared units must match exactly in both runs; duplicate names within
a unit and unspecified units do not establish a match. Baseline curves share the
current channel's color and use dashed lines. Hiding a channel also hides its
baseline. Cursor readouts identify the baseline's actual sample time. There is no
automatic time alignment, resampling, peak normalization or out-of-range baseline
extrapolation.

For a pressure–volume loop, run **Four-stroke engine driving a generator**.
Keep the first interval, select **Pa**, then set **X axis** to
`cylinder.volume_m3 (m³)`. Each point uses both readings at one recorded time.
The curve follows the order of the samples, including reversals. Tap near the
peak and choose **⅛ trace** to inspect the surrounding strokes. The dots mark
the current sample. At a crossing, the closest point in the chart wins, with
ties going to the time nearest the cursor. Arrow keys still step in time.

Any trace with two or more channels can use this view. A dashed comparison
uses its own pair of readings and requires a unique match on both axes.
Return **X axis** to **Time** to see the original traces. CSV always exports
the complete selected time series.

Uniform audio-rate pressure data also receives a full-record, single-sided Hann
amplitude spectrum. This is signal analysis, not a second physical model. The two
listening buttons share one explicit full-scale pressure in Pa; clipping is counted
and reported, never hidden by per-channel normalization. Playback requires a click.

The run library keeps up to eight runs in memory. On the same local address
and port, reloading reopens the selected run and its pinned baseline when
they fit the 3 MiB browser storage budget. The selection gets space first,
then the pin, then newer runs. Clearing the pin also clears it on reload.
Export JSON to keep a copy across different ports or if storage is full.
Restored and imported results are always labeled
as such, even if their metadata names a native solver. JSON and numeric CSV export
retain all samples; PNG export captures the current camera and displayed source tag.

Dark/light themes, responsive layouts, reduced-motion support, visible keyboard
focus, accessible native controls and a command palette are included. Use **R** to
run, **I** to import, **Ctrl/Command K** for actions and **?** for the guide. Focus
the model for arrow-key orbit, **+/-** zoom and **0** reset; focus the trace for
adjacent-sample inspection. Escape cancels an active experiment outside dialogs.

## Import format

To inspect a component in a native system scene, set `sample_every` (v1) or `sample_every_s` (v0) in
the scene and save the CLI result. For example:

```sh
frankensim --json system examples/system/driven_oscillator.json > oscillator.json
```

Open `oscillator.json` with **Import a run** and choose a channel, such as
`housing.temperature_k`, or compare up to twelve channels together. The chooser
groups channels by their exact recorded interval and sample count. Select an
interval, then toggle the channels to keep; their units determine separate plot
tabs. Each export retains the selected channels and every original sample.

The plot uses the sample times written by the kernel. A port whose first value
appears after the initial state starts at that time. Channels from different
intervals are imported separately: no samples are trimmed, filled or interpolated
to combine them. Channels with internal gaps, invalid values or fewer than two
samples remain listed with the reason they cannot be imported. The source notes
record how many of the report's channels were selected.

## Inspect airflow between the fins

In **Run library**, choose **3D airflow · finned duct** and click **Solve
airflow and heat**. The local CLI solves the [aluminium heatsink and air
duct](../../examples/cooling-cht/heatsink-duct.json) together on a 1 mm grid.
Choose 1 or 2 W of chip power and 0.25, 0.375 or 0.5 m/s inlet air at 300 K.
The companion sets a 50 second solver limit inside its 60 second request budget.

**Hottest solid** cuts through the hottest aluminium cell. **Fastest air**
opens a section through the cell with the greatest air speed. The field selector
also offers pressure and material ID (0 for air, 1 for aluminium). Pin the
default 2 W, 0.25 m/s result and double the inlet speed. In the reference run
the solid peak fell from 334.981 K to 323.814 K and moved 1 mm upstream.
The comparison card uses each run's own peak. The difference view compares
values at the same cell. These are steady laminar estimates on one grid,
without a mesh convergence study, hardware validation or compliance decision.

Use **Export snapshot** before reloading. The 16,800-cell result exceeds
automatic browser storage. Reopening the snapshot restores the fields and
report as an unverified import. For separate originals, use **Export source
report** and the scene JSON and VTR downloads under **Inspect the evidence**.
To repeat the solve, place the downloaded `duct.json` alone in a fresh folder
and run `frankensim --json cooling-cht duct.json` there. It writes `duct.vtr`.
To inspect the two original outputs offline, select the **report JSON and
VTR** together and confirm metres. The viewer restores the SI fields and
probes. A standalone VTR without unit attributes keeps its field units
unspecified. The [offline import guide](MESH_FIELDS.md#inspect-a-cooling-cht-result-offline)
also covers multi-material boards and frozen-flow transient endpoints.

## Can an idle chip warm up after power shuts off?

In **Run library**, choose **3D board · two chip junctions** and **Solve chip
temperatures**. The default [board](../../examples/cooling-cht/compact-board.json)
supplies U1 with 20 mW for 10 seconds. Air flows from U1 toward U2. Select
**U2** under **Package junction** to cut through its cells. At 25 s both
chips are off. In the example run, heat from the board still warmed U2 at
1.39 mW while U1 cooled at 1.46 mW. **Locate junction** returns to that
temperature after probing another field.

Move the load downstream or split it equally. Try **25 s on from cold** or
**Continuous · steady state** with the same total power. Arrows show which
way heat crosses the case and board paths. Warming or cooling is the net
power entering the junction at the final step. The chart tracks the whole
system and its hottest solid. Only the last step has per-package readings. These are
estimates for one temperature per package on an illustrative 1 mm grid.
The model does not resolve internal gradients or predict hardware limits.

## Which fan speed meets a chip temperature limit?

In **Cooling example**, choose **Chip hotspot · choose fan speed**. Set the
chip power, inlet temperature, current speed and hotspot limit. **Find and
check fan speed** first solves the current setting, then runs the native
[fan search](../../examples/cooling-network/FAN_COOLING.md). At 1 W and
300 K inlet, the default 1× predicts 302.458 K. The 302.2 K target gives
about 1.563× speed, raising air power from 0.080 to 0.305 W.

The companion re-solves the selected speed and the nearby failing speed
as ordinary steady problems. **Use checked speed** copies the unrounded
value into the controls. Try 303 K for a pass at 0.5× or 302 K to see
both endpoints miss. Two failed endpoints leave the interior unresolved.
The plot shows evaluated speeds. **Trial CSV** keeps the native search order.
**Save comparison** preserves the inputs and results for **Import**.
For a CLI replay, save a single input and run
`frankensim --json cooling-network fan-checked.json` using its downloaded name.

### Will the nominal speed still pass when operating conditions change?

Choose **Up to 256 draws per speed** under **Check operating variation**.
Start with inlet air at 300 ± 0.1 K and power at 1 W ± 4%. The native
[candidate solver](../../examples/cooling-network/UNCERTAINTY_AWARE_DESIGN.md)
samples both ranges uniformly and independently. It tests the current
speed, nominal result and 2× in increasing order, once per distinct speed.
If these all coincide, the comparison also includes 0.5×. Speed factors
always use the same 1× base. On a missed bracket, 2× is the upper endpoint.

At the 302.2 K limit and 80% pass target, the nominal result near 1.563×
passes 24 of 45 draws. Its upper bound falls below 80%. At 2×, the
lower bound clears 80% after 151 passes in 161 draws. Try a cap of 96
to see why a high observed fraction can leave the choice undecided.
**Use sampled choice** is available only after a speed qualifies and
every slower candidate falls below target. A qualifying speed can leave
slower speeds unresolved. Faster untried settings have no verdict.

Each run uses seed 73, at least eight observations for a decision and
a shared 36 s sampling budget. The 95% bounds cover these speeds across
sampling steps for this run. They do not cover repeated changes to the
inputs or physical errors in the model. **Save comparison** includes the
native sampling results. Save the **1× base** and **ranges** files and
use the displayed command to replay the same candidate family.

This experimental example uses 12 tetrahedra, a bypass, fixed air
properties and an illustrative fan curve. The hotspot is the hottest mesh
vertex. A small positive numerical margin gives no assurance about
physical tolerances. Electrical power is unknown. This local search has
no global minimum guarantee or project ledger.

## Choose a fin design for a chip temperature limit

In **Run library**, choose **3D design · minimum inflow**. Set the chip
power to 0.1, 0.2 or 0.3 W and its temperature limit to 300–400 K. Choose
**Compare 12 fin designs**. The native [fin study](../../examples/cooling-cht/fin-study.json)
runs a 16 × 8 × 6 mm duct with a 1 mm grid. The solver selects the lowest
total inflow among the sampled designs that meet the temperature limit.
Air entering through the outlet contributes to the total, so designs with
the same prescribed inlet speed can have different total inflows.

At 0.2 W and 330 K, three fins at 0.5 m/s gave a 326.27 K chip peak in
the reference run. Select that point to inspect a section through the
chip. Pin it, choose **Compare fin designs**, then open two fins at the
same speed. The peak rose to 337.40 K. A difference view compares fixed
cells, some of which change between air and metal. Five fins left a gap
too small for this grid to resolve. Those cases have no fields or ranking.

In a local comparison, choose a point under **Check one design on a finer
grid**, then **Solve at 0.5 mm**. This runs one 6,144-cell solve. You can
also try a five-fin point that the coarse grid refused. The new section
shows the finer result and, when available, the change from 1 mm. Use
**Compare fin designs** to return to the original ranking. Export the finer
snapshot separately. The table and study download keep the 1 mm results.

Try 0.2 W and a 325 K limit. With three fins at 0.5 m/s the reference
chip peak moved from 326.27 K to 323.45 K. The decision changed with
resolution. Two grids alone establish neither convergence nor a safe
operating limit.

**Compare three grids** runs the CLI's grid convergence study for the
chosen point. It divides each 2 mm parent cell into 2, 3 and 4 parts per
axis, one level at a time. The resulting 768, 2,592 and 6,144 cell grids
have 1, ⅔ and 0.5 mm spacing. Only the finest field is saved. For a
five-fin design the first grid cannot resolve the gaps, so use **Solve at
0.5 mm** alone.

For the same three-fin example the middle grid measured 322.25 K. The
temperature falls and then rises. The CLI calls this oscillatory and
withholds its grid convergence index (GCI). The 1 mm base and fin thickness
do not align with the middle grid, so the represented volumes can change.
Read the three temperatures before using a single-grid decision. Choose
**Compare three grids** in the field inspector to reopen the measurements
and export the selected quantity as CSV.

**Save study with fields** keeps the input, original report and every
completed field for [offline inspection](MESH_FIELDS.md#inspect-a-cooling-cht-result-offline).
**Comparison CSV** exports all 12 outcomes in SI units. **CLI input** is a
runnable copy of the study. This discrete search provides single-grid
estimates. It does not optimize fan power or certify a temperature limit.

## Follow a heated wake through startup

Choose **3D startup · heated obstacle** and **Solve heated wake**. Air at
300 K accelerates from rest to 2 m/s over 5 ms. The CLI advances flow and
heat for 40 steps of 0.5 ms. Pin a 0.25 W run and repeat at 0.5 W on the
same mesh. The temperature rise doubles while the flow stays the same in
these constant-property examples without buoyancy.

The [WALE example](../../examples/cooling-cht/sgs-heated-obstacle.json)
uses 288 uniform cells. The [Vreman example](../../examples/cooling-cht/vreman-graded-obstacle.json)
uses 256 graded cells. Switching examples changes both the mesh and the
subgrid model, so a difference cannot be attributed to the model alone.
These small grids are for exploration only.

Choose **Final grid** for a single solve. Tap the chart or use its arrow
keys to inspect the history while the section and probe stay at 20 ms.

Choose **Play all 40 grids** to see the flow start up. Press **Play** or
drag the frame slider. At 0.005× the startup takes about four seconds.
The chart starts on **Selected cell probe**. The probe follows one cell
through time. **Behind obstacle · X velocity** selects the first fluid
cell downstream of the final hottest solid cell on the same row. Negative
values show local flow against the inlet direction. **Fastest fluid** or
**Hottest solid** selects the respective
extreme at the current step. Select **Solid maximum** to compare the
hottest temperatures anywhere in the solid, or **Recorded peak** to
jump to the highest published temperature.

The CLI writes one grid per run. Playback requests one full solve and
39 shorter solves from the same initial state, in order, sharing the
60 second deadline. The companion checks each shorter history against
the full run and requires the same grid and material map. It never
interpolates a missing field. Canceling keeps the previous result.

**Probe CSV** saves the selected cell at each available field time.
**Export history CSV** saves all solver channels, including fluid kinetic
energy. **Export snapshot** keeps every grid and report for offline
playback. The separate VTR download is the final grid only.

## Find what would change a cooling decision

Add `--what-would-change` to `frankensim --json solve` or `frankensim --json run`
for a cooling project. Save standard output as JSON and drop that file into
Observatory. The search runs in the CLI. You can reopen it offline.
For the [heated slab](../../crates/fs-cli/tests/what_would_change/slab.fsim)
add `--free heat-flux:heated` to vary that input alone. A more negative
outward flux puts more heat into the slab.

Read the two **Tested** values around a crossing. Expand either row for its
run ID. Use the exact signed value to replay a side of the change. The
estimated crossing itself can lie between solves. Where uncertainty terms
remain unmeasured, the whole decision stays open even if the measured
terms give a yes. **Original receipt** saves the complete CLI output.

## Compare cooling projects

In **Run library**, choose **Heatsink + fan · steady**. Leave the speed at 70%,
heat at 3 W and inlet at 293.15 K. Click **Run cooling example**.
Pin the result and change only the speed to 90%. Compare the
change in peak temperature against the extra pressure drop and fan input.
The pressure and power differences appear only when both reports provide
unambiguous estimates in Pa and W. Pinning **Passive heatsink · 3 W** instead
compares the same body under natural convection. The peak comparison
uses the maximum of each field, even when the hottest point moves.

To isolate the effect of the inlet, keep speed and heat fixed. At 70% and
3.5 W, raising the inlet from 293.15 to 313.15 K raises the computed peak
from 303.470 to 323.470 K in this constant-property example. The editor
accepts 2–3.5 W distributed through the metal and 293.15–313.15 K inlet air.
These controls apply only to the steady fan model. The sizing and probability
studies keep their own declared inputs.

To change one input from a probability sample or a fan sizing case, inspect
its field, then choose **Inspect the evidence → Edit operating point**.
This loads the exact values behind the displayed field into **Run library**.
Pin the field before changing an input. An edited run is a single comparison
and never changes the study or its decision.

The [heatsink walkthrough](../../examples/heatsink-fan/README.md) uses an
illustrative fan curve and efficiency. Select whole percentages in the bank's
50–200% range. A speed that takes the flow beyond the heat-transfer card's
domain leaves the previous result in place.

**Chip placement · 3 W** compares where the same power enters the body.
Run **Center** at 70%, pin the field, then run **Edge** at the same speed.
The 20 × 20 mm contact moves 20 mm toward the base edge. Its powered facets
are excluded from convection. **Throughout the metal** distributes 3 W over
the volume instead, leaving the base free to convect. All three use the
same [footprint mesh](../../examples/heatsink-fan/heatsink-chip.stl).
Use this mesh to replay the downloaded project. The standard fan example
uses a different triangulation.

The cooling panel compares each field's maximum and shows the hottest
vertex coordinates in millimetres. **Probe largest change** compares
temperatures at the same vertex. Those differences can disagree when
the hottest point moves. The [chip project](../../examples/heatsink-fan/heatsink-fan-chip.fsim)
requests temperature only. It supplies no fan efficiency or fan-power
estimate. The single-mesh result leaves the decision indeterminate.

To compare heat storage, run **Heatsink pulse · heat capacity**, pin it,
then run **Heatsink pulse · latent heat** at the same fan speed. Both
start at 293.15 K and receive 20 W for 0.25 s, then zero until 2 s.
The [constant capacity](../../examples/heatsink-fan/heatsink-fan-pulse.fsim)
and [latent storage chart](../../examples/heatsink-fan/heatsink-fan-enthalpy.fsim)
are synthetic. AA6061 supplies conductivity only.

The comparison uses the final fields. At 70% fan speed, all vertices in
the latent example reach the 293.4 K plateau at the endpoint. **Probe one
maximum** selects a representative vertex. An arrow appears only between
two unique maxima on matched meshes. A plateau temperature cannot determine
liquid fraction, and identical temperatures on both time grids leave the
time error estimate unavailable. Neither observation bounds the startup peak.

**Single mesh** leaves discretization error unmeasured, so the thermal
decision stays indeterminate. To see what changes, pin the 70% fan run,
keep the same speed and choose **Adaptive · estimate mesh error**. The CLI
solves an enriched mesh for comparison. It may keep the original field
when the peak comparison is already within tolerance. The reported mesh
allowance assumes at least first-order convergence. It is an estimate.

At 70% the adaptive example accounts for all eight terms. A nominal
51.154290 K margin less the required 5 K and the 21.380020 K total
uncertainty leaves about 24.77 K. The solver reports **satisfied** under
these illustrative inputs. With passive cooling, refinement also supplies
a mesh allowance but roundoff is still unknown. That verdict remains
**indeterminate**. Use **Inspect the evidence** for the individual terms.
Field differences require matching mesh coordinates, cells and units.

For a time-dependent comparison, choose **5 W for 2 s** and run the plate.
Pin the result, then run **20 W for 0.25 s, then off**. Both examples start
at 293.15 K and retain a field at 2 s. Use **Probe largest change** to find the
point with the greatest absolute difference. The displayed sign is the
current temperature minus the pinned one. **Steady 5 W** is a separate
steady result without a transient endpoint.

To compare heat losses, pin **Radiation only · 5 W**, then choose **Add
fixed convection · 5 W**. In the second example, about 1.635 W leaves by
radiation and 3.365 W by convection. **Add natural convection · 5 W** uses
a vertical plate correlation and compares the peak on two meshes.

Both radiating pulse examples apply 20 W for 0.25 s and then turn off.
The rates in watts describe the final state at 2 s. A negative storage
rate means the body is losing stored heat. The radiation percentage uses
the magnitudes of radiation and convection alone.

Change **Radiative surroundings (K)** between 270 and 350 K to change
the black reservoir temperature. The air stays at 293.15 K wherever
convection applies. In the steady fixed-convection example, try 350 K.
Radiation supplies about 559.56 W to the body and convection carries
away about 564.56 W. The 5 W heater accounts for the difference.
Pinned differences use outward rates as positive in both runs.

These [manufactured examples](../../data/reference-project/RADIATION.md)
use a tetrahedron with a synthetic gray surface of emissivity 0.85 facing
a black reservoir initially set to 293.15 K. The companion supplies the gray surface
and AA6061 packs. The results give no measured material properties or
compliance assurance.

These examples require the local CLI. The companion imports the tracked
geometry and runs the selected project within one 60 s budget. It checks
the final field against the engineering report before
displaying either. The [transient cases](../../data/reference-project/TRANSIENT.md)
use a synthetic heat capacity. Missing uncertainty terms leave the decision
indeterminate. **Export snapshot** saves the mesh and report together.
For a local run, open **Inspect the evidence** before reloading to download
the exact `.fsim` input, VTU field, HTML report and `.fspkg` evidence package.
Use **Export source report** for the JSON report. Keep its original filename
beside the VTU file to reopen them together. Imported and restored snapshots
retain the JSON report and mesh, without the other local downloads.

To repeat a plate or heatsink run, choose **Download solved project**.
Drop the `.fsim` back on the page, even under a new name. **Run library**
restores the example, fan speed, steady heat load, inlet air temperature,
chip placement and mesh choice where
applicable. The displayed field stays in place until you explicitly run
the project. Observatory accepts only inputs it can reproduce in full
using its current examples and controls. Use the CLI for other projects.

For a sizing result, choose **Download current sizing study .fsim** and
open that file to restore the search settings. **Download solved project**
saves just the displayed case. A steady fan case reopens in the editor.
Use the CLI to repeat a sizing-selected plate or pulse case.

The companion compares the package root to the native receipt. This checks
agreement between two outputs of one run and provides no independent
verification of a physical claim. The HTML and package share an 8 MiB limit.
To reproduce the 90% case from the repository root with a fresh ledger, set
`project` to the downloaded file and use the same CLI and card pack.

```sh
project=heatsink-fan-90pct.fsim
frankensim --json import "$project" examples/heatsink-fan/heatsink.stl replay.db --unit m --max-hole-edges 0
frankensim --json run "$project" replay.db --materials data/reference-project/aa6061.fsmcdpk
```

For the three sizing studies and two startup comparisons below, select
**Download study .fsim** in **Run library** to save the tracked input.
The startup download is the sampled-peak study, including the adjoint
when selected. Open the unedited file under any name
ending in `.fsim` to restore the selection without running it or changing
the displayed field. Edited inputs require the CLI.

### Which fan speed or heat load meets the nominal limit?

In **Run library**, choose a steady or transient sizing example. Each
reserves 5 K below the 353.15 K effective limit, leaving a 348.15 K target.

- **Size fan · 2 operating cases** searches from 60% to 80% speed. Each
  candidate runs at 2 W with 293.15 K inlet air and at 3 W with 303.15 K
  inlet air. The [fan study](../../examples/native-uncertainty/fan-case-design.fsim)
  assumes increasing speed cannot raise the peak. The 60% lower bound
  already works in both cases. The field shows the hotter 3 W case at
  about 312.66 K. This covers only the two declared conditions.
- **Size startup pulse · 2 inlet temperatures** scales the first 0.25 s
  of a 20 W pulse from 0× to 3×. The heater stays off for the remaining
  1.75 s. The [pulse study](../../examples/native-uncertainty/pulse-design.fsim)
  assumes that increasing power cannot lower the peak. It checks the
  initial state and each fine step at two inlet temperatures. In a local
  run, the 60 W upper bound stayed within the nominal limit. At 293.15 K
  inlet, the sampled peak was 295.960 K at 0.25 s and the final maximum
  was 295.664 K. The 303.15 K inlet governed at 296.873 K at 2 s.
  The mesh shows only the final field. On reload, the study retains the
  scale factor. Save the selected project to keep the wattage and timing.
  Heat capacity is synthetic, and
  this search gives no bound on temperatures between samples.
- **Find plate power limit** searches 0–1500 W of delivered heat. The
  [plate study](../../examples/native-uncertainty/power-design.fsim) assumes
  adding heat cannot lower the peak. The selected 1290.1611328125 W
  gives about 348.142 K. The next higher tested load gave 348.158 K,
  bounding the nominal transition within 0.367 W.

**Inspect the evidence** lists every evaluation and offers the original
sizing report. The companion exports the selected project, solves it in
a fresh ledger and compares run ID, project hash, solver receipts and field maximum
before displaying the field. The 60 s limit covers the whole operation.
To compare another row, pin the selected field, then choose **Inspect**
on that row. The companion solves just that trial, checks it against the
same search and adds its field to **Run library**. For a pulse, compare
the fields at 2 s. The evidence also gives the sampled peak and its time.
Trial inspection requires a live search. Imported or restored reports
keep the table, and you can rerun the study to inspect individual fields.

All three examples still report **indeterminate** because some engineering
uncertainties are unmeasured. These illustrative results do not establish
physical compliance.

**Export snapshot** keeps the sizing history alongside the engineering
report and field. To reopen the original files, select the sizing JSON,
`RUN.report.json` and `RUN.field.vtu` together in **Import a run** and
choose metres. The viewer checks their agreement and marks the data
unverified. Save the selected project before reloading. To rerun a
search outside Observatory, use a fresh ledger from the repository root.
Substitute `power-design` for the plate or `pulse-design` for the startup pulse.

```sh
frankensim --json study examples/native-uncertainty/fan-case-design.fsim sizing.db
frankensim --json report STUDY_ID sizing.db
```

### What does the final field miss during startup?

In **Run library**, choose **Startup peaks · vary power** or **Startup peaks · vary
fan speed**, then **Compare 8 peaks**. The [power study](../../examples/native-uncertainty/pulse-amplitude.fsim)
varies the 0.25 s pulse from 10 to 30 W at 70% fan speed. The
[fan study](../../examples/native-uncertainty/pulse-peak.fsim) varies fan speed
from 60 to 80% with a 20 W pulse. Both sample inlet temperature from 293.15
to 303.15 K. The independent uniform distributions are illustrative and the
heat capacity is synthetic.

The companion uses seed 29 for both the peak and final observations.
Each row compares the highest temperature sampled on the fine grid (including
the initial state) with the hottest point at 2 s. The gap can be zero.
Temperatures between samples may be higher. These estimates provide no
continuous-time bound or compliance decision.

Choose **Also estimate sensitivities** under **Peak analysis** to see how
the sampled peak responds to small changes around a 20 W pulse, 70% fan
and 298.15 K inlet. The [power](../../examples/native-uncertainty/pulse-amplitude-adjoint.fsim)
and [fan](../../examples/native-uncertainty/pulse-peak-adjoint.fsim)
studies each add one nominal forward and reverse solve. Its adjoint follows
the selected vertex and time. If maxima tie, the displayed slope belongs
to just one of those branches. A different branch may govern after a change.

The **adjusted mean** uses these slopes to account for the difference
between the eight sampled inputs and their known means. The standard
errors describe sampling variation alone. The adjustment can raise or
lower that error. It leaves the eight observed peaks and the separate
final-temperature calculation unchanged.

The selected field stays open. Use **Review last peak comparison** until
reload, or download both JSON reports and open them together in either order.
Observatory checks the sample inputs, run, project and receipt identities.
Imported reports remain unverified. They show raw inputs in source order
and slopes per unit of the recorded scale or ratio. Converting a scale to
watts requires the original power schedule.

### Does heater power or ambient temperature matter more?

Choose **Plate · power vs ambient** in **Run library**. Select **Start
16-solve study**, then **Finish remaining 8 solves**. You can close the
first result and choose **Review temperature sensitivity** to continue
in the same session. Starting another plate sensitivity study replaces
that checkpoint.

Each row starts with two independent draws, A and B. A third solve takes
the power from B and keeps the air temperature from A. The fourth changes
only the air temperature from A to B. Choose **Inspect a row** to compare
the two changes in kelvin. Select any solve number to see its steady field.
For example, in row 3 lowering power by 0.824 W lowered the maximum by
0.0351 K. Lowering the ambient temperature alone by 1.654 K lowered the
maximum by 1.654 K. These comparisons apply to this model and these draws.

The CLI computes Jansen estimates of the Sobol main and total indices.
Main covers the input alone and total includes interactions. The base
variance uses A and B only. Four rows give noisy estimates. A negative
main effect or a total above one is possible and is displayed unchanged.
Neither a ranking guarantee nor a probability of compliance follows.

The local example fixes four rows before the first solve. It keeps the
[reference study](../../data/reference-project/cooling-sensitivity.fsim)'s
uniform distributions (4–6 W and 294–300 K), seed 29 and 120 s study
limit. The original requests 16 rows, or 64 solves. To use it, run
`frankensim --json study data/reference-project/cooling-sensitivity.fsim sensitivity.db`
from the repository root with a fresh ledger. Use the returned run ID in
`frankensim --json report <run-id> sensitivity.db` and open the exported
report JSON in Observatory. A partial report shows the observations
without indices. A zero base variance also leaves indices undefined.

**Download study report** preserves the original JSON. Reopened reports
are unverified and read-only. **Download .fsim** saves the 16-solve input.
Open it again in the companion to select the preset, or run the file
beside `cooling-reference.fsim` with the CLI.

### Inspect a study sample in 3D

Choose a solve number in a live plate sensitivity study or a sample number
under **View** in a live startup comparison or heatsink probability study.
The companion solves that one case again using the
original inputs at full precision. It checks the run ID, project hash,
temperature receipt and field maximum before adding the field to your library.
Imported study reports remain read-only.

For a startup pulse, try the row with the largest gap. The mesh shows the
field at **2 s**, which can be cooler than the earlier sampled peak. Open
the evidence panel to see both temperatures and download the exact project.
For a probability study the mesh shows the steady solution. You can pin
either field, reopen the study and inspect another row for comparison.
If the companion has restarted or another tab has replaced the study,
run the study again to enable replay.

### How often does the heatsink stay below its limit?

Select **Heatsink · probability study** and choose the required probability
and sample cap before running. The CLI holds the fan at 70%, sampling heat
(2.5–3.5 W) and inlet temperature (293.15–313.15 K) independently and
uniformly with seed 31. These ranges are illustrative. The event is a
final-state peak of at most 348.15 K after margin.

In either quick study, even if all eight peaks pass, the 95% confidence sequence has a lower bound
of about 56.1%. That leaves the 80% target **indeterminate**. The 50%
demonstration uses a separate, predeclared target. The estimate covers
sampling error only. The selected mesh, engineering verdict and pinned
baseline stay unchanged.

To test 80% with more observations, choose **80% · up to 32 samples**,
then **Start with 8 samples**. This starts the [full study](../../examples/heatsink-fan/heatsink-compliance.fsim)
with the target and stopping rule fixed in advance. At a pause, choose
**Continue study**. Each continuation resumes the same ledger and adds up to
four new samples through sample 16, then up to two per request. The solver
checks after each sample and stops as soon as the interval settles the
decision. At the cap an unresolved target remains indeterminate.

With seed 31 and the tracked inputs, the lower bound rises from 56.11%
at eight successes to 73.33% at 16, 77.60% at 20 and 80.65% at 24.
The decision at 24 concerns the stated numerical event under these
illustrative distributions.

**Review last probability study** reopens the latest live result. Each
request has a 60 s deadline. A quick study also has a 50 s native limit.
If you cancel a continuation or it times out, reopen the previous pause
to retry. The companion keeps one paused ledger in memory, capped at 32 MiB.
Finish before reloading, restarting the companion or replacing the study
in another tab. A successful new probability study replaces the checkpoint.

Download the original JSON and `.fsim` before replacing the study. Opening
the input restores the target and cap without starting a solve. The JSON
can reopen a paused interval for inspection but cannot resume the ledger.
For CLI replay, put the input beside `examples/heatsink-fan/heatsink-fan.fsim`.

To run the full study without pauses, run the tracked example from the repository
root using a fresh ledger. Replace `STUDY_ID` with the entire returned
`run` value, including its `study-` prefix.

```sh
frankensim --json study examples/heatsink-fan/heatsink-compliance.fsim heatsink.db
frankensim --json report STUDY_ID heatsink.db
```

Open the resulting study JSON with **Import a run**. The viewer accepts
completed or sample-budget-paused independent Monte Carlo studies using the Bernoulli
mixture rule, up to 256 observations and 8 MiB. Imported claims remain
unverified. Parameter values follow source order because the report omits
their names and units.

## Import results

**Import a run** accepts VTU and VTR spatial fields as well as JSON and CSV.
Open a single native `RUN.report.json` to read the saved decisions, uncertainty,
materials and, when available, sampled peaks and times. The summary accepts up
to 8 MiB and 1,024 rows per section. It treats the file as unverified and
leaves your current run in place. For full probe charts, open the run explanation.

Open a saved **point fit** or **measured modes** report the same way. Save
the JSON from the [ball plate](../../examples/as-built/README.md) or
[hammer test](../../examples/modes/README.md) by using `frankensim --json`
before the verb. You can also open the `.report.json` from a ledger.

The point fit lists the largest deviations first. The rotation and shift
place the design in the measured frame. Small metric deviations display in micrometres.
The shift keeps the design unit. Only the listed points are assessed.

For measured modes, select a frequency to inspect the real and imaginary
shape components at each measurement point. A supplied reference adds the
matched frequencies and shape agreement (MAC) where available. The spread
shows sensitivity to the choice of frequency lines. An early stop
and any poles left out of the fit appear separately.

To inspect a wall or pipe, open its saved `frankensim.layers-result.v1` JSON.
From the repository root, try this example with a new output file.

```sh
(set -C && frankensim --json layers examples/layers/brick-wall.json > wall.report.json)
```

The table follows the layers from inside to outside. A negative temperature
difference means the outer face is warmer. Each row keeps its own two face
temperatures, so a contact can change the temperature between rows. For
walls with studs, inspect the limits on thermal transmittance. The face
temperatures are averages. The uncertainty table separates known
contributions from errors nobody specified.

For a steady or final-time cooling decision, select the original `RUN.report.json` and
`RUN.field.vtu` together and confirm metres. The explorer opens the hottest
point and shows the reported decision, margins and missing uncertainty terms.
**Inspect the evidence** explains each term. This comparison cannot establish
file identity or compliance. See [cooling import limits](MESH_FIELDS.md#open-the-cooling-decision-alongside-the-field).

For a recorded mesh history, select one PVD collection and its frame files together;
**Import folder** retains nested relative paths. The dialog requires coordinate
units and, for PVD, recorded time units. See `MESH_FIELDS.md` for supported geometry,
field semantics and the aggregate 32 MiB budget.

Numeric CSV uses `time_s` followed by up to twelve uniquely named channels:

```csv
time_s,receiver_pressure_pa,core_temperature_k
0,0.00001,300
0.001,-0.00002,300.1
```

These numbers illustrate the format only. CSV has no geometry or authenticated
provenance. The viewer infers units only from the declared suffixes `_pa`, `_k`,
`_n`, `_j`, `_m`, `_w`, `_hz`; other columns remain separately plotted with
unspecified units. Times must be strictly increasing and values finite. Maximum:
32,768 samples/channel and 8 MiB/file. Quoted headers, BOM and CRLF are accepted.

Snapshot JSON uses `schema: "frankensim.observatory/v1"`, a `title`,
`source: {model, material, notes}`, and `traces: {time_s, series}`. Each series has
`label`, `unit`, and `values`. Optional `inputs`, `section`, and `metrics` carry the
heated-section experiment's reported state. `protocol.mjs` is the shared normative
validator; export a run to inspect the complete shape. Unknown JSON fields are not
preserved. A snapshot is never an authenticated certificate.

## Focused verification

The dependency-free Node suite covers numerical import boundaries, native-output
parsing, HTTP admission, actual subprocess lifecycle using a test double, FFT
amplitude/frequency, extrema-preserving decimation, and CSV round trips:

```sh
node --test apps/observatory/tests/*.test.mjs
```

An optional Python Playwright check exercises the actual browser UI. With the local
server already running and Playwright/Chromium installed:

```sh
python apps/observatory/tests/browser_smoke.py
```

With a CLI-enabled server, `python apps/observatory/tests/mesh_browser.py --native-cooling`
runs the constant and pulsed plate examples, compares 70% and 90% fan speeds against
passive cooling, and checks a model refusal, downloads and restored results.
On a phone-sized viewport it also solves two duct speeds, probes the air and
solid, compares the peaks and reopens the downloaded snapshot.
It also checks the probability decision, cancellation, report reimport,
the adaptive outcomes for fan and passive cooling, all three sizing histories,
individual pulse trial inspection and all five gray surface heat balances.
Use `--native-duct` to limit native checks to the duct, fin study and both heated wakes.
Use `--native-board` for the two-chip pulse, reversed steady load and offline
snapshot replay. Use `--native-sensitivity` to check plate study continuation,
the saved report and a mixed-input field. The full `--native-cooling` check
includes all three groups.

`--browser /path/to/chromium` selects an existing browser; `--screenshots DIR`
retains a screenshot whose input is explicitly labeled as a UI test fixture.
The default smoke test uses synthetic API responses. Use `--system-native`
with a CLI-enabled server for the half-melt example, channel reselection and
replay from the downloaded scene. The Node suite also runs every system example
through the companion when the CLI is available. With the browser bundle
available, add `--assembly-wasm` to run a separate real two-mass solve.
It checks source import, draft saving, a force reversal at a selected sample,
mixed precision, peak navigation, step refinement, cancellation during the second
solve and replay from saved files in fresh browser sessions. A forced oscillator
comparison checks the selected load, a limit that excludes all trials, reuse of
recorded samples and replay of the selected input. Use `--assembly-native` with
a CLI-enabled server to check the slab comparison, including the pinned
model-form term and protection of unsaved edits. Combining both flags also
tests native source optimization, budget exhaustion, cancellation during
browser replay and the downloaded receipt and assembly.

In hosts that prohibit browser navigation, `--in-memory` loads the same HTML/CSS/JS
through Playwright, changing only module URLs. This verifies browser rendering and
interactions but **not** served-asset/CSP integration or durable browser storage.
No browser security policy is disabled. The Node tests independently cover actual
HTTP. Native Rust execution, platform listening fidelity and Safari/Firefox remain
separate checks; neither fixture suite establishes them.
