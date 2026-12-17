# FrankenSim Observatory

A local browser workspace for physical results. Native experiments run `fs-couple`'s
existing `heated_section_sound` executable, self-contained `fs-cli` system scenes,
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
| Canonical `.fsim` gallery runs | core solve: `fs-cli run` + `explain` executed locally on tracked `examples/assemblies/*.fsim` files with server-pinned tracked card packs | `server.mjs`, `assembly-gallery.mjs`, `analysis-data.mjs` |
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

## Run system scenes

Build the native system engine with the normal repository setup:

```sh
cargo build --release -p fs-cli --bin frankensim
```

Choose **Run system scene** above the workspace or in the command palette.
Pick a tracked model under **System example**, open a file or paste a
`frankensim.system.v1` or `frankensim.system.v0` scene. Each example keeps
its own edits for the page session. **My scene** returns to your local draft.
You can browse the examples and **Save draft** without a native executable.
The dialog shows the build command when the executable is unavailable; refresh its
status after building. The server normally uses `target/release/frankensim`.
Set `OBSERVATORY_CLI=/absolute/path/to/frankensim` for both the server and
the live Node test to use an existing binary. An explicit server `--cli PATH`
takes precedence. A missing explicit path makes the live test fail.

Try **Phase change · heated store**. The 1 kg store begins at 290 K. Change
`power_w` from 10000 to 5000 and choose **Run scene locally**, then
**View native channels**. At 24 s the heater has supplied 120 kJ. Warming to
300 K takes 20 kJ and melting the whole store takes another 200 kJ. The
reported liquid mass fraction should reach 0.5 while the temperature stays
at 300 K. The curve in the scene is an authored example. It gives no measured
material properties or phase kinetics.

The authored JSON stays intact when the dialog closes, and
the viewer never changes scene parameters, solver settings or sample times. Set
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

This route supports small self-contained mechanical, electrical, thermal, control
and scalar hydraulic models. Examples include `examples/system/dc_motor.json`,
`parallel_rlc.json`, `heated_body.json`, `feedback_position.json` and
`driven_oscillator.json`. Tracked canonical `.fsim` gallery assemblies run directly
through **Run assembly** (below); arbitrary external material pack paths and custom
CLI workflows use the native CLI separately. Admission is bounded to a 1 MiB scene,
64 elements, 256 connections, 100,000 planned steps, 32,768 samples and a conservative
200,000 recorded-value forecast. The planned-step budget also accounts for
controller events between physical steps. The complete native report is limited to 8 MiB.

After execution, choose up to twelve channels sharing the same recorded interval.
The resulting run is labeled **Local engine**. Channel values and source times are
preserved exactly, with separate unit tabs and no trimming, filling or interpolation.
The inspector shows the energy residual and available accounting terms for the
whole scene. **Change channels** creates another view of the same report without
running the solver. **Download scene JSON** saves the input of that local run,
even after the editor changes. Save it before refreshing the page. Imported and
restored reports have no associated local scene and are marked unverified.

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
for inspection. The receipt includes the stopping reason and search history.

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
is preserved. Use one common rate for up to 12 scalar probes. The sample interval must span whole
steps and the horizon must end on a sample. The worker records the initial
state unless a microphone or step reaction requires completed intervals.
Runs are limited to 50,000 steps, 32,768 samples per channel and 60 seconds.
Cancellation, missing components and solver refusals publish no partial trace.
Stationary, modal and harmonic analyses require the CLI.

- The server owns a static allow-list (`assembly-gallery.mjs`) mapping each gallery ID
  to its tracked `.fsim` file, allowed analysis modes (`transient`, `modal`, `harmonic`,
  `stationary`), and server-pinned tracked card packs (`.fsmcdpk`, `.fsintpk`, `.fsmatpk`).
  The browser never supplies filesystem or pack paths.
- Browser drafts stay in memory during execution. Native runs use a private
  temporary directory. Accepted browser snapshots may persist in the run library.
- Run **NIST SRM 1453 insulation slab** with the CLI and pin the result.
  Each face can vary by ±0.05 K, so the temperature difference can range from
  19.9 to 20.1 K. The model-form allowance covers only 20 K. The 3.35 W
  requirement is **indeterminate** even though nominal heat flow is 3.1221 W.
  Reopen **Run assembly**, choose **Fix face temperatures** and run again.
  This control varies ambient temperature alone among the boundary inputs.
  The report shows **pass** at the same nominal margin under that assumption.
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
step refinement, precision comparisons, equivalent time units and every tracked
transient, including the optional physics owners.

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
| Transient | Every probe value by its one-based recorded sample index. The current probe-series schema supplies no timestamps, so time, sampling rate, spectra and audio are not inferred. |
| Harmonic | Reported transfer magnitudes by their one-based recorded point index. The current probe-series schema supplies no frequencies or phase, so a Bode plot cannot be reconstructed. |

Pin one analysis and open another to inspect matching probes. Matching requires
the same analysis type and an exact, unique probe name, kind and declared unit;
`SI`, unknown and unspecified units do not establish correspondence. Each curve
keeps its own recorded indices and values. Equal indices do not establish equal
times, frequencies or physical modes, and the viewer does not compute aligned
differences from them.

**CSV** exports every value from every probe in a long table with `analysis`,
`probe`, `kind`, `unit`, `sample_index` and `value` columns. These analysis tables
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

Uniform audio-rate pressure data also receives a full-record, single-sided Hann
amplitude spectrum. This is signal analysis, not a second physical model. The two
listening buttons share one explicit full-scale pressure in Pa; clipping is counted
and reported, never hidden by per-channel normalization. Playback requires a click.

The run library keeps up to eight runs in memory and as many as fit its 3 MiB browser
storage budget. Storage denial or quota exhaustion does not lose the open result;
export JSON for durable retention. Restored and imported results are always labeled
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
