# FrankenSim Observatory

A local browser workspace for physical results. Native experiments run `fs-couple`'s
existing `heated_section_sound` executable, self-contained `fs-cli` system scenes, or
tracked canonical `.fsim` gallery assemblies via `frankensim run` + `explain`;
there is no JavaScript physics surrogate. JSON/CSV visualization also works without
a Rust toolchain.

## Where each part comes from

| Part | Origin | Where |
|---|---|---|
| Layer temperatures and stresses, the receiver pressure | core solve: fs-couple's `heated_section_sound` example, run as one native child process | `server.mjs` (runs it), `protocol.mjs` (parses its output) |
| Native system channels and full report | core solve: `fs-cli` executes the authored system scene; the report is retained unchanged while selected channels are plotted | `server.mjs`, `system-scene.mjs`, `import-files.mjs` |
| Canonical `.fsim` gallery runs | core solve: `fs-cli run` + `explain` executed locally on tracked `examples/assemblies/*.fsim` files with server-pinned tracked card packs | `server.mjs`, `assembly-gallery.mjs`, `analysis-data.mjs` |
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

Choose **Run system scene** above the workspace or in the command palette. Open a
local JSON file or paste and edit a `frankensim.system.v1` or `frankensim.system.v0` scene.
The dialog shows the build command when the executable is unavailable; refresh its
status after building. The server normally uses `target/release/frankensim`;
`--cli /absolute/path/to/frankensim` selects an existing native executable at startup.

The editor starts blank. Its authored JSON stays intact when the dialog closes, and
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
200,000 recorded-value forecast. The complete native report is limited to 8 MiB.

After execution, choose up to twelve channels sharing the same recorded interval.
The resulting run is labeled **Local engine**. Channel values and source times are
preserved exactly, with separate unit tabs and no trimming, filling or interpolation.
System signal results supply no section geometry; the reference diagram is labeled
accordingly.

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

Choose **Run assembly** above the workspace (or in the command palette) to execute any
of the 20 tracked gallery assemblies under `examples/assemblies/*.fsim` directly
through the local `frankensim` executable (`fs-cli`):

- The server owns a static allow-list (`assembly-gallery.mjs`) mapping each gallery ID
  to its tracked `.fsim` file, allowed analysis modes (`transient`, `modal`, `harmonic`,
  `stationary`), and server-pinned tracked card packs (`.fsmcdpk`, `.fsintpk`, `.fsmatpk`).
  The browser never supplies filesystem or pack paths.
- You can inspect or edit the `.fsim` text in the dialog to run counterfactuals
  (for example changing spring stiffness, removing the Otis leaf spring, or changing
  pocket-watch oil temperature) inside a private temporary directory without modifying
  repository files.
- `POST /api/assembly/run` executes `frankensim --json run` followed by
  `frankensim --json explain` under the shared single-job slot, cancellation handler,
  and 60-second execution budget, validates the returned explanation, and opens it
  directly in the Analysis Workspace (labeled **Local engine**) with full probe charts,
  8-term requirement verdicts, baseline pinning, and raw report export.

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
probe values remain inspectable. **Requirements CSV** exports one row per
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

**Import a run** accepts VTU and VTR spatial fields as well as JSON and CSV.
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

`--browser /path/to/chromium` selects an existing browser; `--screenshots DIR`
retains a screenshot whose input is explicitly labeled as a UI test fixture.
API responses in this smoke check are test doubles, never Rust physics evidence.

In hosts that prohibit browser navigation, `--in-memory` loads the same HTML/CSS/JS
through Playwright, changing only module URLs. This verifies browser rendering and
interactions but **not** served-asset/CSP integration or durable browser storage.
No browser security policy is disabled. The Node tests independently cover actual
HTTP. Native Rust execution, platform listening fidelity and Safari/Firefox remain
separate checks; neither fixture suite establishes them.
