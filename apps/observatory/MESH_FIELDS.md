# Spatial fields in Observatory

The same local workspace now reads **actual mesh and field exports**, rather than
limiting visualization to the hard-coded concentric section. Start as before:

```sh
node apps/observatory/server.mjs --open
```

## Open an existing native export

Drop an ASCII `.vtu` file emitted by `fs-viz::vtu::VtuWriter::write_ascii`, or a
`.vtr` rectilinear export from a cooling run, into the workspace. **Import a run**
accepts both formats. Declare the original coordinate unit in the import dialog:
metres, centimetres or millimetres. Only coordinates are converted;
field `Unit` attributes are retained without rescaling. In a standalone file,
a field without a unit is shown as `unspecified`. No material properties or physical units are inferred from
an attractive color, filename or model label.

The reader supports the existing writer's single-piece `UnstructuredGrid` subset:
triangles, planar convex quads, tetrahedra and convex planar-faced hexahedra.
Quadratic tetrahedra and hexahedra (VTK types 24 and 25, which C3D10 and C3D20
meshes use) are drawn by their corner points, with straight edges. Their midside
points keep their values, which a probe of the point reads, but those values do
not color the display.
Point and cell fields remain separate. Scalar and three-component vector arrays
retain their source entity indices and full-precision values. A six-component
array, such as a stress, is read as a symmetric tensor in VTK's component order
XX, YY, ZZ, XY, YZ, XZ. It appears as six scalar fields, `<name> XX` to
`<name> XZ`, with the same values and unit. Volume meshes can
show their **exterior faces** or an **X, Y or Z section** through the original
tetrahedral or hexahedral cells. Original cell connectivity is retained, and
interior cell values also remain available by entering their original probe index.
This is a surface and section viewer, not a volume renderer. VTR supports one complete
rectilinear piece with nonuniform, strictly increasing coordinate axes; original
point and cell indices retain VTK X-fastest ordering. Mixed volume/surface cells,
nonplanar quads, binary/appended/compressed VTK, parallel pieces and XDMF are not supported.
Unsupported files are refused, not partially imported or silently repaired.

### Inspect a cooling-cht result offline

Select the JSON report from `frankensim --json cooling-cht` and its original
`.vtr` together, in either order. Confirm **Metres**. The viewer reads only the
selected files. Keep the VTR filename from the report even if the directory
has changed. The scene JSON is the input to the solver. It cannot replace the
result report.

For a native `frankensim.cooling-cht.convergence.v1` report, open the
JSON alone for the three levels or select it together with the original
finest-grid VTR to inspect the field. Use **Compare three grids** to
return to the measurements. A saved field snapshot retains the complete
report, including the coarser measurements. Only the finest grid has
spatial data. Imports remain unverified.

Choose a temperature (K) or flow (m³/s) in the comparison. Changes are
relative to the previous grid. For monotone results the CLI reports the
observed order, the order used for extrapolation (at most two), the
Richardson estimate and an absolute fine-grid GCI in the quantity's units.
The band assumes asymptotic behavior. It cannot establish a guaranteed
limit or exclude errors from changing geometry. Agreement to roundoff
does not prove zero error. The CSV retains full precision. The original
report retains all quantities.

For the [12-design fin comparison](README.md#choose-a-fin-design-for-a-chip-temperature-limit),
open the single `fin-fields.json` download. It includes the chip limit
from the input, the original study report and a report and VTR for each
completed point. The viewer checks the selected minimum, temperatures,
inflows and field summaries before showing the table. Selecting a point
reads its stored field locally. **Export snapshot** saves only the
selected grid and its individual report.

If you ran the CLI yourself, select the original `fin-study.json` input
and its JSON study report together. The report omits the requested bound
so both files are required. This opens the comparison and CSV export
without field controls or new solves. Imported input and report identity
cannot be authenticated.

Try the [fan enclosure](../../examples/cooling-cht/fan-enclosure.json). In a
fresh directory, add `"output": {"vtk": "board.vtr"}` to a copy of that scene,
save it as `board.json`, and run `frankensim --json cooling-cht board.json > board.report.json`.
Open `board.report.json` and `board.vtr`. **Jump to material peak** selects the
hottest original cell of the plastic, circuit board or package and opens a
section through it. **Fastest fluid** switches to velocity. The exact probe
shows the cell centre, material ID and name.

The paired reader checks cell counts, spacing and the final solid maximum.
For steady and frozen-flow results it also checks material means and
maxima, hottest solid location and maximum speed. It applies the native
writer's SI units to the fields. **Export source report** retains the JSON
unchanged. **Export snapshot** keeps both the field and the report for
inspection on another machine. Reopening the snapshot repeats the checks.

Fully unsteady results use material IDs. The viewer finds the fastest
fluid cell and hottest solid cell in the final grid. For subgrid models
it checks the final maxima of eddy viscosity and turbulent conductivity
against the report. Fluid kinetic energy comes from staggered face
velocities in the solver. The cell-centred speeds alone cannot recover it.

For both frozen-flow and fully unsteady results, **Recorded peak** selects
the hottest published sample. When you open a report with its VTR, the
3D view stays on the final field. A [wake playback snapshot](README.md#follow-a-heated-wake-through-startup)
contains a field per sample. Opening it repeats the checks on each grid
and report and links the chart, section and probe to the same clock.
Restored snapshots remain unverified imports.
**Export history CSV** keeps the recorded times, maximum solid temperature
(K), source, storage change, boundary outflow and closure (J), radiated
power (W), and fluid kinetic energy (J) when available. The CLI may omit
intermediate steps. Each heat balance covers one solver step, even when
successive records are farther apart. Summing a sparse export will miss
the intervening energy changes.

For compact components, open the report and VTR together. **Package junction**
lists the final temperatures, including those of unpowered packages. The
reader matches the junctions to the additional solid material in the VTR,
checks the total applied power and checks steady case and board heat balances.
The VTR uses one material ID for all compact components. When temperatures
tie, the reader shows each package's heat paths but cannot locate the individual
packages. Standalone VTRs carry no package names or heat flows. Agreement of
the summaries cannot authenticate the input files or establish compliance.

### Open the cooling decision alongside the field

From a cooling `frankensim --json run` result, select **both** `RUN.report.json`
and `RUN.field.vtu` in one import. Keep the original filenames and confirm
**Metres**. The explorer opens the hottest mesh point. **Probe hottest point**
returns to it after you inspect another cell or point. **Inspect the evidence**
shows all eight temperature uncertainty terms. Expand a term to read the
producer's explanation.

For [transient cooling](../../data/reference-project/TRANSIENT.md), the
published field contains only the final instant. The maximum is spatial at
that instant. Earlier temperatures and the maximum over time remain unknown.
The clock, CSV, PNG and saved mesh retain the reported final time. Playback
stays disabled. The temporal estimate compares the two time grids. If the
solver resolves no difference, the estimate remains unavailable.

The card shows the reported regional decision. For example, the reference
cooling project has a positive nominal margin and still reports
**indeterminate**. Its remaining headroom is the nominal margin less the
required margin and measured uncertainty widths. Missing terms have no known
bound. Headroom alone cannot establish compliance.

This path accepts an engineering v1 report with one Estimated
`temperature-max` requirement in kelvin and one tetrahedral field with
point `temperature` in K. It checks run names, vertex and element counts, both
conduction extrema, the reported maximum at printed precision and consistency
of the reported margins and budget. The point shown is the **mesh** maximum.
These checks cannot authenticate the files or establish region membership.
If a regional maximum differs from the mesh maximum, open the field alone.
A refused pair leaves the current run intact.

The report has an 8 MiB limit within the 32 MiB import total. **Export source
report** saves the original JSON text. **Export snapshot** includes the report
and mesh. On import or browser restore, the viewer checks them together again.

## Inspect a field

Select a field and, for vectors, magnitude or a signed X/Y/Z component. Click a
surface element to probe an original entity: cell fields select its owning volume
or surface cell; point fields select the nearest barycentric vertex. The readout
shows the exact source sample, not an interpolated color value. Enter an original
point/cell index to inspect interior values as well.

**Probe min** and **Probe max** select the original point or cell with the
lowest or highest value in the current frame. Check **Search all frames** to
pause at the extreme anywhere in a recording. Ties select the earliest frame,
then the lowest original index. For vectors the search follows the displayed
magnitude or signed component. A section or deformation changes only the view.
The search includes interior and off-plane entities and excludes interpolated
colors. The probe details show the full numeric value.
When extrema would round to the same label, the scale, metrics and PNG
use extra digits so a small gradient stays visible.

For example, open the cooling reference run's `.field.vtu`, select metres,
choose **temperature** and click **Probe max**. Compare the point value in K
with `temperature-max` in the same run's `.report.json`. A matching value
checks the export. It does not establish compliance with the temperature limit.

### Inspect a volume section

Choose **X section**, **Y section** or **Z section** under **Geometry view**.
Set the plane's position in metres with the number field or slider. Its position
must lie inside the original reference mesh bounds. An invalid position restores
the previous view and controls with an explanation; a valid plane that intersects
no cell area shows an explicit empty-section message. Surface-only meshes and
snapshots without original volume connectivity keep their exterior view and explain
why section controls are unavailable.

The plane cuts reference coordinates. If displacement display is enabled, the
existing recorded displacement is interpolated onto the cut vertices and applied
afterward. The displayed section can therefore bend with the mesh; it is not a
fixed laboratory-space plane through the deformed body. Moving the plane or scaling
displacement changes no source coordinates, field values, probe histories or exports.

Section colors interpolate point-field components along the original cell edges;
vector magnitude is evaluated after that interpolation. Opposing vectors can cancel,
so a point-vector magnitude section uses zero as its fixed lower color limit.
Cell colors retain their original cell value without averaging across interfaces.
Clicking a section selects its original cell for a cell field, or the original
point with the largest contribution at the clicked location for a point field.
The readout and CSV always contain that entity's exact source samples, not a new
interpolated probe. The view caption and PNG identify the reference section and
its position; **Exterior faces** restores the full exterior.

### Camera, colors and deformation

Orbit by dragging, pan with Shift-drag, zoom using the wheel or buttons, or focus
the viewport and use the arrow keys, +/- and 0. The camera fits the reference mesh
without distorting its aspect ratio. Element edges can be toggled. The fixed color
scale spans **all recorded frames**, so heating or cooling cannot be hidden by
per-frame auto-normalization. Point colors use triangle interpolation only for
display; cell fields remain discontinuous across their interfaces.

The WebGL renderer uploads normalized floating-point coordinates for display while
retaining the source doubles for probes and export. A bounded, depth-tested
software renderer uses the same vertex data, camera and color ramp on hosts where
WebGL is unavailable. Its raster is capped at 400,000 pixels and 24 million pixel
visits per draw. Extreme overlap produces an explicit refusal, not dropped faces;
source data and probes remain usable. It is a fallback, not a GPU-speed claim.
Neither renderer is a simulation kernel or a mesh validity certificate.

For deformation, explicitly choose a **three-component point field in metres** in
the displacement selector. Set its display multiplier; zero displays reference
geometry. Imported JSON may predeclare `mesh.displacement_field`, but a VTU field
name is never guessed to mean displacement. A multiplier changes only rendering,
not the stored geometry or result. Excessive displacement falls back to reference
geometry with a warning; it never loses the accepted field history.

## Replay a recorded sequence

For an existing ParaView **PVD collection**, select its `.pvd` file together with
every referenced `.vtu` or `.vtr` frame through **Import a run**, or drop those
files together. Use **Import folder** when the collection references subdirectories;
this preserves relative paths even when different folders contain the same basename.
Choose one self-contained results folder with one collection and at most 512 frames
(513 selected files including the manifest).

Declare both the coordinate unit and the **recorded time unit**: seconds,
milliseconds or microseconds. PVD timestep values are ordered numerically and
converted to seconds; filenames and frame numbers never establish elapsed time.
Every time must identify exactly one complete dataset. Multiple parts or groups,
duplicate times, missing files and changes in geometry or field layout refuse the
whole import and leave the accepted result intact. References must be local paths
inside the selected folder; absolute paths and parent-directory references refuse.
Only explicitly selected files are read. A PVD file is an external collection of
recorded data, not evidence that a native FrankenSim solver produced it.

Alternatively, convert already-exported native snapshots with explicit times:

```sh
node apps/observatory/tools/vtu-to-observatory.mjs \
  --units m --output field-sequence.json --times 0,0.1,0.25 \
  frame-0.vtu frame-1.vtu frame-2.vtu
```

Then import `field-sequence.json`. The output path must be new. Times are supplied
explicitly, never guessed from filenames. Geometry, original connectivity,
field names/associations/components/units and source description must match.
Changing-mesh sequences must be imported as separate runs; no remeshing,
resampling, entity matching or new thermal/fluid state is invented.

Play/pause, previous/next, speed and the frame slider inspect **recorded time**.
Between records playback holds the last recorded frame. It does not integrate or
interpolate physics. Playback pauses at the end, when switching runs and when the
page is hidden. The existing signal panel becomes an exact probe history; clicking
it or using its left/right keys selects recorded frames. One static export never
produces an invented time history. Static time zero is only a viewer reference.

## Compare two fields

Choose **Pin current run**, then open a second run and select the physical
field. The inspector shows the pinned sample and **current − pinned** at the
selected point or cell. **Probe largest change** pauses at the biggest absolute
difference across every source entity and frame, including off-section points.
The sign is retained. Ties select the earliest frame and lowest index.

**Color by change** uses a scale centered on zero and fixed across all frames.
Blue indicates a decrease and red an increase. A section interpolates the
changes at source points for display. Vector magnitude compares the two
magnitudes. Select X, Y or Z for a signed component. The metrics, raw probes
and snapshot JSON still contain the original fields. **Export comparison CSV**
saves the current, pinned and signed difference columns for the selected
probe. The PNG identifies both runs when showing changes.

This requires identical source geometry and ordering, field name, association,
component count and declared unit. Cells also require original connectivity.
If recorded time grids differ, the viewer can overlay the two histories but
withholds differences. No samples are aligned by interpolation. For two static
snapshots the zero time is only a viewer reference. Neither a matching mesh
nor an observed change establishes equivalent physical conditions.

## Keep and share results

Mesh runs use the existing run library. JSON export retains every admitted source
coordinate, original cell, frame and field value. CSV exports the selected
entity/component's complete probe history. PNG includes the source classification,
field, color limits, frame, displacement multiplier and any reference section.
Restored/imported results
remain labeled as such; source assertions are not authenticated certificates.

Maximum import: **32 MiB total across selected files**, 50,000 points, 50,000 original cells, 100,000 exterior
triangles, 512 frames, 24 fields and 2 million total numeric values. These are
explicit browser working-set limits, not a claim of unbounded production-scale
postprocessing. Signal CSV and signal JSON retain their original 8 MiB limit.
Each displayed section is also bounded at 100,000 vertices and 100,000 triangles.
Large runs stay available in memory even if they do not fit the optional 3 MiB
browser storage budget; smaller runs are not evicted merely by importing a larger
one. Export JSON for durable retention.

## Focused tests

```sh
node --test apps/observatory/tests/mesh*.test.mjs
python apps/observatory/tests/mesh_browser.py --url http://127.0.0.1:7070
```

The Node tests include real loopback asset serving and execution of the actual
converter. The browser test uses synthetic field fixtures by default. Add
`--cooling-report PATH/TO/RUN.report.json` to check a real CLI cooling
reference export alongside those cases. Keep its original `RUN.field.vtu` in
the same directory. The test reads the VTU independently, checks both probe
indices, opens the reported uncertainty terms, checks the source download and
refuses a changed peak while retaining the current run.
Add `--compare-cooling PATH/TO/SECOND.report.json` for a second export on
the same mesh and clock. For example, use the transient cooling run as the
baseline and the pulsed run as the second field. The test independently reads
both VTUs and checks the selected point and signed CSV difference.
`--in-memory` is available on test hosts
that prohibit browser navigation. It rewrites only module/stylesheet URLs and
cannot establish served-asset/CSP integration or durable browser persistence.
`--screenshots DIR` records the viewer with its synthetic-fixture label and,
for a transient reference, the exported final-field PNG under its run ID.
GPU and software execution are reported separately. No browser security policy is
disabled. Native Rust execution, large production meshes and other browsers remain
separate validations.
