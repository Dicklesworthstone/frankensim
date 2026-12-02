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
field `Unit` attributes are retained without rescaling. A field without a unit is
shown as `unspecified`. No material properties or physical units are inferred from
an attractive color, filename or model label.

The reader supports the existing writer's single-piece `UnstructuredGrid` subset:
triangles, planar convex quads, tetrahedra and convex planar-faced hexahedra.
Point and cell fields remain separate. Scalar and three-component vector arrays
retain their source entity indices and full-precision values. Volume meshes can
show their **exterior faces** or an **X, Y or Z section** through the original
tetrahedral or hexahedral cells. Original cell connectivity is retained, and
interior cell values also remain available by entering their original probe index.
This is a surface and section viewer, not a volume renderer. VTR supports one complete
rectilinear piece with nonuniform, strictly increasing coordinate axes; original
point and cell indices retain VTK X-fastest ordering. Mixed volume/surface cells,
nonplanar quads, binary/appended/compressed VTK, parallel pieces and XDMF are not supported.
Unsupported files are refused, not partially imported or silently repaired.

## Inspect a field

Select a field and, for vectors, magnitude or a signed X/Y/Z component. Click a
surface element to probe an original entity: cell fields select its owning volume
or surface cell; point fields select the nearest barycentric vertex. The readout
shows the exact source sample, not an interpolated color value. Enter an original
point/cell index to inspect interior values as well.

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

Pin a run to compare the same field/entity on exactly matching source geometry.
Cell comparisons require original source connectivity; a matching visible exterior
alone is not enough to establish interior cell identity. Incompatible comparisons
are labeled rather than forced onto the same plot. Probe charts connect samples
for visual reading; playback and probe readouts always select source records.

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
converter. The browser test exercises the real UI with explicitly synthetic field
fixtures, not native Rust solver output. `--in-memory` is available on test hosts
that prohibit browser navigation; it rewrites only module/stylesheet URLs and
cannot establish served-asset/CSP integration or durable browser persistence.
`--screenshots DIR` records the actual viewer with its synthetic-fixture label.
GPU and software execution are reported separately. No browser security policy is
disabled. Native Rust execution, large production meshes and other browsers remain
separate validations.
