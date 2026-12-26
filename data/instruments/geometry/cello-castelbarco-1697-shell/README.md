# Cello body: the 'Castelbarco' proportions on the il Cannone tables

A cello body for the `material_strings` shell route. It is a composite, not a
scan. The il Cannone violin specimen tables
(`../violin-cannone-guarneri-1743-esrf2026/`) are mapped to cello dimensions:

- The back length and the three bout widths come from the Library of Congress
  record of the cello by Antonio Stradivari, Cremona, 1697, "Castelbarco"
  (<https://www.loc.gov/item/2022560102/>; the repo table
  `../loc-stradivari-family-bouts/dimensions.tsv`).
- The f-holes are placed from image 0021 of the same record's images
  (<https://www.loc.gov/resource/music.musihas-200154818/?sp=21>). It is a
  measured drawing, "Cello the Castelbarco Antonius Stradivarius 1697", by John
  Montgomery, December 2005, in caliper millimetres.
- The thicknesses, arching heights, ribs, bass bar, soundpost and bridge size
  are the 4/4 column of Hans Johannsson's cello table.
- The bridge has the typical cello bridge mass of 19 g (Zhang, Woodhouse and
  Stoppani 2016).
- The measured-outline body below takes the plan outlines of the back and of
  the top from the same record's photographs (back, front and strung front, images
  0001, 0002 and 0019 of resource music.musihas-200154818), scaled by the printed
  bouts, and places the f-holes by their traced shape (image 0021) at the notch
  height the photographs show. The default body keeps the stretched il Cannone
  outline.

`PROVENANCE.tsv` gives the source of every mapped value and names each
ASSUMPTION. `specimen.tsv` gives the identity and the source ids of
`data/instruments/ledger.tsv`.

## Files

- **Specimen tables**, in the il Cannone schema:
  - `top-plate-*`, `back-plate-*`, `ribs-sections.tsv`, `bass-bar-sections.tsv`,
    `soundpost-sections.tsv`, `bridge-*`, `string-contacts.tsv`,
    `part-volumes.tsv`, `dimensions.tsv` and `PROVENANCE.tsv`;
  - written by `cello_specimen.py`, then `cello_bridge_19g.py`.
- **`shell-assembly-h12.5.tsv`**: the 12.5 mm shell table (39 components, 92
  ties), written by `gen_violin_shell_assembly.py ... instrument=cello`.
- **`shell-assembly-h12.5-bar-r24.tsv`**: the table the live cello pages are
  rendered on. It comes from the same scripts with two changes:
  `bar_slide_mm=12.27` and `rib_layers=24` in place of 6. With
  `bar_slide_mm=12.27`, `cello_specimen.py` slides the bass bar 12.27 mm toward
  the neck as one piece, so its ends sit 83.5 and 83.4 mm from the top's ends
  instead of the mapping's 71.2 and 95.7. Alan Goldblatt's cello specification
  sheet prints 80 to 85 mm, and a maker's forum post (Cliff Green) gives 80.
  Both are makers' figures, not measurements of this cello.
- **`outline-measured-loc-photographs.tsv`**: the plan outlines of the back and of the top measured on the
  photographs (z above the bottom of the back, left and right x at 1 mm rows; the front to z 730 where the
  fingerboard hides the plate edge, the back to z 748 where the neck heel hides it). Derived numbers only; no
  image is kept. Scale: the mean of the three printed bouts (346 / 234 / 440 mm), to which the measured widths agree within 0.2 percent on the back photograph and 0.9 percent on the front.
- **`shell-assembly-h12.5-outline-r24.tsv`**: the table of the measured-outline body, from the same scripts with
  `outline=outline-measured-loc-photographs.tsv fholes=fholes-trace-image0021.tsv fhstop=photo` and
  `rib_layers=24` (38 components, 17733 nodes, 30711 triangles, 87 ties). The outline, the ring, the arching, the
  thickness zones, the bar, the post and the bridge all go through one map of five landmarks (bottom edge, lower
  ledge, waist, upper ledge, top edge) between the il Cannone back and the measured back. What a printed or
  photographed distance fixes is placed, not mapped: the traced f-holes (the notch line 19.0 mm above the front's
  lower ledge, which is 405.0 mm below the top edge: the printed stop of 419 / 420 mm disagrees with the
  photographs by about 14 mm and is not used), the bridge plane on the notch line, and the bass bar, slid until its
  ends are equidistant from the top plate's ends (83.4 mm, inside Goldblatt's 80 to 85 mm).
- **`PROVENANCE-outline-r24.tsv`**: the provenance of that body's specimen, with the landmark map and its check
  rows. The specimen tables themselves are not kept: check N24 makes them again.
- **`top-plate-fhole-walls-outline-r24.tsv`**: the f-holes' bores of that specimen, DECLARED and not measured
  (no CT of this cello exists). Each hole's bore is the mean normal thickness of the specimen's
  `top-plate-maps.tsv` along its traced ring (4.39926 and 4.42334 mm), and the pair's keeps the holes' parallel
  straight-bore conductance (4.41104 mm). Written by `cello_fhole_walls.py`, which also writes the raster the
  solve reads: the specimen's rows moved -0.15 mm in z onto the solver's grid, a translation that changes no
  conductance.
- **`top-plate-fhole-conductance-outline-r24.tsv`**: the output of `crates/fs-bem/examples/fhole_conductance.rs`
  on that raster and those walls: both holes together 100.968172 mm, the Richardson limit of subdivisions 1 to 8
  (760128 cells and 71 layers at subdivision 8). It is computed and not fitted. The plate of the solve is flat,
  rigid and infinite.
- **`shell-assembly-h12.5-outline-r24-bem.tsv`**: the measured-outline table with that conductance as its neck
  (`neck=bem`, the specimen made with `fhole_walls=` and `fhole_conductance=`). It differs from
  `shell-assembly-h12.5-outline-r24.tsv`, whose neck is the equivalent-ellipse estimate of 107.13 mm, only in its
  `neck` meta row and its `cavity` row (neck radius 55.37 mm in place of 58.60 mm, length 4.411 mm). The body
  profiles `assemble-shell` writes from the two tables are the same; only the cavity record differs.
- **`bridge-outline.tsv`**: the outline of a real cello bridge with its cut-outs, traced from the published
  drawing of the bridge that Zhang, Woodhouse and Stoppani measured
  (["Motion of the cello bridge"](https://euphonics.org/wp-content/uploads/2022/03/Ailin_IC_cellobridge.pdf),
  J. Acoust. Soc. Am. 140, 2636, 2016). Derived coordinates only, in millimetres; no image is kept.
- **`shell-assembly-h12.5-outline-r24-bridge-bem.tsv`**: the same body on a real bridge. It is
  `shell-assembly-h12.5-outline-r24-bem.tsv` with that bridge in place of the one mapped from the violin, seated by
  `seat_traced_plate.py`: 2,850 nodes and 5,144 triangles, 2.6 mm deep at the crown, 8 mm over the arch and 11 mm at
  the soles (makers' figures: [Wood Sound Studio](https://woodsoundstudio.com/images/setup-charts/makers-measurements-p2.pdf),
  [Kirmser](https://archive.violinbridges.co.uk/wp-content/uploads/2015/06/bridgefitting.pdf)), 15.3 g. Each sole
  stands on a rigid footprint of its own depth; before, the bridge stood on a line and the top could bend under it.
  The depth at every node is in the `nodal_thickness_mm_bridge` row. The ties, the drives and the other parts are
  unchanged.
- **`shell-assembly-h12.5-outline-r24-corners-bridge-bem.tsv`**: the body of the recital. The ribs stand 3 mm inside
  the edge of the plates all the way round and run into the four corners, as on a real cello. Before, they followed the
  violin's ribs mapped through the plan and cut the corners off. The overhang is the `Overhang` row of the same maker's
  table. The bridge is the same outline, 2.5 mm deep at the crown, 8.5 mm over the arch and 11 mm at the soles, in a maple
  of its own (pack `maple-bridge-rodgers-masino1990-shell`, 700 kg/m3): 2,868 nodes and 5,180 triangles. The whole table has
  20,606 nodes, 35,954 triangles and 93 ties, and its cavity holds 32.60 L before the blocks and linings are taken off.
  The blocks that fill the corners are not in the table: `apps/instrument-lab/tools/cello_shell.py` adds them with the
  end blocks and the linings.
- **`cello-{C,G,D,A}.assembly`**: the `assemble-shell` options, one bridge per
  string. Their comments name the table by its earlier file name,
  `cello-h12.5-s8-v5.tsv`.
- **`cello-{C,G,D,A}-bar-r24.assembly`**: the `assemble-shell` options the live
  pages' four profiles were made with, on `shell-assembly-h12.5-bar-r24.tsv`.
  Each is `cello-X.assembly` with one row changed, `projection-work
  17592186044416` (2^44) in place of 2^41, which `assemble-shell` refuses for
  this table. The comment above that row still gives the 2^41 reasoning: the
  files are kept byte for byte as run.
- **`assemble-shell-D.txt`**: what `assemble-shell` prints for the D assembly.
- **`cello-shell-D3.material-strings`**: the bowed D3 played on this body. Its
  body and cavity records are the values in `assemble-shell-D.txt`.

All the scripts are in `crates/fs-couple/examples/shell_body_modes/`.

## Play and inspect the open D

Open `cello.html` in Instrument Lab. Click the bow state to stop on its next
change. Select C, G or A to inspect the reaction returning through that string's
bridge link while the player continues bowing D.

`open-D3.material-strings` and `cello-quartet.assembly` use the measured-outline
24-layer shell and the BEM neck above. The 192 requested shell modes receive
forces at the four distinct bridge nodes nearest the notch coordinates in
`string-contacts.tsv` (D, G, C, A). This projection ignores the 10.67 mm axial
offset between the contact table and the idealized bridge plane. In-plane
errors range from 0.60 to 2.02 mm. Link stiffness and damping come from the
single-string example. The reduced model uses the x direction at each link.

The bow and all four bridge links act along x. The card retains the driven
bending plane and D twist. In the two-plane trial the perpendicular modes
started at rest and had zero projection onto either port. Including those
modes put the dense setup above the card's 4 GiB limit. Keeping 64 bending
modes on every string with 256 shell modes also exceeded the network's
48 kHz stiffness guard (152508 versus 135717 rad/s). The driven D keeps 64.
G, C and A keep 40, 56 and 24 respectively. For their uncoupled full spans
these cutoffs are 3.46, 3.47 and 4.56 kHz from
`sqrt((T k² + EI k⁴) / μ) / (2π)` at `k = nπ/L`.
This bounds the work while keeping the passive strings comparable in
bandwidth. It does not establish convergence in the upper partials.

The card preserves the playing lengths from the whole-string measurements.
The KS510 strings speak over 690 mm. The Lampis Dominant G has its own 700 mm
span, represented by an offset stop. This is a composite setup. Each string
continues 116 mm behind the bridge, the midpoint of the 115–117 mm range in
[Fouilhé and Houssay, SMAC 2013](https://www.academia.edu/6738126/String_After_length_and_the_Cello_Tailpiece_Acoustics_and_Perception_Stockholm_SMAC_2013_).
The tail termination is fixed. Tailpiece, fingerboard and neck dynamics are absent.
The G data come from Lampis, Mayer and Chatziioannou, [JASA Express Letters](https://doi.org/10.1121/10.0034330)
and [Acta Acustica](https://doi.org/10.1051/aacus/2024034), 2024 (CC BY 4.0).

The driver replaces the template gesture with frames 1897–2165 of
[Pàmies-Vilà, Mayer, Matusiak and Chatziioannou](https://zenodo.org/records/10696680)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Speed drives the
three ribbon contacts. Position moves the bow in the viewer. The mean
bridge distance keeps the static Green correction at fixed points. D's
eight twist modes use the measured Kaplan torsion row. The steady-sliding
[Woodhouse and Galluzzo fit](https://link.springer.com/article/10.1007/s11249-025-02062-4)
extrapolates beyond its measured slip range. The 1.719 N load comes from the
earlier hyperbolic-law sweep in `descriptions/cello/sources.tsv`. The D assignment,
load and 20 ms lift are assumptions. The markers identify none of them.

With the native `material_strings` and `xtask` binaries built, run from the
repo root using a fresh output directory under the session's resource limits.

```bash
tool=apps/instrument-lab/tools/cello_stroke.py
timeout 3500 python3 -B "$tool" "$bin/material_strings" "$bin/xtask" "$out"
python3 -B "$tool" "$out" --pack "$out/cello-stroke.bin"
```

The two observer runs use one binary and must give identical unclipped WAVs.
The packed file used by `apps/instrument-lab/src/cello.ts` has a JSON header
and a 32-byte record per PCM frame. Frame i reads native step i+1. The forces
are the summed ribbon traction, prescribed normal load and four signed link
reactions on the strings. The centre slip is the mean over the step. The
static correction also loads the shell, so a link alone omits some of its
loading. The pressure trace is limited by the 16-bit encoder. G0 and G3
checks exercise the contact locations, clock, passive reactions and ring-down.
These checks cannot establish perceived similarity to a recording.

### Included playback

The bundled take used the existing optimized Linux x86-64 `material_strings`
binary (SHA-256 `e8468da1a002d7f778cd273aa604fd4f44b19f63285c607392177db66bf778ef`)
and cached KS510 and Lampis packs. The latter has the earlier pack ID
`cello-g-strings-whole-lampis-2024-lossq`. Regeneration compiles the current
manifests. Expect byte comparisons only within one build and set of packs.
Both observers gave WAV SHA-256
`5e330fafa10838e70c8fdc93a6b1d6f4644d3e61d647a1a15226657feab6b893`.

On 0.30–0.80 s of the take the pressure repeats after 326 samples. The 2–5 kHz
share of each signal's own power (remove mean, Hann window, squared FFT)
is −2.9 dB at the bow, −14.6 dB on the D bridge link and −50.8 dB in the
pressure. The same window of the local Iowa D3 analysis clip gives −21.9 dB.
These are different gestures. The ratios locate an upper-band deficit and
cannot separate modal truncation from radiation or establish a transfer
function. The BEM aperture conductance here describes cavity flow only.
The native listener supplies the compact pressure at 1 m.

### Directional D3 in the [cello studio](https://frankensim.org/instrument-tests/#/f/cello/studio)

The centre position delays that pressure by the nearest 140 samples for
propagation. At ±45° we add the part of the top motion that cancels on the
centre line. The model assumes opposite accelerations on two tangent discs
centred symmetrically about the bridge. Their 70.291 mm centre separation
comes from the two foot ties in the projected shell. Each radius is half that
distance. These discs approximate rocking and have zero net volume velocity.

The input is the **negative sum** of all four measured link reactions on
the simulated strings. The force drives the acceleration response above the
treble f-hole from [Pàmies-Vilà and Mayer, 2026](https://doi.org/10.5281/zenodo.20797149)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The reduction
uses the Day 1 maple bridge, all ten 100 kHz hits, hammer and body channels.
It estimates accelerance in (m/s²)/N by summing the cross spectra and
dividing by summed hammer power. The 100–5000 Hz material band has unity
weight, with cosine tapers to DC and 6 kHz. The band-limited offline
deconvolution has a small pre-response. No played audio enters that estimate.

For each patch, sum delayed acceleration times ρ dS/(2πR), the
[baffled Rayleigh integral](https://www.comsol.com/blogs/phase-decomposition-analysis-of-loudspeaker-vibrations).
R is the distance from each area sample to the mic. The 1 m arc, patch
extent, polarity and use of the single body sensor for a symmetric pair
are modelling choices. The donor was a different cello. This one-way
estimate leaves bridge feedback and native pressure unchanged. It omits
spatial variation within each patch, the static correction forces, other
radiation patterns and room reflections.

On the same window as above, the 2–5 kHz shares are −29.4 dB left,
−50.8 dB centre and −30.2 dB right. The strongest peak stays at 147 Hz.
The third and fourth partials are still weak and several higher ones too
strong. The Iowa comparison is diagnostic only. The graded clips stay
separate. G1/G3 checks cover quadrature refinement, on-axis cancellation,
mirror symmetry and recovery of the delayed native signal.

To build the viewer, keep the generated take and side pressure local.
Use the Lab's installed Vite dependencies, a sibling `franken_threed`
checkout (tested at `7d81a4de4a2705e9b7af74f9b79e66d6ba1e0bde`) and
NumPy for offline reduction. Set `wood` to the extracted
`Day1_21_10_2025/01_Wood_Orig_23_6g/100kSR` directory. Use fresh output
paths for the two binary files. From the repository root run

```bash
lab=apps/instrument-lab
python3 -B "$lab/tools/cello_stroke.py" "$out" --pack "$lab/src/cello-stroke.bin"
python3 -B "$lab/tools/cello_receiver.py" "$wood" "$lab/src/cello-rocking.bin"
node "$lab/tools/build-cello.mjs" apps/instrument-explorer/dist-cf/instrument-tests/cello
```

The receiver file binds the stroke SHA-256, propagation delay and signed
off-axis contribution in Pa on the 48 kHz clock. Explorer's `tools/serve.py`
serves the built scene at `/#/f/cello/studio`. Its `tools/publish.py` runs the
same scene build. The browser renders the geometry through FrankenThreeD's
WebGPU scene renderer, with a labelled WebGL 2 fallback. It follows the
audio clock and replays the native probes. It does no mechanical integration.

## Reproduce the bytes

```bash
uv run --python 3.12 --with triangle --with numpy python3 -I \
  crates/fs-couple/examples/shell_body_modes/check_cello_shell.py "$(mktemp -d)/check"
```

Check B (this table) runs only on Linux x86-64, and check A (il Cannone's h6
table) only on macOS arm64: with the same numpy and triangle versions, the
triangulation differs by architecture.

Check B24 reproduces the table of the live pages, also only on Linux x86-64
(md5 b59a6549f59166e59b1ac8b2b0bb3970). Its three steps:

```bash
s=crates/fs-couple/examples/shell_body_modes
w=$(mktemp -d)
py="uv run --python 3.12 --with numpy==2.5.4 --with triangle==20250106 python3 -I"
$py $s/cello_specimen.py data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026 "$w/raw" bar_slide_mm=12.27
$py $s/cello_bridge_19g.py "$w/raw" "$w/specimen"
$py $s/gen_violin_shell_assembly.py "$w/specimen" "$w/table.tsv" 12.5 neck=ellipse foot_band_mm=8 \
  fanfix=move crossing_snap_mm=2.5 bridge_dp_mm=0.5 rib_layers=24 instrument=cello
```

Check N24 reproduces `PROVENANCE-outline-r24.tsv`, `top-plate-fhole-walls-outline-r24.tsv` and the solver's raster on
any architecture, and the tables `shell-assembly-h12.5-outline-r24.tsv` (md5 acec5e667a6035f18b6f3f544bd662b5) and
`shell-assembly-h12.5-outline-r24-bem.tsv` (md5 babb46607d79881925866e273983ae0e) on Linux x86-64. On the body alone
(`shell_body_modes`, 256 modes, 15 to 5000 Hz, the registered spruce and maple packs) this body's lowest
open-sound-hole mode is at 82.87 Hz where the live pages' body has 82.12 Hz, its in-vacuo modes 1 to 100 lie
1.3 percent lower (median), and its highest purely bridge mode below 1 kHz is at 785 Hz (779 Hz): a body with
no strings, so these are checks against measured cellos, not matches.

Check T24 reproduces `shell-assembly-h12.5-outline-r24-bridge-bem.tsv` (md5 7334c47f72111d2d60449a635a2384cb) from the
bem table and `bridge-outline.tsv`, also on Linux x86-64. Its modes come from
`crates/fs-couple/examples/shell_body_modes/solve_tied_shell.py`, because the native solver takes one thickness per part.

Check K24 reproduces `shell-assembly-h12.5-outline-r24-corners-bridge-bem.tsv` (md5 27e73e693086d4ab9b916b487ce610e9)
from N24's specimen with `rib_overhang_mm=3` and from `bridge-outline.tsv`, also on Linux x86-64.

## Render the D3

```bash
demo=$(mktemp -d)
d=data/instruments/geometry/cello-castelbarco-1697-shell
p=crates/fs-couple/examples/material_strings/packs
cp $d/cello-shell-D3.material-strings $p/violin-spruce-norway-viala2020-shell.fsmatpk \
  $p/violin-maple-sycamore-sonderegger2013-shell.fsmatpk "$demo/"
cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/cello-ks510-mansour-2016-percival-2013/manifest.tsv \
  --out "$demo/cello-ks510.fsmatpk"
cargo run -p xtask -- matdb-pack \
  --manifest data/matdb/seed-v1/bow-hair-horse-pitteroff-woodhouse-acustica1998/manifest.tsv \
  --out "$demo/bow-hair-horse-pitteroff-woodhouse-acustica1998.fsmatpk"
cargo run --release -p fs-couple --example material_strings -- assemble-shell \
  $d/shell-assembly-h12.5.tsv $d/cello-D.assembly "$demo/cello-D.body"
cargo run --release -p fs-couple --example material_strings -- \
  "$demo/cello-shell-D3.material-strings" "$demo/d3.wav" --body-profile "$demo/cello-D.body"
```
