# Closed body modes from a shell assembly (il Cannone violin)

`shell_body_modes` reads a `frankensim.shell-assembly.v1` table, builds one
`fs_couple::shear_shell::assembly::MaterialShellAssembly` from its components, ties them with the rigid
work-conjugate mortar, runs the one assembled eigensolve (`reduce`), and puts the enclosed air on the same
modes: one collective compression spring on the shell modes' cavity volume rows plus the neck plug
(the library's `HelmholtzModalCavity`). It prints the in-vacuo shell modes, the air-coupled modes with the neck
open and sealed, and the effective mass of every coupled mode at the table's `drive` points. No frequency, loss
or gain is edited anywhere. It is the guitar example's path (`guitar_body_modes`) with the table's plates in
several uniform-thickness zones (a component's group is its name up to the first `-`) and the drive points
named by the table instead of fixed in the code.

```bash
cargo run --release -p fs-couple --example shell_body_modes -- \
  data/instruments/geometry/violin-cannone-guarneri-1743-esrf2026/shell-assembly-h8.tsv PACK_DIR \
  --modes 6 --fmin 20 --fmax 900 --shapes shapes.tsv
```

These are the arguments of the run of record (`body-mode-results.tsv`). The window must hold at least `--modes` shell
modes, or the assembly refuses ("assembled shell window has fewer modes than requested"); 24 modes in 20-700 Hz,
the arguments this README showed before, refuse on this table.

`--shapes` writes the displacement of the top and back nodes along their directors; `--node-shapes PATH` writes the three
global displacement components of every node of every part (m/sqrt(kg), mass-normalized) for the first 36 air-coupled modes.
After the coupled lists the example prints, for every open-sound-hole mode, the share of the shell kinetic energy carried by each group of
parts, using lumped nodal masses: a third of each triangle's area times its thickness and its pack's density.

`--fholes RASTER.tsv` recomputes the table's neck from a hole raster. The table's `cavity` row is one circular flanged
neck (the `neck` meta row says how it was found). `gen_violin_shell_assembly.py neck=bem`, the default since 2026-11-01,
writes the neck of `top-plate-fhole-conductance.tsv`: the `fs_bem::plate_aperture` conductance of both f-holes together
through their measured pair bore (`crates/fs-bem/examples/fhole_conductance.rs`), with the bore as the neck length.
`neck=ellipse` writes the earlier estimate, the summed equivalent-ellipse conductances at the top thickness at the holes,
which the scaled and shifted sensitivity tables still need. With `--fholes`, the example computes the conductance of all
the raster's holes together with `fs_bem::plate_aperture`, through a rigid plate of the table's neck length. It runs
subdivisions 1, 2, 4 and 8 of the 0.5 mm cells and takes the Richardson limit, and it refuses a ladder that is not
monotone or has an observed order below 0.5. The neck becomes the circular flanged neck of that conductance, found by
bisection on the library's own neck. For il Cannone the raster is `top-plate-fholes.tsv`, and on a `neck=bem` table the
flag gives back the table's own neck; the ladder takes about a minute on 16 workers. Still not represented: the arching
of the top, the finite body, and the cavity side of the holes (a half-space stands in for each side).

`PACK_DIR/<name>.fsmatpk` must exist for the pack names in the table (`spruce`, `maple`). The violin top, bass bar and
soundpost are Norway spruce (Viala et al. 2020 violin quarters); the runs before 2026-10-23 used the guitar Sitka pack
`guitar-spruce-sitka-fpl-gtr282-shell` for them:

```bash
cargo run -p xtask -- matdb-pack --manifest ABS/data/matdb/seed-v1/violin-spruce-norway-viala2020-shell/manifest.tsv --out ABS/PACK_DIR/spruce.fsmatpk
cargo run -p xtask -- matdb-pack --manifest ABS/data/matdb/seed-v1/violin-maple-sycamore-sonderegger2013-shell/manifest.tsv --out ABS/PACK_DIR/maple.fsmatpk
```

Tools next to this file (Python; run with `uv run --python 3.12 --with triangle --with numpy python3 -I ...`):

- `gen_violin_shell_assembly.py SPECIMEN_DIR OUT.tsv H_MM [key=value ...]` writes the table from the specimen
  tables (options: `scale_xz`, `thickness_shift_mm` as declared sensitivities; `bar`, `post`, `bridge` = 0 or 1;
  `zone_step_top_mm`, `zone_step_back_mm`, `min_patch`, `edge`; `fanfix=1` repairs the vertices where a component meets itself,
  which some scaled meshes need and the base table does not; `cavity_volume=exact`, the default since 2026-10-23, records the
  air volume enclosed by the inner skins, 2.0610 L for the base table, and `cavity_volume=facet` the facet sum of the earlier
  tables, 1.9653 L, which is origin dependent for open surfaces; `uniform_t_mm` gives every plate zone one thickness, a weld
  diagnostic; `neck=bem`, the default, or `neck=ellipse`, see `--fholes` above). With every option at its default the output is byte-identical to the committed `shell-assembly-h8.tsv`. Every
  choice that is not a table number is a `meta` row of the output. `instrument=cello`, with the mesh options `foot_band_mm`,
  `crossing_snap_mm`, `rib_layers` and `bridge_dp_mm`, builds the cello body from a cello specimen directory laid out like
  il Cannone's (`data/instruments/geometry/cello-castelbarco-1697-shell/README.md`); each is off by default.
- `cello_specimen.py CANNONE_DIR OUT_DIR` maps the il Cannone tables to the cello's printed dimensions (every mapping and
  ASSUMPTION is a `PROVENANCE.tsv` row), `cello_bridge_19g.py SPECIMEN_DIR NEW_DIR` sets its bridge to the published 19 g,
  `cello_fhole_ring_check.py SPECIMEN_DIR` prints each f-hole's clearance from the rib ring, and `cello_shell_card.py CARD
  ASSEMBLE_SHELL_OUTPUT OUT_CARD` rebuilds a card's body and cavity records from `assemble-shell`'s output.
  `cello_fhole_walls.py SPECIMEN_DIR OUT_DIR` writes an outline specimen's DECLARED f-hole bores (its own thickness map
  along each traced ring; no CT of the cello exists) and the raster on the grid `crates/fs-bem/examples/fhole_conductance.rs`
  reads; `cello_specimen.py ... fhole_walls= fhole_conductance=` carries the walls and that example's conductance into the
  specimen for `neck=bem`. `check_cello_shell.py WORK_DIR` reproduces the cello directory byte for byte from them.
- `seat_traced_plate.py BASE.tsv OUTLINE.tsv OUT.tsv --depths ... --density ... --notches ...` puts a traced, tapered plate
  where a table has a flat stand-in, and stands each foot on a rigid footprint of its own depth. The ties, the drives and
  the other parts stay as they were.
- `solve_tied_shell.py solve TABLE OUT.bin WORK_DIR --card NAME=PACK ... --gas RHO C` solves such a table: see "Two solvers".
- `check_shell_assembly.py TABLE name=kg/m3 ...` prints per component the facet-against-director alignment,
  triangle quality and mass, every tie's gap (about 1e-9 m when the generator is right) and the cavity volume, and
  refuses (as the owner's code does) a component that is not edge-connected, a vertex with several fans, or neighbouring
  facets whose normals differ by more than 0.9 in cosine.
- `classify_violin_modes.py TABLE OUTPUT.txt SHAPES.tsv` applies the identification rules of `body-mode-preregistration.tsv`
  to a run and prints each named mode against its band.
  - A mode whose bridge kinetic share exceeds one half is a bridge mode. It stays in the printed table with its share and is
    left out of the corpus-mode chain (orchestrator ruling, mail 6065).
  - An output without the share block excludes nothing, and the classifier says so.
  - `test_classify_violin_modes.py` pins the threshold. Run it with
    `uv run --python 3.12 --with numpy python -m unittest discover -s crates/fs-couple/examples/shell_body_modes -p 'test_classify_violin_modes.py'`.
- `make_results.py OUT.tsv UNUSED RUN=OUTPUT.txt ...` and `make_outcome.py OUT.tsv RUN=CLASSIFY_OUTPUT.txt ...` write
  `body-mode-results.tsv` (the air-coupled mode list of each run) and `body-mode-outcome.tsv` (the registered rules per run);
  a run whose name starts with `cracked` is labelled superseded.
- `gen_violin_maple_pack.py REPO_ROOT OUT_ROOT [shear=ultrasonic|shear=fpl] [inplane=laemmlein] [bridge=merhar2020]` writes the shell-ready
  maple pack from the committed Sonderegger 2013 and Laemmlein 2020 packs: E_L, E_R and nu_LR static (Sonderegger), G_LR
  in the audio band (Laemmlein's violin-back plates), G_LT and G_RT ultrasonic (no audio-band source found).
  - `shear=ultrasonic` writes the earlier pack, with G_LR ultrasonic too.
  - `shear=fpl` writes the Wood Handbook shear sensitivity.
  - `inplane=laemmlein` writes the audio-band pack, with density, E_L, E_R and G_LR all from Laemmlein's plates; it is
    registered as `violin-maple-sycamore-sonderegger2013-shell-laemmlein`, and the violin, viola and cello maple parts use it.
  - `bridge=merhar2020` writes the violin bridge's pack: its parent pack with the density replaced by the measured density
    of an Aubert violin bridge (560 kg/m3, from the bridge's own mass and volume, Merhar and Humar 2020, committed as
    `maple-bridge-aubert-merhar2020`). With `inplane=laemmlein` the parent is the audio-band pack and the bridge pack is
    `violin-maple-sycamore-sonderegger2013-shell-laemmlein-bridge-merhar2020`; without it the parent is the registered pack
    (626 kg/m3) and the bridge pack is `violin-maple-sycamore-sonderegger2013-shell-bridge-merhar2020`, for the pages whose
    maple parts use the registered pack. Its stiffness and loss rows are the parent's byte for byte, a declared borrowing.
- `gen_violin_spruce_pack.py REPO_ROOT OUT_ROOT` writes the shell-ready Norway spruce pack from the committed Viala 2020
  violin-quarter pack, with the Sitka nu_LR of the Wood Handbook pack as a declared surrogate.

Modelled: top plate with its two f-holes, back plate, one rib strip, bass bar (wall shell on the top), soundpost
(tube shell between the inner skins), bridge (shell on the outer skin at its two feet, grain from the feet to the top;
the tables before 2026-10-23 had the grain across the bridge, which put a bridge mode at 367 Hz, 99 percent of its
kinetic energy in the bridge, among the body modes),
enclosed air with the two f-holes as one neck of their conductance. Not modelled: neck and upper block, tail block, tailpiece, strings,
chinrest, linings and corner blocks, purfling, varnish, glue compliance (named in the table's `omitted` row and
in `body-mode-preregistration.tsv`).

The owner's code refuses, before any frequency: neighbouring facets or a facet and its director more than about 26 degrees apart (the post is a 16-gon),
a component that is not one edge-connected body with one fan at every vertex, a node that is a slave in one tie and a master in another, a node twice in one tie
(rings are cut into two chains) and a table of 72 components (63 and 61 were accepted; the exact bound is not stated here, and the scaled variants are merged to fit).

## Two solvers

The native solver gives every part one thickness. `solve_tied_shell.py` also reads a table's `nodal_thickness_mm_PART` row
and is a separate implementation of the same laws in numpy, so each checks the other. On
`cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-bem.tsv`, which both accept, all 764 air-coupled modes up to
4,939 Hz agree within 4 parts per million in frequency and 0.33 percent in loss rate (median 5e-8 and 3e-6). It counts the
modes of every window by the inertia at the window's edges and stops if one is missing.

```bash
MKL_THREADING_LAYER=TBB OMP_NUM_THREADS=3 uv run --python 3.12 --with numpy --with scipy --with pypardiso python \
  crates/fs-couple/examples/shell_body_modes/solve_tied_shell.py solve \
  data/instruments/geometry/cello-castelbarco-1697-shell/shell-assembly-h12.5-outline-r24-corners-bridge-bem.tsv body.bin body-work \
  --card spruce=violin-spruce-norway-viala2020-shell --card maple=violin-maple-sycamore-sonderegger2013-shell-laemmlein \
  --card bridgemaple=maple-bridge-rodgers-masino1990-shell \
  --gas 1.2041 343.2045
```

It takes about eight minutes on six cores (x86-64; pypardiso needs MKL).

## Independent check of the shell and tie machinery (no specimen data)

`gen_check_strip.py REPO_ROOT KIND OUT.tsv NX [K=..]` writes free spruce strips (500 x 25 x 3 mm, grain along the length, the guitar spruce shell pack) as tables for this example and prints the
closed-form free-free Euler-Bernoulli bending frequencies f_n = (beta_n L)^2 / (2 pi L^2) sqrt(E_L I / rho A), beta_n L = 4.73004, 7.85320, 10.99561, 14.13717 (roots of cos x cosh x = 1), and a Timoshenko
estimate. KIND `plate` is one component, `split` the same strip as two components tied end to end at the midsurface, `tbeam` the strip with a 12 x 3 mm wall standing on its upper skin along the whole length,
tied on the skin (side +1, full rotations): the junction that every body table uses for ribs, bar, post and bridge. Run 2026-10-22 with the binary of 8a0fb7ec1 (drilling penalty 1e-3), trj, free in vacuo:

- plate, closed form 63.520, 175.095, 343.256, 567.420 Hz (Timoshenko estimate 63.48, 174.76, 341.97, 563.93): shell 20 / 40 / 80 / 160 elements along the length: 63.68, 63.53, 63.49, 63.48 (mode 1);
  176.80, 175.18, 174.82, 174.73 (mode 2); modes 4 and 5 of the 80 and 160 element runs (the third listed mode, 309 Hz, lies near the first-torsion estimate of a thin strip and is not compared): 342.09 and 564.08 (80), 341.72 and 563.01 (160). At 160 elements the shell is within 0.1 percent of the
  Timoshenko estimate on all four bending modes and 0.06, 0.2, 0.4 and 0.8 percent below the Euler-Bernoulli value on modes 1, 2, 4 and 5 (the shear and rotary-inertia effect it leaves out).
- split: the same strip as two components with one midsurface tie gives the frequencies of `plate` at 20 and 40 elements to the printed digit (63.68, 176.80, 306.58 and 63.53, 175.18, 308.38).
- tbeam: closed form (parallel axis, E_L for flange and web) 299.96 Hz for the first vertical bending mode; shell 304.52 (20), 303.36 (40), 298.29 (80, 4 layers in the wall), 297.18 (160, 4 layers),
  295.53 (80, 8 layers), 294.24 (160, 8 layers). The wall's shear flexibility is not in the Euler-Bernoulli value (a Timoshenko estimate with the wall as the shear area is 286 to 295 Hz), so the skin-tied
  T-junction sits 1.9 percent below the closed form and still falling slowly: not a 40 percent stiffness defect.
