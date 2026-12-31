# A steel cantilever from an Abaqus or Nastran deck

`cantilever.inp` describes a steel bar 200 mm long and 20 mm square, cut into 240 quadratic
tetrahedra (C3D10). One end is clamped (`ENCASTRE`). A pressure of 0.1 MPa on the top face pushes
it down with 400 N in all. The file is an ordinary Abaqus linear static deck in SI units.
CalculiX 2.24 stops at its `ROOT, ENCASTRE`, because it reads only degree-of-freedom numbers on
`*BOUNDARY`; with `ROOT, 1, 3` in its place, which holds the same three motions of a solid's
nodes, CalculiX runs it.

```
frankensim static-deck examples/static-deck/cantilever.inp
```

`frankensim run examples/static-deck/cantilever.inp` does the same and keeps the run in
`frankensim.db`, for `frankensim explain`. It sends a deck with a frequency or heat-transfer step to
the command for that.

This command reports that the middle of the free end, node 273, moves 0.1412 mm down. A
Timoshenko beam of the same steel bends 0.1443 mm, so the answer is 2.2 % short of it; the mesh
has two elements through the depth. The clamp carries the 400 N, and the strain energy is half
the work of the load. The largest element-mean von Mises stress, 19.5 MPa, is in an element at
the clamp. Beam theory gives 30 MPa at the top and bottom surfaces there. That is a surface peak,
which an average over one of the two elements through the depth cannot reach.

An independent dense numpy solve of the same mesh and loads moves node 273 by -1.412145709730e-4
m. The test `the_example_cantilever_agrees_with_an_independent_solve` in
`crates/fs-cli/src/static_deck.rs` holds the command to that within 1e-6. CalculiX 2.24, given
the deck with `ROOT, 1, 3`, moves node 273 by -1.41215e-4 m, the command's answer to the six
digits its result file holds (2026-12-31).

`cantilever.bdf` is the same bar as a Nastran `SOL 101` deck in small field: 240 `CTETRA` of ten
grid points with the same numbers, `MAT1` and `PSOLID`, the root held by `SPC1` on components
123, and the pressure as 40 `PLOAD4` cards that name each face by a corner on it and the corner
off it. The case control selects them with `SPC = 1` and `LOAD = 2`.

```
frankensim static-deck examples/static-deck/cantilever.bdf
```

Its coordinates are written in eight columns, so they are the Abaqus deck's rounded to within
3e-17 m. The test `the_nastran_example_gives_the_answer_of_the_abaqus_one` holds its
displacements to the Abaqus deck's within 1e-9 of the largest.

Decks from FreeCAD's and PrePoMax's CalculiX writers are read as they stand, when they hold one
static step on solid elements: supports, forces, pressures, gravity, a rotation (`CENTRIF`) and
temperatures. FreeCAD's thermomechanical decks (`*COUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE`)
are read too: the temperatures are found first, then the stresses they make. Contact, ties, shells, beams and plasticity are refused by name.

The cards the command reads and the cards it refuses are listed in `crates/fs-cli/CONTRACT.md`,
under `static-deck`.
