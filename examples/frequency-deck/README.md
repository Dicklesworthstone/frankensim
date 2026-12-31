# The natural frequencies of a steel cantilever from an Abaqus or Nastran deck

`cantilever.inp` holds the steel bar of [`examples/static-deck`](../static-deck/README.md):
200 mm long, 20 mm square, cut into 240 quadratic tetrahedra (C3D10), and clamped at one end
(`ENCASTRE`). Its one step is a Lanczos `*FREQUENCY` request for the eight lowest modes. The
file is an ordinary Abaqus deck in SI units, so the frequencies are in hertz. CalculiX 2.24 stops
at its `ROOT, ENCASTRE`, because it reads only degree-of-freedom numbers on `*BOUNDARY`; with
`ROOT, 1, 3` in its place it runs.

```
frankensim frequency-deck examples/frequency-deck/cantilever.inp
```

The command numbers the modes from the bar's lowest by an exact count of eigenvalues, so mode 3
is the third mode of this mesh. It finds:

- two bending modes at 419.15 and 419.45 Hz. The square section would give one frequency twice,
  but the six tetrahedra in each cube make it slightly stiffer one way than the other. An
  Euler-Bernoulli beam of the same steel bends at 417.76 Hz, 0.3 % lower: the mesh, with two
  elements through the depth, is a little stiff;
- the second bending pair at 2517 and 2522 Hz;
- twisting at 3765 Hz. It moves no mass along any axis, so its effective masses are zero;
- stretching at 6497 Hz, which carries 0.506 kg of the 0.615 kg that can move along the bar;
- the third bending pair at 6646 and 6673 Hz.

Together the eight modes carry 82 % of the movable mass along the bar and 89 % across it. The
movable mass, 0.615 kg, is the 0.628 kg bar less the share of its consistent mass that the rows
and columns of the clamped nodes hold.

A dense generalized eigensolve of the same stiffness and mass in numpy gives 419.152137155504 Hz
for the first mode. The test `the_example_cantilever_agrees_with_a_dense_eigensolve` in
`crates/fs-cli/src/static_deck/frequency.rs` holds the command to all eight frequencies within
1e-8 and to their effective masses within 1e-6.

CalculiX 2.24, on the same deck with `ROOT, 1, 3`, gives 419.1523 and 419.4508 Hz for the first
pair and 6497.384 Hz for stretching, within 1e-6 of this command. Its other five modes stand
higher: by 1.7e-5 to 4.1e-5 for the second pair and twisting, and by 1.3e-4 and 1.9e-4 for the
third pair (6647.216 and 6673.950 Hz). Its static answer for the same bar agrees
([`examples/static-deck`](../static-deck/README.md)), so the two programs build the same
stiffness. The difference is in the mass: this command integrates each element's consistent mass
exactly, and the same numpy solve with the four-point rule of a tetrahedron in its place gives
CalculiX's eight frequencies within 1.7e-7 (2026-12-31).

`cantilever.bdf` is the same bar as a Nastran `SOL 103` deck in small field, its root held by
`SPC1`. The case control's `METHOD = 10` selects `EIGRL,10,,,8`, the eight lowest modes, and
`PARAM,COUPMASS,1` asks for the consistent mass. Without that parameter Nastran lumps the mass;
this command still uses the consistent one, and its answer says so.

```
frankensim frequency-deck examples/frequency-deck/cantilever.bdf
```

The test `the_nastran_example_gives_the_frequencies_of_the_abaqus_one` holds its eight
frequencies to the Abaqus deck's within 1e-9.

The cards the command reads and the cards it refuses are listed in `crates/fs-cli/CONTRACT.md`,
under `frequency-deck`.

## A rib-stiffened plate that was measured in 1977

`olson-hazell-plate.inp` is the plate Olson and Hazell built and measured (J. Sound Vib. 50
(1977) 43-61): 203 x 203 x 1.37 mm of aluminium, clamped on all four edges, with one rib on one
side through the middle, 6.35 mm thick and 12.7 mm deep. E = 68.7 GPa, ν = 0.3 and
ρ = 2820 kg/m³ are those of Thinh, Binh and Tu (Vietnam J. Mech. 35 (2013), Example 1), and the
plate's thickness is that of Srivastava and others (Shock and Vibration 11 (2004), Table 4). Both
papers list the frequencies Olson and Hazell measured. `plate_decks.py olson-hazell 24 12 1 2`
writes the deck: 648 C3D20 bricks, 24 along the rib, 12 on each side of it and one across it, one
through the plate and two down the rib.

```
frankensim frequency-deck examples/frequency-deck/olson-hazell-plate.inp
```

| mode | this deck (Hz) | measured (Hz) | Olson and Hazell's model (Hz) |
|------|----------------|---------------|-------------------------------|
| 1 | 757.37 | 689 | 718.1 |
| 2 | 801.74 | 725 | 751.4 |
| 3 | 1038.33 | 961 | 997.4 |
| 4 | 1054.32 | 986 | 1007.1 |
| 5 | 1462.98 | 1376 | 1419.8 |

The script also solves the same mesh with numpy and scipy, and the test
`the_rib_stiffened_plate_agrees_with_an_independent_solve` in
`crates/fs-cli/src/static_deck/frequency.rs` holds the command to that solve within 1e-7.
CalculiX 2.24 gives the same six frequencies to the seven digits it prints, once
`EDGES, ENCASTRE` is written `EDGES, 1, 3` (2026-12-31).

The deck stands 6 to 11 % above the measurement. The script measures where some of that comes
from:
- The mesh. One quadratic brick through a plate six times thinner than the brick is wide bends
  too stiffly. On 32 and 48 bricks along the rib the first mode falls to 752.4 and 748.7 Hz, and
  the three meshes extrapolate (at second order) to about 746 Hz, 1.5 % below this deck. A second
  brick through the plate changes it by less than refining along the plate does.
- The models. Olson and Hazell's model and the two later ones that the papers list (720.0 and
  721.8 Hz) carry the rib as a beam on the plate. The converged solid (about 746 Hz) stands 3.4 to
  3.9 % above the three. In the solid, each panel ends at the face of the rib, 98.3 mm from the
  edge, where a beam on the rib's middle line leaves it 101.5 mm wide; that is the likely reason,
  not a measured one.
- The edges. Every model here holds the edges rigidly. Olson and Hazell's own model stands 4.2 %
  above their measurement.

Read as 12.7 mm deep overall, plate included, rather than 12.7 mm below the plate, the rib lowers
the first mode by about 1 % (741.1 Hz on 48 bricks along the rib). The corpus entry
`data/vv-corpus/level-c/olson-hazell-1977/measured-modes.tsv` holds the measurement with an
envelope of 8 %; the converged solid is outside it for the first two modes.

## NAFEMS FV52: the same mesh in two other solvers

`nafems-fv52.inp` is the benchmark FV52 of NAFEMS R0015 (Selected benchmarks for natural frequency
analysis): a plate of 10 x 10 x 1 m, E = 200 GPa, ν = 0.3, ρ = 8000 kg/m³, held along z on the four
edges of its bottom face and nowhere else, as Altair's verification problem OS-V 0455 for OptiStruct
states it. Three rigid motions remain (along x, along y and turning about z), so the deck asks for the
seven modes above 1 Hz, and the command numbers them from four. `plate_decks.py fv52 4 1` writes the
deck: 16 C3D20 bricks, 4 x 4 across the plate and one through it, the mesh OptiStruct's 20-node
bricks are run on there.

| mode | this deck (Hz) | ÷ NAFEMS | OptiStruct, same mesh (÷ NAFEMS) | NAFEMS (Hz) |
|------|----------------|----------|----------------------------------|-------------|
| 4 | 44.796 | 0.9760 | 0.9760 | 45.897 |
| 5, 6 | 110.543 | 1.0101 | 1.0101 | 109.44 |
| 7 | 169.095 | 1.0072 | 1.0072 | 167.89 |
| 8 | 193.925 | 1.0017 | 1.0017 | 193.59 |
| 9, 10 | 206.638 | 1.0022 | 1.0022 | 206.19 |

The test `the_nafems_solid_plate_gives_the_frequencies_of_two_other_solvers` holds the command to the
independent solve of `plate_decks.py` within 1e-7 and to the ratios OptiStruct prints within half a
unit of their last decimal. CalculiX 2.24 runs this deck as it stands and gives 44.79627, 110.5427
twice and 169.0955 Hz, within 2.3e-7 of this command. It reads `7, 1.` as seven modes counted from
the lowest, the three rigid motions included, so it stops at mode 7 (2026-12-31).

Finer meshes do not approach the benchmark's values. The first mode falls to 43.716 Hz on 8 x 8 x 2
bricks and 43.259 Hz on 16 x 16 x 3 (the independent solve). A line of held nodes on a solid holds
it as stiffly as the elements beside it let it, so refining the mesh softens the support. The NAFEMS
values are the closed-form solution that Altair's page divides by. Compare a solid model of FV52 with
another solver on the same mesh, as here, rather than with those values.
