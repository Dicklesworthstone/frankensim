# The natural frequencies of a steel cantilever from an Abaqus or Nastran deck

`cantilever.inp` holds the steel bar of [`examples/static-deck`](../static-deck/README.md):
200 mm long, 20 mm square, cut into 240 quadratic tetrahedra (C3D10), and clamped at one end
(`ENCASTRE`). Its one step is a Lanczos `*FREQUENCY` request for the eight lowest modes. The
file is an ordinary Abaqus or CalculiX deck in SI units, so the frequencies are in hertz.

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
