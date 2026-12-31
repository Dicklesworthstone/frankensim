# Does a real bar ring where the calculation says?

NASA hung five clean bars of the aluminium alloy 2024-T4 on cotton threads,
struck them near the middle and read the frequency of their slowest bending
from a strain gauge. Each bar is 152.4 mm long and 25.4 mm wide. The
three files here are bars of the three thicknesses.

```sh
frankensim part examples/measured-bars/bar-3.14mm.stl --unit mm --material aluminum-2024-t3-sheet-mil-hdbk-5j --hold nothing --frequencies 3
```

| Thickness | Measured (Hz) | Computed (Hz) |
| ---: | ---: | ---: |
| 1.62 mm | 369 | 367 |
| 3.14 mm | 713 and 719 | 711 |
| 4.70 mm | 1063 and 1063 | 1062 |

Nothing was fitted. The report does not state how stiff or how heavy its
alloy is, so the numbers come from the card of the T3 sheet of the same alloy
(72.39 GPa, 2768 kg/m³). Length and width are nominal values; only the
thickness was measured on each bar. The threads and the gauge add a little
mass that the calculation leaves out.

## A sheet clamped all round comes out too high

A free bar is the easy case. A thin aluminium sheet with a rib, clamped along its
four edges and measured in 1977, comes out 6 to 11 % above the measurement in all
five modes, of which the mesh explains about 1.5 % in the first: see the
[ribbed plate](../frequency-deck/README.md#a-rib-stiffened-plate-that-was-measured-in-1977).
A real clamp gives way a little and the calculation's does not. Expect a clamped
sheet to ring lower than the number you get.

## Your own part

Save it as STEP or STL. Say where it is held, such as `--hold z=min` for the
face it stands on, and add a load to see how far it bends:

```sh
frankensim part examples/measured-bars/bar-4.70mm.stl --unit mm --material aluminum-2024-t3-sheet-mil-hdbk-5j --hold x=min --load "20 N along -z on x=max"
```

## Source

W. E. Howell, *An experimental investigation of the damping contribution of an
elastomeric ablator on aluminum beams*,
[NASA TM X-2852](https://ntrs.nasa.gov/citations/19740011085) (1974), a work
of the US government. Table I gives length and width, Table III the thickness
and the frequency of each bar in air.
