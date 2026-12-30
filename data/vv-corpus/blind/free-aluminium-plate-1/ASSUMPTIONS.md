# Blind case free-aluminium-plate-1: assumptions and the rule for the intervals

Written on 2026-12-29 at 03:09Z, after reading `specification.md` and before any solve of this plate. "Percent" is percent
of the predicted frequency.

## What is solved

The plate as `specification.md` gives it, with `frankensim frequency-deck`: linear elasticity of a solid of 20-node bricks
(C3D20, stiffness on 3 x 3 x 3 Gauss points, consistent mass), free on every face, in vacuum. The deck asks for the modes
above 1 Hz, so the six rigid motions are passed over and the elastic modes are numbered from 7. The deck files and the
script that writes them are in this folder.

Inputs, all from the specification:

1. Geometry: a flat plate 0.350 x 0.400 x 0.00200 m, uniform. The two suspension bores are left out: their size and place
   are not stated, and two wire holes at one edge are small next to a 0.35 x 0.40 m plate (allowed for below).
2. Material: the source's own model values, isotropic, E = 70 GPa, nu = 0.30, rho = 2700 kg/m3.
3. The stated mass, 190.5 g, is not used. The stated dimensions at 2700 kg/m3 give 0.756 kg. The stated mass would need a
   plate 0.50 mm thick, or a density of 680 kg/m3, which no aluminium has. The thickness is taken as the stated 2 mm,
   because the source states it with a tolerance and uses it in its own model. If the plate was in fact about 0.5 mm
   thick, every prediction is about four times too high; that reading is not inside the intervals.
4. Free-free: the nylon wires and their bonding add neither stiffness nor mass in the solve (allowed for below).
5. No air in the solve (allowed for below). No thermoelastic coupling: it damps the modes and moves their frequencies far
   less than the lines below.
6. Which modes: the first 26 elastic modes in frequency order whose motion is mainly normal to the plate. A mode is "mainly
   normal" when more than half of its kinetic energy is in the motion normal to the plate, read from the mode shapes of the
   independent solve in `case.py` (the same elements, the same mesh). In-plane modes, if any fall among them, are left out,
   as the specification says.
7. Nodal-line pairs, given as an aid only: the sign changes of the normal motion counted along lines parallel to each edge,
   from the same mode shapes. They are not scored.

## Interval, meant to hold the measured value in 95 of 100 cases

Each line is taken as a limit in its own right. Lines that act on both sides are combined as the root of the sum of
squares. One-sided lines are combined the same way with them, on their side only. This is the rule of the second blind
case (`ducted-plate-fin-1`), kept so that the two can be read the same way.

| Cause | Low side | High side |
|---|---|---|
| thickness, +/- 0.1 mm, read as the thickness's tolerance; bending frequencies scale with the thickness | 5.0 % | 5.0 % |
| Young's modulus: no alloy is named; 68 to 72 GPa covers wrought aluminium alloys; f goes as the root of E | 1.44 % | 1.41 % |
| density: 2660 to 2810 kg/m3 covers them; f goes as one over the root of rho | 1.94 % | 0.75 % |
| Poisson's ratio: 0.30 is stated, alloys lie near 0.33; the change of each mode from a second solve at nu = 0.34, on its own side only | per mode | per mode |
| mesh: a conforming mesh is too stiff; twice the gap between the predicting mesh and the independent solve's extrapolation over its mesh ladder, on the low side only | per mode | 0 |
| air: below coincidence (about 6 kHz here) the air on each face adds the mass rho_air / k, k the bending wavenumber of the mode, so f falls by about rho_air / (k rho h); rho_air = 1.3 kg/m3 as the source's air model; on the low side only, once (a finite plate without a baffle carries less of it) | per mode | 0 |
| suspension wires and their bonding: mass and stiffness | 0.2 % | 0.2 % |
| the two bores | 0.2 % | 0.2 % |
| frequency resolution, 0.125 Hz | 0.125 Hz | 0.125 Hz |

## Score

Inside the interval; outside it by less than its half width; or further out, which counts as confidently wrong. All 26 are
published, whatever they show.

## Limits

The predictor is a language model trained on published text and may have seen this paper. It has not seen the source in
this work: the reader handed over `specification.md` and the hashes in `sealed.b3`, and nothing else. Both agents ran on the
same computer, so the separation rests on their logs. The thickness is the largest single line and is a reading of an
unclear sentence in the source (item 3 above names the reading that would put every prediction far outside).
