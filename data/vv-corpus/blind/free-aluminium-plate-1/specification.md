# Blind prediction 3: specification

Everything below comes from the source, rewritten in SI units. A number marked
"arithmetic" was worked out by the reader from the source's own values. The source
does not state it.

## Specimen and geometry

- One flat rectangular plate, nominally 0.350 m x 0.400 m x 0.002 m. The source
  gives these as 35 cm x 40 cm x 2 mm.
- Tolerance: the source writes "(± 0.1 mm)" right after the three dimensions. It does
  not say which dimension this applies to. The most natural reading is the thickness:
  0.002 m ± 0.0001 m.
- In the source's own model the axes are x = 0.35 m, y = 0.40 m, z = 0.002 m
  (thickness).
- Holes: two small bores were drilled at one edge of the plate to hold the suspension
  wires. Their diameter, depth and positions are not stated. The source does not say
  whether they pass through the plate face or go into the edge face. The source
  mentions no other feature (no other holes, cut-outs or chamfers).
- Nominal volume: 0.35 x 0.40 x 0.002 = 2.8e-4 m^3 (arithmetic).

## Material

- Named only as "aluminum". No alloy, grade or temper is given.
- Values the source states for its model of the plate (no uncertainty given):
  - Young's modulus E = 70 GPa = 7.0e10 Pa
  - Poisson's ratio nu = 0.3
  - density rho = 2700 kg/m^3
  - The implied shear modulus G = E / (2(1+nu)) = 26.9 GPa (arithmetic).
- Values the source states for its thermoelastic model of the plate (for anyone who
  wants to include thermoelastic coupling): linear expansion coefficient
  23.0e-6 1/K; specific heat at constant pressure 900.0 J/(kg K); thermal
  conductivity 237.0 W/(m K); ambient temperature 295.15 K.
- Measured mass: the source says the plate weighs 190.5 g = 0.1905 kg.
  **This mass does not agree with the other stated values:**
  - the stated density times the nominal volume gives 0.756 kg (arithmetic);
  - the stated mass divided by the nominal volume gives 680 kg/m^3 (arithmetic);
  - the stated mass at the stated density would mean a thickness of 0.504 mm
    (arithmetic).
  The source does not explain the mismatch. Decide for yourself which values to trust,
  and say which you used.

## Boundary conditions and support

- Free-free, as the source intends it. The plate was hung from two thin nylon wires,
  one embedded and bonded in each of the two bores at one edge. The source treats this
  support as free and regards the restoring force of the wires as very small, since the
  wire stiffness is set by the plate's weight.
- The plate's orientation while hanging is not stated beyond its being suspended from
  that edge.
- Surroundings: the plate was in ambient air with no baffle. The source's air model uses
  density 1.3 kg/m^3 and speed of sound 340 m/s.
- The test temperature is not stated separately. The only temperature the source gives
  is the 295.15 K ambient value of its thermal model, listed above.

## Excitation and measurement

- No contact with the plate: it was driven acoustically by a loudspeaker through a
  high-pass filter and an amplifier, and its velocity was measured by a single-point
  laser vibrometer (Polytec). No accelerometer or other mass was attached.
- Signals were generated and processed on a Hewlett-Packard analyser.
- Resonance frequencies were found as spectral peaks under broadband excitation. After
  that, each resonance was driven by a pure sine at its frequency to measure the decay.
  The source repeated the measurement at several points.
- Frequency resolution as stated: 0.125 Hz.
- Mode shapes were found by scanning the laser over the whole plate on a 16 x 16 or
  32 x 32 grid of points.
- Only motion normal to the plate (out-of-plane) was measured.

## Modes reported

- K = 26: the first 26 elastic modes in frequency order. Rigid-body modes are not
  reported.
- Mode families: the source measured out-of-plane (transverse, normal-to-plate) motion
  only. In-plane modes were not measured. If a model puts an in-plane mode among its
  first 26 elastic modes, leave it out of the comparison and compare the out-of-plane
  modes in order.
- The plate is rectangular, not square, so no degenerate pairs are expected from
  symmetry. Each mode counts once.
- The source labels each mode by a pair of nodal-line counts. The labels are kept in
  the sealed file.

## What to predict

The natural frequency in Hz of each of the first 26 elastic (out-of-plane) modes, in
frequency order. Optionally also give each mode's pair of nodal-line counts, the
uncertainty of each prediction, and the inputs used (especially which density or mass
you adopted, and whether you included air loading or thermoelastic coupling).
