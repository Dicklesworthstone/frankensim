# fs-diaphragm-live

This standalone L6 binding composes the finite-element, contact, gas and
acoustic owners for an impacted diaphragm cell. The browser keeps its
`LiveDrum` interface. Native callers can use the independent surface maps
or supply a cell description to `LiveDiaphragms::from_params`.

## State and inputs

- `fs_plate::PlateMesh` integrates the signed swept volumes and supplies
  nodal areas on counter-clockwise planar triangles. `surface::nodal_areas`
  accepts the browser array layout. The two heads must have identical
  meshes. Point strikes use the disk's barycentric trace of the same stored
  basis that drives the view. `radiation_samples` maps it to signed normal
  velocity and area at each moving node. `BaffledPressure` observes that
  surface at the declared receiver. Both clocks are integer multiples of
  48 kHz. Both receivers preview the same output interval. If one refuses,
  neither commits a pressure history and the voice halts. The mechanical
  steps that supplied the interval have already advanced.
  The audio boundary only scales the two pressures by a declared
  full scale and counts overs. Unequal raw channel lengths return silence
  without advancing time. A nonfinite reciprocal scale refuses the build.
  If either scaled sample exceeds the finite f32 range the physical frame
  has advanced, both audio tails start with silence at that frame, and the
  voice halts until reset. Representable overs remain unclamped.
- `surface::sphere_contact` supplies the impact solver's 256-coordinate
  budget, zero clearance and optional normal loss to `fs_dcontact`.
  `Trace::relative_row` subtracts the two displacement traces even when
  they overlap. `Obstacle::spherical_point` supplies the Hertz potential.
- The reference assembly uses two circular films, their compression-weighted
  uniform gas spring and a free impactor. A piecewise-linear radius profile,
  density, pivot and contact station set inertia. Radius and reduced modulus
  set tip stiffness. A finite positive gap sets free flight. The flat browser
  profile accepts 2 to 32 (station, radius) pairs in metres.
- `fs_modal::small_dense::shared_spring` uses the same signed volume change
  as the force calculation and the gas stiffness in Pa/m³. It reports
  small-signal frequencies only. A nonpositive or unresolved spectrum
  refuses the rebuild before the previous cell is replaced.
- The mechanical owner retains at most 63 film coordinates. Launch and catch
  preserve film states and book input and recovered kinetic energy. The
  `fs_modal::time::ports` displacement projection sets the initial gap
  and reads the same station from every accepted mechanical step. Its
  row spans only the struck film, excluding the striker and second film.
  A mismatched strike row is refused before replacing a pending strike. A contact
  defers a further launch until separation. A refused rebuild keeps the
  previous accepted description, mechanics and receiver history.

## Evidence and limits

G0 and G3 tests cover the virtual-work map, probe inertia, mass scaling,
invalid declarations, signed pressure and deterministic block replay.
The G1 rectangular duct test checks the discrete quadrature for constant
acceleration and equal path lengths. It supplies no error bound for coarse
meshes, high modes, near-field diffraction or real specimens. The lumped
cavity omits internal acoustic modes. The pressure probe applies no radiation
reaction. Default dimensions and loss assumptions are estimates. The
optional native `kernel` graph refuses contact dissipation.
