# `fs-vkplate` Contract

## Purpose and layer

`fs-vkplate` is a standalone L4 physics and acoustics crate (`[package.metadata.frankensim] layer = "L4"`, own Cargo workspace) providing a time-domain finite-difference solver for struck thin plates, clamped membranes and shallow shells.

It owns:

- Square-grid finite-difference discrete energy operators for clamped membranes (pretension + bending + Berger tension modulation) and free-edged or annular variable-thickness plates and shallow shells (quarter-cell bending energy + von Karman Airy stress function coupling).
- Leapfrog time stepping with either phenomenological two-point `(frequency, T60)` surface loss (`s0 + s1 beta^2`) or source-bound plane-stress Kelvin-Voigt bending viscosity (`fs-material::plane_stress_viscosity::PlaneStressViscosity`), plus optional film generalized-Maxwell, porous pillow, thermoelastic/anelastic shell loss, and spatially graded reference density (`PlateReferenceDensity`).
- Implicit per-sample contact solvers: one-sided power-law normal contacts with Hunt-Crossley loss, coupled multi-contact islands (`contact_island`), joint normal + Coulomb rim friction (`friction_island`, via `fs-contact` and `fs-solver`), and opt-in fixed-preload Hertz-Mindlin tangential shear memory (`mindlin_contact`).
- A slow joint solve can factor up to 128 coupled directions even when many
  open gaps share the island. Only the right preconditioner omits satisfied
  identity rows. Rebuild the selection at each linearization. All gaps still
  respond to the full compliance action and original physical audit. The
  Newton and linear budgets include refinement and matrix probes. G3 checks
  a sliding and sticking carriage with and without 72 extra open gaps.
- Acoustic coupling: lumped adiabatic enclosed air cavities, optional modal cavity couplings, vented ports (`Port`) with nonlinear flow loss and causal baffled-piston radiation, opt-in narrowband reciprocal mutual radiation resistance (`mutual_radiation`), baked modal head/shell radiation (`radiation`, `shell_radiation`), and baffled Rayleigh / closed-body microphone observation (`closed_body`, `port_receiver`).

Dependencies stay strictly Franken-only (`fs-contact`, `fs-la`, `fs-material`, `fs-matdb`, `fs-math`, `fs-qty`, `fs-solver`, `fs-sparse`, `fs-tribo`).

The gas-record adapters in `air_loss` compile the same self-contained
`fs-aeroac/src/cylinder_flow.rs` used for cylinders in other fluids.
The exact axial and transverse laws retain the original public units,
added-mass convention and gas validation. The plate boundary layer
remains a separate surface law.

## Public types and semantics

- `AnnularSupport` integrates a uniform foundation over its nominal area
  and a line bearing's tilt stiffness at its mean radius. Its equal-weight
  footprint selects each sheet's own nodes in local coordinates. To resolve
  four nodes it may widen the outer edge by up to one grid pitch. The
  physical area and tilt stiffness stay fixed. `Link::affine_mount` still
  checks the span of the selected points. G3 compares the elastic work of
  the same off-centre support on two differently sized diaphragms.
- `Instrument::attach_face_contacts` connects matching nodes of two
  unstepped sheets with the same grid pitch, in-plane origin and +z
  displacement convention. Each selected point specifies two thicknesses,
  signed relief, a normal force law per node pair and dry friction. The
  separation of the mid-surfaces minus both half-thicknesses plus relief
  sets the unloaded gap. The same thicknesses set the lever arms for slip.
  The G3 diaphragm-stop test checks equal and opposite impulses and loss of
  contact after increasing clearance. The method makes no interpolation
  claim for offset grids or finite sliding.
- `Instrument::attach_line_contacts(lower, upper, line, patch, ...)` lets two
  sheets meet along a line: a cover on its seat, two lids pressed rim to rim,
  a flange on a pipe's end. The line's places need no node of either grid.
  Height and force go through the plane that fits the nodes around a place
  best, so a load keeps its force and both its moments. Faces that touch at
  shared nodes meet along a line only where the lattice runs through it.
  `add_face_relief` lays a measured unevenness on contacts that exist, and
  `round_the_rim` reads one from heights taken round a circle. G2: a plate
  pressed on a ring bends as a plate on a simple support in the limit of a
  fine grid. The free rim of a sheet is too soft on a coarse one: 13 % too
  much deflection with 11 cells to the radius, 7 % with 15, 1.6 % with 43.
- `Instrument::attach_absorbing_face(air, face, face_sq)` lets a face take
  energy from the standing waves of an enclosed gas (`absorbing_face`). The
  face is a porous layer on a rigid back (`Layer`, from its measured card
  `fs_material::porous::PorousCard`: the lining of a hood, a carpet, foam in
  an ear muff) or a hard wall known by the share of a diffuse field it keeps
  in a reverberation room (`MeasuredWall`: plaster in a stairwell, planks, a
  tiled duct). The loss is the real part of the admittance at each wave's own
  frequency. Where the gas already loses its viscous and thermal skins, their
  diffuse share is taken out of the measured one. It is solved with the
  pressure at the middle of the step, takes energy only and puts no limit on
  the step. `absorbed_by_faces_j()` is its ledger. G2: the ring-down of a
  closed tube with the layer at one end and of a duct with four hard walls,
  each against its exact dispersion relation; the waves of a round room
  against Sabine's rate.
- `KitMaterials::heads_lose([struck, other])` gives a whole sheet, coat and
  all, one loss tangent in bending in place of its bare film's curve.
- `DrumSpec::strand_pulls` (`strand-pulls F1,...,F20` in a piece's settings):
  strands stretched between two common plates each pull with their own share
  of the mean, and press on the sheet in the same proportion. Strands on one
  row of the grid still share one motion, under the sum of their pulls. G0:
  every row's pull and load against the strands counted by hand; shares of
  one change no bit. Shares whose mean is not one are refused.
- `kit_cards::Setup::read(name, value)` is the one reader of a piece's
  settings in words. The offline score (`set PIECE NAME VALUE`) and the
  playable engine (`KitPiece.fromSettings`) both call it, so one file
  describes both. `assemble` refuses a drum's setting on a cymbal and rim
  places on a piece with one rim, where they would do nothing. A head of
  another solid keeps that solid's loss, and a note says that `head-loss`
  then has no effect.
- `Instrument::attach_projected_face_contacts` accepts parallel sheets of
  different pitches or xy origins. The upper nodes sample the interface.
  Each selected node needs a lower trace supported by all corners with
  nonzero weight. The same weights read the lower height, displacement
  and nodal rotations and return forces and moments. G3 checks an offset
  valve seat for the load location, rotation work and opposite impulses.
  The caller supplies each sample's area-integrated force law. This
  small-motion description uses fixed projections throughout the step.
- `Instrument::add_face_relief(lower, upper, relief)` adds clearance [m] to the
  contacts already set between two faces, as a function of the upper face's own
  x and y, and returns how many contacts there are. `round_the_rim` makes that
  relief from heights read at equal steps round a circle. It refuses a model
  that has stepped, relief that is not finite and a pair without contacts.
- `Instrument::set_hertz_retardation` assigns a common retardation time
  in seconds to selected elastic Hertz contacts before stepping. It
  replaces their Hunt-Crossley loss and retains each site's own stiffness,
  gap and force projection. Zero seconds selects elastic response. G0
  checks that a missing or incompatible stop leaves the entire selection
  unchanged. The wire assembly obtains its half-cycle loss reference from
  the shared `hertz::sphere` law.
- `live::ForceActuator` drives distinct nodes on one or more bodies.
  The same signed ratios distribute force and read displacement. Scheduling
  uses the assembly clock and validates every ramp before changing any of
  the nodal programs. G1 checks the work and impulse of a reversing actuator
  on two free masses. The commanded force is an external input. There is no
  actuator dynamics or efficiency model. Keep the handle with its assembly.
- `live::Live::from_assembly` binds an unstepped structure with one receiver to a surface index, a free point probe, an inactive or newly declared power contact and an optional signed force at an independent node. The solver clock must be an integer multiple of 48 kHz up to 32×. It admits up to 8.5 s of preload and a stability ratio below 0.95. `schedule_force` starts from the current signed force. Nonpositive or nonfinite strike speeds leave the state unchanged. The G3 inspection-cover case checks reversed actuation pressure, arbitrary body ordering, quiescence and an independently launched probe.
- The Bessel basis in `fs-math/src/special/disk_modes.rs` is shared by the plate loading and both BEM table producers. Its finite-order Miller recurrence is scoped to the tabulated disk modes. The circular waveguide test checks two cutoff roots and angular parity.
- `live::Live::launch_probe` accepts a normal traction patch by node and weight. The weights are nonnegative and sum to one. They serve as both a displacement trace and its work-conjugate force map. The interactive `strike` wrapper applies its own pointer bounds before using this same connection.
- `read_pressure` continues native assemblies through silent free flight. Browser presets opt into suspension after sustained quiet to conserve their worklet budget.
- `pressure_basis::PressureBasis` accepts nonuniform pressure modes in
  rad/s, their volume mean squares and boundary integrals in m². One
  projection maps outward displacements to volume and pressure back to
  nodal force. Modes can share a boundary shape with different signed
  multipliers per surface. A vent needs a signed aperture mean for each
  mode. Optional wall integrals use the same energy normalization. The
  projection and the stability calculation's Gram matrices each have a
  16,777,216 coefficient budget. G1/G3 check the two piston reactions
  and air motion of a rectangular chamber under a change of mode scale.
  G0 checks that failed preparation preserves vent inertia. The caller
  supplies orthogonal eigenfunctions, wall geometry and truncation and
  checks coupled stability before stepping.
- `cylinder::Cylinder` computes the rigid-wall pressure basis, the Pierce viscous and thermal wall integrals and the area-mean pressure on a circular vent. `attach` takes the index of a lumped cavity, derives axial phase from each moving end surface and replaces the vent's inner end correction exactly once. Dimensions are metres. The frequency cutoff is in Hz and below the time step's Nyquist limit. Preparation admits at most 65,536 modes, radial argument 128 and 16,777,216 projection coefficients. The G1 calibration-tube case checks the first two axial frequencies, pressure parity and reaction on one moving end. These are reduced linear acoustics with rigid isothermal wall layers and staircase area quadrature.
- `revolved_air::RevolvedWall` gives the standing pressure waves inside a
  rigid wall of revolution that may taper or curve, from its stations
  `(z, R)` in metres; the far end is a plate, an opening or the wall's own
  pole. `attach` couples them to a flat surface at `z = 0` as
  `cylinder::Cylinder` does for a straight wall. Frequencies come from above.
  More than 1,200 unknowns for one angular order are refused. G1 checks a
  straight wall against the closed form, a bowl against the even waves of a
  sphere and an open flask against the resonance of its neck.
- `vessel::Vessel` assembles one tensioned film that closes a gas-filled
  vessel whose far end is a rigid wall or open air. It adds no law of its
  own: the film is a clamped `Body`, the gas a `Cavity` with the modes of
  `cylinder::Cylinder` or, for a described wall, of
  `revolved_air::RevolvedWall`, an open end a `Port` over the whole section, and the
  outside gas loads the film through the shipped radiation table, that of an
  infinite wall or, with `free_standing`, that of a closed cylinder in free
  gas. The film is body 0, outward normal +z, at z = 0. `vessel::Rig` reads the same vessel
  with one striking probe, an optional sprung pad and one to eight receivers
  from a `frankensim.struck-vessel.v1` description; a missing or repeated
  row is an error, and nothing is defaulted but two rows: without
  `vessel.stands` (`free` or `in-wall`) the vessel is set in a wall, and
  without `numerics.dent` (`face` or `grid`) the film gives under the probe
  what its grid gives. Lengths are metres, tension N/m. The clock is the
  slowest of `kit::clock_ladder` that the film holds alone and the film and
  its gas hold together (coupled ratio below 0.95): a column too stiff for
  the film's own clock is attached afresh on the next faster one, and a
  vessel that no clock of the ladder holds is refused. G0 checks that a film
  over an open duct gets that faster clock on a grid that needs it, and never
  a slower one than the film alone.
  G1 checks a sealed gauge diaphragm on its gas spring and a film over an
  open pipe at its quarter wave; G0 checks the static balance of a pressed pad.
- `Instrument::attach_paired_radiation(surface, vent, separation)` lets a
  moving surface and a cavity's vent radiate into one free field as two
  compact sources a stated distance [m] apart. It becomes the only owner of
  both openings' net-volume radiation and takes over the part of their
  exterior inertance that it carries. It refuses a started instrument, a
  second owner of the same radiation, and openings closer than their own size
  or too far apart for one compact pair. `paired_radiated_j` returns the
  energy sent to the far field. G2 compares the power of prescribed flows
  with the exact pair; G0 balances the energy of a vented loudspeaker.
- `Body::extend_shell_radiation(gas, dipole_radius, loaded_hz)`, once and
  after `attach_shell_radiation` with the same limit, gives every rest mode
  past that limit the loss of its own sound too: a window pane or a panel
  above its coincidence, a saw blade, a cymbal. On a square grid short
  bending waves run too slowly, and most of them slower than sound, so at the
  grid's frequencies they would keep their energy. Each mode therefore takes
  the resistance of its shape at the frequency the sheet itself gives waves
  of that length; where half a sound wave is shorter than one spacing, the
  endless sheet's `2 rho c / (m sqrt(1 - fc / f))`. It takes energy only, is
  part of `shape_damping_dissipated_j()`, and leaves the grid's frequencies
  alone. The products over all modes are folded into a quarter of the grid.
  `air-loss all` of a kit description asks for it on a cymbal. G2: an
  aluminium panel above its coincidence against the endless one.
- `Body::match_sheet_wave_speed(rigidity)` lets the short bending waves of a
  sheet on a coarse square grid run at the sheet's own speed. It adds the
  energy `D/2 h^2 / 6` times the squared changes of `w_xx` and `w_yy` between
  neighbouring nodes, which is the leading error of the squared second
  differences, so the speed's error falls with the fourth power of the pitch
  instead of the second: at six nodes to a wavelength 1.5 % instead of 9 %. It
  is never negative; rigid motion and uniform bending store what they stored;
  an edge keeps its conditions. The grid's fastest motion turns up to 1.29
  times as fast, which the clock must follow. It comes right after the sheet
  is built and is refused once a law was made from its bending. A window
  pane, a door panel, a saw blade, a cymbal (`wave-speed sheet` of a kit
  description). G1: plane waves on window glass against Kirchhoff's sheet.
- `Body::slow_shapes_past(limit_hz, ring_to_hz)` lets a body be stepped at a
  clock that only a few of its shapes are too fast for: the boss on a machine
  cover, a hub on a thin disc, the bell of a cymbal (`clock-held` of a kit
  description). Each of those shapes is given inertia of its own until it
  turns at the limit. The shapes are orthogonal through the mass, so all others
  keep frequency, loss and form, rigid motion included, and the answer to a
  steady force is unchanged. Shapes from above `ring_to_hz` are damped
  critically and follow their force; those between the bounds ring at the
  limit and fall as fast as before. More than one shape in sixteen is refused.
  Inertia and resistance are taken implicitly; the energy they take is in
  `head_radiated_j()`, though none of it is sound. G1: a steel cover with a
  boss, every checked shape against the leapfrog's exact motion, and a push on
  the boss against a clock eight times as fine.
- `Instrument::lose_by_an_angle(links, LossAngle)` makes a mount lose the same
  share of its work in every cycle whatever the frequency: felt under a
  machine, a rubber bushing, cork under a floor, the felts of a hi-hat
  (`felts` of a kit description). The law is a power of the frequency, held
  as a ladder of springs in series with dashpots, two rungs to a decade;
  nothing in it is fitted, and the call returns the ladder's largest distance
  from the power law inside the stated band. The links keep their signed
  terms as one form. G1: the ring-down of a machine on its mounts against the
  law's own complex root.
- `end_shadow::FreeCylinder::paths(place, speed, rate)` tells how a place
  hears the two flat ends of a rigid cylinder that stands free, from what a
  receiver would hear if each end lay in an infinite wall: for each end the
  place to listen at (its mirror image in the plane of an end that faces
  away) and an impulse response of 136 samples, 8 of them lead. The
  responses come from `data/end-shadow-closed-cylinders.tsv`, the surface
  equation of the closed cylinder solved for all sizes, 0.6 to 2.1 radii
  deep and up to `k a` = 30; above that the wave from the rim goes on with
  its phase and falls as one over the root of `k a`. Another depth and a
  place within two radii of an end are refused. `Live::heard_round(body)`
  puts it between a cold piece and its one listener, floor included;
  `Vessel::outside()` is a vessel's own body, and a kit's playable drums use
  their shells. G0: long waves pass every side at half the wall's pressure,
  short ones keep to the side an end faces. G1: two covers that move alike
  carry the added mass of a cylinder moving along its axis.
- `Instrument::attach_opening_waves(air, mouth, grips)` lets the gas sway
  sideways through an opening as wide as its vessel. A wave of the enclosed
  gas that moves no net volume does not feel a vent, and without this block
  it rings as if the opening were shut. The opening moves in its own duct
  shapes; each is a displacement [m] with the mass of the waves that are not
  kept, driven by the kept ones and loaded by the outside gas with a passive
  circuit whose four numbers come from a boundary-element solve of a can open
  at one end (`opening_waves::LOADS`, shapes that cut on below
  `omega a / c` = 10; others are refused). `Cylinder::attach` and
  `RevolvedWall::attach` use it for every vent as wide as its tube, so a
  `Vessel` with an open end has it. Receivers beyond the opening hear it.
  `opening_radiated_j` and `opening_stored_j` are its shares of the energy
  balance. G2 compares a knocked inlet duct, 0.6 m wide, with the closed form
  below and above its cut-on, and the far field with the exact integral; G0
  closes the energy balance to rounding.
- `Body::attach_edge_loss(radius, compliance)` lets the edge of a round,
  clamped, stretched film keep part of the film's pull: `compliance` is the
  loss part of the edge's yielding per metre [m^2/N]. By Rellich's identity
  every shape then has the damping ratio `compliance * tension / radius`, so
  the law is stepped as a generalized-Maxwell film on the tension operator
  (`film`), flat from 20 Hz to 20 kHz. It adds to the film's own loss;
  `edge_heat_j` is its share of the energy balance. A shell, a slack film, a
  second edge and a loss factor of 0.1 or more are refused. G1 compares the
  identity with quadrature of the shapes and the decay of a stretched window
  with the law; G0 closes the energy, also under Berger stretching.
  `kit_cards::HOOP_LOSS_COMPLIANCE`, 2e-8 m^2/N, is the value every kit drum
  uses. It is fitted to the decay of recorded drums; its comment names them.
- `materials::ThinSolid` (Young's modulus, Poisson's ratio, density, one loss
  tangent for all frequencies) draws every thin part of a piece from another
  solid at the same thickness and the same pull:
  `KitMaterials::all_thin_parts_of` for sheets bound to cards and their coiled
  wires, `kit_cards::Setup::solid` for any piece of the kit. The striker stays
  the card's. A sheet carries the loss through its bending law; a plate that
  states its decay at two frequencies takes the solid's decay there, so
  between and beyond them its loss is not flat. No yield, no creep, no change
  of thickness. G1 draws a coil from its own steel's numbers and gets it back.
- `coil::CoilWire::stretch_n` is what an open coil answers to being pulled longer
  (each turn twists and bends; G1 against the textbook's close-wound spring), and
  a chain between two fixed ends takes it as the pull it gains when it bows
  (Kirchhoff and Carrier). G1 throws a stay cable out of its line until its pull
  more than doubles and finds the period of its elliptic integral, energy kept to
  1e-9. `kit_cards::Setup::strand_tension_n` sets what a strainer pulls each
  strand with; `strands_slack` keeps that pull constant for a comparison. Not in
  it: the wire's stretch along itself, the give of what holds the ends.
- `carried_frame::StiffFrame` with `Instrument::carry(frame, held)` sets free the
  stiff frame that sheets and strings are held by (a sieve in its shaker, a
  trampoline on a lorry, a window in a door): three motions, one along its axis
  and two tilts, on a sprung and damped support. A carried body's `w` is then its
  place relative to the frame, so its own laws do not change; the whole is one
  symmetric mass matrix, stepped without another solve. `push_frame` gives a
  contact's force to the frame as well. Both ways of radiating a net volume and
  every microphone hear the sum of the two motions, and a modal air load (its
  mass and its resistance) acts on that sum, whichever of the two was attached
  first. The whole step bound, gas and links included, rises by the
  bodies' share of the frame's mass, and its support's own spring and dashpot
  count in it. Not in it: the frame's own ringing, its
  slide and spin, gravity. What strikes meets it as if it stood still during the
  step, and a loss per mass reaches it half a step late. Refused: a started
  instrument, a body carried twice, point bodies, closed-body, mutual or paired
  radiation (before it is set free or after), an exported stepper. G1
  finds the root `-(M/m) z J0(z) = 2 J1(z)` of a sheet on a floating ring and a
  damped swing on supports; G0 keeps momentum and spin, with a lossy sheet to
  half a step of its loss, and with air outside
  finds what the pair loses in momentum and in energy in what the air took.
- `Body::attach_uneven_stretch(radius, first_rad, pulls)` gives a flat round
  sheet the membrane stress of equally spaced rim pulls of unequal strength (a
  bolted foil, a tent, a screen, a head on its lugs). The mean stays the
  tension already set; the differences add one symmetric matrix of springs, so
  energy is kept and the step bound includes it. It is steady, linear in the
  pulls, and refuses fewer than two, a pull that is not positive, a sheet
  that is not flat or that would go slack. The exported stepper refuses it.
- `Body::attach_held_stretch(extension_n_per_m, poisson)` lets a flat sheet
  whose rim cannot come in (a trampoline, cling film under a finger, a tent
  roof in hail, a burst disc, a head) stretch where it slopes: the Föppl
  energy with the displacement in the plane eliminated, found at every step
  through its stress function (`held_stretch`). It takes the place of the
  sheet's mean law (`Nonlinear::Berger`), which stretches all of it alike.
  The force is the exact derivative of the energy, so the solve keeps its
  energy balance; a uniform pull gives the matrix of the tension exactly.
  G1 finds the closed-form energy of a film blown into a shallow bowl. It
  refuses a shell, a free edge, a hole, a sheet that has moved and a second
  call; the exported stepper refuses it. A description asks for it with
  `film.stretch local`, a kit drum with `Setup::heads_stretch_locally`; the
  mean law stays the default.
- `live::Striker` is one thing that can land on a playing surface: mass, contact
  law, the soft matter it may bring and its face. `Live::add_striker` numbers
  another one beside the piece's own and `Live::strike_by` lands it;
  `Striker::from_numbers` reads it from five, eight, nine or ten numbers.
- `blunt_entry::BluntEntry` is the load of a round body landing side on on
  matter that has to get out of its way: Campbell and Weynberg's (1980)
  coefficient of `rho R L v^2` over depth, given to the moving mass as
  momentum. It sits on a `Contact` beside the elastic law (`Contact::entry`),
  acts only on the way in, and its work never returns. `BluntEntry::pitched`
  brings the same body down with its axis at an angle [rad], one end first:
  each slice carries the load of its own depth (strip theory), so the load
  starts at zero and peaks when the far end is wet. G1 compares it with the
  sum over a thousand level slices and a dropped float with `m dv = -v dM`.
  `BluntEntry::curved` gives the underside a curve along its length too: it
  touches at a point and wets both ways, the load growing as the root of the
  depth. G1 compares it with the sum over slices, a dropped float, the wetted
  length at first touch and the straight limit.
  No flow along the axis and no turning moment.
- `passing_wave::PlaneWave` is a pressure known over time at one point that
  travels on over a surface as a plane wave;
  `Instrument::attach_passing_wave` pushes each node by `p h^2` at its own
  delay. One way: nothing returns to the source.
- `swung_rod::Rod::free` gives a slender elastic rod of varying radius its
  free shapes up to a stated frequency, as a `Body` with one degree of
  freedom for each. `FreeRod::at` lets any contact of this crate act at a
  station. `Instrument::swing` lets it turn about a pivot and meet several
  things in one blow, each at its own gap; its contacts stay out until then,
  and nothing holds it in flight. A rod is let go once in a step: a second swing
  before the step that begins the first is refused. The exported stepper refuses
  a launch that is still pending. G1 checks a uniform bar's lines and weight; G0 checks
  that a door stopped at two thirds of its width spares its hinge, that one
  stopped at its edge kicks it by the opposite of its speed, and the energy
  of a bar that falls on two stops.
- `radiation::RadiationTable` holds one of two surroundings (`Surround`): the
  disk in an infinite rigid baffle, or closing one end of a rigid cylinder in
  free gas, of the depth the table names. Every head states in its receipt
  which one loads it. `RadiationTable::around(free_standing)` reads the
  shipped table of either.
- `radiation::wall_resistance` is the radiation resistance of one shape of a
  clamped film in a wall for waves on the film slower than sound, in closed
  form; it takes the place of the table for shapes beyond it. When a head's
  own losses are modelled, every shape its grid carries on six nodes per wave
  is loaded, and shapes on four to six nodes that lose at least 1 dB/s by
  radiation alone are loaded with that resistance and no air mass. G1 checks
  it against the diagonal of the baked table and its two low-frequency limits.
- `Live::giving_under_patch` makes every stroke sink into a stretched sheet as
  its own small round face would where the grid cannot hold that dent
  (`unresolved_dimple`): the missing give stands in series with the contact,
  and the load lies on nine nodes by the grid's quadratic spline
  (`Body::spline_footprint`). Strikers added later sink by their own faces. G1
  checks the give of a point-loaded roof on three grids, and that a bead on a
  burst disc passes on the same impulse on, between and beside the nodes.
- `short_waves` lets a plate answer a landing with waves its own grid cannot
  carry: the flat modes of a finer grid of the same plate, up to a stated
  frequency. `Body::long_waves_at(patch)` is the part of a patch's load that
  stays on the coarse grid, with the share of the fine modes taken out, so that
  no motion is pushed twice. A mode is heard at a microphone through one gain
  at its own frequency; while a contact pushes on it, the acceleration of the
  push is heard through every node's own delay instead. G1 compares a ball on a
  steel cover with the same cover solved on the fine grid: five bands from
  200 Hz to 15 kHz agree within 1.5 dB, in the first 5 ms and after them.
- `suspended::Carry` writes down everything a solve remembers and hands it back
  to the same assembly in another process, bit for bit: the continued solve
  makes the steps the unbroken one would have made. One walk writes and reads.
  It refuses another assembly or clock, bytes that end early or too late, and
  histories it does not hold (a closed body's observer, retained tangential
  contact, mutual resistance of several bodies, a passing wave). It cannot
  notice another description with the same names and counts.
- `live::gas_record` reads the gas of a described vessel from one record,
  `T_K P_Pa RH` or a mixture of species, and refuses trailing fields.
- `plane(point, towards_air)` is a rigid plane in any orientation for the
  image receivers, beside `floor_y` and `floor_z`.
- `Live` carries one to `live::MAX_RECEIVERS` (48) pressure receivers of one
  solve. The first is rendered; `other_pressures` reads the others at the
  last frame. They never wake the solve or keep it awake.
- `ContactSolveControls::at_accuracy(relative)` keeps the work limits of the
  joint contact solve and moves its three tolerances together. The default is
  ten digits. `contact-accuracy` of a kit description asks for another, from
  1e-10 to 1e-3: a live engine then takes fewer Newton steps. Contacts that
  open and close many times magnify small differences, so two accuracies agree
  force by force in one step and drift apart in a long chatter.
- Before its first joint step the contact solve lets the contacts settle one
  after another, each against the others' forces as they stand, twice through,
  to three digits. This moves only where Newton starts: which step it accepts,
  and to how many digits, is decided as before. A stiff law with a power above
  one takes off only a fixed share of the overlap per Newton step, so contacts
  that begin at their free overlap need many joint steps, and settling each by
  itself costs a few evaluations of its law. It is done where the response
  gives single rows of the compliance (the direct condensed one); a response
  known only by its products starts from the previous forces' pose, as it did.
  The answer agrees with the former start's to the solve's tolerance, not bit
  for bit.
- `Instrument::contact_sweeps` (`ContactSweeps { most, tolerance }`, off
  unless set) solves contacts and their Coulomb friction one after another in
  sweeps, in place of the joint Newton solve. The pose always obeys the forces
  applied, so momentum is exact; the tolerance says how well each force meets
  its own law. Forces that did not settle within `most` sweeps are used as they
  stand, and the step's reports then carry a residual above one. No sweep or no
  positive tolerance is refused. It is not used beside Mindlin contacts, nor in a
  step in which a contact presses or rubs a body whose nodes answer together (an
  air load): the joint solve takes that step. Slip is read a little behind the
  centred step, so in the step in which a surface turns round friction can give
  a little energy back; `friction_work_j` shows it with its sign. G1
  slides a crate to the distance its speed allows; G3 compares two lids pressed
  rim on rim with the joint solve.
- Five private modules carry sums the solver already had in another order:
  `mirror_fold` and `mirror_solve` (a grid that is its own mirror image in x
  and y, in quarters), `strain_grid` (the stretch of a bent sheet as passes
  over the grid), `uneven_flux` (a loss that varies over the sheet) and
  `delayed_sums` (arrivals sorted by delay; neighbours that arrive together
  with one weight each are one dot product). Each has a test against the plain
  form and refuses a grid, a matrix or a sheet without the symmetry it needs.
- `examples/strike_score.rs` plays one structure of a
  `frankensim.strike-score.v1` file through one continuous solve and writes
  the pressure at its receivers. With `--from`, `--until` and `--keep` one
  score is solved in stretches, one after the other.
- Core solver (`src/lib.rs`): `Body`, `Instrument`, `PlateSpec`, `Mic`, `standard_gas()`, stability admission (`stability()`), stepping (`step`, `try_step`), and discrete energy / dissipation accounts (`discrete_energy`, `dissipated_j`, etc.).
- Kit presets and sourced assemblies (`src/kit.rs`, `src/kit_card.rs`): drum and cymbal builders, printed-weight shell scaling, cavity-mode and causal-vent attachments (`attach_cavity_modes`, `attach_baffled_vent_radiation`, `attach_shell_radiation`). All hardcoded drum, cymbal, snare-wire, alloy, striker/rim interface, and Skrodzka (2006) Table 1 preset tables are loaded bit-for-bit via `OnceLock` / `LazyLock` from `data/instruments/descriptions/kit/salamander-kit.preset.tsv` (`frankensim.instrument-preset.v1`) with per-row canonical provenance classes (`tests/preset_cards.rs`).
- Source-bound material and striker definitions (`src/materials.rs`, `src/reference_inertia.rs`): `PlateReferenceDensity` (`Volumetric` and `Areal`), re-exported `GasState` and `PlaneStressViscosity`.
- Contact and friction API (`src/contact_island.rs`, `src/friction_island.rs`, `src/mindlin_contact.rs`, `src/hertz.rs`, `src/coil.rs`, `src/shaft.rs`): `ContactSolveControls`, `ContactRefusalSite`, `ContactSolveError`, `ContactSolveReport`, `FrictionSolveControls`, `FrictionSolveError`, `FrictionSolveReport`, `MindlinContact`, `MindlinContactReport`.
- Acoustic, loss and observation modules (`src/port.rs`, `src/radiation.rs`, `src/mutual_radiation.rs`, `src/closed_body.rs`, `src/air_loss.rs`, `src/film.rs`, `src/pillow.rs`, `src/shell_loss.rs`, `src/annular_membrane.rs`): `Port`, `MembraneTerm`, `mutual_radiation::ResistanceSample`.

## Invariants

- `Body::perforated_plate` removes nodal mass, membrane links and bending stencils at each free circular opening. The outer edge keeps its prescribed condition. The exact remaining area enters the mean-stretch law, while sampled rim geometry has O(grid) error. G0 checks local force and mass, and G1 compares a clamped membrane with a free central aperture against the radial static solution. Extra openings refuse von Karman stress. A vented drum uses the same opening for the air plug and resonant film. Exterior loading retains a full-disc approximation. No claim covers rim reinforcement or resolved through-flow.
- Discrete spatial operators derive from discrete quadratic and quartic energies so linear stiffness operators are symmetric and nonlinear von Karman forces equal the exact gradient of the discrete potential.
- Physical inventory admission (`Body::plate`, `Body::plate_with_reference_density`) requires positive finite thickness, density, and representable positive nodal mass; no silent mass floor is applied.
- Rest-state explicit stability admission (`stability()`) applies the actual assembled stiffness and damping operators in the retained mass metric; unrepresentable operator images return an infinite refusal-sized rate after restoring state.
- `Instrument::select_substeps` queries an ordered set of clock subdivisions
  without changing state. It computes structural stiffness once, evaluates
  gas, viscosity and links at each candidate rate, and checks source bandwidth
  through the selected Nyquist frequency. G0 and G3 cover material refusal and
  equivalent output rates. The estimate excludes contact and large deflections.
- Contact and friction publication is gated by residual, Coulomb capacity, slip/traction alignment, and signed work checks before publishing forces, crush memory, or displacement corrections; `try_step` exposes bounded refusal.
- Contacts on bodies whose nodes answer each other only through a few shared
  shapes (an enclosed volume, carried fluid, a mean stretch) take a direct
  Newton step (`contact_condensed`). It is the same compliance operator, with
  nothing dropped, and the accepted forces pass the same audit at the full
  bodies. Forces agree with the iterated solve to its tolerance, not bit for
  bit. The shapes are read in the basis in which their own coupling is the
  identity (`Prepared::white`, made once per clock beside the factor), so a
  contact costs products and no triangular solve, and a step solves the
  smaller of two systems: one unknown for each contact that presses, or one
  for each shape. Both give the same step to rounding. The oracles are a full
  solve through the factor and the bodies' own inverse, contact by contact.
  The force audit of a Newton step runs where it can decide something: when
  the displacement residual is met, on the last step allowed, and when the
  line search finds no better point.
- Contacts that are all open at both ends of a step ask their bodies for
  nothing: only their approaches are worked out, and `compliance_applications`
  is zero for that step. The motion is the same bit for bit. A step with a
  closed contact, or a reduced Newton budget, takes the checked solve.
- Paired radiation is passive: both loads have a positive real part at every
  frequency, and `Instrument::stability` counts their stiffness.
- Causal vent radiation, narrowband mutual radiation, and Mindlin shear histories allocate no heap memory during steady stepping after preparation and account nonnegative physical dissipation separately from backward-velocity numerical storage corrections (`-dt/4 * v_half^T C v_half`).
- External/GPU image exports explicitly refuse features not yet supported by external steppers (nonzero friction, Mindlin attachments, mutual or paired radiation, causal/nonlinear vent radiation, shell radiation).

## Error model

- Offline kit scores require a finite positive duration, strictly increasing stroke times in [0, duration) and finite positive speeds. The G0 `score_tests` cover rejection of the entire malformed score and checks for nonempty, equal-length, float32-representable pressure channels before WAV output.
- Construction, attachment, and parameter admission return typed `Result<_, ...>` errors refusing non-finite, non-positive, non-reciprocal, or out-of-budget inputs (e.g. non-PSD mutual resistance, ports > 128, aperture paths > 4096 coefficients or > 1,048,576 delay samples, overlapping radiation loads).
- Per-sample contact and joint friction solves return typed `ContactSolveError` / `FrictionSolveError` via `try_step`, naming the refusal site (`ContactRefusalSite`). An island whose line search can no longer improve is handed back if every residual is within its tolerance, or within four units in the last place of the largest displacement the coupled solve carries; the audit at the full bodies then allows a contact's force the rounding of its own pose times its stiffness and nothing more, and refuses the rest. Because earlier prediction stages inside a sample can advance other histories, a failed `try_step` requires restoring from a pre-step clone or rebuilding.

## Determinism class

- Deterministic sequential floating-point execution on a single host ISA using `BTreeMap` and fixed index ordering (no hash-order dependence, no internal PRNG state in core stepping).
- The reordered sums (`mirror_fold`, `mirror_solve`, `strain_grid`,
  `uneven_flux`, `delayed_sums`) are as repeatable as the plain ones but
  differ from them in the last bits, so renders are compared only between
  runs of the same binary.
- A shape damping folded into a quarter of the grid projects each motion once
  and keeps the result for the step after. The forces are the same bits; the
  account of what was lost, and through it the stored nonlinear energy, moves
  at rounding level.
- Cross-ISA bit identity is not claimed; floating-point rounding order follows the native CPU implementation.

## Cancellation behavior

- Core per-sample `step` / `try_step` loops run synchronously inside the caller's audio-rate loop without an internal `Cx` parameter; callers bound runtime via sample budgets and poll cancellation between sample blocks.
- Preparation and iterative inner solves enforce explicit iteration and coefficient budgets (`ContactSolveControls`, `FrictionSolveControls`, aperture quadrature caps).

## Unsafe boundary

- `#![forbid(unsafe_code)]` is enforced at the crate manifest level (`[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`). Zero `unsafe` blocks exist in `fs-vkplate`.

## Feature flags

- No optional Cargo feature flags are defined in `crates/fs-vkplate/Cargo.toml`; all modules compile in the default configuration.

## Conformance tests

Unit and verification test modules under `crates/fs-vkplate/src/`:

- `tests.rs` and `bending_quadrature_tests.rs`: discrete operator symmetry, energy conservation, free-edge natural boundaries, and von Karman energy gradient checks.
- `reference_inertia/tests.rs`: scalar vs field equivalence, single callback sampling, subfloor masses, clock scaling across density contrasts, and invalid inventory refusals.
- `contact_island_tests.rs`, `friction_contact_tests.rs`, `friction_joint_tests.rs`, `mindlin_contact_tests.rs`: coupled contact islands, normal/Coulomb joint solves, rounded-pose retry and refusal sites, and Hertz-Mindlin unloading/dissipation balances.
- `radiation_tests.rs`, `shell_radiation_tests.rs`, `closed_body_tests.rs`, `closed_body_alignment_tests.rs`, `microphone_delay_tests.rs`, `microphone_directional_tests.rs`: baffled Rayleigh integrals, cross-mode radiation clusters, closed-body alignment, and fractional-delay/aperture impulse responses.
- `air_loss_tests.rs`, `film_tests.rs`, `flux_tests.rs`, `material_tests.rs`, `material_gas_tests.rs`, `membrane_compliance_tests.rs`, `shape_damping_tests.rs`: material-bound viscosity, film Maxwell loss, gas-state laws, and energy/dissipation accounting.
- `contact_sweeps.rs`, `mirror_fold.rs`, `mirror_solve.rs`, `strain_grid.rs`, `uneven_flux.rs`, `delayed_sums.rs` (test modules inside each): a crate that slides to rest, a floor on elastic ground, a roof pushed into a saddle, a graded wall that passes the same heat through every layer, a line of buoys heard at its steering angle, and refusals of what lacks the symmetry.
- `data/head-radiation-closed-cylinder-1.2.tsv` is made by `crates/fs-bem/examples/revolved_head_radiation.rs`; its header states the reciprocity and power balances and the change between two outlines.
- `end_shadow_tests.rs`: a loudspeaker's housing heard from every side, the
  added mass of a cylinder in potential flow, the sum against its plain
  convolution. `data/end-shadow-closed-cylinders.tsv` is made by
  `crates/fs-bem/examples/revolved_end_shadow.rs`; its rows state the change
  between two outlines and the largest error between the table's own values.
- `shell_radiation_tests.rs`, for the waves past the limit: a panel too coarse for its coincidence against the endless panel's loss, the folded sums against the plain ones with the energy account of a disc left to itself, and a cymbal on its felt.
- `absorbing_face.rs`, `face_contact.rs` (test modules inside each): a closed tube with a porous layer at one end and a duct with four hard walls against their exact dispersion relations, the waves of a round room against Sabine's rate, and a plate pressed on a ring against one on a simple support.
- `slowed_shapes.rs` (test module inside): a machine cover with a boss against the exact motion of the leapfrog's lone shape, against a finer clock and against its own losses before, the energy account, and the refusals.
- `wave_speed.rs`, `lossy_mount.rs` (test modules inside each): plane waves on a pane of window glass at two pitches against Kirchhoff's sheet, the forms that must store nothing new, the radiation loss reading the lattice it is given, and a machine on felt against the complex root of its law.
- `vessel.rs`, `revolved_air.rs`, `opening_waves.rs`, `edge_loss.rs`, `uneven_stretch.rs`, `held_stretch.rs`, `blunt_entry.rs`, `passing_wave.rs`, `swung_rod.rs`, `paired_radiation.rs`, `contact_condensed.rs`, `carried_frame.rs`, `unresolved_dimple.rs`, `short_waves.rs`, `suspended.rs` (test modules inside each): the gauge diaphragm, the open pipe, the vented loudspeaker, the exact pair of point sources, floats that move the same water against a dense inverse, and a landing solved directly against the iterated one.

`fs-vkplate` does not yet implement the `fs-ports::component::Component` trait; it is consumed as a standalone solver rather than through `fs-system`.

## No-claim boundaries

- **Discretization:** Square-grid staircase boundaries and nodal `h^2` quadrature; no cut-cell boundary accuracy claim or automatic spatial/temporal convergence guarantee. Node count alone does not establish audio-band fidelity.
- **Kinematics:** Moderate-rotation von Karman shallow-shell theory without laminate first-moment or rotary inertia (those belong to the native MITC shell formulation).
- **Loss models:** Preset two-point `(f, T60)` damping parameters are phenomenological fits, not measured material viscosity; CuSn8 anelastic loss (`cusn8-eta`) borrows B20 cast-bell data; Mindlin shear holds normal preload and temperature fixed along one proportional tangent axis without wear or thermal state.
- **Acoustics:** Lumped cavity / truncated rigid-cylinder cavity modes omit membrane cutout flow and vortex/jet noise; baffled Rayleigh and narrowband mutual radiation omit shell edge diffraction (the closed-cylinder head table includes it for one head of one depth, without the floor or the far head), broadband causal exterior scattering, and `Im(Z)` reactive loading beyond the explicit added-mass terms.
- **Uneven stretch:** The pull runs through the given ones as the smoothest curve; no ripple of a flexible rim between its bolts, no friction that lets the sheet slip, no change of the pulls while the sheet moves. How uneven a given sheet is, is the description's to say.
- **Radiation beyond the table:** Shapes there radiate one by one, as if in an infinite wall also when the vessel stands free, and exchange no power through the gas with other shapes. Shapes shorter than four nodes of the grid radiate nothing. The pressure at the listening points is still that of a head in a wall, unless `Live::heard_round` stands between them.
- **Dents:** The dent is static and round, of one radius at every force; its own inertia, an edge nearer than two cells and a sheet without tension are left out.
- **Short waves:** The fine modes are linear: stretching neither feeds them nor takes from them. Forces other than the contacts built with them still reach the coarse grid's own flat modes. The harder the blow, the further off they are: on a bronze plate of 0.1 m radius a stick at 0.3 m/s agrees with a fine grid within 3 dB in every octave from 125 Hz to 8 kHz, and at 4 m/s it comes out 5 dB low from 500 Hz to 1 kHz.
- **Relief:** Relief is fixed clearance; the faces neither wear nor bed in.
- **Yielding edges:** One loss compliance for the whole band and the whole rim, on the small transverse motion alone; no claim that a given hoop's loss is flat in frequency, uniform around the rim or independent of its tension.
- **Held stretch:** The sheet's inertia in its own plane, a loss of the stretching itself, a rim that gives and a sheet that goes slack are left out. On a grid the energy is low by some 5 % at 10 to 20 cells to the radius and 2.4 % at 45. It costs one banded solve a step.
- **Paired openings and vessels:** Both openings must be small against the wavelength and see each other through free gas: no scattering by the vessel between them, no flange, no floor. Above `k d` = 2 the loads fall below the exact resistance. A vessel's wall is rigid and its section circular, and without `Live::heard_round` its receivers use the baffled path, which overstates a free-standing closed vessel's lowest partials.
- **Swaying openings:** No flange, floor or second opening near it, no flow through it, and no pressure of one shape on another through the outside gas. The load is that of a can 1.6 radii deep, fitted to 6 to 12 % of its impedance for the slowest shapes and up to 36 % for the last ones in the table. It does not reach a moving frame that carries the vessel.
- **Passing waves and swung rods:** A passing wave is not scattered by the surface or by what carries it, and a near source's spreading over the surface is left out. A swung rod has no shear, no rotary inertia and no sound of its own, moves in one plane, and whatever held it before the blow exerts no force during it.
- **Free ends:** One response for the whole end: where on it the sound leaves
  is left out, so shapes that sound from one side of an end pass the rim as
  the end's mean does. The body is a cylinder, whatever its wall does inside.
  The place is taken as distant: the same equation under a point source finds
  the table off by up to 0.07 of the wall's pressure at five radii, 0.13 at
  three and 0.22 at two.
  Nothing else scatters: no second body, no stand, no player. The floor
  mirrors the body's sound but does not load it.
- **Loss of the short waves (`extend_shell_radiation`):** each shape by
  itself. What two shapes of nearly one frequency take from each other is
  left out past the limit, and the sheet is taken as flat, thin and of its
  middle's thickness when the length of its waves is read. The grid still
  gives these waves too low a pitch, and heard through a `Mic` their sound
  has the grid's pitch and strength, not the sheet's.
- **Matched wave speed (`match_sheet_wave_speed`):** the grid's edge, which
  cuts across the squares, stays first-order rough; a membrane's tension and
  a curved sheet's stress in its own plane are not corrected. At 3.6 nodes to
  a wavelength a wave along an axis is still 9 % slow.
- **Slowed shapes (`slow_shapes_past`):** the shapes between the two bounds ring
  at the limit instead of at their own pitch. What a blow or a large bend puts
  into the shapes above them is lost at once and never comes back, and a push
  shorter than the limit's period meets too much inertia for its first moment.
  The shapes are those at rest: a body bent far out of it has others.
- **Mounts that lose by an angle:** neither loss nor stiffness depends on the
  amplitude, though felt's does (tan delta 0.1 at small to 0.4 at large
  amplitudes: J. I. Dunlop, J. Acoust. Soc. Am. 88 (1990) 911, 50 to 160 Hz).
  Outside the measured band the constant angle is an assumption. A mount
  never lifts off and has no mass.
- **Line contact:** the line is described, not found: sheets that touch
  elsewhere first need face contacts as well. The places stand for arcs of
  the line; waves in the sheets shorter than two of them see separate points.
- **Absorbing face:** first order in the admittance. Against the exact
  ring-down of a 1 m tube it is within 3 % while `|rho c Y|` stays below 0.17
  and up to 1.8 times too fast at the worst thickness. The layer's
  springiness, waves mixed by the face, sound along the layer and a moving
  frame are left out. `fs_couple`'s `CavityWallLining` has the first three.
  The even pressure of a `Cavity` loses nothing to a face. A layer's card is
  carried on past the frequencies it was measured at (`Layer::measured_hz`).
- **Filled drum (`filled-to`):** the waves keep the whole volume, the filling
  included, so their loss comes out too low by about the ratio of the whole
  to the part left free. Against a column of gas of the same mean height over
  the same fleece: 0.6 to 1.25 of the exact rate one fifth full, 0.3 to 0.4
  half full. More than a quarter full is refused.
- **Measured wall:** a wall answers at each place alone and only with a
  resistance. A panel that resonates, a hole, and a share above 0.95 are not
  described. A table's share holds the mounting of its own sample.
- **A sheet's own loss tangent** is one number at every frequency; where the
  coat lies thicker, and what it adds in stiffness, are left out.
- **Uneven strands:** on a grid coarser than their spacing, strands that lie
  on one row do not drift apart. Their shares are not measured on any drum.
- **Composition kernel:** `fs-vkplate` is outside the workspace root member list and does not yet expose an `fs-ports::Component` adapter or ledgered `fs-cli` workflow.

## Opt-in H-matrix Airy stress solver adapter (`airy_hmatrix`, `frankensim-alien-w2-root-wbmsu.11`)

- **Claim**: `AiryHMatrixSolver::compile(&Body, HMatrixBuildBudget)` builds a strictly opt-in `fs_solver::hmatrix::HMatrixInverse` over a von Karman `Body`'s exact Airy stress operator (both simply-connected `Band` discs and multiply-connected `AnnularMembrane` plates with affine hole-trace unknowns), exposing zero-allocation `solve`, `Csr`-verified `solve_refined`, and paired both-ordering same-host A/B benchmarking (`run_paired_ab_benchmark`) against `Body::airy_solve`. Default budget caps retained storage at `<= 16 MiB` per plate and targets `eps = 1e-10`.
- **Lane & non-interference boundary**: Default `Body::airy_solve`, `Band`, `AnnularMembrane`, `Body::step`, and all instrument audio renders remain 100% unchanged; no instrument golden is touched or weakened.
- **Refusals**: Typed `AiryHMatrixError` for bodies lacking von Karman coupling (`NoVonKarman`), missing core coordinates, dimension mismatches, and underlying `HMatrixError` budget/rank refusals.
- **No-claim**: Single-core CPU adoption into `Body::step` is gated on measured paired A/B evidence (`>= 2.0x` speedup at `<= 1e-10` relative error) plus separate audio byte-control verification; GPU execution is outside this CPU adapter.
