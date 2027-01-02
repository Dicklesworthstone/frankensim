# fs-biomech

Layer L3. Local mechanics of human tissue and articulated links. This
standalone Rust library runs on native and wasm32 targets. It takes SI
displacements, forces and time steps. The caller owns the state, the
unloaded pose, the contacting object and the integration clock.

## Digit

The same chain can squeeze a tool handle, type on a key or bear against
a prosthetic socket. Supply three link lengths and masses, tendon moment
arms, nail and fingertip properties in the order packed from
`data/anatomy/human/hand.json`. `Digit::new` checks the card and constructs
the inverse mass matrix and contact Jacobian about one commanded posture.
The first three pose angles are absolute link elevations in the unrolled
flexion plane. The last three values give azimuth, muscle tone and roll.

Each contact owns eight doubles. Save all three angular deflections, all
three angular velocities, delayed pad compression and tangential stretch.
Use finite inputs and steps of 1/48000 s as exercised in the tests.
`pad` returns compressive force and signed shear resistance in N for a
penetration and slip increment in m. The caller applies the reaction.
Separate contacts never pull on the surface. Slip bounds shear by the
friction coefficient times the compressive load. Use `support` for the
inverse problem when a known opposing force bears on the pad.

For transient opposition use `support_motion`. Supply a nonnegative
face load in N, a positive time step in s and nonnegative tissue rate
coefficient in s/m. Save the additional displacement (m) and velocity
(m/s) of the face, initially zero. Return the load transmitted to the
backing in N. Linear variation of velocity through the thickness gives
an effective mass of one third of the tissue column. Backward Euler
advances the contact, with rebound arrested at zero compression. The
backing is fixed and tangential slip is absent. G1 checks both stress
and momentum during loading and release of a 3 N switch.

For a line across the round pad, such as a cable plucked by a passing
finger or a thread drawn over a fingertip, use `pass`. Give the place of the
line from the centre of the pad (m), along the approach and across it. The
caller keeps the place of contact round the pad (m), zero at first. The
result is the force on the line (N) in both directions and along the line.
The line is held while that force stays inside the friction cone and
slides round the pad once it runs further from the centre than the radius
times the sine of the friction angle. The approach points from the centre to
the side of the line. A place of contact beyond half a turn from it is not
resolved. G1 carries a cable to the edge of the cone, G3 turns the axes.

G0 checks relaxation, separation and slip. G1 checks the reaction and
creep of the opposing grip under a prescribed load. G3 checks unloading
and changes in flexor tone. Fixed-order scalar arithmetic, no allocation
in the step, no cross-platform bit identity claim. Cancellation and
checkpoint boundaries belong to the caller.

The inertia and Jacobian are local linearizations. Pad area and passive
restraints are estimates for short interactions. No claim of a complete
limb, subject-specific material validation, large-rotation accuracy or a
registered native Component v1 owner.

## Finger on a pivoted bar

`rocker` connects `Digit` to a telegraph key, typewriter lever or hand
punch. At the start of each 48 kHz step, sample every translating
follower from the same small rotation. Return its lower reaction times
the arm to the bar and its upper reaction to the stop. The opposite
arm converts the pad's compression force to the driving moment. The
travel limits absorb impact. Gravity precompresses each lower pad.

`Reach` prescribes unloaded motion, optionally relaxing effort after
the downstroke. Contact and actual travel follow from the joint and
pad states, which stay with the finger across successive presses.
Use positive times, lengths, masses, stiffness and inertia, finite
nonnegative effort and drag, and a positive rotation limit. G1 checks
a balanced hand punch, G3 its response to unloading and the effect of a
resisting moment on tissue force and displacement. No tangential grip,
large-angle kinematics or measured player identification. Same clock,
determinism and cancellation boundaries as `Digit`.

## Constrained finger presses

`flexion::Press` projects coupled rotations onto a single motion normal
to a slider. This reduction is useful for typing, a push-button switch
or the trigger of a hand tool. Use `digit::Digit` where shear or separate
joint deflections matter. The linearization sums translational and
rotational kinetic energy of the links. The signed tendon arms set
excursion and torque together. Two antagonistic tendons can pull only.
The caller supplies excitation and an activation rate function, such as
`fs_control`'s Millard activation. No allocation in a step.

The seven rows of `data/anatomy/human/flexion.json` give the lengths
(m), masses (kg), flexor and extensor arms (m), rest angles (rad), and
finger and thumb flexion ratios, proximal to distal. The lengths and
arms follow the index in [Pollard and Gilbert, figures 8 and
9](https://graphics.cs.cmu.edu/nsp/papers/icra02.hands.pdf#page=7).
Masses, joint coupling, posture, tendon compliance and pad parameters
are assumptions. Scale lengths and arms by a positive factor and masses
by its cube. The opposing thumb uses the first two links. This card is
a local approximation for pressing along one normal. It does not
identify an individual's hand or measure joint excursions under load.

Use finite positive travel and mass, nonnegative clearance and preload
and drives in [0, 1]. The caller steps the coupled state at 4 kHz and
owns cancellation. `PaddedLever` uses the common `pulp::Relaxing` force
and an explicit Euler relaxation step to preserve existing timing.
Stops arrest the slider without rebound. G1 checks torque and force
balance on a loaded switch at half stroke. No claim of accuracy for
large rotations or arbitrary step sizes.

`flexion::Opening` tracks the reach, half gap, half width and centre
of an opening in metres, with a per-axis travel interval, speed and
speed increment per control tick. Start inside the bounds at rest.
The motion is kinematic. The same constraints apply to a lip opening,
a gripper or a variable aperture. The caller supplies the sampling rate.

## Normal load on a moving lever

`normal_press` resolves digit or forefoot motion and lever motion as
two independent normal coordinates. Positions are in metres, speeds in
m/s. The caller supplies the cable law, motor command and integration
clock. A known posture fixes reflected inertia and the tendon Jacobian.
The two layers of the pad share pressure and can leave the lever. Reject
an accepted compression at or above 98.5% of combined thickness. The
finite continuation there is for trial stages only.

The stop law takes a positive arm ratio. Its elastic force in N is a
monotone cubic in local indentation in m. Preload is specified at the
lever reference point. The rate factor uses local speed and cannot
turn repulsion into tension. `support_loads` returns the three changes
in vertical force on a stationary base in N. This puts the centre of
mass at the pin. The sum equals the applied normal force even while a
preloaded stop unloads. G1 tests exercise a punch and treadle. G3 varies
posture and opposition. The motion is a local estimate with no sliding,
body balance, three-dimensional muscle recruitment or tissue injury model.

## Grasp and opposed contact

`press::Finger` takes three lengths, five flexor moment arms and a
radius, all in metres. Use a terminal pad, or supply the distance
along the middle link and its volar offset for a curled grip. The
tips can depress a switch, push a tensioned belt against a backing
or guide a cord into a groove. A tool handle has zero backing travel.
The base posture and both supported spans belong to the caller.

`pose` rejects an unreachable endpoint. `mechanics` projects the
three link inertias, ligament restraint and four tensile paths onto
the contact normal at that posture. `Motion::millisecond` advances
four 250 µs steps, preserving muscle activation and relaxing pulp.
The pad carries the `pulp::Relaxing` memory. Advance it exponentially
at the mean indentation of each step. Opposition uses the same law
at the depth recovered for the current load and memory. The study
values in `data/anatomy/human/pressing_tissue.rs` specify both the
relaxing pad and the separate short-contact series reduction.
Supply a nonnegative force goal in N. The contact solve returns
actual load and travel. For an opposing thumb, `support` takes a
known reaction and recovers indentation and tension quasistatically.
The caller supplies finite inputs, positive span lengths, nonnegative
clearance, backing travel and tension, and owns cancellation between
steps. No allocation per step. The local linearization, assumed tissue
properties and planar joint coupling do not certify whole-hand reach.

G1 resolves an offset cord's supporting forces independently at four
deflections. G3 compares a loaded grasp with a fresh one and checks
separation. Fixed-order scalar replay is checked on the same target.

`press::grasp::Handle` sums the four pad moments about an opposed
support. Signed arms are metres. The optional recruitment rule takes
nonnegative preload forces and a positive saturation moment in N m.
An unloaded handle still advances each finger. A positive distance to
the work surface converts the sum of contact and weight moments into
a unilateral load, assuming negligible handle angular acceleration.
G1 checks the edge load of a scraper, its thumb reaction and lift-off.

`limb::opposition::Opposition` seats a translating crossbar between
the thumb and the first two fingers. Give it a positive unloaded
clearance (m), three knuckle-to-pad vectors in the local flexion planes
(m), steady compression per side (N), and a force multiplier for signed
muscle path velocity (m/s). The multiplier is nonnegative, unity at
rest, below unity during shortening and above unity during lengthening.
Pass a constant one for the purely elastic series drive. Only the new
`Mechanics::muscle` option uses this multiplier. All other presses
retain the elastic law.

The fingers settle against the stationary crossbar for 400 ms. Each
250 µs step takes crossbar minus palm travel (m) and returns force (N)
along the travel axis. Apply its opposite to the palm. A positive
depth compresses the pad and a negative one measures lift-off. Reject
relative motion greater than the prepared clearance. No shear, twist
or sliding around the bar. G1 checks the stationary loads and the net
normal force on a carriage when the slope reverses.

For a shorter control step, `press::Flexor` advances one tensile path,
coupled joint rotations, skin and finite-depth pulp against parallel
supports. At 12 kHz, `step` requests squeeze beyond seating in N per
contact. `touch` requests absolute load in the same units, including
a light touch on a spring switch, a taut cord or a belt over a guide.
G1 checks partial travel, torque balance at the stop and separation.

## Airway and oral contact

`airway::Thorax` splits the measured or computed flow at a mouthpiece
between two compliant, resistive compartments. Volumes are above residual.
The parallel branches share pleural pressure. Descent is a volume estimate
from diaphragm area and fraction. The caller limits the effort, resolves
the mouthpiece and returns flow. G1 compares redistribution against the
closed-form exponential and checks conservation. The study card in
`data/anatomy/human/airway.json` names the estimates and their sources.

`Thorax::new` assumes an active expiratory pressure of 8 kPa.
`Thorax::from_mep` takes a static mouth pressure measured at total lung
capacity, subtracts the elastic contribution there and uses the remainder
as available effort. In both cases recoil and resistive pressure loss
follow the current volumes and flow. G1 checks the sealed pressure before
and after a known displacement. This does not predict individual endurance.

`Thorax::fastest_fall` bounds how fast mouth pressure can drop when the
muscles that breathe out let go: 7.1 % of the pressure it falls from in
10 ms (SD 0.8, five subjects, Kyroussis and others, Thorax 51, 510, 1996).
It is the steepest slope of a full release, not the whole curve, and leaves
out a brake by the muscles that breathe in.

`Thorax::relaxation` is the flow out of a chest that lets go: the volume
above rest over the measured time constant of a passive expiration, or
what the recoil drives through the two lungs and the opening if that is
less. It is zero at rest and behind a closed mouth. G1 follows a sigh into
a spirometer for one time constant and balances the recoil against a 3 mm
orifice. `advance` takes a negative inward flow for such a breath.

`Lip` closes against a moving surface. `OralSeal` couples two such masses
to the jaw and a tongue blade. G0 checks no tensile contact, occlusion
and release. Use seconds, metres, m³/s and Pa, finite signed effort from
−3000 to 2500 Pa and intended closure in [0, 1]. The caller steps oral
contact at 4 kHz and the flow split at 48 kHz and owns cancellation. The
study assumes a central seal and inspiration at the corners. It neglects
nasal flow, lung recruitment, fatigue, local strain fields and acoustic
propagation in the tissues. Fixed scalar order. No clinical inference.

`pinch::Pinch` puts each lip on a moving face and the tongue tip on a
third stop. Supply the jaw command in radians, two active loads and a
tip effort in N, and surface retreat in m. At 4 kHz or faster it returns
the unilateral reactions, including incisor support, and tip clearance.
Positive rotation closes the lower arch. G1 compares a tongue switch
against two springs in series under several offsets. G3 checks the
reaction on the hinge. This small-angle reduction has no tissue wave
propagation or person-specific calibration. The caller owns flow,
acoustic reaction, timestep and cancellation.

`airway::BuccalReservoir` models the two cheeks as one loaded wall.
At each step (48 kHz or finer), supply the steady effort and acoustic
pressure in Pa, signed glottal flow in m³/s and three controls in [0, 1].
The caller solves the posterior constriction and adds the returned
mid-step volume to its air space. G1 checks wall displacement and the
nasal refill balance. Nostril flow is prescribed during a complete seal
or at rest. `data/anatomy/human/buccal.rs` gives the assumed dimensions.

`respiration::OpenBreath` joins these two clocks for a respiratory
trainer, a spirometer with a mouth seal, or a flow resistance in a
breathing mask. At each millisecond supply a pressure in Pa (positive
expiratory head or negative inspiratory effort) and the outgoing volume
rate in m³/s. The jaw and tongue set two openings in series with the
fixed effective throat area. The model returns mean inspired volume
rate in m³/s. It refuses conflicting flows and insufficient lung reserve.
G1 checks total volume and the settled trainer pressure drop from the
three individual restrictions and the parallel lung resistance. No claim
of a measured airway or tissue response for a particular individual.

`respiration::FreeBreath` drives a free lip opening. It can describe
pursed-lip exhalation, blowing out a candle or cooling hot food. Supply a
signed oral pressure (−3000 to 2500 Pa), normalized blade activation,
braced gap (0.1–12 mm) and width (1–35 mm) once a millisecond. Four
steps update jaw rotation and tongue contact at the upper dental ridge.
On exhalation, the remaining passage and the slot divide the head by
their quadratic losses. The lip masses are braced against the upstream
head. When the blade intercepts it, the reduced pressure at the slot
lets the lips recoil. The 5 mm inner surface, linear pressure fall,
stiffness and damping are estimates. The tissue step uses the preceding
gap and the reported head uses the new one. The chest receives that
flow, or the intake through the corners, on its existing clock. Stop
on error including lip collision. No cavity storage between restrictions,
nasal flow, tooth compliance or acoustic feedback into the mouth.
G1 checks both pressure drops, total air consumed, occlusion, reopening
and a refill. G3 checks loss of support during a held blow and recovery
after inspiration. The two pressures are oral heads, distinct from
pleural pressure or the sound pressure of a downstream load.

## Pulp

Soft tissue pressed against a rigid surface: a fingertip on a key, a string
or a tool handle, a lip on a mouthpiece, any layered pad of tissue on bone.
`pulp::Layered` stacks finite-strain layers in series on a rigid backing,
each shortening `h p / (p + E)` under the contact pressure; its contact area
grows as `pi R d` up to a cap, and `(1 + c v)+` adds loss while it is being
compressed. `pressure` inverts the stack by a bracketed Newton solve and
refuses a depth at or past the whole thickness. `FINGERTIP` gives the moduli
of stratum corneum, viable epidermis, dermis and fat pad from
doi:10.1371/journal.pone.0269722, table 2; its thicknesses are estimates.

`pulp::Relaxing` is the lumped form
`F = [a d + b (d - m) + c d^3 / max(1 - d/h, floor)]+ (1 + k v)+`, its memory
`m` advanced by the exact update for a depth held over a step. Four
fingertip pads written for one instrument each are this law with their own
numbers (the grip in `press`, the flute's padded lever,
`digit::Digit::pad`, and the four-layer pad of the duduk and whistle
players); the tests reproduce each to 1e-13 relative. They advanced the
memory by trapezoidal, backward-Euler and forward-Euler steps of the same
equation; `relax` is their common limit.

G0 checks the two-layer stack against its closed-form root, the series
compliance at small strain, monotone pressure and the refusal at full
thickness. G1 checks the four reproductions and the convergence order of
the three discrete updates. G3 checks, on a flat plate and with no music,
that a load cycle dissipates only through the relaxing part and that a
constant load creeps to the relaxed depth. The spring-return control in
`flexion` uses this force. Other callers adopt it after replay checks.

## Vibrating contact

`vibration` is the load that soft tissue puts on a small body shaken
against it. A massage head, a bone-conduction transducer, a stethoscope
bell and lips on a vibrating blade all move a patch of tissue a few
millimetres wide. At hundreds of hertz the tissue carries off shear
waves, which the body feels as added mass and resistance.

`SoftMedium` is a nearly incompressible Kelvin–Voigt solid: density
(kg/m³), shear modulus (Pa) and shear viscosity (Pa s).
`SoftMedium::sphere` is Oestreicher's closed form (1951,
doi:10.1121/1.1906828) for a rigid sphere bonded inside the medium,
without compression waves. `SoftMedium::patch` is half of that load for
the sphere whose equator has the area of the patch. Both return a `Load`:
force in phase with the velocity (N s/m) and with the acceleration (kg).
A mass below zero is a net spring.

`FOREARM_SKIN` and `THIGH_SKIN` are human skin measured in vivo with
crawling shear waves at 200 to 400 Hz (Saavedra et al. 2022,
doi:10.1109/ACCESS.2022.3166514). Use above 400 Hz extrapolates that fit.

G1 tests compare the load with Stokes' drag on a slow sphere, with the
drag and added mass of a sphere oscillating in a viscous fluid (Landau and
Lifshitz) and with Kelvin's spring for a sphere pushed in an elastic gel.
G0 checks that skin only takes energy from 1 to 800,000 rad/s, G3 that a
wider patch moves more tissue. The half-space step is
an approximation: it ignores surface waves and slip at the edge. Nothing
here describes muscle tone, preload or a layered skin.

## Purpose and layer

Layer L3 standalone biomechanics crate (`[workspace]` isolated from the main workspace manifest, native + `wasm32` targets). Implements local articulated human digit, limb, oral/airway, and layered/relaxing soft-tissue mechanics in SI units as detailed in the domain sections above.

## Public types and semantics

- `digit::Digit` (`pad`, `pass`, `support`, `support_motion`) and `rocker::Reach` for 3-link digit contact and pivoted-bar actuation.
- `flexion::Press`, `flexion::PaddedLever`, `flexion::Opening`, and `normal_press` (`support_loads`) for single-normal constrained finger/lever mechanics.
- `press::Finger`, `press::Motion`, `press::Flexor`, `press::grasp::Handle`, and `limb::STUDY_ARM` for multi-finger grasp and opposed contact.
- `airway::Thorax`, `airway::Lip`, `airway::OralSeal`, `airway::BuccalReservoir`, `pinch::Pinch`, `respiration::OpenBreath`, and `respiration::FreeBreath` for coupled respiratory/oral mechanics.
- `pulp::Layered` (`FINGERTIP`) and `pulp::Relaxing` for finite-strain and viscoelastic pad contact laws.

## Invariants

- All physical inputs and outputs use SI units (m, kg, s, N, Pa, m³/s, rad) and finite floating-point values; zero heap allocation inside step functions.
- Unilateral tissue contacts never generate tensile pull; shear is bounded by friction coefficient times normal compression; finite-thickness pads refuse compression at or past full thickness (or ≥ 98.5% in `normal_press`).
- Caller owns state persistence, unloaded pose, contacting objects, and the integration clock (48 kHz, 12 kHz, 4 kHz, or 1 kHz as documented per module above).

## Error model

- Invalid cards, unreachable poses (`press::Finger::pose`), nonfinite/out-of-range inputs, full-thickness pad compression, conflicting respiratory flows, insufficient lung reserve, and lip collisions return explicit structured errors without corrupting caller-owned state.

## Determinism class

- Fixed-order scalar IEEE-754 floating-point arithmetic; bit-reproducible replay on the same target/build given identical inputs and clock. No cross-ISA bit-identity claim.

## Cancellation behavior

- Pure synchronous step kernels with no internal I/O, threads, or blocking loops; cancellation and checkpoint boundaries belong entirely to the caller between steps.

## Unsafe boundary

- `#![deny(unsafe_code)]` at crate root (`src/lib.rs`, `src/digit.rs`, `src/pulp.rs`); zero `unsafe` blocks.

## Feature flags

- None (`Cargo.toml` defines no optional Cargo features).

## Conformance tests

- Inline unit tests across `src/` plus `[[test]]` harness targets `digit` (`../../tools/digit.rs`) and `finger_contact` (`../../tools/finger_contact.rs`), covering G0 (relaxation, unilateral separation, slip, two-layer stack), G1 (equilibrium, closed-form airway redistribution, ballistic/series-spring checks), and G3 (unloading, tone changes, hysteresis dissipation, creep).

## No-claim boundaries

- Local linearizations and assumed/literature tissue parameters only; no claim of whole-limb/whole-hand reach certification, large-rotation kinematics, 3D muscle recruitment, clinical/medical inference, subject-specific validation, tissue injury modeling, or registered native `Component` v1 ownership.
