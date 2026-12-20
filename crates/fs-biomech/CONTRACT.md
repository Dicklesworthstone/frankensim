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

G0 checks relaxation, separation and slip. G1 checks the reaction and
creep of the opposing grip under a prescribed load. G3 checks unloading
and changes in flexor tone. Fixed-order scalar arithmetic, no allocation
in the step, no cross-platform bit identity claim. Cancellation and
checkpoint boundaries belong to the caller.

The inertia and Jacobian are local linearizations. Pad area and passive
restraints are estimates for short interactions. No claim of a complete
limb, subject-specific material validation, large-rotation accuracy or a
registered native Component v1 owner.

## Airway and oral contact

`airway::Thorax` splits the measured or computed flow at a mouthpiece
between two compliant, resistive compartments. Volumes are above residual.
The parallel branches share pleural pressure. Descent is a volume estimate
from diaphragm area and fraction. The caller limits the effort, resolves
the mouthpiece and returns flow. G1 compares redistribution against the
closed-form exponential and checks conservation. The study card in
`data/anatomy/human/airway.json` names the estimates and their sources.

`Lip` closes against a moving surface. `OralSeal` couples two such masses
to the jaw and a tongue blade. G0 checks no tensile contact, occlusion
and release. Use seconds, metres, m³/s and Pa, finite signed effort from
−3000 to 2500 Pa and intended closure in [0, 1]. The caller steps oral
contact at 4 kHz and the flow split at 48 kHz and owns cancellation. The
study assumes a central seal and inspiration at the corners. It neglects
nasal flow, lung recruitment, fatigue, local strain fields and acoustic
propagation in the tissues. Fixed scalar order. No clinical inference.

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
numbers (the cello's in `tools/finger_contact.rs`, the flute's padded lever,
`digit::Digit::pad`, and the four-layer pad of the duduk and whistle
players); the tests reproduce each to 1e-13 relative. They advanced the
memory by trapezoidal, backward-Euler and forward-Euler steps of the same
equation; `relax` is their common limit.

G0 checks the two-layer stack against its closed-form root, the series
compliance at small strain, monotone pressure and the refusal at full
thickness. G1 checks the four reproductions and the convergence order of
the three discrete updates. G3 checks, on a flat plate and with no music,
that a load cycle dissipates only through the relaxing part and that a
constant load creeps to the relaxed depth. No callers use the module yet:
each instrument moves its pad onto it with an A/B on the same inputs.
