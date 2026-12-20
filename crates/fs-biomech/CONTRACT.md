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
