# Streaming wind acoustics

## Purpose and layer

This L3 leaf consumes the cylinder, cone and side-branch records of the existing
FrankenSim reed performance. The browser supplies pressure, lip setting and key
gestures. A reed boundary exchanges pressure and displaced volume with the air.
The player never sends a pitch or a waveform. The receiver reads outgoing flows.

The default instrument is a B♭ clarinet. Its measurements, player assumptions and
unknowns live in `data/instruments/geometry/clarinet-buffet-prestige-1981-taillard2016`
and `data/instruments/descriptions/clarinet`. Use the volume-equivalent chamber
for air and the physical M30 length for the outer view. The optional 2.79 mm
pull was fitted upstream. It is a setup choice, never a note correction.

## What is solved

The default native voice and browser use the same 152-cell staggered air column.
Three 144 kHz steps produce one 48 kHz sample. The bore and 24 side branches
carry pressure in Pa and volume velocity in m³/s. Pressure interpolation and
flow scattering are transposes. Losses use a reduced thermoviscous spectrum.
The player can compare an equivalent cylinder and an estimated taper of the
same volume. The Y250 option substitutes the surveyed inter-hole geometry
only. Its ends, fingerings and external keywork are estimates.

The independent 4C option uses Yamaha's Standard B♭/A opening and facing,
1.05 and 19 mm. Koiwaya et al. (ISMA 2019, Figs 1–2) supply the 89.7 mm
length. The 12 to 8 mm aperture is an estimate from the contact plan in
Yoshinaga et al. (Computers & Fluids 285, 2024, Fig. 2), using the 13 mm
blade for scale. The jet enters through the wide end.
The 31 mm turn, 15 mm depth and 14 mm throat at 38 mm are approximate
section readings. The cone opens to 15.3 mm (Yoshinaga et al., 2023,
doi:10.61782/fa.2023.0171). The cylinder control uses the resulting volume.
The facing curve, the lip load and the synthetic reed in the recordings
were not surveyed. In single-mode options the player sets a loaded gap,
so the facing length affects contact only in the distributed reed models.

The R13 cuts options transfer two cutting patterns onto the Prestige body. The
table in `data/instruments/descriptions/clarinet/r13-tone-holes.tsv` records
the undercut classes and replacement pads. Each axial cut is a cone under a
cylinder. The solver integrates volume and inverse area separately, using
the inside radius for the bore junction and the outside radius for radiation.
The 16/32/64 slice check covers those integrals. The compact junction law,
including the closed-hole series correction, is an approximation for
undercuts. It omits the three-dimensional field at the join. Neither the
curved intersection nor the complete geometry of an R13 is known here.

R13 hybrid also replaces the upper and central bore. The partial survey
in `r13-bore.tsv` combines the nominal original barrel diameter (Fobes),
an interpreted entry dimension (Rosecroft), and the plateau and central
diameters of no. 198644 (Gibson, The Clarinet 12/4, 1985). The step position
is estimated. The 66 mm BC1131 barrel assumes unchanged socket overlap.
Its extra millimetre moves the holes and flare as one unit. The chimney
heights change with bore radius to preserve the outside key seats.
These are composite geometries, distinct from the Iowa recording specimen.

Positive gap motion opens the channel. Flow into the instrument equals jet
flow minus the rate at which the reed increases chamber volume. The nonlinear
pressure solve includes both air columns. Firm and Reference use one loaded
mode. The experimental 34-section beams resolve contact along an estimated
facing. V12 combines a measured thickness map and wet cane properties from
different specimens. Rico uses the published rectangular equivalent. Lip
preload, tongue load, key travel and player tract are approximations.

The entering jet mixes over a distance and its eddies push on the air there.
With a resolved chamber (`tapered_chamber`) the fluctuating pressure of the
duct law ([Oldham & Ukpoho 1990](https://doi.org/10.1016/0022-460X(90)90527-7),
card `stevens-shadle-1985`) is therefore a momentum source on the air cells
over which the inflow is spread, and moves no net volume. The entering stream
also meets the part of that force which it crosses on its way to the cell it
joins. The power is shared equally among the cells. In bands whose quarter
wave is shorter than the pocket the cells have independent eddies. In lower
bands one stream acts at the root mean square distance from the closed end.
Where the inflow meets a single node, as in the double reeds, the whole
fluctuation stays in series with the slit, whose impedance lets little of
it out. The equal shares, the spread inflow (a compact mixing approximation)
and the use at a reed of a law measured behind duct fittings are assumptions.
G2 drives the air of a blind duct. G3 compares both placements at one steady
blow. Neither has been compared with a measured mouthpiece.

The Forestone beam uses Yoshinaga et al. (2024, doi:10.1016/j.compfluid.2024.106452),
Table 1 and Eqs. 4, 7, 8. Use the text's 34 mm free length and 9–14 mm lip
interval where the figures differ. It has no torsional mode. It shares
the compliant contact and user-controlled preload of the other beams.
Static contact continuation from the open end stops if a smaller gap
cannot be reached by increasing lip pressure. G1 checks free vibration,
not a played pitch or the different reed used by the MIPCAT players.

The 10 mm setting moves the pressure patch, using the tooth position
in Almeida et al. (2013, §II) as its centre. It retains each beam's own
patch length, stiffness and damping law. It is an experiment in leverage.
The lip here is a linear support, not the foam assembly in that experiment.
Side slots, when enabled, end at the front edge of the support. The lip
readout integrates the absolute load including preload, positive towards
the facing. The projected spring and lay forces are relative to the
initial equilibrium and already account for changes in this load.
The very same 0.40 mm rest gap takes 5.40 N for the Forestone on the 4C
at 11.5 mm and 1.78 N at 10 mm. Neither is a measured player force.
Lip requests outside the monotonic table are limited before stepping.

The 12 MRI voicings use the 40 area samples and measured tract lengths
in `kaburagi2021-saxophonists-tract-area-functions.tsv` (Kaburagi et al.,
2021, doi:10.1250/ast.42.83). The participants played saxophone mouthpieces
on measurement tubes. Only the airway enters the simulation. Aw and Ee
use two separate inverse estimates for clarinettists (Fritz & Wolfe, 2005,
Figs. 10–11). A change of load transfers pressure and flow through power
conserving transformers for 35 ms. The probe shows the dominant load.
Feedback power uses the combined mouth pressure minus the breath drive
times the signed sum of jet flow and reed displacement flow.

The experimental MRI extension uses the wall parameters of §4.1 and
the 24 generations of Weibel's symmetric tree as printed by Saab, Issa,
Zeineddine, Tartakovsky and Lakkis (arXiv:2111.07627, Table 1 B, CC BY 4.0).
Areas are combined in parallel and lengths scaled by 0.941. A lumped
glottis retains its quadratic flow loss. A 500 ml air compliance terminates
the tree with a passive 20 ms mean pressure regulator. This represents
acoustic loading, not active breathing mechanics. G2 compares a small pulse
with a continuous tube calculation. This implementation does not reproduce
the study's Fig. 7. The first isolated tree resonance calculated with that
gas and termination is 398 Hz versus about 590 Hz in the figure.

The optional hole interaction returns retarded exterior pressure to the
holes. It omits scattering from the player, body and bell. Microphones,
stereo room, visual pressure map and sensor taps observe the result and
cannot drive the instrument. The map has a 1.4 kHz low-pass and a near-field
mask. It is unsuitable for judging high-frequency directivity.

The fourth receiver stays on a stand. `mozart-stand.tsv` estimates its
coordinates in the instrument frame at 40 Hz from two side-view markers,
an assumed marker separation and a nominal microphone placement. Cubic
B-splines smooth the trajectory and scatter each emission over four arrival
samples while preserving its sum and first time moment. Bell directivity
interpolates a bank spaced by 0.125 in direction cosine over [−0.25, 1].
Admitted bell distances are 0.36–0.75 m. G1 compares the delay and amplitude
of a 1.2 kHz tone at 0 and ±1.6 m/s before decimation (relative RMS error
below 0.05%). The source model is quasi-static. It does not reconstruct
lateral motion, room reflections or the microphone polar response.

## Public types and semantics

- `Voice` is one player and instrument. `Voice::new` lowers the geometry named
  by a `Setup`. `Voice::gesture` sets key pads, breath pressure in Pa, lip
  opening in m and tongue force in N. `Voice::sample` advances one 48 kHz frame.
- `Setup` selects the geometry description, `ReedModel`, `PadModel`, `Voicing`,
  losses and microphone distance.
- `Sample`, `Reading` and `Airway` are observations. Reading them does not
  change the solution.
- `profile` embeds the geometry cards and the fingering chart from `data/`.
- The default Wasm build exports 17 `wind_*` functions for one voice per
  instance through `src/wasm.rs`. The fine-grid build exports `oboe_init`,
  `oboe_listen`, `oboe_block`, `oboe_begin`, `oboe_span`, `oboe_touch`, `oboe_breath`,
  `oboe_posture`, `oboe_recovery` and
  `oboe_stereo` through `src/axial_packet.rs`. Both use the room
  observer in `src/audition.rs`.
- After `wind_player`, `wind_inhale(frames)` requests a breath of 25 ms to
  2 s. It returns false for an overlap, invalid duration or mouth-to-receiver
  distance outside 0.1–5 m. Zero clears the air balance and pending sound.
  `wind_inflow()` reads the current inward flow (m³/s). The assumed isolated
  lip openings radiate only to the on-axis and spot pressure channels, at
  distances sampled when the breath starts. This is a lumped estimate.
  G0 checks air accounting and G1 checks delay and spherical spreading.
  No measured lung mechanics or coupling back into the instrument is claimed.

## Invariants

- Pressure interpolation and flow scattering at a side branch are transposes,
  so the projection conserves flow.
- A refused gesture changes no state.
- Microphones, the pressure map and the probes never drive the instrument.
- A change of vocal load keeps the bore, reed and key state.

## Error model

`Refusal` names the rejected input: `Distance`, `Reed`, `Pads`, `Pressure`,
`Opening` or `Tongue`. Invalid controls are refused before stepping.
`NonConvergent` means that the nonlinear pressure solve failed. It is permanent
for that voice, which must be discarded. The wasm exports report a refusal as a
null pointer, `false`, or a sentinel value.

## Determinism class

The same binary, ISA, setup and ordered sample-clock gestures are deterministic.
Browser scheduling and sound hardware can differ. Equal bits across different
ISAs are not claimed.

## Cancellation behavior

There is no `Cx` here. The worklet requests 128 samples at a time and may stop
between blocks. `wind_pulse` does 1024 internal steps per call, outside the
audio callback, so the host can stop between calls.

## Unsafe boundary

The crate denies unsafe code. The two Wasm entry modules allow the attributes
that keep the exported names. Neither contains an unsafe block. See `src/SAFETY.md`.

## Feature flags

`fine-grid` doubles the spatial and temporal resolution on both targets.
This flag enables the Conservatoire double
reed (`profile::CONSERVATOIRE`, untapered lumped reed setting) at 304 cells,
288 kHz and six substeps per 48 kHz frame. The coarser grid is refused for
this body. The first open-vent resonance missed its target by 58 Hz on it.

The live oboe uses `five-substeps`, which includes `fine-grid`. This
selects 240 kHz on Wasm and in native unit tests. The 304 cells and all
loss poles stay in the solve. The SIMD build advances adjacent cells
together in the same summation order. Native recording binaries keep
288 kHz. The two clocks need separate sample controls.

For the soaked cane, side losses and separated jet, the player supplies
open-pad bits, breath in Pa, working opening in m, lip support, tongue
force in N and an optional shaded key. `oboe_begin` starts a new ramp
from the current state. `oboe_span(start, end)` writes exactly that range
of the packet, excluding end. Splitting an interval without changing
the controls must preserve the samples and final probes (G5). A new
gesture can replace the remaining drive between any two frames.
When the pressure and aperture targets and their deadline stay the
same, a tongue or key change preserves the original interpolation phase.
This keeps rounding and the respiratory pressure limit independent of
the host's choice of packet sizes.
`oboe_block` is the 128-frame case.

Before the first drive, `oboe_touch` enables nine finger contacts. Drive
strength in [0, 1] changes flexor recruitment. Press, tendon and pulp
advance at 4 kHz. Button travel closes six finger plates and two low
keys and opens the register vent. The other fourteen vents retain the
rate limit. The card uses flute timing as a proxy. It does not establish
an individual player's finger geometry or all the key linkages.

`oboe_breath(0)` seats two compliant lips against the blades. The jaw
supports the lower lip. The mean blade deflection loads both lips and
their reaction sets the opening. The reed card retains fast tissue loading.
Tongue contact acts on the moving tips. By default the jet and swept flow
debit a finite thoracic supply. At rest `oboe_breath(frames)`
accounts for up to four seconds of inspiration skipped by a sleeping
host. At a completed release, `oboe_recovery()` projects that interval
on a copy of the chest. Its 200 rows give left and right volumes above
residual (m³), descent (m), effort and pressure limit (Pa), mean inflow
(m³/s) and the corner gap while drawing air (m). The first row ends
at 20 ms. The next gesture charges only the elapsed samples. G3/G5
check that observing the full recovery cannot change the next attack,
including a 1 ms interruption. The lip support split and corner area
are estimates. In the live player inspiration is silent.

After seating and before the first drive, `oboe_posture` takes the
unloaded tongue clearance (m), bracing fraction [0, 1] and respiratory
load compensation time (s, nonnegative). Invalid values or order leave
the player alone. Muscles oppose the chosen fraction of mean pressure
across both cheeks. Local acoustic pressure moves the same compliant
wall used for circular breathing. Both its swept volume and its air
compliance enter the mouth pressure solve. The glottis stays open.

In this mode the measured glottal flux spends the respiratory reserve
once, including gas stored in the cheeks and tract. Over each completed
interval the muscle bias approaches the mean resistive pressure drop
minus elastic recoil. The unbalanced pressure acts on the next positive
effort, bounded by the remaining supply. Zero holds at rest. The 20 ms
response is an assumption on the scale of the existing tract regulator.
Neither this time nor a particular person's tongue posture was measured.
G1 checks the response to a flow step in a respiratory trainer. G3/G5
check integrated volume and repeated commands through the vibrating valve.

On the native fine grid, `partita soaked NEW_FILE --player` starts the
same nine presses, jaw, opposed lips, tongue and respiratory reservoir
from rest. It advances them through rests as well as notes. A repeated
command keeps the muscle target separate from the force actually applied
by the moving tongue (G3/G5 in `respiratory`). While the requested and
delivered breath are both zero the player inhales through the mouth
corners. The `.body` stream holds 61 little-endian f32 values at every
field instant, in the order of the two optional packet groups below.
There is no interpolation between recorded poses in this file.

Append `--posture GAP_MM FRACTION RESPONSE_MS` before any wall option.
`fixed` in place of the fraction omits the wall. `distal` in place of
the response debits the jet, swept flow and wall expansion directly.
Zero ms keeps the glottal port with ideal compensation. These recordings
have 67 readings per instant, including the two corner fields even when
the corner microphone is absent.

With `--player --intake`, negative Pa instead request inspiratory effort
at the mouth corners. The outward drive stops at zero. The player opens
the two corners linearly up to 3 mm at 750 Pa, an assumed gesture. The
reservoir limits the actual return flow to the volume spent. Flow rises
at up to one full 1.5 kPa stroke per 45 ms and eases off as the
reservoir fills. The lips must be free of blowing pressure for the whole
sample. At each internal step a 5 mm neck with end corrections and the
local slope of the contraction loss shares the tract pressure with the
blades. Its oscillating flow enters the tract where the reed draws air.
G1 checks midpoint work and storage. G3 accounts for both the inlet
and the net flow through the valve, including its swept volume. The last
two fields of the 63-value body row are this inward flow (m³/s) and the
height of each opening (m). A 25th channel in `.flux` carries the shared
intake duct's fluctuating outward flow, doubled for radiation into a
half-space and delayed ten frames to match the other sources. Pass
`--intake` after the destination in `room_audition` to hear it from the
mouth through the same room. The mean draw cancels chest expansion in
the compact limit. No external scattering or reversal of the mean
pressure across the blades is modelled.

A row may end in `mouth AREA SHARE VOLUME`: lips open by AREA (m²), at
most five times the two 3 mm corners. With negative Pa the breath is
drawn through that mouth. With zero Pa the chest lets go. It falls back
at SHARE (0 to 1) of its passive pace (`Thorax::relaxation`) and is held
again at VOLUME (m³ above residual). The return flow is then negative.
The end of the fall is as gentle as a sixth of the acceleration of a
draw, which is assumed. G1/G3 checks that every cubic metre passes the
lips or the folds, that the fall stops where it is told, and that closed
lips keep the breath.

A resolved airway makes the noise of a breath itself. `widening` is the
general law: a stream leaves the wall behind each narrow place of a duct,
mixes over eight heights of the step (the upper end of what is measured
behind an abrupt expansion, assumed for every widening) and pushes on the
air there with independent eddies, under the duct law of `jet`. A stream
that narrows is quiet. G2 compares the places together with one whole
jet. G3 covers a ventilation bend, a two-chamber muffler and a closing
port. The pushes act in `Tract` as pressure steps between two sections.
G1 checks the static pressure of two fans in a closed duct. Only the
stream meets an opened throat and open folds (`open_throat_m2`,
`open_folds_m2` in the airway card). The acoustics of the tract keep the
shape the player holds: in an independent model of this airway, opening
it changed a breath by up to 3 dB in a third octave and 0.5 dB overall.
A player without a resolved airway keeps the noise source behind the neck.

Add `--raise` before `--posture` to carry each of the six plate fingers
clear of its key while the score gives it nothing to press. The hand
moves the pose about which the finger's two tendons balance
(`flexion::Press::withdraw`), at up to 0.25 m/s and 8 m/s². The finger
follows through its own inertia, ligaments and damping, so its height is
an output. It goes 8 mm up for a wait of 0.3 s or more, less for a
shorter one, and starts back so as to rest on its key 0.15 s before the
next press. Heights and pace are assumed. No measured height of a
woodwind player's waiting fingers was found. Without the flag every byte
is as before. With it, over 30 s of music each of 147 presses reached
half travel in the same probe row, and no 100 ms of the outlets' summed
flow changed by more than 0.16 dB. The little fingers and the thumb stay
on their touches. G1 solves the resting height in `fs-biomech` from the
moments alone. G0/G3 here check that a raised finger moves no pad and
closes its key within 0.5 ms of one that never left.

The geometry from `oboe_init` continues after the port triples with the
number of receivers, room sound speed (m/s), receiver pairs (m along
the axis from the bell, m towards the keys) and each hole centre in
metres from the reed. The four positions are illustrative choices.
`oboe_listen(i)` selects one of them without restarting the player.
Zero retains the original axial reference. The browser starts above
the keys. Each position uses its own source distances and directional
bell filter. Its leading window is 1 ms on all clocks (G1 checks the
38 cm limit). Changes allow 384 frames for propagation and filter
history and blend over 128 frames. During a transition the latest
requested position waits. No path is lengthened in flight. Positions
and delay lines are allocated at setup. Movement between positions
is a microphone switch, with no Doppler or room feedback claim.

Each packet starts with 128 selected microphone samples at 20 Pa full scale.
After those come 119 acoustic probes, nine groups of five mechanical
probes (tip and key travel in m, contact and tendon force in N, passive
torque in N m), then 16 oral and thoracic readings. One height per key
serves the fingertip and the air: a cup rises half the radius of its
hole, at least 1 mm, and the chimney opens by the same lift. Two slots follow
for intake (m³/s) and corner gap (m), zero on the live audio thread.
The final four report lateral cheek motion (m), mean net expiratory
flow (m³/s), recoil and pressure error (Pa). Read the optional
groups only with their corresponding model enabled. Probes describe
the last frame written. The room is computed once outside the audio
callback. Device throughput, intonation and freedom from dropouts depend
on the playing gesture and host.

The relative opening of the two blades is one coordinate. The effective
mass and stiffness on the card already include both blades. The same area
projects pressure and swept volume. A player may move the effective lip
load between the two card endpoints. Mass, stiffness, modal area and
damping ratio interpolate over the corresponding lip travel at up to
10 mm/s. Attaching mass takes momentum from the existing vibration.
The player can do work through changes in stiffness and preload. This is
an estimated mode projection, without an energy claim for changing modes.

Forward jet flow Q recovers Cₚ ρ (Q/S)² / 2 in the staple. The nonlinear
pressure residual and its derivative include this term. Backflow has no
recovery. A negative gap represents contact compression. The column sees
23 active ports, numbered from the tip. Each short chimney resolves its
half-length transit locally under a held bore pressure and returns the
average flux to the column. The padded array slot carries no branch.
Outer pressure feedback between holes, barrel pull, side rails, the single
reed beam and the single reed facing are incompatible with this profile.

The opt-in `profile::CONSERVATOIRE_WET` card estimates unequal closing
across the slit. Write h for signed clearance, u for a uniform coordinate
on [−1, 1] and a for one tip gauge (60 µm). The flow law sees the mean
positive part of h + au. Its derivative is the fraction of unseated width.
The contact law sees the mean **squared** negative part, multiplied by
the contact stiffness and max(0, 1 − χ dh/dt). This follows the unilateral
Hunt–Crossley convention of fs-dcontact. χ = 1 s/m is an estimate. The
contact contribution relative to the elastic force can only remove work.
This is a mean aperture model, with no resolved vortices or independently
moving corners. The pressure iteration uses the implicit response of
contact, including its changing extent and velocity term.

The fine-grid live player and the native `--player` option take the
equal-area lift of each cover as its nominal stop (half the hole radius,
with a minimum travel of 1 mm for small vents). They also call
`Description::yielding_pair`. For two identical deformable edges in
series, each carries the full reaction at half the local indentation and
half the approach speed. In relative coordinates that divides the
quadratic contact coefficient by four and χ by two. The 60 µm reference
indentation per edge is an estimate. Neither the free clearance nor the
pressure area changes. G1 checks the stack against the force balance of
two opposed valve gaskets, including unloading and separation. The earlier
unloaded cover and single yielding surface remain available to reproduce
the other performances.

`slot` owns the geometry of a slot whose rims do not meet all at once.
Across −1 ≤ u ≤ 1 the clearance is

    g(u) = h + a u + (b + s h)(1/3 − u²)

for mean clearance h, tilt a and bow b (m) and yield s. A tilted rim
meets its seat from one end, a bowed one at both corners first. The bow
carries no mean, so h keeps its meaning. A warped door seal, a cupped
flap valve, a purse seated at its corners and a pair of curved leaves are
instances. The opening is the mean positive part of g, its slope the
mean of dg/dh over the open width. The contact force follows from the
quadratic edge spring by virtual work, so it averages g₋² dg/dh. All
integrals are exact between the roots of g. G1 checks a warped seal
against midpoint strips, a half-shut flap against its closed form (two
thirds of the crown) and a purse that shuts everywhere at once.

`Description::arch` opts a pair of leaves into that shape. Their corners
just touch at rest, so s = 3/2 − κ and b = κ h₀, where the lips set the
rest clearance h₀. Lips that press the leaves together flatten the arch.
Of a closing driven by breath, a share κ stays behind as arch. The four
published clearances of one cast reed (Almeida, Vergez & Caussé 2007) in
an independent orthotropic shell calculation give κ = 0.57, 0.49, 0.40
and 0.26 for corners 0.4, 0.5, 0.6 and 0.75 times as thick as the centre.
`CONSERVATOIRE_SOAKED` takes κ = 0.565: corners 0.06 mm under a 0.10 mm
centre, one of the four tip templates that one maker of profiling
machines sells. It was chosen by ear among those four. No gauge reading
of this reed's tip stands behind it. The arch replaces the 60 µm tilt on
that card only. `None` keeps the former slit, and a straight reed gives
the same bytes as before.

Friction in a bowed slot sees the clearance where the air is, not the
mean: laminar loss goes with the height √(∫g³/∫g), which is h for a
parallel slit.

`Description::lips` is how much of the tip is inside the mouth, in m, for
an easy and a firm embouchure. The lips then load the leaves with the
mass and the drag of living skin shaken by a patch of that size
(`fs_biomech::vibration`, Oestreicher 1951). Support interpolates between
the two. `None` keeps the two loads that the card carried before. The
soaked card lets 2 mm of the tip into the mouth for the easy bite and
3.2 mm for the firm one. Its skin was measured in vivo on the thigh at
200 to 400 Hz. Forearm skin from the same study leaves the highest notes
barely speaking, which is why the thigh was taken. No measurement of
lips at these frequencies was found.

For a moving tongue, the solved tip load also obstructs the channel.
Let δ be the tissue indentation from the unilateral contact spring,
ℓ the channel length and R half the tongue width on the airway card.
At transverse distance x from the centre, subtract
max(0, δ − ℓ − x²/(2R)) from the skew slit before taking its positive
part. Both the mean opening and the fraction still open are integrated
analytically. The pressure iteration uses the latter as the derivative
at fixed tongue position. Side leakage can persist after first contact.
G1 checks these two integrals against midpoint strips on a valve with
a rounded plunger. The circular tip, its alignment and the distance to
the channel exit are estimates. This does not resolve the wet contact
patch, saliva film or tongue shape of a particular player.

Above the second lip load the player may advance the effective clamp by
up to 1.5 mm along an estimated 11 mm scrape. For remaining length
fraction λ, mass and projected area scale by λ and stiffness by λ⁻³.
This is a rectangular cantilever estimate. Support units above 1 denote
mm of additional shortening. The actuator slews in control space at the
same rate as between the card endpoints. An optional fractional key
stroke goes through the same travel law as a full stroke. Each subsequent
gesture clears that limit.

`CONSERVATOIRE_CAST` replaces the first 69 mm of the wet profile with
approximate area and width readings from the [Almeida, Vergez & Caussé
mould, Fig. 14](https://arxiv.org/pdf/physics/0607011#page=9). The last
station joins the authored socket at 72 mm. The air stores the actual
frustum volume. An ellipse of equal area and observed width determines
steady viscous drag and the boundary layer perimeter. Between those
limits the scaled circular diffusion spectrum is an approximation.
The jet expands into the first measured area (2.5 mm²). Its equivalent
radius also enters the Strouhal scaling of the fluctuating pressure.
`CONSERVATOIRE_SOAKED_SPLIT` holds the same geometry and blade stock
but uses the earlier 2.669 mm split radius for this source alone.
Neither the circular mixing length nor the borrowed duct noise curve
has been validated for a flattened double reed.
`CONSERVATOIRE_SOAKED` also substitutes density, longitudinal modulus
and axial loss from the Obataya soaked strip card. The arch retains
its transverse modulus and loss. Lip mass and resistance are unchanged.
G0 checks the section limits. G3 compares the isolated changes and a
sounding A. This combines different specimens and estimates. Neither
profile represents measurements on a complete playing oboe.

The two optional metal cuts use the PX 0314 material card. Their
projected mass replaces only the bare cane contribution. The lip mass
and lip resistance remain, as do the effective pressure area and imposed
actuator motions. The flat bending and curved shell contributions use
different wet moduli. The foil cut matches mass and static stiffness,
without matching loss or channel length. This is a material sensitivity
study. The default wall remains rigid.
There is no claim about yield, manufacturability or a measured gold oboe.

Native `Voice::sleeved` couples an open-ended pressure vessel to the
interior gas nodes. The orthotropic Lamé shape sets the compliance and
the inertia referred to the inner face. A lossy radial oscillator per
band feels the mean pressure over a substep. Its change in swept volume
enters the same pressure update, including the thermal histories. G1
checks lossless energy exchange against a sealed charge and isotropic
static expansion. G3 changes only the vessel material and observes the
valve and microphone. This is a small-motion estimate. It omits axial
bending, holes through the rings, external radiation from the solid and
keywork loading. The first and last pressure boundaries stay fixed.

For `partita`, append `--wall wood` or `--wall gold`. The turned profile
is shared with the display. The staple holds the first 72 mm rigid.
The additional `.wall` track starts with the four ASCII bytes of the
material name, then 64 little-endian float32 radial displacements (m,
positive outward) at 60 Hz at the ordinary pressure taps, zero at fixed
taps. The blade choice remains independent of the barrel.

On the native fine grid, `sample_observed` calls a read-only observer
after every accepted substep. It reports the reed and inlet pressure.
The last of six observations coincides with the returned audio frame's
reed state. If a later substep fails, discard the entire frame just as
for `sample`. The G5 regression compares two voices for 4,800 frames,
including all 24 outlet fluxes, power and microphone. The first E study
checks the decimated overlap independently at packaging.

Each sample reports three mean powers in watts, even when the individual
outlet fluxes are not recorded.
They average the six native products of the blade pressure force and
velocity, inlet pressure and net inflow, and negative damping force and
velocity. The signs denote work on cane, work on air, and positive loss
respectively. These are local probes. They omit the player, stored energy,
contact losses, tract, radiation and internal dissipation from the balance.

The optional outlet observer applies the receiver's sampling aperture to
each volume velocity. In the native audition example, each source drives
its own image paths. The room has no feedback to the instrument. The
pressure heard here is an audition estimate. It cannot support a claim of
pitch accuracy throughout the register, measured timbre, or equivalence to
the offline DG duct. See [the Bach performance](../../data/instruments/phrases/bwv1013.md)
for the geometry, assumptions, comparisons and reproduction commands.

## Conformance tests

Run `cargo test --lib` here for geometry and flow invariants (G0), numerical
and acoustic comparisons (G1/G2), and control changes (G3). The browser tests
in `apps/instrument-lab/tests/clarinet-live.test.mjs` exercise the distributed
Wasm, including repeatability (G5). After changing Rust, rebuild from here
and test the actual browser asset.

Also run `cargo test --features fine-grid --lib` for the double reed.
G0 checks the staple pressure balance and silent controls. G2/G3 compare
the first two passive resonances under two vent states against separate
fs-duct tables with a 25 Hz tolerance at both resolutions. A speaking
test checks radiated E5 and blade contact. G3/G5 check attack history
and bit-identical microphone output with and without source observation.
G0 checks the partial slit against strip quadrature, its incremental
response against differences and the contact power sign. G3 checks
partial key travel, command refusals, extra clamp range and damping.
The performance packer also checks vented and plugged histories against
one another using the microphone after the solve.

```sh
CARGO_BUILD_JOBS=1 cargo build --lib --target wasm32-unknown-unknown
BINARYEN_CORES=1 wasm-opt --all-features --strip-debug --strip-producers \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/debug/fs_wind_live.wasm" \
  -o ../../apps/instrument-lab/src/clarinet/wind.wasm
node --test ../../apps/instrument-lab/tests/clarinet-live.test.mjs
```

The playable clarinet's `src/clarinet/wind-grip.wasm` is the same library with
the compiler and `wasm-opt` flags of the live oboe below and without its feature.

Build the live oboe separately. The site builder bundles the module from
`apps/instrument-lab/src/oboeLive.wasm`. Test each audio path on the built
site with `node tests/oboe-live.mjs SITE_DIR chromium direct` from the app
directory, substituting `webkit` and `buffered` for the other combinations.

```sh
RUSTFLAGS="-C target-feature=+simd128 -C debug-assertions=off -C overflow-checks=off" \
  CARGO_BUILD_JOBS=1 cargo build --lib --features five-substeps --target wasm32-unknown-unknown
BINARYEN_CORES=1 wasm-opt --all-features -O3 --strip-debug --strip-producers \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/debug/fs_wind_live.wasm" \
  -o ../../apps/instrument-lab/src/oboeLive.wasm
```

## No-claim boundaries

The browser's 4C listening example uses the Y250 hole survey, seated
barrel, 4C section estimate, Forestone beam at 0.40 mm and a fixed Raised
vocal tract. The ten MIPCAT clips include two excerpts, three people and
second performances by two of them. The voicing was selected after
examining attacks in the second excerpt. No parameter follows a pitch
target. Repeated notes are not independent players or a blind test.

MIPCAT gestures use slow breath pressure and estimated lip motion. The
separate laboratory pressure traces and stand microphone are comparisons
only. The players used other equipment. These checks establish neither
matched timbre nor pitch accuracy on every fingering. The model omits shell
vibration and key impact sounds and does not reproduce the offline solver
or its full performance language.

The player evaluates the two recorded control curves at the midpoint of
each 144 kHz step using their original 40 Hz knots. Key and contact changes
split the 128-frame packets at 48 kHz frame boundaries. The 5 ms force
ramp ends at the last estimated contact. Gap and lip travel limits still
apply. G1 checks the control integrals and G3 checks that additional packet
splits leave both the waveforms and the probe readings unchanged.

## Duduk

`profile::duduk_player` (fine grid) advances the straight double reed,
ten vents and the supported grasp together. A command requests muscle
targets. Open bits and optional partial travel are converted to actual
clearance by the fingers, sprung key or knee. Every 12 audio frames a
player step consumes the preceding mean blade opening and vent loads.
The column receives interpolated lifts. The two lips act on one relative
blade coordinate. A shunt on the last oral volume exchanges air with a
finite cheek reservoir. The posterior seal can disconnect the oral duct
while a separate, estimated nasal inflow replenishes the breath budget.

The tongue applies the reaction after contact with the blade. A paired
lung model limits the delivered pressure. The glottal flux spends the
breath, so discharging the cheeks during a seal does not spend it twice.
G3 checks the delay to contact, loss of pressure, continued oscillation
during a refill and silent recovery. Exhaustion alone cannot start a rest.
Two fixed microphones also receive the delayed nasal jet. The room can
observe its equivalent free-field volume flow via `Player::nasal_source`.
Its compact position at the inlet and the use of the shared intake duct
as a proxy for the nasal passages are estimates.

`Player::observe` exports 140 values in the order and units specified
on that method. The last twelve cover the tongue, jaw, tooth loads and
respiratory state. The browser entry point `duduk_open` sets up the low
E player. `duduk_play` steps a whole block. `duduk_span` accepts contiguous
nonempty intervals [start, end) within it, with additional cheek, seal
and inspiration controls. Only the call ending at frame 128 publishes
a complete block of 128 microphone samples (2 Pa full scale), 128 inlet
pressures in Pa, 128 gaps in µm, then one snapshot of 6 reed, 96 duct,
140 player and 41 airway values. Copy before the next call. A null
pointer signals failure. Between blocks, after release, `duduk_rest`
accepts 0–8 seconds of silent respiratory recovery and returns one on
success or zero on refusal. It does not synthesize the skipped samples.

`Player::set_bridle` accepts the unloaded slit in metres. Its Wasm
counterpart `duduk_bridle` accepts µm after `duduk_open`, returning one
on success or zero without changing the setting on refusal. The trial
spans 270–330 µm. The bridle shifts the reed spring's rest position
independently of the player's muscle targets. G3 compares two openings
under the same breath and lip commands. G5 checks rejection and replay.
The scale is an assumed adjustment range, with no calibration to the
position of a real bridle.

The [performance notes](../../data/instruments/phrases/duduk.md) distinguish
the published A geometry, authored low E and 14K material experiment.
The reduced player assumes two degrees of freedom per digit, fixed palms
and estimated tissue and muscle parameters. No claim of anatomical
validation, matched concert pitch, similarity to a particular performer,
or playability of the metal specimen follows from a successful run.

## Supported open holes and fixed mouthpiece

`direct-contact` enables `profile::player::bare` on the fine grid. A
supported two-hand grip takes six drill centres and radii, in metres from
the window, ordered from the foot. Zero bits request flexion. Each of
the six vents sees the clearance at twelve sites on its curved rim after
joint, tendon, web and contact loads. The same mechanism and shared
`fs-biomech` pulp layers underlie the keyed grip. Opposed thumbs adjust
their tendon demands for the changing forces, weight and balance. G1
checks normal force and pitch moment at rest for four grips. The tube is
constrained. Impulses between equilibria, axial support and wrist torques
are taken by the constraint. This is not a prediction of slip or fatigue.

In SI, call `Body::command` with signed effort and a tongue target in
[0,1]. `Body::gesture` accepts the same effort and closure and six
continuous extension demands [0,1] from foot to head. Zero and one are
the corresponding bit values of `command`. Demand drives flexion and
lateral roll. A half stroke need not vent half the area. G3 exercises
a gradual release and reseal of a vented handle with no air supply,
including refusal of invalid controls before changing the grip.
Initial seating runs for 200 ms without exciting the air. Call
`advance` once per 48 kHz frame, read the six `opening` values, integrate
the downstream duct, then call `exchange` with its actual windway flux in
m³/s. The jaw, lip and tongue contacts and grip update at 4 kHz. The duct
sees interpolated clearances and pressure after the mean tongue loss.
Inspiration enters at the lip corners and passes the moving tongue.
The two quadratic losses add in series. The slowly changing chest cancels the
leading compact mean-flow monopole. The fluctuating neck pressure is
retarded to the receiver. The model omits oral formants on expiration,
nasal flow, distributed chest radiation and acoustic traction on the pads.

For WebAssembly, `direct-contact` selects the player-only interface and
omits the other wind devices. Use `fine-grid` alone for their usual
exports. The player exports `body_init`, `body_command`,
`body_gesture` (six extensions, effort, closure), `body_advance`,
`body_port`, `body_exchange` and `body_pose` from an instance-local heap.
All exports are safe functions. The unsafe attributes only assign names.
The host owns cancellation at 128-frame boundaries. It copies 16 rows of
144 floats per block and checkpoints both WebAssembly heaps. Columns
0–79 are ten groups of eight digit readings. Columns 80–97 hold oral and
airflow probes, 98–117 are spread and seat bits, 118–127 are adjacent
loads, 128–137 are respiratory measurements and controls and 138–143 are
actual vent openings. G0 checks air balance and tongue closure. G3 opens
each vent in turn and G5 in the application replays the whole state.
Results describe an estimated adult, with no subject-specific validation.

## A single leaf on a flaring column

`profile::curved_setup` loads a 24-port design. Its single leaf permits
1.8 mm of additional support travel on the 11 mm span. This stop is a
rehearsal estimate for the upper register. The same cantilever projection
applies as for the 1.5 mm stop on the paired leaves. The mouthpiece preserves
the specified volume and exit radius. The two airflow directions at a
flap share the separated jet, skewed seat and transient air-column
boundary. Positive leaf motion opens the slit. The upper bite goes to the
fixed body and the lower lip changes the equilibrium opening. The
floating lever splits one actuator stroke in proportion to a selector's
travel. Bars move as far as the first common stop. These are rigid
constraints on displacements, with no independent force or loss model at
the joints. The metal experiment changes wall stock, key inertia and a
webbed leaf through its section properties. Its mechanical feasibility
and the acoustic contribution of ornamental hardware are unverified.

`profile::jacketed` in the native player solves the radial ring response
on the volume-equivalent section, starting after the mouthpiece.
`valve_performance` takes frame counts, open masks, Pa, m, N, lip support,
then optional tract posture and tongue clearance in m. A further
pair specifies a partly open port and its free stroke fraction (24, 1
for no limit). A new gesture clears the previous limit. With
`fine-grid`, `Performer::keyed` supplies nine contacts and the finite
respiratory reservoir. The player can time inspirations by appending
suction in Pa and an area ratio, followed optionally by nine clearances
in m. These set how far free fingers lift off their touches. The linkage
and pad travel use the resulting contact loads. The reservoir refills
automatically in rests until the first explicit breathing command.
Subsequent rows without the pair retain the last breathing command.
In both the keyed field stream and the Wasm player, zero-based column
85 tracks the height in m of one mouth corner.

The optional `--column FILE` on `valve_performance` writes 229 little-endian
f32 values after each 48 kHz frame. Pressures (77 Pa values) span the
line from inlet to bell inclusive. The 76 axial flows (m³/s) and 76
wall displacements (m) lie halfway between successive pressure stations.
Rigid segments report zero displacement. Each flow is the mean of the
two adjacent mesh faces, staggered half an internal step behind pressure.
At a side branch the two flows need not coincide. Use the same centres
in the 500 Hz field file and the interactive flow packet. These are
instantaneous samples. They are not bandlimited for downsampling.

The optional outlet stream in this configuration is 24 chimney
flows, bell flow and inspiratory flow in m³/s, at 48 kHz. The coarse
fixture without this feature lacks the respiratory channel and is only
for diagnostic trials. The matching `valve_room` observer
uses the same curved axis and gas outlets. A stereo pair reports Pa.
Propagation is one-way. Each observation is independent of the choice
of listener. These standalone examples bound work per input row (1 frame to 60 s) and
per overlap-add block. The caller controls the run duration.

The `curved_duct` tests exercise pulse decay, measured low-frequency
impedance peaks, work on the leaf, stop geometry, unforced decay,
replay and material sensitivity. The comparison to a measured straight
soprano has a 6% envelope for those six peaks. No bound on playing pitch,
level or timbre follows from that test.

The optional `valve-player` Wasm interface advances the nine contacts,
respiratory boundary, reed and duct for 1 to 128 frames per call at
48 kHz. It returns a direct microphone in Pa, the last mechanical and
column state and a tip trace, with optional flow at the 25 outlets.
See `src/SAFETY.md` for the packet layout. The audio column has rigid
walls and a direct listener. The thorax draws during rests, including
time asleep reported once via `valve_rest` after pressure falls to zero.
The `valve-interactive` Wasm build reduces 304 cells and six substeps
to 152 and three. An explicit `five-substeps` retains 304 cells.
On the same grid and binary the same gesture times give identical audio
across probe choices and block subdivisions. There is no claim of
sample equality between grids or a guaranteed device deadline.

The optional stereo observer in `src/receiver/field.rs` consumes the 25
individually bandlimited flows, excluding mouth intake. Its two
pressures (Pa) supplement the direct microphone. Generate the paths with
`valve_room salon stalls --paths impulses.f32` for a pair 2.30 m in front
of the player, spaced 170 mm. The little-endian f32 file holds 25 consecutive
responses at the left ear then 25 at the right, each sampled at 48 kHz.
The first 256 samples of every response must be zero to allow for the
partitioned computation. `valve_listen` accepts the paths only before
the first span. Drain the responses before reporting sleep. The
single-bell test checks the delayed volume derivative at each ear and
exact preservation of the direct signal.

## Folded duct and opposed blades

`profile::folded` lowers the [joint profile, ports and material
estimates](../../data/instruments/geometry/bassoon-folded-v1/NOTES.md).
Distance along the centreline is the wave coordinate. The return bend
and the crook also place the individual outlets in the listener's frame.
Branch orientation affects propagation to the listener. Curvature losses
and deformation of the whole assembly under its own weight are outside
this model.

The native `folded` example uses `fine-grid`, a 288 kHz clock, 304 cells
and moving rings. Each request contains frames, open port bits, respiratory
effort (Pa), opening (m), tongue force (N), lip support and index finger
travel fraction. The optional final fields are inspiratory suction (Pa),
corner area fraction and ten unloaded finger clearances (m). The reference
channel models reattachment and dissipation after an abrupt expansion.
`--free-jet` retains the earlier inlet for comparisons. The `--capture`
files give aperture and source samples at 48 kHz, onset substeps at 288 kHz
and 240 mechanical and acoustic snapshots per second. The separate room
example propagates 26 sources per ear, with no feedback to the player.

The native example enables `Performer::radiating_intake`. Other players
retain their original load. Use `--inertive-draw` to replay the earlier
folded performances. The internal end of each opening retains its
0.85-radius correction. The exterior uses the same passive shunt
inertance and resistance as a radiating side hole, for one disk with
the combined area. This assumes in-phase flow into a plane baffle.
The midpoint solve includes the reaction of the exterior gas at every
substep. Increasing inertia entrains stationary gas. Decreasing inertia
sheds it at the current velocity. The ventilation grille test checks
the leading terms of [the baffled piston impedance, Eq. 3.36](https://jontalle.web.engr.illinois.edu/uploads/537.F18/Book/chapter3.pdf#page=8)
and passive throttling. This is a compact-source approximation. It
omits diffraction at the head and resolves neither slit shape nor
individual directions at wavelengths comparable to the mouth width.

`folded-player` exposes a second host for the same contacts, upper airway,
valve and bore, with a rigid wall, automatic draws of breath at rest
and a direct microphone in Pa. The 25 instrumental paths terminate at
the centre of the stalls pair. The breath intake has no separate radiating
source here. The gold change therefore affects blade and key dynamics,
without a change in wall compliance. See [the packet layout](src/SAFETY.md).
The last 200 output frames supply power and RMS probes independently of
span partition. A successful span integrates 1 to 128 frames at 48 kHz.

`folded-interactive` on Wasm selects 152 cells and 144 kHz, unless
`five-substeps` selects 304 cells and 240 kHz. On these grids the shortest
vent admits a synchronous step with cΔt / length ≤ 1/√2. A zero-input
test checks decay after an impulse in the two short closed branches on
all three grids. No statement of exact playing pitch, equivalence between
grids or real-time execution on every device follows from this check.
