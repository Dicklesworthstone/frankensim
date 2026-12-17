# Authored reed and duct performances

`fs_couple::render::schedule::reed::ReedPerformance::from_bytes` loads a finite
physical pressure phrase, not a synthesizer preset. It implements the shared
`PressureRenderer` interface and can be placed directly inside a
`DecimatedRenderer` or a heterogeneous `PressureEnsemble`. Retain that complete
object when resuming; extracting/reconstructing a bare voice would lose the
control, filter and finite-horizon contract.

## Inspect a fingering before rendering

From the repository root, compare two fingerings in the same air. Each command
writes one JSON object to stdout and creates no performance or WAV file.

```sh
desc=data/instruments/descriptions/bassoon/description.tsv
music_render instrument "$desc" --impedance d2 20 620 1201 293.15 101325 1
music_render instrument "$desc" --impedance c3 20 620 1201 293.15 101325 1
```

After the fingering, supply the lower and upper frequencies in Hz, sample
count (3–8193, inclusive endpoints), temperature in K, static pressure in Pa
and subdivisions per cone (1–16). The sweep allows at most two million
segment-frequency pairs. A subdivision count of 1 uses the performance
card's stations, bore radii and binary hole states. Higher counts split each
linear taper at equal distances to check the loss integration. They add no
measured stations. Descriptions with `chart.pitch_basis` set to `concert`
require the written and sounding pitches to agree and the key to be that
pitch in lowercase. This check also runs before performance cards are written.

`frankensim.passive-impedance.v1` reports the description, specimen, chart,
fingering source (null for a description-only row), open holes and solver
settings. Each sample contains frequency and the real and imaginary parts
of inlet pressure divided by volume flow in Pa·s/m³. `peak_indices` gives
zero-based indices of strict interior maxima of the sampled magnitude.
Narrow the frequency interval to resolve a peak more precisely.

By default every instrument uses the engine's compact chimney model with
independent radiation. Append `--described-holes` to apply the description's
linear tone-hole laws. For example, these two oboe fingerings differ only
at octave vent 3.

```sh
oboe=data/instruments/descriptions/oboe/description-conservatoire-v1.tsv
music_render instrument "$oboe" --impedance g4 200 1000 801 293.15 101325 1 --described-holes
music_render instrument "$oboe" --impedance g5 200 1000 801 293.15 101325 1 --described-holes
```

`hole_lengths` identifies the engine or Lefebvre–Scavone lengths after
per-note overrides. `open_hole_interaction` gives the TMMI parameters
or null for independent radiation. Mutual radiation requires an open hole.
`independent_fallback_indices` lists the zero-based samples where the coupled
solve gave negative input resistance and the solver used independent
radiation. Compare specimens with identical settings to isolate geometry.
The Python lowerer's `--compare-body` mode uses the default compact model
for both bodies. It omits the station field and its line ladder. Ordinary
single-body cards retain the corrections and ladder declared by the author.

Both passive modes keep uniform dry air, Bessel losses and a flanged opening.
They bypass the performance's gas fields, outlet, nonlinear orifice losses,
reed and player, and refuse `--gas-*` overrides. A passive peak does not
predict the played pitch. The modern bassoon above is an authored fixture.
The historical `description-d2.tsv` combines a Heckel body and a Grenser bocal
from different instruments. Its D2 is a stand-in transcription. The archived description
says C3 is unavailable. The current chart supplies an authored C3
reconstruction with its own source ID.

The historical bores fail the 2-cent source-resolution check. At 293.15 K
and 101325 Pa, restoring every other axial station shifted the first peak by
8.48 cents for bassoon D2, 31.91 for C3, 28.29 for oboe A4 and 40.36 for C5.
The test `passive_historical_station_ladder` retains the end stations, holes
and diameters reported at holes in all three runs. Run it explicitly with
`--ignored`. Increasing cone subdivisions cannot recover missing measurements.

## Source format

`reed-duct.performance` is a complete example. Header records are in this order:

```
frankensim-reed-performance-v1
audio 48000 4801 20000
ambient 293.15 101325 0
reed 0.0004 0.013 6000 0 0 0.35
listener_m 1
termination unflanged
segments 1
cylinder 0.0022 0.5
compile_limits 100000 1024
schedule
```

Follow the `schedule` line immediately with the exact canonical bytes of one
`GestureSchedule` blowing-pressure track. The example deliberately uses a
700 Hz control clock against 48 kHz mechanics, interrupted pressure ramps,
release, a second attack and final release. Existing pressure sampling is held
between control ticks; tick `k` applies at `ceil(k * mechanics_rate / control_rate)`.
Neither callback boundaries nor release reset the vibrating reed/bore state.
The track owns the complete mouth-pressure history. There is no additional
fixture attack envelope layered over it.

`audio` contains solver rate in Hz, source samples, and positive PCM full scale
in Pa. Rates are positive and at most 192 kHz; duration is positive and bounded
by both 600 seconds and 28,800,000 source samples. A separate observation clock
requires explicit integer decimation; it never changes these mechanics.
`ambient` is temperature in K, pressure in Pa and relative humidity in [0,1].
The shared moist-air owner's further domain limits apply.

`reed` contains rest opening [m], width [m], closing pressure [Pa], mass [kg],
stiffness [N/m] and damping ratio. Opening, width and closing pressure must be
positive. Mass, stiffness and damping must be nonnegative. Nonzero mass invokes
the existing implicit massive-reed/lay-contact dynamics; zero mass retains the
quasistatic aperture. Zero stiffness retains the existing derived-stiffness
convention. These are authored primitive parameters, **not** an identified reed
species, laminate or temperature-dependent solid material card.

An optional `slit_length LENGTH_M` record immediately after `reed` selects the
shared material-gas channel law. For example:

```
reed 0.0004 0.013 6000 0.00001 100 0.35
slit_length 0.0025
```

The length is the physical streamwise channel length in metres, supplied from
geometry; the example value is illustrative, not a measured clarinet reed.
The reed channel's separated-jet law (`ViscousSlit::separated_jet_from_gas`: van Zon, Hirschberg, Gilbert and Wijnands 1990,
eqs. 1-8; see CONTRACT.md) then gives the pressure drop at every trial opening and
pressure. It includes the moving reed's swept flow and lay contact in the same
sample. Both massless and massive reeds support this selection. The exact
regional or axial-field **inlet** gas supplies `mu` and `rho`, so composition,
temperature and static pressure changes propagate into the excitation as well
as the bore. The ambient default, first cell midpoint and exterior receiver gas
are never substituted for that inlet state. The CLI sidecar records the length
and actual inlet properties. Omitting the record preserves the inviscid path.

This is a quasisteady, laminar, two-dimensional law: a separated entrance that reattaches
at `S = 2 h`, a growing boundary layer, then Poiseuille flow, and below `L / h = 3` a jet that never reattaches
(flow 0.45 of the Bernoulli flow). It regularizes the small-gap flow, including nonzero flow below the
legacy Bernoulli pressure cutoff, but it does not supply unsteady channel
inertia, turbulence, or measured-instrument validation. Its step at `L / h = 3` is the print's, with no blend: choose
`LENGTH_M` at least three times the reed's rest opening, because a reed dwelling near `h = L / 3` chatters across the
step and the implicit contact solve can fail (a 1 mm channel on a 0.4 mm reed did).
The optional channel uses the shared strict root solver; fast-Newton mode
explicitly records a fallback rather than using the inviscid Jacobian.

An optional `staple_recovery C_P S_C_M2` record immediately after `slit_length`,
or after `reed` on a card without one, adds the double reed's pressure recovery in
the conical staple (Almeida, Vergez and Caussé 2007, eqs. 14-17): the flow follows
the slit law on the constriction drop `(dp)_c` (the viscous law with `slit_length`,
the inviscid Bernoulli law without it), the blade is driven by `(dp)_c` and not by
the total mouth-to-bore drop, and the bore input is raised by
`C_P (1/2) rho (q/S_c)^2`. For example, on a card with a slit:

```
reed 0.000357 0.0056 17720 2.2e-5 3464 0.114
slit_length 0.025
staple_recovery 0.8 4e-6
```

and on a card without `slit_length`, such as the oboe cards (Almeida's own model
neglects the viscous loss along the reed):

```
reed 0.000357 0.0056 17720 2.2e-5 3464 0.114
staple_recovery 0.8 4e-6
```

`C_P` is in [0, 1] and `S_C_M2` is the constriction area in m^2. **The two numbers
here are one measured reed's** (a ready-to-play natural-cane oboe reed, humid air,
masses added, no lips: `C_P` 0.8 on both pressure branches, `S_c` 4e-6 m^2), and a
card that uses them borrows them for another reed. The record needs a massive reed.
The law is singular where `C_P (S/S_c)^2` reaches 1, so it
refuses there and at a rest opening that is already there. `C_P` 0 is the original
law and changes nothing. It acts on the jet flow of a quasistatic measurement; it
is not a model of the moving reed's swept flow through the staple.

An optional `contraction C_C` record, immediately after `staple_recovery` (or after
`reed`), gives the reed jet a vena contracta on the inviscid law: the jet leaves the
opening with the area `C_c w h`, so the flow is `q = C_c w h sqrt(2 (dp)_c / rho)`
(the `rho U|U| / (2 (C_c w h)^2)` of `fs_phs::GapFlowLaw`, without its channel terms)
and the staple law takes `C_P (S/S_c)^2` on that jet area. The blade's swept flow is
geometric and keeps the full width. `C_C` is in (0, 1]; `1` is the original law and
changes nothing. The record needs a massive reed and a card without `slit_length`.
There is no default. **No printed value for a double reed is held**: the clarinet's
0.6 (Hirschberg) and the two-dimensional free-streamline bound pi/(pi+2) = 0.611 are
borrowed numbers, and a measured oboe area that was fitted without a contraction
(as Almeida, Vergez and Caussé's was) already holds whatever contraction there is.
The channel's unsteady inertance (`GapFlowLaw::inertance`) is not part of this record:
no printed effective length of a double reed's channel is held.

`reed-viscous-slit.performance` is a complete runnable demonstration with a
massive reed, the 2.5 mm illustrative channel (`L / h` 6.25 at the 0.4 mm rest opening) and the same pressure phrase as
`reed-duct.performance`:

```bash
cargo run -p fs-couple --bin music_render -- wind \
  crates/fs-couple/examples/reed-viscous-slit.performance reed-viscous-slit.wav
```

It retains the diagnostic `listener_m` observation and authored mechanics; it
is not a reconstructed or validated clarinet. Change `ambient`, add regional
segment gases, or edit `slit_length` to change the physical model through data.
The WAV and its provenance JSON must name new output paths.

`listener_m` is the distance used by the existing compact-jet observation.
`termination` is one of `closed`, `ideal-open`, `unflanged`, `flanged`.
Each of the declared 1..256 segments is one of:

```
cylinder RADIUS_M LENGTH_M
cone INLET_RADIUS_M OUTLET_RADIUS_M LENGTH_M
hole HOLE_RADIUS_M CHIMNEY_HEIGHT_M BORE_RADIUS_M OPEN_FRACTION
```

Radii and lengths are finite positive SI values. A hole must be narrower than
its stated main bore; opening is in [0,1], never silently clamped. Fractions
between zero and one use the existing open/closed admittance interpolation.
The first and last records must be axial segments. The same existing Bessel/TMM
reflectance owner handles the entire ordered duct. Its FIR construction,
passivity and low-`ka` radiation admission can still refuse a source. No cutoff,
loss model or fit tolerance is relaxed to accept supplied geometry.

`compile_limits` contains the allowed source visits (at most 16,777,216) and
stored controls (at most 262,144). Input is capped at 1 MiB, with at most 16,384
pressure events and 262,144 sampled control ticks. Counts are bounded before
count-driven decoding/compilation. Headers reject missing/extra/trailing fields;
noncanonical schedules and unsupported tracks refuse. Every command must start
by the last sampled control tick. A ramp may extend beyond the finite window;
its unobserved continuation is not fabricated.

## Observation and scope

`listener_m` selects the current `ReedBoreVoice` **bore-pressure plus compact-jet
proxy** with an empty plate bank. The physical bell/side-hole observation below
is a separate supported selection. Neither observation supplies a complete
instrument material reconstruction or a moving fingering mechanism.
The existing constructor's 5 Pa traveling-wave seed is
retained, not silently replaced with a new initialization law. Passive bore
filtering and structural/contact dynamics stay in their original owners.

### Independent room gas with open tone holes

Replace the `listener_m` record with the following records to use the existing
baffled microphone and an independently authored room atmosphere:

```
baffled_outlet 0 0 0.5 4 16 1000
exterior mixture 303.15 100000 mole 3 N2 0.7 O2 0.2 CO2 0.1
observer_law stokes-kirchhoff
termination flanged
```

The receiver coordinates are metres; the last three numbers select radial
rings, angular points and the observation band in Hz. The `exterior` record
uses the same gas-material resolver as the bore and must have the bore's
static pressure. Start from `reed-baffled-mixture.performance`, whose common
pressure is 100000 Pa, and edit only the exterior data to compare atmospheres.
`reed-two-medium-tone-hole.performance` supplies a complete example with a
partly open chimney, two internal gas regions and a third exterior state:

```bash
cargo run -p fs-couple --bin music_render -- wind \
  crates/fs-couple/examples/reed-two-medium-tone-hole.performance two-medium.wav
```

Open and partially vented `hole` records now support this independent exterior.
Each chimney keeps its own bore-region gas for propagation, internal junction
corrections, wall coupling and viscothermal loss. At its opening the shared
flanged radiation owner matches pressure and volume flow to the room gas,
including the internal higher-mode impedance. The same resulting hole load
changes reed feedback and the radiating volume flow heard by the microphone.
Closed holes remain sealed. Bell and hole propagation to the receiver use the
same declared room gas. No instrument-specific retuning or code change is
required for a material substitution.

This is linear acoustic matching across prescribed stationary gases, not a
simulation of breath mixing or airflow. Existing restrictions on mutual
coupling across different internal hole media remain. The piecewise regional
renderer supplies bell and hole pressure; the continuous gas-field observer
currently supplies bell pressure only. The existing flanged-aperture and
one-dimensional bore approximations remain, without a measured-instrument
accuracy claim. Native regressions check open and vented holes through reed
motion, physical microphone pressure, block-independent WAVs and sidecars.

Superposition with another source requires a physically compatible observation
and common time origin supplied by the caller; matching scalar units and sample
clocks alone cannot prove that. Keep this limitation when using ensembles.

The finite source refuses a request extending past its remaining physical
window before applying any pressure commands. Callback-shape admission also
precedes controls. Cancellation at the common WAV render boundary preserves
all source/filter history for exact continuation with the same objects. A late
physical failure retains the renderer's poison-on-failure semantics.

`tests/reed_performance.rs` compares the file adapter against direct physical
stepping with independent per-sample control application. It covers interrupted
ramps, release, callback partitions, massive mechanics, static hole/cone geometry,
a changed gas state, finite-window refusal and decimated cancellation/resume.
These are implementation regressions, not measured-instrument validation or a
real-time throughput claim.

## WAV and ensemble commands

Run the supplied phrase on its declared 48 kHz clock:

```bash
cargo run --release -p fs-couple --bin music_render -- \
  wind crates/fs-couple/examples/reed-duct.performance /tmp/reed-phrase.wav \
  --block 37
```

For a supplied higher-rate performance, add `--decimate`. The high-rate source
must already satisfy the existing full-band radiation/realization domain. For
example, doubling the mechanics rate of the supplied 2.2 mm-radius unflanged
bore without changing the physical source violates the low-`ka` load limit.
The regression's 96 kHz source explicitly supplies a 1.1 mm-radius bore instead;
no geometry is changed automatically. Noninteger rate ratios and incomplete
output intervals refuse. The declared window includes filter startup delay;
no truncated tail is normalized, padded or flushed after that window.

The same source can enter the existing file-driven ensemble:

```bash
cargo run --release -p fs-couple --bin music_render -- \
  ensemble /tmp/reed-and-plate.wav --full-scale-pa 20000 \
  --reed crates/fs-couple/examples/reed-duct.performance \
  --plate crates/fs-couple/examples/plate-mesh.performance --block 37
```

This command is a scalar-pressure composition example, not a claim that the
reed bore and plate exterior are one calibrated microphone. Source observation
compatibility remains the caller's responsibility. `--reed`, `--bow`, `--modal`
and `--plate` may be combined in explicit summation order. Every part must have
the same physical duration; the ensemble's scale is applied only after mixing.
The source's own PCM scale is recorded but is never used as a hidden gain.
The reed observation limitation is included in the part's provenance.

`wind` preserves the source scale; `ensemble` requires a separate explicit scale.
Both use the existing incremental PCM16 writer, clip counts and content hash.
Input/model/clock refusal precedes output creation, and existing WAV/sidecar
files are never overwritten. The old `music_render reed` fixture is unchanged.
