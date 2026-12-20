# Playing Il Cannone live

Open the built `Play-Violin.html` in a current browser. Sound starts on the
first gesture. Hold Z for the low open G. Z X C V B N K comma plays G major.
Q starts the second octave. Piano keys show the shortcuts. Try two strings
at once. Press Escape or All off to lift every bow. The release rings out.
Hold Shift while pressing a note to prefer the lower of two available
strings. Try B for open D, then Shift+B for D seven semitones up G.

On the fingerboard, drag along a row to change the stop. Slide gives continuous
pitch control. Near the nut, vibrato narrows to fit the remaining travel.
A held piano key keeps its string when another string becomes free.
With a keyboard, hold one key while pressing another on the same
string to connect the notes in Slide mode. The last key on a string wins.
Releasing it restores a key still held underneath. A tap asks for at least
60 ms of bow travel before release or return to a held key. A new press
or All off takes priority. While sound starts, each string remembers its
latest tap and the held key underneath. Cancelling a touch or crossing
to another row releases that finger without extending the stroke.
Pressure, dynamics and vibrato change during a note.
Drag right on the violin for speed and up for pressure. Arrow keys do the
same while playing. Sliders keep their normal keyboard behavior.

## Build in apps/instrument-lab

Use a fresh output directory, the existing Chaconne shell basis and the
`beam_elements` executable used for the Concert violin. The Python step uses
the same offline assembly tools as the studio. It requires NumPy and SciPy.
Only the build needs these tools. No performance, score or microphone
recording is an input.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export BEAM_ELEMENTS=/path/to/beam_elements
export CARGO_TARGET_DIR=/path/to/build
cargo build --manifest-path engine-violin/Cargo.toml --release --locked -j 2 --target wasm32-unknown-unknown
python3 -B tools/violin_live.py /path/to/cannone.bin "$CARGO_TARGET_DIR/coefficients.bin"
node tools/build-violin-live.mjs "$CARGO_TARGET_DIR/Play-Violin.html" \
    "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/violin_live.wasm" \
    "$CARGO_TARGET_DIR/coefficients.bin"
VIOLIN_LIVE_PAGE="$CARGO_TARGET_DIR/Play-Violin.html" node --test tests/violin-live.test.mjs
```

The page can also be served over HTTPS or localhost. Set `VIOLIN_STUDIO`
at build time to point all three return links to a companion Chaconne studio.
The page embeds its audio worklet, Wasm, model coefficients and drawing.

## What is computed

One AudioWorklet owns the Wasm instance for the entire instrument. Each
48 kHz output frame costs two 96 kHz steps. A note sets a stop in semitones
and starts the player's travel. A finger changes the propagation length.
The bow hand reverses at the ends. Light pressure takes the bow towards
the fingerboard. A heavier hand and a shorter speaking length bring it
closer to the bridge. The centre stays between 18 and 42 mm out, with a
further lower bound of one twist round trip per sample at the near edge.
These are performance choices. The frequency, force and
phase of the vibration emerge from the coupled delay lines and bridge.

The hand catches the string, eases off and draws faster through the
middle of the hair. On a held note the arm settles over the next second
to save hair for a longer stroke. The contact load anticipates the speed
by 32 ms.
As in the Concert hand plan, the strings share up to 2.3 N of hand load.
The nominal speed scales with the inverse square root of the number of
active draws to share the hand's kinetic energy. On two strings the player
then favours the upper voice. One moving wrist drives vibrato. The finger
approaches a fresh stop from below over 45 ms. A connected slide follows
the finger directly. These gestures are choices for the interactive player.

Each string carries two transverse polarizations on both sides of the
contact and through the bridge to the tailpiece. Another pair of waves
carries twist.
The transverse paths approximate the low-frequency travelling root of
μω² = T k² + EI k⁴ with allpass sections. The phase matches through
cubic order. The delay lines give up the time spent in the sections.
The 55 mm G afterlength includes the Concert brass sleeve. Its 34 mm
position and fixed-end C♯5 tuning are fitted setup choices from
`violin.py::wolf_weight`. The mass scatters waves on both sides.
Those settings have no claim to be measurements of Il Cannone.

Two strips each carry half the ribbon mass and two viscoelastic elements
between frog, contact and tip. Hair properties come from the studio's
Pitteroff–Woodhouse card. Two Gauss points span the 10 mm ribbon.
The player varies the pressure distribution from a linear ramp towards
the fingerboard to an even split. The normal reaction of the moving hair
can vanish during separation. The hand load in the display is the applied
force. The friction solve uses the actual normal reactions.

Each point has its own slip branch and 36 thermal states per medium.
Twist crosses the ribbon within one solver step. A coupled solve keeps
that immediate response, rejecting the block if the two tractions fail
to agree within 64 iterations. Rosin rise is the load-weighted mean.
A symmetric three-tap filter and end reflection factors approximate string
losses. Tangential and normal bridge loads and velocities are simultaneous
at all four notches, using an 8 by 8 inverse and 178 modal histories.
A half-band filter decimates the loads. Eight unnormalized stereo Web Audio
convolvers map these loads to pressure at an ORTF pair on the high stand
1.6 m from the violin. This placement comes from the Concert microphone
trials and differs from the studio's 1.85 m front pair. The kernels are calculated
from the assembly and room reflections through order 32. Cutting the response
at one second omits less than three parts per million of its energy per channel.
Playback uses 2 Pa full scale. It has no automatic gain control.

The binary card begins with 4 by 10 little-endian doubles from
`violin.instrument(True)` and 178 by 10 from the assembled modes. The
remaining data is eight stereo paths of 48 kHz floats, channel-major.
Regenerate the card when upgrading from the four-port version.
The worklet copies only the first 14,560 bytes into Wasm. Eight output
rows have 128 force samples (N) and seven probe slots each. The first
four carry sideways forces and length fraction, draw speed (m/s), hand
load (N), hair position (m), contact distance from the bridge (m),
rosin temperature rise (K) and final sideways force (N). The last four
carry normal forces and leave the probe slots unused. After two seconds of
unbowed decay the solver clears its histories and sleeps. The convolvers
finish their remaining tails. The display can drop packets independently.

## Limits and checks

This is a separate live model for the wood violin with the solid steel E.
Independent contacts permit combinations one ribbon cannot reach. The
live reduction replaces distributed hair flexure with a single moving
mass per string and approximates broadband dispersion. A high pressure or
rapid shift can excite a different register. The outline and sound holes
come from the Il Cannone scan. The live drawing shows controls and solved
probes schematically. It does not reconstruct plate deformation.

The Rust tests check wave energy in the changing allpass sections (G0)
and phase against the stiff-string root (G1). Browser tests exercise the
shipped Wasm for finite output, bow load, sympathetic
reactions, tail and restart (G0), spectral response to finger changes
(G3) and exact repeatability under different block sizes in one runtime
(G5). The timing diagnostic covers the solver and excludes Web Audio
convolution, output buffering, hardware and display. It cannot certify
an audio deadline on another device or equivalence to the studio render.
