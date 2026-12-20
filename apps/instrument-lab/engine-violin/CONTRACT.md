# Playing Il Cannone live

Open the built `Play-Violin.html` in a current browser. Sound starts on the
first gesture. Hold Z for the low open G. Z X C V B N K comma plays G major.
Q starts the second octave. Piano keys show the shortcuts. Try two strings
at once. Press Escape or All off to lift every bow. The release rings out.

On the fingerboard, drag along a row to change the stop. Slide gives continuous
pitch control. With a keyboard, hold one key while pressing another on the same
string to connect the notes in Slide mode. The last key on a string wins.
Releasing it restores a key still held underneath. A tap asks for at least
60 ms of bow travel. Pressure, dynamics and vibrato change during a note.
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
at build time to point both return links to a companion Chaconne studio.
The page embeds its audio worklet, Wasm, model coefficients and drawing.

## What is computed

One AudioWorklet owns the Wasm instance for the entire instrument. Each
48 kHz output frame costs two 96 kHz steps. A note sets a stop in semitones
and starts the player's travel. A finger changes the propagation length.
The bow hand reverses at the ends and varies contact station by 1 mm for
100 mm of travel. These are performance choices. The frequency, force and
phase of the vibration emerge from the coupled delay lines and bridge.

Each string carries transverse motion on both sides of the contact and
through the bridge to the tailpiece. A second pair of waves carries twist.
The contact uses the studio's thermal friction law at one point, with 36
heat states per medium. A symmetric three-tap filter and end reflection
factors approximate string losses. The afterlength is 55 mm. Tangential
bridge loads and velocities are simultaneous at all four notches, using a
precomputed 4 by 4 inverse and 178 modal histories. A half-band filter
decimates the loads. Separate unnormalized stereo Web Audio convolvers map
these loads to pressure at the Concert front pair. The kernels are calculated
from the assembly and room reflections through order 32. Cutting the response
at one second omits less than three parts per million of its energy per channel.
Playback uses 2 Pa full scale. It has no automatic gain control.

The binary card begins with 4 by 10 little-endian doubles from
`violin.instrument(True)` and 178 by 6 from the assembled modes. The
remaining data is four stereo paths of 48 kHz floats, channel-major.
The worklet copies only the first 8,864 bytes into Wasm. Each of four output
rows has space for 128 force samples (N), then length fraction, draw speed
(m/s), normal load (N), hair position (m), contact distance from the bridge
(m), rosin temperature rise (K) and final force (N). After two seconds of
unbowed decay the solver clears its histories and sleeps. The convolvers
finish their remaining tails. The display can drop packets independently.

## Limits and checks

This is a separate live model for the wood violin with the solid steel E.
The independent bows permit combinations one ribbon cannot reach. It omits
the studio's distributed hair mechanics, string bending dispersion,
second transverse polarization and two-edge contact. A high pressure or
rapid shift can excite a different register. The outline and sound holes
come from the Il Cannone scan. The live drawing shows controls and solved
probes schematically. It does not reconstruct plate deformation.

The tests exercise the shipped Wasm for finite output, sympathetic
reactions, tail and restart (G0), spectral response to finger changes
(G3) and exact repeatability under different block sizes in one runtime
(G5). The timing diagnostic covers the solver and excludes Web Audio
convolution, output buffering, hardware and display. It cannot certify
an audio deadline on another device or equivalence to the studio render.
