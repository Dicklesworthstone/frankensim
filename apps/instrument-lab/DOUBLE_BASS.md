# Double bass studio

Open [the studio](https://frankensim.org/double-bass/), choose a phrase and
press Play. Change seats during a note to hear the same motion from another
place. Under Contact, select one string and use Next change to find a release.
Each step moves one sample at 96 kHz. The hair can slip at its bridge edge
while the edge toward the fingerboard still grips.

For a two-hand example, choose **Two hands** below the player. It stops at
462.385 s. The upper E carries a stopped C while a second finger pulls the B.
Choose **Next change** to jump to the first zero of the pad force after
contact. Step back one sample to read both force components just before
release. Try **Three fingers** for a very different attack. The contact
graph shows 96 kHz data at these landmarks, 1 kHz away from the detailed
windows. The body and hands are drawn from 200 poses per second.

In **Power** select a string, then choose *Force × speed*. Both signs of
power occur at the same notch. Follow a single mode on the back in
**Modes**, then go to **Pressure** and tap a point on the outgoing wave
to read a direct pressure. The **Spectrum** view includes reflections and
changes with the seat. Pausing freezes the pressure field at one instant.

[Performance and model notes](../../data/instruments/phrases/martin-sonata.md)
describe the inputs, physical approximations and listening checks. The reference
audio stays outside the repository and build. The only music input to the
simulator is the [gesture score](../../data/instruments/phrases/martin-sonata.score).

## Play it

Open [Play live](https://frankensim.org/double-bass/play/), enable sound
and hold A for low E. Play G at the same time with Double stops on. The
arm rolls to a shared tangent and the two contact readings need not be
equal. Z and X shift the keyboard by an octave. The full range is E1 to B5
at concert pitch. MIDI uses the common input, gestures and held-key map
in `src/live`. [MIDI controls](../../data/instruments/descriptions/double-bass/midi.tsv)
are choices for the player. No pedal, pressure or other message controls a
gain. The Distance slider gives the open-string bow position in millimetres
from the bridge. On shorter stops the far limit moves toward the bridge
with the arm's reach and the space available below the finger.
Escape releases the hands. The instrument continues to ring.

**Let it ring** and **Catch the string** start the same single open E
from rest. After release, the spare fingers settle on all four strings
at 0.22 N each, over 120 ms. One waits four seconds and the other
160 ms. You can hear the touch itself and the room ringing after it.
The selected release also applies to further manual playing. For stopped
notes the last stop stays down for 800 or 40 ms before a 58 ms unload.
**Play the first call** restores the longer release and runs five seconds
of hand instructions from the opening of the performance.

The moving mechanism, modal bank, contacts and hands run in the browser.
The only pressure inputs are the front pair's eight unit-force responses
per ear, computed offline. At 48 kHz the live convolution retains 2.25 s
on wood and 7.25 s on gold, with less than three parts per million lost
in squared pulse energy per path including float rounding. This bound
applies to the impulse itself. A performance need not have that error.
The worklet keeps the full mechanical solve for twelve seconds after the
last key lifts. A fresh key restarts it if it was asleep.

**Record** starts from rest. **Finish take** provides a stereo float WAV
and a JSON log of received gestures on the same frame clock. Each sample
word of 1.0 represents 2 Pa. The recorder sits after the pressure responses,
before the output device. It cannot detect a device underrun. On this Mac
the five-second opening on both bodies matched a separate Wasm replay
and convolution to within 0.000001 relative RMS per channel. The local
Chromium runs also showed that concurrent load can interrupt live output.
Gold uses a larger audio buffer hint because the receiver tails are longer.

## Rebuild

Use a fresh absolute `WORK` directory on a large volume. Run each expensive
command separately, one numerical thread at a time. The build uses the project
Rust toolchain, NumPy, SciPy, FLAC and the studio's local Node dependencies.
The shell assembly and sparse eigensolve are offline development tools.
Start at the repository root.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=2 CARGO_BUILD_JOBS=2
mkdir -p "$WORK/bin"
timeout 1500 cargo -Zscript build --release --manifest-path tools/beam_elements.rs \
  -Zunstable-options --artifact-dir "$WORK/bin"
timeout 300 cargo build --manifest-path crates/fs-sliding-spans/Cargo.toml \
  --locked --release --example span_performance -Zunstable-options --artifact-dir "$WORK/bin"
timeout 300 env RUSTFLAGS="-C target-feature=+simd128" cargo build --release \
  --manifest-path crates/fs-sliding-spans/Cargo.toml --locked --lib \
  --target wasm32-unknown-unknown -Zunstable-options --artifact-dir "$WORK/bin"
python3 -B apps/instrument-lab/tools/double_bass_bridge.py "$WORK/bass.tsv"
timeout 3000 python3 -uB apps/instrument-lab/tools/tied_shell_scipy.py \
  "$WORK/bass.tsv" "$WORK/basis.bin" "$WORK/dry" \
  --card spruce=violin-spruce-norway-viala2020-shell \
  --card maple=violin-maple-sycamore-sonderegger2013-shell-laemmlein \
  --gas 1.2041474 343.2045 --edges 15 $(seq 300 300 6600)
cd apps/instrument-lab/tools
```

The table keeps the archived body's surfaces and seams. The bridge and
the matching board are specific to this setup. The solvers and viewer
use the same fitted geometry. To change the cut, regenerate the basis,
attachments, hands, seats and fields together.

Mount the basis twice. Run the
following once per material, using `set -- wood` and then `set -- gold --gold`.
Listeners are independent jobs, about five minutes of CPU and 5.6 GB apiece.
A take is one continuous job, about 20 minutes and 1.6 GB. Keep these outputs
to examine contact and to change views without replaying the piece.

```sh
set -- wood
kind=$1
shift
timeout 1200 python3 -B double_bass_recital.py "$WORK/$kind" "$@" assemble \
  "$WORK/basis.bin" "$WORK/bin/beam_elements"
for seat in left right wing desk ear stalls; do
  timeout 3260 python3 -B double_bass_recital.py "$WORK/$kind" "$@" listener "$seat" || break
done
timeout 3400 python3 -B double_bass_recital.py "$WORK/$kind" "$@" play \
  "$WORK/bin/span_performance" "$WORK/$kind-take"
timeout 900 python3 -B double_bass_recital.py "$WORK/$kind" "$@" publish \
  "$WORK/$kind-take" "$WORK/$kind-pages"
timeout 300 python3 -B double_bass_live.py "$WORK/$kind" "$WORK/$kind-live" "$@"
timeout 2700 python3 -uB double_bass_fields.py "$WORK/$kind" project
for field in contact body air; do
  timeout 2700 python3 -uB double_bass_fields.py "$WORK/$kind" "$field" \
    "$WORK/$kind-take" "$WORK/$kind-pages" || break
done
```

After both runs, check the assembled systems and build only the new site.

```sh
BASS_BODY="$WORK/wood/body.npz" BASS_ALLOY="$WORK/gold/body.npz" \
  timeout 120 python3 -B -m unittest test_double_bass test_modal_response test_perforated_shell
cd ..
timeout 210 node tools/build-double-bass.mjs "$WORK/site" "$WORK/wood-pages" "$WORK/gold-pages" \
  --play "$WORK/bin/fs_sliding_spans.wasm" "$WORK/wood-live" "$WORK/gold-live"
BASS_PLAY_SITE="$WORK/site" timeout 180 node --test tests/double-bass-live.test.mjs
```

Serve `$WORK/site` from a static HTTP server on loopback. With Playwright
available, set `URL` to its `/double-bass/` URL and run
`timeout 240 node tests/double-bass-browser.mjs "$URL" chromium` and the same
command ending in `webkit`. Repeat with `tests/double-bass-play.mjs` using
the same root address. The tests route the audio output through a mute.
The isolated worker in `cloudflare/double-bass.jsonc` takes the site root as
`--assets "$WORK/site"`. Only the site root belongs in the upload.

To refresh the two share images, use the same loopback server and run
`node share/double-bass/render.mjs "$URL" "$WORK/wood-pages" "$WORK/card"`.
The bow is at 0.92 s. The thirteen traces show the last 306 samples at
8 kHz of the direct field at 1 m, all at one scale. Review both crops
before updating the PNGs in `share/double-bass` and building again.
