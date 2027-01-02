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
timeout 2400 python3 -uB apps/instrument-lab/tools/tied_shell_scipy.py \
  data/instruments/geometry/double-bass-johannsson-shell/bass-h19-s2d.tsv \
  "$WORK/basis.bin" "$WORK/dry" \
  --card spruce=violin-spruce-norway-viala2020-shell \
  --card maple=violin-maple-sycamore-sonderegger2013-shell-laemmlein \
  --gas 1.2041474 343.2045 --edges 15 $(seq 300 300 6600)
cd apps/instrument-lab/tools
```

The basis took about ten minutes on the first build. Mount it twice. Run the
following once per material, using `set -- wood` and then `set -- gold --gold`.
Listeners are independent jobs, about five minutes and 5.6 GB apiece.
A take is one continuous job, about 20 minutes and 1.6 GB. Keep these outputs
to examine contact and to change views without replaying the piece.

```sh
set -- wood
kind=$1
shift
timeout 600 python3 -B double_bass_recital.py "$WORK/$kind" "$@" assemble \
  "$WORK/basis.bin" "$WORK/bin/beam_elements"
for seat in left right wing desk ear stalls; do
  timeout 1200 python3 -B double_bass_recital.py "$WORK/$kind" "$@" listener "$seat" || break
done
timeout 3400 python3 -B double_bass_recital.py "$WORK/$kind" "$@" play \
  "$WORK/bin/span_performance" "$WORK/$kind-take"
timeout 900 python3 -B double_bass_recital.py "$WORK/$kind" "$@" publish \
  "$WORK/$kind-take" "$WORK/$kind-pages"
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
timeout 150 node tools/build-double-bass.mjs "$WORK/site" "$WORK/wood-pages" "$WORK/gold-pages"
```

Serve `$WORK/site` from a static HTTP server on loopback. With Playwright
available, set `URL` to its `/double-bass/` URL and run
`timeout 240 node tests/double-bass-browser.mjs "$URL" chromium` and the same
command ending in `webkit`. The tests route the audio output through a mute.
The isolated worker in `cloudflare/double-bass.jsonc` takes the site root as
`--assets "$WORK/site"`. Only the site root belongs in the upload.
