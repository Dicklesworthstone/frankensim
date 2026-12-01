# Percussion audio acceptance

The bench renders physical one-shots with the `fs-couple` percussion example
and compares their sound with measured ranges from recorded drums and cymbals.
Run it from the repository root on the pinned Rust toolchain. The public kit
uses the example's estimated construction cards. Use `--kit /path/to/kit.json`
to grade the kit used for a downstream production.

```sh
python3 -m venv .venv-percussion
. .venv-percussion/bin/activate
python3 -m pip install numpy==2.3.5 scipy==1.17.0
cargo run --manifest-path tools/bootstrap/Cargo.toml
cargo build --release --locked -p fs-couple --example percussion
python3 apps/instrument-lab/tools/percussion_bench.py \
    --renderer target/release/examples/percussion \
    --piece snare --out results/snare --budget-seconds 3100
```

Choose a fresh output directory for each invocation. Omitting `--piece` runs
the whole kit. Each stick or beater plays every combination of two launch
speeds and two strike positions. The snare shard renders both wire states at
all four combinations. For the foot-operated hat the stick stays still and
the same pedal force curve runs at 55% and 100% amplitude. The public kit
renders 9 s for crash and ride, 8 s for open hat, 4.5 s for the toms and
2.25 s for kick, snare, closed hat and pedal hat.
The shard's wall-clock budget is shared across its strikes. A renderer
refusal, exhausted budget or failed required audio comparison fails the lane.
Current narrow-band or slow configurations can fail. Retain the output from
the failed run to identify the offending strike and measurement.

## What is measured

The bench aligns at the first crossing of −40 dB relative to the peak of a
0.5 ms RMS envelope. It sums microphone powers independently, preserving
stereo recordings with opposite-polarity channels.

| Measurement | Definition |
| --- | --- |
| Spectral centroid | Power-weighted mean frequency in a 20 ms Hann window centered at 10, 50, 200 and 1,000 ms after onset. |
| Band energy | Shares of total power above 2 and 5 kHz, below 120 Hz, and in 3–10 kHz. The analysis spans at most two seconds after onset. |
| Stick or beater click | Energy above 5 kHz in the first 10 ms, divided by that window's energy and by the total energy in the analysis interval. |
| Attack | Time between the first 10% and 90% amplitude crossings of the peak 0.5 ms RMS envelope. |
| Octave decay | EDT and T20, in seconds, for octave centers 63–8,000 Hz. Both extrapolate the fitted decay to 60 dB. Fits use the 0 to −10 dB and −5 to −25 dB portions of the noise-corrected reverse-integrated energy after the band's peak. |
| Time to −40 dB | Time from the broadband peak until the 10 ms RMS remains below −40 dB through the recorded tail. Decay measurements use the whole available file. |
| Wires and stroke variation | On/off comparisons use the 3–10 kHz share for matched strikes. Velocity and strike-position checks compare changes in descriptors across takes. |

A silent file, invalid samples or less than 20 ms after onset cannot be
measured. A missing centroid window, a window at least 50 dB below peak RMS, or
insufficient measurable decay returns a JSON null. This prevents near-silent
closed-hat tails from grading the microphone background at one second.
Required measurements must have a usable candidate observation.
A reference envelope describes the recorded articulations and microphones
in its source manifest. Listening and physical calibration remain separate
evidence for an instrument claim.

## Reference recordings

The checked-in calibration uses CC0 Virtuosity Drums and VCSL recordings and
unrestricted University of Iowa Musical Instrument Samples. Native-rate files
provide both frequency and time information. The sources record the take,
articulation, source URL and SHA-256. The high and low tom recordings provide
family-level envelopes for the corresponding simulated sizes. Of the 81
source takes, none of the 8 snare-on, 6 snare-off or 9 closed-hat recordings
supports the 1,000 ms centroid above its measurement floor. The range table
marks those three comparisons unavailable. Where a source
has only repeated takes at one dynamic, strike-position spread uses that
repeatability as a proxy. The source and range files identify this limitation.

The ordinary bench runs offline against the checked-in ranges. To regenerate
them, install ffmpeg and run the calibration command from the repository root.
Point `--output` at a scratch file to inspect changes before replacing the
recorded ranges.

```sh
python3 apps/instrument-lab/tools/calibrate_percussion.py \
    --cache /tmp/percussion-recordings --fetch --output /tmp/percussion-ranges.json
```

See [recording sources](../../../../data/instruments/percussion-reference-sources.json)
and [measured ranges](../../../../data/instruments/percussion-reference-ranges.json).

## CI and local verification

The Percussion audio acceptance workflow builds one release executable, runs
the kit in 11 shards with up to three running concurrently, and retains the
per-shard outputs on failure.
The same bench command above runs on a DSR worker with the appropriate kit
and native executable. The numerical checks can be run without the renderer.

```sh
python3 -m unittest discover -s apps/instrument-lab/tools -p 'test_percussion*.py'
```

The renderer writes a native receipt to stderr after a successful WAV render.
Its `fitted_acoustic_band_hz` and `structural_mode_count` describe that physical
run and the initial `bench_verdict` is `not_run`. The bench writes a
`<shot>.receipt.json` beside each candidate and a shard summary in `bench.json`.
Inspect `errors` for missing metrics or the observed value and allowed interval.
`wall_seconds_per_audio_second` reports the cost of successful renders.
A passed piece requires both the single-hit and cross-hit comparisons.
