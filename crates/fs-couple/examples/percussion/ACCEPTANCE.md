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
bash scripts/ci/percussion_audio.sh \
    --renderer target/release/examples/percussion \
    --piece snare --out results/snare --budget-seconds 3100
```

Choose a fresh output directory and one piece for each worker invocation.
The underlying Python CLI also accepts the whole kit when `--piece` is omitted.
Each stick or beater plays every combination of two launch
speeds and two strike positions. The snare shard renders both wire states at
all four combinations. Production snare cards use the same strike, head,
receiver and wire inputs for each pair. The bench switches `snare-mic` to
`snare-off-mic` or `snare-wav` to `snare-off-wav` for the disengaged take.
For the foot-operated hat the stick stays still and
the same pedal force curve runs at 55% and 100% amplitude. The public kit
renders 9 s for crash and ride, 8 s for open hat, 4.5 s for the toms and
2.25 s for kick, snare, closed hat and pedal hat.
The shard's wall-clock budget is shared across its strikes. A renderer
refusal, exhausted budget or failed required audio comparison fails the lane.
Current narrow-band or slow configurations can fail. Retain the output from
the failed run to identify the offending strike and measurement.

The public kit requests specimen-specific acoustic fits with a 40 Hz lower
endpoint. The upper endpoints are 350 Hz for kick, 1,000 Hz for both snares,
700 Hz for the 10- and 12-inch toms, 550 Hz for the 14-inch tom, 400 Hz for
floor tom, 650 Hz for all hat states, and 600 Hz for crash and ride. The ride
uses an estimated crash-derived fit with a finite receiver. These settings
keep the meshes within the solver's wavelength limit. The native fit audit
still has to succeed, and the recording-based gates still measure the WAV
through 10 kHz. A narrow fitted band can therefore yield a failing audio score.

For a public-kit shard interrupted after one or more complete WAVs, pass the
old output directory with `--resume-from` and use a fresh `--out` directory.
Each completed render has a checkpoint. The bench checks the renderer, command,
input cards (including nested hi-hat profiles), WAV and log, then remeasures
the audio and repeats the comparisons. A changed or incomplete shot runs again.
The report counts reused shots and includes their original render times in the
shard budget. Before starting any new render, the bench verifies reusable shots
across every selected piece and reserves their original elapsed time. Missing
shots receive only the remaining shared allowance. If the reused work already
exhausts the budget, missing shots receive failed receipts without launching a
renderer. A shot interrupted during its solve starts from the beginning.
Custom production kits can reference external inputs and run without checkpoint
reuse.

## Check an existing one-shot

To check audio before using it in a production, pass a 48 kHz signed 16-bit
PCM WAV and its piece name. For a snare pair, use takes with the same strike
position and velocity. Omit `--snare-off-wav` to check one hit on its own.

```sh
python3 apps/instrument-lab/tools/percussion_bench.py \
    --piece snare --wav exports/snare-on.wav --snare-off-wav exports/snare-off.wav \
    --out results/exported-snares
```

The command returns a nonzero exit status if an input is invalid or a measured
gate fails. `wav-check.json` records each file's digest, frame count, measured
values, failed intervals and the optional wire comparison. It uses the same
analysis horizon and recording limits as a newly rendered shot. A short file
that already ends quietly uses the reference extension rule for the FFT and
decay horizon. The report gives the extension in `quiet_extension_frames`.
Only recorded samples establish a centroid observation or a decay fit.
The full render grid and its native
receipts are required to establish a passing instrument claim.

For a 48 kHz floating-point WAV whose samples are pressure in pascals, such as
the standalone `fs-vkplate` kit's output, declare the PCM export scale explicitly:

```sh
python3 apps/instrument-lab/tools/percussion_bench.py \
    --piece kick --wav exports/kick-pressure.wav --pressure-full-scale-pa 200 \
    --out results/exported-kick
```

The scale is a fixed pressure gain shared by all channels and, when supplied,
both snare files. The bench retains a PCM16 copy using the native pressure
quantizer, with the original clock, channel order and frame count. The report
records the source file and its digest, the declared scale, and the converted
file and its digest. Measurements use that PCM16 copy, matching the format of
the recorded references. The input must contain finite float32 or float64
samples; invalid pressure or conversion to either PCM rail fails the check,
including when it occurs beyond the descriptor analysis horizon.

Every channel must retain digital headroom throughout the delivered WAV,
including samples beyond the descriptor analysis horizon. Either PCM16 rail
(`-32768` or `32767`) causes a refusal: a quantized full-scale peak cannot
establish that clipping was absent. Re-render with adequate `full_scale_pa`
headroom. This check also applies to new renders, resumed shots and production
banks; it does not change the gain-independent acoustic comparison ranges.

## Check the one-shots used in an mtdt mix

The downstream renderer's work directory contains `plan.json`, `binaries.json`,
`drums/*.wav` and `logs/*.json`. Run the following command before mixing a
draft or final performance made with the native `percussion` renderer.

```sh
python3 apps/instrument-lab/tools/percussion_bank.py \
    --work production/render-work --out results/production-bank
```

The checker locates the WAVs from the plan's velocity layers and position
slots. It also works after moving the entire render directory. It checks each
WAV's SHA-256 and format against its accepted render record and its planned
length and channel count. It scores the original PCM, compares all available
velocity and position pairs, and checks the wire contrast when both snare
states have matching strike and receiver arguments. A missing file, incomplete
receipt, clipped render or failed observed comparison returns a nonzero exit.

For an `fs-vkplate` pressure bank, keep the strike CSVs in `drums/` and
declare one fixed PCM scale in pascals for the entire performance.

```sh
python3 apps/instrument-lab/tools/percussion_bank.py \
    --work production/vkplate-work --out results/vkplate-bank \
    --pressure-full-scale-pa 200
```

The checker verifies the planned CPU or CUDA backend against the completed
render, checks the fitted head declaration on drums, and checks each strike
score against the input hash in the plan. It retains the PCM16 copies beside
the report and records both the original and converted hashes. A native
preset has one strike position. A snare wire comparison also needs identical
strike score bytes at the same velocity and duration. Fitted heads cannot
establish a prediction of absolute pitch.

`bank-check.json` names absent pieces, unobserved variation axes and unpaired
snare strikes. Its `audio_verdict` applies to this performance's available
layers. A score that uses only one kick velocity provides no kick velocity
comparison. Instrument claims still require the separate full native bench.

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
| Time to −40 dB | Time from the broadband peak until the 10 ms RMS remains below −40 dB through the recorded tail. Decay measurements use the available tail up to the piece’s analysis horizon. |
| Wires and stroke variation | On/off comparisons use the 3–10 kHz share for matched strikes. Velocity and strike-position checks compare absolute differences in the share above 2 kHz, holding the other axis fixed. |

A silent file, invalid samples or less than 20 ms after onset cannot be
measured. The bench records each centroid window as `observed`, `quiet`
(window power at least 50 dB below peak half-millisecond RMS power) or `short`
(the recording ends before the window is complete). Trailing digital zeros
lasting at least 10 ms and any added padding cannot complete a centroid window.
This applies to reference recordings and candidate renders alike, even if
PCM quantization caused the silence. A quiet candidate is acceptable only
where at least two independent reference takes support a quiet window. A short
candidate fails a required checkpoint. Required decay fits need numerical
observations even when later centroid windows are quiet.

Octave fits require energy in the input as well as in the causal filter
output. A sharp onset alone can make the filter ring. The bench checks
the unpadded signal with Blackman–Harris windows spanning up to 12 cycles
at 63 Hz. Each octave must exceed one millionth of the total spectral power.
Trailing digital silence of at least 10 ms cannot establish a 40 dB drop.
Even when the quiet-tail rule below permits extension, each EDT or T20 fit
must be measurable before extension to count at the calibrated horizon.

## Reference recordings

The ranges come from 81 original recordings: 60 CC0 Virtuosity Drums overhead
hits, 11 CC0 VCSL takes screened in this repository and 10 unrestricted
University of Iowa MIS takes. The source manifest records the take, articulation,
URL, byte count and SHA-256. The high and low tom groups supply family-level
comparisons for the four simulated tom sizes. For the kick and struck hats,
unlabelled repeat hits at fixed velocity supply the strike-position variability
estimate.

FFmpeg converts each reference to the renderer’s 48 kHz signed 16-bit PCM at
its original level and channel count. References and candidates use the same
per-piece analysis horizon given above, including when a production kit renders
longer audio. A short reference can be extended with silence only when **every
half-millisecond RMS window in its last 20 ms** lies at least 50 dB below its
peak. A source that ends while still sounding contributes only its observed
audio. This keeps an interrupted ring from acquiring a measured decay through
zero padding. If a cymbal still rings at the nine-second horizon, a decay
threshold beyond that point is unobserved. Only takes that reach the threshold
contribute to its numerical range.

Each numerical range spans measurements from at least two recordings in its
group. Across the 12 kit states, 333 of 336 single-hit ranges are numerical.
At one second, the remaining three groups have no measurable centroid. Six
of eight wires-on snare recordings, six of six wires-off recordings and three
of nine closed-hat recordings support quiet windows. Those three controls
therefore require a quiet window. The source and range files identify where
both an audible centroid and a quiet window were observed across different
takes. The acceptance result describes these drums, articulations and
microphones. All listed recordings contribute to the ranges; there is no
separate held-out corpus. A pass is therefore a screening result against this
corpus. Listening, held-out comparisons and physical calibration supply
separate evidence for broader instrument claims.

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

DSR is the repository's required quality runner. Its
`scripts/ci/quality_lanes.sh` includes the fast descriptor, reference and bench
regressions as `percussion-audio-tests`, retaining their complete log. Run the
same tests locally without a renderer:

```sh
bash scripts/ci/percussion_audio.sh --tests-only
```

Physical acceptance is a separate, explicitly selected shard on a DSR worker
with the built native executable:

```sh
bash scripts/ci/percussion_audio.sh \
    --renderer target/release/examples/percussion \
    --piece snare --out results/snare --budget-seconds 3000
```

The wrapper requires GNU `timeout` (`gtimeout` on hosts using that name), limits
tests to 120 seconds, and bounds a physical shard to 3,500 seconds plus a
10-second forced-termination grace period. It caps virtual memory at 12 GiB,
BEM frequency workers at two, and numerical-library threads at one. A host
unable to set the memory limit refuses the render. Set `PERCUSSION_PYTHON` or
`PERCUSSION_TIMEOUT_BIN` to select installed executables; the wrapper never
installs dependencies. Render errors and acoustic failures keep their nonzero
exit status and the files already written in the fresh output directory.

The retained GitHub Actions workflow documents the same 11-shard kit matrix;
it is not the required DSR quality gate. Passing the fast tests verifies the
bench's measurement behavior, and does not qualify any synthesized instrument.

The renderer writes a native receipt to stderr after a successful WAV render.
Its `fitted_acoustic_band_hz` and `structural_mode_count` describe that physical
run and the initial `bench_verdict` is `not_run`. The bench writes a
`<shot>.receipt.json` beside each candidate and a shard summary in `bench.json`.
Inspect `errors` for missing metrics or the observed value and allowed interval.
`wall_seconds_per_audio_second` reports the cost of successful renders.
A passed piece requires both the single-hit and cross-hit comparisons.

Before accepting a green `objective-audio-acceptance` claim,
`xtask check-instrument-claims` checks the receipt's complete strike grid,
native render metadata and descriptor inventory against the current checked-in
reference ranges. It recomputes velocity, position and matched snare-wire
differences from the reported measurements and requires every expected
comparison. A summary marked `pass` cannot substitute for these results, and
an unobserved tail cannot substitute for a reference-supported quiet window.
This checks the reported measurements; running the native bench supplies the
WAV measurements themselves.

For a renderer built before the structured receipt, the bench can recover the
same fields from its successful pressure-WAV summary, an audited bake for every
receiver and the retained instrument modes. Such receipts carry
`receipt_source: legacy_stderr`. All receiver bands must agree. Legacy drum logs
must identify a rigid barrel and both heads. Snares also need the fixed-wire
bank count. Paired cymbals must identify the rocking setting so that rigid
heave and tilt coordinates can be excluded. Ambiguous or incomplete logs fail
the shot.
