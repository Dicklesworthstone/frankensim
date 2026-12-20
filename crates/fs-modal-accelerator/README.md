# Accelerating coupled modal systems

`fs_modal_accelerator::plan::Program` accepts groups of local modes on moving supports, with optional distributed resistance and unilateral contact probes. Its input is an `fs_modal::bank_flow::image::BankImage`. The library test solves two sliding carriages on three springs and compares the measured gap and velocity against both analytic normal modes.

The `fs-modal-accelerator` command runs the `grand_piano` description through these same operators. It can advance intervals where no hammer can touch a string on a GPU.

- On Apple silicon it uses Metal.
- On machines with an NVIDIA driver it uses CUDA.
- Otherwise it uses a CPU emulator of the same phases.

The command compiles the same assembly as the native example and accepts the same options. Set `FS_PIANO_GPU_CHECK` to compare the GPU path against CPU steps. Every stretch must close the instrument's energy ledger.

## Build and run

```sh
cargo build --release      # Metal on macOS; CUDA loaded at run time elsewhere (no toolkit needed to build)
./target/release/fs-modal-accelerator --preset steinway-d --performance score.csv --duration 17.4 --fast-dampers \
  --board-band-hz 2400 --board-reduction 128,64,200,400,800,1600,2300 --render piano.wav
./target/release/fs-modal-accelerator --precompile sm_89   # fill the CUDA kernel cache (NVRTC only, no GPU needed)
```

For the wider-band candidate, build the same binary and run the score from this directory:

```sh
PIANO_RENDERER=./target/release/fs-modal-accelerator FS_PIANO_GPU=cuda \
  sh render-wideband.sh --performance score.csv --duration 8.28 --render piano-wide.wav
```

The candidate requests an 8 kHz structural source slice, protects 64 low modes, and
uses octave-local reduction within 128 total playback coordinates. The physical
microphones are at (0.2, 0.8, 1.0) and (1.2, 0.8, 1.0) metres, with level-2
acoustic quadrature, 48 kHz float output and four mechanics substeps. Preparation
refuses incomplete source slices or an excessive work estimate. Reproduce the
2.4 kHz control with the same stroke, microphones, output format and string
damping before interpreting a spectral change. The hero recording comparison
and CUDA cost of the 8 kHz candidate still require measurement on target hardware.

### Matched-render benchmark (issue #15)

`tools/piano_bench.py` runs the control and candidate with **one already-built
binary and identical performance bytes**. Only the board band and reduction
change. Both use the candidate's explicit microphones, acoustic refinement,
48 kHz Float32 output, four substeps, automatic string partial budget and
RT-0425 string damping. The common pressure scale is 2 Pa; Float32 excursions
beyond +/-1 are retained without clipping or normalization.

Run from the repository root with Python 3.11+, NumPy and Pillow:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_bench.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-a3-mf --note 57 --velocity 2 \
  --duration 6 --analysis-duration 5.5 --repeats 2
```

The default is one held A3 strike, pedal up, beginning at sample 2400 (50 ms).
`--velocity` is post-escapement hammer speed in **m/s**, not MIDI velocity.
The benchmark generates an explicit performance CSV because the native
`--note` demonstration repeats its note. A held score has no note release
inside the decay measurement. Useful individual cases already used by the
piano performance generator are:

| Case | `--note` | `--velocity` (m/s) |
|---|---:|---:|
| A3 pp | 57 | 0.6 |
| A3 mf | 57 | 2.0 |
| A3 ff | 57 | 4.5 |
| A0 mf | 21 | 2.0 |
| C6 mf | 84 | 2.0 |

Choose a fresh output directory for each case. `--repeats 2` runs control,
candidate, candidate, control, retaining each measurement and reporting
median costs. One repeat is available for a shorter smoke run. Repeats do
not flush OS or CUDA compilation caches: the individual order and timings
remain in the report, so a first-run cache cost is visible.

For the issue's groove, supply its actual 48 kHz performance CSV and a render
horizon covering every event. For example, a score whose events all fall
within 8.78 seconds can be measured over its first 8.28 seconds:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_bench.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-groove --performance /absolute/path/to/groove.csv \
  --duration 8.78 --analysis-duration 8.28 --onsets-ms 0 0
```

An existing score selects **excerpt diagnostics only**: total energy shares
above 2, 2.4, 5 and 6 kHz, and the 3–4 kHz / 200–400 Hz ratio. Overlapping notes
are not graded as an isolated attack or decay. The benchmark does not resample,
normalize, silently shorten or pad an explicitly requested analysis interval.
The whole score must fit the native render horizon; an insufficient clip
fails. Without `--onsets-ms`, each input uses the existing acoustic onset
detector. With it, list the control, candidate and then each reference onset
in milliseconds. One onset per stereo clip preserves interaural delay.

The output directory contains the frozen `performance.csv`, each native WAV
and combined stdout/stderr log, `report.json`, and a readable `report.md`.
The JSON records binary/score/audio hashes, exact commands, host and backend
identity, onsets, each microphone and summed-power metrics, candidate-minus-
control differences and individual cost measurements. Cost separates total
process wall time, native board preparation, native audio-loop time and
backend stepping when present. Peak RSS is measured per child with `wait4`;
Linux KiB and macOS byte units are converted to bytes. Completion is polled
every 10 ms plus watchdog overhead; native loop timing is independent.

The runner requires Linux or macOS. Select `cuda`, `metal`, `cores`, `cpu`
(one-core phase emulator), or `off` (native CPU). There is no automatic
backend fallback: a GPU request needs matching start/end native receipts
and nonzero backend steps. A native `grand_piano` binary is usable with
`--backend off`. CUDA precision is pinned to `double`, Metal to its default
`sloppy` double-float addition. `--device` selects a CUDA device, default 0.
Skip-kernel, kernel-only-bench, check-step and contact-trace environment
settings are cleared so they cannot contaminate a render cost measurement.

The shared wall budget is at most one hour (`--timeout-seconds`, default
3600), with at most eight CPU workers (`--threads`, default four). Linux
also restricts the child's CPU affinity. A sampled resident-memory watchdog
stops a render above 16 GiB, and the final peak is checked as well. This
limits resident host memory, not CUDA virtual address reservations; GPU
memory is not measured. A failure or timeout stops the pair, retains its
logs, and cannot produce a completed benchmark. Use a quiet target host
for cost conclusions.

**Compare with the screened recording corpus.** The existing piano recordings
are 44.1 kHz, so the analyzer measures each WAV at its native rate. Attack
windows and decay slopes use physical time. All inputs use the same frequency
ceiling, the lowest input Nyquist frequency (22.05 kHz for a 44.1/48 kHz pair),
including the denominators of energy fractions. No resampling is needed.

The analyzer also checks whether a descriptor measures the note or the
recording's background. A usable, guarded pre-onset interval supplies a noise
estimate for the common band and each reported sub-band. Window power and
requested high-band power must exceed positive measured background by 10 dB;
both bands of the 3–4 kHz / 200–400 Hz ratio need support. Without a usable
baseline, a relative-peak check rejects windows at least 50 dB below peak power,
and the report explicitly identifies that limited fallback. An exactly silent
baseline preserves measurable zero high-band fractions. Unsupported descriptors
become `null` with reasons in `measurement_support`, and appear as unavailable
in both render/reference differences and range checks. The Markdown report
includes the support method and unavailable summed-power descriptors.

Select a `VALID` decaying piano clip from
`data/instruments/references-screened.json`, using the existing local clip
layout produced by `instrgrade/refscreen.py`:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_bench.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-c6-mf \
  --reference-id piano-uiowa-mf-C6 \
  --reference-root /data/tmp/wa-inst/refs/u4/clips --repeats 2
```

This reads `clips/piano/piano-uiowa-mf-C6.wav`, checks its pinned hash, frame
count and channel/rate metadata, and uses its screened acoustic onset. It
infers C6 (`--note 84`) and the performance generator's nominal mf speed
(`--velocity 2`). That speed is **not a measurement of the recorded hammer**;
an explicit `--velocity` overrides it. An explicitly different `--note` is
refused. With a screened clip and no `--analysis-duration`, the common analysis
interval is at most two seconds and must fit the recorded post-onset tails
and render horizon. For this C6-mf clip it is two seconds. An explicit duration
is never shortened. The original sources and acquisition instructions remain
in `data/instruments/fetch-references.sh`; audio is not stored in the repository.

The Markdown report lists the recording's descriptors, control-minus-recording,
candidate-minus-recording and `abs(control - recording) - abs(candidate -
recording)` for each descriptor. Positive error reduction means closer on that
descriptor; it is not an aggregate realism score. JSON retains these comparisons
for each microphone and summed power, each repeat, and the selected corpus
provenance. A raw `--reference /recordings/take.wav` also gets these diagnostic
tables without requiring a range gate.

The Iowa corpus describes a Steinway Model B, while this render uses the
reconstructed Model D. Microphone response, pedal state and actual hammer
speed are not matched. Its `VALID` screen establishes recording sanity, not
Model D acoustic acceptance: `--reference-id` remains a **population diagnostic**
and cannot be used with `--check-range`. The current corpus has only one take
per pitch/dynamic; combining different dynamics does not create matched takes.

**Run several notes and dynamics together.** `tools/piano_campaign.py` runs an
explicit list of screened clips through the same matched-pair runner. This
keeps low, middle and high notes visible individually, so a gain on one note
cannot hide a loss on another. For example, the existing manifest has valid
mf and ff recordings for this six-case selection:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_campaign.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-registers \
  --reference-root /data/tmp/wa-inst/refs/u4/clips \
  --reference-id piano-uiowa-mf-A2 --reference-id piano-uiowa-ff-A2 \
  --reference-id piano-uiowa-mf-C4 --reference-id piano-uiowa-ff-C4 \
  --reference-id piano-uiowa-mf-C6 --reference-id piano-uiowa-ff-C6 \
  --repeats 2 --timeout-seconds 3600
```

Every selected recording is checked and measured before the first native
render. All cases share one analysis duration and spectral ceiling. The
automatic interval fits the shortest selected post-onset tail, capped at two
seconds; an explicit `--analysis-duration` is never shortened. Each case keeps
the inferred pitch and nominal dynamic setting, and alternates A/B then B/A
when repeating. Cases run sequentially under one shared wall budget for the
whole invocation, including preflight, with the existing CPU and memory caps.

`campaign.json` and `campaign.md` show each case's costs, recorded/control/
candidate descriptors and error reductions. Unavailable measurements and
unfinished cases remain visible. The ordinary case reports, frozen scores,
WAVs and logs are retained in `<clip-id>/attempt-001/` directories. The
campaign remains a population diagnostic and does not issue an acoustic pass.

To continue after a failed run, an exhausted budget or Ctrl-C, repeat the same
command with `--resume`. Completed cases are reused only after their binary,
settings, references, analysis implementation and retained report/score/WAV/log
hashes agree. Resume stays on the same host; its per-invocation wall budget may
change, up to one hour. Failed or interrupted cases use fresh numbered attempt
directories, preserving earlier native evidence. A campaign still marked
`running` refuses resume; recovery after a hard process kill is not automatic.

### Comparative acceptance of the 8 kHz candidate

Add `--acceptance-policy /path/to/piano-policy.json` to `piano_campaign.py`
to make improvement and cost an executable decision. The comparison is the
existing 2.4 kHz pivoted control against the 8 kHz octave-POD candidate; both
the source band and reduction change. A pass applies to the explicitly named
recordings, descriptors, render settings and host. It does not promote a
default configuration or establish physical convergence or real-grand acoustic
equivalence. `reference_verdict` remains `not_evaluated`.

Declare the policy **before rendering**. No universal improvement or slowdown
threshold has been established for this candidate. The following complete
one-case policy illustrates the format; its tolerances and cost limits are
decision-budget examples, not measured or calibrated realism thresholds.
Choose the actual budgets and coverage for the intended target, including low,
middle and high notes and dynamics where those are part of the claim.

```json
{
  "format": "piano-comparative-policy-v1",
  "minimum_repeats": 2,
  "cases": {
    "piano-uiowa-mf-C6": {
      "max_error_increase": {
        "centroid_10ms_hz": 1.0,
        "centroid_50ms_hz": 1.0,
        "centroid_200ms_hz": 1.0,
        "fraction_above_2000_10ms": 0.001,
        "fraction_above_5000_10ms": 0.001,
        "fraction_above_2000_50ms": 0.001,
        "fraction_above_5000_50ms": 0.001,
        "fraction_above_2000_200ms": 0.001,
        "fraction_above_5000_200ms": 0.001,
        "fraction_above_2000_total": 0.001,
        "fraction_above_5000_total": 0.001,
        "decay_2000_db_per_s": 0.1
      },
      "min_error_reduction": {
        "centroid_10ms_hz": 25.0,
        "fraction_above_5000_total": 0.005
      }
    }
  },
  "cost_limits": {
    "max_wall_ratio": 2.0,
    "max_wall_seconds_per_audio_second": 30.0,
    "max_peak_rss_bytes": 8589934592
  }
}
```

Run that declared case using the ordinary bounded campaign:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_campaign.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-c6-acceptance \
  --reference-root /data/tmp/wa-inst/refs/u4/clips \
  --reference-id piano-uiowa-mf-C6 --repeats 2 \
  --acceptance-policy /path/to/piano-policy.json
```

The policy's case keys must match **every** selected reference ID exactly.
Each case guards the three attack centroids, the >2/>5 kHz energy fractions
at 10/50/200 ms and over the complete interval, and at least one explicitly
named octave decay. Available octave centers are 125, 250, 500, 1000, 2000,
4000 and 8000 Hz. Select the bands that the intended comparison must support;
an unsupported required reference descriptor refuses preflight before any
native render. A missing required control or candidate descriptor fails the
gate. The gate never silently drops a noisy band or substitutes zero for it.

For each descriptor and **each paired repeat**, the gate computes:

```text
error_reduction = abs(control - recording) - abs(candidate - recording)
```

`max_error_increase` permits at most that much additional absolute error;
zero forbids regression. `min_error_reduction` requires a positive gain on
the named guarded descriptor and overrides its regression allowance. At least
one positive gain is required somewhere in the declared campaign. All other
guards still apply individually, so a gain on C6 cannot excuse a regression
on A2, another descriptor or another repeat. Increasing treble beyond the
recording can increase error and fail. Thresholds use the descriptor's native
units: Hz, energy fractions in [0,1] (0.001 is 0.1 percentage points), and
dB/s. The comparison uses summed microphone **power**, preserving the existing
native-rate analysis and avoiding stereo phase cancellation. The matched-take
acoustic gate below still checks its individual microphone layouts.

Every pair also checks candidate/control **complete-process wall time**, the
candidate's wall seconds per rendered audio second, and its measured peak
resident host memory. Preparation is included in wall time. All three limits
are required and checked on every repeat; a favorable median cannot conceal
an over-budget run. GPU memory is not measured. At least two repeats are
required for both A/B and B/A execution order. The existing one-hour, eight-CPU
and 16 GiB safety limits still apply; an acceptance policy cannot raise them.

`campaign.json` stores the policy bytes' SHA-256, complete policy, gate-code
hash, every check and each failed requirement. `campaign.md` shows the overall
and per-case comparative verdicts, failed metric/repeat, observed error
reduction or cost, and its required bound. `status: complete` means the
measurements finished; `comparative_verdict: pass` is a separate decision.
With a policy, exit 0 requires both; exit 1 means failed/incomplete evidence or
a comparative failure, exit 2 means invalid inputs, and interruption returns
130. Without a policy, comparative acceptance remains `not_evaluated` and the
ordinary diagnostic exit behavior is unchanged.

Resume with the same policy file and `--resume`. The exact policy and gate-code
identity must agree; omitting, replacing or loosening a policy refuses before
native execution. Completed cases are regraded from their verified retained
reports, not trusted campaign summaries or previously saved verdicts, and
are not rerendered. A failed comparative verdict does not discard useful
measurements. A different policy or adding a gate to an earlier diagnostic
campaign starts a new experiment in a fresh directory.

**Acoustic acceptance requires recorded references.** The default report
says `reference_verdict: not_evaluated`; increasing treble relative to the
control does not establish realism. For a generated held-note case, supply
at least two independent real-grand stereo takes with the same note,
strike dynamic, hold, pedal and receiver arrangement:

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_bench.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-a3-mf-recordings --note 57 --velocity 2 \
  --case A3-mf-held-pedal-up-matched-stereo \
  --reference /recordings/a3-mf-take1.wav --reference /recordings/a3-mf-take2.wav \
  --check-range
```

References must be PCM16, PCM24 or Float32 at a native rate of at least 24 kHz
and cover the entire post-onset interval. Renderer output remains 48 kHz stereo
Float32. Prefer measured manual onsets for recordings. Duplicate
files and using a render as its own reference are refused; independent
acquisition and matched playing/receiver conditions remain the caller's
declaration, not something a file hash can prove. Mono recordings are
diagnostic only for this fixed stereo setup. Both variants are checked
against the same observed ranges using `piano_radiation.py`: centroids at
10/50/200 ms, high-band energy shares, and jointly measurable octave decay
slopes. Missing required measurements or no measurable decay fail the gate.
The JSON retains each failed metric and reference range for both variants.
Exit 0 means completed measurement (and candidate in range when requested),
1 means render/measurement failure or candidate outside the requested range,
and 2 means invalid inputs. A control failure remains visible even when the
candidate passes. This bounded descriptor comparison is not a listening
equivalence or mesh-convergence claim.

### Cost qualification for scores and matched acoustic cases

`--cost-policy` applies the existing per-repeat cost checks independently of
recording agreement. It works with `piano_bench.py --performance`, generated
held notes, and `piano_campaign.py --matched-cases`. A matched acoustic
campaign must pass both its reference ranges and the requested cost gate.
The comparative population policy already includes costs, so supplying both
`--acceptance-policy` and `--cost-policy` is refused.

Declare the budgets before running. These numbers illustrate the format;
choose limits for the actual experiment and target machine:

```json
{
  "format": "piano-cost-policy-v1",
  "minimum_repeats": 2,
  "cost_limits": {
    "max_wall_ratio": 2.0,
    "max_wall_seconds_per_audio_second": 10.0,
    "max_peak_rss_bytes": 4294967296
  }
}
```

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_bench.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-music-cost --performance /scores/passage.csv \
  --duration 20 --analysis-duration 18 --repeats 2 \
  --cost-policy /experiments/piano-cost.json
```

Both A/B and B/A order are required. Every pair must satisfy the
candidate/control complete-process wall ratio, candidate wall seconds per
rendered audio second, and measured candidate peak resident host memory.
Preparation and output are included; the native audio-loop timer remains a
separate diagnostic. RSS does not measure GPU memory. Execution safety caps
remain one hour, eight CPU workers and 16 GiB; a policy cannot raise them.

Reports expose `cost_verdict` separately from `reference_verdict` and
`comparative_verdict` (campaigns). A completed, over-budget experiment exits 1;
missing or invalid policy inputs exit 2. Without recordings, a music cost
pass leaves acoustic acceptance `not_evaluated`. Campaign resume freezes the
policy and evaluator identity and regrades retained complete measurements;
it cannot turn an earlier failure into a pass by relaxing the saved verdict.

### Campaigns of musical performances

`piano_campaign.py --performance-cases` runs an explicit set of musical scores
through both configurations, under the same invocation wall budget. Each
score owns its render duration, analysis interval and onset, so a short
sympathetic-string control and a longer pedalled passage can share a campaign.
Add `--cost-policy` to require every workload and every paired repeat to meet
the declared budgets; without it the run is diagnostic only.

The existing performance generator supplies a passage with bass, chords,
melody and pedal changes, plus held-key, pedal and upper-register controls.
This example creates a manifest for those actual scores:

```sh
mkdir -p bench-inputs/piano-scores
python3 apps/instrument-lab/tools/piano_performances.py bench-inputs/piano-scores
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path("bench-inputs/piano-scores")
durations = {
    "hero": float((root / "hero.dur").read_text()),
    "silent-held": 4.0,
    "silent-control": 4.0,
    "silent-pedal": 4.0,
    "octaves-high": 5.4,
}
cases = []
for name, duration in durations.items():
    score = root / f"{name}.csv"
    cases.append({
        "id": name,
        "performance": score.name,
        "sha256": hashlib.sha256(score.read_bytes()).hexdigest(),
        "sample_rate_hz": 48000,
        "duration_seconds": duration,
        "analysis_duration_seconds": duration - 0.05,
        "onset_ms": 50.0,
    })
(root / "campaign.json").write_text(json.dumps({
    "format": "piano-performance-cases-v1", "cases": cases,
}, indent=2) + "\n")
PY
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_campaign.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-music-campaign \
  --performance-cases bench-inputs/piano-scores/campaign.json \
  --cost-policy /experiments/piano-cost.json --repeats 2
```

The manifest accepts relative or absolute score paths. It pins exact CSV bytes,
requires the renderer's 48 kHz sample clock, and checks every event before
rendering any case. Note velocities remain physical hammer speeds; sustain,
sostenuto, una-corda, silent keys and authored event order remain intact.
Every event must lie strictly before its render horizon, and each analysis
window must fit the rendered frames. The generator's `a2-solo.csv` is authored
at **24 kHz** and must not be included as a 48 kHz score. The declared clock is
an author assertion; a plain CSV does not encode its sampling rate.

Use the per-case durations in the manifest; shared `--duration` and
`--analysis-duration` overrides are refused. Recording options and the
population `--acceptance-policy` do not apply to this input mode. The report
shows each score's exact identity, individual interval, both variants' costs,
total-band diagnostics and failed cost bounds. Musical excerpts receive no
isolated-strike attack or decay grades. `reference_verdict` and
`comparative_verdict` remain `not_evaluated`, including when `cost_verdict`
passes; a fast musical render does not establish acoustic or listening quality.

Resume with the same command plus `--resume`. Completed workloads retain their
original WAVs, logs, timings and frozen score, and their costs are regraded.
An exhausted shared budget leaves unfinished workloads for a fresh attempt.
Changed scores, durations, onsets, clocks, policy or measurement code require
a fresh output directory. A score changed after preflight is refused before
its renderer starts, preventing a different passage from inheriting acceptance.

### Acoustic acceptance across matched notes and dynamics

Use `piano_campaign.py --matched-cases` to apply that acoustic gate to a
declared set of notes and strike levels. Every case uses its own held-note
score and at least two independently acquired stereo takes. All recordings
are validated and measured before any native process starts; one unsupported
case refuses the campaign before rendering. This is the campaign input for
matched real-grand recordings. The screened population corpus remains the
input for the separate comparative-improvement policy above.

Create a manifest with this structure. Replace the paths, SHA-256 strings,
onsets, instrument/recording notes and playing conditions with the actual
experiment; the numbers below illustrate the format. Repeat the case object
for each selected pitch and dynamic, using unique case IDs and globally
unique take IDs and audio hashes. A dynamic label does not determine hammer
speed: `hammer_velocity_m_s` explicitly sets the corresponding rendered strike.

```json
{
  "format": "piano-matched-takes-v1",
  "setup": {
    "instrument": "Identify the real grand and specimen here",
    "recording_notes": "Document acquisition, gain, coordinate frame and strike-speed measurement here",
    "pedal": "up",
    "held_notes": true,
    "microphones_m": [[0.2, 0.8, 1.0], [1.2, 0.8, 1.0]]
  },
  "cases": [
    {
      "id": "A3-mf-held",
      "note_midi": 57,
      "hammer_velocity_m_s": 2.0,
      "dynamic": "mf",
      "takes": [
        {"id": "A3-mf-1", "path": "a3-mf-take1.wav", "sha256": "REPLACE_WITH_FIRST_FILE_SHA256", "onset_ms": 50.0},
        {"id": "A3-mf-2", "path": "a3-mf-take2.wav", "sha256": "REPLACE_WITH_SECOND_FILE_SHA256", "onset_ms": 65.0}
      ]
    }
  ]
}
```

Paths are relative to the manifest or absolute. Hashes must be the full
lowercase SHA-256 of each file. Onsets are explicit milliseconds on each
recording's native clock; no resampling or automatic recording-onset
substitution occurs. The two ordered receiver positions must match the
renderer, with pedal up and held notes. The loader checks those declarations,
stereo layout, native sample rate, complete WAV payload, audio hashes and
available post-onset intervals. File hashes establish byte identity;
independent acquisition, pitch, strike speed and physical receiver placement
remain the caller's documented responsibility.

```sh
uv run --with numpy --with pillow python apps/instrument-lab/tools/piano_campaign.py \
  --renderer /absolute/path/to/fs-modal-accelerator --backend cuda \
  --out bench-results/piano-matched-campaign \
  --matched-cases /recordings/matched-cases.json \
  --duration 6 --analysis-duration 2 --repeats 2
```

An explicit analysis interval must fit every recording. If omitted, the
campaign uses the shortest supported interval across cases, capped at two
seconds and the render horizon. All cases use one common spectral ceiling
supported by every recording's native rate. Do not combine `--matched-cases`
with screened-reference options or `--acceptance-policy`: the latter defines
distances to individual population recordings, whereas this gate checks the
empirical ranges of matched takes. Existing wall-time, CPU and host-memory
execution limits still apply, and both variants' costs remain in the report.
Add `--cost-policy /experiments/piano-cost.json --repeats 2` to require the
independent cost gate as well as acoustic acceptance.

`reference_verdict: pass` requires a complete campaign with every candidate
repeat inside every supported required range, separately for left, right and
summed microphone power. The control receives its own visible verdict; a
control failure does not prevent candidate acceptance. Missing required
metrics, an out-of-range candidate, an unfinished case or an interrupted run
cannot pass. Exit 0 requires completed candidate acceptance, exit 1 reports
failed or incomplete evidence, invalid inputs return 2, and interruption
returns 130. `comparative_verdict` stays `not_evaluated` in this mode.

`campaign.json` retains the exact manifest and its SHA-256, all take identities,
the renderer and measurement-code identities, and each per-repeat range check.
`campaign.md` shows the control/candidate verdicts and every failed
channel/metric/range. Its reference medians and absolute-error reductions are
diagnostics; acceptance uses the full observed ranges, not the medians.
Resume with the same command plus `--resume`. Completed evidence is verified
and regraded, including cases whose measurements completed but failed the
acoustic gate. Changed audio, declarations, onsets, scores or measurement code
require a new output directory. A campaign pass applies only to the declared
cases and descriptor ranges; it does not establish listening equivalence,
mesh convergence or qualification of untested notes and dynamics.

Focused protocol/metric tests, requiring no renderer or GPU:

```sh
uv run --with numpy --with pillow python -m unittest discover \
  -s apps/instrument-lab/tools -p 'test_piano*.py' -v
```

Their synthetic executable and test signals exercise the benchmark, not
native piano acoustics or target-hardware throughput.

The tool has its own Cargo workspace so the main workspace can build without GPU bindings.

**Environment.**

| Variable | Effect |
|---|---|
| `FS_PIANO_GPU` | `auto` (default; falls back to `cores` when no GPU backend is usable), `metal`, `cuda`, `cores` (the phase emulator on the CPU's performance cores), `cpu` (the same on one core) or `off` (plain CPU render) |
| `FS_PIANO_CPU_THREADS` | Threads for `cores` (default: performance cores on macOS, available parallelism elsewhere) |
| `FS_PIANO_GPU_CHECK=N` | Limits stretches to N steps and compares every step with `Instrument::step_linear_reference` from the same state. Reports the worst relative state, board-trace, contact-position and loss differences. |
| `FS_PIANO_GPU_REAL` | CUDA only: `double` (default) or `df64` |
| `FS_PIANO_GPU_ADD` | Metal: `sloppy` (default) or `ieee` double-float addition |
| `FS_PIANO_GPU_BENCH=0,1,...` | Times stretches from rest for each `P_SKIP` mask in kernel.h (0 is the real kernel), then exits |
| `FS_PIANO_GPU_BLOCKS`, `FS_PIANO_GPU_WARPS`, `FS_PIANO_GPU_DEVICE` | Overrides for the block budget, warps per block (default 8) and CUDA device |

**Configurations it models.**

- The contact-free step of the linear string and board bank, with or without string loss and board damping.
- Spatial viscous dampers (`--dampers estimated`, pad files, the preset), including the pedal and lifted keys.
- Whole output frames with 1–16 mechanics substeps per sample, including the default four. The bank and GPU run at the mechanics rate; the physical microphone receives every substep trace.

The GPU path does not model felt dampers, point-drag dampers, exterior radiation, the cavity, string stretching or hammer footprints. CPU rendering is also required without a physical microphone (`--diagnostic-volume`) and when the instrument is observed between steps (`--bridge-trace-csv`); explicit CUDA/Metal selection refuses those modes before construction. With the GPU path the CPU's own steps carry the dampers on reduced coordinates, as `--fast-dampers` does (the same flows; rounding differs at about 1e-16). With `FS_PIANO_GPU=auto`, unsupported configurations render on the CPU and a GPU failure during rendering switches the remaining stretches to the CPU phase emulator. Explicit `FS_PIANO_GPU=cuda` or `metal` requires that backend: unsupported configurations and initialization failures stop before rendering, and a backend failure during rendering returns an error instead of switching to CPU. Ordinary CPU hammer/contact steps within a GPU render are unchanged.

## How it works

**Split.** The hammers, the felt and every contact stay on the CPU (`grand_piano::audio::Accelerator`).

- The planner (`Instrument::contact_free_steps`) flies the active hammers forward against each string's amplitude bound. The stretch it allows runs on the GPU, up to the next control event and at most 2048 steps.
- The GPU reports every step's contact positions. The CPU then replays the hammers' free flight against those positions (`Instrument::advance_hammers_external_stretch`), stepping active hammers frame-by-frame with atomic rollback while advancing inactive separated felt-relaxation creep memory analytically once per stretch (`try_advance_zero_force_steps`).
- On a refusal, hammer/contact state and accounting are restored to the start of that output frame. Only preceding complete frames are rerun on the backend; the CPU takes the refused frame. Planner prefixes and check limits round down to complete output frames, so controls and the render horizon keep their output-sample clock.
- Contact frames run on a persistent CPU worker pool (`ContactPool` in `parallel.rs`, capped at 8 threads) using the same composed damper half-step as the GPU. On multi-frame renders without intermediate trace exports, `AudioStream::render_interleaved_block` pipelines Rayleigh microphone filtering on a scoped thread behind GPU/contact stretches, producing bit-identical `f64` samples.

**Step as phases (`plan.rs`).** One contact-free step (damp, predict, finish with zero force, commit, damp) is linear in the bank state. The work splits into one item per bridge group (its string modes, damper pads and contacts) and one per board coordinate. Items meet only through small vectors, and every coupling is a product with a matrix composed on the host from the bank's own operators. Composing the pad damper solve into a single-barrier half-step (`plan::HalfPad`), distributing multi-warp pad reductions, keeping per-mode coordinates register-resident, and precomputing step constants (`SLD`/`SLB`/`SBINV`) cuts the kernel to 5 grid barriers per step with dampers engaged and 3 without. In exact arithmetic it is the CPU's step; only the rounding differs.

**Dampers in station space.** Each pad's chain of rank-one flows is written as three products, precomposed per pedal state (`plan::ChainOp`): u = S'v, c = T u, v += S c. The superposed form (`dampers::Prepared::apply_superposed`) couples pads through the board. A damper call therefore needs only each station's speed u. The changes accumulate as S Δ, which reaches the string velocities once per step.

**Precision.**

- Apple GPUs have no FP64, so Metal uses double-float pairs (about 48 bits), with fast math off.
- CUDA uses `double` by default.

**Grid barrier and residency.** All blocks must be resident at once.

- CUDA guarantees residency with a cooperative launch.
- Metal does not guarantee it, so the kernel launches at most one threadgroup per GPU core (`gpu-core-count`; more hung).
- The Metal barrier also aborts when a wait lasts far longer than any phase. The host then reruns the stretch from its saved state. The end-of-run line counts these reruns.

**On the CPU (`cores`).** The same phases run on the CPU cores (parallel.rs). Each thread owns a run of bridge groups and board rows, and the threads meet at a spin barrier between phases. Every item's arithmetic is the single-core emulator's, so states and traces are bit-identical to it.

## Measured (Apple M5 Ultra, 80-core GPU)

Current one-substep Strandbar piano (`--preset steinway-d --substeps 1 --fast-dampers --board-band-hz 2400 --board-reduction 128,64,200,400,800,1600,2300`, 833,664 steps, 260 notes; one-substep timings do not qualify four-substep throughput):

| | 1.5 s excerpt (72,000 steps) | Full stem (17.368 s, 833,664 steps) |
|---|---|---|
| CPU (`FS_PIANO_GPU=off`, one core) | 85.6 s | — |
| Metal (prior 7-barrier baseline) | — | 133.1 s |
| Metal (5-barrier + 8-thread `ContactPool` + stretch replay + pipelined mic) | **4.6 s** (18.6× vs CPU) | **54.8–54.9 s** total wall (`52.7–54.3 s` render loop; 97.9 % GPU) |

Full-stem wall-time breakdown (54.78 s / 54.94 s across two runs): 45.3–46.2 s GPU (815,861 steps, 55.5–56.7 µs/step), 4.41–4.92 s 8-thread `ContactPool` (17,803 contact steps, 248–277 µs/step), 0.56 s stretch hammer replay (down from 39.2 s), 1.18–1.23 s damper rebuilds, with microphone filtering overlapped behind GPU stretches.

Historical one-substep Strandbar piano (`--fast-dampers`, default board band):

| | 4 s excerpt (192,000 steps, 46 notes) | Full stem (17.4 s, 833,664 steps, 260 notes) |
|---|---|---|
| CPU (`FS_PIANO_GPU=off`, one core) | 208.8 s | 929.1 s |
| Metal (historical 7-barrier) | 22.1 s (97.5 % of steps on the GPU) | 94.5 s (97.8 % on the GPU) |

**Contact-free step cost (2048-step stretches from rest).**

| Backend | Dampers engaged | Dampers lifted |
|---|---|---|
| Metal (5-barrier, `--board-band-hz 2400`) | **52.4 µs** (was 83.7 µs) | **23.0 µs** (was 28.3 µs) |
| Metal (historical 7-barrier) | 80 µs | 28 µs |
| `cores`, 12 performance cores (historical, busy host) | 103–115 µs | 33–35 µs |
| `cpu`, one core (historical) | 613 µs | |

**Agreement with the CPU render.**

- Output, 1.5 s excerpt (`--board-band-hz 2400`): `2.40e-10` relative RMS vs 1-core CPU (`max 7.45e-9 Pa`, well below `< 1e-9`).
- Determinism, full 17.368 s stem (two 833,664-sample Float32 runs): `0.00e0` relative RMS and `0.00e0` max abs (bit-identical); ledger closure `6.40e-14 J`, worst substep defect `2.28e-15 J`.
- Step by step (`FS_PIANO_GPU_CHECK=64`, 70,243 steps / 1,106 stretches on the 1.5 s excerpt): state `1.39e-13` relative, board trace `2.97e-13`, contact positions `6.27e-17 m`, losses `8.93e-12`, ledger closure `-1.13e-14 J`.
- Historical full stem (default board band): `2.3e-10` relative RMS (`max 6e-8 Pa`), `0.0000 dB` in every octave, ledger closure `1.5e-13 J`.

## Measured (RTX 4090, CUDA, `double`)

The 4 s excerpt on trj's RTX 4090 matches the CPU render made on the M5 Ultra:

- 1.2e-14 relative RMS (max 3.6e-12 Pa at a 3.8 Pa peak) and 0.0000 dB in every octave;
- the same stored energy to 9 digits; ledger closure 2e-14 J;
- step by step (`FS_PIANO_GPU_CHECK=64`, 35,000 steps): state 9.2e-15 relative, board trace 8.7e-14, contact positions 6e-18 m, losses 3.2e-13.

Speed was not measurable there. The host ran at load 160, so its CPU work took about ten times longer than usual: damper rebuilds took 49 s instead of under 0.3 s. The GPU stepped at 325 µs per step. A re-check on 2026-12-19 found `trj` still under heavy load (load average 125.6) with `nvidia-smi` failing due to `NVML: Driver/library version mismatch (NVML library version: 595.112)`. The CUDA backend source (`cuda.rs`) was updated alongside `kernel.h` for the 5-barrier composed half-step, but quiet-host CUDA build/timing remains blocked on `trj` recovery under bead `frankensim-y3yoo`.

