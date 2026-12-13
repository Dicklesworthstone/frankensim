"""Join the phrase renders, draw their spectrograms and measure every note's pitch (run on trj: numpy + PIL).

usage: python3 phrasekit.py JOBS_DIR PLAN.json EXTRA.json OUT_DIR [--piano]
       python3 phrasekit.py --piano [--piano-board BOARD.bin] OUT_DIR
       python3 phrasekit.py --cello-shell CAPTURED_DIR STEADY_DIR OUT_DIR
  JOBS_DIR   the per-note and native renders (jobs2/)
  PLAN.json  phrases.py's plan
  EXTRA.json [{id, family, kind, title, audio, how, notes?: [[at, dur, note, wav?]]}]: clips that already exist
             (the piano and kit phrases of frankensim.org/music, the playable notes cut into a row)
OUT_DIR/<id>.wav (16-bit, peak -1 dBFS), OUT_DIR/<id>.webp (log-frequency spectrogram), OUT_DIR/phrases.json.
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from pitchlib import f0_samples, midi_of, read_wav, resample as pitchlib_resample  # noqa: E402

JOBS = PLAN = EXTRA = OUT = None  # set by main(); analyze.py imports spectrogram() without them
SR = 48000
CONTROL_KINDS = ("bow-motion", "breath-motion", "breath-release", "microphone", "jet-drive", "jet-length", "jet-width", "mouth-loss")
PX_PER_S, HEIGHT, RANGE_DB = 110, 380, 80.0
VIBRATO_SETTLED_S = 0.26  # a sung note's onset is over: the unmodulated vowels hold one pitch from here to their release
# magma, 9 anchors
MAGMA = np.array([[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122], [229, 80, 100],
                  [251, 135, 97], [254, 194, 135], [252, 253, 191]], float)


def hz(note):
    m = midi_of(note)
    return None if m is None else 440.0 * 2 ** ((m - 69) / 12)


def resample(x, sr):
    return pitchlib_resample(x, sr, SR)


def decode(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         check=True, capture_output=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, "<f4").astype(float)


def load(rel):
    x, sr = read_wav(JOBS / rel if JOBS else Path(rel))
    return resample(x, sr), sr


def spectrogram(x, f_lo, f_hi):
    n, hop, nfft = 2048, SR // 200, 8192
    win = np.hanning(n)
    pad = np.concatenate([np.zeros(n // 2), x, np.zeros(n)])
    frames = 1 + (len(pad) - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    mag = np.abs(np.fft.rfft(pad[idx] * win, nfft, axis=1))
    db = 20 * np.log10(mag + 1e-12)
    db -= db.max()
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    rows = f_lo * (f_hi / f_lo) ** (1 - np.arange(HEIGHT) / (HEIGHT - 1))
    img = np.stack([np.interp(rows, freqs, fr) for fr in db], axis=1)  # HEIGHT x frames
    width = max(600, min(2600, round(len(x) / SR * PX_PER_S)))
    cols = np.linspace(0, frames - 1, width)
    img = np.stack([np.interp(cols, np.arange(frames), r) for r in img])
    v = np.clip((img + RANGE_DB) / RANGE_DB, 0, 1) * (len(MAGMA) - 1)
    lo = np.floor(v).astype(int).clip(0, len(MAGMA) - 2)
    frac = (v - lo)[..., None]
    rgb = MAGMA[lo] * (1 - frac) + MAGMA[lo + 1] * frac
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def pitch(x, a, b, want, *, overlapping=False):
    """Pitch of x[a:b] seconds; cents against the wanted note (None for chords or no target)."""
    seg = x[int(a * SR):int(b * SR)]
    if len(seg) < 0.05 * SR:
        return None
    f, clarity = f0_samples(seg, SR)
    if not f:
        return None
    if overlapping:
        # A lower key can still sound through the board. The monophonic
        # octave correction below would count that line as a subharmonic.
        # Keep pitchlib's period and harmonic-contrast estimate unchanged.
        target = hz(want) if want else None
        return dict(f0_hz=round(f, 2), periodicity=round(clarity, 3),
                    cents=round(1200 * math.log2(f / target), 1) if target else None)
    # A fundamental must have odd harmonics. When f itself sits 20 dB under 2f and the levels at f, 3f, 5f stand 12 dB
    # or more below those at 2f, 4f, 6f, the period the autocorrelation chose is twice the true one (it happened on
    # bowed-bass notes whose 2f carries the energy): halve it, and say so.
    n = 1 << 17
    mag = np.abs(np.fft.rfft(seg[:n] * np.hanning(min(len(seg), n)), n))
    db = 20 * np.log10(mag / (mag.max() or 1) + 1e-12)
    freqs = np.fft.rfftfreq(n, 1 / SR)

    def level(fx):
        sel = (freqs >= fx * 0.98) & (freqs <= fx * 1.02)
        return float(db[sel].max()) if sel.any() else -120.0

    f_ac = f
    folded = 0
    while 6 * f < SR / 2 and folded < 3:
        odd = np.mean([level(k * f) for k in (1, 3, 5)])
        even = np.mean([level(k * f) for k in (2, 4, 6)])
        if odd >= even - 12 or level(f) >= level(2 * f) - 20:
            break
        f *= 2
        folded += 1

    # The converse: vibrato spreads the k-th harmonic k times as wide as the fundamental, so the autocorrelation at the
    # true period can sink under the candidates' bar while a strong upper harmonic stays sharp (a sung /a/ C3 at 131
    # Hz, its 7th harmonic 11 dB over the 1st, read 455 Hz and was folded up to that 7th harmonic). When every slot
    # j f/k (j = 1..k-1) carries a line within 25 dB of the level at f and 10 dB or more above the spectrum midway to
    # both neighbouring slots, f is the k-th harmonic of f/k: divide by the largest such k, and say so. A true pitch has
    # nothing between its own harmonics, so no k passes. After an octave fold only odd k are tried: an even one would
    # put back the period the fold found to have no odd harmonics.
    def floor(fx):
        sel = (freqs >= fx * 0.98) & (freqs <= fx * 1.02)
        return float(np.median(db[sel])) if sel.any() else -120.0

    divided, f_fold = 1, f
    ref = level(f)
    for k in range(8, 1, -1):
        g = f / k
        if (k % 2 or not folded) and g >= 30 and all(
                level(j * g) >= ref - 25 and level(j * g) - max(floor((j - 0.5) * g), floor((j + 0.5) * g)) >= 10
                for j in range(1, k)):
            divided = k
            break
    f /= divided
    t = hz(want) if want else None
    out = dict(f0_hz=round(f, 2), cents=None if not t else round(1200 * math.log2(f / t), 1), periodicity=round(clarity, 3))
    if divided > 1:
        moved = f", which the octave check moved to {f_fold:.1f} Hz" if folded else ""
        out["harmonic_check"] = (f"the autocorrelation read {f_ac:.1f} Hz{moved}: harmonic {divided} of {f:.1f} Hz, "
                                 f"whose every lower harmonic carries a line; corrected")
    elif folded:
        out["octave_check"] = f"the autocorrelation's period was {2 ** folded}x too long (no odd harmonics); corrected"
    return out


def whole_cycles(x, a, b, rate, m, want):
    """m, a pitch() row, read again as the mean frequency of x[a:b] seconds over the whole cycles of a vibrato at `rate` Hz.

    One autocorrelation across a swing does not read its centre: it favours the loud moments, and sung notes are louder
    in the low half of the swing (/e/ C4 read -75 cents with its swing centred near -5). So count the fundamental's
    cycles instead: its phase advance over a whole number of vibrato cycles weighs every moment alike, whatever the
    level does. m's f0_hz only has to be within a tenth of the note, to find the band. This is a mean of frequency, not
    of cents: at +-90 cents it stands about 1.2 cents above the mean of cents. On the ten unmodulated vowels it agrees
    with pitch() within 0.15 cents.

    A first reading more than 600 cents ABOVE the written note is a lock on an upper harmonic or a formant (the vowel
    phrase's /e/ C3 read 1919.87 Hz, about its 15th harmonic, where its second formant sits), and counting cycles in a band
    around it counts that harmonic. Then the band is seeded at the written note instead, and the row says seeded. A first
    reading below the note stands as read: a subharmonic or an octave-low reading can be the render's own fault, and this
    must not hide one."""
    cycles = int((b - a) * rate)
    if cycles < 1:
        return m
    t = hz(want) if want else None
    seeded = bool(t and m["f0_hz"] > t * 2 ** (600 / 1200))
    f, n = (t if seeded else m["f0_hz"]), int(round(cycles / rate * SR))
    i = int((a + b) / 2 * SR) - n // 2
    lo = max(0, i - SR // 10)  # a margin either side keeps the band filter's edges off the span
    seg = x[lo:i + n + SR // 10 + 1]
    off = np.abs(np.fft.fftfreq(len(seg), 1 / SR) - f) / f
    gain = np.where(off <= 0.2, 1.0, np.where(off >= 0.3, 0.0, 0.5 + 0.5 * np.cos(np.pi * (off - 0.2) / 0.1)))
    phase = np.unwrap(np.angle(np.fft.ifft(np.fft.fft(seg - seg.mean()) * gain)))
    f = float(phase[i - lo + n] - phase[i - lo]) / (2 * math.pi) * SR / n
    # periodicity too: one span across a swing has no single period to repeat, and /e/ C4 read as no steady pitch for it.
    # Windows this short read lower on any tone: the unmodulated vowels give 0.81 to 0.90 here and 0.99 on the long span.
    w = SR // 25
    clear = np.median([f0_samples(x[j:j + w], SR)[1] for j in range(i, i + n - w, w)])
    out = dict(m, f0_hz=round(f, 2), cents=None if not t else round(1200 * math.log2(f / t), 1),
               periodicity=round(float(clear), 3), whole_cycles=cycles)
    if seeded:
        out["seeded"] = True
    return out


def fade_out(y, at, secs):
    """Silence y from `at` on, over `secs` (a stopped string, a tongued note's end)."""
    i = int(round(at * SR))
    if i >= len(y):
        return
    f = int(secs * SR)
    seg = y[i:i + f]
    y[i:i + len(seg)] = seg * np.linspace(1, 0, f)[:len(seg)]
    y[i + f:] = 0


def place(out, x, at):
    i = int(round(at * SR))
    end = i + len(x)
    if end > len(out):
        out = np.concatenate([out, np.zeros(end - len(out))])
    out[i:end] += x
    return out


def finish(pid, fam, kind, title, how, x, notes, f_hi, extra=None, *, control=None):
    peak = np.max(np.abs(x))
    if control is not None:
        if len(control) != len(x):
            raise ValueError(f"{pid}: control must use the same time span")
        peak = max(peak, np.max(np.abs(control)))
    peak = peak or 1.0
    y = x / peak * 10 ** (-1 / 20)
    with wave.open(str(OUT / f"{pid}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype("<i2").tobytes())
    f_lo = 30.0 if fam in ("double-bass", "kit", "piano") else 50.0
    spectrogram(x, f_lo, f_hi).save(OUT / f"{pid}.webp", quality=88, method=6)
    doc = dict(id=pid, family=fam, kind=kind, title=title, how=how, audio=f"{pid}.wav", map=f"{pid}.webp",
               duration_s=round(len(x) / SR, 3), f_lo_hz=f_lo, f_hi_hz=f_hi, range_db=RANGE_DB, notes=notes)
    if extra:
        doc.update(extra)
    if control is not None:
        tag = "control" if fam == "piano" or kind in CONTROL_KINDS else "fixed" if kind == "jet-angle" else "rest"
        doc[f"{tag}_audio"] = f"{pid}-{tag}.wav"
        with wave.open(str(OUT / doc[f"{tag}_audio"]), "wb") as w:
            w.setparams((1, 2, SR, 0, "NONE", "not compressed"))
            w.writeframes((control / peak * 10 ** (-1 / 20) * 32767).astype("<i2").tobytes())
    return doc


HOW = {
    "detache": "Each note is its own render: the open-string description with the string shortened by 2^(-n/12) "
               "(a rigid stop, no finger on the string) and the bow lifted at the end of the note. The renders are "
               "placed at their note times; a note on the same string stops the one before (40 ms fade), a note on "
               "another string lets it ring.",
    "tongued": "Each note is its own render of that fingering's committed description, only its duration changed; "
               "the renders are placed at their note times with a 30 ms fade where one note meets the next.",
    "cut": "Every note this family can play today, each from its own render (the committed description of that "
           "fingering, string or setting, unchanged), cut to its slot with a 40 ms fade. The pitch under each note "
           "is measured on the render.",
    "legato": "Each vowel is its own render (tract shape and fold settings are fixed within a render); consecutive "
              "vowels are joined with 80 ms crossfades, the later vowel entering after its own onset.",
}


def piano_phrases(board=None):
    """Use the same sample-ordered CSV inputs as the offline grand piano."""
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "apps/instrument-lab/tools"))
    from piano_workloads import score_events

    index = json.loads((root / "data/instruments/phrases/index.json").read_text())
    renderer = Path(__file__).with_name("piano.mjs")
    for entry in index["families"]["piano"]:
        if entry["sample_rate_hz"] != SR:
            raise ValueError("expected 48 kHz piano controls")
        frames = round(entry["duration_seconds"] * SR)
        score = (root / entry["performance_path"]).read_bytes()
        events = list(score_events(score, frames))
        kind = entry["kind"]
        setup, runs = {}, []
        inspect_at = None
        if kind == "slur":
            inspect_at = next(s for s, ev, k, _ in events if ev == "note_on" and k == 64)
        elif kind == "articulation_change":
            inspect_at = next(s for s, ev, k, _ in events if ev == "note_off" and k == 60)

        def play(rows, *, embedded_control=False):
            request = dict(events=rows, frames=frames, inspectAt=inspect_at,
                           boardPath=str(board) if board is not None and not embedded_control else None)
            result = subprocess.run(["node", str(renderer)], timeout=300,
                                    input=json.dumps(request).encode(),
                                    capture_output=True)
            if result.returncode:
                raise RuntimeError(f"{kind}: {result.stderr.decode(errors='replace').strip()}")
            audio = np.frombuffer(result.stdout, dtype=np.float32).astype(float)
            info = json.loads(result.stderr.splitlines()[-1])
            if len(audio) != frames or not np.isfinite(audio).all() or not audio.any():
                raise ValueError(f"{kind}: invalid piano pressure")
            runs.append(info.pop("run"))
            print(entry["phrase_id"], f"{runs[-1]['peakPa']:.5g} Pa peak")
            if embedded_control:
                fields = ("boardCoordinates", "boardExactLowModes")
                builtin = {k: info.pop(k) for k in fields}
                if info != {k: v for k, v in setup.items() if k not in (*fields, "boardSha256")}:
                    raise ValueError("piano changed beyond the board")
                setup["controlBoard"] = builtin
            elif setup and setup != info:
                raise ValueError("piano model changed during comparison")
            else:
                setup.update(info)
            return audio

        def emit(suffix, gesture, title, how, x, notes=(), control=None):
            source = "supplied" if setup.get("boardSha256") else "embedded"
            origin = (f"Instrument Lab’s reduced piano at {SR} Hz, {source} soundboard "
                      f"with {setup['boardCoordinates']} coordinates. "
                      "One continuous simulation per clip. ")
            extra = dict(native=True, piano=dict(**setup, inspect_at=inspect_at, runs=runs.copy(),
                         score=entry["performance_path"],
                         score_sha256=hashlib.sha256(score).hexdigest()))
            runs.clear()
            return finish(f"piano__{suffix}", "piano", gesture, title, origin + how,
                          x, list(notes), 12000, extra, control=control)

        if kind == "slur":
            # Both voices run from time zero. Remove only the predecessor's
            # key events, never its samples from an already rendered waveform.
            for name, travel, label in [("down", 1, "down"), ("half", 0.5, "halfway"), ("up", 0, "up")]:
                played = [(s, ev, k, travel if ev == "sustain" and v == 1 else v) for s, ev, k, v in events]
                rested = [row for row in played if row[2] != 57]
                x = play(played)
                if name == "up":
                    pedal_up, up_run = x, runs[-1]
                yield emit("pedal-" + name, "pedal", "A3 to E4, pedal " + label,
                           "A3 sounds at 0.10 s and its key lifts at 0.50 s. The control leaves A3 silent. "
                           "Both strike E4 at 1 s at 2 m/s and lift its key at 1.80 s. "
                           f"Pedal travel stays at {travel:g} until 2.20 s, then returns to zero.",
                           x, control=play(rested))
            # Catch only the damper raised at the midpoint of A3. Keep both
            # hammer strikes and reuse the complete pedal-up run as the control.
            caught = [row for row in events if row[1] != "sustain"]
            start, stop = [s for s, _, k, _ in caught if k == 57]
            caught.extend([((start + stop) // 2, "sostenuto", 0, 1),
                           (events[-1][0], "sostenuto", 0, 0)])
            x = play(sorted(caught))
            runs.append(up_run)
            yield emit("sostenuto", "sostenuto", "Catch A3 with the middle pedal",
                       "Both clips strike A3 at 0.10 s and E4 at 1 s. Sostenuto goes down at 0.30 s "
                       "in the first clip. A3 rings after its key lifts at 0.50 s. E4 is played later, "
                       "so its damper falls at 1.80 s. The pedal releases A3 at 2.20 s.",
                       x, control=pedal_up)
        elif kind == "articulation_change":
            # Omit both the silent presses and their releases. Keep every hammer strike.
            free = [row for row in events if row[1] != "silent_key_down"
                    and not (row[1] == "note_off" and row[0] == inspect_at)]
            yield emit("silent-keys", "silent-keys", "A bass note under silently held keys",
                       "C4, E4 and G4 go down silently until 1.50 s in one clip. Both strike C3 at 0.10 s "
                       "at 4 m/s, lift it at 0.32 s and play the chord at 2 s. The sustain pedal stays up.",
                       play(events), control=play(free))
        else:
            scale = kind == "scale"
            if not scale and kind != "dynamics_change":
                raise ValueError(f"unsupported piano performance {kind}")
            x, notes = play(events), []
            for on, off in zip(events[::2], events[1::2], strict=True):
                start, action, key, speed = on
                if action != "note_on" or off[1:3] != ("note_off", key):
                    raise ValueError("expected alternating piano strikes and releases")
                note = "C C# D D# E F F# G G# A A# B".split()[key % 12] + str(key // 12 - 1)
                at, end = start / SR, off[0] / SR
                m = pitch(x, at + 0.15, end - 0.05, note, overlapping=True)
                notes.append(dict(at=at, dur=round(end - at, 4), note=note, hammer_m_s=speed,
                                  target_hz=round(hz(note), 2), decays=True, **(m or {})))
            if scale:
                how = "Each hammer starts at 2 m/s. The sustain pedal stays up."
                control = None
                if board is not None:
                    control = play(events, embedded_control=True)
                    how += (f" The second clip uses the embedded board with "
                            f"{setup['controlBoard']['boardCoordinates']} coordinates. "
                            "Both clips share one gain. Board geometry and bridge positions can also differ.")
                yield emit("scale", "scale", "C major, one octave", how, x, notes, control=control)
            else:
                yield emit("dynamics", "dynamics", "Three strikes on A3",
                           "The hammer starts at 0.6, 2 and 4.5 m/s. The sustain pedal stays up. "
                           "Una corda shifts the hammer to strike one fewer string at each speed. "
                           "Both clips share one gain.",
                           x, notes, control=play([(0, "una_corda", 0, 1), *events]))


def cello_shell(captured, steady):
    """Compare two native Lab runs, plotting the actual fixed contact in both."""
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root / "apps/instrument-lab/tools"))
    from render_material_strings import bow_schedule
    from string_instrument_description import CAPTURE_HZ, StringInstrumentDescription, cello_motion

    desc = root / "data/instruments/descriptions"
    cello = StringInstrumentDescription.load(desc / "cello/description.tsv")
    source = desc / "players/cello-open-strings-bow-kinematics-pamies-vila-2024.tsv"
    base = (captured / "performance.material-strings").read_text()
    head = base.split("\nschedule\n")[0].splitlines()
    audio = next(r.split() for r in head if r.startswith("audio "))
    string = next(r.split() for r in head if r.startswith("string "))
    body = (captured / "body.profile").read_bytes()
    if (not body.startswith(b"frankensim-string-body-v4") or (steady / "body.profile").read_bytes() != body
            or "strings 4" not in head or "diameter_ks510_d3" not in next(r for r in head if r.startswith("section "))
            or not any(r.startswith("cavity physical-neck ") for r in head)):
        raise ValueError("expected matching four-string cello shells with a D3 first string and air cavity")
    for pack in captured.glob("*.fsmatpk"):
        if pack.read_bytes() != (steady / pack.name).read_bytes():
            raise ValueError(f"the control changed {pack.name}")
    for first, last in ((1897, 2165), (2404, 2688)):
        trace = cello_motion(source, first, last)
        bow = dict(held="speed", shell=True, capture_hz=CAPTURE_HZ, control_hz=1920)
        for directory, side, hold in ((captured, "sim", "neither"), (steady, "control", "speed")):
            card = cello.lower_bow_motion("D3", trace, hold=hold, control_hz=bow["control_hz"])
            expected = bow_schedule(base, card, 0, None, mean_station=True)
            if expected != (directory / "performance.material-strings").read_text():
                break
            pos = next(float(r.split()[-1]) for r in expected.splitlines() if r.startswith("initial\t"))
            beta = 1 - pos / float(string[8])
            bow[side] = [(v, beta) for v, _ in cello.bow_motion_knots("D3", trace, hold)]
            with wave.open(str(directory / "render.wav")) as wav:
                if wav.getnframes() != int(audio[2]) or int(audio[1]) != SR:
                    raise ValueError(f"{directory}: expected the complete 48 kHz stroke")
        else:
            return render_planned(f"cello/shell-D3-{first}", dict(
                family="cello", kind="bow-motion", title="Open D3 on a four-string cello body",
                native=captured.resolve() / "render.wav", control=steady.resolve() / "render.wav",
                bow_motion=bow, seq=[("D3", (last - first) / CAPTURE_HZ)], start_s=0,
                how=f"One bowed string, three free strings and an air cavity. Both runs fix the contact at "
                    f"{beta:.2%} of the speaking length from the bridge. The second steadies the speed in the "
                    f"middle while preserving travel. D3 and the {float(cello.notes['D3']['bow_force_N']):.3f} N "
                    f"load are assumptions. Bow motion from Pamies-Vila et al. (2024), frames {first}–{last}, "
                    "doi.org/10.5281/zenodo.10696680, CC BY 4.0."))
    raise ValueError("expected a captured D3 and its steady-speed control at the same mean contact point")


def main():
    global JOBS, PLAN, EXTRA, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piano", action="store_true", help="include Instrument Lab's reduced piano")
    parser.add_argument("--piano-board", type=Path, metavar="BOARD.bin",
                        help="include piano phrases using a gen_board file in place of the embedded board")
    parser.add_argument("--cello-shell", nargs=2, type=Path, metavar=("CAPTURED_DIR", "STEADY_DIR"),
                        help="compare two native four-string D3 runs made with --bow-mean-station")
    parser.add_argument("inputs", type=Path, nargs="*", metavar="INPUT")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if len(args.inputs) != 3 and not ((args.piano or args.piano_board or args.cello_shell) and not args.inputs):
        parser.error("supply JOBS_DIR PLAN.json EXTRA.json or --piano or --cello-shell DIR DIR before OUT_DIR")
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    docs = []
    if args.inputs:
        JOBS, PLAN, EXTRA = args.inputs
        for pid, p in json.loads(PLAN.read_text()).items():
            docs.append(render_planned(pid, p))
        for e in json.loads(EXTRA.read_text()) if EXTRA.exists() else []:
            docs.append(render_extra(e))
    if args.piano or args.piano_board:
        docs.extend(piano_phrases(args.piano_board))
    if args.cello_shell:
        docs.append(cello_shell(*args.cello_shell))
    (OUT / "phrases.json").write_text(json.dumps(dict(phrases=docs, pitch_method=(
        "Candidate periods from the autocorrelation of the note's steady part, checked against its spectrum: a period "
        "with no line at its own frequency whose lines all fall at multiples of k is k times too long and is moved; "
        "of the rest, the lowest with 70 % of the best harmonic contrast wins. The reduced piano stops here because "
        "earlier keys can still be sounding. For single voices a pitch f whose every lower slot j f/k "
        "(j < k) also carries a line, as when vibrato blurs the true period and an upper harmonic's own period wins, "
        "is the k-th harmonic of f/k and is moved down, and the note says so. A note whose autocorrelation peak "
        "stays under 0.5 has no steady pitch.")), indent=1))
    print(len(docs), "phrases")


def render_planned(pid, p):
    fam, kind = p["family"], p["kind"]
    sid = pid.replace("/", "__")
    f_hi = 12000.0
    if "native" in p:  # one continuous render, notes from its schedule
        x, sr = load(p["native"])
        control = None
        pair = "control" if kind in CONTROL_KINDS else "fixed" if kind == "jet-angle" else "rest"
        if pair != "rest" or pair in p:
            control, control_sr = load(p[pair])
            if control_sr != sr:
                raise ValueError(f"{pid}: control uses a different sample rate")
        f_hi = min(f_hi, 0.45 * sr)
        notes, t = [], p.get("start_s", 0.25)
        for k, (note, d) in enumerate(p["seq"]):
            # A pressure break belongs to the continuous audio, outside the
            # first note's pitch window and its highlighted time span.
            if k == 1 and "entry_s" in p:
                t = p["entry_s"]
            m = pitch(x, t + min(0.3, d * 0.45), t + d - 0.06, note)
            notes.append(dict(at=round(t, 3), dur=d, note=note, target_hz=round(hz(note), 2), **(m or {})))
            t += d
        how = p.get("how") or ("One render: the player's mouth pressure and lip pre-stress change during it, so every note "
               "transition happens inside the simulation. " + ("Each note is tongued: the pressure drops to zero "
               "over 30 ms, then rises to that note's attack pressure and settles to its sustain pressure."
               if kind != "slur" else "The pressure stays at 14 kPa; only the lip tightens and relaxes, "
               "so the lip and the bore find each note themselves."))
        extra = dict(native=True)
        if kind in ("jet-drive", "mouth-loss"):
            # Keep the register each jet actually captured, even an octave off.
            note = notes[0]
            held = pitch(control, note["at"] + 0.3, note["at"] + note["dur"] - 0.06, note["note"])
            if note.get("f0_hz") and held and held.get("f0_hz"):
                first, second = (("the integrated profile", "lumped momentum") if kind == "jet-drive"
                                 else ("the exposed strip", "the jet opening"))
                how += (f" The sustained pitch is {note['f0_hz']:.1f} Hz with {first} "
                        f"and {held['f0_hz']:.1f} Hz with {second}.")
        player_motion = p.get("player_motion")
        width_pair = kind == "jet-width"
        returning = kind == "jet-length" and p.get("timing") == "return"
        has_width = width_pair or returning or bool(player_motion)
        travel = kind == "jet-length" or has_width
        if kind in ("breath-motion", "breath-release") or p.get("jet_offset") or travel:
            # Keep the commanded pressure separate from the microphone signal.
            extra["breath"] = {}
            if kind == "breath-release":
                extra["audition_notes"] = [notes[0]["note"]]
            if travel:
                extra.update(jet_length={}, audition_notes=p.get("audition_notes", []))
                if player_motion:
                    extra.update(player_motion=player_motion, jet_width={}, audition_notes=[notes[0]["note"]])
                elif returning:
                    extra.update(jet_width={}, timing="return")
                elif width_pair:
                    extra["jet_width"] = {}
                else:
                    extra["timing"] = p["timing"]
            for side, key in (("sim", "native"), ("control", pair)):
                card = (JOBS / p[key]).with_suffix(".performance").read_text()
                body, schedule = card.split("frankensim-gesture-schedule-v1\n")
                blow, _, motion = schedule.partition("track\tlip\tjet-length\n" if travel else "track\tangle\tjet-angle\n")
                motion, _, width = motion.partition("track\tspan\tjet-width\n")
                rows = blow.splitlines()
                hz_control = int(rows[0].split()[1])
                turning = p.get("jet_offset") and side == "sim"
                count = 3 if has_width else 2 if turning or travel else 1
                if (bool(motion) != bool(turning or travel) or bool(width) != (count == 3) or rows[1:4] != [
                        f"tracks\t{count}", "track\tblow\tblowing-pressure", "initial\tpressure-pa\t0e0"]):
                    raise ValueError(f"{pid}: unexpected pressure or jet tracks")
                extra["breath"][side] = dict(hz=hz_control,
                    events=[[float(e[i]) for i in (1, 2, 4)] for e in map(str.split, rows[5:])])
                if not (turning or travel):
                    continue
                flue = next(line.split() for line in body.splitlines() if line.startswith("flue "))
                receiver = next(line.split() for line in body.splitlines() if line.startswith("receiver "))
                height, length, offset = map(float, flue[2:5])
                turns = motion.splitlines()
                events = [[float(e[i]) for i in (1, 2, 4)] for e in map(str.split, turns[2:])]
                if travel:
                    if side == "sim":
                        instrument = body
                    elif body != instrument:
                        raise ValueError(f"{pid}: jet comparison changed the instrument")
                    if turns[0].split()[:2] != ["initial", "length-m"] or float(turns[0].split()[2]) != length:
                        raise ValueError(f"{pid}: jet must start at the card's lip distance")
                    extra["jet_length"][side] = dict(hz=hz_control, initial=length, events=events)
                    extra["jet_length"]["band_hz"] = float(receiver[-1])
                    if has_width:
                        rows = width.splitlines()
                        initial = float(rows[0].split()[2])
                        spans = [[float(e[i]) for i in (1, 2, 4)] for e in map(str.split, rows[2:])]
                        if (initial != float(flue[1]) or [e[:2] for e in spans] != [e[:2] for e in events]
                                or not spans or spans[-1][2] != initial):
                            raise ValueError(f"{pid}: expected aligned lip tracks returning to their initial width")
                        if width_pair and (len(spans) != 2 or (spans[0][2] == initial) != (side == "control")):
                            raise ValueError(f"{pid}: expected a width excursion and a fixed control")
                        extra["jet_width"][side] = dict(hz=hz_control, initial=initial, events=spans)
                else:
                    if float(flue[5]) or turns[0].split() != ["initial", "angle-rad", "0e0"]:
                        raise ValueError(f"{pid}: expected zero initial tilt")
                    extra["jet_offset"] = dict(hz=hz_control, height_m=height, length_m=length, offset_m=offset,
                        band_hz=float(receiver[-1]), events=events)
            if player_motion:
                # A scale fragment can contain many small movements without
                # either octave shift. Match the clock and the played interval.
                breaths = extra["breath"]
                if (breaths["sim"] == breaths["control"]) != (player_motion == "lips"):
                    raise ValueError(f"{pid}: pressure must agree only on the lip comparison")
                for side in ("sim", "control"):
                    ramps = breaths[side]["events"][12:-4]
                    for key in ("jet_length", "jet_width"):
                        command = extra[key][side]
                        events = command["events"]
                        moves = any(e[2] != command["initial"] for e in events)
                        if ([e[:2] for e in events] != [e[:2] for e in ramps]
                                or moves != (side == "sim" and player_motion == "lips")):
                            raise ValueError(f"{pid}: expected aligned player readings and a fixed lip control")
                change = ramps[0][0]
            elif (travel or p.get("jet_offset")) and extra["breath"]["sim"] != extra["breath"]["control"]:
                raise ValueError(f"{pid}: jet comparison changed the breath")
            elif returning:
                a, b = (extra["jet_length"][side]["events"] for side in ("sim", "control"))
                ramps = extra["breath"]["sim"]["events"][-4:-1]
                start = extra["jet_length"]["sim"]["initial"]
                if (extra["jet_width"]["sim"] != extra["jet_width"]["control"]
                        or len(a) != 3 or len(b) != 3 or a[0] != b[0] or a[2] != b[2]
                        or a[1][:2] != b[1][:2] or [e[:2] for e in a] != [e[:2] for e in ramps]
                        or not (a[1][2] > start == b[1][2] == a[2][2])):
                    raise ValueError(f"{pid}: expected only the return distance to change")
                change = a[1][0]
            elif travel:
                together, shifted = (extra["jet_length"][s] for s in ("sim", "control"))
                lag = 0.0 if width_pair else {"early": -0.2, "late": 0.2}[p["timing"]]
                a, b = together["events"], shifted["events"]
                ramps = extra["breath"]["sim"]["events"][-3:-1]
                if (together["initial"] != shifted["initial"] or len(a) != 2 or len(b) != 2
                        or [e[:2] for e in a] != [e[:2] for e in ramps]
                        or any(u[1:] != v[1:] or abs(v[0] - u[0] - lag) > 1e-9 for u, v in zip(a, b))):
                    raise ValueError(f"{pid}: expected the same lip motion shifted by {lag:g} s")
                change = min(a[0][0], b[0][0])
            elif p.get("jet_offset"):
                change = extra["jet_offset"]["events"][0][0]
            else:
                # A held card can skip ramps entirely. Use the first change on either side.
                moving, held = (extra["breath"][side]["events"] for side in ("sim", "control"))
                change = next((min(a[0], b[0]) for a, b in zip(moving, held) if a != b), None)
                if change is None:
                    raise ValueError(f"{pid}: expected distinct breath commands")
            before = int(change * SR)
            if not np.array_equal(x[:before], control[:before]):
                raise ValueError(f"{pid}: flute sound differs before the commands separate")
        if kind == "bow-motion":
            if sr != SR or any(not 0 < np.max(np.abs(a)) < 32767 / 32768 for a in (x, control)):
                raise ValueError(f"{pid}: expected two audible 48 kHz bow renders with headroom")
            extra["bow_motion"] = p["bow_motion"]
        if "sweep" in p:
            extra["sweep"] = p["sweep"]
        return finish(sid, fam, kind, p["title"], how, x, notes, f_hi, extra, control=control)
    out = np.zeros(1)  # legato: one track, each vowel crossfaded into the last
    tracks = []  # otherwise one track per note, silenced when a later note takes its string (or, for winds, any note)
    notes = []
    for k, n in enumerate(p["notes"]):
        if n.get("refused"):  # the solver refused this note: its slot stays silent (its string is still stopped) and
            # the note row carries the refusal, so the page counts it as asked for and not played
            strings = set(n["string"].split("+")) if p["join"] == "detache" and n.get("string") else {None}
            for held, y in tracks:
                if held & strings:
                    fade_out(y, n["at"], 0.04 if p["join"] == "detache" else 0.03)
            row = dict(at=n["at"], dur=n["dur"], note=n["note"], refused=n["refused"])
            if "+" not in n["note"] and hz(n["note"]):
                row["target_hz"] = round(hz(n["note"]), 2)
            row.update({key: n[key] for key in ("string", "semitones") if key in n})
            notes.append(row)
            continue
        offset = n.get("offset_s", 0)
        if offset:
            # This beat is already on the timeline in the preceding render.
            prev = p["notes"][k - 1]
            if (p["join"] != "tongued" or k == 0 or prev.get("refused") or prev.get("wav") != n["wav"] or
                    prev["note"] != n["note"] or offset <= 0 or
                    round((prev.get("offset_s", 0) + prev["dur"] - offset) * SR) != 0 or
                    round((prev["at"] + prev["dur"] - n["at"]) * SR) != 0):
                raise ValueError(f"{pid}: discontinuous wind render at beat {k}")
            if round((offset + n["dur"]) * SR) > len(x):
                raise ValueError(f"{pid}: wind render ends before beat {k} finishes")
        else:
            x, sr = load(n["wav"])
        if p["join"] == "cut":  # a long held render, cut to its slot with a 40 ms fade
            x = x[:int((n["dur"] + 0.04) * SR)].copy()
            x[-int(0.04 * SR):] *= np.linspace(1, 0, int(0.04 * SR))
        if p["join"] == "legato":
            if k:
                x = x[int(0.12 * SR):]
                i = int(round(n["at"] * SR))
                ramp = np.linspace(0, 1, int(0.08 * SR))
                x[:len(ramp)] *= ramp
                tail = out[i:i + len(ramp)]
                out[i:i + len(tail)] = tail * ramp[::-1][:len(tail)]
                out[i + len(ramp):] = 0
            out = place(out, x, n["at"])
        elif not offset:
            # A bowed note stops whatever its own string (or strings, for a double stop) was playing and lets the
            # other strings ring; a wind note ends the one before.
            strings = set(n["string"].split("+")) if p["join"] == "detache" and n.get("string") else {None}
            for held, y in tracks:
                if held & strings:
                    fade_out(y, n["at"], 0.04 if p["join"] == "detache" else 0.03)
            tracks.append((strings, place(np.zeros(1), x, n["at"])))
        is_chord = "+" in n["note"]
        want = None if is_chord or p["family"] == "voice" else n["note"]
        if p["family"] == "voice":
            want = n["note"].split()[-1]
        lead = 0.16 if p["join"] == "legato" else (0.12 if p["join"] == "detache" else 0.08)
        if p["join"] == "cut":  # the held render's steady middle, as the playable-notes check measured it
            full = load(n["wav"])[0]
            m = pitch(full, 0.25 * len(full) / SR, 0.75 * len(full) / SR, want)
        else:
            m = None if is_chord else pitch(x if p["join"] != "legato" else load(n["wav"])[0],
                                            offset + lead, offset + max(lead + 0.06, n["dur"] - 0.04), want)
            if m and p.get("vibrato_hz"):  # legato, so this reads the note's own render and its times are the render's
                m = whole_cycles(load(n["wav"])[0], VIBRATO_SETTLED_S, max(lead + 0.06, n["dur"] - 0.04), p["vibrato_hz"], m, want)
        row = dict(at=n["at"], dur=n["dur"], note=n["note"])
        if offset:
            row["continues"] = True
        if not is_chord and want and hz(want):
            row["target_hz"] = round(hz(want), 2)
        if n.get("string"):
            row["string"] = n["string"]
        if "semitones" in n:
            row["semitones"] = n["semitones"]
        if m:
            row.update(m)
        notes.append(row)
    if tracks:
        # at least as long as the last note's slot, which a refused last note would otherwise leave off the map
        slots = int(round(max(n["at"] + n["dur"] for n in p["notes"]) * SR))
        out = np.zeros(max(slots, *(len(y) for _, y in tracks)))
        for _, y in tracks:
            out[:len(y)] += y
    # a plan may say how its renders were made (another engine than the cards); otherwise the join's own text
    return finish(sid, fam, kind, p["title"], p.get("how") or HOW[p["join"]], out, notes, f_hi, dict(native=False))


def render_extra(e):
    x = decode(e["audio"])
    notes = []
    for at, dur, note, *_ in e.get("notes", []):
        row = dict(at=at, dur=dur, note=note)
        if hz(note):
            row["target_hz"] = round(hz(note), 2)
            m = pitch(x, at + 0.15, at + dur - 0.05, note)
            if m:
                row.update(m)
        notes.append(row)
    doc = finish(e["id"], e["family"], e["kind"], e["title"], e["how"], x, notes, e.get("f_hi", 12000.0),
                 {k: v for k, v in e.items() if k in ("real_audio", "credit", "licence", "source")})
    if e.get("real_audio"):
        xr = decode(e["real_audio"])
        spectrogram(xr, doc["f_lo_hz"], doc["f_hi_hz"]).save(OUT / f"{e['id']}-real.webp", quality=88, method=6)
        peak = np.max(np.abs(xr)) or 1.0
        with wave.open(str(OUT / f"{e['id']}-real.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((xr / peak * 10 ** (-1 / 20) * 32767).astype("<i2").tobytes())
        doc.update(real=dict(audio=f"{e['id']}-real.wav", map=f"{e['id']}-real.webp", duration_s=round(len(xr) / SR, 3)))
    return doc


if __name__ == "__main__":
    main()
