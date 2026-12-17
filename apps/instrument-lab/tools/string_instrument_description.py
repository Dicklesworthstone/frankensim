#!/usr/bin/env python3
"""Unified string-instrument description (frankensim.string-instrument-description.v1).

Replaces per-note .material-strings/.performance card duplication and shell
`case "$note"` dispatch tables with one declarative instrument description
(bead frankensim-rc-1109-root-3gc12.12.2).

Modes declared by `instrument.mode`:
  - `per_note_string` (e.g., classical guitar): shared body/cavity/gas defaults,
    named physical strings (`string.<id>.*`), and playable notes (`note.<NOTE>.*`)
    that lower deterministically to `frankensim-material-strings-v3` cards and
    resolve per-string assembly options and compiled material packs.
  - `bowed_bank` (e.g., violin): shared multi-string bank card and shell assembly
    plus per-note open-string indices and bow gesture schedules (`note.<NOTE>.*`),
    lowering both the legacy `frankensim-bowed-performance-v1` bow cards and the
    complete bowed `material_strings` performance inputs.
  - `bowed_solo`: lower the legacy bow cards. For material rendering a note
    can supply its own complete performance, including the physical bow gesture.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import pathlib
import struct
import subprocess
import sys
import wave
from typing import Dict, List, Optional, Tuple


DESCRIPTION_HEADER = "frankensim.string-instrument-description.v1"

UNIT_KINDS: Dict[str, str] = {
    "radius_m": "length",
    "speaking_length_m": "length",
    "legacy_length_m": "length",
    "tension_N": "force",
    "preload_N": "force",
    "bow_force_N": "force",
    "legacy_tension_N": "force",
    "bridge_stiffness_N_m": "stiffness",
    "bow_control_rate_hz": "frequency",
    "schedule_control_rate_hz": "frequency",
    "bow_speed_m_s": "velocity",
    "bow_attack_s": "time",
    "bow_release_start_s": "time",
    "bow_release_duration_s": "time",
    "legacy_linear_density_kg_m": "linear_density",
}

UNIT_FACTORS: Dict[Tuple[str, str], Optional[float]] = {
    ("length", "m"): None,
    ("length", "mm"): 1e-3,
    ("length", "cm"): 1e-2,
    ("length", "in"): 0.0254,
    ("force", "N"): None,
    ("force", "mN"): 1e-3,
    ("stiffness", "N/m"): None,
    ("stiffness", "kN/m"): 1e3,
    ("frequency", "Hz"): None,
    ("frequency", "kHz"): 1e3,
    ("velocity", "m/s"): None,
    ("time", "s"): None,
    ("time", "ms"): 1e-3,
    ("linear_density", "kg/m"): None,
    ("linear_density", "g/m"): 1e-3,
}


def _format_si(value: float) -> str:
    if value == 0.0:
        return "0"
    rounded = round(value)
    if abs(value - rounded) <= 1e-12 * max(abs(value), 1.0) and abs(value) < 1e15:
        return str(int(rounded))
    return f"{value:.15g}"


def _normalize_value(line_no: int, field: str, raw_value: str, unit: str) -> str:
    kind = UNIT_KINDS.get(field)
    if kind is None:
        if unit in ("-", "1", "m", "Hz", "s", "N", "N/m", "m/s", "kg/m"):
            return raw_value
        raise ValueError(f"line {line_no}: field `{field}` has unsupported unit `{unit}`")
    key = (kind, unit)
    if key not in UNIT_FACTORS:
        raise ValueError(f"line {line_no}: field `{field}` has incompatible unit `{unit}`")
    factor = UNIT_FACTORS[key]
    if factor is None:
        # Canonical SI spelling passes verbatim for exact card parity.
        try:
            parsed = float(raw_value)
        except ValueError as err:
            raise ValueError(
                f"line {line_no}: field `{field}` value `{raw_value}` is not numeric"
            ) from err
        if not math.isfinite(parsed):
            raise ValueError(f"line {line_no}: field `{field}` must be finite")
        return raw_value
    try:
        parsed = float(raw_value)
    except ValueError as err:
        raise ValueError(
            f"line {line_no}: field `{field}` value `{raw_value}` is not numeric"
        ) from err
    if not math.isfinite(parsed):
        raise ValueError(f"line {line_no}: field `{field}` must be finite")
    si = parsed * factor
    if field in ("bow_control_rate_hz", "schedule_control_rate_hz"):
        rounded = round(si)
        if abs(si - rounded) > 1e-9 or rounded <= 0:
            raise ValueError(f"line {line_no}: `{field}` must convert to a positive integer Hz")
        return str(int(rounded))
    return _format_si(si)


def _split_csv(value: str) -> List[str]:
    if not value or value == "-":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _resolve_path(raw: str, desc_dir: pathlib.Path, repo_root: pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(raw)
    if path.is_absolute():
        return path
    local = desc_dir / path
    if local.exists():
        return local
    return repo_root / path


@dataclasses.dataclass(frozen=True)
class NoteRenderPlan:
    family: str
    note: str
    mode: str
    performance_text: Optional[str]
    performance_path: Optional[pathlib.Path]
    bow_card_text: Optional[str]
    string_index: Optional[int]
    bow_distance_from_bridge: Optional[float]
    pack_root: Optional[pathlib.Path]
    packs: List[str]
    shell_table: Optional[pathlib.Path]
    assembly_options: Optional[pathlib.Path]
    observer: Optional[str]
    recipe: Optional[str]
    stop_profile: Optional[pathlib.Path] = None


CAPTURE_HZ = 240  # Pamies-Vila et al. (2024), Zenodo 10696680, DataMocap_Player.csv


def bow_return_rms_mpa(played: bytes, rested: bytes, entry: int, full_scale_pa: float) -> float:
    """Difference over Explorer's first 80 ms, on the original 48 kHz mono PCM16 clock."""
    span = 3840
    if len(played) != len(rested) or entry <= 0 or len(played) < 2 * (entry + span):
        raise ValueError("incomplete or unaligned bow returns")
    if not any(played[:2 * entry]) or any(rested[:2 * entry]):
        raise ValueError("expected sound and silence before the return")
    a, b = (struct.unpack_from(f"<{span}h", pcm, 2 * entry) for pcm in (played, rested))
    # music_render maps +full scale to 32767. Measure before phrasekit's pair gain.
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / span) * full_scale_pa * 1000 / 32767


def bow_symmetry_misses(forward: bytes, returning: bytes, entry: int, span: int) -> int:
    """G3 sign symmetry before lift. Compare integer pressures without changing the audio."""
    opening = struct.unpack_from(f"<{span}h", forward)
    back = struct.unpack_from(f"<{span}h", returning, 2 * entry)
    return sum(x != -y for x, y in zip(opening, back))


def cello_motion(path: pathlib.Path, first: int, last: int) -> list[tuple[float, float]]:
    """Inclusive frame interval. Positive speed means the contact moves towards the tip on the stick.

    The marker station is a proxy for distance from the bridge / speaking length.
    Neither the string played nor the normal force can be read from these markers.
    """
    if not 0 <= first < last:
        raise ValueError("expected an increasing interval of bow frames")
    motion = []
    with path.open(encoding="utf-8") as source:
        if (source.readline().strip() != "frankensim.player-cello-bow-kinematics.v1"
                or source.readline().split() != ["frame", "bow_pos_m", "bow_vel_m_s", "bridge_over_string",
                                                  "line_sep_m", "skew_deg"]):
            raise ValueError("unknown cello motion schema or units")
        for index, row in enumerate(source):
            frame, _, speed, station, _, _ = row.split()
            if int(frame) != index:
                raise ValueError(f"discontinuous bow capture at frame {index}")
            if index >= first:
                v, beta = float(speed), float(station)
                if not math.isfinite(v) or not 0 < beta < 1:
                    raise ValueError(f"invalid bow motion at frame {index}")
                motion.append((v, beta))
            if index == last:
                return motion
    raise ValueError(f"bow capture ends before frame {last}")


class StringInstrumentDescription:
    def __init__(
        self,
        meta: Dict[str, str],
        defaults: Dict[str, str],
        strings: Dict[str, Dict[str, str]],
        notes: Dict[str, Dict[str, str]],
        note_order: List[str],
        source_path: Optional[pathlib.Path] = None,
    ) -> None:
        self.meta = meta
        self.defaults = defaults
        self.strings = strings
        self.notes = notes
        self.note_order = note_order
        self.source_path = source_path

    @property
    def family(self) -> str:
        return self.meta["family"]

    @property
    def mode(self) -> str:
        return self.meta["mode"]

    @property
    def default_notes(self) -> List[str]:
        if "default_notes" in self.meta:
            return _split_csv(self.meta["default_notes"])
        return list(self.note_order)

    @property
    def compile_packs(self) -> List[str]:
        return _split_csv(self.meta.get("compile_packs", ""))

    @classmethod
    def load(cls, path: pathlib.Path) -> "StringInstrumentDescription":
        resolved = path.resolve()
        return cls.parse(resolved.read_text(encoding="utf-8"), source_path=resolved)

    @classmethod
    def parse(
        cls,
        text: str,
        source_path: Optional[pathlib.Path] = None,
    ) -> "StringInstrumentDescription":
        lines = text.splitlines()
        if not lines:
            raise ValueError("empty string instrument description")
        if lines[0].strip() != DESCRIPTION_HEADER:
            raise ValueError(
                f"line 1: expected `{DESCRIPTION_HEADER}`, got `{lines[0].strip()}`"
            )

        meta: Dict[str, str] = {}
        defaults: Dict[str, str] = {}
        strings: Dict[str, Dict[str, str]] = {}
        notes: Dict[str, Dict[str, str]] = {}
        note_order: List[str] = []
        seen_keys: set[str] = set()

        for idx, raw_line in enumerate(lines[1:], start=2):
            trimmed = raw_line.strip()
            if not trimmed or trimmed.startswith("#"):
                continue
            cols = raw_line.split("\t")
            if len(cols) < 3:
                raise ValueError(
                    f"line {idx}: expected at least 3 tab-separated columns (key, value, units)"
                )
            key = cols[0].strip()
            unit = cols[-1].strip()
            value = "\t".join(cols[1:-1])
            if key == "key" and value == "value" and unit == "units":
                continue
            if key in seen_keys:
                raise ValueError(f"line {idx}: duplicate key `{key}`")
            seen_keys.add(key)

            if key.startswith("instrument."):
                field = key[len("instrument.") :]
                if unit != "-":
                    raise ValueError(f"line {idx}: `{key}` unit must be `-`")
                meta[field] = value
            elif key.startswith("default."):
                field = key[len("default.") :]
                defaults[field] = _normalize_value(idx, field, value, unit)
            elif key.startswith("string."):
                rest = key[len("string.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `string.<id>.<field>`, got `{key}`")
                sid, field = rest.split(".", 1)
                strings.setdefault(sid, {})[field] = _normalize_value(idx, field, value, unit)
            elif key.startswith("note."):
                rest = key[len("note.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `note.<NOTE>.<field>`, got `{key}`")
                note_name, field = rest.split(".", 1)
                if note_name not in notes:
                    note_order.append(note_name)
                    notes[note_name] = {}
                notes[note_name][field] = _normalize_value(idx, field, value, unit)
            else:
                raise ValueError(f"line {idx}: unknown description key `{key}`")

        for required in ("family", "mode"):
            if required not in meta:
                raise ValueError(f"missing `instrument.{required}` row")
        if meta["mode"] not in ("per_note_string", "bowed_bank", "bowed_solo"):
            raise ValueError(f"unsupported `instrument.mode`: `{meta['mode']}`")
        if not notes:
            raise ValueError("string instrument description declares no `note.*` entries")
        if meta["mode"] == "per_note_string":
            for note_name, spec in notes.items():
                sid = spec.get("string")
                if not sid or sid not in strings:
                    raise ValueError(
                        f"note `{note_name}` references unknown string `{sid}`"
                    )

        return cls(
            meta=meta,
            defaults=defaults,
            strings=strings,
            notes=notes,
            note_order=note_order,
            source_path=source_path,
        )

    def _require_note(self, note: str) -> Dict[str, str]:
        if note not in self.notes:
            raise KeyError(
                f"unsupported note `{note}` for `{self.family}` "
                f"(available: {', '.join(self.note_order)})"
            )
        return self.notes[note]

    def _merged_note(self, note: str) -> Dict[str, str]:
        spec = self._require_note(note)
        merged = dict(self.defaults)
        if "string" in spec:
            merged.update(self.strings[spec["string"]])
        merged.update(spec)
        return merged

    def card_filename_for(self, note: str) -> str:
        spec = self._require_note(note)
        if "card_filename" in spec:
            return spec["card_filename"]
        if "legacy_card_filename" in spec:
            return spec["legacy_card_filename"]
        ext = "material-strings" if self.mode == "per_note_string" else "performance"
        return f"{note.lower()}.{ext}"

    def phrase_onset_params(self, note: str) -> Tuple[float, bool]:
        """Return (set_down_fraction, keep_card_onset) declared for phrase rendering."""
        m = self._merged_note(note)
        set_down = float(m.get("phrase_set_down_fraction", "1"))
        card_onset_raw = m.get("phrase_card_onset", "false").strip().lower()
        if card_onset_raw not in ("true", "false"):
            raise ValueError(
                f"note `{note}` has invalid `phrase_card_onset`: `{card_onset_raw}`"
            )
        return set_down, card_onset_raw == "true"

    def lower_note_card(self, note: str, *, bow_change_s: Optional[float] = None,
                        rest_first: bool = False) -> str:
        """Lower one note to its canonical card text.

        - `per_note_string`: lowers to `frankensim-material-strings-v3`.
        - `bowed_bank`: lowers to `frankensim-bowed-performance-v1` (bow schedule card).
        """
        m = self._merged_note(note)
        if rest_first and bow_change_s is None:
            raise ValueError("a rest control requires a bow change")
        if bow_change_s is not None and self.mode == "per_note_string":
            raise ValueError("a bow change requires a bowed instrument")
        if self.mode == "per_note_string":
            lines = [
                m["schema"],
                f"audio {m['audio']}",
                f"state {m['state']}",
                f"gas {m['gas']}",
                f"body {m['body']}",
                f"strings {m.get('strings_count', '1')}",
                (
                    f"string {m['pack_file']} {m['speaking_length_m']} {m['radius_m']} "
                    f"tension {m['tension_N']} {m['modes']} {m.get('string_aux', '0')} "
                    f"{m['bridge_fraction']} {m['bridge_stiffness_N_m']} {m['bridge_damping']}"
                ),
                f"section {m['section']}",
                f"polarizations {m['polarizations']}",
                f"translational-bridges {m.get('translational_bridges_count', '1')}",
                (
                    f"translational-bridge 0 {m['bridge_fraction']} "
                    f"{m['translational_bridge_prefix']} {m['body_node']} "
                    f"{m['translational_bridge_suffix']} {m['bridge_stiffness_N_m']} 0 0"
                ),
                f"prepared-linear {m['prepared_linear']}",
                f"residual-flexibility {m['residual_flexibility']}",
                f"cavity {m['cavity']}",
                f"friction {m['friction']}",
                f"forces {m['forces']}",
                f"port 0 {m['pluck_fraction']} along {m['port_direction']} {m['preload_N']}",
                f"force {m['force']}",
                "schedule",
                "frankensim-gesture-schedule-v1",
                f"control_rate_hz\t{m['schedule_control_rate_hz']}",
                "tracks\t1",
                "track\tbow\tbow\t0",
                f"initial\tbow\t{m['schedule_initial_bow']}",
                "events\t0",
            ]
            return "\n".join(lines) + "\n"

        # mode in ("bowed_bank", "bowed_solo"): lower bow card (`frankensim-bowed-performance-v1`)
        force = m["bow_force_N"]
        pos = m["bow_position_fraction"]
        speed = m["bow_speed_m_s"]
        attack = m["bow_attack_s"]
        events = [f"event\t0e0\t{attack}\tbow\t{speed}\t{force}\t{pos}"]
        if bow_change_s is not None:
            from render_material_strings import rust_e

            # Come to rest at the change. Keep contact throughout and use the card's
            # acceleration in both directions. Both histories share the entire return.
            ramp = float(attack)
            if not (0 < ramp and 2 * ramp <= bow_change_s <= float(m["bow_release_start_s"]) - ramp):
                raise ValueError("bow change must allow time for attack, stop and return before release")
            if rest_first:
                events = []
            else:
                stop = rust_e(bow_change_s - ramp)
                events.append(f"event\t{stop}\t{attack}\tbow\t0e0\t{force}\t{pos}")
            speed = rust_e(-float(speed))
            events.append(f"event\t{rust_e(bow_change_s)}\t{attack}\tbow\t{speed}\t{force}\t{pos}")
        events.append(f"event\t{m['bow_release_start_s']}\t{m['bow_release_duration_s']}\tbow\t{speed}\t0e0\t{pos}")
        return self._bow_card(m, f"0e0\t{force}\t{pos}", events)

    def bow_phrases(self, directory: pathlib.Path, change: float) -> dict:
        """Turn render.sh's native reversal/rest pairs into an Explorer phrasekit plan."""
        if self.mode != "bowed_solo" or not math.isfinite(change) or round(change, 3) != change:
            raise ValueError("expected a solo bow change on the Explorer millisecond grid")

        def digest(domain, data):
            return subprocess.check_output(
                ["b3sum", "--num-threads", "1", "--derive-key", f"org.frankensim.fs-couple.{domain}.v1",
                 "--no-names"], input=data, timeout=10).decode().strip()

        plan = {}
        for note in self.default_notes:
            stem = f"{self.meta['output_prefix']}-{note}"
            paths = [directory / f"{stem}-{side}.wav" for side in ("reversal", "rest")]
            if not any(path.exists() for path in paths):
                continue  # render.sh accepts a subset via NOTES
            fields = self._merged_note(note)
            rate, frames, scale = fields["bow_audio"].split()
            hz, count, pa = int(rate), int(frames), float(scale)

            def take(path, card):
                # A silent prefix alone cannot identify the string, stroke or contact law.
                receipt = json.loads(path.with_suffix(".provenance.json").read_text())
                parts = receipt["ensemble"]["parts"]
                if hz != 48000 or path.stat().st_size != 44 + count * 2:
                    raise ValueError(f"{path}: expected a complete 48 kHz music_render WAV")
                raw = path.read_bytes()
                if (len(parts) != 1 or parts[0]["kind"] != "bow"
                        or parts[0]["blake3"] != digest("bowed-performance", card.encode())
                        or receipt["wav_blake3"] != digest("music-render-wav", raw)
                        or receipt["full_scale_pa"] != pa or receipt["clipped_samples"] != 0):
                    raise ValueError(f"{path}: expected an unclipped render of the specified bow schedule")
                with wave.open(io.BytesIO(raw), "rb") as wav:
                    if wav.getparams()[:4] != (1, 2, hz, count):
                        raise ValueError(f"{path}: invalid bow audio dimensions")
                    return wav.readframes(count)

            played = take(paths[0], self.lower_note_card(note, bow_change_s=change))
            rested = take(paths[1], self.lower_note_card(note, bow_change_s=change, rest_first=True))
            entry = round(change * hz)
            rms = bow_return_rms_mpa(played, rested, entry, pa)
            release = float(fields["bow_release_start_s"])
            symmetry = ""
            steady = directory / f"{stem}.wav"
            if steady.exists():
                forward = take(steady, self.lower_note_card(note))
                span = round(release * hz) - entry
                quiet = bow_symmetry_misses(forward, rested, entry, span)
                moving = bow_symmetry_misses(forward, played, entry, span)
                symmetry = (" The symmetry check reverses the pressure sign of a separate forward "
                            f"stroke for comparison. Of {span:,} PCM samples from return to lift, "
                            f"{quiet:,} differ after rest and {moving:,} after motion.")
            plan[f"{self.family}/bow-change-{note}"] = dict(
                family=self.family, kind="bow-change", title=f"Open {note}, returning after sound or rest",
                native=paths[0].name, rest=paths[1].name, start_s=0, entry_s=change,
                seq=[(note, change), (note, release - change)],
                how=f"The bow stays in contact with {note}. It moves forward and stops or waits in place. "
                    f"Both returns start at {change:g} s with the same motion and force. The simulated pressures "
                    f"differ by {rms:.4g} mPa RMS over the first 80 ms of the return, before playback gain. "
                    f"Each take runs continuously on one string with one body resonance.{symmetry}")
        if not plan:
            raise ValueError(f"{directory}: no bow changes found")
        return plan

    def bow_motion_knots(self, note: str, motion: list[tuple[float, float]],
                         hold: str) -> list[tuple[float, float]]:
        """Capture-rate (m/s, bridge fraction) commands for the solver and the plot."""
        if self.mode == "per_note_string" or hold not in ("neither", "speed", "station", "both", "constant"):
            raise ValueError("expected a bowed card and a known hold control")
        m = self._merged_note(note)
        span = len(motion) - 1
        if span < 2 or any(not math.isfinite(v) or not 0 < b < 1 for v, b in motion):
            raise ValueError("invalid bow motion")
        if hold == "constant":
            # Trapezoidal means of the piecewise linear inputs, including
            # the two half-weight endpoints. This control changes the attack.
            def average(values):
                return (math.fsum(values[1:-1]) + (values[0] + values[-1]) / 2) / span

            speeds, stations = zip(*motion)
            return [(average(speeds), average(stations))] * len(motion)
        # Hold the middle steady, blending over the card's attack time at each
        # edge. Sum(w * (mean - value)) = 0. The endpoints are unchanged, so
        # linear interpolation preserves signed travel and mean bridge station.
        ramp = float(m["bow_attack_s"]) * CAPTURE_HZ
        if hold != "neither":
            if not 0 < 2 * ramp < span:
                raise ValueError("bow stroke too short for a steady control")
            weights = [min(i / ramp, (span - i) / ramp, 1.0) for i in range(span + 1)]

            def steady(values):
                mean = math.fsum(w * v for w, v in zip(weights, values)) / math.fsum(weights)
                return [(1 - w) * v + w * mean for w, v in zip(weights, values)]

            speeds, stations = zip(*motion)
            motion = list(zip(steady(speeds) if hold in ("speed", "both") else speeds,
                              steady(stations) if hold in ("station", "both") else stations))
        return motion

    def lower_bow_motion(self, note: str, motion: list[tuple[float, float]], *,
                         hold: str = "neither", control_hz: int = 1920) -> str:
        """Interpolate marker velocities and bridge stations on one native bow track."""
        from render_material_strings import rust_e

        motion = self.bow_motion_knots(note, motion, hold)
        m = self._merged_note(note)
        rate, frames, scale = m["bow_audio"].split()
        if (not isinstance(control_hz, int) or control_hz <= 0
                or control_hz % CAPTURE_HZ or int(rate) % control_hz):
            raise ValueError("control clock must align with capture and audio frames")
        span = len(motion) - 1
        end = span / CAPTURE_HZ
        tail = int(frames) - round(float(m["bow_release_start_s"]) * int(rate))
        if tail < math.ceil(float(m["bow_release_duration_s"]) * int(rate)):
            raise ValueError("bow card ends before release")
        samples = span * (int(rate) // CAPTURE_HZ) + tail
        # Native scheduler visits one track plus the frame ramps and lift
        # on each tick. Refuse an overlong excerpt before writing its card.
        max_work, _ = map(int, m["legacy_compile_limits"].split())
        ticks = (samples - 1) * control_hz // int(rate) + 1
        ramps = 0 if hold == "constant" else span
        if ticks * (ramps + 3) > max_work:
            raise ValueError("bow motion exceeds the card's schedule work budget")
        m["bow_audio"] = f"{rate} {samples} {scale}"
        m["bow_control_rate_hz"] = str(control_hz)
        force = m["bow_force_N"]
        values = [f"{rust_e(v)}\t{force}\t{rust_e(b)}" for v, b in motion]
        step = rust_e(1 / CAPTURE_HZ)
        events = [f"event\t{rust_e(i / CAPTURE_HZ)}\t{step}\tbow\t{target}"
                  for i, target in enumerate(values[1:ramps + 1])]
        v, beta = motion[-1]
        events.append(f"event\t{rust_e(end)}\t{m['bow_release_duration_s']}\tbow\t{rust_e(v)}\t0e0\t{rust_e(beta)}")
        return self._bow_card(m, values[0], events)

    @staticmethod
    def _bow_card(m, initial, events):
        modes = int(m["legacy_modes"])
        damping_row = " ".join([m["legacy_damping_zeta"]] * modes)
        friction_line = (
            f"friction {m['legacy_friction']}"
            if "legacy_friction" in m
            else f"stribeck {m['legacy_stribeck']}"
        )
        lines = [
            m["legacy_schema"],
            f"audio {m['bow_audio']}",
            f"string {m['legacy_length_m']} {m['legacy_tension_N']} {m['legacy_linear_density_kg_m']} 0 0 {modes}",
            f"damping {damping_row}",
            friction_line,
            f"subsamples {m['legacy_subsamples']}",
            f"body {m['legacy_body']}",
            f"ambient {m['legacy_ambient']}",
            f"listener_m {m['legacy_listener_m']}",
            f"compile_limits {m['legacy_compile_limits']}",
            "schedule",
            "frankensim-gesture-schedule-v1",
            f"control_rate_hz\t{m['bow_control_rate_hz']}",
            "tracks\t1",
            "track\tbow\tbow\t0",
            f"initial\tbow\t{initial}",
            f"events\t{len(events)}",
            *events,
        ]
        return "\n".join(lines) + "\n"

    def resolve_note_plan(
        self,
        note: str,
        repo_root: pathlib.Path,
        compiled_pack_dir: Optional[pathlib.Path] = None,
    ) -> NoteRenderPlan:
        m = self._merged_note(note)
        desc_dir = self.source_path.parent if self.source_path else repo_root
        pack_root = (
            _resolve_path(self.meta["pack_root"], desc_dir, repo_root)
            if "pack_root" in self.meta
            else None
        )
        shell_table = (
            _resolve_path(self.meta["shell_table"], desc_dir, repo_root)
            if "shell_table" in self.meta
            else None
        )
        assembly_raw = m.get("assembly_options") or self.meta.get("assembly_options")
        assembly_options = (
            _resolve_path(assembly_raw, desc_dir, repo_root) if assembly_raw else None
        )
        stop_raw = m.get("stop_profile") or self.meta.get("stop_profile")
        stop_profile = _resolve_path(stop_raw, desc_dir, repo_root) if stop_raw else None
        observer = m.get("observer") or self.meta.get("observer")

        if self.mode in ("per_note_string", "bowed_solo"):
            if self.mode == "bowed_solo":
                # The diagnostic bow card is a different experiment. Keep the
                # material card's own station, force, friction and time history.
                performance = self.notes[note].get("performance")
                if not performance:
                    raise ValueError(f"material rendering requires `note.{note}.performance` for bowed_solo")
                text = _resolve_path(performance, desc_dir, repo_root).read_text(encoding="utf-8")
            else:
                text = self.lower_note_card(note)
            packs: List[str] = []
            if compiled_pack_dir is not None and "pack_file" in m:
                pack_file = m["pack_file"]
                packs.append(f"{pack_file}={compiled_pack_dir / pack_file}")
            return NoteRenderPlan(
                family=self.family,
                note=note,
                mode=self.mode,
                performance_text=text,
                performance_path=None,
                bow_card_text=None,
                string_index=None,
                bow_distance_from_bridge=None,
                pack_root=pack_root,
                packs=packs,
                shell_table=shell_table,
                assembly_options=assembly_options,
                observer=observer,
                recipe=None if self.mode == "bowed_solo" else self.meta.get("recipe"),
                stop_profile=stop_profile,
            )

        perf_raw = self.meta["performance"]
        perf_path = _resolve_path(perf_raw, desc_dir, repo_root)
        return NoteRenderPlan(
            family=self.family,
            note=note,
            mode=self.mode,
            performance_text=None,
            performance_path=perf_path,
            bow_card_text=self.lower_note_card(note),
            string_index=int(m["string_index"]),
            bow_distance_from_bridge=float(m["bow_distance_from_bridge"]),
            pack_root=pack_root,
            packs=[],
            shell_table=shell_table,
            assembly_options=assembly_options,
            observer=observer,
            recipe=self.meta.get("recipe"),
            stop_profile=stop_profile,
        )

    def lower_all(self, out_dir: pathlib.Path) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for note in self.note_order:
            text = self.lower_note_card(note)
            dst = out_dir / self.card_filename_for(note)
            dst.write_text(text, encoding="utf-8")
            count += 1
        return count


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", type=pathlib.Path, help="path to description.tsv")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-notes", action="store_true", help="print default note names, one per line")
    group.add_argument("--compile-packs", action="store_true", help="print pack stems to compile, one per line")
    group.add_argument("--meta", metavar="FIELD", help="print one instrument.<FIELD> metadata value")
    group.add_argument("--lower", type=pathlib.Path, metavar="OUT_DIR", help="lower all note cards into OUT_DIR")
    group.add_argument("--note", help="print one lowered note card to stdout")
    group.add_argument("--bow-phrases", type=pathlib.Path, metavar="DIR",
                       help="print a phrasekit plan for rendered bow changes (requires b3sum)")
    parser.add_argument("--bow-change-s", type=float, help="reverse the bow through zero speed at this time in seconds")
    parser.add_argument("--rest-first", action="store_true", help="hold still until the return stroke (--bow-change-s)")
    args = parser.parse_args(argv)
    if args.bow_phrases is not None:
        if args.bow_change_s is None or args.rest_first:
            parser.error("--bow-phrases takes --bow-change-s and both histories")
    elif (args.bow_change_s is not None or args.rest_first) and args.note is None:
        parser.error("bow controls require --note or --bow-phrases")

    desc = StringInstrumentDescription.load(args.description)
    if args.bow_phrases is not None:
        print(json.dumps(desc.bow_phrases(args.bow_phrases, args.bow_change_s), indent=2))
    elif args.list_notes:
        for note in desc.default_notes:
            print(note)
    elif args.compile_packs:
        for pack in desc.compile_packs:
            print(pack)
    elif args.meta is not None:
        if args.meta not in desc.meta:
            raise KeyError(f"missing `instrument.{args.meta}` in {args.description}")
        print(desc.meta[args.meta])
    elif args.lower is not None:
        count = desc.lower_all(args.lower)
        print(f"lowered {count} {desc.family} cards to {args.lower}")
    elif args.note is not None:
        sys.stdout.write(desc.lower_note_card(args.note, bow_change_s=args.bow_change_s, rest_first=args.rest_first))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
