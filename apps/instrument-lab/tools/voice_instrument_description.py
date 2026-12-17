#!/usr/bin/env python3
"""Unified voice instrument description (frankensim.voice-instrument-description.v1).

Declares the voice instrument family as shared fold/gas/microphone defaults,
reusable vocal-tract area profiles (`tract.<name>`), subglottal-tube profiles
(`subglottal_tube.<name>`), dynamic articulation keyframes (`keyframes.<name>`),
and named vowel/pitch/word configurations, lowering deterministically to
`frankensim-voice-performance-v1` (bead frankensim-rc-1109-root-3gc12.12.2).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import re
import sys
from itertools import accumulate
from typing import Dict, List, Optional, Set, Tuple

DESCRIPTION_HEADER = "frankensim.voice-instrument-description.v1"
CARD_HEADER = "frankensim-voice-performance-v1"

CANONICAL_VOICE_ORDER: List[str] = [
    "audio",
    "full_scale_pa",
    "ambient",
    "fold",
    "fold_damping_upper",
    "fold_mapping",
    "rest_gap",
    "fold_tension",
    "glottal_orifice",
    "termination",
    "tract_wall",
    "tract_source",
    "tract_licence",
    "microphone",
    "receiver",
    "subglottal_tube",
    "subglottal",
    "section",
    "fricative_noise",
    "jet_noise",
    "tension_modulation",
    "tension_flutter",
    "pulse_shimmer",
    "keyframes",
    "tract_move",
]

MULTI_KEYS: Set[str] = {
    "rest_gap",
    "fold_tension",
    "subglottal_tube",
    "subglottal",
    "section",
    "keyframes",
    "tract_move",
}


def _format_si(value: float) -> str:
    if value == 0.0:
        return "0"
    rounded = round(value)
    if abs(value - rounded) <= 1e-12 * max(abs(value), 1.0) and abs(value) < 1e15:
        return str(int(rounded))
    return f"{value:.15g}"


def _normalize_scalar(line_no: int, field: str, value: str, unit: str) -> str:
    if field == "full_scale_pa":
        if unit == "Pa":
            v = float(value)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"line {line_no}: `full_scale_pa` must be finite positive")
            return value
        if unit == "kPa":
            v = float(value)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"line {line_no}: `full_scale_pa` must be finite positive")
            return _format_si(v * 1e3)
        raise ValueError(f"line {line_no}: `full_scale_pa` has incompatible unit `{unit}`")
    if unit not in ("-", "1", "Pa", "Hz", "s", "m", "m2"):
        raise ValueError(f"line {line_no}: `{field}` has unsupported unit `{unit}`")
    return value


def _split_csv(value: str) -> List[str]:
    if not value or value == "-":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _moving_fricative(noise: str, base: List[str], target: List[str]) -> str:
    """Invert voice_performance::shape_constriction for the measured endpoint."""
    def geometry(rows):
        sections = [tuple(map(float, row.split())) for row in rows]
        if not sections or any(len(s) != 2 or not all(0 < x < math.inf for x in s) for s in sections):
            raise ValueError("expected positive, finite section areas and lengths")
        return sections

    vowel, consonant = geometry(base), geometry(target)
    fields = noise.split()
    if len(fields) not in (3, 4, 5) or (len(fields) > 3 and fields[3] != "stevens"):
        raise ValueError("expected a native fricative_noise law")
    k, j = map(int, fields[1:3])
    m = int(fields[4]) if len(fields) == 5 else k
    if not (0 <= k <= m < len(consonant) - 1 and k < j < len(consonant)
            and consonant[k][0] < consonant[j][0] == max(a for a, _ in consonant[k+1:])):
        raise ValueError("the constriction needs the measured expansion and a downstream section")

    # Native section_at_fraction accumulates lengths in order. Python's
    # compensated sum can disagree at a section boundary.
    ends = list(accumulate((length for _, length in consonant), initial=0.0))
    base_length = 0.0
    for _, length in vowel:
        base_length += length

    def base_section(index):
        if len(vowel) == len(consonant):
            return index
        # Only use a base section whose centre maps back into the stated
        # target section. Nearest-index rounding can move a narrow throat.
        before = 0.0
        for i, (_, length) in enumerate(vowel[:-1]):
            at = (before + 0.5 * length) / base_length * ends[-1]
            if ends[index] <= at < ends[index + 1]:
                return i
            before += length
        raise ValueError(f"no base section maps to fricative section {index}")

    k = base_section(k)
    j = max(range(k + 1, len(vowel)), key=lambda i: vowel[i][0])
    fields[1:3] = str(k), str(j)
    if len(fields) == 5:
        fields[4] = str(base_section(m))
    return " ".join(fields)


@dataclasses.dataclass
class VoiceConfigSpec:
    tract: Optional[str] = None
    subglottal_tube: Optional[str] = None
    subglottal: Optional[str] = None
    presets: List[str] = dataclasses.field(default_factory=list)
    omit: Set[str] = dataclasses.field(default_factory=set)
    key_order: Optional[List[str]] = None
    filename: Optional[str] = None
    comments_pre: List[str] = dataclasses.field(default_factory=list)
    comments_before: Dict[str, List[str]] = dataclasses.field(default_factory=dict)
    scalars: Dict[str, str] = dataclasses.field(default_factory=dict)
    multis: Dict[str, List[str]] = dataclasses.field(default_factory=dict)


class VoiceInstrumentDescription:
    def __init__(
        self,
        meta: Dict[str, str],
        defaults: Dict[str, str],
        tracts: Dict[str, List[str]],
        subglottal_tubes: Dict[str, List[str]],
        subglottals: Dict[str, List[str]],
        presets: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]],
        configs: Dict[str, VoiceConfigSpec],
        config_order: List[str],
    ) -> None:
        self.meta = meta
        self.defaults = defaults
        self.tracts = tracts
        self.subglottal_tubes = subglottal_tubes
        self.subglottals = subglottals
        self.presets = presets
        self.configs = configs
        self.config_order = config_order

    @property
    def family(self) -> str:
        return self.meta["family"]

    @property
    def default_configs(self) -> List[str]:
        if "default_configs" in self.meta:
            return _split_csv(self.meta["default_configs"])
        return list(self.config_order)

    @classmethod
    def load(cls, path: pathlib.Path) -> "VoiceInstrumentDescription":
        return cls.parse(path.read_text(encoding="utf-8"))

    @classmethod
    def parse(cls, text: str) -> "VoiceInstrumentDescription":
        lines = text.splitlines()
        if not lines:
            raise ValueError("empty voice instrument description")
        if lines[0].strip() != DESCRIPTION_HEADER:
            raise ValueError(
                f"line 1: expected `{DESCRIPTION_HEADER}`, got `{lines[0].strip()}`"
            )

        meta: Dict[str, str] = {}
        defaults: Dict[str, str] = {}
        tracts: Dict[str, List[str]] = {}
        subglottal_tubes: Dict[str, List[str]] = {}
        subglottals: Dict[str, List[str]] = {}
        presets: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]] = {}
        configs: Dict[str, VoiceConfigSpec] = {}
        config_order: List[str] = []
        seen_single: Set[str] = set()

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

            if key.startswith("instrument."):
                if key in seen_single:
                    raise ValueError(f"line {idx}: duplicate key `{key}`")
                seen_single.add(key)
                if unit != "-":
                    raise ValueError(f"line {idx}: `{key}` unit must be `-`")
                meta[key[len("instrument.") :]] = value
                continue

            if key.startswith("default."):
                if key in seen_single:
                    raise ValueError(f"line {idx}: duplicate key `{key}`")
                seen_single.add(key)
                field = key[len("default.") :]
                defaults[field] = _normalize_scalar(idx, field, value, unit)
                continue

            if key.startswith("tract."):
                rest = key[len("tract.") :]
                if not rest.endswith(".section"):
                    raise ValueError(f"line {idx}: expected `tract.<name>.section`, got `{key}`")
                tname = rest[: -len(".section")]
                tracts.setdefault(tname, []).append(value)
                continue

            if key.startswith("subglottal_tube."):
                rest = key[len("subglottal_tube.") :]
                if not rest.endswith(".row"):
                    raise ValueError(
                        f"line {idx}: expected `subglottal_tube.<name>.row`, got `{key}`"
                    )
                sname = rest[: -len(".row")]
                subglottal_tubes.setdefault(sname, []).append(value)
                continue

            if key.startswith("subglottal."):
                rest = key[len("subglottal.") :]
                if not rest.endswith(".point"):
                    raise ValueError(
                        f"line {idx}: expected `subglottal.<name>.point`, got `{key}`"
                    )
                sname = rest[: -len(".point")]
                subglottals.setdefault(sname, []).append(value)
                continue

            if key.startswith("preset."):
                rest = key[len("preset.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `preset.<name>.<field>`, got `{key}`")
                pname, field = rest.split(".", 1)
                pscalars, pmultis = presets.setdefault(pname, ({}, {}))
                if field in MULTI_KEYS:
                    pmultis.setdefault(field, []).append(value)
                else:
                    if key in seen_single:
                        raise ValueError(f"line {idx}: duplicate key `{key}`")
                    seen_single.add(key)
                    pscalars[field] = _normalize_scalar(idx, field, value, unit)
                continue

            if key.startswith("config."):
                rest = key[len("config.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `config.<name>.<field>`, got `{key}`")
                cname, field = rest.split(".", 1)
                if cname not in configs:
                    config_order.append(cname)
                    configs[cname] = VoiceConfigSpec()
                spec = configs[cname]

                if field == "tract":
                    spec.tract = value
                elif field == "subglottal_tube_ref":
                    spec.subglottal_tube = value
                elif field == "subglottal_ref":
                    spec.subglottal = value
                elif field == "presets":
                    spec.presets = _split_csv(value)
                elif field == "omit":
                    spec.omit.update(_split_csv(value))
                elif field == "key_order":
                    spec.key_order = _split_csv(value)
                elif field == "filename":
                    spec.filename = value
                elif field == "comment_pre":
                    spec.comments_pre.append(value)
                elif field.startswith("comment_before."):
                    target = field[len("comment_before.") :]
                    spec.comments_before.setdefault(target, []).append(value)
                elif field in MULTI_KEYS:
                    spec.multis.setdefault(field, []).append(value)
                else:
                    if key in seen_single:
                        raise ValueError(f"line {idx}: duplicate key `{key}`")
                    seen_single.add(key)
                    spec.scalars[field] = _normalize_scalar(idx, field, value, unit)
                continue

            raise ValueError(f"line {idx}: unknown description key `{key}`")

        if "family" not in meta:
            raise ValueError("missing `instrument.family` row")
        if not configs:
            raise ValueError("voice instrument description declares no `config.*` entries")
        for cname, spec in configs.items():
            if spec.tract is not None and spec.tract not in tracts:
                raise ValueError(f"config `{cname}` references unknown tract `{spec.tract}`")
            if spec.subglottal_tube is not None and spec.subglottal_tube not in subglottal_tubes:
                raise ValueError(
                    f"config `{cname}` references unknown subglottal_tube `{spec.subglottal_tube}`"
                )
            if spec.subglottal is not None and spec.subglottal not in subglottals:
                raise ValueError(
                    f"config `{cname}` references unknown subglottal `{spec.subglottal}`"
                )
            for pname in spec.presets:
                if pname not in presets:
                    raise ValueError(f"config `{cname}` references unknown preset `{pname}`")

        return cls(
            meta=meta,
            defaults=defaults,
            tracts=tracts,
            subglottal_tubes=subglottal_tubes,
            subglottals=subglottals,
            presets=presets,
            configs=configs,
            config_order=config_order,
        )

    def _require_config(self, config: str) -> VoiceConfigSpec:
        if config not in self.configs:
            raise KeyError(
                f"unknown configuration `{config}` in `{self.family}` "
                f"(available: {', '.join(self.config_order)})"
            )
        return self.configs[config]

    def filename_for(self, config: str) -> str:
        spec = self._require_config(config)
        return spec.filename or f"{config}.performance"

    def _resolve(self, config: str):
        spec = self._require_config(config)
        scalars = dict(self.defaults)
        multis: Dict[str, List[str]] = {}

        for pname in spec.presets:
            pscalars, pmultis = self.presets[pname]
            scalars.update(pscalars)
            for k, v in pmultis.items():
                multis[k] = list(v)

        if spec.tract is not None:
            multis["section"] = list(self.tracts[spec.tract])
        if spec.subglottal_tube is not None:
            multis["subglottal_tube"] = list(self.subglottal_tubes[spec.subglottal_tube])
        if spec.subglottal is not None:
            multis["subglottal"] = list(self.subglottals[spec.subglottal])

        for k in spec.omit:
            scalars.pop(k, None)
            multis.pop(k, None)

        scalars.update(spec.scalars)
        for k, v in spec.multis.items():
            multis[k] = list(v)
        return spec, scalars, multis

    def lower_card(self, config: str) -> str:
        return self._emit(*self._resolve(config))

    def tract_phrase(
        self, config: str, *, via: Optional[str] = None, move_s: Optional[Tuple[float, float, float, float]] = None,
        steps: Optional[int] = None, pressure: Optional[List[Tuple[float, float]]] = None,
        rest_gap: Optional[List[Tuple[float, float]]] = None,
    ) -> str:
        """Hold the initial tract or move to a second measured shape and back in one solve."""
        _, source, tracks = self._resolve(config)

        def subject(card):
            match = re.match(r"(?:birkholz-2020-dvtd|dvtd-2020)-(s[0-9]+)-", card["tract_source"])
            if not match:
                raise ValueError("tract phrases require a DVTD subject identifier")
            return match[1]

        speaker = subject(source)
        if "glottal_orifice" in source or "fricative_noise" in source or "fold" not in source:
            raise ValueError("the base must be a sung tract with moving folds")
        rate, frames, substeps = map(int, source["audio"].split())
        if not (8000 <= rate <= 192000 and 1 <= frames <= 120 * rate and 1 <= substeps <= 16):
            raise ValueError("invalid native voice audio rate, sample count or mechanics ratio")
        duration = frames / rate
        # Drop the old word's motion and its consonant-specific fold trim
        # from both conditions. Keep the base fold, wall, gas and breath.
        for name in ("keyframes", "tract_move", "fold_tension"):
            tracks.pop(name, None)
        comments = [f"# Derived from {config}. Base fold parameters include the source card's model trim.",
                    "# Authored controls. No concurrent measured fold motion, pressure or voicing interval."]
        if rest_gap is not None and source["fold"].split()[:1] != ["two_mass"]:
            raise ValueError("rest_gap needs a two_mass fold")
        for name, points in (("subglottal", pressure), ("rest_gap", rest_gap)):
            if points is None:
                continue
            last = -1.0
            if not 1 <= len(points) <= 4096:
                raise ValueError(f"expected 1 to 4096 {name} points")
            tracks[name] = []
            for time, value in points:
                if not (0 <= time <= duration and time > last):
                    raise ValueError(f"{name} needs increasing times inside the audio span")
                if name == "rest_gap" and not 0 < value < math.inf:
                    raise ValueError("expected a finite positive rest gap in metres")
                if name == "subglottal" and not 0 <= value < math.inf:
                    raise ValueError("expected finite nonnegative pressure in Pa")
                tracks[name].append(f"{time} {value}")
                last = time
        if via is not None:
            _, other, geometry = self._resolve(via)
            if (subject(other) != speaker or other["tract_source"] == source["tract_source"]
                    or geometry["section"] == tracks["section"]):
                raise ValueError("choose a different tract from the same DVTD subject")
            if "fricative_throat" in other:
                raise ValueError("a fixed fricative_throat cannot describe the moving tract")
            if move_s is None or steps is None or not 1 <= steps <= 255:
                raise ValueError("--via-tract requires --move-s and 1 to 255 steps per move")
            start, reach, leave, end = move_s
            if not 0 <= start < reach <= leave < end <= duration:
                raise ValueError("tract moves must be ordered and fit the audio span")
            ticks = [math.floor(t * (rate * substeps) + 0.5) for t in move_s]
            if min(ticks[1] - ticks[0], ticks[3] - ticks[2]) < steps:
                raise ValueError("each tract shape needs at least one mechanics step")
            comments.append(f"# Via {via}. Only the tract geometry and its fricative law are transferred.")
            tracks["keyframes"] = [f"keyframe via source {other['tract_source']}",
                                   f"keyframe via licence {other['tract_licence']}",
                                   *(f"keyframe_section via {s}" for s in geometry["section"])]
            tracks["tract_move"] = [f"{start} {reach} via {steps}", f"{leave} {end} card {steps}"]
            if "fricative_noise" in other:
                source["fricative_noise"] = _moving_fricative(
                    other["fricative_noise"], tracks["section"], geometry["section"])
        elif move_s is not None or steps is not None:
            raise ValueError("movement controls require --via-tract")
        return self._emit(VoiceConfigSpec(comments_pre=comments), source, tracks)

    @staticmethod
    def _emit(spec, scalars, multis) -> str:
        out: List[str] = []
        for c in spec.comments_pre:
            out.append(c)
        out.append(CARD_HEADER)

        order = spec.key_order if spec.key_order is not None else CANONICAL_VOICE_ORDER
        emitted: Set[str] = set()

        def emit_key(k: str) -> None:
            if k in MULTI_KEYS:
                if k not in multis:
                    return
                for c in spec.comments_before.get(k, []):
                    out.append(c)
                if k == "keyframes":
                    # Raw `keyframe ...` and `keyframe_section ...` lines preserving order
                    for item in multis[k]:
                        out.append(item)
                else:
                    for item in multis[k]:
                        out.append(f"{k} {item}")
                emitted.add(k)
            elif k in scalars:
                for c in spec.comments_before.get(k, []):
                    out.append(c)
                out.append(f"{k} {scalars[k]}")
                emitted.add(k)

        for k in order:
            emit_key(k)
        for k in sorted(set(scalars) | set(multis)):
            if k not in emitted:
                emit_key(k)
        return "\n".join(out) + "\n"

    def lower_all(self, out_dir: pathlib.Path) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for cfg in self.config_order:
            (out_dir / self.filename_for(cfg)).write_text(self.lower_card(cfg), encoding="utf-8")
            count += 1
        return count


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For an authored /a s a/ gesture, try data/instruments/descriptions/voice/description.tsv "
               "--config dvtd-s1-ala-C3-vcv --via-tract dvtd-s1-11-bass-s-rig-1003mW-stevens "
               "--move-s .35 .45 .55 .65 --steps-per-move 2. Replace the movement controls with "
               "--hold-tract for the matching vowel. Use voice/render.sh with PACKS for native audio and traces.",
    )
    parser.add_argument("description", type=pathlib.Path, help="path to description.tsv")
    phrase = parser.add_mutually_exclusive_group()
    phrase.add_argument("--hold-tract", action="store_true", help="hold the initial DVTD tract without word-specific fold trim")
    phrase.add_argument("--via-tract", metavar="CONFIG", help="move to another tract from the same DVTD subject and back")
    parser.add_argument("--move-s", nargs=4, type=float, metavar=("START", "REACH", "LEAVE", "RETURN"),
                        help="absolute times in seconds for the two tract movements")
    parser.add_argument("--steps-per-move", type=int, help="native intermediate and final shapes per movement")
    parser.add_argument("--subglottal", type=float, nargs=2, action="append", metavar=("TIME_S", "PA"),
                        help="repeat to replace the pressure schedule for a held or moving tract")
    parser.add_argument("--rest-gap", type=float, nargs=2, action="append", metavar=("TIME_S", "GAP_M"),
                        help="repeat for the two-mass fold's full resting opening in metres. The solver "
                             "interpolates linearly and holds the first and last values outside the knots")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list all declared configurations")
    group.add_argument("--default-configs", action="store_true", help="list default render.sh configurations")
    group.add_argument("--lower", type=pathlib.Path, metavar="OUT_DIR", help="lower all configurations into OUT_DIR")
    group.add_argument("--config", help="print one lowered configuration to stdout")
    args = parser.parse_args(argv)
    if args.hold_tract or args.via_tract is not None:
        if not args.config:
            parser.error("tract controls require one --config")
    elif args.move_s or args.steps_per_move is not None or args.subglottal or args.rest_gap:
        parser.error("phrase controls require --hold-tract or --via-tract")

    desc = VoiceInstrumentDescription.load(args.description)
    if args.list:
        for cfg in desc.config_order:
            print(cfg)
    elif args.default_configs:
        for cfg in desc.default_configs:
            print(cfg)
    elif args.lower is not None:
        n = desc.lower_all(args.lower)
        print(f"lowered {n} {desc.family} cards to {args.lower}")
    elif args.hold_tract or args.via_tract is not None:
        sys.stdout.write(desc.tract_phrase(args.config, via=args.via_tract, move_s=args.move_s,
                                          steps=args.steps_per_move, pressure=args.subglottal, rest_gap=args.rest_gap))
    elif args.config is not None:
        sys.stdout.write(desc.lower_card(args.config))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
