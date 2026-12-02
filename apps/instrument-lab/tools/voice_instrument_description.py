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
import sys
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

    def lower_card(self, config: str) -> str:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", type=pathlib.Path, help="path to description.tsv")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list all declared configurations")
    group.add_argument("--default-configs", action="store_true", help="list default render.sh configurations")
    group.add_argument("--lower", type=pathlib.Path, metavar="OUT_DIR", help="lower all configurations into OUT_DIR")
    group.add_argument("--config", help="print one lowered configuration to stdout")
    args = parser.parse_args(argv)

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
    elif args.config is not None:
        sys.stdout.write(desc.lower_card(args.config))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
