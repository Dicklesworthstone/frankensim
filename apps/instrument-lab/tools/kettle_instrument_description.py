#!/usr/bin/env python3
"""Unified kettle-drum instrument description (frankensim.kettle-instrument-description.v1).

Declares a kettle drum (timpani) as shared kettle geometry (`kettle.<name>`),
head, air, mallet, and felt parts with explicit SI units, lowering
deterministically to `frankensim-kettle-v1` (bead frankensim-rc-1109-root-3gc12.12.2).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys
from typing import Dict, List, Optional, Set

DESCRIPTION_HEADER = "frankensim.kettle-instrument-description.v1"
CARD_HEADER = "frankensim-kettle-v1"

CANONICAL_KETTLE_ORDER: List[str] = [
    "station",
    "head",
    "head_mesh",
    "head_band_hz",
    "maximum_slope",
    "air",
    "air_mesh",
    "air_maximum_hz",
    "rate_hz",
    "mallet",
    "felt",
    "outer_station",
]

MULTI_KEYS: Set[str] = {"station", "outer_station"}


def _normalize_scalar(line_no: int, field: str, value: str, unit: str) -> str:
    if field in ("air_maximum_hz", "rate_hz"):
        if unit == "Hz":
            v = float(value)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"line {line_no}: `{field}` must be finite positive")
            return value
        if unit == "kHz":
            v = float(value)
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"line {line_no}: `{field}` must be finite positive")
            si = v * 1e3
            rounded = round(si)
            if abs(si - rounded) <= 1e-9:
                return str(int(rounded))
            return f"{si:.15g}"
        raise ValueError(f"line {line_no}: `{field}` has incompatible unit `{unit}`")
    if unit not in ("-", "1", "m", "Hz", "Pa", "N/m", "kg/m3", "m/s"):
        raise ValueError(f"line {line_no}: `{field}` has unsupported unit `{unit}`")
    return value


@dataclasses.dataclass
class KettleGeometry:
    inner_stations: List[str] = dataclasses.field(default_factory=list)
    outer_stations: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class KettleConfigSpec:
    kettle: Optional[str] = None
    filename: Optional[str] = None
    comments_header: List[str] = dataclasses.field(default_factory=list)
    comments_before: Dict[str, List[str]] = dataclasses.field(default_factory=dict)
    scalars: Dict[str, str] = dataclasses.field(default_factory=dict)
    multis: Dict[str, List[str]] = dataclasses.field(default_factory=dict)


class KettleInstrumentDescription:
    def __init__(
        self,
        meta: Dict[str, str],
        defaults: Dict[str, str],
        kettles: Dict[str, KettleGeometry],
        configs: Dict[str, KettleConfigSpec],
        config_order: List[str],
    ) -> None:
        self.meta = meta
        self.defaults = defaults
        self.kettles = kettles
        self.configs = configs
        self.config_order = config_order

    @property
    def family(self) -> str:
        return self.meta["family"]

    @classmethod
    def load(cls, path: pathlib.Path) -> "KettleInstrumentDescription":
        return cls.parse(path.read_text(encoding="utf-8"))

    @classmethod
    def parse(cls, text: str) -> "KettleInstrumentDescription":
        lines = text.splitlines()
        if not lines:
            raise ValueError("empty kettle instrument description")
        if lines[0].strip() != DESCRIPTION_HEADER:
            raise ValueError(
                f"line 1: expected `{DESCRIPTION_HEADER}`, got `{lines[0].strip()}`"
            )

        meta: Dict[str, str] = {}
        defaults: Dict[str, str] = {}
        kettles: Dict[str, KettleGeometry] = {}
        configs: Dict[str, KettleConfigSpec] = {}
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

            if key.startswith("kettle."):
                rest = key[len("kettle.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `kettle.<name>.<station|outer_station>`, got `{key}`")
                kname, field = rest.split(".", 1)
                geom = kettles.setdefault(kname, KettleGeometry())
                if field == "station":
                    geom.inner_stations.append(value)
                elif field == "outer_station":
                    geom.outer_stations.append(value)
                else:
                    raise ValueError(f"line {idx}: unknown kettle field `{field}`")
                continue

            if key.startswith("config."):
                rest = key[len("config.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `config.<name>.<field>`, got `{key}`")
                cname, field = rest.split(".", 1)
                if cname not in configs:
                    config_order.append(cname)
                    configs[cname] = KettleConfigSpec()
                spec = configs[cname]

                if field == "kettle":
                    spec.kettle = value
                elif field == "filename":
                    spec.filename = value
                elif field == "comment":
                    spec.comments_header.append(value)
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
            raise ValueError("kettle instrument description declares no `config.*` entries")
        for cname, spec in configs.items():
            if spec.kettle is not None and spec.kettle not in kettles:
                raise ValueError(f"config `{cname}` references unknown kettle `{spec.kettle}`")

        return cls(
            meta=meta,
            defaults=defaults,
            kettles=kettles,
            configs=configs,
            config_order=config_order,
        )

    def _require_config(self, config: str) -> KettleConfigSpec:
        if config not in self.configs:
            raise KeyError(
                f"unknown configuration `{config}` in `{self.family}` "
                f"(available: {', '.join(self.config_order)})"
            )
        return self.configs[config]

    def filename_for(self, config: str) -> str:
        spec = self._require_config(config)
        return spec.filename or f"{config}.fsk"

    def lower_card(self, config: str) -> str:
        spec = self._require_config(config)
        scalars = dict(self.defaults)
        multis: Dict[str, List[str]] = {}
        if spec.kettle is not None:
            geom = self.kettles[spec.kettle]
            multis["station"] = list(geom.inner_stations)
            multis["outer_station"] = list(geom.outer_stations)
        scalars.update(spec.scalars)
        for k, v in spec.multis.items():
            multis[k] = list(v)

        out: List[str] = [CARD_HEADER]
        for c in spec.comments_header:
            out.append(c)
        for k in CANONICAL_KETTLE_ORDER:
            if k in MULTI_KEYS:
                if k not in multis:
                    continue
                for c in spec.comments_before.get(k, []):
                    out.append(c)
                for item in multis[k]:
                    out.append(f"{k},{item}")
            elif k in scalars:
                for c in spec.comments_before.get(k, []):
                    out.append(c)
                out.append(f"{k},{scalars[k]}")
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
    group.add_argument("--list", action="store_true", help="list declared kettle configurations")
    group.add_argument("--lower", type=pathlib.Path, metavar="OUT_DIR", help="lower all kettle cards into OUT_DIR")
    group.add_argument("--config", help="print one lowered kettle card to stdout")
    args = parser.parse_args(argv)

    desc = KettleInstrumentDescription.load(args.description)
    if args.list:
        for cfg in desc.config_order:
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
