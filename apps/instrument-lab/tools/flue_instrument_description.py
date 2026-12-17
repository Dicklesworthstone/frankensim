#!/usr/bin/env python3
"""Unified flue-instrument description (frankensim.flue-instrument-description.v1).

Declares a flue wind instrument (organ, recorder, pan-pipes, flute, tin-whistle)
as shared instrument defaults, named physical bores (with open/closed tonehole
node fingerings), viscothermal loss sections, reusable physics presets, and
named blowing-pressure gesture schedules, lowering deterministically to
`frankensim-flue-performance-v1` (bead frankensim-rc-1109-root-3gc12.12.2).
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import pathlib
import sys
from typing import Dict, List, Optional, Set, Tuple

DESCRIPTION_HEADER = "frankensim.flue-instrument-description.v1"
CARD_HEADER = "frankensim-flue-performance-v1"
GESTURE_HEADER = "frankensim-gesture-schedule-v1"

CANONICAL_BODY_ORDER: List[str] = [
    "clock",
    "output",
    "gas",
    "exterior",
    "observer_gas",
    "network",
    "duct_node",
    "duct_section",
    "radiation",
    "flue",
    "windway",
    "jet_card",
    "jet",
    "jet_response",
    "jet_transfer",
    "jet_cut_width",
    "jet_forcing_area",
    "jet_spreading",
    "jet_swing_limit",
    "jet_noise",
    "momentum_drive",
    "jet_limits",
    "wave_memory_bytes",
    "fractional",
    "viscothermal",
    "loss_section",
    "receiver",
    "outlets",
    "outlet",
    "outlet_mutual",
    "mouth_radiation",
    "mouth_aperture",
    "mouth_loss",
    "mouth_reaction",
    "window",
    "opening_losses",
    "opening_loss",
    "controls",
]

MULTI_BODY_KEYS: Set[str] = {
    "duct_node",
    "duct_section",
    "loss_section",
    "opening_loss",
    "outlet",
}


def _normalize_scalar(line_no: int, key: str, value: str, unit: str) -> str:
    if key == "wave_memory_bytes":
        if unit == "B":
            int(value)
            return value
        if unit in ("KiB", "MiB"):
            val = float(value)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"line {line_no}: `{key}` must be finite positive")
            mult = 1024 if unit == "KiB" else 1024 * 1024
            return str(int(round(val * mult)))
        raise ValueError(f"line {line_no}: `{key}` has incompatible unit `{unit}`")
    if key == "control_rate_hz":
        if unit == "Hz":
            int(value)
            return value
        if unit == "kHz":
            val = float(value)
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"line {line_no}: `{key}` must be finite positive")
            si = val * 1000.0
            rounded = round(si)
            if abs(si - rounded) > 1e-9:
                raise ValueError(f"line {line_no}: `control_rate_hz` must convert to integer Hz")
            return str(int(rounded))
        raise ValueError(f"line {line_no}: `{key}` has incompatible unit `{unit}`")
    if unit not in ("-", "1", "Hz", "B", "m", "Pa", "s", "m/s"):
        raise ValueError(f"line {line_no}: `{key}` has unsupported unit `{unit}`")
    return value


def _split_csv(value: str) -> List[str]:
    if not value or value == "-":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclasses.dataclass
class BorePart:
    nodes: List[str] = dataclasses.field(default_factory=list)
    sections: List[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class FlueConfigSpec:
    bore: Optional[str] = None
    open_nodes: List[int] = dataclasses.field(default_factory=list)
    closed_nodes: List[int] = dataclasses.field(default_factory=list)
    loss: Optional[str] = None
    gesture: Optional[str] = None
    presets: List[str] = dataclasses.field(default_factory=list)
    omit: Set[str] = dataclasses.field(default_factory=set)
    key_order: Optional[List[str]] = None
    filename: Optional[str] = None
    scalars: Dict[str, str] = dataclasses.field(default_factory=dict)
    multis: Dict[str, List[str]] = dataclasses.field(default_factory=dict)
    gesture_overrides: Dict[str, str] = dataclasses.field(default_factory=dict)
    gesture_events: List[str] = dataclasses.field(default_factory=list)


def _clare_holes(dimensions, scalars, multis, corrected):
    """Davies et al. (2006), §3. The wall sets the chimney length at all six holes.

    A closed chimney is shorter than one propagation step. Use the solver's
    closed-hole shunt at its junction. Open chimneys keep their radiation law.
    """
    records = [line.split("\t") for line in dimensions.read_text().splitlines()[2:]]
    wall, = [r[3] for r in records if r[:3] == ["bore", "main-tube", "wall-thickness"] and r[4] == "m"]
    diameter, = [float(r[3]) for r in records if r[:3] == ["bore", "main-tube", "diameter"] and r[4] == "m"]
    radii = {int(r[1][-2:]): float(r[3]) / 2 for r in records
             if r[0] == "tone-holes" and r[2] == "diameter" and r[4] == "m"}
    nodes = list(multis["duct_node"])
    sections = [s.split() for s in multis["duct_section"]]
    if len(nodes) != 16 or len(sections) != 15 or not 0 < float(wall) < math.inf:
        raise ValueError("expected the Clare six-hole bore and a positive wall thickness")
    removed = set()
    bore = sections[2][3]
    if not 0 < diameter < math.inf or float(bore) != diameter / 2:
        raise ValueError("Clare bore disagrees with the specimen")
    # The card numbers from the window, the specimen from the open end.
    for k in range(6):
        junction = 3 + 2 * k
        tip = junction + 1
        side = sections[junction]
        if (side[:2] != [str(junction), str(tip)] or nodes[junction] != "junction"
                or nodes[tip] not in ("reflection 1", "reflection -1")
                or float(side[3]) != radii[6 - k] or float(sections[junction + 1][3]) != diameter / 2):
            raise ValueError("Clare hole layout disagrees with the specimen")
        if nodes[tip] == "reflection 1":
            nodes[junction] = f"closed-hole {side[3]} {wall}"
            if corrected:
                # Delegate both Lefebvre–Scavone lengths and the volume
                # returned by shortening the arms to the native shunt.
                nodes[junction] += f" matching series {bore}"
            removed.add(tip)
        else:
            side[2] = wall
            if len(side) == 5:
                # A bare wall is shorter than one step. The inner length
                # belongs to the open chimney even on a centred-jet card.
                side.extend(["inner", bore, "matching", "series"])
            elif side[5:] != ["inner", bore, "matching", "series"]:
                raise ValueError("unexpected Clare open chimney correction")

    # Losses index sections. Receivers index nodes. The pocket and bell stay.
    node_id = {n: str(i) for i, n in enumerate(n for n in range(len(nodes)) if n not in removed)}
    edges = {i: s for i, s in enumerate(sections) if int(s[1]) not in removed}
    edge_id = {edge: str(i) for i, edge in enumerate(edges)}
    multis["duct_node"] = [nodes[n] for n in node_id]
    multis["duct_section"] = [" ".join([node_id[int(s[0])], node_id[int(s[1])], *s[2:]]) for s in edges.values()]
    scalars["network"] = f"{len(node_id)} {len(edges)}"

    def remap(line, ids):
        index, rest = line.split(" ", 1)
        return f"{ids[int(index)]} {rest}"

    multis["loss_section"] = [remap(s, edge_id) for s in multis["loss_section"]]
    scalars["outlets"] = remap(scalars["outlets"], node_id)
    multis["outlet"] = [remap(s, node_id) for s in multis.get("outlet", [])]


class FlueInstrumentDescription:
    def __init__(
        self,
        meta: Dict[str, str],
        defaults: Dict[str, str],
        default_multis: Dict[str, List[str]],
        default_gesture: Dict[str, str],
        bores: Dict[str, BorePart],
        losses: Dict[str, List[str]],
        gestures: Dict[str, List[str]],
        presets: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]],
        configs: Dict[str, FlueConfigSpec],
        config_order: List[str],
    ) -> None:
        self.meta = meta
        self.defaults = defaults
        self.default_multis = default_multis
        self.default_gesture = default_gesture
        self.bores = bores
        self.losses = losses
        self.gestures = gestures
        self.presets = presets
        self.configs = configs
        self.config_order = config_order

    @property
    def family(self) -> str:
        return self.meta["family"]

    @classmethod
    def load(cls, path: pathlib.Path) -> "FlueInstrumentDescription":
        return cls.parse(path.read_text(encoding="utf-8"))

    @classmethod
    def parse(cls, text: str) -> "FlueInstrumentDescription":
        lines = text.splitlines()
        if not lines:
            raise ValueError("empty flue instrument description")
        if lines[0].strip() != DESCRIPTION_HEADER:
            raise ValueError(
                f"line 1: expected `{DESCRIPTION_HEADER}`, got `{lines[0].strip()}`"
            )

        meta: Dict[str, str] = {}
        defaults: Dict[str, str] = {}
        default_multis: Dict[str, List[str]] = {}
        default_gesture: Dict[str, str] = {}
        bores: Dict[str, BorePart] = {}
        losses: Dict[str, List[str]] = {}
        gestures: Dict[str, List[str]] = {}
        presets: Dict[str, Tuple[Dict[str, str], Dict[str, List[str]]]] = {}
        configs: Dict[str, FlueConfigSpec] = {}
        config_order: List[str] = []
        seen_single_keys: Set[str] = set()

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
                if key in seen_single_keys:
                    raise ValueError(f"line {idx}: duplicate key `{key}`")
                seen_single_keys.add(key)
                if unit != "-":
                    raise ValueError(f"line {idx}: `{key}` unit must be `-`")
                meta[key[len("instrument.") :]] = value
                continue

            if key.startswith("default.gesture."):
                if key in seen_single_keys:
                    raise ValueError(f"line {idx}: duplicate key `{key}`")
                seen_single_keys.add(key)
                gfield = key[len("default.gesture.") :]
                default_gesture[gfield] = _normalize_scalar(idx, gfield, value, unit)
                continue

            if key.startswith("default."):
                field = key[len("default.") :]
                if field in MULTI_BODY_KEYS:
                    default_multis.setdefault(field, []).append(value)
                else:
                    if key in seen_single_keys:
                        raise ValueError(f"line {idx}: duplicate key `{key}`")
                    seen_single_keys.add(key)
                    defaults[field] = _normalize_scalar(idx, field, value, unit)
                continue

            if key.startswith("bore."):
                rest = key[len("bore.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `bore.<name>.<node|section>`, got `{key}`")
                bname, kind = rest.split(".", 1)
                part = bores.setdefault(bname, BorePart())
                if kind == "node":
                    part.nodes.append(value)
                elif kind == "section":
                    part.sections.append(value)
                else:
                    raise ValueError(f"line {idx}: unknown bore field `{kind}`")
                continue

            if key.startswith("loss."):
                rest = key[len("loss.") :]
                if not rest.endswith(".section"):
                    raise ValueError(f"line {idx}: expected `loss.<name>.section`, got `{key}`")
                lname = rest[: -len(".section")]
                losses.setdefault(lname, []).append(value)
                continue

            if key.startswith("gesture."):
                rest = key[len("gesture.") :]
                if not rest.endswith(".event"):
                    raise ValueError(f"line {idx}: expected `gesture.<name>.event`, got `{key}`")
                gname = rest[: -len(".event")]
                gestures.setdefault(gname, []).append(value)
                continue

            if key.startswith("preset."):
                rest = key[len("preset.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `preset.<name>.<field>`, got `{key}`")
                pname, field = rest.split(".", 1)
                pscalars, pmultis = presets.setdefault(pname, ({}, {}))
                if field in MULTI_BODY_KEYS:
                    pmultis.setdefault(field, []).append(value)
                else:
                    if key in seen_single_keys:
                        raise ValueError(f"line {idx}: duplicate key `{key}`")
                    seen_single_keys.add(key)
                    pscalars[field] = _normalize_scalar(idx, field, value, unit)
                continue

            if key.startswith("config."):
                rest = key[len("config.") :]
                if "." not in rest:
                    raise ValueError(f"line {idx}: expected `config.<name>.<field>`, got `{key}`")
                cname, field = rest.split(".", 1)
                if cname not in configs:
                    config_order.append(cname)
                    configs[cname] = FlueConfigSpec()
                spec = configs[cname]

                if field == "bore":
                    spec.bore = value
                elif field == "open_nodes":
                    spec.open_nodes = [int(x) for x in _split_csv(value)]
                elif field == "closed_nodes":
                    spec.closed_nodes = [int(x) for x in _split_csv(value)]
                elif field == "loss":
                    spec.loss = value
                elif field == "gesture":
                    spec.gesture = value
                elif field == "presets":
                    spec.presets = _split_csv(value)
                elif field == "omit":
                    spec.omit.update(_split_csv(value))
                elif field == "key_order":
                    spec.key_order = _split_csv(value)
                elif field == "filename":
                    spec.filename = value
                elif field == "gesture.event":
                    spec.gesture_events.append(value)
                elif field.startswith("gesture."):
                    gfield = field[len("gesture.") :]
                    spec.gesture_overrides[gfield] = _normalize_scalar(idx, gfield, value, unit)
                elif field in MULTI_BODY_KEYS:
                    spec.multis.setdefault(field, []).append(value)
                else:
                    if key in seen_single_keys:
                        raise ValueError(f"line {idx}: duplicate key `{key}`")
                    seen_single_keys.add(key)
                    spec.scalars[field] = _normalize_scalar(idx, field, value, unit)
                continue

            raise ValueError(f"line {idx}: unknown description key `{key}`")

        if "family" not in meta:
            raise ValueError("missing `instrument.family` row")
        if not configs:
            raise ValueError("flue instrument description declares no `config.*` entries")
        for cname, spec in configs.items():
            if spec.bore is not None and spec.bore not in bores:
                raise ValueError(f"config `{cname}` references unknown bore `{spec.bore}`")
            if spec.loss is not None and spec.loss not in losses:
                raise ValueError(f"config `{cname}` references unknown loss `{spec.loss}`")
            if spec.gesture is not None and spec.gesture not in gestures:
                raise ValueError(f"config `{cname}` references unknown gesture `{spec.gesture}`")
            for pname in spec.presets:
                if pname not in presets:
                    raise ValueError(f"config `{cname}` references unknown preset `{pname}`")

        return cls(
            meta=meta,
            defaults=defaults,
            default_multis=default_multis,
            default_gesture=default_gesture,
            bores=bores,
            losses=losses,
            gestures=gestures,
            presets=presets,
            configs=configs,
            config_order=config_order,
        )

    def filename_for(self, config: str) -> str:
        spec = self._require_config(config)
        return spec.filename or f"{config}.performance"

    def _require_config(self, config: str) -> FlueConfigSpec:
        if config not in self.configs:
            raise KeyError(
                f"unknown configuration `{config}` in `{self.family}` "
                f"(available: {', '.join(self.config_order)})"
            )
        return self.configs[config]

    def lower_card(self, config: str, *, seed: Optional[int] = None, window_cells: Optional[int] = None,
                   clare_dimensions: Optional[pathlib.Path] = None, correct_closed_holes: bool = False) -> str:
        spec = self._require_config(config)
        scalars = dict(self.defaults)
        multis: Dict[str, List[str]] = {k: list(v) for k, v in self.default_multis.items()}

        for pname in spec.presets:
            pscalars, pmultis = self.presets[pname]
            scalars.update(pscalars)
            for k, v in pmultis.items():
                multis[k] = list(v)

        if spec.bore is not None:
            bore = self.bores[spec.bore]
            nodes = list(bore.nodes)
            for nidx in spec.open_nodes:
                if not 0 <= nidx < len(nodes):
                    raise ValueError(f"config `{config}` open_nodes index {nidx} out of range")
                nodes[nidx] = "reflection -1"
            for nidx in spec.closed_nodes:
                if not 0 <= nidx < len(nodes):
                    raise ValueError(f"config `{config}` closed_nodes index {nidx} out of range")
                nodes[nidx] = "reflection 1"
            multis["duct_node"] = nodes
            multis["duct_section"] = list(bore.sections)
            scalars["network"] = f"{len(nodes)} {len(bore.sections)}"

        if spec.loss is not None:
            lsecs = list(self.losses[spec.loss])
            multis["loss_section"] = lsecs
            scalars["viscothermal"] = f"sections {len(lsecs)}"

        for k in spec.omit:
            scalars.pop(k, None)
            multis.pop(k, None)

        scalars.update(spec.scalars)
        for k, v in spec.multis.items():
            multis[k] = list(v)
        if "loss_section" in spec.multis and "viscothermal" not in spec.scalars and "viscothermal" not in spec.omit:
            scalars["viscothermal"] = f"sections {len(multis['loss_section'])}"
        if "opening_loss" in multis and "opening_losses" not in scalars and "opening_losses" not in spec.omit:
            scalars["opening_losses"] = str(len(multis["opening_loss"]))

        if correct_closed_holes and clare_dimensions is None:
            raise ValueError("closed-hole corrections require Clare dimensions")
        if clare_dimensions is not None:
            if self.family != "tin-whistle":
                raise ValueError("the Clare specimen applies only to tin-whistle")
            _clare_holes(clare_dimensions, scalars, multis, correct_closed_holes)

        if window_cells is not None:
            window = scalars.get("window", "").split()
            if len(window) < 2 or window[0] not in ("wall-cut", "embouchure"):
                raise ValueError("--window-cells needs a wall-cut or embouchure window")
            if not 2 <= window_cells <= 32:
                raise ValueError("the native window requires 2 to 32 axial cells")
            window[1] = str(window_cells)
            scalars["window"] = " ".join(window)

        if seed is not None and "jet" in scalars:
            parts = scalars["jet"].split()
            if len(parts) == 4:
                parts[2] = str(seed)
                scalars["jet"] = " ".join(parts)

        order = spec.key_order if spec.key_order is not None else CANONICAL_BODY_ORDER
        out: List[str] = [CARD_HEADER]
        emitted: Set[str] = set()

        def emit_key(k: str) -> None:
            if k in MULTI_BODY_KEYS:
                if k in multis:
                    for item in multis[k]:
                        out.append(f"{k} {item}")
                    emitted.add(k)
            elif k in scalars:
                out.append(f"{k} {scalars[k]}")
                emitted.add(k)

        for k in order:
            emit_key(k)
        for k in sorted(set(scalars) | set(multis)):
            if k not in emitted:
                emit_key(k)

        # Gesture section
        gmeta = dict(self.default_gesture)
        gmeta.update(spec.gesture_overrides)
        events = (
            list(spec.gesture_events)
            if spec.gesture_events
            else (list(self.gestures[spec.gesture]) if spec.gesture is not None else [])
        )
        out.append("gesture")
        out.append(GESTURE_HEADER)
        out.append(f"control_rate_hz\t{gmeta['control_rate_hz']}")
        out.append(f"tracks\t{gmeta.get('tracks', '1')}")
        out.append(f"track\t{gmeta['track']}")
        out.append(f"initial\t{gmeta['initial']}")
        out.append(f"events\t{len(events)}")
        for ev in events:
            out.append(f"event\t{ev}")
        return "\n".join(out) + "\n"

    def lower_all(self, out_dir: pathlib.Path, *, seed: Optional[int] = None) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        for cfg in self.config_order:
            text = self.lower_card(cfg, seed=seed)
            (out_dir / self.filename_for(cfg)).write_text(text, encoding="utf-8")
            count += 1
        return count


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For two breaths on one fingering, try data/instruments/descriptions/flute/description.tsv "
               "--config flute-d4 --breath 0 .46 --breath .5 .96 --duration-s 1.26. "
               "Save stdout as a .performance file for music_render wind or Instrument Lab.",
    )
    parser.add_argument("description", type=pathlib.Path, help="path to description.tsv")
    parser.add_argument("--seed", type=int, help="optional jet noise seed override")
    parser.add_argument("--window-cells", type=int, metavar="N",
                        help="set the starting axial grid for the window solve (2 to 32 cells). "
                             "Coarse grids are for exploratory comparisons.")
    parser.add_argument("--clare-holes", choices=("wall", "corrected"),
                        help="use the measured whistle wall and open chimneys, optionally correcting closed holes too")
    pressure = parser.add_mutually_exclusive_group()
    pressure.add_argument("--return-ramp", action="store_true",
                          help="with --config, retrace the crescendo before release at the same pressure rate")
    pressure.add_argument("--breath", nargs=2, type=float, action="append", metavar=("START_S", "RELEASE_S"),
                          help="repeat the configured pressure curve and start its shutoff at RELEASE_S. "
                               "Repeat for more breaths in the same solve. Both times are absolute.")
    parser.add_argument("--duration-s", type=float,
                        help="total audio span including ringdown with --breath (default: card duration)")
    parser.add_argument("--jet-angle", nargs=3, type=float, action="append",
                        metavar=("START_S", "RAMP_S", "TARGET_RAD"),
                        help="turn a free lip jet independently of pressure. Repeat for more turns.")
    parser.add_argument("--receiver-turn-deg", type=float, metavar="DEGREES",
                        help="rotate the microphone around the radiating mouth from +z toward +x, "
                             "keeping its distance and the player's controls fixed")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list declared configurations")
    group.add_argument("--lower", type=pathlib.Path, metavar="OUT_DIR", help="lower all configurations to OUT_DIR")
    group.add_argument("--config", help="print one lowered configuration to stdout")
    args = parser.parse_args(argv)
    if args.duration_s is not None and not args.breath:
        parser.error("--duration-s requires --breath")
    if (args.return_ramp or args.clare_holes or args.breath or args.jet_angle
            or args.window_cells is not None or args.receiver_turn_deg is not None) and not args.config:
        parser.error("geometry and gesture overrides require a single --config")

    desc = FlueInstrumentDescription.load(args.description)
    if args.list:
        for cfg in desc.config_order:
            print(cfg)
    elif args.lower is not None:
        n = desc.lower_all(args.lower, seed=args.seed)
        print(f"lowered {n} {desc.family} cards to {args.lower}")
    elif args.config is not None:
        dims = None
        if args.clare_holes:
            dims = args.description.resolve().parents[2] / "geometry/tinwhistle-clare-d-davies2006/dimensions.tsv"
        card = desc.lower_card(args.config, seed=args.seed, window_cells=args.window_cells, clare_dimensions=dims,
                               correct_closed_holes=args.clare_holes == "corrected")
        if args.return_ramp:
            from wind_phrase import return_ramp
            card = return_ramp(card)
        elif args.breath:
            from wind_phrase import wind_phrase
            card = wind_phrase(card, args.breath, duration_s=args.duration_s)
        if args.jet_angle:
            from wind_phrase import jet_angle
            card = jet_angle(card, args.jet_angle)
        if args.receiver_turn_deg is not None:
            from wind_phrase import flute_receiver
            card = flute_receiver(card, args.receiver_turn_deg)
        sys.stdout.write(card)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from None
