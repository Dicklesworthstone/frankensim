#!/usr/bin/env python3
"""Render or analyze an existing material-string assembly through its native solver.

All mechanics, material admission, gas resolution and PCM encoding stay in the
native material_strings executable. This launcher stages its original inputs;
it neither estimates missing properties nor tunes a string after substitution.
Explicit --pack-manifest bindings invoke the existing Rust matdb-pack compiler;
its output enters the native solve, while portable Lab experiments retain the
original editable manifests and source tables for recompilation.
Contact profiles reach that same native solve. Optional native decimation changes
only the observed audio clock, retaining the authored mechanical resolution.
Original shell tables and assembly options are staged unchanged; the native
performer lowers them and binds their body/cavity dimensions when it runs.
The output directory must be new. Python's standard library suffices for native
rendering and harmonic analysis; --analysis additionally uses the existing
instrgrade dependencies for listening exports.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def row(lines: list[str], key: str) -> tuple[int, list[str]]:
    matches = [(i, line.split()) for i, line in enumerate(lines) if line.startswith(key + " ")]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {key} record")
    return matches[0]


def gas_records(text: str, exterior: str | None, cavity: str | None) -> str:
    """Replace only explicitly selected native media, without evaluating either.

    An absent cavity record inherits the exterior in the native solver. An
    existing one remains independent, including when only the exterior changes.
    The launcher supplies canonical LF text required by the native schedule.
    Keep the original material state, molecular law and mechanics.
    """
    for option, value in (("--gas-record", exterior), ("--cavity-gas-record", cavity)):
        if value is not None and (not value.strip() or "\n" in value or "\r" in value):
            raise ValueError(f"{option} must be one nonempty record")
    if exterior is None and cavity is None:
        return text
    header, schedule = text.split("\nschedule\n", 1)
    lines = header.splitlines()
    keys = [line.split()[0] if line.split() else "" for line in lines]
    gas_rows = [i for i, key in enumerate(keys) if key == "gas"]
    cavity_rows = [i for i, key in enumerate(keys) if key == "cavity_gas"]
    if len(gas_rows) != 1:
        raise ValueError("expected exactly one gas record")
    gas_row = gas_rows[0]
    if len(cavity_rows) > 1 or (cavity_rows and cavity_rows[0] != gas_row + 1):
        raise ValueError("cavity_gas must be a single record immediately after gas")

    if exterior is not None:
        lines[gas_row] = "gas " + exterior
    if cavity is not None:
        if cavity_rows:
            index = cavity_rows[0]
            lines[index] = "cavity_gas " + cavity
        else:
            lines.insert(gas_row + 1, "cavity_gas " + cavity)
    return "\n".join(lines) + "\nschedule\n" + schedule


def rust_e(value: float) -> str:
    """Canonical gesture f64 exponent spelling, as used by the existing note generator."""
    if not math.isfinite(value):
        raise ValueError("nonfinite gesture value")
    if value == 0:
        return "0e0"
    sign, digits, exponent = Decimal(repr(value)).as_tuple()
    digits = list(digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    mantissa = str(digits[0]) + ("." + "".join(map(str, digits[1:])) if len(digits) > 1 else "")
    return ("-" if sign else "") + f"{mantissa}e{exponent + len(digits) - 1}"


def _bow_path(commands, rate, samples):
    """Read bridge fractions at the endpoints of nonoverlapping ramps."""
    if not commands or commands[0][0] != "initial":
        raise ValueError("missing initial bow position")

    def sample(t):
        at = t * rate
        if not math.isfinite(at) or not 0 <= at <= samples or abs(at - round(at)) > 1e-6:
            raise ValueError("bow position endpoint must lie on the mechanical clock")
        return round(at)

    points = []
    for r in commands:
        beta = float(r[-1])
        if not 0 < beta < 1:
            raise ValueError("bow distance must be inside the speaking span")
        if not points:
            points.append((0, beta))
            continue
        if r[0] != "event":
            raise ValueError("expected one initial bow position")
        start, duration = map(float, r[1:3])
        first, last = sample(start), sample(start + duration)
        prev, pos = points[-1]
        if first < prev or duration < 0 or (first == last and beta != pos):
            raise ValueError("bow motion requires continuous nonoverlapping ramps")
        if first > prev:
            points.append((first, pos))
        if last > first:
            points.append((last, beta))
    return points


def _stroke_mean(commands, points, rate):
    """Exact piecewise-linear time average up to the start of the final lift."""
    lift = commands[-1]
    if lift[0] != "event" or float(lift[-2]) != 0 or float(lift[1]) <= 0:
        raise ValueError("mean bow position needs a final lift after a nonempty stroke")
    end = round(float(lift[1]) * rate)
    if end <= 0:
        raise ValueError("mean bow position needs at least one mechanical sample before lift")
    return math.fsum((x + y) * (b - a) for (a, x), (b, y) in zip(points, points[1:]) if b <= end) / (2 * end)


def _bow_motion_lines(points, length, rate, limits):
    """Drop only knots whose linear replacement stays within the requested spatial error."""
    speed, tolerance = limits
    if not (math.isfinite(speed) and speed > 0 and math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError("expected positive travel speed and nonnegative position tolerance")
    for (a, x), (b, y) in zip(points, points[1:]):
        if abs(y - x) * length * rate > speed * (b - a):
            raise ValueError("source bow travel exceeds the supplied speed limit")
    if all(y == points[0][1] for _, y in points):
        return []
    # On each input segment the difference of the two interpolants is
    # linear. Its absolute maximum is attained at one of the input knots.
    pending = [(0, len(points) - 1)]
    kept = []
    while pending:
        i, j = pending.pop()
        a, x = points[i]
        b, y = points[j]
        worst, split = tolerance, None
        for k in range(i + 1, j):
            t, v = points[k]
            error = abs(v - (x + (y - x) * ((t - a) / (b - a)))) * length
            if error > worst:
                worst, split = error, k
        if split is None:
            kept.append(f"bow_station_knot {b} {y}")
        else:
            pending.extend(((split, j), (i, split)))
        if len(kept) + len(pending) > 128:
            raise ValueError("bow path needs more than 128 native knots at this tolerance")
    return [f"bow_station_motion {speed} {speed / rate} 1048576 {len(kept)}", *kept]


def bow_schedule(text: str, card: str, string: int, distance_from_bridge: float | None,
                 *, motion_limits: tuple[float, float] | None = None, mean_station=False) -> str:
    """Use only a card's physical bow commands/horizon, never its old string or body.

    The requested distance is a fraction of the speaking span between the nut
    and the material string's bridge. No length, tension, mass or loss is changed.
    Fixed placement refuses moving cards. Explicit motion sends geometry to
    the native bow station program, leaving velocity and load on the gesture.
    """
    header, _ = text.split("\nschedule\n", 1)
    old_header, schedule = card.split("\nschedule\n", 1)
    lines = header.splitlines()
    strings = [line.split() for line in lines if line.startswith("string ")]
    if not 0 <= string < len(strings) or (distance_from_bridge is not None and not 0 < distance_from_bridge < 1):
        raise ValueError("bow string index or bridge-relative station is outside the supplied geometry")
    if sum((distance_from_bridge is not None, motion_limits is not None, mean_station)) != 1:
        raise ValueError("choose fixed bow distance, stroke mean or motion limits")
    if any(line.startswith("bow_station_motion ") for line in lines):
        raise ValueError("material performance already has a bow station path")
    fields = strings[string]
    # v1 has a scalar tension; v2/v3 explicitly select tension or extension.
    bridge_index = 7 if lines[0].endswith("-v1") else 9 if fields[4] == "extension" else 8
    bridge = float(fields[bridge_index])
    records = [line.split("\t") for line in schedule.splitlines()]
    if [r for r in records if r[0] == "tracks"] != [["tracks", "1"]]:
        raise ValueError("a bow card must contain exactly one canonical bow track")
    commands = []
    for r in records:
        if r[0] == "track":
            if len(r) != 4 or r[2] != "bow":
                raise ValueError("source card has a non-bow track")
            r[3] = str(string)
        elif r[0] in ("initial", "event"):
            kind = 1 if r[0] == "initial" else 3
            if len(r) != kind + 4 or r[kind] != "bow":
                raise ValueError("source card has a non-bow command")
            commands.append(r)
    i, audio = row(lines, "audio")
    _, old_audio = row(old_header.splitlines(), "audio")
    samples, remainder = divmod(int(old_audio[2]) * int(audio[1]), int(old_audio[1]))
    if remainder:
        raise ValueError("source bow duration is not an integer number of target-clock samples")
    if mean_station:
        distance_from_bridge = _stroke_mean(commands, _bow_path(commands, int(audio[1]), samples), int(audio[1]))
        at = rust_e(bridge * (1 - distance_from_bridge))
    elif motion_limits is not None:
        points = [(t, bridge * (1 - beta)) for t, beta in _bow_path(commands, int(audio[1]), samples)]
        at = rust_e(points[0][1])
        path = _bow_motion_lines(points, float(fields[2]), int(audio[1]), motion_limits)
        if path:
            if any(line.startswith("bow-residual-flexibility ") for line in lines):
                raise ValueError("bow residual flexibility requires a fixed point in the native solver")
            index, _ = row(lines, "forces")
            lines[index:index] = path
    else:
        if len({float(r[-1]) for r in commands}) != 1:
            raise ValueError("moving-station bow cards require --bow-station-motion or --bow-mean-station")
        at = rust_e(bridge * (1 - distance_from_bridge))
    for command in commands:
        command[-1] = at
    audio[2] = str(samples)
    lines[i] = " ".join(audio)
    return "\n".join(lines) + "\nschedule\n" + "\n".join("\t".join(r) for r in records) + "\n"


def material_state_bindings(bindings: list[list[str]], manifests: list[str]) -> dict[str, list[str]]:
    """Explicit original card identities; never infer chemistry or a contact pair.

    The Rust compiler owns material-card admission. Here we only prevent an
    ignored, ambiguous or malformed CLI binding before staging any sources.
    """
    targets = {binding.partition("=")[0] for binding in manifests}
    states = {}
    for binding in bindings:
        if len(binding) != 5:
            raise ValueError("--pack-material-state needs PACK CHEMISTRY PHASE PROCESS REVISION")
        name, *identity = binding
        if name not in targets or name in states:
            raise ValueError("--pack-material-state must name one distinct --pack-manifest target")
        if any(not part.strip() or part.startswith("--")
               or any(ord(char) < 32 or ord(char) == 127 for char in part)
               for part in identity[:3]):
            raise ValueError("material chemistry, phase and process must be nonempty identity fields")
        revision = identity[3]
        if not re.fullmatch(r"0|[1-9][0-9]*", revision) or int(revision) > 4_294_967_295:
            raise ValueError("material revision must be a canonical unsigned 32-bit integer")
        states[name] = identity
    return states


def stage_packs(texts: list[str], root: Path, replacements: list[str], output: Path,
                manifests: list[str] | None = None, compiler: str | None = None,
                material_states: list[list[str]] | None = None,
                source_inputs: dict | None = None) -> list[str]:
    # These are the existing binary pack formats, copied byte for byte.
    # Rust remains the material decoder and property/domain authority.
    states = material_state_bindings(material_states or [], manifests or [])
    suffixes = (".fsmatpk", ".fsintpk", ".fsmodelpk")
    available = {str(p.relative_to(root)): p for suffix in suffixes for p in root.rglob("*" + suffix)}
    tokens = {token for text in texts for line in text.splitlines() if not line.startswith("#") for token in line.split()}
    if manifests and compiler is None:
        raise ValueError("--pack-manifest requires --pack-compiler")
    bound = set()
    compiled = {}
    for option, bindings, sources in (("--pack", replacements, available),
                                      ("--pack-manifest", manifests or [], compiled)):
        for binding in bindings:
            name, sep, source = binding.partition("=")
            # Explicit bindings may use any native-referenced filename. Rust
            # compiles and decodes the actual bulk/interface/model source.
            if not sep or not name or not source or name not in tokens or name in bound:
                raise ValueError(f"{option} must name one distinct referenced path: {binding!r}")
            path = Path(name)
            if path.is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
                raise ValueError("material pack paths must stay relative to the performance directory")
            sources[name] = Path(source).expanduser().resolve()
            bound.add(name)
    required = {t for t in tokens if t.endswith(suffixes)} | bound
    for name in sorted(required):
        if name not in available and name not in compiled:
            raise ValueError(f"missing material pack {name}; supply --pack-root, --pack {name}=PATH or --pack-manifest {name}=MANIFEST")
    input_dir = Path(tempfile.mkdtemp(prefix="material-inputs-", dir=output)) if compiled and source_inputs is not None else None
    for index, name in enumerate(sorted(required)):
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if name in compiled:
            if destination.exists():
                raise FileExistsError(destination)
            # The existing compiler resolves sibling source tables, source
            # identity, dimensions, uncertainty and validity from the manifest.
            # A failed compilation stops here; never use a stale available pack.
            state_args = ["--material-state", *states[name]] if name in states else []
            input_path = input_dir / f"{index}.json" if input_dir else None
            input_args = ["--source-inputs", str(input_path)] if input_path else []
            subprocess.run([compiler, "matdb-pack", "--manifest", str(compiled[name]),
                            "--out", str(destination), *state_args, *input_args], check=True)
            if not destination.is_file() or destination.stat().st_size == 0:
                raise ValueError(f"material compiler did not create a nonempty pack: {name}")
            if input_path is not None:
                with input_path.open("rb") as stream:
                    raw = stream.read(48 * 1024 * 1024 + 1)
                if len(raw) > 48 * 1024 * 1024:
                    raise ValueError("material source-input export exceeds 48 MiB")
                inputs = json.loads(raw)
                if not isinstance(inputs, dict) or inputs.get("format") != "frankensim-material-source-inputs-v1":
                    raise ValueError("compiler did not return original material source inputs")
                if name in states:
                    chemistry, phase, process, revision = states[name]
                    inputs["materialState"] = {"chemistry": chemistry, "phase": phase,
                                               "process": process, "revision": int(revision)}
                source_inputs[name] = inputs
        else:
            with destination.open("xb") as stream, available[name].open("rb") as source:
                shutil.copyfileobj(source, stream)
    return sorted(required)


def write_lab_experiment(source: Path, output: Path, attachments: list[str], profiles: dict,
                         gas_sources: dict | None, decimate: bool,
                         coating_strain_guard: list[int] | None = None,
                         material_inputs: dict | None = None) -> Path:
    """Export the existing native HTTP packet; material/physics decoding stays in Rust.

    The lab's shared packet reader checks its transport bounds when opening this
    file. Prepared source bytes and all referenced source paths remain intact.
    """
    encoded = lambda data: base64.b64encode(data).decode("ascii")
    material_inputs = material_inputs or {}
    original = {name: (output / name).read_bytes() for name in attachments}
    if len(original) != len(attachments) or not material_inputs.keys() <= original.keys():
        raise ValueError("portable material inputs must bind distinct staged pack paths")
    names = {"input.performance", "output.wav", "output.provenance.json"}
    def admit_path(name):
        if (not isinstance(name, str) or not name or len(name.encode("utf-8")) > 512
                or name.startswith("-") or "\\" in name or ":" in name
                or any(ord(char) <= 32 or ord(char) == 127 for char in name)
                or any(not part or part.startswith(".") for part in name.split("/"))
                or any(name == prior or name.startswith(prior + "/")
                       or prior.startswith(name + "/") for prior in names)):
            raise ValueError("portable source paths must be confined, distinct and free of whitespace")
        names.add(name)
        return name
    for name in original:
        admit_path(name)
    files = {name: data for name, data in original.items() if name not in material_inputs}
    bindings = []
    for index, (target, inputs) in enumerate(material_inputs.items()):
        # Only the canonical compiler discovers dependencies and interprets the
        # manifest. Relative source paths and exact UTF-8 bytes remain unchanged.
        prefix = f"material-sources-{index}"
        while any(prefix == name or prefix.startswith(name + "/")
                  or name.startswith(prefix + "/") for name in names):
            prefix += "-input"
        if not isinstance(inputs, dict):
            raise ValueError("invalid canonical material source-input export")
        source_files = inputs.get("sources")
        if not isinstance(inputs.get("manifest"), str) or not isinstance(source_files, list) or not source_files:
            raise ValueError("incomplete canonical material source-input export")
        for item in source_files:
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError("invalid canonical material source file")
            relative = item.get("path")
            if not isinstance(relative, str) or relative.startswith("/"):
                raise ValueError("invalid canonical material source path")
            files[admit_path(prefix + "/" + relative)] = item["text"].encode("utf-8")
        manifest_name = prefix + "/manifest.tsv"
        while any(manifest_name == name or manifest_name.startswith(name + "/")
                  or name.startswith(manifest_name + "/") for name in names):
            manifest_name = manifest_name.removesuffix(".tsv") + "-input.tsv"
        files[admit_path(manifest_name)] = inputs["manifest"].encode("utf-8")
        bindings.append({"packPath": target, "manifestPath": manifest_name,
                         **({"materialState": inputs["materialState"]} if "materialState" in inputs else {})})
    sizes = [len(data) for data in files.values()] + [len(original[name]) for name in material_inputs]
    source_bytes = source.read_bytes()
    if (len(files) + len(bindings) > 128 or any(not size or size > 8 * 1024 * 1024 for size in sizes)
            or sum(sizes) > 32 * 1024 * 1024 or not source_bytes or len(source_bytes) > 1024 * 1024):
        raise ValueError("portable experiment exceeds the existing source-file or byte limits")
    packet = {"format": "frankensim-native-wind-input-v1", "renderer": "strings",
              "source": encoded(source_bytes), "decimate": decimate,
              "attachments": [{"path": name, "bytes": encoded(data)} for name, data in files.items()]}
    if bindings:
        packet["materialManifests"] = bindings
    if profiles:
        packet["stringProfiles"] = profiles
    if gas_sources is not None:
        packet["gasSources"] = gas_sources
    if coating_strain_guard is not None:
        packet["coatingStrainGuard"] = {"maximumBytes": coating_strain_guard[0],
                                        "maximumWork": coating_strain_guard[1]}
    path = output / "experiment.native.json"
    serialized = json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
    if len(serialized.encode("utf-8")) > 4 * ((33 * 1024 * 1024 + 2) // 3) + 65536:
        raise ValueError("portable experiment exceeds the existing complete request limit")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return path


def loaded_response_arguments(sweep: list[str] | None, forces: list[list[str]],
                              strain: list[int] | None) -> list[str]:
    """Transport native physical inputs without evaluating or normalizing them.

    The native parser and original source own numerical bounds, actual bridge
    existence, force summation, source bands and response units. This preflight
    refuses options that would otherwise be discarded before staging any files.
    """
    if sweep is None:
        if forces or strain is not None:
            raise ValueError("body-response force/strain options require --loaded-response-only")
        return []
    coherent = sweep[3] == "coherent"
    if coherent != bool(forces):
        raise ValueError("select coherent with at least one --body-response-force; unit/all selections take no force records")
    if len(forces) > 64:
        raise ValueError("at most 64 body-response force records are supported")
    if strain is not None and min(strain) <= 0:
        raise ValueError("--body-response-strain needs positive byte and work allowances")
    arguments = list(sweep)
    for force in forces:
        arguments += ["--body-response-force", *force]
    if strain is not None:
        arguments += ["--body-response-strain", *map(str, strain)]
    return arguments


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # argparse otherwise mistakes a signed scientific phasor such as -1e-3
    # for an option. Numerical/source admission still belongs to the native CLI.
    parser._negative_number_matcher = re.compile(r"^-(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")

    parser.add_argument("--renderer", help="path to material_strings; required for rendering or harmonic analysis")
    parser.add_argument("--performance", type=Path, help="path to .material-strings card (or use --instrument with --note)")
    parser.add_argument("--instrument", type=Path, help="unified frankensim.string-instrument-description.v1 file (requires --note)")
    parser.add_argument("--compiled-pack-dir", type=Path, help="directory containing compiled .fsmatpk packs referenced by --instrument")
    parser.add_argument("--out", type=Path, required=True, help="new directory for staged sources, native output and log")
    parser.add_argument("--pack-root", type=Path)
    parser.add_argument("--pack", action="append", default=[], metavar="REFERENCED_PATH=SOURCE_PACK")
    parser.add_argument("--pack-manifest", action="append", default=[], metavar="REFERENCED_PATH=MANIFEST",
                        help="compile this original source manifest into its referenced pack with the existing Rust material compiler")
    parser.add_argument("--pack-compiler", help="path to the existing xtask executable; required with --pack-manifest")
    parser.add_argument("--pack-material-state", action="append", nargs=5, default=[],
                        metavar=("PACK", "CHEMISTRY", "PHASE", "PROCESS", "REVISION"),
                        help="bind an explicit original material-card identity to one --pack-manifest target; omit for the original property/interface/model/species envelope")
    parser.add_argument("--body-profile", type=Path)
    parser.add_argument("--stop-profile", type=Path, help="original finger/fret/bow-surface contact profile")
    parser.add_argument("--contact-thermal", type=Path, help="original finite contact-heat profile; thermal properties come from the same assembly packs")
    parser.add_argument("--shell-table", type=Path)
    parser.add_argument("--assembly-options", type=Path)
    parser.add_argument("--gas-record", help="exact exterior/string gas record after 'gas'; the cavity inherits it only when no cavity_gas is declared")
    parser.add_argument("--cavity-gas-record", help="exact independent interior gas record after 'cavity_gas'; requires a native cavity and the same static pressure as the exterior")
    parser.add_argument("--gas-component", action="append", nargs=3, default=[], metavar=("SPECIES", "NASA9", "TRANSPORT"))
    parser.add_argument("--gas-water")
    parser.add_argument("--gas-phase", choices=("frozen", "liquid-water"))
    parser.add_argument("--full-scale-pa", type=float, help="explicit PCM scale; use the same value for every comparison")
    parser.add_argument("--bow-card", type=Path, help="reuse only this legacy card's canonical bow commands and duration")
    parser.add_argument("--string-index", type=int)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--bow-distance-from-bridge", type=float)
    placement.add_argument("--bow-mean-station", action="store_true",
                           help="fix the bow at its time-averaged position up to lift, preserving speed and load")
    placement.add_argument("--bow-station-motion", type=float, nargs=2, metavar=("MAX_SPEED_M_S", "MAX_ERROR_M"),
                           help="follow the bow card's bridge-relative trajectory on the material string")
    parser.add_argument("--decimate", action="store_true", help="use the native 48 kHz output decimator without changing the mechanical clock")
    parser.add_argument("--bow-trace", action="store_true",
                        help="save per-port slip and contact forces at the mechanical clock in bow-trace.tsv")
    parser.add_argument("--energy-trace", action="store_true",
                        help="save native network energy, work, losses and balance in energy-trace.tsv")
    parser.add_argument("--bridge-force", action="store_true",
                        help="save native connection reactions in bridge-force.tsv on a separate render")
    parser.add_argument("--coating-strain-guard", nargs=2, type=int, metavar=("MAX_BYTES", "MAX_WORK"),
                        help="check all coating films at every native mechanical endpoint with explicit resources, retained in lab experiments")
    parser.add_argument("--loaded-response-only", nargs=4, metavar=("MIN_HZ", "MAX_HZ", "POINTS", "BRIDGE"),
                        help="save loaded-response.tsv through native released harmonic analysis; BRIDGE is an index, all or coherent")
    parser.add_argument("--body-response-force", action="append", nargs=3, default=[],
                        metavar=("BRIDGE", "REAL_N", "IMAG_N"),
                        help="physical peak force phasor for coherent loaded analysis; repeat to add actuators")
    parser.add_argument("--body-response-strain", nargs=2, type=int, metavar=("MAX_BYTES", "MAX_WORK"),
                        help="include native coating-strain bounds in the loaded harmonic response")
    parser.add_argument("--lab-experiment", action="store_true", help="also save experiment.native.json for Open experiment in Instrument Lab")
    parser.add_argument("--prepare-only", action="store_true", help="stage sources and save the lab experiment without rendering audio")
    parser.add_argument("--analysis", type=Path, help="also write standard calibrated listening pairs for build_instruments.py")
    parser.add_argument("--family")
    parser.add_argument("--note")
    parser.add_argument("--variant", default="material", help="analysis slot suffix; keeps original graded notes intact")
    parser.add_argument("--git-sha", help="actual renderer revision, required when exporting to the lab")
    parser.add_argument("--observer", help="actual receiver description, required when exporting to the lab")
    parser.add_argument("--recipe", default=str(Path(__file__).resolve()))
    args = parser.parse_args(argv)
    if args.bow_trace or args.energy_trace or args.bridge_force:
        if args.prepare_only or args.loaded_response_only:
            parser.error("mechanical traces require a native WAV render")
        if args.bridge_force and (args.bow_trace or args.energy_trace or args.contact_thermal):
            parser.error("--bridge-force requires a separate render without other traces or contact heat")
        if args.energy_trace and args.contact_thermal:
            parser.error("--energy-trace cannot be combined with --contact-thermal")
    instrument_plan = None
    if args.instrument is None and args.performance is None:
        parser.error("supply --performance or --instrument with --note")
    if args.instrument is not None:
        if not args.note:
            parser.error("--instrument requires --note")
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        from string_instrument_description import StringInstrumentDescription
        try:
            desc = StringInstrumentDescription.load(args.instrument)
            resolved_inst = args.instrument.resolve()
            repo_root = HERE.parents[2]
            for parent in resolved_inst.parents:
                if (parent / "Cargo.toml").is_file() and (parent / "data").is_dir():
                    repo_root = parent
                    break
            instrument_plan = desc.resolve_note_plan(
                args.note, repo_root, compiled_pack_dir=args.compiled_pack_dir
            )
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        if instrument_plan.performance_text is not None:
            if args.performance is not None:
                parser.error(f"{instrument_plan.mode} --instrument cannot be combined with --performance")
            if args.bow_card or args.string_index is not None or args.bow_distance_from_bridge is not None:
                parser.error("a complete note performance cannot be combined with bow or string overrides")
        if not args.family:
            args.family = instrument_plan.family
        if args.pack_root is None and instrument_plan.pack_root is not None:
            args.pack_root = instrument_plan.pack_root
        if not args.shell_table and not args.body_profile and instrument_plan.shell_table is not None:
            args.shell_table = instrument_plan.shell_table
        if not args.assembly_options and not args.body_profile and instrument_plan.assembly_options is not None:
            args.assembly_options = instrument_plan.assembly_options
        if not args.observer and instrument_plan.observer:
            args.observer = instrument_plan.observer
        if args.stop_profile is None and instrument_plan.stop_profile is not None:
            args.stop_profile = instrument_plan.stop_profile
        if args.recipe == str(Path(__file__).resolve()) and instrument_plan.recipe:
            args.recipe = instrument_plan.recipe
        explicit_packs = {b.partition("=")[0] for b in (*args.pack, *args.pack_manifest)}
        for binding in instrument_plan.packs:
            if binding.partition("=")[0] not in explicit_packs:
                args.pack.append(binding)
    if bool(args.pack_manifest) != bool(args.pack_compiler):
        parser.error("--pack-manifest and --pack-compiler must be supplied together")
    try:
        material_state_bindings(args.pack_material_state, args.pack_manifest)
    except ValueError as error:
        parser.error(str(error))
    compiler = shutil.which(args.pack_compiler) if args.pack_compiler else None
    if args.pack_compiler and compiler is None:
        parser.error("--pack-compiler must name an available xtask executable")
    compiler = str(Path(compiler).resolve()) if compiler else None
    try:
        response_arguments = loaded_response_arguments(
            args.loaded_response_only, args.body_response_force, args.body_response_strain)
    except ValueError as error:
        parser.error(str(error))
    if response_arguments:
        if args.prepare_only or args.lab_experiment or args.analysis:
            parser.error("--loaded-response-only produces a native response, not an audio/lab-experiment export")
        if args.decimate or args.contact_thermal or args.stop_profile or args.coating_strain_guard:
            parser.error("loaded harmonic analysis cannot select playback decimation, nonlinear stops, contact heat or the transient coating guard")
        if not (args.body_profile or args.shell_table):
            parser.error("--loaded-response-only requires a shell body profile or shell table")
    renderer = shutil.which(args.renderer) if args.renderer else None
    if (args.renderer and renderer is None) or (renderer is None and not args.prepare_only):
        parser.error("--renderer must name an available material_strings executable")
    renderer = str(Path(renderer).resolve()) if renderer else None
    export_experiment = args.lab_experiment or args.prepare_only
    if args.coating_strain_guard:
        if min(args.coating_strain_guard) <= 0:
            parser.error("--coating-strain-guard needs positive byte and work allowances")
        if export_experiment and max(args.coating_strain_guard) > 9_007_199_254_740_991:
            parser.error("portable coating strain budgets must be safe integers no larger than 9007199254740991")
        if not (args.body_profile or args.shell_table):
            parser.error("--coating-strain-guard requires a shell body profile or shell table")
    if args.prepare_only and args.analysis:
        parser.error("--prepare-only cannot export listening analysis without an audio render")
    if export_experiment and (args.gas_component or args.gas_water or args.gas_phase):
        if not (args.gas_component and args.gas_water and args.gas_phase):
            parser.error("a lab experiment with gas sources needs --gas-component, --gas-water and --gas-phase")
    if bool(args.shell_table) != bool(args.assembly_options) or (args.shell_table and args.body_profile):
        parser.error("supply --body-profile or both --shell-table and --assembly-options")
    from_card = args.bow_station_motion is not None or args.bow_mean_station
    if from_card and not args.bow_card:
        parser.error("bow position from a stroke requires --bow-card")
    if args.bow_card and (args.string_index is None or
                          (args.bow_distance_from_bridge is None and not from_card)):
        parser.error("--bow-card requires --string-index and --bow-distance-from-bridge, --bow-mean-station or --bow-station-motion")
    if args.analysis and not all((args.family, args.note, args.git_sha, args.observer)):
        parser.error("--analysis requires --family, --note, --git-sha and --observer")
    for label in (args.family, args.note, args.variant):
        if label and (Path(label).name != label or label in (".", "..")):
            parser.error("family, note and variant must be single path components")
    if instrument_plan is not None:
        if instrument_plan.performance_text is not None:
            text = instrument_plan.performance_text
        else:
            perf_path = args.performance if args.performance is not None else instrument_plan.performance_path
            if perf_path is None:
                parser.error("--instrument bowed mode requires `instrument.performance` or --performance")
            text = perf_path.read_text()
            str_idx = args.string_index if args.string_index is not None else instrument_plan.string_index
            bow_dist = (
                args.bow_distance_from_bridge
                if args.bow_distance_from_bridge is not None
                else instrument_plan.bow_distance_from_bridge
            )
            if args.bow_card:
                bow_text = args.bow_card.read_text()
            elif instrument_plan.bow_card_text is not None:
                bow_text = instrument_plan.bow_card_text
            else:
                parser.error("--instrument bowed mode produced no bow card and no --bow-card was supplied")
            text = bow_schedule(text, bow_text, str_idx, None if from_card else bow_dist,
                                motion_limits=args.bow_station_motion, mean_station=args.bow_mean_station)
    else:
        text = args.performance.read_text()
        if args.bow_card:
            text = bow_schedule(text, args.bow_card.read_text(), args.string_index, args.bow_distance_from_bridge,
                                motion_limits=args.bow_station_motion, mean_station=args.bow_mean_station)
    try:
        text = gas_records(text, args.gas_record, args.cavity_gas_record)
    except ValueError as error:
        parser.error(str(error))
    header, schedule = text.split("\nschedule\n", 1)
    lines = header.splitlines()
    if args.full_scale_pa is not None:
        if not math.isfinite(args.full_scale_pa) or args.full_scale_pa <= 0:
            parser.error("--full-scale-pa must be finite positive pascals")
        i, audio = row(lines, "audio")
        audio[3] = repr(args.full_scale_pa)
        lines[i] = " ".join(audio)
    text = "\n".join(lines) + "\nschedule\n" + schedule
    thermal_profile = args.contact_thermal.read_bytes() if args.contact_thermal else None
    stop_profile = args.stop_profile.read_bytes() if args.stop_profile else None
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile_bytes = args.body_profile.read_bytes() if args.body_profile else b""
    profile = profile_bytes.decode("utf-8")
    assembly = ""
    profiles = {}
    attachments = []
    if args.shell_table:
        table_bytes = args.shell_table.read_bytes()
        options_bytes = args.assembly_options.read_bytes()
        (output / "shell-table.tsv").write_bytes(table_bytes)
        (output / "shell-options.assembly").write_bytes(options_bytes)
        assembly = options_bytes.decode("utf-8")
        profiles.update(shellTablePath="shell-table.tsv", shellOptionsPath="shell-options.assembly")
        attachments.extend(("shell-table.tsv", "shell-options.assembly"))
    if profile:
        (output / "body.profile").write_bytes(profile_bytes)
        profiles["bodyPath"] = "body.profile"
        attachments.append("body.profile")
    if stop_profile is not None:
        (output / "stops.profile").write_bytes(stop_profile)
        profiles["stopPath"] = "stops.profile"
        attachments.append("stops.profile")
    if thermal_profile is not None:
        (output / "contact-thermal.profile").write_bytes(thermal_profile)
        profiles["contactThermalPath"] = "contact-thermal.profile"
        attachments.append("contact-thermal.profile")
    # Thermal cells refer to the SAME assembly packs. Do not introduce an
    # independent thermal pack loader or bypass the native card-identity check.
    material_inputs = {} if export_experiment else None
    pack_root_dir = args.pack_root or (args.performance.parent if args.performance else args.instrument.parent)
    attachments += stage_packs([text, profile, assembly, (stop_profile or b"").decode("utf-8")],
                              pack_root_dir, args.pack, output,
                              args.pack_manifest, compiler, args.pack_material_state, material_inputs)
    source = output / "performance.material-strings"
    source.write_text(text)
    gas_components = []
    for index, paths in enumerate(args.gas_component):
        component = {}
        for key, filename, path in zip(("speciesPath", "nasa9Path", "transportPath"),
                                       ("species.pack", "nasa9.pack", "transport.pack"), paths):
            name = f"gas/{index}/{filename}"
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream, Path(path).expanduser().open("rb") as original:
                shutil.copyfileobj(original, stream)
            component[key] = name
            attachments.append(name)
        gas_components.append(component)
    if export_experiment:
        gas_sources = {"components": gas_components, "waterSpecies": None if args.gas_water == "none" else args.gas_water,
                       "phase": args.gas_phase} if gas_components else None
        packet = write_lab_experiment(source, output, attachments, profiles, gas_sources, args.decimate,
                                      args.coating_strain_guard, material_inputs)
        print(packet)
    if args.prepare_only:
        return 0
    wav = output / "render.wav"
    response = output / "loaded-response.tsv"
    command = [renderer, str(source)]
    if response_arguments:
        command += ["--loaded-body-response-only", str(response), *response_arguments]
    else:
        command.append(str(wav))
    if profile:
        command += ["--body-profile", str(output / "body.profile")]
    if args.shell_table:
        command += ["--shell-table", str(output / "shell-table.tsv"),
                    "--assembly-options", str(output / "shell-options.assembly")]
    if stop_profile is not None:
        command += ["--stop-profile", str(output / "stops.profile")]
    if thermal_profile is not None:
        command += ["--contact-thermal", str(output / "contact-thermal.profile")]
    if args.decimate:
        command += ["--decimate"]
    for name in ("bow-trace", "energy-trace", "bridge-force"):
        if getattr(args, name.replace("-", "_")):
            command += ["--" + name, str(output / (name + ".tsv"))]
    if args.coating_strain_guard:
        command += ["--coating-strain-guard", *map(str, args.coating_strain_guard)]
    for component in gas_components:
        command += ["--gas-component", *(str(output / name) for name in component.values())]
    for key in ("water", "phase"):
        if value := getattr(args, "gas_" + key):
            command += ["--gas-" + key, value]
    log_name = "loaded-response.log" if response_arguments else "render.log"
    with (output / log_name).open("x") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not response_arguments:
        with (output / log_name).open() as log:
            for line in log:
                match = re.search(r"\bclips=(\d+)\b", line)
                if match and int(match[1]):
                    raise ValueError(f"{wav}: {match[1]} clipped samples. Increase --full-scale-pa "
                                     "for all comparisons and rerun in fresh directories.")
    print(response if response_arguments else wav)
    if args.analysis:
        lines = text.split("\nschedule\n", 1)[0].splitlines()
        _, audio = row(lines, "audio")
        gas = " ".join(row(lines, "gas")[1][1:])
        cavity = [line for line in lines if line.split()[:1] == ["cavity_gas"]]
        atmosphere = "; gas " + gas + ("; " + cavity[0] if cavity else "; cavity_gas inherited")
        subprocess.run([sys.executable, str(HERE / "instrgrade" / "decompose.py"), "listen",
                        "--render", str(wav), "--family", args.family, "--note", args.note,
                        "--slot", args.note + "-" + args.variant, "--git-sha", args.git_sha,
                        "--observer", args.observer + atmosphere, "--recipe", args.recipe,
                        "--reason", "This material/atmosphere configuration has no co-characterized reference recording; this is an ungraded physics render.",
                        "--full-scale-pa", audio[3], "--out", str(args.analysis)], check=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from None
