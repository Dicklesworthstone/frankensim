#!/usr/bin/env python3
"""Write the drums page's geometry from the descriptions the solver reads.

usage: drums_geometry.py apps/instrument-lab/src/drums/geometry.json     (from the repository root)

Radii, depths, thicknesses, cymbal profiles and the places of the pieces, the players and the listeners are
copied, never retyped.
"""
import json
import sys
from pathlib import Path

DATA = Path("data/instruments/descriptions")
rows = {}
for line in (DATA / "kit/salamander-kit.preset.tsv").read_text().splitlines():
    cells = line.split("\t")
    if cells[0] in ("drum", "cymbal", "wires"):
        rows[cells[0], cells[1]] = cells[2].split(",")

drums = {}
for piece, name in {"snare": "snare 14x6", "kick": "kick 18x18", "tom-12": "rack tom 12x7",
                    "tom-14": "floor tom 14x14"}.items():
    row = rows["drum", name]
    drums[piece] = {"name": name, "radius": float(row[0]), "depth": float(row[1])}
wires = rows["wires", "card"]
drums["snare"]["wires"] = {"strands": int(wires[0]), "spacing": float(wires[1]), "length": float(wires[2])}

cymbals = {}
for piece, name in {"splash": "splash 8", "crash": "card_crash", "ride": "card_ride",
                    "hat-top": "card_hihat_top", "hat-bottom": "card_hihat_bottom"}.items():
    row = rows["cymbal", name]
    keys = ("radius", "bow", "bell", "bellRadius", "bowRise", "bellRise")
    cymbals[piece] = dict(zip(keys, map(float, row)), alloy=row[-1])

vessels = {}
for path in sorted((DATA / "drums").glob("*.tsv")):
    card = {}
    for line in path.read_text().splitlines():
        cells = line.split("\t")
        if len(cells) > 1 and not line.startswith("#"):
            card[cells[0]] = cells[1]
    if "vessel.radius" not in card:
        continue  # the session kit's settings, not a vessel
    vessels[path.stem] = {"radius": float(card["vessel.radius"]), "depth": float(card["vessel.depth"]),
                          "open": card["vessel.far_end"] == "open", "tension": float(card["film.tension"]),
                          # The inside of the wall, [depth, radius] from the film down.
                          "wall": [[float(x) for x in station.split(":")] for station in card["vessel.wall"].split(",")]}

point = lambda cell: [float(c) for c in cell.split(",")]
stage = [line.split("\t") for line in (DATA / "drums/stage/places.tsv").read_text().splitlines()]
places = {c[1]: point(c[2]) + point(c[3]) for c in stage if c[0] == "place"}
players = {c[1]: point(c[2]) for c in stage if c[0] == "player"}

Path(sys.argv[1]).write_text(json.dumps({"places": places, "players": players, "drums": drums, "cymbals": cymbals, "vessels": vessels}, indent=1) + "\n")
