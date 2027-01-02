"""Author the valve-column and drawing descriptions from a single bore.

python3 tools/trombone-reduce.py NEW_DIRECTORY [--nodes 420]
Then run tools/mouth_field.py NEW_DIRECTORY/brass.txt NEW_DIRECTORY/beam.json.
Only this offline reduction uses Python. See marcello-sonata.md for sources.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from revolved import modes, shell
from wind_phrase import open_tract

DATA = Path(__file__).resolve().parents[3] / "data"
SOURCE = DATA / "instruments/descriptions/trombone"
PI = np.pi


def metal_card(pack):
    values = {}
    for line in (DATA / "matdb/seed-v1" / pack / "properties.tsv").read_text().splitlines():
        if line.startswith("scalar\t"):
            _, _, _, what, value, unit, _ = line.split("\t")
            values[what] = float(value) * {"MPa": 1e6, "GPa": 1e9}.get(unit, 1)
    return values["young_modulus"], values.get("poisson_ratio", values.get("poisson_ratio_derived")), values["density"]


def stations(path):
    """Braden, App B. Retain jumps, with both radii at a single station."""
    points, x = [], 0.
    for line in path.read_text().splitlines():
        kind, *words = line.split("#")[0].split() or [""]
        if kind not in ("cone", "cylinder", "bessel"):
            continue
        a, *rest = map(float, words)
        b, length = (a, *rest) if kind == "cylinder" else rest[:2]
        if not points or a != points[-1][1]:
            points.append((x, a))
        if kind == "bessel":
            power, count = rest[2:]
            pole = length / (1 - (a / b)**(1 / power))
            for i in range(1, int(count)):
                d = i * length / count
                points.append((x + d, a * (1 - d / pole)**-power))
        x += length
        points.append((x, b))
    return np.asarray(points)


def dimensions(points, w):
    x, r = points.T
    main = np.argmax(np.diff(x))
    start, end = x[main:main + 2]
    neck = x[np.searchsorted(x, end, side="right")]  # both sides of the bore step
    # Two straight rails and one semicircle. The rear bow ends one
    # diameter to the side and the flare returns parallel to the rails.
    bow = .5 * (end + w["joint"] - PI * w["bowRadius"])
    turn = w["joint"] - (neck - end)
    stem = x[-1] - neck - PI * w["tuningRadius"]
    if not (turn < 0 < turn + stem < bow and stem > max(w["bracesFromRim"])):
        raise ValueError("Bore does not close on the tuning bow and braces")
    if w["grip"] + w["travel"] > bow:
        raise ValueError("Slide leaves its bearings")
    return dict(railEnd=bow, turn=turn, rim=turn + stem, stem=stem, radius=r[main],
                stretch=[start + .015, end - .015], length=x[-1])


def moving_mass(w, shape, fittings, rho):
    def ring(radius, gauge):
        return PI * (radius**2 - (radius - gauge)**2)

    run = 2 * (shape["railEnd"] - w["grip"]) + PI * w["bowRadius"]
    long = run * ring(w["outerRadius"], w["outerGauge"])
    short = 2 * (w["bowRadius"] - w["outerRadius"]) * ring(w["braceRadius"], w["braceGauge"])
    return rho * (long + short + fittings)


def walls(card, shape, stations, metal, nodes):
    """Pressure work of the flare from the rear bow to the wire."""
    w, solver = card["wrap_m"], card["solver"]
    young, nu, rho = metal
    gauge, wire = w["bellGauge"], w["rimWire"]
    end = shape["length"]
    x = end - shape["stem"] * np.linspace(1, 0, nodes)**1.6
    r = np.interp(x, *stations.T) + gauge / 2
    k, m, sweep = shell(x, r, gauge, young, nu, rho, bead=wire)
    # Axial support by a curved tube and fixed-guided rods between it and
    # the return. The small radial and rotation constraints are at the bow.
    radius = w["tuningRadius"]
    bow = young * PI * r[0]**3 * gauge / (radius**3 * PI / 2)
    supports = [(0, bow), (1, 1e9), (2, 1e3)]
    for d in w["bracesFromRim"]:
        i = np.argmin(abs(x - (end - d)))
        span = 2 * radius - r[i] - .00725
        supports.append((3 * i, 3 * young * PI * w["braceRod"]**4 / span**3))
    f, v = modes(k, m, solver["modalCutoff_Hz"], springs=supports)
    if not len(f) or np.any(f <= 0):
        raise ValueError("No supported modes")
    mount = sum(c * v[i]**2 for i, c in supports) / (2 * PI * f)**2
    loss = card["loss"]["mount"] * mount + card["loss"]["metal"] * (1 - mount)
    # Use the same coordinate (m at the largest motion) in the port and
    # in the deformed surface. Sign is fixed by the axial motion of the rim.
    amplitude = np.max(np.abs(v.reshape(nodes, 3, -1)[:, :2]), axis=(0, 1))
    amplitude *= np.where(v[-3] < 0, -1, 1)
    unit = v / amplitude
    bands = solver["bands"]
    areas = np.zeros((bands, len(f)))
    index = np.floor(.5 * (x[1:] + x[:-1]) / end * bands).astype(int)
    np.add.at(areas, index, sweep @ unit)
    stride = np.unique(np.r_[np.arange(0, nodes, 4), nodes - 1])
    parts, records = [], []
    for j, hz in enumerate(f):
        mass = amplitude[j]**-2
        records.append("wall " + " ".join(f"{x:.10g}" for x in [hz, loss[j], mass, *areas[:, j]]))
        parts.append(dict(hz=hz, loss=loss[j], mass=mass,
                          axial=unit[::3, j][stride].round(7).tolist(),
                          radial=unit[1::3, j][stride].round(7).tolist()))
    return records, dict(points=(end - x[stride]).tolist(), modes=parts,
                         mass=float(m[::3, ::3].sum()))


def write(path, data):
    with path.open("x") as file:
        file.write(data + "\n")


def reduce(out, nodes):
    card = json.loads((SOURCE / "recital.json").read_text())
    points = stations(SOURCE / card["bore"])
    w, g, lips = card["wrap_m"], card["grip"], card["lips"]
    shape = dimensions(points, w)
    films = {}
    engine = card["solver"]
    draw = card["inspiration"]
    # Delta p = K rho / 2 (Q/A)^2. The restriction takes A/sqrt(K).
    passage = open_tract(glottis=draw["glottis_m2"],
                         contraction=draw["entryCoefficient"]**-.5)
    intake = "intake " + " ".join(map(str, (engine["intakeSeed"], *passage)))
    for name, pack in card["materials"].items():
        metal = metal_card(pack)
        load = moving_mass(w, shape, card["fittings_m3"], metal[2])
        rows, film = walls(card, shape, points, metal, nodes)
        films[name] = dict(load=load, **film)
        print(f"{name}: moving {load:.4f} kg, shell {film['mass']:.4f} kg, Hz",
              " ".join(f"{m['hz']:.1f}" for m in film["modes"]))
        text = [f"{key} {engine[key]}" for key in ("substeps", "headroom", "turbulence")]
        text += card["body"] + ["duct horn breath boreEnd"]
        text += [f"at {x:.10g} {r:.10g}" for x, r in points]
        for row, values in (
                ("flaps", [lips["width_m"], lips["thickness_m"], *lips["hinge_m"], lips["qOpen"],
                           lips["qClosed"], lips["contact"], PI * points[0, 1]**2, lips["sag_m"], lips["power"]]),
                ("slide", [*shape["stretch"], 2, w["travel"], load, card["loss"]["slide_Ns_m"]]),
                ("grip", [*g["wrist_m"], g["projection"], g["angle_rad"], g["mass_kg"],
                          *g["rates_rad_s"], g["strength_N"], g["response_s"]]),
                ("pinch", [g["clearance_m"], g["squeeze_N"], *np.ravel(g["reach_m"])])):
            text.append(row + " " + " ".join(map(str, values)))
        write(out / f"{name}.txt", "\n".join(text + ["chain horn", "outside room", *rows, intake]))
    write(out / "horn.json", json.dumps(dict(wrap=w, grip=g, lips=lips, geometry=shape,
                                             stations=points.tolist(), metals=films), separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--nodes", type=int, default=420)
    args = p.parse_args()
    args.directory.mkdir(parents=True)
    reduce(args.directory, args.nodes)
