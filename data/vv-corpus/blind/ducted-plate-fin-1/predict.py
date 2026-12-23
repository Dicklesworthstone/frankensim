"""The fourteen predictions with their intervals, by the rule in ASSUMPTIONS.md. Reads the solver's results and the
textbook model; never the measured values.

usage: predict.py <solves.jsonl> <output csv>      a missing solve is named and nothing is written
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from case import ASSUMED, RE  # noqa: E402
from model import rise  # noqa: E402

T_IN = ASSUMED["t_in"]
RHO_IN = ASSUMED["pressure"] / (287.05 * T_IN)
rows = {}
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        if row["exit"] == 0:
            rows[row["point"], row["case"]] = row
# Per direction at P4: the grid with halved cells; if it did not finish, the first of the other grids that did, with its
# number of cells and the base grid's (amendment in ASSUMPTIONS.md).
MESH = {
    "along": ("m1_sx2_rise_guess17", [("m1_cx1_rise_guess17", 28, 56)]),
    "across": ("m1_sy2_rise_guess17", [("m1_ny7_nf3_rise_guess17", 7, 5), ("m1_ny3_nf1_rise_guess17", 3, 5)]),
    "height": ("m1_sz2_rise_guess17", [("m1_cz1_rise_guess17", 12, 20)]),
}
TIPS = "m1_tip_gap0.0005"
needed = [(p, "m1") for p in RE] + [(p, TIPS) for p in ("P1", "P4")]
missing = [n for n in needed if n not in rows]
missing += [axis for axis, (half, others) in MESH.items()
            if ("P4", half) not in rows and all(("P4", case) not in rows for case, _, _ in others)]
if missing:
    sys.exit(f"missing solves: {missing}")


def pressure(row):
    """The solver's drop, the step from and to the duct, and the acceleration of the warming air."""
    u_in = row["u_m_s"] * T_IN / (T_IN + row["rise_k"] / 2)
    return row["channel_pa"] + row["duct_pa"] + RHO_IN * u_in**2 * row["air_rise_k"] / T_IN


def halving(axis, value):
    """The share by which halving the cells in one direction changes a value at P4."""
    half, others = MESH[axis]
    base = value(rows["P4", "m1"])
    if ("P4", half) in rows:
        return value(rows["P4", half]) / base - 1
    case, n, n_base = next(o for o in others if ("P4", o[0]) in rows)
    c = (base - value(rows["P4", case])) / (n_base**-2 - n**-2)
    return -0.75 * c / n_base**2 / base


def between(re, low, high):
    """A straight line in the Reynolds number from P1 to P7."""
    s = (re - RE["P1"]) / (RE["P7"] - RE["P1"])
    return low + (high - low) * s


def tips(point, value):
    """The change that 0.5 mm of air over the tips makes, as a share: the straight line through P1 and P4, on to P7
    (second amendment in ASSUMPTIONS.md)."""
    (a, x), (b, y) = [(RE[p], value(rows[p, TIPS]) / value(rows[p, "m1"]) - 1) for p in ("P1", "P4")]
    return x + (y - x) * (RE[point] - a) / (b - a)


def root(parts):
    return math.sqrt(sum(p * p for p in parts))


lines = ["specimen_id,qoi_name,unit,predicted_nominal,interval_lo,interval_hi"]
for point, re in RE.items():
    row = rows[point, "m1"]
    for name, unit, value in (("average_heat_transfer_coefficient", "W/(m2 K)", lambda r: r["h"]), ("pressure_drop", "Pa", pressure)):
        mesh = [halving(axis, value) for axis in MESH]
        nominal = value(row) * math.prod(1 + m for m in mesh)
        tip = tips(point, value)
        if name == "pressure_drop":
            both = [between(re, 0.032, 0.036), 0.033, 0.035, 0.5 * row["duct_pa"] / nominal, 2.0 / nominal, *mesh]
            down = [min(tip, 0.0)]
            up = [max(tip, 0.0), 0.055, 0.02, between(re, 0.05, 0.15)]
        else:
            both = [0.027, between(re, 0.015, 0.011), 0.010, 0.020, 0.54 / row["rise_k"], 0.33 / row["rise_k"], 0.007, *mesh]
            down = [0.025, min(tip, 0.0)]
            film = rise(point, enhance=1 + between(re, 0.10, 0.38))["h"] / rise(point)["h"] - 1
            up = [max(tip, 0.0), film]
        lo, hi = nominal * (1 - root(both + down)), nominal * (1 + root(both + up))
        lines.append(f"{point},{name},{unit},{nominal:.4f},{lo:.4f},{hi:.4f}")
        print(f"{point} {name[:8]} {nominal:8.2f}  [{lo:7.2f}, {hi:7.2f}]  mesh {[round(100 * m, 2) for m in mesh]} %  tips {100 * tip:.2f} %")
with open(sys.argv[2], "x", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
