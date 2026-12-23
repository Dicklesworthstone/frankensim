"""Blind case 1: `cooling-cht` scenes for one half fin pitch, and what they predict.

Everything here comes from blind_case_1/open/specification.md and the assumptions below. The measured values were not
read: they are in blind_case_1/withheld, which this file does not touch.

usage: case.py <program> <folder> <mesh 1|2|3> <point ids, comma separated> [name=value ...]
"""
import json
import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

# --- the specification -------------------------------------------------------------------------------------------
RE = {"P1": 1037.0, "P2": 1200.0, "P3": 1350.0, "P4": 1500.0, "P5": 1650.0, "P6": 1800.0, "P7": 1934.0}
Q_INPUT = 100.0
FINS, CHANNELS = 20, 19
T_FIN, W_CH, H, L, T_BASE = 0.96e-3, 2.18e-3, 22.86e-3, 0.203, 2.54e-3
D_H = 2 * H * W_CH / (H + W_CH)
AREA = CHANNELS * 2 * H * L
SENSORS = (0.12, 0.31, 0.49, 0.68, 0.87)
DUCT_AREA = 0.073 * 0.043

# --- assumed, because the source does not say; each has a range that is run ----------------------------------------
ASSUMED = {
    "t_in": 296.15,       # inlet air [K]
    "k_al": 209.0,        # 6063-T5 [W/(m K)], handbook value
    "loss": 0.0675,       # mean share of the heater's power that does not reach the air (source: 4.2 to 9.3 %)
    "re_factor": 1.0,     # stated flow uncertainty
    "pressure": 101325.0,
    "tip_gap": 0.0,       # clear height between fin tips and the insulation above them [m]
}


def mu(t):
    return 1.716e-5 * (t / 273.15) ** 1.5 * (273.15 + 110.4) / (t + 110.4)


def k_air(t):
    return 0.0241 * (t / 273.15) ** 1.5 * (273.15 + 194.0) / (t + 194.0)


def zones(parts, split):
    """[(length, cells)] -> the scene's zones, every cell cut into `split`."""
    out, at = [], 0.0
    for length, cells in parts:
        at += length
        out.append({"to_m": round(at, 9), "voxel_m": length / (cells * split)})
    return out


def scene(point, split, a, rise_k):
    t_film = a["t_in"] + rise_k / 2
    rho_in = a["pressure"] / (287.05 * a["t_in"])
    rho_film = a["pressure"] / (287.05 * t_film)
    u = RE[point] * a["re_factor"] * mu(t_film) / (rho_film * D_H)  # the source's channel velocity
    flow = u * W_CH * H * CHANNELS
    before, after = 0.010, 0.014
    gap = a["tip_gap"]
    top = T_BASE + H + gap
    half = (W_CH + T_FIN) / 2
    x = [(0.008, 4), (0.002, 2), (0.004, 4), (0.012, 6), (0.187, 34), (0.002, 2), (0.012, 4)]
    y = [(W_CH / 2, int(a.get("ny", 5))), (T_FIN / 2, int(a.get("nf", 2)))]
    z = [(T_BASE, 1), (0.002, 5), (H - 0.004, 10), (0.002, 5)] + ([(gap, 2)] if gap else [])
    if a.get("cx"):  # half as many cells along the flow
        x = [(length, cells // 2) for length, cells in x]
    if a.get("cz"):  # 3 cells where the base grid has 5, over the fin's height
        z = [(length, max(1, round(cells * 0.6))) for length, cells in z]
    base = {"material": "aluminium", "min_m": [before, 0, 0], "max_m": [before + L, half, T_BASE]}
    fin = {"material": "aluminium", "min_m": [before, W_CH / 2, T_BASE], "max_m": [before + L, half, T_BASE + H]}
    floor = [
        {"material": "insulation", "min_m": [0, 0, 0], "max_m": [before, half, T_BASE]},
        {"material": "insulation", "min_m": [before + L, 0, 0], "max_m": [before + L + after, half, T_BASE]},
    ]
    loss = a["loss_here"]
    return {
        "schema": "frankensim.cooling-cht.v1",
        "grid": {"x": zones(x, split * int(a.get("sx", 1))), "y": zones(y, split * int(a.get("sy", 1))),
                 "z": zones(z, split * int(a.get("sz", 1)))},
        "fluid": {
            "density_kg_m3": rho_in, "specific_heat_j_kg_k": 1007.0,
            "conductivity_w_m_k": k_air(t_film), "kinematic_viscosity_m2_s": mu(t_film) / rho_in,
        },
        "materials": [
            {"name": "aluminium", "conductivity_w_m_k": a["k_al"]},
            {"name": "insulation", "conductivity_w_m_k": 0.04},
        ],
        "solids": floor + [base, fin],
        "sources": [{
            "name": "heater", "power_w": Q_INPUT * (1 - loss) / (2 * CHANNELS),
            "min_m": [before, 0, 0], "max_m": [before + L, half, T_BASE],
        }],
        "faces": {
            "x-": {"type": "inlet", "velocity_m_s": [flow / (2 * CHANNELS) / (half * (H + gap)), 0, 0],
                   "temperature_k": a["t_in"]},
            "x+": {"type": "opening", "ambient_k": a["t_in"]},
            "y-": {"type": "symmetry"}, "y+": {"type": "symmetry"},
        },
        "probes": [{"name": f"tc{i}", "at_m": [before + s * L, 1e-5, T_BASE * 0.99]} for i, s in enumerate(SENSORS)],
        "output": {"vtk": "fields.vtr"},
        "solver": {"tolerance": 1e-6, "max_iterations": 4000},
        "limits": {"wall_seconds": a["wall"]},
    }, {"u": u, "flow": flow, "rho_in": rho_in, "top": top, "t_film": t_film}


def numbers(node):
    return [float(v) for v in node.text.split()]


def inlet_pressure(path):
    """Mean static pressure over the open part of the first cell layer, extrapolated to nothing: gauge [Pa]."""
    root = ET.parse(path).getroot()
    piece = root.find(".//Piece")
    axes = [numbers(n) for n in piece.find("Coordinates")]
    cells = {n.get("Name"): n for n in piece.find("CellData")}
    p = numbers(next(v for k, v in cells.items() if "pressure" in k.lower()))
    material = numbers(next(v for k, v in cells.items() if "material" in k.lower() or "solid" in k.lower()))
    nx, ny, nz = (len(a) - 1 for a in axes)
    total = area = 0.0
    for k in range(nz):
        for j in range(ny):
            at = nx * (j + ny * k)
            if material[at] == material[nx * (ny - 1 + ny * (nz - 1))]:  # the top corner cell of the layer is air
                da = (axes[1][j + 1] - axes[1][j]) * (axes[2][k + 1] - axes[2][k])
                total += p[at] * da
                area += da
    return total / area


def solve(program, folder, point, split, a):
    rise = a.get("rise_guess", 20.0 * (1037.0 / RE[point]) ** 0.8)
    for turn in range(2):
        a["loss_here"] = a["loss"] * a.get("loss_shape", 1.0)
        data, info = scene(point, split, a, rise)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "scene.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        begun = time.time()
        run = subprocess.run(["nice", "-n", "10", program, "--json", "cooling-cht", path], capture_output=True, text=True)
        took = time.time() - begun
        with open(os.path.join(folder, "result.json"), "w", encoding="utf-8") as f:
            f.write(run.stdout + run.stderr)
        if run.returncode:
            return {"point": point, "exit": run.returncode, "why": (run.stdout + run.stderr)[:600], "took_s": took}
        result = json.loads(run.stdout)
        temperature = [p["temperature_k"] for p in result["probes"]]
        new = sum(temperature) / len(temperature) - a["t_in"]
        done = abs(new - rise) < 2.0
        rise = new
        if done:
            break
    # The solver's density is constant; the air's falls along the channel, which raises its speed and the drop.
    warm = Q_INPUT * (1 - a["loss_here"]) / (info["rho_in"] * info["flow"] * 1007.0)
    channel_pa = inlet_pressure(os.path.join(folder, "fields.vtr")) * (1 + warm / 2 / a["t_in"])
    # From the duct into the heatsink's envelope and out again: Bernoulli, a contraction loss, Borda-Carnot recovery.
    u_env = info["flow"] / ((FINS * T_FIN + CHANNELS * W_CH) * H)
    u_duct = info["flow"] / DUCT_AREA
    rho = info["rho_in"]
    duct_pa = (0.5 * rho * (u_env**2 - u_duct**2) + 0.5 * rho * u_env**2 * 0.42 * (1 - u_duct / u_env)
               - rho * u_duct * (u_env - u_duct))
    return {
        "point": point, "exit": 0, "took_s": round(took, 1), "rise_k": rise, "probes_k": temperature,
        "h": Q_INPUT / (AREA * rise), "channel_pa": channel_pa, "duct_pa": duct_pa, "u_m_s": info["u"],
        "air_rise_k": warm, "status": result.get("status"),
    }


if __name__ == "__main__":
    program, folder, split = sys.argv[1], sys.argv[2], int(sys.argv[3])
    given = dict(v.split("=") for v in sys.argv[5:])
    name = "_".join([f"m{split}"] + [f"{k}{v}" for k, v in given.items() if k != "wall"])
    a0 = {**ASSUMED, "wall": 3000.0, **{k: float(v) for k, v in given.items()}}
    for point in sys.argv[4].split(","):
        row = solve(program, os.path.join(folder, f"{point}_{name}"), point, split, dict(a0))
        row["case"] = name
        with open(os.path.join(folder, "rows.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row)[:700], flush=True)
