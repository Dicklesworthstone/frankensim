"""Input impedance of a described run of ducts with bypasses that opens into free air, by transfer matrices in SI units.

    duct_answer.py DESCRIPTION.txt OUT.json

reads the description that also builds the solver (crates/fs-valve-column-live) and writes the size of the pressure per unit flow
at the entrance, in MPa s/m3, for every setting of the diverters: "0" straight through, "13" through the first and the third loop.
A linear answer at rest: walls are rigid, a duct's gas goes evenly from one end's to the other's, and steepening is left out.
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.special import jve

# R. M. Aarts' network for an unflanged end after Levine and Schwinger, with the numbers of crates/fs-duct/src/open_end.rs.
SHUNT = 0.5921888160931409
ARMS = ((0.6127010359298, 0, 0), (23.70496, 14.37382, 0), (0.47334, 2.94771, 1/0.11137), (0.11465, 0, 1/0.02924), (4.55798, 5.52536, 1/0.01160))
FROM, TO, STEP = 60, 1600, 2


def read(path):
    """Ducts by name (gas at both ends, stations), their order, the diverters between them and the gas outside."""
    gas, ducts, chain, diverters, outside = {}, {}, [], [], None
    with open(path) as lines:
        for line in lines:
            word, *rest = line.split("#")[0].split() or [""]
            if word == "gas":
                gas[rest[0]] = np.array(rest[1:], float)
            elif word == "duct":
                stations = []
                ducts[rest[0]] = (gas[rest[1]], gas[rest[2]], stations)
            elif word == "at":
                stations.append((float(rest[0]), float(rest[1])))
            elif word == "chain":
                chain = rest
            elif word == "divert":
                diverters.append((rest[0], *map(float, rest[1:])))
            elif word == "outside":
                outside = gas[rest[0]]
    if len(chain) != len(diverters) + 1 or outside is None:
        raise ValueError("Expected one duct more than diverters, and the gas outside")
    return ducts, chain, diverters, outside


def pipe(w, radius, length, gas):
    """Pressure and flow at the near end from those at the far end of a straight pipe, with the viscous and thermal losses at its
    wall (C. Zwikker and C. W. Kosten, 1949)."""
    density, bulk, viscosity, prandtl, gamma = gas
    area, x = np.pi*radius**2, radius*np.sqrt(-1j*w/viscosity)
    slow = lambda x: 2*jve(1, x)/(x*jve(0, x))
    series = 1j*w*density/area/(1-slow(x))
    shunt = 1j*w*area/bulk*(1+(gamma-1)*slow(x*np.sqrt(prandtl)))
    k, z = np.sqrt(series*shunt)*length, np.sqrt(series/shunt)
    return np.array(((np.cosh(k), z*np.sinh(k)), (np.sinh(k)/z, np.cosh(k))))


def join(*parts):
    whole = parts[0]
    for part in parts[1:]:
        whole = np.einsum("ijw,jkw->ikw", whole, part)
    return whole


def duct(w, near, far, stations, piece=.003):
    first, last, parts = stations[0][0], stations[-1][0], []
    for (a, ra), (b, rb) in zip(stations, stations[1:]):
        count = 0 if b <= a else 1 if ra == rb and np.array_equal(near, far) else int(np.ceil((b-a)/piece))
        for k in range(count):
            f = (k+.5)/count
            parts.append(pipe(w, ra+(rb-ra)*f, (b-a)/count, near+(far-near)*(a+(b-a)*f-first)/(last-first)))
    return join(*parts)


def open_end(w, radius, gas):
    density, bulk = gas[:2]
    speed = np.sqrt(bulk/density)
    s = 1j*w*radius/speed
    return density*speed/(np.pi*radius**2)/(SHUNT+sum(1/(inertia*s+loss+spring/s) for inertia, loss, spring in ARMS))


def answers(description, hz):
    """Impedance at the entrance for every set of loops, named by the last characters of the loops in rising order."""
    ducts, chain, diverters, outside = description
    w, ways = 2*np.pi*np.asarray(hz, float), []
    lines = [duct(w, *ducts[name]) for name in chain]
    for (loop, hole, _, skin, bore), name in zip(diverters, chain):
        through = pipe(w, hole, bore+skin, ducts[name][1])
        ways.append((loop[-1], through, join(through, duct(w, *ducts[loop]), through)))
    end, out = open_end(w, ducts[chain[-1]][2][-1][1], outside), {}
    names = sorted(way[0] for way in ways)
    for used in (set(c) for n in range(len(names)+1) for c in combinations(names, n)):
        (a, b), (c, d) = join(*(part for line, (key, straight, around) in zip(lines, ways) for part in (line, around if key in used else straight)), lines[-1])
        out["".join(sorted(used)) or "0"] = (a*end+b)/(c*end+d)
    return out


if __name__ == "__main__":
    description, target = sys.argv[1:]
    size = {key: [round(float(v)/1e6, 2) for v in abs(z)] for key, z in answers(read(description), np.arange(FROM, TO+1, STEP)).items()}
    with open(target, "x") as out:
        json.dump({"from_": FROM, "step": STEP, "z": size}, out, separators=(",", ":"))
