#!/usr/bin/env python3
"""What an open string loses by itself once it is mounted on a cello, from the decay of plucked strings on three played cellos.

    python3 derive_mounted_string_loss.py open-string-decay-percival-2013.tsv mounted-string-loss.tsv

A string alone on a granite bench (Mansour, Woodhouse and Scavone 2016) loses three to four times less than the same string of a played cello:
the nut, the notch, the short end behind the bridge and the winding that rubs there all take their part. The solver models none of these, so
the string's own loss has to stand for them.

Partial n at f_n = n f0 sqrt(1 + B n^2) dies at  pi f_n (friction + bending B n^2) + air + bridge,  in 1/s, with
  B         the string's inharmonicity, pi^2 EI / (T L^2);
  air       Stokes's drag on an oscillating cylinder (the solver has it in its own place, so it must not be counted here);
  bridge    what this instrument's solved bridge and body take, 2 f0 Z Re Y: the median over partials 1 to 20, mean of the two directions
            (the solver has this too). A median, because the body modes of the three cellos lie elsewhere than this one's.
Friction and bending are fitted to each cello by itself on the logarithm of r1 to r5, r10 and the source's own fit at partials 14, 17 and 20;
the card takes the geometric mean of the three.

What this does NOT give: the loss of one make of string (the source could not name them), and the loss at the nut apart from that in the string.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import kv

# The solver's strings on the Castelbarco body: MIDI pitch, f0 in Hz, inharmonicity, bridge in 1/s, radius in m, kg/m.
STRINGS = {"C": (36, 65.4, 9.768e-5, .99, .70e-3, .01614), "G": (43, 98., 5.535e-5, 1.43, .50e-3, .0062),
           "D": (50, 146.8, 3.783e-5, 1.86, .40e-3, .00331), "A": (57, 220., 3.977e-5, 1.84, .34e-3, .00185)}
PARTIALS = np.array([1, 2, 3, 4, 5, 10, 14, 17, 20.])


def read(path):
    """Per string the rows B1, B2, r1 to r5, r10 of its cellos."""
    found = {}
    for line in Path(path).read_text().splitlines():
        if line and line[0] != "#" and not line.startswith("string\t"):
            string, _, *values = line.split("\t")
            found.setdefault(string, []).append(list(map(float, values)))
    return found


def air(hz, radius, density, viscosity=1.51e-5, gas=1.204):
    s = 2j*np.pi*hz
    z = radius*np.sqrt(s/viscosity)
    return np.real(s*gas*np.pi*radius**2*(1+4*kv(1, z)/(z*kv(0, z))))/(2*density)


def rate(loss, n, f0, inharmonicity, bridge, radius, density):
    f = n*f0*np.sqrt(1+inharmonicity*n*n)
    return np.pi*f*(loss[0]+loss[1]*inharmonicity*n*n)+air(f, radius, density)+bridge*(n > 1)


def own_loss(rows, string):
    """(friction, bending) of each cello's string."""
    out = []
    for b1, b2, *low in rows:
        measured = np.r_[low, b1+b2*(PARTIALS[6:]-1)**2]
        away = lambda q: np.log(rate(np.exp(q), PARTIALS, *string)/measured)
        out.append(np.exp(least_squares(away, np.log([1e-3, .1]), loss="soft_l1").x))
    return np.array(out)


if __name__ == "__main__":
    lines = ["# Own loss of open strings mounted on a cello, by derive_mounted_string_loss.py from open-string-decay-percival-2013.tsv: geometric mean of three",
             "# played cellos, and the factor by which one of them differs from it (standard deviation of the logarithm). Air and bridge are not in it.",
             "midi\tfriction\tbending\tfriction_factor\tbending_factor"]
    for name, rows in read(sys.argv[1]).items():
        midi, *string = STRINGS[name]
        each = np.log(own_loss(rows, string))
        mean, spread = np.exp(each.mean(axis=0)), np.exp(each.std(axis=0, ddof=1))
        lines.append(f"{midi}\t{mean[0]:.3e}\t{mean[1]:.4f}\t{spread[0]:.2f}\t{spread[1]:.2f}")
    Path(sys.argv[2]).write_text("\n".join(lines)+"\n")
    print("\n".join(lines[2:]))
