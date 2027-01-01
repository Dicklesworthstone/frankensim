#!/usr/bin/env python3
"""What an open string loses by itself once it is mounted on a cello or a violin, from the decay of plucked strings on three played cellos and five violins.

    python3 derive_mounted_string_loss.py open-string-decay-percival-2013.tsv mounted-string-loss.tsv open-string-decay-iowa.tsv
    python3 derive_mounted_string_loss.py ../violin/open-string-decay-percival-2013.tsv ../violin/mounted-string-loss.tsv

A string alone on a granite bench (Mansour, Woodhouse and Scavone 2016) loses three to four times less than the same string of a played cello:
the nut, the notch, the short end behind the bridge and the winding that rubs there all take their part. The solver models none of these, so
the string's own loss has to stand for them.

Partial n at f_n = n f0 sqrt(1 + B n^2) dies at  pi f_n (friction + bending B n^2) + air + bridge,  in 1/s, with
  B         the string's inharmonicity, pi^2 EI / (T L^2);
  air       Stokes's drag on an oscillating cylinder (the solver has it in its own place, so it must not be counted here);
  bridge    what this instrument's solved bridge and body take, 2 f0 Z Re Y: the median over partials 1 to 20, mean of the two directions
            (the solver has this too). A median, because the body modes of the three cellos lie elsewhere than this one's.

On a cello the string keeps the friction and bending of its material, as on the bench. What the mounting adds is put where it acts: each end
of the speaking length rocks in its notch and rubs, a moment c times the rate of the slope. c is fitted on the logarithm of the geometric mean
of the three cellos' r1 to r5, r10 and the source's own fit at partials 14, 17 and 20. An end cannot take more than arrives, so this law stays
bounded where a cubic in the partial's number, fitted to the same nine partials, grows far beyond the last one measured (1.3 kHz on the C).
The solver knows friction and bending alone: the card holds the pair nearest to that curve up to 7.5 kHz, and how far off it is.
A plucked string's fundamental rings on alone at the end, so the card also gives what it loses in all. Percival's magnet stood beside the
string and saw its motion in one direction, where the lowest partial hardly moves the bridge. A microphone hears what both directions lose
through the instrument, and there the C and G die three to seven times sooner. The card takes the geometric mean of two cellos before a
microphone, each plucked at medium and at loud strength.

On a violin friction and bending cannot be told apart string by string (a steel E bends too little, and the scatter of one reading is as
large), so one pair is fitted to the same string of all five violins at once; the factors then say how far it moves when one is left out.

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
# The cello's again, as the cards of its strings give them: tension in N, length in m, bending stiffness in N m^2, bench friction and bending loss.
CARDS = {"C": (131.5, .6901, 6.2e-4, 1.2e-4, .047), "G": (113.4, .6901, 3.03e-4, 9.398e-4, .0009),
         "D": (135.9, .69, 2.48e-4, 2.3e-4, .125), "A": (170.2, .6894, 3.26e-4, 2.2e-4, .114)}
# The violin's, on the Cannone body with nobody holding it: three Dominant strings and a steel E.
VIOLIN = {"G": (55, 195.998, 8.5007e-5, 4.0151, .40275e-3, .002661), "D": (62, 293.665, 4.4476e-5, 4.7456, .399e-3, .001162),
          "A": (69, 440., 2.0794e-4, 4.2758, .3405e-3, .000666), "E": (76, 659.255, 5.4010e-5, 4.0616, .132e-3, .000443)}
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


def taken(hz, tension, density, stiffness, rocking):
    """Share of the arriving power that one end takes: a stiff line under tension, pinned, with a moment `rocking` (N m s) times the rate of its slope there.

    On x > 0 the line moves as exp(ikx) + R exp(-ikx) + N exp(-qx), times exp(iwt): what arrives, what goes back, and what stays near the end.
    """
    omega = 2*np.pi*np.asarray(hz, float)
    square = (-tension+np.sqrt(tension**2+4*stiffness*density*omega**2))/(2*stiffness)
    k, q = np.sqrt(square), np.sqrt(square+tension/stiffness)
    g = 1j*omega*rocking/stiffness
    own = k*k+q*q+g*q
    return 1-abs((own+1j*g*k)/(own-1j*g*k))**2


def rocking_rate(rocking, n, string, card):
    """Decay of partial n in 1/s when both ends rock: the string's own, air and bridge, and what two ends take in every round trip."""
    f0, inharmonicity, density = string[0], string[1], string[4]
    tension, _, stiffness, *bench = card
    f = n*f0*np.sqrt(1+inharmonicity*n*n)
    return rate(bench, n, *string)-f0*np.log(np.maximum(1-taken(f, tension, density, stiffness, rocking), 1e-9))


def rocking_loss(rows, string, card, highest=7500.):
    """(friction, bending) nearest to the curve of rocking ends up to `highest` Hz, the rocking resistance, and the pair's rms distance from the curve (ln)."""
    measured = np.exp(np.mean([np.log(np.r_[low, b1+b2*(PARTIALS[6:]-1)**2]) for b1, b2, *low in rows], axis=0))
    found = least_squares(lambda x: np.log(rocking_rate(np.exp(x[0]), PARTIALS, string, card)/measured), [np.log(2e-5)], loss="soft_l1")
    rocking = np.exp(found.x[0])
    n = np.unique(np.round(np.geomspace(1, highest/string[0], 40)))
    curve = rocking_rate(rocking, n, string, card)
    away = lambda q: np.log(rate(np.exp(q), n, *string)/curve)
    near = least_squares(away, np.log([3e-3, max(card[-1], .01)]), loss="soft_l1")
    return *np.exp(near.x), rocking, np.sqrt(np.mean(away(near.x)**2))


def first_decay(rows):
    """What the fundamental loses in all, in 1/s: the geometric mean over the cellos and strengths that a microphone heard."""
    return float(np.exp(np.mean(np.log(rows))))


def fitted(rows, string):
    """The (friction, bending) that comes nearest to the same string of all these instruments."""
    measured = np.array([np.r_[low, b1+b2*(PARTIALS[6:]-1)**2] for b1, b2, *low in rows])
    away = lambda q: np.log(rate(np.exp(q), PARTIALS, *string)/measured).ravel()
    return np.exp(least_squares(away, np.log([1e-3, .1]), loss="soft_l1").x)


def own_loss(rows, string):
    """(friction, bending) of each instrument's string."""
    return np.array([fitted([row], string) for row in rows])


def shared_loss(rows, string):
    """One pair for all of them, and the factor by which leaving one out moves it."""
    without = [fitted(rows[:k]+rows[k+1:], string) for k in range(len(rows))]
    spread = np.log(without).std(axis=0, ddof=1)*(len(rows)-1)/len(rows)**.5
    return fitted(rows, string), np.minimum(np.exp(spread), 99.)


if __name__ == "__main__":
    lines = ["# Own loss of open strings mounted on a cello, for a solver that knows friction and bending alone. The string keeps the losses of its material (the cards); each end rubs as it rocks in its notch, a moment c times the rate of the slope, with c fitted to open-string-decay-percival-2013.tsv (partials 1 to 20).",
             "# friction and bending: the pair nearest to that curve up to 7.5 kHz; off: its rms distance from the curve (ln). No air or bridge in it. first: all that the fundamental loses before a microphone, two cellos (open-string-decay-iowa.tsv), 1/s.",
             "midi\tfriction\tbending\trocking_n_m_s\toff\tfirst"]
    violins = "string\tviolin\t" in Path(sys.argv[1]).read_text()
    heard = {} if violins else read(sys.argv[3])
    if violins:
        lines[:] = ["# Own loss of open strings mounted on a violin, by ../cello/derive_mounted_string_loss.py from open-string-decay-percival-2013.tsv: FITTED, one pair",
                     "# to the same string of five played violins at once, and the factor by which it is uncertain (jackknife, one violin left out; 99: these measurements do not give it). No air, no bridge.",
                    "midi\tfriction\tbending\tfriction_factor\tbending_factor"]
    for name, rows in read(sys.argv[1]).items():
        if violins:
            midi, *string = VIOLIN[name]
            mean, spread = shared_loss(rows, string)
            lines.append(f"{midi}\t{mean[0]:.3e}\t{mean[1]:.4f}\t{spread[0]:.2f}\t{spread[1]:.2f}")
            continue
        midi, *string = STRINGS[name]
        friction, bending, rocking, off = rocking_loss(rows, string, CARDS[name])
        lines.append(f"{midi}\t{friction:.3e}\t{bending:.4f}\t{rocking:.2e}\t{off:.2f}\t{first_decay(heard[name]):.3f}")
    Path(sys.argv[2]).write_text("\n".join(lines)+"\n")
    print("\n".join(line for line in lines if line[0] != "#"))
