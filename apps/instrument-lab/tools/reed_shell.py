"""The leaves of a double reed as arched shells: python3 reed_shell.py LIP_N BREATH_PA [SCRAPE [CORNER]]

One leaf against its mirror twin: a shallow orthotropic shell (Donnell strains with the von Karman terms), Ritz polynomials,
clamped 11 mm behind the tip, with unilateral contact where the leaves meet, a uniform pressure across them and a lip pressed on
the scrape. Prints what the solver's reed needs, all of it per metre of mean opening over 5.6 mm: the area swept, the stiffness,
the cane that moves and the share of a lip that moves with it. These are the `shell-` rows of
data/instruments/geometry/oboe-conservatoire-loree-authored-v1/reed-blade-derivation.tsv.

Shape: the cast of one oboe reed (Almeida, Vergez and Causse 2007, Fig. 14) and the template of the card. Cane: Obataya 1999, wet.
SI throughout. No recording enters."""
import sys

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh

LIP, BREATH = float(sys.argv[1]), float(sys.argv[2])
SCRAPE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9  # thickness against the template's
CORNER = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4  # thickness at the side of the scrape against its middle
LENGTH, TIP, BACK, EQUAL = 0.011, 0.0071, 0.0052, 0.0056  # scrape; width at the tip and behind it; width of the solver's slot
ALONG, ACROSS, POISSON, SHEAR, DENSITY = 5.82e9, 4.4e8, 0.3, 6e8, 1078.0
CONTACT = 3e11  # Pa/m, penalty where the leaves touch
NQ, NX, NY = 16, 8, 5

gauss, weight = legendre.leggauss(NQ)
X, Y = np.meshgrid(gauss, (gauss + 1) / 2, indexing="ij")  # tip to clamp, middle to side
x = (X + 1) / 2 * LENGTH
half = np.interp(x, [0, LENGTH], [TIP / 2, BACK / 2])
area = np.interp(x, np.array([0, 5, 10, 11]) * 1e-3, np.array([2.5, 3.4, 4.4, 4.45]) * 1e-6)
crown = 0.75 * area / (2 * half)  # one leaf above the plane where they meet, parabolic across
rest = (crown * (1 - Y**2)).ravel()
thick = SCRAPE * np.interp(x, np.array([0, 1, 5.5, 11]) * 1e-3, np.array([0.06, 0.12, 0.48, 0.58]) * 1e-3)
thick = (thick * (1 - (1 - CORNER) * Y**2)).ravel()
cell = (np.outer(weight, weight / 2) * LENGTH / 2 * half * 2).ravel()  # both halves of the width
rise_x = (np.gradient(crown[:, 0], x[:, 0])[:, None] * (1 - Y**2)).ravel()
rise_y = (-2 * Y * crown / half).ravel()


def shapes(clamp, parity, s=X, y=Y, wide=half):
    """Values, slopes and curvatures of the trial functions. The slow taper of the width counts as constant along the leaf."""
    unit = np.eye(NX)
    P, dP, ddP = (np.array([legendre.legval(s, legendre.legder(u, d) if d else u) for u in unit]) for d in range(3))
    c, dc = (1 - s) ** clamp, -clamp * (1 - s) ** (clamp - 1)
    ddc = clamp * (clamp - 1) * (1 - s) ** max(clamp - 2, 0)
    A, dA, ddA = P * c, dP * c + P * dc, ddP * c + 2 * dP * dc + P * ddc
    out, a = [], 2 / LENGTH
    for i in range(NX):
        for j in range(NY):
            n = 2 * j + parity
            p, p1 = y**n, n * y ** max(n - 1, 0) if n else 0 * y
            p2 = n * (n - 1) * y ** max(n - 2, 0) if n > 1 else 0 * y
            out.append([A[i] * p, dA[i] * a * p, A[i] * p1 / wide, ddA[i] * a * a * p, A[i] * p2 / wide**2, dA[i] * a * p1 / wide])
    return np.array(out).reshape(NX * NY, 6, -1)


U, V, W = shapes(1, 0), shapes(1, 1), shapes(2, 0)
N = NX * NY
plane = 1 / (1 - POISSON**2 * ACROSS / ALONG)
C = np.array([[ALONG * plane, POISSON * ACROSS * plane, 0], [POISSON * ACROSS * plane, ACROSS * plane, 0], [0, 0, SHEAR]])
lip = np.where((x.ravel() > 0.003) & (x.ravel() < 0.008), 1.0, 0.0)
lip *= LIP / (lip * cell).sum()
side = np.linspace(0, 1, 201)
edge = shapes(2, 0, np.full(201, -1.0), side, TIP / 2)[:, 0]


def assemble(a, pressure, full=True):
    w = a[2 * N:]
    wx, wy, drop = w @ W[:, 1], w @ W[:, 2], w @ W[:, 0]
    strain = np.array([a[:N] @ U[:, 1] + (rise_x + wx / 2) * wx, a[N:2 * N] @ V[:, 2] + (rise_y + wy / 2) * wy,
                       a[:N] @ U[:, 2] + a[N:2 * N] @ V[:, 1] + rise_x * wy + rise_y * wx + wx * wy])
    bend = -np.array([w @ W[:, 3], w @ W[:, 4], 2 * (w @ W[:, 5])])
    touch = np.maximum(-(rest + drop), 0)
    load = pressure + lip
    energy = ((strain * (C @ strain) * thick + bend * (C @ bend) * thick**3 / 12) / 2 * cell).sum()
    energy += ((drop * load + CONTACT * touch**2 / 2) * cell).sum()
    if not full:
        return energy
    O = 0 * U[:, 0]
    B = [np.vstack(b) for b in ([U[:, 1], O, W[:, 1] * (rise_x + wx)], [O, V[:, 2], W[:, 2] * (rise_y + wy)],
                                [U[:, 2], V[:, 1], W[:, 2] * (rise_x + wx) + W[:, 1] * (rise_y + wy)])]
    D = [-np.vstack(d) for d in ([O, O, W[:, 3]], [O, O, W[:, 4]], [O, O, 2 * W[:, 5]])]
    force, moment = C @ strain * thick * cell, C @ bend * thick**3 / 12 * cell
    residual = sum(B[i] @ force[i] + D[i] @ moment[i] for i in range(3))
    H = sum((B[i] * (C[i, j] * thick * cell)) @ B[j].T + (D[i] * (C[i, j] * thick**3 / 12 * cell)) @ D[j].T
            for i in range(3) for j in range(3) if C[i, j])
    s, gx, gy = slice(2 * N, None), W[:, 1], W[:, 2]
    H[s, s] += (gx * force[0]) @ gx.T + (gy * force[1]) @ gy.T + (gx * force[2]) @ gy.T + (gy * force[2]) @ gx.T
    residual[s] += W[:, 0] @ ((load - CONTACT * touch) * cell)
    H[s, s] += (W[:, 0] * (CONTACT * (touch > 0) * cell)) @ W[:, 0].T
    return residual, H, energy


def settle(a, pressure):
    for _ in range(60):
        r, H, energy = assemble(a, pressure)
        d = np.linalg.solve(H + 1e-9 * np.trace(H) / len(H) * np.eye(len(H)), -r)
        s = 1.0
        while s > 1e-4 and assemble(a + s * d, pressure, False) > energy + 1e-16:
            s /= 2
        a = a + s * d
        if abs(d @ r) < 1e-13 * max(abs(energy), 1e-9):
            break
    return a, H


def opening(a):
    gap = 2 * np.maximum(crown0 * (1 - side**2) + a[2 * N:] @ edge, 0)
    return np.trapezoid(gap, side) * TIP


crown0 = 0.75 * 2.5e-6 / TIP
a = np.zeros(3 * N)
for pressure in np.linspace(0, BREATH, 5):
    a, H = settle(a, pressure)
b, _ = settle(a.copy(), BREATH + 300)
closed = (opening(a) - opening(b)) / EQUAL
swept = -2 * (((b - a)[2 * N:] @ W[:, 0]) * cell).sum() / closed
print("scrape %.2f, side %.2f, lips %.2f N, breath %.0f Pa: %.2f mm2 open" % (SCRAPE, CORNER, LIP, BREATH, 1e6 * opening(a)))
print("swept area %.1f mm2, stiffness %.0f N/m" % (1e6 * swept, 300 * swept / closed))

M = np.zeros((3 * N, 3 * N))
for q, F in enumerate((U, V, W)):
    s = slice(q * N, (q + 1) * N)
    M[s, s] = (F[:, 0] * DENSITY * thick * cell) @ F[:, 0].T
square, modes = eigh(H, M + 1e-16 * np.trace(M) * np.eye(3 * N), subset_by_index=[0, 0])
move = modes[2 * N:, 0] @ W[:, 0]
per = 2 * np.trapezoid(modes[2 * N:, 0] @ edge, side) * TIP / EQUAL
shares = []
for start in (0.002, 0.0032):  # an easy and a firm bite, 6 mm of lip
    under = (x.ravel() > start) & (x.ravel() < start + 0.006)
    shares.append(2 * (move**2 * cell)[under].sum() / per**2 / cell[under].sum())
print("first mode %.0f Hz, moving cane %.2f mg, lip's share easy %.3f firm %.3f" % (
    square[0] ** 0.5 / 2 / np.pi, 2e6 * (DENSITY * thick * cell * move**2).sum() / per**2, *shares))
