"""Modes of a tied shell assembly whose sheets may vary in depth from node to node, with the enclosed air on them.

A second, independent implementation of what `shell_body_modes` solves: MITC3+ facets with the kinematics of
crates/fs-plate/src/shell/mitc/element.rs (Lee, Lee & Bathe 2014), consistent mass, rigid seams, one relative-spin row per
node and one collective air spring with the plug of air in the openings. It exists for one input the native solver does not
take yet: a table's `nodal_thickness_mm_PART` row. No instrument quantity enters here; the table and the cards describe the body.

    solve_tied_shell.py solve TABLE OUT.bin WORK_DIR --card spruce=PACK --card maple=PACK [--edges F0 F1 ... Hz] [--jobs 2]
    solve_tied_shell.py compare A.bin B.bin

`solve` cuts the band at `--edges`, solves each window with one shifted factorization and proves it complete by the inertia
at its two edges, then writes the FSHELL01 file of `shell_body_modes --basis` (table text, coupled modes, nodal shapes).
`compare` puts two such files beside each other mode by mode. README.md, "Two solvers", has the comparison with the native
solver on a table that both accept. Needs numpy, scipy and pypardiso; a development tool, never a runtime dependency.
"""
import argparse
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[4]
TAU = 2*np.pi
FLANGED = .8216                 # end correction of a flanged opening in radii, as fs-scenario's NeckEnd::Flanged


def card(pack):
    """density and in-plane, shear and loss moduli of one sheet material, SI"""
    sys.path.insert(0, str(ROOT/"apps/instrument-lab/tools"))
    from elastic_alloy import properties
    g = properties(pack)
    w = g("constant_loss_reference_omega", "rad/s")
    v = lambda k: g("plane_stress_viscosity_"+k, "Pa*s")*w
    s = lambda k: g("transverse_shear_viscosity_"+k, "Pa*s")*w
    return dict(rho=g("density", "kg/m^3"), E1=g("young_modulus_1", "Pa"), E2=g("young_modulus_2", "Pa"), nu12=g("poisson_ratio_12", "1"),
                G12=g("shear_modulus_12", "Pa"), G13=g("shear_modulus_13", "Pa"), G23=g("shear_modulus_23", "Pa"),
                Qloss=[v(k) for k in ("11", "12", "16", "12", "22", "26", "16", "26", "66")], Sloss=[s("13"), s("23")])


def read(path):
    """components [(name, material, t, axes, nodes, directors, tris, region, exterior, cavity)], ties, cavity, drives"""
    lines = open(path).read().split("\n"); i = 1; comps = []; ties = []; cavity = None; drives = []; depths = {}
    while i < len(lines):
        f = lines[i].split("\t"); i += 1
        if f[0] == "component":
            nr, nn, nt = map(int, f[4:7])
            axes = np.array([lines[i+k].split("\t")[1:4] for k in range(nr)], float); i += nr
            nd = np.array([lines[i+k].split("\t")[1:7] for k in range(nn)], float); i += nn
            tr = np.array([lines[i+k].split("\t")[1:5] for k in range(nt)], int); i += nt
            d = nd[:, 3:]/np.linalg.norm(nd[:, 3:], axis=1)[:, None]
            comps.append(dict(name=f[1], pack=f[2], t=float(f[3]), axes=axes, x=nd[:, :3], d=d, tri=tr[:, :3], region=tr[:, 3],
                              exterior=f[7] == "1", cavity=f[8] == "1"))
        elif f[0] == "tie":
            m = np.array(lines[i].split("\t")[1].split(), int); s = np.array(lines[i+1].split("\t")[1].split(), int); i += 2
            ties.append((f[1], f[2], int(f[3]), m, s))
        elif f[0] == "cavity": cavity = tuple(map(float, f[1:4]))
        elif f[0] == "meta" and f[1].startswith("nodal_thickness_mm_"):
            depths[f[1][len("nodal_thickness_mm_"):]] = np.array(f[2].split(), float)*1e-3
        elif f[0] == "drive": drives.append((f[1], f[2], *map(float, f[3:9])))
    for name, depth in depths.items():  # a part whose depth varies from node to node
        part = next(c for c in comps if c["name"] == name)
        if depth.shape != (len(part["x"]),) or not (depth > 0).all(): raise ValueError("wrong nodal depths for "+name)
        part["tn"] = depth
    return comps, ties, cavity, drives


def cross(a, b): return np.cross(a, b)


def facets(x, tri):
    p = x[tri]; a = p[:, 1]-p[:, 0]; b = p[:, 2]-p[:, 0]; L = np.linalg.norm(a, axis=1); n = cross(a, b); A2 = np.linalg.norm(n, axis=1)
    ex = a/L[:, None]; ez = n/A2[:, None]; ey = cross(ez, ex)
    X = np.stack([0*L, L, (b*ex).sum(1)], 1); Y = np.stack([0*L, 0*L, (b*ey).sum(1)], 1)
    g = np.empty((len(tri), 3, 2))
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3
        g[:, i, 0] = (Y[:, j]-Y[:, k])/A2; g[:, i, 1] = (X[:, k]-X[:, j])/A2
    return ex, ey, ez, A2/2, g, a, b


def sections(mat, t, axis, ex, ey, ez, loss=False):
    """A, D (E,3,3), shear (E,2,2) in the facet frame; t per facet. loss: the same integrals of the loss moduli."""
    c = (axis*ex).sum(1); s = (axis*ey).sum(1); r = np.hypot(c, s); c, s = c/r, s/r
    E1, E2, nu, G, G13, G23 = (mat[k] for k in ("E1", "E2", "nu12", "G12", "G13", "G23"))
    if loss: Q = np.array(mat["Qloss"]).reshape(3, 3); S = np.diag(mat["Sloss"])
    else:
        d = 1-nu*nu*E2/E1; Q = np.array([[E1/d, nu*E2/d, 0], [nu*E2/d, E2/d, 0], [0, 0, G]]); S = np.diag([G13, G23])
    # strain transform facet -> material axes, engineering shear
    T = np.stack([np.stack([c*c, s*s, c*s], 1), np.stack([s*s, c*c, -c*s], 1), np.stack([-2*c*s, 2*c*s, c*c-s*s], 1)], 1)
    R = np.stack([np.stack([c, s], 1), np.stack([-s, c], 1)], 1)
    q = np.einsum("eki,kl,elj->eij", T, Q, T); sh = np.einsum("eki,kl,elj->eij", R, S, R)
    return q*t[:, None, None], q*(t**3/12)[:, None, None], sh*(5/6*t)[:, None, None]


class Kin:
    def __init__(self, x, tri, dirs):
        self.ex, self.ey, self.ez, self.A, self.g, a, b = facets(x, tri); self.arms = (a, b)
        self.n = dirs[tri]; self.avg = self.n.mean(1); nn = self.avg/np.linalg.norm(self.avg, axis=1)[:, None]
        e = self.ex-(self.ex*nn).sum(1)[:, None]*nn; e /= np.linalg.norm(e, axis=1)[:, None]; self.baxes = (e, cross(nn, e))
        self.dg = np.einsum("eia,eik->eak", self.g, self.n)
        E = len(tri); self.E = E
        # director motion of unit rotations: M[e, node, comp] = e_comp x normal
        I = np.eye(3); self.M = np.stack([cross(np.broadcast_to(I[c], (E*3, 3)), self.n.reshape(-1, 3)).reshape(E, 3, 3) for c in range(3)], 2)
        self.B = np.stack([cross(ax, self.avg) for ax in self.baxes], 1)

    def strains(self, r, s):
        E = self.E; g = self.g; h = (1-r-s, r, s); bub = 27*r*s*h[0]
        db = (27*s*(1-2*r-s), 27*r*(1-r-2*s)); dbx = db[0]*g[:, 1]+db[1]*g[:, 2]
        d = sum(h[i]*self.n[:, i] for i in range(3))
        u_x = np.zeros((E, 20, 3)); u_y = np.zeros((E, 20, 3)); u_r = np.zeros((E, 20, 3)); u_s = np.zeros((E, 20, 3))
        v = np.zeros((E, 20, 3)); vx = np.zeros((E, 20, 3)); vy = np.zeros((E, 20, 3))
        for i in range(3):
            for c in range(3):
                u_x[:, 6*i+c, c] = g[:, i, 0]; u_y[:, 6*i+c, c] = g[:, i, 1]; u_r[:, 6*i+c, c] = (-1, 1, 0)[i]; u_s[:, 6*i+c, c] = (-1, 0, 1)[i]
                m = self.M[:, i, c]; v[:, 6*i+3+c] = (h[i]-bub/3)*m
                vx[:, 6*i+3+c] = (g[:, i, 0]-dbx[:, 0]/3)[:, None]*m; vy[:, 6*i+3+c] = (g[:, i, 1]-dbx[:, 1]/3)[:, None]*m
        for k in range(2):
            v[:, 18+k] = bub*self.B[:, k]; vx[:, 18+k] = dbx[:, :1]*self.B[:, k]; vy[:, 18+k] = dbx[:, 1:]*self.B[:, k]
        D = lambda p, q: np.einsum("ek,eck->ec", p, q)
        ex, ey = self.ex, self.ey; g0, g1 = self.dg[:, 0], self.dg[:, 1]
        bm = np.stack([D(ex, u_x), D(ey, u_y), D(ex, u_y)+D(ey, u_x)], 1)
        bb = np.stack([D(ex, vx)+D(g0, u_x), D(ey, vy)+D(g1, u_y), D(ex, vy)+D(ey, vx)+D(g0, u_y)+D(g1, u_x)], 1)
        sh = np.stack([D(self.arms[0], v)+D(d, u_r), D(self.arms[1], v)+D(d, u_s)], 1)
        return bm, bb, sh

    def ties(self):
        t = lambda r, s: self.strains(r, s)[2]
        a, b, c = t(1/6, 2/3), t(2/3, 1/6), t(1/6, 1/6); dl = 1e-4; q = 1/3
        d, e, f = t(q+dl, q-2*dl), t(q-2*dl, q+dl), t(q+dl, q+dl)
        return ((2*b[:, 0]-b[:, 1]+c[:, 0]+c[:, 1])/3, (2*a[:, 1]-a[:, 0]+c[:, 0]+c[:, 1])/3, (f[:, 0]-d[:, 0])-(f[:, 1]-e[:, 1]))

    def stiffness(self, laws):
        """one 20x20 block per (A, D, S) law on the common strain rows"""
        c0, c1, tw = self.ties(); out = [np.zeros((self.E, 20, 20)) for _ in laws]
        rule = [(1/3, 1/3, .225)]
        for a, b, w in ((0.059715871789770, 0.470142064105115, 0.132394152788506), (0.797426985353087, 0.101286507323456, 0.125939180544827)):
            rule += [(b, b, w), (a, b, w), (b, a, w)]
        for r, s, w in rule:
            bm, bb, _ = self.strains(r, s); cov = np.stack([c0+tw*(s-1/3), c1+tw*(1/3-r)], 1)
            bs = np.einsum("eai,eac->eic", self.g[:, 1:], cov); W = self.A*w
            for K, (A, Dm, S) in zip(out, laws):
                for B, C in ((bm, A), (bb, Dm), (bs, S)):
                    K += np.matmul(np.swapaxes(B, 1, 2), np.matmul(C, B))*W[:, None, None]
        return out

    def mass(self, i0, i2):
        gx = np.array([-0.9061798459386640, -0.5384693101056831, 0, 0.5384693101056831, 0.9061798459386640])
        gw = np.array([0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891])
        M = np.zeros((self.E, 20, 20))
        for i in range(5):
            r = .5*(1+gx[i])
            for j in range(5):
                s = .5*(1+gx[j])*(1-r); w = .5*gw[i]*gw[j]*(1-r); h = (1-r-s, r, s); bub = 27*r*s*h[0]
                u = np.zeros((self.E, 3, 20)); v = np.zeros((self.E, 3, 20))
                for n in range(3):
                    for c in range(3): u[:, c, 6*n+c] = h[n]; v[:, :, 6*n+3+c] = (h[n]-bub/3)*self.M[:, n, c]
                for k in range(2): v[:, :, 18+k] = bub*self.B[:, k]
                M += (self.A*w*i0)[:, None, None]*np.matmul(np.swapaxes(u, 1, 2), u)+(self.A*w*i2)[:, None, None]*np.matmul(np.swapaxes(v, 1, 2), v)
        return M


def assemble(comps, ties, mats, alpha=.01):
    """tied global K, loss K'', M and the map T from kept coordinates to all six per node"""
    off = np.cumsum([0]+[len(c["x"]) for c in comps]); nd = off[-1]; I = []; J = []; Kv = []; Lv = []; Mv = []
    dI = []; dJ = []; dK = []; dM = []
    for ci, c in enumerate(comps):
        kin = Kin(c["x"], c["tri"], c["d"]); m = mats[c["pack"]]
        t = c["tn"][c["tri"]].mean(1) if "tn" in c else np.full(kin.E, c["t"])
        ax = c["axes"][c["region"]]
        law = sections(m, t, ax, kin.ex, kin.ey, kin.ez); lossy = sections(m, t, ax, kin.ex, kin.ey, kin.ez, True)
        K, L = kin.stiffness([law, lossy]); M = kin.mass(m["rho"]*t, m["rho"]*t**3/12)
        Tb = -np.linalg.solve(K[:, 18:, 18:], K[:, 18:, :18])
        full = np.concatenate([np.broadcast_to(np.eye(18), (kin.E, 18, 18)), Tb], 1); ft = np.swapaxes(full, 1, 2)
        dof = (6*(c["tri"]+off[ci])[:, :, None]+np.arange(6)).reshape(kin.E, 18)
        I.append(np.repeat(dof, 18, 1).ravel()); J.append(np.tile(dof, (1, 18)).ravel())
        for V, X in ((Kv, K), (Lv, L), (Mv, M)):
            X = ft@X@full; V.append(((X+np.swapaxes(X, 1, 2))/2).ravel())
        # one relative-spin row per node
        w = kin.A/3; nn = len(c["x"]); area = np.zeros(nn); st = np.zeros(nn); it = np.zeros(nn); r_ = []; c_ = []; v_ = []
        for k in range(3):
            node = c["tri"][:, k]; np.add.at(area, node, w); np.add.at(st, node, w*law[0][:, 2, 2]); np.add.at(it, node, w*m["rho"]*t**3/12)
            for q in range(3):
                r_.append(node); c_.append(6*node+3+q); v_.append(w*kin.ez[:, q])
                for a in range(3):
                    r_.append(node); c_.append(6*c["tri"][:, a]+q); v_.append(-w*.5*(kin.g[:, a, 0]*kin.ey[:, q]-kin.g[:, a, 1]*kin.ex[:, q]))
        R = sparse.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (nn, 6*nn)); R = sparse.diags(1/area)@R
        for D, V in ((alpha*st, dK), (it, dM)):
            S = (R.T@sparse.diags(D)@R).tocoo(); V.append(S.data)
        dI.append(S.row+6*off[ci]); dJ.append(S.col+6*off[ci])
    n = 6*nd; I, J = np.concatenate(I), np.concatenate(J); dI, dJ = np.concatenate(dI), np.concatenate(dJ)
    mk = lambda v, extra=None: sparse.csr_matrix((np.concatenate(v), (I, J)), (n, n))+(0 if extra is None else sparse.csr_matrix((np.concatenate(extra), (dI, dJ)), (n, n)))
    K, L, M = mk(Kv, dK), mk(Lv), mk(Mv, dM)
    # rigid seams: u_s = u_m + theta_m x (x_s - x_m); theta_s = theta_m. conforming node pairs only
    index = {c["name"]: i for i, c in enumerate(comps)}; x = np.concatenate([c["x"] for c in comps]); parent = {}
    for a, b, side, m, s in ties:
        assert len(m) == len(s)
        for p, q in zip(m+off[index[a]], s+off[index[b]]):
            assert q not in parent and np.linalg.norm(x[p]-x[q]) < .02, (a, b, np.linalg.norm(x[p]-x[q])); parent[q] = p
    root = np.arange(nd)
    for q in parent:
        p = q
        while p in parent: p = parent[p]
        root[q] = p
    keep = np.flatnonzero(root == np.arange(nd)); pos = -np.ones(nd, int); pos[keep] = np.arange(len(keep))
    arm = x-x[root]; r_ = []; c_ = []; v_ = []; base = 6*pos[root]; node = np.arange(nd)
    for k in range(6): r_.append(6*node+k); c_.append(base+k); v_.append(np.ones(nd))
    for i, j, k, sgn in ((0, 1, 2, 1), (0, 2, 1, -1), (1, 2, 0, 1), (1, 0, 2, -1), (2, 0, 1, 1), (2, 1, 0, -1)):  # theta x arm
        r_.append(6*node+i); c_.append(base+3+j); v_.append(sgn*arm[:, k])
    T = sparse.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (n, 6*len(keep))); T.eliminate_zeros()
    return T.T@K@T, T.T@L@T, T.T@M@T, T, off


def window(K, M, f0, f1):
    """all modes in [f0, f1), proved complete by the inertia of the two edge shifts"""
    from pypardiso import PyPardisoSolver
    from scipy.sparse.linalg import LinearOperator, eigsh

    def factor(f):
        A = sparse.csr_matrix(sparse.triu(K-(TAU*f)**2*M, format="csr"))
        A.sort_indices()
        A.eliminate_zeros()
        solver = PyPardisoSolver(mtype=-2)
        solver.factorize(A)
        return A, solver, int(solver.iparm[22])

    below = []
    for f in (f0, f1):
        _, solver, n = factor(f)
        below.append(n)
        solver.free_memory(everything=True)
    want = below[1]-below[0]
    mid = np.sqrt((f0*f0+f1*f1)/2)
    A, solver, _ = factor(mid)
    solver.set_phase(33)
    N = K.shape[0]
    op = LinearOperator((N, N), dtype=float, matvec=lambda b: solver._call_pardiso(
        A, np.asfortranarray(np.asarray(b, float).reshape(N, 1))).ravel())
    k = want+24
    w, v = eigsh(K, k, M, sigma=(TAU*mid)**2, OPinv=op, which="LM", ncv=int(1.7*k)+20, tol=1e-10)
    solver.free_memory(everything=True)
    f = np.sqrt(np.maximum(w, 0))/TAU
    order = np.argsort(f)
    f, v = f[order], v[:, order]
    inside = (f >= f0) & (f < f1)
    if inside.sum() != want:
        raise RuntimeError(f"{inside.sum()} modes found where the inertia counts {want}")
    return f[inside], v[:, inside]


def volume_shapes(comps, off, disp):
    """change of the enclosed volume per unit of each mode, m2/sqrt(kg)"""
    s = np.zeros(disp.shape[2])
    for c, a in zip(comps, off):
        if c["cavity"]:
            _, _, ez, A, *_ = facets(c["x"], c["tri"])
            for i in range(3):
                s += np.einsum("e,ek,ekm->m", A/3, ez, disp[a+c["tri"][:, i]])
    return s


def air(cavity, density, speed):
    """root stiffness of the enclosed air per unit volume change, and mass-normalized volume of the plug in its circular opening"""
    volume, radius, length = cavity
    conductance = np.pi*radius**2/(length+2*FLANGED*radius)
    return np.sqrt(density*speed**2/volume), np.sqrt(conductance/density)


def join(table, work, out, gas):
    """put the air on the shell's own modes and write the coupled basis"""
    comps, _, cavity, _ = read(table)
    parts = sorted((np.load(p) for p in work.glob("window-*.npz")), key=lambda w: w["edge"][0])
    if any(a["edge"][1] != b["edge"][0] for a, b in zip(parts, parts[1:])):
        raise ValueError("the windows leave a gap")
    f = np.concatenate([w["f"] for w in parts])
    v = np.concatenate([w["v"] for w in parts], 1)
    L, M, T = (sparse.load_npz(work/f"{x}.npz") for x in "LMT")
    off = np.load(work/"offsets.npy")
    n = len(f)
    print("orthogonality", abs(v.T@(M@v)-np.eye(n)).max())
    loss = v.T@(L@v)
    disp = (T@v).reshape(-1, 6, n)[:, :3]
    root, plug = air(cavity, *gas)
    g = root*np.r_[volume_shapes(comps, off, disp), plug]
    w2, U = np.linalg.eigh(np.diag(np.r_[(TAU*f)**2, 0])+np.outer(g, g))
    w, u = np.sqrt(w2), U[:n]
    rate = np.einsum("im,ij,jm->m", u, loss, u, optimize=True)/w
    source = Path(table).read_bytes()
    with open(out, "xb") as file:
        file.write(b"FSHELL01"+struct.pack("<3Q", len(source), n, off[-1])+source)
        np.column_stack((w, rate, plug*U[n], u.T)).astype("<f8").tofile(file)
        for p, q in zip(off[:-1], off[1:]):
            disp[p:q].transpose(2, 0, 1).astype("<f8").tofile(file)
    print(n, "shell modes,", len(w), "with the air")


def coupled(path):
    with open(path, "rb") as file:
        if file.read(8) != b"FSHELL01":
            raise ValueError(f"{path} is no shell basis")
        size, n, _ = struct.unpack("<3Q", file.read(24))
        file.seek(size, 1)
        return np.fromfile(file, "<f8", (n+1)*(n+3)).reshape(n+1, n+3)


def compare(a, b):
    a, b = coupled(a), coupled(b)
    if len(a) != len(b):
        raise SystemExit(f"{len(a)} modes against {len(b)}")
    largest = abs(b[:, 2]).max()
    print(f"{len(a)} modes to {a[-1, 0]/TAU:.0f} Hz: frequency within {abs(a[:, 0]/b[:, 0]-1).max():.2e},"
          f" loss rate within {abs(a[:, 1]/b[:, 1]-1).max():.2e},"
          f" air plug within {abs(abs(a[:, 2])-abs(b[:, 2])).max()/largest:.2e} of its largest")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    verbs = parser.add_subparsers(dest="verb", required=True)
    s = verbs.add_parser("solve")
    s.add_argument("table", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("work", type=Path, help="a folder that does not exist yet; about 6 GB")
    s.add_argument("--card", action="append", required=True, metavar="NAME=PACK")
    s.add_argument("--jobs", type=int, default=2, help="windows at a time; set OMP_NUM_THREADS for the threads of each")
    s.add_argument("--edges", type=float, nargs="+", default=[15, 1300, 2100, 2750, 3350, 3900, 4450, 5000])
    s.add_argument("--gas", type=float, nargs=2, required=True, metavar=("KG_M3", "M_S"), help="density and speed of sound of the air")
    s = verbs.add_parser("window")
    s.add_argument("work", type=Path)
    s.add_argument("edges", type=float, nargs=2)
    s = verbs.add_parser("compare")
    s.add_argument("a", type=Path)
    s.add_argument("b", type=Path)
    args = parser.parse_args()
    begun = time.time()
    if args.verb == "compare":
        compare(args.a, args.b)
        return
    if args.verb == "window":
        f, v = window(*(sparse.load_npz(args.work/f"{x}.npz") for x in "KM"), *args.edges)
        np.savez(args.work/f"window-{int(args.edges[0]):05d}.npz", f=f, v=v, edge=args.edges)
        print(*args.edges, len(f), "modes", f"{time.time()-begun:.0f} s", flush=True)
        return
    args.work.mkdir()
    comps, ties, _, _ = read(args.table)
    K, L, M, T, off = assemble(comps, ties, {name: card(pack) for name, pack in (c.split("=") for c in args.card)})
    for tag, X in zip("KLMT", (K, L, M, T)):
        sparse.save_npz(args.work/f"{tag}.npz", sparse.csr_matrix(X), compressed=False)
    np.save(args.work/"offsets.npy", off)
    print("assembled", K.shape, f"{time.time()-begun:.0f} s", flush=True)

    def each(edges):
        subprocess.run([sys.executable, "-B", __file__, "window", args.work, *map(str, edges)], check=True, timeout=3500)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(each, zip(args.edges, args.edges[1:])))
    join(args.table, args.work, args.out, args.gas)


if __name__ == "__main__":
    main()
