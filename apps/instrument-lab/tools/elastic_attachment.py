"""Offline connection of elastic frames to mass-normalized modes of any host.

Small displacements in SI. All matrices use [translation, rotation] at each
node, with dual forces and moments. No dependence on excitation or receivers.
"""
import subprocess

import numpy as np
from scipy.linalg import eigh


def arm(offset):
    """Map a small rigid motion to a displaced point. Its transpose returns a wrench."""
    x, y, z = offset
    a = np.eye(6)
    a[:3, 3:] = [[0,z,-y],[-z,0,x],[y,-x,0]]
    return a


def patch_frame(points, area, origin):
    """Area-weighted rigid fit to a surface trace, retaining all six motions."""
    rigid = np.vstack([arm(p-origin)[:3] for p in points])
    if len(points) < 3 or not np.all(area > 0):
        raise ValueError("Expected a surface patch with positive tributary areas")
    weighted = rigid.T*area.repeat(3)
    return np.linalg.solve(weighted @ rigid, weighted)


def half_space(radius, shear, density, poisson):
    """Normal stiffness and radiation dashpot for a rigid circular contact.

    Lysmer's elastic half-space approximation. Fixed footprint, no sliding,
    no loss of contact. Returns N/m and N s/m.
    """
    if not (radius > 0 and shear > 0 and density > 0 and -1 < poisson <= .5):
        raise ValueError("Invalid elastic support")
    return (4*shear*radius/(1-poisson),
            3.4*radius**2*np.sqrt(density*shear)/(1-poisson))


def rectangular_torsion(width, depth, *, series=True):
    """Saint-Venant torsion constant in m^4 for scalar or array geometry.

    The section series is the default. The short engineering approximation
    retains the original reduction of legacy bonded panels.
    """
    a, b = np.minimum(width, depth), np.maximum(width, depth)
    if not (np.all(a > 0) and np.all(np.isfinite(b))):
        raise ValueError("Invalid rectangular section")
    ratio = a/b
    if not series:
        return b*a**3/3*(1-.63*ratio*(1-ratio**4/12))
    odd = np.arange(1, 64, 2)
    terms = (np.tanh(odd*np.pi*np.asarray(b)[...,None]/(2*np.asarray(a)[...,None]))/odd**5).sum(axis=-1)
    return b*a**3/3*(1-192*a/(np.pi**5*b)*terms)


def rectangle(width, depth):
    """Section perpendicular to local x. Width along y, depth along z.

    Saint-Venant series for an isotropic rectangle. Shear correction 5/6.
    """
    twist = rectangular_torsion(width, depth)
    area = width*depth
    return area, area*depth**2/12, area*width**2/12, twist, 5*area/6, 5*area/6


class Frame:
    """Beam graph with eccentric joints and any number of distributed host ties."""
    def __init__(self):
        self.nodes = []
        self.ties = {}
        self.members = []

    def node(self, position, motion=None):
        i = len(self.nodes)
        self.nodes.append(np.asarray(position))
        if motion is not None:
            self.ties[i] = motion
        return i

    def member(self, i, j, axis_z, section, material, offset=(0.,0.,0.)):
        young, shear, density, eta = material
        if eta < 0:
            raise ValueError("Negative structural loss")
        row = (*(self.nodes[i]+offset), *(self.nodes[j]+offset), *axis_z,
               young, shear, density, *section)
        self.members.append((row, [i,j], arm(offset), eta))

    def bonded_strip(self, centres, normals, patches, width, depth, material):
        """Bond a continuous stiffener to a sequence of host surface patches.

        Each patch supplies points, areas and [point, xyz, mode] translations.
        Fit the twist *at the centroid*, so the material offset enters inertia
        and strain identically. Normals specify the local width direction.
        Return displaced volume. The ends are free of additional end loads.
        """
        volume = 0.
        previous = None
        section = rectangle(width, depth)
        for centre, normal, (points, area, motion) in zip(centres, normals, patches, strict=True):
            fit = patch_frame(points, area, centre)
            node = self.node(centre, fit @ motion.reshape(3*len(points), -1))
            if previous is not None:
                tangent = centre - self.nodes[previous]
                axis = np.cross(tangent, normal + last_normal)
                self.member(previous, node, axis/np.linalg.norm(axis), section, material)
                volume += section[0]*np.linalg.norm(tangent)
            previous, last_normal = node, normal
        return volume

    def matrices(self, executable):
        """Use the native fs-plate kinetic and strain energy integrals."""
        rows = "".join(" ".join(map(str, r))+"\n" for r,*_ in self.members)
        raw = subprocess.run([executable], input=rows.encode(), stdout=subprocess.PIPE,
                             timeout=30, check=True).stdout
        elements = np.frombuffer(raw, "<f8").reshape(len(self.members),2,12,12)
        k,m,d = np.zeros((3, 6*len(self.nodes), 6*len(self.nodes)))
        for (_, ends, a, loss), (ke,me) in zip(self.members, elements):
            ix = np.ravel([np.arange(6)+6*i for i in ends])
            t = np.kron(np.eye(2), a)
            block = np.ix_(ix,ix)
            k[block] += t.T @ ke @ t
            m[block] += t.T @ me @ t
            d[block] += loss*(t.T @ ke @ t)
        return k,m,d

    def reduce(self, executable, w, loss, cutoff):
        """Eliminate only kinematic constraints. Keep internal inertia and strain.

        T maps host and free coordinates to every frame node. Use the same
        congruence for all energy forms. Project hysteretic loss onto each
        new mode, omitting off-diagonal damping in time integration.
        """
        k,m,d = self.matrices(executable)
        n = len(w)
        size = n + 6*(len(self.nodes)-len(self.ties))
        t = np.zeros((len(k), size))
        j = n
        for i in range(len(self.nodes)):
            if i in self.ties:
                t[6*i:6*i+6,:n] = self.ties[i]
            else:
                t[6*i:6*i+6,j:j+6] = np.eye(6)
                j += 6
        stiffness = t.T @ k @ t
        mass = t.T @ m @ t
        diag = np.diag_indices(n)
        stiffness[diag] += w*w
        mass[diag] += 1.
        values, modes = eigh(stiffness, mass, driver="gvd")
        if not np.all(values > 0):
            raise ValueError("Unrestrained attachment or nonpositive host stiffness")
        keep = values <= (2*np.pi*cutoff)**2
        omega = np.sqrt(values[keep])
        projection = modes[:n,keep]
        motion = t @ modes[:,keep]
        energy = (w*loss) @ (projection**2) + np.sum(motion*(d @ motion),axis=0)
        return omega, energy/omega, projection
