"""Offline circular rods, thermal contact and Rayleigh-Ritz shell substitution.

Applicable to a conveyor tension wire, a vibrating-wire gauge or a pressure
vessel with a flexible skin. SI throughout. This is a reduction of a supplied
kinematic basis, not a source of fitted natural frequencies.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from elastic_section import axial_load, circular_rigidity, circular_section, distributed_mass

MATDB = Path(__file__).resolve().parents[3]/"data/matdb/seed-v1"
# What each kilogram of a close winding adds to a strand's twist stiffness, as a share of what
# each kilogram of its core gives. Fitted to one string: Bavu, Smith and Wolfe (arXiv
# physics/0505059) measured a steel bass string in three steel windings, 1.5 mN m² in bending
# and 3.1 mN m² in twist. The mass is read as 20.2 g/m, where the paper prints 2020.
SERVING = .226


def served_twist(core, core_mass, serving_mass):
    """Small-motion twist stiffness of a core under close windings that grip each other."""
    return core*(1+SERVING*serving_mass/core_mass)


def pinned_frequencies(length, load, bending, line_mass, count):
    """Transverse angular frequencies of a uniform pinned span in rad/s.

    Tensioned Euler-Bernoulli beam. Includes a flexible line (EI = 0) and
    a simply supported strip (T = 0). Neglect rotary inertia and shear.
    """
    if not (length > 0 and load >= 0 and bending >= 0 and (load > 0 or bending > 0)
            and line_mass > 0 and np.isfinite([length, load, bending, line_mass]).all()
            and isinstance(count, int) and count >= 1):
        raise ValueError("Invalid pinned span or spectral order")
    k = np.arange(1, count+1)*np.pi/length
    return k*np.sqrt((load+bending*k**2)/line_mass)


def moving_support_basis(mass, count, fractions):
    """Pinned sine modes and the two end translations in mass coordinates.

    Fractions locate probes along a uniform span. The integral of each
    mode against an affine end lift gives the corresponding entry of beta.
    """
    stations = np.array(fractions, dtype=float, copy=True)
    if not (np.isfinite(mass) and mass > 0 and isinstance(count, int) and count > 0
            and stations.ndim == 1 and len(stations)
            and np.all((stations >= 0) & (stations <= 1))):
        raise ValueError("Invalid span mass or probe station")
    j = np.arange(1, count+1)
    sine = np.sin(np.pi*j[:, None]*stations)*np.sqrt(2/mass)
    beta = np.sqrt(2*mass)/(np.pi*j)
    return stations, sine, beta, beta*np.where(j%2, 1, -1)


def moving_support_field(basis, coordinates, left, right):
    """Recover vector displacements including affine end motion."""
    x, sine, a, b = basis
    start, end = np.asarray(left), np.asarray(right)
    if not (start.ndim == 1 and end.shape == start.shape
            and coordinates.shape == (len(start), len(a))):
        raise ValueError("Mismatched support and modal coordinates")
    start, end = start[:, None], end[:, None]
    return (coordinates-start*a-end*b) @ sine + start*(1-x)+end*x


def drawn_radius(length, density, young, load, frequency):
    """Flexible branch of the pinned-span dispersion relation at fixed load.

    For a uniform round wire T = a A - b A². Use the rationalized
    smaller root so the negligible-bending limit remains well resolved.
    """
    values = (length, density, young, load, frequency)
    if not (np.isfinite(values).all() and min(values) > 0):
        raise ValueError("Invalid round wire or frequency")
    a = density*(2*length*frequency)**2
    b = young*np.pi/(4*length**2)
    discriminant = a*a-4*b*load
    if discriminant < 0 or not np.isfinite(discriminant):
        raise ValueError("The specified dispersion and load admit no real section")
    area = 2*load/(a+np.sqrt(discriminant))
    return np.sqrt(area/np.pi)


def fibre_section(mass, density, length, count):
    """Area and second moment of identical, freely sliding circular fibres.

    In a tow, brush or unbonded strand each fibre bends about its own
    centroid. Bonded laminates require the parallel-axis term instead.
    """
    values = (mass, density, length, count)
    if not (np.isfinite(values).all() and min(values) > 0):
        raise ValueError("Invalid unbonded fibre bundle")
    area = mass/(density*length)
    return area, area**2/(4*np.pi*count)


def point_inertia(length, station, load, line_mass, omega):
    """Mass balancing the two dynamic stiffnesses of a taut fixed-end span.

    SI, angular frequency in rad/s. Ideal point clamp on a taut cable,
    belt or stay. Each adjacent segment exerts T k cot(k d) per metre.
    """
    values = (length, station, load, line_mass, omega)
    if not (np.isfinite(values).all() and min(values) > 0 and station < length):
        raise ValueError("Expected an interior station on a tensile span")
    k = omega*np.sqrt(line_mass/load)
    stiffness = load*k*sum(1/np.tan(k*d) for d in (station, length-station))
    mass = stiffness/omega**2
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("No positive point mass at this station and frequency")
    return mass


@dataclass(frozen=True)
class Alloy:
    density: float
    young: float
    poisson: float
    loss: float
    proof: float
    ultimate: float
    conductivity: float
    heat_capacity: float

    @property
    def shear(self):
        return self.young/(2*(1+self.poisson))

    def tensioned_rod(self, length, diameter, frequency_hz, distance):
        area, mu, ei = circular_section(diameter, self.density, self.young)
        tension = axial_load(length, mu, ei, 2*length*frequency_hz)
        if not 0 < tension < area*min(self.proof,self.ultimate):
            raise ValueError(f"Rod at {frequency_hz:g} Hz needs {tension/area/1e6:.1f} MPa")
        twist = np.sqrt(self.shear/self.density)
        # Dilution of flexural loss by the conservative preload is
        # computed by the dispersive waveguide, with separate air drag.
        return [length, tension, mu, ei, 0., self.loss, distance,
                twist/(2*length), .5*mu*twist, 1/self.loss]

    def wrapped_rod(self, length, load, stress, frequency_hz, distance, *, friction, bending_loss, twist_quality):
        """A core at a chosen stress under one close layer of round wire of the same metal.

        A weighted overhead line, a hoist rope under its serving, a bass
        string. The core alone carries the load and resists bending. The wire
        adds mass and, by the grip between its turns, a measured share of
        twist stiffness (served_twist). The turns rub. That loss is the
        caller's, from a measured strand. Returns the row of tensioned_rod and
        the outside diameter in m.
        """
        if not (load > 0 and 0 < stress < min(self.proof, self.ultimate)):
            raise ValueError("Expected a positive load and a core below its proof stress")
        area = load/stress
        radius = np.sqrt(area/np.pi)
        rigidity = circular_rigidity(radius, self.young)
        mu = distributed_mass(length, load, rigidity, 2*length*frequency_hz)
        spare = mu-self.density*area
        if spare <= 0:
            raise ValueError("The core alone is too heavy for this load and frequency")
        # One turn advances by one wire diameter d on a helix of radius r + d/2.
        def layer(d):
            return self.density*np.pi*d/4*np.hypot(2*np.pi*(radius+d/2), d)
        wire = brentq(lambda d: layer(d)-spare, 0., np.sqrt(spare/self.density))
        outside = radius+wire
        inertia = .5*self.density*area*radius**2+spare*((radius+wire/2)**2+.75*(wire/2)**2)
        core = self.shear*np.pi*radius**4/2
        twist = np.sqrt(served_twist(core, self.density*area, spare)/inertia)
        return ([length, load, mu, rigidity, friction, bending_loss, distance,
                 twist/(2*length), inertia*twist/outside**2, twist_quality], 2*outside)


def properties(pack, root=MATDB):
    path = root/pack/"properties.tsv"
    rows = [line.split("\t") for line in path.read_text().splitlines()]
    values = {r[3]: (float(r[4]), r[5]) for r in rows if r[0] == "scalar"}
    def get(key, unit):
        value, actual = values[key]
        if actual != unit or not np.isfinite(value):
            raise ValueError(f"Invalid {key} in {path}")
        return value
    return get


def hill_average(volumes, moduli):
    """Midway between equal strain and equal stress in a solid of several grains.

    A casting alloy, a rock or a filled polymer. The two limits bound every
    isotropic mixture whose grains keep their own moduli.
    """
    v, m = np.asarray(volumes, dtype=float), np.asarray(moduli, dtype=float)
    if not (v.shape == m.shape and v.ndim == 1 and np.isfinite([v, m]).all()
            and (v >= 0).all() and v.sum() > 0 and (m > 0).all()):
        raise ValueError("Expected a volume and a positive modulus for each constituent")
    v = v/v.sum()
    return (v @ m + 1/(v @ (1/m)))/2


def yellow_gold(material=Alloy):
    get = properties("gold-14k-px0314")
    return material(get("density","kg/m^3"), get("young_modulus","Pa"),
                 get("poisson_ratio","1"), get("loss_factor","1"),
                 get("yield_strength_cold_worked","Pa"), get("tensile_strength_cold_worked","Pa"),
                 get("thermal_conductivity","W/m/K"), get("specific_heat_capacity","J/kg/K"))


def shielded_effusivity(metal, coating="rosin-smith-woodhouse-jmps2000"):
    """Coated substrate effusivity in W s^0.5/(m² K), Woodhouse (2003), §2.1."""
    get = properties(coating)
    film = get("density","kg/m^3")*get("thermal_conductivity","W/m/K")*get("specific_heat_capacity","J/kg/K")
    wire = metal.density*metal.conductivity*metal.heat_capacity
    # The transferred rosin shields the metal. Use the geometric mean
    # of their effusivities, each sqrt(k rho c), as a contact estimate.
    return (film*wire)**.25


def forms(xyz, faces, thickness, displacement, metal):
    """Consistent triangle mass, plane stress and linear dihedral bending.

    The admissible displacements include the original tied joints. Only
    those kinematics survive. The dry frequencies, inertia, anisotropy
    and damping of the original material are not used in these forms.
    """
    a,b,c = faces.T
    x = xyz[b]-xyz[a]
    y = xyz[c]-xyz[a]
    normal = np.cross(x,y)
    twice = np.linalg.norm(normal,axis=1)
    normal /= twice[:,None]
    length = np.linalg.norm(x,axis=1)
    e = x/length[:,None]
    f = np.cross(normal,e)
    dot = lambda u,v: np.einsum("ij,ij->i",u,v)
    project = lambda u,v: np.einsum("ijk,ij->ik",u,v)
    dx = (displacement[b]-displacement[a])/length[:,None,None]
    dy = (displacement[c]-displacement[a]-dot(y,e)[:,None,None]*dx)
    dy *= (length/twice)[:,None,None]
    xx, yy = project(dx,e), project(dy,f)
    shear = project(dx,f)+project(dy,e)
    weight = thickness*twice/2
    gram = lambda r,w: r.T @ (r*w[:,None])
    stiffness = metal.young/(1-metal.poisson**2)*(
        metal.poisson*gram(xx+yy, weight)+(1-metal.poisson)*(
            gram(xx,weight)+gram(yy,weight)+.5*gram(shear,weight)))
    # Linear interpolation gives A/6 on the diagonal and A/12 off it.
    nodal = np.bincount(faces.ravel(),np.repeat(weight,3), minlength=len(xyz))
    mass = np.zeros_like(stiffness)
    for u in displacement.transpose(1,0,2):
        mass += gram(u,nodal)+gram(u[a]+u[b]+u[c],weight)
    mass *= metal.density/12

    # Change in signed dihedral is the difference of the rotations
    # about the common edge. Integrate over the centroid-to-edge strips.
    edge = np.sort(np.stack((faces,np.roll(faces,-1,axis=1)),axis=2).reshape(-1,2))
    order = np.lexsort(edge.T)
    first = np.flatnonzero(np.all(edge[order[1:]]==edge[order[:-1]],axis=1))
    i,j = order[first]//3,order[first+1]//3
    start,stop = edge[order[first]].T
    axis = xyz[stop]-xyz[start]
    span = np.linalg.norm(axis,axis=1)
    axis /= span[:,None]
    rx,ry = project(dy,normal),-project(dx,normal)
    def angle(k):
        return dot(e[k],axis)[:,None]*rx[k]+dot(f[k],axis)[:,None]*ry[k]
    rigidity = metal.young*thickness**3/(12*(1-metal.poisson**2))
    stiffness += gram(angle(i)-angle(j),3*span**2/(twice[i]/rigidity[i]+twice[j]/rigidity[j]))
    return stiffness,mass


TAPER = "nodal_thickness_mm_"


def plate_thickness(source):
    """Mean thickness of each triangle [m] of a part of a shell assembly, as a function of (part, triangles).

    A carved or tapered part lists its depth at every node, any other part has one gauge.
    """
    rows = [r for r in map(str.split, source.decode().splitlines()) if r]
    gauge = {r[1]: float(r[3]) for r in rows if r[0] == "component"}
    tapered = {r[1].removeprefix(TAPER): np.array(r[2:], float)/1000 for r in rows
               if r[0] == "meta" and r[1].startswith(TAPER)}
    return lambda name, tri: (tapered[name][tri].mean(axis=1) if name in tapered
                              else np.full(len(tri), gauge[name]))


def substitute(wet, vectors, geometry, source, metal):
    """Recompute the generalized eigenproblem, retaining one physical air spring."""
    size = len(wet)-1
    thickness = plate_thickness(source)
    plates = {}
    offset = 0
    for name, nodes, tri, _ in geometry:
        end = offset+3*size*len(nodes)
        u = vectors[offset:end].reshape(size,len(nodes),3).transpose(1,2,0)
        plates.setdefault(name.split("-")[0],[]).append((nodes[:,:3],tri,u,thickness(name,tri)))
        offset = end
    k,m = np.zeros((2,size,size))
    for group in plates.values():
        parts,faces,motion,depth = [],[],[],[]
        for points,tri,u,t in group:
            faces.append(tri+sum(map(len,parts)))
            parts.append(points)
            motion.append(u)
            depth.append(t)
        points,index,ids = np.unique(np.vstack(parts),axis=0,return_index=True,return_inverse=True)
        triangles = ids.ravel()[np.vstack(faces)]
        dk,dm = forms(points,triangles,np.concatenate(depth),np.vstack(motion)[index],metal)
        k += dk
        m += dm
    # Exclude the drilling-only directions that have no translational mass.
    values,base = eigh(m)
    keep = values > values[-1]*1e-12
    q = base[:,keep]/np.sqrt(values[keep])
    # Recover only the original volume functional and flanged air mass.
    flow = wet[:,2]
    plug = flow/np.linalg.norm(flow)
    spring = (wet[:,0]**2*plug)/np.linalg.norm(wet[:,0]*plug)
    g = np.r_[spring @ wet[:,3:] @ q, spring @ plug]
    dry = q.T @ k @ q
    coupled = np.pad(dry,((0,1),(0,1)))+np.outer(g,g)
    lam,v = eigh(coupled)
    if not np.all(lam > 0):
        raise ValueError("Unrestrained metal shell")
    w = np.sqrt(lam)
    loss = metal.loss*np.sum(v[:-1]*(dry @ v[:-1]),axis=0)/w
    return np.column_stack((w,loss,np.linalg.norm(flow)*v[-1],(q @ v[:-1]).T))
