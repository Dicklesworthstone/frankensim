"""Offline Rayleigh-Ritz substitution of an isotropic solid for every shell part."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from cello_receiver import LAB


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

    def wire(self, length, diameter, midi, distance):
        area = np.pi*diameter**2/4
        mu = self.density*area
        ei = self.young*area*diameter**2/16
        f = 440.*2**((midi-69)/12)
        tension = mu*(2*length*f)**2-ei*(np.pi/length)**2
        if not 0 < tension < area*min(self.proof,self.ultimate):
            raise ValueError(f"Wire at MIDI {midi} needs {tension/area/1e6:.1f} MPa")
        twist = np.sqrt(self.shear/self.density)
        # Dilution of flexural loss by the conservative preload is
        # computed by the dispersive waveguide, with separate air drag.
        return [length, tension, mu, ei, 0., self.loss, distance,
                twist/(2*length), .5*mu*twist, 1/self.loss]


def properties(pack):
    path = LAB.parents[1]/"data/matdb/seed-v1"/pack/"properties.tsv"
    rows = [line.split("\t") for line in path.read_text().splitlines()]
    values = {r[3]: (float(r[4]), r[5]) for r in rows if r[0] == "scalar"}
    def get(key, unit):
        value, actual = values[key]
        if actual != unit or not np.isfinite(value):
            raise ValueError(f"Invalid {key} in {path}")
        return value
    return get


def yellow_gold():
    get = properties("gold-14k-px0314")
    return Alloy(get("density","kg/m^3"), get("young_modulus","Pa"),
                 get("poisson_ratio","1"), get("loss_factor","1"),
                 get("yield_strength_cold_worked","Pa"), get("tensile_strength_cold_worked","Pa"),
                 get("thermal_conductivity","W/m/K"), get("specific_heat_capacity","J/kg/K"))


def shielded_effusivity(metal):
    """String side of the contact, W s^0.5/(m² K). See Woodhouse (2003), §2.1."""
    get = properties("rosin-smith-woodhouse-jmps2000")
    rosin = get("density","kg/m^3")*get("thermal_conductivity","W/m/K")*get("specific_heat_capacity","J/kg/K")
    wire = metal.density*metal.conductivity*metal.heat_capacity
    # The transferred rosin shields the metal. Use the geometric mean
    # of their effusivities, each sqrt(k rho c), as a contact estimate.
    return (rosin*wire)**.25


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


def substitute(wet, vectors, geometry, source, metal):
    """Recompute the generalized eigenproblem, retaining one physical air spring."""
    size = len(wet)-1
    thickness = {r[1]:float(r[3]) for r in map(str.split,source.decode().splitlines())
                 if r and r[0]=="component"}
    plates = {}
    offset = 0
    for name, nodes, tri, _ in geometry:
        end = offset+3*size*len(nodes)
        u = vectors[offset:end].reshape(size,len(nodes),3).transpose(1,2,0)
        plates.setdefault(name.split("-")[0],[]).append((nodes[:,:3],tri,u,thickness[name]))
        offset = end
    k,m = np.zeros((2,size,size))
    for group in plates.values():
        parts,faces,motion,depth = [],[],[],[]
        for points,tri,u,t in group:
            faces.append(tri+sum(map(len,parts)))
            parts.append(points)
            motion.append(u)
            depth.append(np.full(len(tri),t))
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
