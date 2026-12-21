"""Mass-normalized vented enclosures assembled from panels and a homogeneous fluid.

Suitable for a machine housing, a vented tank or a pressure-transducer box.
Each panel contributes its signed flux ports in boundary order. A circular
opening has one uniform piston coordinate. The exterior is a reduced
potential field and losses are evaluated in weak perturbation theory.
"""
from typing import NamedTuple

import numpy as np
from scipy.linalg import block_diag, eigh

from enclosed_fluid import AIR, Fluid, bore_loss, compression_form, standing_waves, wall_forms, wall_loss
from radiating_surface import Exterior, half_space_inertance, patches, radiation_loss


class Boundary(NamedTuple):
    xyz: np.ndarray
    exterior: Exterior
    acoustic: np.ndarray
    pressure: np.ndarray
    wall: tuple
    shares: np.ndarray
    interior_inertance: float
    radius: float
    fluid: Fluid


class Response(NamedTuple):
    omega: np.ndarray
    damping: np.ndarray
    mobility: np.ndarray
    probes: np.ndarray
    compression: np.ndarray
    piston: np.ndarray
    pressure: np.ndarray
    shapes: np.ndarray
    flux: np.ndarray  # outward surface flow per unit modal velocity, including the aperture


def disk_quadrature(centre, radius, radial, circumferential):
    """Uniform piston in the xy plane. Area measure is uniform in r²."""
    if not (radius>0 and radial>0 and circumferential>=3):
        raise ValueError("Invalid aperture")
    r,w=np.polynomial.legendre.leggauss(radial)
    theta=np.pi*np.arange(circumferential)/(circumferential/2)
    xy=centre[:2]+np.sqrt((r+1)/2)[:,None,None]*radius*np.stack([np.cos(theta),np.sin(theta)],axis=1)
    shares=np.repeat(.5*w/len(theta),len(theta))
    return np.column_stack((xy.reshape(-1,2),np.full(len(shares),centre[2]))),shares


def boundary(panels, floor, opening, radius, poles, *, clearance, cutoff,
             slices=5, radial=6, circumferential=24, axes=(1,2,0), fluid=AIR):
    """Closed skin with a sampled lower graph and one planar vent in its lid.

    The panels are ordered so that any rigid patches follow the moving skins.
    The axes tuple puts the least-resolved dimension second for pressure Ritz.
    """
    walls,points,normals=[],[],[]
    for nodes,faces in panels:
        walls.append(faces+sum(map(len,points)))
        points.append(nodes[:,:3])
        normals.append(patches(nodes,faces))
    hole,shares=disk_quadrature(opening,radius,radial,circumferential)
    area=np.pi*radius**2
    xyz=np.vstack([*points,hole])
    areas=np.vstack([*normals,area*shares[:,None]*[0,0,1]])
    x,y,z=floor.xyz.T
    if not (np.all(z<opening[2]) and clearance>0 and slices>=2 and sorted(axes)==[0,1,2]):
        raise ValueError("Invalid depth, interior clearance or pressure quadrature")
    t,w=np.polynomial.legendre.leggauss(slices)
    q=np.column_stack((x.repeat(slices),y.repeat(slices),
                       (opening[2]+np.outer(z-opening[2],(t+1)/2)).ravel()))
    volume=np.outer((opening[2]-z)*floor.weights,w/2).ravel()
    omega,psi=standing_waves(q[:,axes],volume,xyz[:,axes],matched=True,limit=cutoff,fluid=fluid)
    forms=wall_forms(xyz,np.vstack(walls),np.vstack([np.ones(len(xyz)),psi]))
    inside=half_space_inertance(hole[:,:2],shares,fluid.density,cutoff)
    surface=Exterior.from_interior(xyz,areas,poles,fluid.speed,clearance)
    return Boundary(xyz,surface,omega,psi,forms,shares,inside,radius,fluid)


def reduce_cavity(skins, cavity, *, volume, depth, origin, receivers, rate,
                  low_modes, retained, upper_hz, visible, driven=0,
                  structural_loss=None, loss_reference=None):
    """Solve the coupled eigenproblem, then retain modes visible to the load.

    The aperture carries the flanged correction at both ends. Replace only
    its resolved interior mass. The exterior correction omits the matching
    piston self term and keeps mutual terms between piston and skins.
    """
    if not (0 <= driven < len(skins) and volume > 0 and depth >= 0 and retained>0
            and 0 <= low_modes <= retained and 0 <= visible <= retained and rate>0):
        raise ValueError("Invalid enclosure dimensions, driver or reduction budget")
    xyz,surface,acoustic,trace,forms,shares,inside,radius,medium=cavity
    rho,c=medium.density,medium.speed
    xyz=xyz-origin
    area=np.pi*radius**2
    mass=rho*area*(depth+16*radius/(3*np.pi))-area**2*inside
    if not mass>0:
        raise ValueError("The resolved interior exhausts the available piston inertia")
    flux=block_diag(*(s.weights[:,None]*s.shapes for s in skins))
    skin=len(flux)
    if skin+len(shares)>len(xyz):
        raise ValueError("Moving surface extends beyond the boundary")
    if not np.array_equal(np.vstack([s.xyz for s in skins]),cavity.xyz[:skin]):
        raise ValueError("Panel coordinates and flux rows must have the same boundary order")
    flux=np.pad(flux,((0,len(xyz)-skin),(0,1)))
    flux[-len(shares):,-1]=area*shares/np.sqrt(mass)
    v=flux.sum(0)
    squared=np.concatenate([*(s.squared for s in skins),[0.]])
    spring=rho*c*c/volume
    stiffness,strain=compression_form(squared,flux,acoustic,trace,np.sqrt(spring))
    stiffness[:len(v),:len(v)]+=spring*np.outer(v,v)
    eig,turn=eigh(stiffness)
    start=sum(len(s.squared) for s in skins[:driven])
    face=skins[driven]
    driven_modes=slice(start,start+len(face.squared))
    mobility=face.ports@turn[driven_modes]
    candidates=np.flatnonzero((np.arange(len(eig))>=low_modes)&(eig<(2*np.pi*upper_hz)**2))
    count=retained-low_modes
    if len(candidates)<count or len(eig)<retained or eig[0]<=0:
        raise ValueError("Insufficient resolved positive modes for this reduction")
    order=np.argsort(np.sum(mobility[:,candidates]**2,axis=0))
    keep=np.r_[np.arange(low_modes),np.sort(candidates[order[len(order)-count:]])]
    turn=turn[:,keep]
    flow=flux@turn[:len(v)]
    w=np.sqrt(eig[keep])
    inertia=surface.coupled_inertia(w,flow,rho,skin,reference=np.eye(len(w)))
    values,rotation=eigh(np.diag(w*w),inertia)
    turn=turn@rotation
    wall=turn[:len(v)]
    w=np.sqrt(values)
    loss=block_diag(*(s.damping for s in skins),[[0]])
    damping=np.sum(wall*(loss@wall),axis=0)
    if structural_loss is not None:
        if not (structural_loss>=0 and loss_reference is None):
            raise ValueError("Invalid or ambiguous structural damping")
        dry=np.diag(np.r_[squared,np.zeros_like(acoustic)])
        damping+=structural_loss*np.diag(turn.T@dry@turn)/w
    elif loss_reference is not None:
        # Invert storage of eta_ij Q_ij / omega_ref in a viscosity card.
        if not loss_reference>0:
            raise ValueError("Nonpositive loss reference frequency")
        damping*=loss_reference/w
    pressure=np.vstack([np.sqrt(spring)*(v@wall),strain@turn])
    rates=wall_loss(w,pressure,*forms,volume,medium)
    rates+=bore_loss(w,wall[-1]*area/np.sqrt(mass),depth,[(2*np.pi*radius,area,1)],medium)
    if not np.all((rates>=0)&(rates<.05*w)):
        raise ValueError("Wall load outside weak perturbation range")
    damping+=rates
    w-=rates/2
    flow=flux@wall
    damping+=radiation_loss(w,xyz,flow,surface=surface,fluid=medium,rate=rate)
    probes=list(surface.pressure_per_acceleration(w,flow,xyz,receivers,rho))
    offset=sum(len(s.xyz) for s in skins[:driven])
    local=trace[:,offset:offset+len(face.xyz)]
    air=-np.sqrt(spring)*(pressure[0,:visible]+local.T@pressure[1:,:visible])
    return Response(w,damping,face.ports@turn[driven_modes],np.asarray(probes),
                    spring*(v@wall)/w,wall[-1]/np.sqrt(mass),air,
                    face.shapes@turn[driven_modes,:visible],flow)
