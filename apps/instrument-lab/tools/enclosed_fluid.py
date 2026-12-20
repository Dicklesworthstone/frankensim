"""Neumann pressure modes and reciprocal wall work in an irregular cavity.

Development-time projection for vented tanks, equipment housings and
air-backed panels. The fluid is homogeneous, quiescent and compressible.
Wall perturbations assume a thin, linear thermoviscous boundary layer.
"""
from dataclasses import dataclass

import numpy as np
from scipy import special
from scipy.linalg import eigh


@dataclass(frozen=True)
class Fluid:
    density: float                # kg/m³
    speed: float                  # m/s
    viscosity: float              # Pa s
    conductivity: float           # W/(m K)
    specific_heat: float          # J/(kg K)
    thermal_ratio: float          # Cp/Cv - 1

    def __post_init__(self):
        values = (self.density, self.speed, self.viscosity, self.conductivity,
                  self.specific_heat, self.thermal_ratio)
        if not (np.all(np.isfinite(values)) and min(values) >= 0
                and min(self.density, self.speed, self.specific_heat) > 0):
            raise ValueError("Invalid homogeneous fluid")


# Gas state from the native render at 293.15 K and 101325 Pa.
AIR = Fluid(1.2041474027085484, 343.2239003386122, 1.813e-5, .0257, 1005., .4)
CAVITY_LIMIT = 2*np.pi*2000/AIR.speed


def cylinder_impedance(radius, omega, rho, viscosity):
    """Unconfined transverse force per length per velocity in Pa s.

    Offline frequency samples of fs-couple::air_path::cylinder's no-slip
    Stokes continuum. The scaled Bessel functions cancel the common
    exponential at high frequencies. Do not add a second air load to
    a section whose measured losses already include this fluid.
    """
    omega = np.asarray(omega)
    if not (np.isfinite([radius, rho, viscosity]).all() and min(radius, rho, viscosity) > 0
            and np.all(np.isfinite(omega) & (omega > 0))):
        raise ValueError("Expected a round section, viscous fluid and positive frequencies")
    z = radius*np.sqrt(1j*omega*rho/viscosity)
    return np.pi*viscosity*(z*z+4*z*special.kve(1,z)/special.kve(0,z))


def standing_waves(points, weights, boundary, *, matched=False, limit=None, fluid=AIR,
                   degree=None, height=None):
    """Rigid Neumann pressure modes by Rayleigh-Ritz on the irregular air domain."""
    lo, hi = points.min(0), points.max(0)
    if degree is None:
        degree = 20 if matched else 10
    if height is None:
        height = 5 if matched else 4
    if limit is None:
        limit = 2*np.pi*(2000 if matched else 1250)/fluid.speed
    if not (degree >= 1 and height >= 1 and np.all(hi > lo) and np.all(weights > 0)
            and np.isfinite(limit) and limit > 0):
        raise ValueError("Unresolved pressure quadrature or wavenumber")
    orders = [(i,j,k) for i in range(degree+1) for j in range(height)
              for k in range(degree+1) if 1.5*i+2*j+k <= degree]
    def basis_at(xyz, derivative=-1):
        scaled = (2*xyz-lo-hi)/(hi-lo)
        products = np.ones((len(orders), len(xyz)))
        for axis, indices in enumerate(zip(*orders)):
            n = max(indices)
            values = np.polynomial.legendre.legvander(scaled[:, axis], n)
            if axis == derivative:
                diff = np.polynomial.legendre.legder(np.eye(n+1))
                values = values[:, :-1] @ diff * (2/(hi-lo)[axis])
            products *= values[:, indices].T
        return products
    def gram(axis):
        f = basis_at(points, axis)*np.sqrt(weights/weights.sum())
        return f @ f.T
    values, vectors = eigh(sum(gram(i) for i in range(3)), gram(-1))
    # The constant mode is already represented by the shell's air
    # spring. Keep only spatial waves resolved by the basis.
    select = (values > 1e-5) & (values <= limit**2)
    return fluid.speed*np.sqrt(values[select]), vectors[:, select].T @ basis_at(boundary)


def wall_forms(xyz, faces, shapes):
    """Boundary mass and tangential gradient forms of the pressure basis.

    Linear shape functions on each shell triangle. A constant field stores
    heat at the wall but has identically zero tangential shear.
    """
    a,b,c = faces.T
    e,f = xyz[b]-xyz[a], xyz[c]-xyz[a]
    area = np.linalg.norm(np.cross(e,f),axis=1)/2
    if not np.all(area>0):
        raise ValueError("Degenerate wall face")
    u,v,z = shapes[:,a],shapes[:,b],shapes[:,c]
    mass = sum((p*(area/12)) @ p.T for p in (u,v,z,u+v+z))
    dv,dz = v-u,z-u
    shear = np.zeros_like(mass)
    for es,fs in zip(e.T,f.T):
        gradient = (dv*fs-dz*es)/(2*np.sqrt(area))
        shear += gradient @ gradient.T
    return mass,shear


def wall_loss(omega, pressure, mass, shear, volume, fluid=AIR):
    """First-order diagonal perturbation from fs-feec's Wentzell wall form.

    pressure maps mass-normalized coordinates to the compression modes
    in sqrt(J). Stationary smooth walls, isothermal thin-layer limit.
    """
    viscous = np.sqrt(2*fluid.viscosity/(fluid.density*omega))
    thermal = np.sqrt(2*fluid.conductivity/(fluid.density*fluid.specific_heat*omega))
    square = lambda form: np.sum(pressure*(form @ pressure),axis=0)
    return (fluid.thermal_ratio*thermal*square(mass)
            + viscous*(fluid.speed/omega)**2*square(shear))/(2*omega*volume)


def uniform_compression(w, neck):
    # In the original wet basis the plug has zero structural stiffness.
    # K e = g (g.T e) for plug direction e, hence g including its sign.
    return w*w*neck/np.linalg.norm(w*neck)


def bore_loss(omega, neck, depth, throats, fluid=AIR):
    """Oscillating Stokes layer on each bore. The sidewall speed jump
    is the local plug speed, flow share times volume velocity over area.
    """
    drag = np.sqrt(fluid.density*fluid.viscosity*omega/2)
    return drag*neck**2*depth*sum(p*(share/area)**2 for p,area,share in throats)


def compression_form(squared, flux, acoustic, shapes, scale):
    """Reciprocal block for mass-normalized solids and nonuniform fluid modes.

    Compression per coordinate is the scaled swept volume plus the interior
    displacement times its angular frequency. Energy is half its norm squared.
    scale = c sqrt(rho/V). The transpose returns the pressure reaction.
    The caller supplies uniform compression once, either in the dry diagonal
    (an already coupled basis) or as an additional rank-one stiffness.
    """
    if not (scale > 0 and np.isfinite(scale) and np.all(squared >= 0)
            and flux.shape[1] == len(squared)):
        raise ValueError("Inconsistent compliance or boundary flux")
    links = scale*(shapes @ flux)
    g = np.column_stack((links, np.diag(acoustic)))
    return np.diag(np.r_[squared, np.zeros(len(acoustic))])+g.T @ g, g


def couple_air(w, solid, ports, flux, neck, acoustic, shapes, volume, supports=(), cavity=None,
               resolved_end=0., *, fluid=AIR):
    k, g = compression_form(w**2, flux, acoustic, shapes, fluid.speed*np.sqrt(fluid.density/volume))
    if cavity is not None:
        uniform,ratio,mass,shear,depth,throats = cavity
        k[:len(w),:len(w)] += (ratio-1)*np.outer(uniform,uniform)
    for trace, stiffness, _ in supports:
        k[:len(w),:len(w)] += stiffness*np.outer(trace,trace)
    # The aperture solve included two infinite half-spaces. Replace
    # just the resolved part of its INNER end by the actual cavity
    # waves. Unresolved flow, bore and outer end stay in the plug.
    if not 0 <= resolved_end*(neck @ neck) < 1:
        raise ValueError("Resolved air exhausts the available plug inertia")
    if resolved_end:
        inertia = np.eye(len(k))
        inertia[:len(w),:len(w)] -= resolved_end*np.outer(neck,neck)
        values, vectors = eigh(k,inertia,driver="gvd")
    else:
        values, vectors = np.linalg.eigh(k)
    if not np.all(values > 0):
        raise ValueError("Nonpositive coupled stiffness")
    omega = np.sqrt(values)
    rotation = vectors[:len(w)]
    loss = (w*solid) @ (rotation**2) / omega
    for trace, _, damping in supports:
        loss += damping*(trace @ rotation)**2
    if cavity is not None:
        pressure = np.vstack((np.sqrt(ratio)*(uniform @ rotation), g @ vectors))
        rate = wall_loss(omega, pressure, mass, shear, volume, fluid)
        rate += bore_loss(omega, neck @ rotation, depth, throats, fluid)
        if np.any((rate < 0) | (rate > .05*omega)):
            raise ValueError("Wall load outside weak perturbation range")
        # Equal resistive and reactive parts. Retain the first-order
        # negative frequency shift as well as the added loss rate.
        omega = omega-rate/2
        loss += rate
    return omega, loss, rotation.T @ ports, flux @ rotation, neck @ rotation
