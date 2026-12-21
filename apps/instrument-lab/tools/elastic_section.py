"""Scalar beam and wire relations for construction cards, in SI units.

Keep this path usable before the numerical reduction tools are installed.
"""
import math


def axial_load(length, line_mass, bending, phase_speed):
    """Pinned Euler-Bernoulli span, first mode. The caller checks admissibility."""
    if not (length > 0 and line_mass > 0 and bending >= 0 and phase_speed > 0):
        raise ValueError("Invalid span or phase speed")
    return line_mass*phase_speed**2-bending*(math.pi/length)**2


def distributed_mass(length, load, bending, phase_speed):
    """Inverse dispersion relation for a measured positive axial load."""
    if not (length > 0 and load > 0 and bending >= 0 and phase_speed > 0):
        raise ValueError("Invalid tensile span or phase speed")
    return (load+bending*(math.pi/length)**2)/phase_speed**2


def circular_moments(diameter):
    """Area and planar second moment of a solid circle in m² and m⁴."""
    if not (math.isfinite(diameter) and diameter > 0):
        raise ValueError("Invalid circular diameter")
    return math.pi/4*diameter**2, math.pi/64*diameter**4


def circular_section(diameter, density, young):
    if not (diameter > 0 and density > 0 and young > 0):
        raise ValueError("A circular rod requires positive diameter, density and modulus")
    area, _ = circular_moments(diameter)
    return area, density*area, young*area*diameter**2/16


def circular_rigidity(radius, young):
    """EI in N m² of a round section specified by its outer radius."""
    if not (radius > 0 and young > 0):
        raise ValueError("Expected a positive radius and modulus")
    return young*math.pi*radius**4/4


def circular_torsion(bending, poisson):
    """GJ in N m² for an isotropic circular section (J=2I)."""
    if not (math.isfinite(bending) and bending > 0 and -1 < poisson < .5):
        raise ValueError("Invalid bending stiffness or Poisson ratio")
    return bending/(1+poisson)


def rectangular_rigidity(width, depth, young):
    """Bending rigidity about the centroidal width axis, in N m²."""
    if not all(math.isfinite(v) and v > 0 for v in (width, depth, young)):
        raise ValueError("Expected a positive rectangular section and modulus")
    return young*width*depth**3/12
