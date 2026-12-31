"""Ritz updates to the thickness of an orthotropic sheet, in SI units."""
import numpy as np
from scipy.linalg import eigh


def vary_thickness(basis, edges, q, dv, get, grain=(0., 1.)):
    """Reproject a bonded orthotropic sheet after a change of gauge.

    Applications include a tapered cooling fin, a laminated access cover
    and erosion of a duct wall. Each mass-normalized row of basis contains
    angular frequency, damping rate (both 1/s) and any signed observations.
    Per triangle supply edges from vertex zero (two rows in metres), q
    (three vertices, XYZ translations per mode) and the signed change in
    volume dv in m³. Material axis 1 is the unit XY vector grain, axis 2
    lies across it. Use the same SI property card as the original sheet.

    Only translations are available. Update consistent mass, membrane
    stiffness and structural loss, keeping bending and rotary terms fixed.
    """
    along = np.asarray(grain, float)
    if along.shape != (2,) or not np.isclose(along @ along, 1., atol=1e-9):
        raise ValueError("Expected a unit grain direction in the sheet")
    rho = get("density", "kg/m^3")
    # Consistent triangle mass. Integrals of barycentric products
    # are area/6 at the same vertex and area/12 across an edge.
    total = q.sum(axis=1)
    dm = rho/12*(np.einsum("tfcm,tfcn,t->mn", q, q, dv, optimize=True)
                 + np.einsum("tcm,tcn,t->mn", total, total, dv, optimize=True))
    # Strain along and across the grain, engineering shear.
    grad = np.einsum("tab,tbcm->tacm", np.linalg.inv(edges), q[:, 1:, :2]-q[:, :1, :2])
    across = np.array([along[1], -along[0]])

    def part(a, b):
        return np.einsum("a,tacm,c->tm", a, grad, b)

    strain = np.stack((part(along, along), part(across, across),
                       part(across, along)+part(along, across)), axis=1)

    def change(form):
        return np.einsum("tam,ab,tbn,t->mn", strain, form, strain, dv, optimize=True)

    long, radial = (get("young_modulus_"+i, "Pa") for i in "12")
    nu = get("poisson_ratio_12", "1")
    d = 1-nu**2*radial/long
    elastic = np.array([[long/d, nu*radial/d, 0], [nu*radial/d, radial/d, 0],
                        [0, 0, get("shear_modulus_12", "Pa")]])
    viscous = np.array([[get("plane_stress_viscosity_"+"".join(sorted(i+j)), "Pa*s")
                         for j in "126"] for i in "126"])
    loss_form = viscous*get("constant_loss_reference_omega", "rad/s")
    w, loss = basis[:, :2].T
    values, modes = eigh(np.diag(w*w)+change(elastic), np.eye(len(w))+dm)
    if not np.all(values > 0):
        raise ValueError("Unstable sheet projection")
    omega = np.sqrt(values)
    rate = np.diag(modes.T @ (np.diag(w*loss)+change(loss_form)) @ modes)/omega
    if not np.all(rate > 0):
        raise ValueError("Nonpositive structural damping")
    return np.column_stack((omega, rate, modes.T @ basis[:, 2:]))
