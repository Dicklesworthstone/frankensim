//! Small-strain statics in the reference plane of a flat sheet.
//!
//! Use the same linear triangle and engineering shear as the membrane
//! portion of a shell. Only two physical translations per node enter
//! the solve. There is no fictitious transverse constraint or inertia.
use super::mitc::static_solver::StaticFactor;
use super::{cst_rows, p1_gradient};
use crate::{PlateError, PlateMesh};
use fs_material::sheet::SheetMatrix;
use fs_sparse::{Coo, Csr};

struct Element {
    nodes: [usize; 3],
    area: f64,
    strain: [[f64; 6]; 3],
    resultant: [[f64; 6]; 3],
}

/// One stiffness and support map, reusable for independent load cases.
pub struct PreparedMembrane {
    free: Vec<[Option<usize>; 2]>,
    elements: Vec<Element>,
    stiffness: Csr,
    factor: StaticFactor,
}

/// Fields in the input mesh order, without averaging across interfaces.
#[derive(Debug)]
pub struct MembraneResponse {
    /// Nodal translations in the reference x,y frame.
    pub displacement_m: Vec<[f64; 2]>,
    /// Integrated normal and shear stress [N/m] per triangle, xx, yy, xy.
    pub resultant_n_m: Vec<[f64; 3]>,
    /// Internal force less applied load. Support reaction in constrained
    /// coordinates and the original equilibrium residual in free coordinates.
    pub balance_n: Vec<[f64; 2]>,
}

impl PreparedMembrane {
    /// Prepare the planar problem using the mesh coordinates in metres,
    /// one effective matrix A [N/m] per face in global engineering strain
    /// coordinates [xx, yy, 2xy] and zero-displacement constraints by axis.
    /// The caller owns the mesh size and the computation's cancellation scope.
    ///
    /// # Errors
    /// Refuses invalid geometry, mismatched fields, missing free coordinates,
    /// cancellation or failure of the shell stiffness factorization.
    pub fn prepare(
        mesh: &PlateMesh,
        membrane: &[SheetMatrix],
        fixed: &[[bool; 2]],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, PlateError> {
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        mesh.validate()?;
        if mesh.tris.len() != membrane.len() {
            return Err(PlateError::SectionCount {
                expected: mesh.tris.len(),
                actual: membrane.len(),
            });
        }
        if fixed.len() != mesh.nodes.len() {
            return Err(PlateError::BadConstraint {
                what: "one support mask per node required",
            });
        }
        let mut count = 0;
        let mut free = Vec::with_capacity(fixed.len());
        for (i, mask) in fixed.iter().enumerate() {
            if i % 1024 == 0 && cancelled() {
                return Err(PlateError::Cancelled);
            }
            free.push(mask.map(|locked| {
                (!locked).then(|| {
                    count += 1;
                    count - 1
                })
            }));
        }
        if count == 0 {
            return Err(PlateError::BadConstraint {
                what: "no free membrane translations",
            });
        }
        let mut k = Coo::new(count, count);
        let mut elements = Vec::with_capacity(mesh.tris.len());
        for (index, (&nodes, law)) in mesh.tris.iter().zip(membrane).enumerate() {
            if index % 128 == 0 && cancelled() {
                return Err(PlateError::Cancelled);
            }
            let x = nodes.map(|i| mesh.nodes[i].0);
            let y = nodes.map(|i| mesh.nodes[i].1);
            let det = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
            let area = det / 2.;
            let strain: [[f64; 6]; 3] = cst_rows(p1_gradient(x, y, det));
            let a = law.coefficients();
            let resultant: [[f64; 6]; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|q| a[3 * i + q] * strain[q][j]).sum())
            });
            let dof = |i: usize| free[nodes[i / 2]][i % 2];
            for i in 0..6 {
                let Some(row) = dof(i) else { continue };
                for j in 0..=i {
                    let Some(col) = dof(j) else { continue };
                    let value = area * (0..3).map(|q| strain[q][i] * resultant[q][j]).sum::<f64>();
                    if !value.is_finite() {
                        return Err(PlateError::BadSection {
                            what: "nonfinite in-plane stiffness",
                        });
                    }
                    k.push(row, col, value);
                    if row != col {
                        k.push(col, row, value);
                    }
                }
            }
            elements.push(Element {
                nodes,
                area,
                strain,
                resultant,
            });
        }
        let stiffness = k.assemble();
        let factor = StaticFactor::try_new(&stiffness, &mut cancelled)?;
        Ok(Self {
            free,
            elements,
            stiffness,
            factor,
        })
    }

    /// Solve a load in newtons. A load on a constrained axis goes directly
    /// to the support reaction. The membrane and its factor stay unchanged.
    ///
    /// # Errors
    /// Refuses missing or nonfinite loads, cancellation, failed equilibrium
    /// or an unrepresentable physical response.
    pub fn solve(
        &self,
        force_n: &[[f64; 2]],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<MembraneResponse, PlateError> {
        if cancelled() {
            return Err(PlateError::Cancelled);
        }
        if force_n.len() != self.free.len() {
            return Err(PlateError::StaticSolve {
                what: "one finite in-plane force per node required",
            });
        }
        let mut rhs = vec![0.; self.stiffness.nrows()];
        let mut balance_n = Vec::with_capacity(force_n.len());
        for (node, (dofs, f)) in self.free.iter().zip(force_n).enumerate() {
            if node % 1024 == 0 && cancelled() {
                return Err(PlateError::Cancelled);
            }
            if !f.iter().all(|x| x.is_finite()) {
                return Err(PlateError::StaticSolve {
                    what: "nonfinite membrane load",
                });
            }
            for axis in 0..2 {
                if let Some(i) = dofs[axis] {
                    rhs[i] = f[axis];
                }
            }
            balance_n.push(f.map(|v| -v));
        }
        let u = self
            .factor
            .solve_reduced(&self.stiffness, &rhs, &mut cancelled)?;
        let displacement_m: Vec<_> = self
            .free
            .iter()
            .map(|dofs| dofs.map(|i| i.map_or(0., |j| u[j])))
            .collect();
        let mut resultant_n_m = Vec::with_capacity(self.elements.len());
        for (index, e) in self.elements.iter().enumerate() {
            if index % 128 == 0 && cancelled() {
                return Err(PlateError::Cancelled);
            }
            let local: [f64; 6] = std::array::from_fn(|i| displacement_m[e.nodes[i / 2]][i % 2]);
            let n = e.resultant.map(|row| dot(row, local));
            for i in 0..6 {
                balance_n[e.nodes[i / 2]][i % 2] += e.area * dot(e.strain.map(|r| r[i]), n);
            }
            resultant_n_m.push(n);
        }
        if !balance_n
            .iter()
            .flatten()
            .chain(resultant_n_m.iter().flatten())
            .all(|x| x.is_finite())
        {
            return Err(PlateError::StaticSolve {
                what: "nonfinite membrane response",
            });
        }
        Ok(MembraneResponse {
            displacement_m,
            resultant_n_m,
            balance_n,
        })
    }
}

fn dot<const N: usize>(a: [f64; N], b: [f64; N]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_material::sheet::QuadraticMembrane;

    #[test]
    fn g1_affine_strain_and_rigid_rotation() {
        let x = [0.01, 0.06, 0.02];
        let y = [0.04, 0.07, 0.09];
        let b = cst_rows::<6>(p1_gradient(x, y, 0.0022));
        let mut u = [0.; 6];
        for i in 0..3 {
            u[2 * i] = 0.3 * x[i] - 2. * y[i];
            u[2 * i + 1] = 2. * x[i] - 0.1 * y[i];
        }
        for (row, want) in b.into_iter().zip([0.3, -0.1, 0.]) {
            assert!((dot(row, u) - want).abs() < 1e-12);
        }
    }

    #[test]
    fn g1_tension_coupon_recovers_poisson_contraction_and_support_tractions() {
        let mesh = PlateMesh::rectangle(2., 1., 4, 2);
        let sheet = QuadraticMembrane::new(1e6, 4e5, 0.25, 2e5).unwrap();
        let sections = vec![*sheet.matrix(); mesh.tris.len()];
        // A roller on the left edge and one pin, free transverse contraction.
        let fixed: Vec<_> = mesh
            .nodes
            .iter()
            .map(|&(x, y)| [x == 0., x == 0. && y == 0.])
            .collect();
        let body = PreparedMembrane::prepare(&mesh, &sections, &fixed, || false).unwrap();
        let mut forces = vec![[0.; 2]; mesh.nodes.len()];
        forces[0][1] = -3.; // bypasses the elastic material
        for load in [120., -45., 0.] {
            for (i, &(x, y)) in mesh.nodes.iter().enumerate() {
                if x == 2. {
                    forces[i][0] = load * if y == 0.5 { 0.5 } else { 0.25 };
                }
            }
            let r = body.solve(&forces, || false).unwrap();
            for (i, &(x, y)) in mesh.nodes.iter().enumerate() {
                let [u, v] = r.displacement_m[i];
                let [rx, ry] = r.balance_n[i];
                assert!((u - load * x / 1e6).abs() < 1e-15);
                assert!((v + 0.25 * load * y / 1e6).abs() < 1e-15);
                let weight = if y == 0.5 { 0.5 } else { 0.25 };
                assert!((rx + if x == 0. { load * weight } else { 0. }).abs() < 1e-10);
                assert!((ry + forces[i][1]).abs() < 1e-10);
            }
            for [xx, yy, xy] in r.resultant_n_m {
                assert!((xx - load).abs() + yy.abs() + xy.abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g3_bonded_strip_takes_more_strain_in_its_compliant_half() {
        // Two unit widths in series. Zero transverse coupling permits
        // constant tension and continuous y motion through the seam.
        let mesh = PlateMesh::rectangle(2., 1., 2, 1);
        let soft = SheetMatrix::orthotropic(1e5, 4e5, 0., 1e5).unwrap();
        let stiff = SheetMatrix::orthotropic(4e5, 4e5, 0., 1e5).unwrap();
        let fixed: Vec<_> = mesh.nodes.iter().map(|&(x, _)| [x == 0.; 2]).collect();
        let mut forces = [[0.; 2]; 6];
        forces[2][0] = 5.;
        forces[5][0] = 5.;
        for (layers, seam) in [
            ([soft, soft, stiff, stiff], 1e-4),
            ([stiff, stiff, soft, soft], 2.5e-5),
        ] {
            let body = PreparedMembrane::prepare(&mesh, &layers, &fixed, || false).unwrap();
            let field = body.solve(&forces, || false).unwrap();
            for row in field.displacement_m.chunks_exact(3) {
                assert!((row[1][0] - seam).abs() < 1e-15);
                assert!((row[2][0] - 1.25e-4).abs() < 1e-15);
            }
            for [xx, yy, xy] in field.resultant_n_m {
                assert!((xx - 10.).abs() + yy.abs() + xy.abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g0_refused_loads_leave_the_factor_reusable() {
        let mesh = PlateMesh::rectangle(1., 1., 1, 1);
        let sheet = SheetMatrix::orthotropic(10., 8., 1., 3.).unwrap();
        let fixed = [[true, true], [false, true], [false, false], [false, false]];
        assert!(PreparedMembrane::prepare(&mesh, &[sheet], &fixed, || false).is_err());
        assert!(matches!(
            PreparedMembrane::prepare(&mesh, &[sheet; 2], &fixed, || true),
            Err(PlateError::Cancelled)
        ));
        let body = PreparedMembrane::prepare(&mesh, &[sheet; 2], &fixed, || false).unwrap();
        let mut loads = [[0.; 2]; 4];
        loads[3][1] = 2.;
        let before = body.solve(&loads, || false).unwrap();
        assert!(matches!(
            body.solve(&loads, || true),
            Err(PlateError::Cancelled)
        ));
        assert!(body.solve(&loads[..3], || false).is_err());
        let mut invalid = loads;
        invalid[0][0] = f64::NAN;
        assert!(body.solve(&invalid, || false).is_err());
        assert_eq!(
            before.displacement_m,
            body.solve(&loads, || false).unwrap().displacement_m
        );
    }
}
