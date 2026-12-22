//! Positive inertial loads on a mass-normalized subspace.
//!
//! For physical displacement x, the retained coordinates are q = Φᵀ M x.
//! A row r of R adds kinetic energy (r q̇)²/2. Thus the trial mass is
//! I + Rᵀ R, and the physical update uses the columns of M Φ Rᵀ. This
//! extension adds no inertia to the M-orthogonal complement of Φ.

use crate::{ModePair, eigh_gen_dense};
use fs_exec::CancelGate;
use fs_la::factor::cholesky_cancellable;
use fs_sparse::Csr;

/// The same unloaded pencil and basis serve every trial of the load.
pub struct Projection<'a> {
    k: &'a Csr,
    m: &'a Csr,
    basis: &'a [ModePair],
    mass_images: Vec<Vec<f64>>,
    stiffness: Vec<f64>,
}

/// Commit the mass, physical modes and port transformation together.
pub struct LoadedModes {
    /// The full mass, including the inertial load.
    pub mass: Csr,
    /// Unit-mass modes checked against the loaded physical pencil.
    pub modes: Vec<ModePair>,
    /// Row j expands loaded mode j in the original basis.
    pub axes: Vec<Vec<f64>>,
}

fn poll(gate: &CancelGate) -> Result<(), &'static str> {
    if gate.is_requested() {
        return Err("modal inertia preparation cancelled");
    }
    Ok(())
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}

fn check_rows(rows: &[Vec<f64>], n: usize) -> Result<(), &'static str> {
    if rows.len() > 32
        || rows
            .iter()
            .any(|r| r.len() != n || !r.iter().all(|x| x.is_finite()))
    {
        return Err("invalid inertial load or basis rows");
    }
    Ok(())
}

// The same ordered outer products in reduced and physical coordinates.
fn add_gram(
    mass: &mut [f64],
    rows: &[Vec<f64>],
    n: usize,
    gate: &CancelGate,
) -> Result<(), &'static str> {
    for i in 0..n {
        poll(gate)?;
        for j in 0..=i {
            let value = mass[i * n + j] + rows.iter().map(|r| r[i] * r[j]).sum::<f64>();
            if !value.is_finite() {
                return Err("inertial mass update overflow");
            }
            mass[i * n + j] = value;
            mass[j * n + i] = value;
        }
    }
    Ok(())
}

impl<'a> Projection<'a> {
    pub(crate) fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Project symmetric physical stiffness and positive mass onto the
    /// supplied shapes. The caller owns positivity of the original mass.
    /// Only the shape vectors of the unloaded modes enter this projection.
    ///
    /// # Errors
    /// Refuses cancellation, inconsistent dimensions, more than 2048 physical
    /// DOFs or 32 modes, nonfinite or asymmetric matrices, and a basis whose
    /// mass Gram matrix differs from identity by more than 1e-8 per entry.
    pub fn new(
        k: &'a Csr,
        m: &'a Csr,
        basis: &'a [ModePair],
        gate: &CancelGate,
    ) -> Result<Self, &'static str> {
        poll(gate)?;
        let (n, d) = (basis.len(), m.nrows());
        if !(1..=32).contains(&n)
            || !(n..=2048).contains(&d)
            || k.nrows() != d
            || k.ncols() != d
            || m.ncols() != d
            || basis.iter().any(|v| v.phi.len() != d)
        {
            return Err("invalid inertial projection dimensions");
        }
        for matrix in [k, m] {
            for i in 0..d {
                poll(gate)?;
                let (cols, values) = matrix.row(i);
                if cols
                    .iter()
                    .zip(values)
                    .any(|(&j, &v)| !v.is_finite() || v != matrix.get(j, i))
                {
                    return Err("inertial projection needs finite symmetric matrices");
                }
            }
        }
        let mut mass_images = Vec::with_capacity(n);
        let mut stiffness = vec![0.; n * n];
        let mut force = vec![0.; d];
        for (i, mode) in basis.iter().enumerate() {
            poll(gate)?;
            let mut image = vec![0.; d];
            m.spmv(&mode.phi, &mut image);
            k.spmv(&mode.phi, &mut force);
            for j in 0..=i {
                let gram = dot(&basis[j].phi, &image);
                let value = dot(&basis[j].phi, &force);
                if !value.is_finite()
                    || !gram.is_finite()
                    || (gram - if i == j { 1. } else { 0. }).abs() > 1e-8
                {
                    return Err("invalid mass-normalized trial space");
                }
                stiffness[i * n + j] = value;
                stiffness[j * n + i] = value;
            }
            mass_images.push(image);
        }
        Ok(Self {
            k,
            m,
            basis,
            mass_images,
            stiffness,
        })
    }

    /// Solve the small positive-frequency pencil for up to 32 load rows.
    /// For an attached mass m, one row is √m times the modal velocity
    /// at the attachment. Use the relative velocity for a two-terminal load.
    /// These are Ritz modes in reduced coordinates. Call [Self::lift] before
    /// relying on the residuals in physical coordinates.
    ///
    /// # Errors
    /// Refuses cancellation, invalid rows, overflow, a failed eigensolve,
    /// nonpositive eigenvalues or relative reduced residual above 1e-8.
    pub fn trial(
        &self,
        rows: &[Vec<f64>],
        gate: &CancelGate,
    ) -> Result<Vec<ModePair>, &'static str> {
        poll(gate)?;
        let n = self.basis.len();
        check_rows(rows, n)?;
        // Preserve signed off-diagonal zeros when adding the Gram entries.
        let mut mass = vec![-0.; n * n];
        for i in 0..n {
            mass[i * n + i] = 1.;
        }
        add_gram(&mut mass, rows, n, gate)?;
        let modes =
            eigh_gen_dense(&self.stiffness, &mass, n).map_err(|_| "failed inertial trial solve")?;
        poll(gate)?;
        if modes.iter().any(|v| {
            !v.lambda.is_finite()
                || v.lambda <= 0.
                || !v.residual.is_finite()
                || v.residual > 1e-8 * v.lambda
        }) {
            return Err("invalid loaded trial mode");
        }
        Ok(modes)
    }

    /// Lift a complete set of trial axes to the physical coordinates.
    /// The caller can orient a repeated eigenspace before this step.
    /// Axes and shapes receive the same final mass normalization.
    ///
    /// # Errors
    /// Refuses cancellation, invalid inputs, nonpositive mass or frequencies,
    /// loss of orthogonality above 1e-8, or a physical residual in the
    /// inverse loaded mass norm above 1e-6 times the eigenvalue.
    pub fn lift(
        &self,
        rows: &[Vec<f64>],
        mut axes: Vec<Vec<f64>>,
        gate: &CancelGate,
    ) -> Result<LoadedModes, &'static str> {
        poll(gate)?;
        let (d, n) = (self.m.nrows(), self.basis.len());
        if axes.len() != n {
            return Err("incomplete trial basis");
        }
        check_rows(rows, n)?;
        check_rows(&axes, n)?;
        let mut physical = Vec::with_capacity(rows.len());
        for row in rows {
            poll(gate)?;
            physical.push(
                (0..d)
                    .map(|i| {
                        self.mass_images
                            .iter()
                            .zip(row)
                            .map(|(column, r)| column[i] * r)
                            .sum()
                    })
                    .collect(),
            );
        }
        let mut dense = self.m.to_dense();
        add_gram(&mut dense, &physical, d, gate)?;
        let factor =
            cholesky_cancellable(&dense, d, &mut || gate.is_requested()).map_err(|_| {
                if gate.is_requested() {
                    "modal inertia preparation cancelled"
                } else {
                    "loaded mass factorization failed"
                }
            })?;
        let (mut starts, mut cols, mut vals) = (vec![0], Vec::new(), Vec::new());
        for row in dense.chunks_exact(d) {
            poll(gate)?;
            for (j, &v) in row.iter().enumerate() {
                if v != 0. {
                    cols.push(j);
                    vals.push(v);
                }
            }
            starts.push(cols.len());
        }
        let mass = Csr::from_parts(d, d, starts, cols, vals);
        let mut modes: Vec<ModePair> = Vec::with_capacity(n);
        let (mut momentum, mut force) = (vec![0.; d], vec![0.; d]);
        for axis in &mut axes {
            poll(gate)?;
            let mut phi: Vec<f64> = (0..d)
                .map(|i| {
                    self.basis
                        .iter()
                        .zip(&*axis)
                        .map(|(v, weight)| v.phi[i] * weight)
                        .sum()
                })
                .collect();
            mass.spmv(&phi, &mut momentum);
            let scale = dot(&phi, &momentum).sqrt();
            if !scale.is_finite() || scale <= 0. {
                return Err("invalid loaded mode mass");
            }
            for v in phi.iter_mut().chain(axis.iter_mut()) {
                *v /= scale;
            }
            mass.spmv(&phi, &mut momentum);
            self.k.spmv(&phi, &mut force);
            let lambda = dot(&phi, &force);
            let residual: Vec<_> = force
                .iter()
                .zip(&momentum)
                .map(|(&k, &m)| lambda.mul_add(-m, k))
                .collect();
            let mut weighted = residual.clone();
            factor.solve(&mut weighted);
            let bound = dot(&residual, &weighted).sqrt();
            let norm = dot(&phi, &momentum);
            if !(lambda.is_finite()
                && lambda > 0.
                && bound.is_finite()
                && bound <= 1e-6 * lambda
                && (norm - 1.).abs() <= 1e-8
                && axis.iter().all(|x| x.is_finite())
                && modes
                    .iter()
                    .all(|mode| dot(&mode.phi, &momentum).abs() <= 1e-8))
            {
                return Err("mode failed loaded physical pencil check");
            }
            modes.push(ModePair {
                lambda,
                phi,
                residual: bound,
                interval: (lambda - bound, lambda + bound),
            });
        }
        poll(gate)?;
        Ok(LoadedModes { mass, modes, axes })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diagonal(a: f64) -> Csr {
        Csr::from_parts(2, 2, vec![0, 1, 2], vec![0, 1], vec![a, a])
    }

    #[test]
    fn g1_flywheel_between_carriages_loads_only_the_difference_motion() {
        // Two 4 kg carriages, each grounded by a 100 N/m spring. A 0.06 kg m²
        // flywheel turns at (v1 - v2) / 0.1 m through a rack and pinion.
        let gate = CancelGate::new_clock_free();
        let (k, m) = (diagonal(100.), diagonal(4.));
        let dry = eigh_gen_dense(&k.to_dense(), &m.to_dense(), 2).unwrap();
        let space = Projection::new(&k, &m, &dry, &gate).unwrap();
        let row = dry
            .iter()
            .map(|v| 0.06_f64.sqrt() / 0.1 * (v.phi[0] - v.phi[1]))
            .collect();
        let rows = [row];
        let axes = space
            .trial(&rows, &gate)
            .unwrap()
            .into_iter()
            .map(|v| v.phi)
            .collect();
        let loaded = space.lift(&rows, axes, &gate).unwrap();
        for (i, sign, omega) in [(0, -1., 2.5), (1, 1., 5.)] {
            let mode = &loaded.modes[i];
            assert!((mode.lambda.sqrt() - omega).abs() < 1e-12);
            assert!((mode.phi[0] * sign - mode.phi[1]).abs() < 1e-12);
            for j in 0..2 {
                let x: f64 = dry
                    .iter()
                    .zip(&loaded.axes[i])
                    .map(|(v, b)| v.phi[j] * b)
                    .sum();
                assert!((x - mode.phi[j]).abs() < 1e-14);
            }
        }
        let v = [0.4, -0.7];
        let mut p = [0.; 2];
        loaded.mass.spmv(&v, &mut p);
        let energy = 2. * dot(&v, &v) + 0.03 * ((v[0] - v[1]) / 0.1).powi(2);
        assert!((0.5 * dot(&v, &p) - energy).abs() < 1e-13);
        assert_eq!(m, diagonal(4.));
    }

    #[test]
    fn g0_wrong_axes_and_interrupted_mass_updates_are_refused() {
        let gate = CancelGate::new_clock_free();
        let unit = Csr::identity(2);
        let modes = eigh_gen_dense(&unit.to_dense(), &unit.to_dense(), 2).unwrap();
        let space = Projection::new(&unit, &unit, &modes, &gate).unwrap();
        assert!(space.trial(&[vec![1.]], &gate).is_err());
        assert!(space.trial(&[vec![1., f64::NAN]], &gate).is_err());
        let axes = vec![vec![1., 0.], vec![0., 1.]];
        assert!(space.lift(&[vec![1., -1.]], axes.clone(), &gate).is_err());
        assert!(space.lift(&[], vec![vec![0., 1.]; 2], &gate).is_err());
        gate.request();
        assert!(space.lift(&[], axes, &gate).is_err());
    }
}
