//! Harmonic bending of a perfectly bonded, flat plane-stress stack, N = 0.
//!
//! Suitable for unconstrained coupons, coated housing panels and sensor
//! diaphragms in the local bending limit. Each call uses elastic and loss
//! moduli resolved at a single material state. No frequency extrapolation,
//! tension stiffening or inference of a missing three-dimensional tensor.
//! For full tensor laws and constrained strains see [`super::harmonic`].

use super::{LaminaIntegrals, LaminateError, LaminateSection, LayerLaw};
use crate::plane_stress_viscosity::factor_passive_resultant;
use crate::visco::loss_factor_to_zeta;
use fs_la::eigen_complex::{LuComplex, lu_complex};
use fs_math::{c64::C64, det};

type Matrix = [C64; 9];

fn invalid(quantity: &'static str) -> LaminateError {
    LaminateError::Invalid { quantity }
}

fn finite(z: &C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Complex engineering-shear resultants at one supplied state.
/// The ordering is [xx, yy, xy], row major throughout.
#[derive(Debug)]
pub struct FreeMembrane<'a> {
    section: &'a LaminateSection,
    loss_pa: Vec<[f64; 9]>,
    abd: (Matrix, Matrix, Matrix),
    membrane: LuComplex,
    bending: Matrix,
}

/// Condensed work per area for one nonzero curvature phasor.
#[derive(Clone, Debug)]
pub struct BendingWork {
    /// Reference-plane strain satisfying A epsilon + B kappa = 0.
    pub strain: [C64; 3],
    /// Real part is four times mean stored energy per area [J/m²].
    /// Imaginary part is work lost per cycle divided by pi [J/m²].
    pub layers: Vec<C64>,
    /// Quadratic form of D - B A⁻¹ B, in the same units as the layer sum.
    pub resultant: C64,
    /// Sum of the storage weights [J/m²].
    pub storage: f64,
    /// Sum of the layer loss contributions relative to storage.
    pub loss_factor: f64,
}

/// Fixed-shape, translational-inertia estimate for two section states.
/// Both spectra are held at their supplied evaluation coordinates.
#[derive(Clone, Copy, Debug)]
pub struct FixedShapeChange {
    /// Ratio of areal masses.
    pub mass_ratio: f64,
    /// Ratio of storage work under the same prescribed curvature.
    pub stiffness_ratio: f64,
    /// Rayleigh estimate of the natural frequency ratio.
    pub frequency_ratio: f64,
    /// First variation of frequency, divided by the reference frequency.
    pub first_order: f64,
}

impl<'a> FreeMembrane<'a> {
    /// One positive-semidefinite loss modulus [Pa] per layer, expressed
    /// in that layer's principal axes, including zero for a lossless ply.
    ///
    /// # Errors
    /// Refuses incompatible spectra, active layers, singular extensional
    /// stiffness and unrepresentable resultants. Resolve Prony layers to
    /// storage and loss at the desired frequency before using this path.
    pub fn try_new(
        section: &'a LaminateSection,
        loss_pa: &[[f64; 9]],
    ) -> Result<Self, LaminateError> {
        if loss_pa.len() != section.layers().len() {
            return Err(invalid("expected a loss matrix for each physical layer"));
        }
        for (layer, loss) in section.layers().iter().zip(loss_pa) {
            if matches!(layer.law, LayerLaw::Prony(_)) {
                return Err(invalid("unresolved frequency-dependent layer"));
            }
            factor_passive_resultant(loss).map_err(|_| invalid("nonpassive layer loss"))?;
        }
        let (ai, bi, di) = section.integrate_layer_matrices(loss_pa)?;
        let combine = |real: &[f64; 9], imaginary: [f64; 9]| {
            core::array::from_fn(|k| C64::new(real[k], imaginary[k]))
        };
        let a: Matrix = combine(section.a_pa_m(), ai);
        let b: Matrix = combine(section.b_pa_m2(), bi);
        let d: Matrix = combine(section.d_pa_m3(), di);
        let membrane = lu_complex(&a, 3).map_err(|_| invalid("singular complex membrane"))?;
        let mut bending = d;
        for j in 0..3 {
            let mut column = core::array::from_fn::<_, 3, _>(|k| b[3 * k + j]);
            membrane.solve(&mut column);
            for i in 0..3 {
                for k in 0..3 {
                    bending[3 * i + j] = bending[3 * i + j] - b[3 * i + k] * column[k];
                }
            }
        }
        if !bending.iter().all(finite) {
            return Err(invalid("unrepresentable free-membrane bending"));
        }
        Ok(Self {
            section,
            loss_pa: loss_pa.to_vec(),
            abd: (a, b, d),
            membrane,
            bending,
        })
    }

    /// Complex membrane, coupling and bending matrices [N/m, N, N m].
    #[must_use]
    pub const fn abd(&self) -> &(Matrix, Matrix, Matrix) {
        &self.abd
    }

    /// Condensed complex bending matrix [N m].
    #[must_use]
    pub const fn bending(&self) -> &Matrix {
        &self.bending
    }

    /// Layer work for the engineering curvature [kx, ky, kxy] in m⁻¹.
    /// A phasor amplitude can be scaled down to remain in the linear regime.
    ///
    /// # Errors
    /// Refuses zero, nonfinite or unresolved work and loss of passivity.
    pub fn work(&self, curvature: [C64; 3]) -> Result<BendingWork, LaminateError> {
        if !curvature.iter().all(finite) {
            return Err(invalid("nonfinite curvature"));
        }
        let mut strain = apply(&self.abd.1, &curvature).map(|x| -x);
        self.membrane.solve(&mut strain);
        let mut layers = Vec::with_capacity(self.loss_pa.len());
        for (i, geometry) in self.section.layer_integrals().iter().enumerate() {
            let stored = layer_weight(&geometry.q_bar_pa, geometry, &strain, &curvature);
            let transform = self.section.principal_strain_transform(i)?;
            let local = |v: &[C64; 3]| {
                transform.map(|row| v[0].scale(row[0]) + v[1].scale(row[1]) + v[2].scale(row[2]))
            };
            let lost = layer_weight(
                &self.loss_pa[i],
                geometry,
                &local(&strain),
                &local(&curvature),
            );
            if !(stored.is_finite() && lost.is_finite() && stored >= 0. && lost >= 0.) {
                return Err(invalid("unresolved passive layer work"));
            }
            layers.push(C64::new(stored, lost));
        }
        let storage: f64 = layers.iter().map(|v| v.re).sum();
        let loss: f64 = layers.iter().map(|v| v.im).sum();
        let moment = apply(&self.bending, &curvature);
        let resultant = (0..3).fold(C64::ZERO, |w, j| w + curvature[j].conj() * moment[j]);
        if !finite(&resultant)
            || !storage.is_finite()
            || !(storage > 0. && loss.is_finite())
            || (storage - resultant.re).abs() > 1e-10 * resultant.re
            || (loss - resultant.im).abs() > 1e-10 * loss + 64. * f64::EPSILON * storage
        {
            return Err(invalid("layer work disagrees with condensed bending"));
        }
        let loss_factor = layers.iter().map(|v| v.im / storage).sum::<f64>();
        if !loss_factor.is_finite() {
            return Err(invalid("unrepresentable loss factor"));
        }
        Ok(BendingWork {
            strain,
            layers,
            resultant,
            storage,
            loss_factor,
        })
    }

    /// Evaluate a section change holding the curvature field fixed.
    ///
    /// # Errors
    /// Either section refuses the observation or its ratios are unrepresentable.
    pub fn compare(
        &self,
        reference: &Self,
        curvature: [C64; 3],
    ) -> Result<(FixedShapeChange, BendingWork, BendingWork), LaminateError> {
        let before = reference.work(curvature)?;
        let after = self.work(curvature)?;
        let mass_ratio = self.section.i0_kg_m2() / reference.section.i0_kg_m2();
        let stiffness_ratio = after.resultant.re / before.resultant.re;
        let frequency_ratio = det::sqrt(stiffness_ratio / mass_ratio);
        let first_order = 0.5 * ((stiffness_ratio - 1.) - (mass_ratio - 1.));
        if !frequency_ratio.is_finite() || frequency_ratio <= 0. || !first_order.is_finite() {
            return Err(invalid("unrepresentable fixed-shape ratios"));
        }
        Ok((
            FixedShapeChange {
                mass_ratio,
                stiffness_ratio,
                frequency_ratio,
                first_order,
            },
            before,
            after,
        ))
    }
}

/// Small-loss approximation to amplitude e-folding time and 60 dB decay [s].
/// No finite time is returned for a lossless system.
#[must_use]
pub fn decay_times(omega_rad_s: f64, loss_factor: f64) -> Option<(f64, f64)> {
    if !(omega_rad_s > 0. && loss_factor > 0.) {
        return None;
    }
    let tau = 1. / (omega_rad_s * loss_factor_to_zeta(loss_factor));
    let t60 = det::ln(1000.) * tau;
    (tau > 0. && t60.is_finite()).then_some((tau, t60))
}

fn apply(matrix: &Matrix, v: &[C64; 3]) -> [C64; 3] {
    core::array::from_fn(|i| (0..3).fold(C64::ZERO, |x, j| x + matrix[3 * i + j] * v[j]))
}

fn form(q: &[f64; 9], left: &[C64; 3], right: &[C64; 3]) -> f64 {
    let mut sum = C64::ZERO;
    for i in 0..3 {
        for j in 0..3 {
            sum = sum + (left[i].conj() * right[j]).scale(q[3 * i + j]);
        }
    }
    sum.re
}

// Integral of e(z)^H Q e(z), e(z)=epsilon0+z*kappa. With complex amplitudes
// this is four times average stored energy for Q', and loss/cycle divided by
// pi for Q''. The common amplitude normalization cancels in every ratio.
fn layer_weight(
    q: &[f64; 9],
    geometry: &LaminaIntegrals,
    epsilon: &[C64; 3],
    curvature: &[C64; 3],
) -> f64 {
    let (z0, z1) = (geometry.z_bottom_m, geometry.z_top_m);
    let m0 = z1 - z0;
    let m1 = m0 * (z0 + z1) / 2.;
    let m2 = m0 * (z0 * z0 + z0 * z1 + z1 * z1) / 3.;
    m0 * form(q, epsilon, epsilon)
        + 2. * m1 * form(q, epsilon, curvature)
        + m2 * form(q, curvature, curvature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laminate::{LaminaLayer, ReferenceSurface};

    const Q: [f64; 9] = [12e9, 1e9, 0., 1e9, 6e9, 0., 0., 0., 2e9];

    fn ply(thickness_m: f64, orientation_rad: f64) -> LaminaLayer {
        LaminaLayer {
            thickness_m,
            orientation_rad,
            density_kg_m3: 1800.,
            material: None,
            law: LayerLaw::PlaneStress {
                stiffness_pa: Q,
                transverse_shear_pa: [2e9, 1e9],
            },
        }
    }

    #[test]
    fn g1_free_coupon_uses_centroid_and_rotated_loss() {
        // A 90 degree turn exchanges the two principal bending axes.
        let h = 0.002_f64;
        let coupon = LaminateSection::try_new(
            vec![ply(h, std::f64::consts::FRAC_PI_2)],
            ReferenceSurface::Offset(0.),
        )
        .unwrap();
        let loss = [24e6, 0., 0., 0., 60e6, 0., 0., 0., 5e6];
        let state = FreeMembrane::try_new(&coupon, &[loss]).unwrap();
        let x = state.work([C64::ONE, C64::ZERO, C64::ZERO]).unwrap();
        assert!((x.strain[0].re + h / 2.).abs() < 1e-16);
        assert!((x.storage - Q[4] * h.powi(3) / 12.).abs() < 1e-12);
        assert!((x.loss_factor - 0.01).abs() < 1e-14);
        let (tau, t60) = decay_times(200., x.loss_factor).unwrap();
        assert!((tau - 1.).abs() < 1e-13);
        assert!(((-t60 / tau).exp() - 0.001).abs() < 1e-15);
    }

    #[test]
    fn g3_skew_stack_has_no_membrane_force_in_either_frame() {
        let layers = vec![ply(0.001, 0.3), ply(0.0003, -0.9), ply(0.0002, 0.1)];
        let mid = LaminateSection::try_new(layers.clone(), ReferenceSurface::Midsurface).unwrap();
        let face = LaminateSection::try_new(layers, ReferenceSurface::Offset(0.)).unwrap();
        let loss = [Q.map(|x| x * 0.01), [0.; 9], Q.map(|x| x * 0.05)];
        let a = FreeMembrane::try_new(&mid, &loss).unwrap();
        let b = FreeMembrane::try_new(&face, &loss).unwrap();
        let curvature = [C64::ONE, C64::new(-0.2, 0.6), C64::new(0.3, -0.9)];
        let (change, before, after) = b.compare(&a, curvature).unwrap();
        assert!((change.frequency_ratio - 1.).abs() < 1e-13);
        assert!((before.loss_factor - after.loss_factor).abs() < 1e-13);
        assert_eq!(after.layers[1].im, 0.);
        for (state, work) in [(&a, before), (&b, after)] {
            let membrane = apply(&state.abd().0, &work.strain);
            let coupling = apply(&state.abd().1, &curvature);
            for (n, m) in membrane.into_iter().zip(coupling) {
                assert!((n + m).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn g0_refuse_active_loss_even_when_diagonal_is_positive() {
        let plate =
            LaminateSection::try_new(vec![ply(0.002, 0.)], ReferenceSurface::Midsurface).unwrap();
        let active = [1., 2., 0., 2., 1., 0., 0., 0., 1.];
        assert!(FreeMembrane::try_new(&plate, &[active]).is_err());
        assert!(FreeMembrane::try_new(&plate, &[]).is_err());
        let bare = FreeMembrane::try_new(&plate, &[[0.; 9]]).unwrap();
        let work = bare.work([C64::ZERO, C64::ZERO, C64::ONE]).unwrap();
        assert_eq!(work.loss_factor, 0.);
        assert!(decay_times(200., work.loss_factor).is_none());
        assert!(bare.work([C64::ZERO; 3]).is_err());
    }
}
