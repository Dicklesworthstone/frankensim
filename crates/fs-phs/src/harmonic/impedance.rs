//! Power at a single frequency, with effort = Z flow. Use a common port
//! scaling for comparisons of matrix norms. Neither a sample nor its
//! reciprocal projection establishes passivity between frequencies.

use super::{HarmonicError, finite, invalid, poll};
use crate::{PhsError, mechanical::LinearLoad};
use fs_math::c64::C64;

/// A single oscillator after adding a series impedance sampled at its
/// original undamped frequency. Flow may be velocity, volume flow or
/// current, provided effort times flow is power. Uses exp(−iωt).
///
/// This reduction treats reactance as added inertia and leaves stiffness
/// unchanged. It does not identify a broadband load from one sample.
#[derive(Clone, Copy, Debug)]
pub struct LoadedMode {
    /// Loaded undamped angular frequency [rad/s].
    pub omega_rad_s: f64,
    /// Coefficient of velocity divided by twice the loaded inertia [1/s].
    pub decay_per_s: f64,
    sample_rad_s: f64,
    root_inertance: f64,
}

impl LoadedMode {
    /// Add Z = R − iωM at the bare frequency. An incremental resistance
    /// can be negative, provided the combined resistance is nonnegative.
    ///
    /// # Errors
    /// Refuses invalid bare oscillators, nonpositive combined inertia,
    /// negative total damping and unrepresentable results.
    pub fn new(
        omega_rad_s: f64,
        inertance: f64,
        decay_per_s: f64,
        impedance: C64,
    ) -> Result<Self, PhsError> {
        let invalid = PhsError::Unadmitted {
            what: "invalid oscillator or sampled impedance",
        };
        if !(omega_rad_s.is_finite()
            && omega_rad_s > 0.0
            && inertance.is_finite()
            && inertance > 0.0
            && decay_per_s.is_finite()
            && decay_per_s >= 0.0
            && finite(impedance))
        {
            return Err(invalid);
        }
        let total = inertance - impedance.im / omega_rad_s;
        if !total.is_finite() || total <= 0.0 {
            return Err(PhsError::Unadmitted {
                what: "sampled impedance leaves no positive finite inertia",
            });
        }
        let omega = omega_rad_s * (inertance / total).sqrt();
        let resistance = decay_per_s * 2.0 * inertance + impedance.re;
        let decay = resistance / (2.0 * total);
        if !omega.is_finite()
            || omega <= 0.0
            || !decay.is_finite()
            || resistance < 0.0
            || (resistance > 0.0 && decay == 0.0)
        {
            return Err(invalid);
        }
        Ok(Self {
            omega_rad_s: omega,
            decay_per_s: decay,
            sample_rad_s: omega_rad_s,
            root_inertance: total.sqrt(),
        })
    }

    /// Physical flow per unit flow in the normalized coordinate. The same
    /// factor converts physical effort to its conjugate normalized effort.
    #[must_use]
    pub fn flow_scale(self) -> f64 {
        1.0 / self.root_inertance
    }

    /// Transfer from a second coordinate to this mode's physical effort,
    /// expressed in the loaded coordinate. The input phasor belongs to the
    /// original sample frequency, even when the resonance moved.
    ///
    /// # Errors
    /// Refuses nonfinite or unresolved transfers. Mutual passivity is a
    /// property of the assembled matrix and must be checked separately.
    pub fn coupling(self, transfer: C64) -> Result<LinearLoad, PhsError> {
        let load = LinearLoad {
            resistance: transfer.re / self.root_inertance,
            inertance: -transfer.im / (self.sample_rad_s * self.root_inertance),
        };
        if !load.resistance.is_finite()
            || !load.inertance.is_finite()
            || (transfer.re != 0.0 && load.resistance == 0.0)
            || (transfer.im != 0.0 && load.inertance == 0.0)
        {
            return Err(PhsError::Unadmitted {
                what: "unrepresentable normalized impedance transfer",
            });
        }
        Ok(load)
    }
}

/// Effort conjugate to a generalized flow on a pressure boundary. The real
/// shape is the panel-mean outward velocity for unit flow. Each pressure
/// phasor acts on its own area, in the same panel order. This gives the
/// effort supplied to the fluid. The solid receives the opposite sign.
/// Shapes can be read directly from a retained basis without a copy.
/// Cancellation is polled before each group of up to 256 panels.
///
/// # Errors
/// Refuses empty or inconsistent traces, nonpositive panel areas and
/// nonfinite work coefficients. Cancellation returns no partial effort.
/// The caller owns the geometry and winding.
pub fn surface_effort(
    pressure_pa: &[C64],
    areas_m2: &[f64],
    mut normal_shape: impl ExactSizeIterator<Item = f64>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<C64, HarmonicError> {
    if pressure_pa.is_empty()
        || pressure_pa.len() != areas_m2.len()
        || pressure_pa.len() != normal_shape.len()
    {
        return Err(invalid(
            "expected one pressure, area and velocity shape per panel",
        ));
    }
    let mut effort = C64::ZERO;
    for (panel, (p, &area)) in pressure_pa.iter().zip(areas_m2).enumerate() {
        if panel % 256 == 0 {
            poll(&mut cancelled)?;
        }
        if !area.is_finite() || area <= 0.0 {
            return Err(invalid("pressure panel requires positive finite area"));
        }
        let shape = normal_shape
            .next()
            .ok_or_else(|| invalid("short velocity shape"))?;
        effort = effort + p.scale(area * shape);
    }
    if !finite(effort) {
        return Err(invalid("unrepresentable pressure effort"));
    }
    Ok(effort)
}

fn admit(z: &[C64], n: usize) -> Result<(), PhsError> {
    if n == 0 || n.checked_mul(n) != Some(z.len()) {
        return Err(PhsError::Dimension {
            what: "expected a nonempty square impedance matrix",
        });
    }
    if !z.iter().copied().all(finite) {
        return Err(PhsError::Unadmitted {
            what: "nonfinite port impedance",
        });
    }
    Ok(())
}

/// Real symmetric embedding of H = (Z + Zᴴ)/2 for a row-major n-port sample.
/// With peak flow phasors stacked as x = [Re v, Im v], mean supplied power
/// is xᵀ H_real x / 2. Each eigenvalue of H appears twice.
///
/// # Errors
/// Refuses malformed, unrepresentable or over-budget dense forms.
pub fn power_form(z: &[C64], n: usize) -> Result<Vec<f64>, PhsError> {
    admit(z, n)?;
    let m = 2 * n;
    let budget = fs_la::eigen::admit_jacobi_eigh(m).map_err(|_| PhsError::Unadmitted {
        what: "harmonic power form exceeds the dense eigensolver budget",
    })?;
    let mut h = vec![0.0; budget.matrix_entries()];
    for i in 0..n {
        for j in 0..n {
            let v = (z[i * n + j] + z[j * n + i].conj()).scale(0.5);
            if !finite(v) {
                return Err(PhsError::Unadmitted {
                    what: "unrepresentable harmonic power entry",
                });
            }
            h[i * m + j] = v.re;
            h[(i + n) * m + j + n] = v.re;
            h[i * m + j + n] = -v.im;
            h[(i + n) * m + j] = v.im;
        }
    }
    Ok(h)
}

/// Require nonnegative power for all simultaneous complex excitations.
///
/// # Errors
/// In addition to [`power_form`] refusals, applies the same numerical PSD
/// admission as the resistance of a port-Hamiltonian system.
pub fn require_passive(z: &[C64], n: usize) -> Result<(), PhsError> {
    let h = power_form(z, n)?;
    crate::require_psd(&h, 2 * n, "Hermitian part of port impedance")
}

/// Candidate for a reciprocal device. Negative resistance is retained.
#[derive(Clone, Debug)]
pub struct ReciprocalPart {
    /// Complex symmetric (Z + Zᵀ)/2, in the input order and units.
    pub impedance: Vec<C64>,
    /// Frobenius norm of Z − Zᵀ divided by the original norm.
    pub relative_skew: f64,
    /// Least eigenvalue of the projected resistance divided by the original norm.
    pub relative_minimum: f64,
}

/// Separate transpose asymmetry from the power of the reciprocal part.
/// Both relative diagnostics are zero for the identically zero sample.
/// The caller decides whether the measured defect is admissible.
///
/// # Errors
/// Refuses invalid dimensions, nonfinite arithmetic and excessive dense work.
pub fn reciprocal_part(z: &[C64], n: usize) -> Result<ReciprocalPart, PhsError> {
    admit(z, n)?;
    fs_la::eigen::admit_jacobi_eigh(n).map_err(|_| PhsError::Unadmitted {
        what: "reciprocal impedance exceeds the dense eigenproblem budget",
    })?;
    let mut norm = 0.0_f64;
    let mut skew = 0.0_f64;
    let mut impedance = z.to_vec();
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (z[i * n + j], z[j * n + i]);
            norm = norm.hypot(a.abs());
            skew = skew.hypot((a - b).abs());
            if j < i {
                let value = (a + b).scale(0.5);
                if !finite(value) {
                    return Err(PhsError::Unadmitted {
                        what: "unrepresentable reciprocal impedance",
                    });
                }
                impedance[i * n + j] = value;
                impedance[j * n + i] = value;
            }
        }
    }
    if !norm.is_finite() || !skew.is_finite() {
        return Err(PhsError::Unadmitted {
            what: "unrepresentable impedance norm or skew",
        });
    }
    let mut part = ReciprocalPart {
        impedance,
        relative_skew: 0.0,
        relative_minimum: 0.0,
    };
    if norm > 0.0 {
        let resistance: Vec<_> = part.impedance.iter().map(|z| z.re).collect();
        let values = fs_la::eigen::householder_eigh(&resistance, n).0;
        part.relative_skew = skew / norm;
        part.relative_minimum = values.iter().copied().fold(f64::INFINITY, f64::min) / norm;
        if !values.iter().all(|v| v.is_finite()) || !part.relative_minimum.is_finite() {
            return Err(PhsError::Eigen);
        }
    }
    Ok(part)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonic::HarmonicPortPower;
    use crate::mechanical::TriangleTrace;

    #[test]
    fn g1_tilting_gate_has_the_same_pressure_moment_in_both_motion_bases() {
        // A 3 x 2 m floodgate rotates about its 2 m edge. For a unit
        // angular rate, normal speed is the distance to that hinge.
        // Its two triangles have equal area and lever arms 2 m and 1 m.
        let normal = [0., 0.6, 0.8];
        let xyz = [0., 0., 0., 0., 1.8, 2.4, 0., 1.8, 2.4, 0., 0., 0.];
        let solid = [[0, 1, 2], [0, 2, 3]].map(|nodes| {
            TriangleTrace::Cartesian { nodes, normal }
                .mean_normal(&xyz)
                .unwrap()
        });
        let sheet = [[None, Some(0), Some(1)], [None, Some(1), None]].map(|dofs| {
            TriangleTrace::Transverse(dofs)
                .mean_normal(&[3., 3.])
                .unwrap()
        });
        assert_eq!(solid, [2., 1.]);
        assert_eq!(sheet, solid);
        let p = [C64::new(5., -2.), C64::new(3., 1.)];
        let moment = surface_effort(&p, &[3., 3.], solid.into_iter(), || false).unwrap();
        assert_eq!(moment, C64::new(39., -9.));
        let rate = C64::new(2., -4.);
        let power = HarmonicPortPower::from_peak(rate, moment).unwrap();
        assert_eq!(power.active_w, 57.);
        // Uniform pressure gives area times the centre-of-pressure arm.
        let uniform = surface_effort(&[p[0]; 2], &[3., 3.], sheet.into_iter(), || false).unwrap();
        assert_eq!(uniform, p[0].scale(6. * 1.5));
    }

    #[test]
    fn g0_surface_work_refuses_missing_vertices_and_ragged_pressures() {
        let face = TriangleTrace::Cartesian {
            nodes: [0, 1, usize::MAX],
            normal: [1., 0., 0.],
        };
        assert!(face.mean_normal(&[1.; 9]).is_err());
        assert!(
            TriangleTrace::Transverse([None, Some(2), None])
                .mean_normal(&[1.])
                .is_err()
        );
        assert_eq!(
            TriangleTrace::Transverse([None; 3])
                .mean_normal(&[])
                .unwrap(),
            0.
        );
        assert!(surface_effort(&[C64::ZERO], &[1.], [].into_iter(), || false).is_err());
        assert!(surface_effort(&[C64::ZERO], &[-1.], [1.].into_iter(), || false).is_err());
        assert!(surface_effort(&[C64::ZERO], &[1.], [f64::NAN].into_iter(), || false).is_err());
    }

    #[test]
    fn g4_cancelled_pressure_work_stops_before_the_next_tile() {
        let mut read = 0;
        let shapes = (0..300).map(|_| {
            read += 1;
            1.
        });
        let mut polls = 0;
        let answer = surface_effort(&[C64::from_re(1.); 300], &[1.; 300], shapes, || {
            polls += 1;
            polls == 2
        });
        assert_eq!(answer, Err(HarmonicError::Cancelled));
        assert_eq!(read, 256);
    }

    #[test]
    fn g1_series_circuit_preserves_charge_energy_and_mutual_voltage() {
        // 2 H, 5 mF, 4 ohm in series. A second winding adds 6 H and 4 ohm.
        // The charge equation becomes 8 q'' + 8 q' + 200 q = 0.
        let loaded = LoadedMode::new(10., 2., 1., C64::new(4., -60.)).unwrap();
        assert_eq!(loaded.omega_rad_s, 5.);
        assert_eq!(loaded.decay_per_s, 0.5);
        let current = 3. * loaded.flow_scale();
        assert!((0.5 * 8. * current * current - 4.5).abs() < 1e-14);

        // Reversed secondary with −0.75 H mutual inductance and 2 ohm
        // transfer resistance. Check physical work at I₂ = 4 A, dI₂/dt = 6 A/s.
        let cross = loaded.coupling(C64::new(2., 7.5)).unwrap();
        let power = 3. * (cross.resistance * 4. + cross.inertance * 6.);
        assert!((power - current * (2. * 4. - 0.75 * 6.)).abs() < 1e-14);
    }

    #[test]
    fn g0_series_load_retains_signed_corrections_and_refuses_active_totals() {
        let bare = |z| LoadedMode::new(10., 2., 1., z);
        let lossless = bare(C64::new(-4., 10.)).unwrap();
        assert_eq!(lossless.decay_per_s, 0.);
        assert_eq!(lossless.flow_scale(), 1.);
        assert!(bare(C64::new(-4.1, 0.)).is_err());
        assert!(bare(C64::new(0., 20.)).is_err());
        assert!(LoadedMode::new(0., 2., 1., C64::ZERO).is_err());
        assert!(lossless.coupling(C64::new(0., f64::NAN)).is_err());
    }

    #[test]
    fn g1_quadrature_currents_expose_an_active_two_port() {
        // Both driving-point resistances are +1 ohm. With peak currents
        // (1, i) the two induced voltages make each port supply -0.5 W.
        let i = C64::new(0.0, 1.0);
        let one = C64::from_re(1.0);
        let z = [one, i.scale(2.0), i.scale(-2.0), one];
        let power = (0..2)
            .map(|k| {
                let voltage = z[2 * k] + z[2 * k + 1] * i;
                HarmonicPortPower::from_peak([one, i][k], voltage)
                    .unwrap()
                    .active_w
            })
            .sum::<f64>();
        assert_eq!(power, -1.0);
        let h = power_form(&z, 2).unwrap();
        assert_eq!(0.5 * (h[0] + h[3] + h[12] + h[15]), power);
        assert!(matches!(
            require_passive(&z, 2),
            Err(PhsError::NotPsd { .. })
        ));
        // A real skew coupling (an ideal gyrator) instead exchanges no net power.
        let gyrator = [C64::ZERO, one, -one, C64::ZERO];
        require_passive(&gyrator, 2).unwrap();
        assert_eq!(power_form(&gyrator, 2).unwrap(), vec![0.0; 16]);
    }

    #[test]
    fn g3_reciprocal_projection_preserves_phase_sign_and_negative_resistance() {
        for scale in [0.25, 1.0, 1024.0] {
            let z = [
                C64::from_re(2.0),
                C64::new(0.0, 3.0),
                C64::new(0.0, 1.0),
                C64::from_re(-1.0),
            ]
            .map(|v| v.scale(scale));
            let part = reciprocal_part(&z, 2).unwrap();
            assert_eq!(part.impedance[1], C64::new(0.0, 2.0 * scale));
            assert_eq!(part.impedance[1], part.impedance[2]);
            assert_eq!(part.impedance[3], z[3]);
            assert!((part.relative_skew - (8.0 / 15.0_f64).sqrt()).abs() < 1e-14);
            assert!((part.relative_minimum + 1.0 / 15.0_f64.sqrt()).abs() < 1e-14);
        }
        let zero = reciprocal_part(&[C64::ZERO], 1).unwrap();
        assert_eq!((zero.relative_skew, zero.relative_minimum), (0., 0.));
        assert!(power_form(&[], usize::MAX).is_err());
        assert!(reciprocal_part(&[C64::new(0., f64::NAN)], 1).is_err());
    }
}
