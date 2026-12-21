//! Power at a single frequency, with effort = Z flow. Use a common port
//! scaling for comparisons of matrix norms. Neither a sample nor its
//! reciprocal projection establishes passivity between frequencies.

use super::finite;
use crate::PhsError;
use fs_math::c64::C64;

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
