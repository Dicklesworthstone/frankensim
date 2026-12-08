//! Checked x86-64 dispatch for the shared strict paired trigonometric kernel.

#![allow(unsafe_code)] // Registered CPU-feature boundary. See SAFETY.md.

#[inline]
pub(super) fn evaluate(x: f64) -> (f64, f64) {
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: The runtime check established FMA support for this host.
        return unsafe { evaluate_fma(x) };
    }
    super::sin_cos_body(x)
}

#[target_feature(enable = "fma")]
unsafe fn evaluate_fma(x: f64) -> (f64, f64) {
    super::sin_cos_body(x)
}

#[cfg(test)]
mod tests {
    use super::super::{TRIG_DOMAIN, sin_cos, sin_cos_body};
    use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    #[test]
    fn dispatched_pair_matches_portable_bits_across_reduction_boundaries() {
        let points = [
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            FRAC_PI_4.next_down(),
            FRAC_PI_4,
            FRAC_PI_4.next_up(),
            FRAC_PI_2,
            PI,
            TRIG_DOMAIN.next_down(),
            TRIG_DOMAIN,
            TRIG_DOMAIN.next_up(),
            1.0e100,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for magnitude in points {
            for x in [magnitude, -magnitude] {
                let (sin, cos) = sin_cos(x);
                let (expected_sin, expected_cos) = sin_cos_body(x);
                assert_eq!(sin.to_bits(), expected_sin.to_bits(), "sine at {x}");
                assert_eq!(cos.to_bits(), expected_cos.to_bits(), "cosine at {x}");
            }
        }
    }
}
