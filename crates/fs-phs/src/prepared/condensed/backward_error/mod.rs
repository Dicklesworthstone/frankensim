//! Evaluate one original Jacobian row in column order for Newton refinement.
#![allow(unsafe_code)] // Registered ISA capsule with SAFETY.md alongside it.

#[inline]
pub(super) fn row(
    base: &[f64],
    candidate: &[f64],
    right: &[f64],
    left: f64,
    rhs: f64,
) -> (f64, f64) {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: Runtime detection admits FMA on this CPU and OS. The leaf
        // only specializes code generation for the same safe slice arithmetic.
        return unsafe { row_fma(base, candidate, right, left, rhs) };
    }
    row_body(base, candidate, right, left, rhs)
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "fma")]
unsafe fn row_fma(
    base: &[f64],
    candidate: &[f64],
    right: &[f64],
    left: f64,
    rhs: f64,
) -> (f64, f64) {
    row_body(base, candidate, right, left, rhs)
}

#[inline(always)]
fn row_body(base: &[f64], candidate: &[f64], right: &[f64], left: f64, rhs: f64) -> (f64, f64) {
    debug_assert_eq!(base.len(), candidate.len());
    debug_assert_eq!(base.len(), right.len());
    let mut residual = rhs;
    let mut magnitude = rhs.abs();
    for ((&a, &x), &v) in base.iter().zip(candidate).zip(right) {
        let outer = left * v;
        residual = (-(a + outer)).mul_add(x, residual);
        magnitude += (a * x).abs() + (outer * x).abs();
    }
    (residual, magnitude)
}

#[cfg(test)]
mod tests {
    use super::row;
    use std::hint::black_box;

    #[test]
    fn original_row_rounding_survives_dispatch() {
        let values = [0.0, -0.0, f64::from_bits(1), -1.25, 3.75, 1e-160, -8e130];
        for n in [1, 7, 32, 528] {
            let base: Vec<_> = (0..n).map(|i| values[i % values.len()]).collect();
            let candidate: Vec<_> = (0..n).map(|i| (i % 11) as f64 * 0.25 - 1.0).collect();
            let right: Vec<_> = (0..n).map(|i| values[(3 * i + 2) % values.len()]).collect();
            for (left, rhs) in [(0.0, -0.0_f64), (-0.125, 0.5), (1e-170, -1e-280)] {
                let mut expected = rhs;
                let mut magnitude = rhs.abs();
                for col in 0..n {
                    let outer = left * right[col];
                    expected = (-(base[col] + outer)).mul_add(candidate[col], expected);
                    magnitude +=
                        (base[col] * candidate[col]).abs() + (outer * candidate[col]).abs();
                }
                let actual = row(&base, &candidate, &right, left, rhs);
                assert_eq!(actual.0.to_bits(), expected.to_bits());
                assert_eq!(actual.1.to_bits(), magnitude.to_bits());
            }
        }

        let (a, x) = black_box((1.0 - f64::EPSILON, 1.0 + f64::EPSILON));
        let (residual, _) = row(&[a], &[x], &[0.0], 0.0, 1.0);
        assert_eq!(residual, f64::EPSILON * f64::EPSILON);
    }
}
