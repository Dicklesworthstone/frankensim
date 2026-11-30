//! Inline the existing Jacobi arithmetic under the x86-64 FMA target feature.

#![allow(unsafe_code)]

use super::jacobi_eigh_body;

pub(super) fn try_solve(a: &[f64], n: usize, square: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if !std::arch::is_x86_feature_detected!("fma") {
        return None;
    }
    // SAFETY: the running CPU supports FMA. The admitted eigensolver body
    // uses safe slice operations and keeps the original `mul_add` sequence.
    Some(unsafe { solve(a, n, square) })
}

#[target_feature(enable = "fma")]
unsafe fn solve(a: &[f64], n: usize, square: usize) -> (Vec<f64>, Vec<f64>) {
    jacobi_eigh_body(a, n, square)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_matches_portable_jacobi_bits() {
        for (n, a) in [
            (0, &[][..]),
            (1, &[-0.0][..]),
            (3, &[3.0, 0.4, 0.0, 0.4, 3.0, -0.6, 0.0, -0.6, 2.0][..]),
        ] {
            let portable = jacobi_eigh_body(a, n, a.len());
            if let Some(fused) = try_solve(a, n, a.len()) {
                assert!(
                    portable
                        .0
                        .iter()
                        .chain(&portable.1)
                        .map(|x| x.to_bits())
                        .eq(fused.0.iter().chain(&fused.1).map(|x| x.to_bits()))
                );
            } else {
                assert_eq!(super::super::jacobi_eigh(a, n), portable);
            }
        }
    }
}
