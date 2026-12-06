//! Compensated residual of the original scaled Galerkin equations.

use fs_math::{
    c64::C64,
    eft::{two_prod, two_sum},
};

#[derive(Default)]
struct Dot {
    sum: f64,
    error: f64,
}

impl Dot {
    #[inline]
    fn subtract_product(&mut self, a: f64, b: f64) {
        let (product, product_error) = two_prod(-a, b);
        let (sum, sum_error) = two_sum(self.sum, product);
        self.sum = sum;
        self.error += sum_error + product_error;
    }
}

/// Keep the first-order rounding errors of both products and summation
/// while computing the complex residual, including subtraction from the RHS.
pub(super) fn residual_row(rhs: C64, row: &[C64], solution: &[C64]) -> C64 {
    let mut real = Dot {
        sum: rhs.re,
        ..Dot::default()
    };
    let mut imag = Dot {
        sum: rhs.im,
        ..Dot::default()
    };
    for (&a, &x) in row.iter().zip(solution) {
        real.subtract_product(a.re, x.re);
        real.subtract_product(-a.im, x.im);
        imag.subtract_product(a.re, x.im);
        imag.subtract_product(a.im, x.re);
    }
    C64::new(real.sum + real.error, imag.sum + imag.error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_retains_complex_sum_and_product_roundoff() {
        let large = C64::new(1.0e16, -1.0e16);
        let small = C64::new(1.0, 2.0);
        let row = [large, small, -large];
        assert_eq!(residual_row(C64::ZERO, &row, &[C64::ONE; 3]), -small);

        let step = f64::EPSILON;
        let row = [C64::new(1.0 + step, 1.0 + step)];
        let x = [C64::from_re(1.0 - step)];
        let expected = step * step;
        assert_eq!(
            residual_row(C64::new(1.0, 1.0), &row, &x),
            C64::new(expected, expected),
        );
    }
}
