//! Passivity-checked Loewner model-order reduction (MOR) adapter wrapping
//! Layer-L3 `fs-vfit::loewner::loewner_fit` and `fs-vfit::passivity`
//! (Artifact M2 / G5, bead `frankensim-rc-1109-root-3gc12.28.2`).
//!
//! Enforces strict fail-closed passivity and uncertainty-budget discipline:
//! - Fits a compact rational model from sampled frequency-response pairs
//!   `(omega, H(i*omega))` via `fs_vfit::loewner::loewner_fit`.
//! - Verifies stability and impedance passivity (`Re H(i*omega) >= 0`) via
//!   `fs_vfit::passivity::check_passivity`. Any unstable or non-passive fit is
//!   refused with [`LoewnerMorError::NonPassive`] so callers transparently run
//!   the full-order component instead of risking runaway active instability.
//! - Maps the Loewner/Hankel singular-value tail bound directly into an
//!   [`EngineeringUncertaintyTerm`] under [`EngineeringUncertaintyKind::ModelForm`].

#![deny(unsafe_code)]
#![warn(missing_docs)]

use core::fmt;

use fs_blake3::hash_bytes;
use fs_evidence::uncertainty::{
    EngineeringUncertaintyKind, EngineeringUncertaintyTerm, TermValue, UncertaintyArtifactRef,
};
use fs_math::c64::C64;
use fs_vfit::loewner::{LoewnerError, loewner_fit};
use fs_vfit::passivity::{CertificateClass, PassivityError, PassivityReport, check_passivity};
use fs_vfit::{FitOptions, FitOutcome};

/// Structured refusal returned when Loewner MOR cannot be certified passive.
#[derive(Debug, Clone)]
pub enum LoewnerMorError {
    /// Input frequency grid or response vector was malformed or too short.
    InvalidInput(&'static str),
    /// Underlying `fs-vfit::loewner::loewner_fit` failed.
    Fit(LoewnerError),
    /// Underlying `fs-vfit::passivity::check_passivity` refused the model
    /// (unstable poles or negative asymptotes).
    PassivityCheck(PassivityError),
    /// Fitted model violated `Re H(i*omega) >= 0`; caller must fall back to
    /// the full-order component transparently.
    NonPassive {
        /// Worst observed `Re H(i*omega)` on the passivity sweep.
        worst_re: f64,
        /// Frequency `[rad/s]` where `worst_re` occurred.
        worst_omega: f64,
    },
}

impl fmt::Display for LoewnerMorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "loewner MOR invalid input: {msg}"),
            Self::Fit(e) => write!(f, "loewner MOR fit failed: {e}"),
            Self::PassivityCheck(e) => write!(f, "loewner MOR passivity check failed: {e}"),
            Self::NonPassive {
                worst_re,
                worst_omega,
            } => write!(
                f,
                "loewner MOR fit is non-passive (min Re H = {worst_re:.3e} at omega={worst_omega:.3e} rad/s); fall back to full-order component"
            ),
        }
    }
}

impl std::error::Error for LoewnerMorError {}

/// Certified passive Loewner reduced-order model with its explicit
/// `EngineeringUncertaintyKind::ModelForm` tail-error term.
#[derive(Debug, Clone)]
pub struct PassivityCheckedLoewnerMor {
    /// Fitted rational pole-residue model and fit diagnostics from `fs-vfit`.
    pub outcome: FitOutcome,
    /// Normalized Loewner pencil singular-value ratios `sigma_k / sigma_0`.
    pub singular_value_ratios: Vec<f64>,
    /// Passivity report confirming `Re H(i*omega) >= 0`.
    pub passivity: PassivityReport,
    /// Conservative Hankel/SVD tail + RMS model-form error upper bound.
    pub model_form_bound: f64,
    /// Ready-to-wire `EngineeringUncertaintyKind::ModelForm` budget term.
    pub model_form_term: EngineeringUncertaintyTerm,
}

impl PassivityCheckedLoewnerMor {
    /// Identify a reduced-order rational model of order `<= max_order` via
    /// `fs_vfit::loewner::loewner_fit`, verify passivity via
    /// `fs_vfit::passivity::check_passivity`, and construct the explicit
    /// `EngineeringUncertaintyKind::ModelForm` budget term from the truncated
    /// singular-value tail and fit residual.
    ///
    /// # Errors
    /// Returns [`LoewnerMorError::NonPassive`] or
    /// [`LoewnerMorError::PassivityCheck`] whenever the reduced model is active
    /// or unstable (fail-closed: caller runs full-order component instead).
    pub fn fit_passive(
        omega: &[f64],
        response: &[C64],
        max_order: usize,
        rank_tol: f64,
        opts: &FitOptions,
    ) -> Result<Self, LoewnerMorError> {
        if omega.len() < 4 || omega.len() != response.len() || max_order == 0 {
            return Err(LoewnerMorError::InvalidInput(
                "loewner MOR requires matching omega/response slices with len >= 4 and max_order >= 1",
            ));
        }
        if omega.iter().any(|w| !w.is_finite() || *w <= 0.0)
            || response
                .iter()
                .any(|h| !h.re.is_finite() || !h.im.is_finite())
        {
            return Err(LoewnerMorError::InvalidInput(
                "loewner MOR requires finite positive frequencies and finite complex samples",
            ));
        }
        let (outcome, ratios) =
            loewner_fit(omega, response, max_order, rank_tol, opts).map_err(LoewnerMorError::Fit)?;
        let w_min = omega.iter().copied().fold(f64::INFINITY, f64::min);
        let w_max = omega.iter().copied().fold(0.0f64, f64::max);
        let passivity =
            check_passivity(&outcome.model, (w_min, w_max)).map_err(LoewnerMorError::PassivityCheck)?;
        if !passivity.passive {
            return Err(LoewnerMorError::NonPassive {
                worst_re: passivity.worst.0,
                worst_omega: passivity.worst.1,
            });
        }

        let order = outcome.model.order();
        let h_peak = response
            .iter()
            .map(|h| h.abs())
            .fold(1.0f64, f64::max);
        // Conservative Hankel tail bound: 2 * H_peak * sum_{k >= order} (sigma_k / sigma_0)
        // plus measured max-abs fit error across the training band.
        let tail_ratio_sum: f64 = ratios.iter().skip(order).copied().sum();
        let tail_bound = (2.0 * h_peak * tail_ratio_sum + outcome.report.max_abs_error).next_up();
        let bound = if tail_bound.is_finite() && tail_bound >= 0.0 {
            tail_bound
        } else {
            return Err(LoewnerMorError::InvalidInput(
                "non-finite Loewner model-form error bound",
            ));
        };

        let class_label = match passivity.class {
            CertificateClass::HamiltonianExact => "HamiltonianExact",
            CertificateClass::GridOnly => "GridOnly",
        };
        let reason = format!(
            "fs-vfit::loewner order-{order} MOR (passivity={class_label}, max_abs_error={:.3e}, svd_tail_ratio={tail_ratio_sum:.3e})",
            outcome.report.max_abs_error
        );
        let value = TermValue::interval(0.0, bound)
            .map_err(|_| LoewnerMorError::InvalidInput("invalid model-form interval bound"))?;
        let provenance =
            UncertaintyArtifactRef::new("fs-system-loewner-mor", hash_bytes(reason.as_bytes()))
                .map_err(|_| LoewnerMorError::InvalidInput("invalid model-form provenance ref"))?;
        let model_form_term = EngineeringUncertaintyTerm::try_new(
            EngineeringUncertaintyKind::ModelForm,
            value,
            provenance,
        )
        .map_err(|_| LoewnerMorError::InvalidInput("invalid model-form budget term"))?;

        Ok(Self {
            outcome,
            singular_value_ratios: ratios,
            passivity,
            model_form_bound: bound,
            model_form_term,
        })
    }

    /// Evaluate the certified reduced-order transfer function `H_r(i * omega)`.
    #[must_use]
    pub fn eval_jw(&self, omega: f64) -> C64 {
        self.outcome.model.eval_iw(omega)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loewner_mor_certifies_passive_rlc_and_maps_tail_to_model_form_budget() {
        // Passive parallel/series damped RLC admittance:
        //   Y(s) = 0.05 + 1.0 / (2.0 + 0.1*s + 50.0/s)
        // Positive-real for all real omega (Re Y(jw) >= 0.05 > 0).
        let n = 64usize;
        let omega: Vec<f64> = (0..n)
            .map(|i| 1.0 * (200.0_f64).powf(i as f64 / (n - 1) as f64))
            .collect();
        let response: Vec<C64> = omega
            .iter()
            .map(|&w| {
                let z = C64::new(2.0, 0.1 * w - 50.0 / w);
                C64::from_re(0.05) + C64::ONE / z
            })
            .collect();

        let mut opts = FitOptions::new(6);
        opts.fit_d = true;
        opts.fit_e = false;
        let mor =
            PassivityCheckedLoewnerMor::fit_passive(&omega, &response, 6, 1.0e-6, &opts).unwrap();
        assert!(mor.passivity.passive);
        assert_eq!(
            mor.model_form_term.kind(),
            EngineeringUncertaintyKind::ModelForm
        );
        assert!(mor.model_form_bound >= 0.0 && mor.model_form_bound < 1.0e-3);
        let h_mid = mor.eval_jw(omega[32]);
        let err = (h_mid - response[32]).abs();
        assert!(
            err <= mor.model_form_bound,
            "actual MOR error {err:.3e} exceeded certified ModelForm bound {:.3e}",
            mor.model_form_bound
        );
    }

    #[test]
    fn loewner_mor_refuses_active_negative_resistance_response() {
        // Planted negative control: active negative-conductance response
        //   H(s) = -0.5 + 1.0 / (1.0 + 0.05*s)  (Re H < 0 at high frequency!).
        let omega: Vec<f64> = (1..=48).map(|i| i as f64 * 5.0).collect();
        let response: Vec<C64> = omega
            .iter()
            .map(|&w| C64::from_re(-0.5) + C64::ONE / C64::new(1.0, 0.05 * w))
            .collect();

        let mut opts = FitOptions::new(4);
        opts.fit_d = true;
        opts.fit_e = false;
        let err = PassivityCheckedLoewnerMor::fit_passive(&omega, &response, 4, 1.0e-6, &opts)
            .expect_err("active non-passive response must be refused fail-closed");
        assert!(
            matches!(
                err,
                LoewnerMorError::NonPassive { .. }
                    | LoewnerMorError::PassivityCheck(PassivityError::NegativeAsymptote)
                    | LoewnerMorError::Fit(_)
            ),
            "unexpected refusal: {err}"
        );
    }
}
