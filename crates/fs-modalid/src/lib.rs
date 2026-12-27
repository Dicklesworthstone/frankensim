//! # fs-modalid — experimental modal identification
//!
//! Fits measured frequency-response functions (impact-hammer / laser
//! FRFs of real structures) into modal parameters `(f_k, eta_k,
//! phi_k)` — the measurement side of the simulate-vs-measure loop.
//!
//! Three INDEPENDENT identifiers over one shared pole/residue core
//! (fs-vfit's `RationalModel` — explicitly the same code, tested
//! once): relaxed vector fitting, the Loewner matrix pencil (both
//! re-exported from fs-vfit), and the classical rational-fraction-
//! polynomial method on a Forsythe-orthogonal basis ([`rfp_fit`]).
//! Disagreement between identifiers is a DIAGNOSTIC, not something to
//! average away.
//!
//! Mode-quality machinery: stabilization-diagram automation with
//! machine-readable accept/reject per pole ([`stabilization`]), MAC
//! matrices and pairing ([`mac`]), exponential-window damping-bias
//! correction ([`correct_exponential_window`]), split-sample
//! confidence intervals, and an SNR gate that REFUSES to identify
//! below the noise floor (named refusal, never a fabricated mode).
//!
//! [`identify_ringdown`] maps a joint, bounded multi-sensor time-domain pole
//! fit into the same [`Mode`] tables for MAC and calibration comparisons.
//! Its local pole estimates and observation residues retain the raw fit;
//! this path does not run the FRF stabilization, SNR or uncertainty gates.
//!
//! Convention: measured FRF data enters in the engineering
//! `e^{-i*omega*t}` convention typical of acoustics instrumentation;
//! [`FrfData::new`] CONJUGATES it onto the Laplace axis fs-vfit uses
//! (the executed-lesson doctrine from the vector-fitting bead). Data
//! already on the Laplace axis uses [`FrfData::new_laplace`].

use fs_math::c64::C64;
use fs_vfit::vf::{FitOptions, residue_fit_at_poles, terms_from_poles};
use fs_vfit::{RationalModel, vector_fit};

/// Shared damped-pole fitting for sampled free-decay observations.
pub mod ringdown;
pub mod survey;
pub use ringdown::{RingdownError, RingdownIdentification, identify_ringdown};

/// One channel of measured FRF samples (shared frequency grid).
#[derive(Debug, Clone)]
pub struct FrfChannel {
    /// Complex FRF samples on the Laplace axis (already conjugated).
    pub h: Vec<C64>,
    /// Optional per-sample coherence in `[0, 1]` (feeds the SNR
    /// estimate when present).
    pub coherence: Option<Vec<f64>>,
}

/// A measured multi-channel FRF data set on a shared frequency grid.
#[derive(Debug, Clone)]
pub struct FrfData {
    /// Positive finite angular frequencies [rad/s], strictly ascending.
    pub omega: Vec<f64>,
    /// Channels (e.g. response points of a roving-hammer test).
    pub channels: Vec<FrfChannel>,
}

/// Typed refusal.
#[derive(Debug, Clone, PartialEq)]
pub enum ModalIdError {
    /// Grid/channel shape mismatch or empty data.
    Shape {
        /// What disagreed.
        what: &'static str,
    },
    /// Estimated SNR below the caller's floor: identification REFUSES
    /// rather than fabricating modes.
    SnrTooLow {
        /// Estimated SNR (linear power ratio).
        snr: f64,
        /// The floor that was not met.
        floor: f64,
    },
    /// The underlying fit failed.
    Fit(String),
    /// CSV parse failure at a line.
    Csv {
        /// 1-based line number.
        line: usize,
    },
    /// The stabilization diagram accepted no poles — the data carries
    /// no identifiable stable modes under the rule.
    NoStablePoles,
}

impl core::fmt::Display for ModalIdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ModalIdError::Shape { what } => write!(f, "shape mismatch: {what}"),
            ModalIdError::SnrTooLow { snr, floor } => {
                write!(
                    f,
                    "SNR {snr:.2e} below floor {floor:.2e}: refusing to identify"
                )
            }
            ModalIdError::Fit(e) => write!(f, "identification fit failed: {e}"),
            ModalIdError::Csv { line } => write!(f, "CSV parse failure at line {line}"),
            ModalIdError::NoStablePoles => {
                write!(f, "no poles survived the stabilization rule")
            }
        }
    }
}

impl std::error::Error for ModalIdError {}

impl FrfData {
    /// Build from engineering-convention (`e^{-i*omega*t}`) samples:
    /// CONJUGATES onto the Laplace axis (the load-bearing convention
    /// bridge from the vector-fitting bead).
    ///
    /// # Errors
    /// [`ModalIdError::Shape`] on invalid frequencies, nonfinite responses,
    /// coherence outside `[0, 1]`, mismatched lengths or empty data.
    pub fn new(
        omega: Vec<f64>,
        channels_engineering: Vec<(Vec<C64>, Option<Vec<f64>>)>,
    ) -> Result<Self, ModalIdError> {
        let conv: Vec<(Vec<C64>, Option<Vec<f64>>)> = channels_engineering
            .into_iter()
            .map(|(h, c)| (h.iter().map(|v| v.conj()).collect(), c))
            .collect();
        Self::new_laplace(omega, conv)
    }

    /// Build from samples already on the Laplace axis.
    ///
    /// # Errors
    /// [`ModalIdError::Shape`].
    pub fn new_laplace(
        omega: Vec<f64>,
        channels: Vec<(Vec<C64>, Option<Vec<f64>>)>,
    ) -> Result<Self, ModalIdError> {
        let data = FrfData {
            omega,
            channels: channels
                .into_iter()
                .map(|(h, coherence)| FrfChannel { h, coherence })
                .collect(),
        };
        data.validate()?;
        Ok(data)
    }

    // Fields remain public for measured-data assembly, so identification must
    // re-admit them as well as construction. In particular, repeated or reversed
    // frequencies cannot define a local divided difference.
    fn validate(&self) -> Result<(), ModalIdError> {
        if self.omega.is_empty() || self.channels.is_empty() {
            return Err(ModalIdError::Shape { what: "empty data" });
        }
        if self.omega.iter().any(|w| !w.is_finite() || *w <= 0.0)
            || self.omega.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(ModalIdError::Shape {
                what: "frequency grid must be finite, positive and strictly increasing",
            });
        }
        for channel in &self.channels {
            if channel.h.len() != self.omega.len() {
                return Err(ModalIdError::Shape {
                    what: "channel length vs grid",
                });
            }
            if channel
                .h
                .iter()
                .any(|h| !h.re.is_finite() || !h.im.is_finite())
            {
                return Err(ModalIdError::Shape {
                    what: "FRF responses must be finite",
                });
            }
            if channel
                .coherence
                .as_ref()
                .is_some_and(|c| c.len() != self.omega.len())
            {
                return Err(ModalIdError::Shape {
                    what: "coherence length vs grid",
                });
            }
            if channel
                .coherence
                .as_ref()
                .is_some_and(|c| c.iter().any(|g| !g.is_finite() || !(0.0..=1.0).contains(g)))
            {
                return Err(ModalIdError::Shape {
                    what: "coherence must be finite and in [0, 1]",
                });
            }
        }
        Ok(())
    }

    /// Parse the v1 CSV FRF table: header-free lines
    /// `omega,re_1,im_1[,coh_1][,re_2,im_2[,coh_2],...]` with a fixed
    /// channel count and `with_coherence` flag. Engineering
    /// convention (conjugated on ingest).
    ///
    /// # Errors
    /// [`ModalIdError::Csv`] with the offending line.
    pub fn parse_csv(
        text: &str,
        n_channels: usize,
        with_coherence: bool,
    ) -> Result<Self, ModalIdError> {
        let per = if with_coherence { 3 } else { 2 };
        let mut omega = Vec::new();
        let mut chans: Vec<(Vec<C64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); n_channels];
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() != 1 + per * n_channels {
                return Err(ModalIdError::Csv { line: i + 1 });
            }
            let parse = |s: &str| {
                s.parse::<f64>()
                    .map_err(|_| ModalIdError::Csv { line: i + 1 })
            };
            omega.push(parse(fields[0])?);
            for (c, chan) in chans.iter_mut().enumerate() {
                let base = 1 + per * c;
                let re = parse(fields[base])?;
                let im = parse(fields[base + 1])?;
                chan.0.push(C64::new(re, im));
                if with_coherence {
                    chan.1.push(parse(fields[base + 2])?);
                }
            }
        }
        let channels = chans
            .into_iter()
            .map(|(h, coh)| (h, if with_coherence { Some(coh) } else { None }))
            .collect();
        Self::new(omega, channels)
    }
}

/// Per-channel SNR estimate (median over channels): with coherence,
/// `gamma^2/(1-gamma^2)` averaged; otherwise five-point fourth divided
/// differences on the actual angular-frequency grid remove cubic trends.
/// Each difference's power is divided by its squared weight norm, then the
/// median is divided by `ln(2)`. This estimates the mean power of independent,
/// identically distributed circular complex Gaussian response noise. On a
/// uniform grid it is the usual `[1,-4,6,-4,1]` difference with power gain 70.
/// The numerator remains median total response power, as in the original gate.
///
/// Nonuniform grids need no resampling. Normalization preserves response-unit
/// and frequency-unit invariance; it does not flatten physical resonances.
/// Unresolved resonances or non-cubic local curvature can still be charged as
/// noise. Real-only, correlated or frequency-dependent noise does not satisfy
/// the `ln(2)` calibration; this is a diagnostic, not an uncertainty certificate.
/// Malformed public data, fewer than five samples without coherence, or an
/// unrepresentable divided-difference stencil vote zero. [`identify`] and
/// [`identify_multichannel`] report malformed data as a typed shape refusal.
///
/// The naive median-over-lowest-decile magnitude ratio is WRONG for
/// FRFs: antiresonance valleys are genuine signal, not noise
/// (executed failure: clean data read as SNR 7).
#[must_use]
pub fn estimate_snr(data: &FrfData) -> f64 {
    if data.validate().is_err() {
        return 0.0;
    }
    // One physical grid serves every response channel. The common scale of
    // each annihilating stencil cancels against its squared noise gain.
    let stencils: Option<Vec<_>> = if data.channels.iter().any(|c| c.coherence.is_none()) {
        data.omega.windows(5).map(noise_stencil).collect()
    } else {
        Some(Vec::new())
    };
    let mut snrs = Vec::new();
    for ch in &data.channels {
        if let Some(coh) = &ch.coherence {
            let mut acc = 0.0;
            let mut n = 0usize;
            for &g in coh {
                let g = g.clamp(0.0, 1.0 - 1.0e-12);
                acc += g / (1.0 - g);
                n += 1;
            }
            snrs.push(acc / n as f64);
        } else {
            let Some(stencils) = stencils.as_ref().filter(|s| !s.is_empty()) else {
                // Too few samples to separate noise from signal:
                // vote ZERO so the gate refuses (an INFINITY vote
                // would bypass the gate — review finding).
                snrs.push(0.0);
                continue;
            };
            let scale =
                ch.h.iter()
                    .fold(0.0_f64, |m, h| m.max(h.re.abs()).max(h.im.abs()));
            if scale == 0.0 {
                snrs.push(0.0);
                continue;
            }
            // Divide components directly, avoiding an overflowing reciprocal
            // for a perfectly valid small response-unit scale.
            let normalized = |h: C64| C64::new(h.re / scale, h.im / scale);
            let mut d4: Vec<f64> =
                ch.h.windows(5)
                    .zip(stencils)
                    .map(|(h, (weights, gain))| {
                        let center = normalized(h[2]);
                        let v = h.iter().zip(weights).fold(C64::ZERO, |sum, (&h, &weight)| {
                            sum + (normalized(h) - center).scale(weight)
                        });
                        v.norm_sq() / gain
                    })
                    .collect();
            d4.sort_by(f64::total_cmp);
            let noise = (d4[d4.len() / 2] / core::f64::consts::LN_2).max(f64::MIN_POSITIVE);
            let mut mags: Vec<f64> = ch.h.iter().map(|&v| normalized(v).norm_sq()).collect();
            mags.sort_by(f64::total_cmp);
            snrs.push(mags[mags.len() / 2] / noise);
        }
    }
    snrs.sort_by(f64::total_cmp);
    snrs[snrs.len() / 2]
}

// Barycentric weights annihilate every polynomial of degree <= 3 at any five
// distinct nodes: sum_j p(w_j)/prod_{k!=j}(w_j-w_k) = 0. Use local frequency
// differences before scaling, so large common frequency offsets do not merge
// adjacent nodes. Normalize via the SMALLEST denominator rather than forming
// reciprocals, which can overflow for tightly clustered measurement bins.
fn noise_stencil(omega: &[f64]) -> Option<([f64; 5], f64)> {
    let span = omega[4] - omega[0];
    let mut denominators = [1.0_f64; 5];
    for (j, denominator) in denominators.iter_mut().enumerate() {
        for k in 0..5 {
            if k != j {
                *denominator *= (omega[j] - omega[k]) / span;
            }
        }
        if !denominator.is_normal() {
            return None;
        }
    }
    let scale = denominators
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    let weights = denominators.map(|v| scale / v);
    if weights.iter().any(|w| !w.is_normal()) {
        return None;
    }
    let gain = weights.iter().map(|w| w * w).sum();
    Some((weights, gain))
}

// ---------------------------------------------------------------------
// RFP: rational fraction polynomial on a Forsythe-orthogonal basis
// ---------------------------------------------------------------------

/// Forsythe-recurrence polynomial basis evaluated on the (scaled)
/// imaginary axis. HONEST MECHANISM STATEMENT (review-corrected): the
/// two-term recurrence used here is NOT orthonormal in the complex
/// sample inner product on a positive-frequencies-only grid (the
/// even/odd argument needs a +/-omega-symmetric measure). What makes
/// the LS well-conditioned is the PARITY structure: basis polynomial
/// d is i^d times a real polynomial, so after the Re/Im row stacking
/// the REAL operative Gram is near-identity (asserted < 10 condition
/// in the battery) while naive monomials are numerically singular.
/// Returns `deg + 1` rows plus the recurrence coefficients needed to
/// convert back to monomials.
#[must_use]
pub fn forsythe_basis(
    points: &[f64],
    weights: &[f64],
    deg: usize,
) -> (Vec<Vec<C64>>, Vec<(f64, f64)>) {
    // Basis in the variable s = i*w_scaled; polynomials of i*w with
    // REAL recurrence coefficients (even/odd structure preserved by
    // the imaginary axis).
    let n = points.len();
    let mut rows: Vec<Vec<C64>> = Vec::with_capacity(deg + 1);
    let mut coeffs: Vec<(f64, f64)> = Vec::with_capacity(deg + 1);
    let mut prev: Vec<C64> = vec![C64::ZERO; n];
    let mut cur: Vec<C64> = vec![C64::ONE; n];
    // Normalize p0.
    let norm0 = fs_math::det::sqrt(weights.iter().sum::<f64>());
    for v in &mut cur {
        *v = v.scale(1.0 / norm0);
    }
    rows.push(cur.clone());
    coeffs.push((norm0, 0.0));
    for _d in 0..deg {
        // next = s*cur - beta*prev; beta = <s*cur, prev> (real by the
        // even/odd structure); then normalize.
        let mut next: Vec<C64> = (0..n).map(|i| C64::new(0.0, points[i]) * cur[i]).collect();
        let mut beta = 0.0;
        for i in 0..n {
            // <s cur, prev> under sum w * conj(prev) * (s cur); the
            // real part carries the coefficient.
            let ip = prev[i].conj() * next[i];
            beta += weights[i] * ip.re;
        }
        for i in 0..n {
            next[i] = next[i] - prev[i].scale(beta);
        }
        let mut norm_sq = 0.0;
        for i in 0..n {
            norm_sq += weights[i] * next[i].norm_sq();
        }
        let norm = fs_math::det::sqrt(norm_sq).max(f64::MIN_POSITIVE);
        for v in &mut next {
            *v = v.scale(1.0 / norm);
        }
        prev = core::mem::take(&mut cur);
        cur = next;
        rows.push(cur.clone());
        coeffs.push((norm, beta));
    }
    (rows, coeffs)
}

/// Convert Forsythe coefficients to monomial coefficients (in the
/// scaled variable `s`): rebuild each basis polynomial's monomial
/// expansion through the recurrence and accumulate.
fn forsythe_to_monomial(coeffs: &[(f64, f64)], x: &[f64]) -> Vec<f64> {
    let deg = coeffs.len() - 1;
    // poly[d] = monomial coefficients (real, in powers of s where odd
    // powers carry i — but the recurrence s*p keeps REAL monomial
    // coefficient vectors in the variable s directly).
    let mut polys: Vec<Vec<f64>> = Vec::with_capacity(deg + 1);
    let p0 = vec![1.0 / coeffs[0].0];
    polys.push(p0);
    for d in 1..=deg {
        let (norm, beta) = coeffs[d];
        let mut next = vec![0.0; d + 1];
        // s * polys[d-1]
        for (k, &c) in polys[d - 1].iter().enumerate() {
            next[k + 1] += c;
        }
        // - beta * polys[d-2]
        if d >= 2 {
            for (k, &c) in polys[d - 2].iter().enumerate() {
                next[k] -= beta * c;
            }
        } else {
            // d == 1: prev is the zero polynomial; nothing to subtract.
        }
        for v in &mut next {
            *v /= norm;
        }
        polys.push(next);
    }
    let mut out = vec![0.0; deg + 1];
    for (d, poly) in polys.iter().enumerate() {
        for (k, &c) in poly.iter().enumerate() {
            out[k] += x[d] * c;
        }
    }
    out
}

/// Classical rational-fraction-polynomial identification on the
/// Forsythe-orthogonal basis: common-denominator LS over one channel,
/// denominator roots (in the SCALED variable) via the companion
/// matrix, stable-flipped, then residues through the SHARED fs-vfit
/// residue pass. The orthogonal basis is what keeps the normal
/// equations well-conditioned at useful orders (the monomial-basis
/// comparison is pinned in the battery).
///
/// # Errors
/// [`ModalIdError::Fit`] on degenerate data or eigensolve failure.
pub fn rfp_fit(
    omega: &[f64],
    h: &[C64],
    order: usize,
    opts: &FitOptions,
) -> Result<fs_vfit::FitOutcome, ModalIdError> {
    if omega.len() < 2 * (order + 1) {
        return Err(ModalIdError::Fit("too few samples for RFP".to_string()));
    }
    // Scale the axis to O(1) for the polynomial basis.
    let w_max = omega.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
    if w_max <= 0.0 {
        return Err(ModalIdError::Fit("degenerate frequency grid".to_string()));
    }
    let ws: Vec<f64> = omega.iter().map(|&w| w / w_max).collect();
    let weights: Vec<f64> = h
        .iter()
        .map(|v| {
            let m = v.abs();
            if m > 0.0 { 1.0 / m } else { 1.0 }
        })
        .collect();
    // Numerator degree = order, denominator degree = order (monic-ish
    // via the normalization row below).
    let (num_basis, _) = forsythe_basis(&ws, &weights, order);
    let (den_basis, den_coeffs) = forsythe_basis(&ws, &weights, order);
    let n = ws.len();
    let n_num = order + 1;
    let n_den = order + 1;
    let ncols = n_num + n_den;
    // Rows: Re/Im of num(s_i) - H_i * den(s_i) = 0, plus the
    // non-triviality row sum Re(den) = n (the relaxed normalization,
    // same trick as vector fitting).
    let nrows = 2 * n + 1;
    let mut a = vec![0.0f64; nrows * ncols];
    let mut rhs = vec![0.0f64; nrows];
    for i in 0..n {
        let wt = weights[i];
        for k in 0..n_num {
            let v = num_basis[k][i];
            a[(2 * i) * ncols + k] = wt * v.re;
            a[(2 * i + 1) * ncols + k] = wt * v.im;
        }
        for k in 0..n_den {
            let v = -(h[i] * den_basis[k][i]);
            a[(2 * i) * ncols + n_num + k] = wt * v.re;
            a[(2 * i + 1) * ncols + n_num + k] = wt * v.im;
        }
    }
    let mean_wt = weights.iter().sum::<f64>() / n as f64;
    for k in 0..n_den {
        let acc: f64 = den_basis[k].iter().map(|v| v.re).sum();
        a[(nrows - 1) * ncols + n_num + k] = mean_wt * acc;
    }
    rhs[nrows - 1] = mean_wt * n as f64;
    let x = fs_la::factor::qr(&a, nrows, ncols).solve_ls(&rhs);
    // Denominator monomial coefficients in the scaled variable.
    let den_mono = forsythe_to_monomial(&den_coeffs, &x[n_num..]);
    // Companion-matrix roots of den(s) (degree = order).
    let lead = den_mono[order];
    if lead.abs() < 1.0e-14 * den_mono.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())) {
        return Err(ModalIdError::Fit(
            "denominator degree collapsed".to_string(),
        ));
    }
    let mut comp = vec![C64::ZERO; order * order];
    for i in 1..order {
        comp[i * order + (i - 1)] = C64::ONE;
    }
    for i in 0..order {
        comp[i * order + (order - 1)] = C64::from_re(-den_mono[i] / lead);
    }
    let mut roots =
        fs_la::eigen_complex::eig(&comp, order).map_err(|e| ModalIdError::Fit(e.to_string()))?;
    // Unscale, stable-flip.
    for r in &mut roots {
        *r = r.scale(w_max);
        if r.re > 0.0 {
            r.re = -r.re;
        }
        if r.re == 0.0 {
            r.re = -1.0e-6 * (1.0 + r.im.abs());
        }
    }
    let terms = terms_from_poles(&roots);
    residue_fit_at_poles(omega, h, &terms, opts).map_err(|e| ModalIdError::Fit(e.to_string()))
}

// ---------------------------------------------------------------------
// Modal parameters, stabilization, MAC
// ---------------------------------------------------------------------

/// One identified mode.
#[derive(Debug, Clone)]
pub struct Mode {
    /// Natural frequency [Hz].
    pub frequency_hz: f64,
    /// Viscous damping ratio `zeta` (loss factor `eta = 2 zeta` for
    /// light damping).
    pub damping_ratio: f64,
    /// Complex residue per channel — the (unscaled) mode shape.
    pub shape: Vec<C64>,
    /// Split-sample half-width confidence interval on the frequency
    /// [Hz] (see [`identify`]).
    pub frequency_ci_hz: f64,
    /// Split-sample half-width confidence interval on `zeta`.
    pub damping_ci: f64,
}

/// Machine-readable verdict for one stabilization-diagram pole.
#[derive(Debug, Clone)]
pub struct PoleVerdict {
    /// Frequency [Hz].
    pub frequency_hz: f64,
    /// Damping ratio.
    pub damping_ratio: f64,
    /// Number of consecutive orders the pole was stable over.
    pub stable_orders: usize,
    /// Accepted into the mode table?
    pub accepted: bool,
    /// Why (accepted or rejected) — machine-readable code.
    pub reason: &'static str,
}

/// Stabilization tolerances: a pole at order `k+1` matches one at
/// order `k` if frequency agrees within `freq_tol` (relative) and
/// damping within `damp_tol` (relative).
#[derive(Debug, Clone, Copy)]
pub struct StabilizationRule {
    /// Relative frequency tolerance (classic 0.5% default).
    pub freq_tol: f64,
    /// Relative damping tolerance (classic 5% default).
    pub damp_tol: f64,
    /// Consecutive stable orders required for acceptance.
    pub required_runs: usize,
}

impl Default for StabilizationRule {
    fn default() -> Self {
        StabilizationRule {
            freq_tol: 0.005,
            damp_tol: 0.05,
            required_runs: 3,
        }
    }
}

/// Pole tables per model order -> stabilization verdicts. Input: for
/// each order (ascending), the identified poles as `(omega_n, zeta)`.
#[must_use]
pub fn stabilization(orders: &[Vec<(f64, f64)>], rule: &StabilizationRule) -> Vec<PoleVerdict> {
    // Track runs: for each pole in the FINAL order, count how many
    // consecutive previous orders contain a matching pole.
    let Some(last) = orders.last() else {
        return Vec::new();
    };
    let mut verdicts = Vec::new();
    for &(wn, zeta) in last {
        let mut runs = 0usize;
        for prev in orders.iter().rev().skip(1) {
            let matched = prev.iter().any(|&(w2, z2)| {
                (w2 - wn).abs() <= rule.freq_tol * wn
                    && (z2 - zeta).abs() <= rule.damp_tol * zeta.max(1.0e-6)
            });
            if matched {
                runs += 1;
            } else {
                break;
            }
        }
        let accepted = runs + 1 >= rule.required_runs;
        verdicts.push(PoleVerdict {
            frequency_hz: wn / (2.0 * core::f64::consts::PI),
            damping_ratio: zeta,
            stable_orders: runs + 1,
            accepted,
            reason: if accepted {
                "stable-run"
            } else {
                "unstable-across-orders"
            },
        });
    }
    verdicts
}

/// Modal assurance criterion between two complex shapes:
/// `|a^H b|^2 / (a^H a)(b^H b)`.
/// Independent finite amplitude scales and a common phase do not change the
/// result. Each shape is scaled before products, so a finite nonzero shape
/// remains usable even when its physical squared norm is unrepresentable.
/// Zero shapes return zero; unequal channel counts or nonfinite components
/// return NaN and are not candidates for [`mac_pairing`].
#[must_use]
pub fn mac(a: &[C64], b: &[C64]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    let (sa, sb) = (shape_scale(a), shape_scale(b));
    if !sa.is_finite() || !sb.is_finite() {
        return f64::NAN;
    }
    scaled_mac(a, b, sa, sb)
}

// Componentwise scaling also admits finite complex values whose magnitude
// itself overflows. Never form a reciprocal: 1/scale may overflow for a
// nonzero subnormal shape even though every component/scale is bounded by one.
fn shape_scale(shape: &[C64]) -> f64 {
    let mut scale = 0.0_f64;
    for value in shape {
        if !value.re.is_finite() || !value.im.is_finite() {
            return f64::NAN;
        }
        scale = scale.max(value.re.abs()).max(value.im.abs());
    }
    scale
}

fn scaled_mac(a: &[C64], b: &[C64], sa: f64, sb: f64) -> f64 {
    if sa == 0.0 || sb == 0.0 {
        return 0.0;
    }
    let mut num = C64::ZERO;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (x, y) in a.iter().zip(b) {
        let x = C64::new(x.re / sa, x.im / sa);
        let y = C64::new(y.re / sb, y.im / sb);
        num = num + x.conj() * y;
        na += x.norm_sq();
        nb += y.norm_sq();
    }
    // Each nonzero shape has a component of magnitude one. The denominator
    // needs no absolute floor, which would make MAC depend on physical units.
    (num.norm_sq() / (na * nb)).clamp(0.0, 1.0)
}

/// Full MAC matrix (rows = `a` modes, cols = `b` modes).
#[must_use]
pub fn mac_matrix(a: &[Vec<C64>], b: &[Vec<C64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|sa| b.iter().map(|sb| mac(sa, sb)).collect())
        .collect()
}

/// Greedy MAC pairing: each `a` mode takes its best `b` match above
/// `floor`, without reuse; unmatched modes are reported with index
/// `None` — the calibration diff primitive.
#[must_use]
pub fn mac_pairing(a: &[Vec<C64>], b: &[Vec<C64>], floor: f64) -> Vec<(usize, Option<usize>, f64)> {
    let m = mac_matrix(a, b);
    let mut used = vec![false; b.len()];
    let mut out = Vec::with_capacity(a.len());
    for (i, row) in m.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (j, &v) in row.iter().enumerate() {
            if !used[j] && v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
                best = Some((j, v));
            }
        }
        match best {
            Some((j, v)) if v >= floor => {
                used[j] = true;
                out.push((i, Some(j), v));
            }
            Some((_, v)) => out.push((i, None, v)),
            None => out.push((i, None, 0.0)),
        }
    }
    out
}

/// Declared mode-table identity and frequency-comparison tolerances.
#[derive(Debug, Clone, Copy)]
pub struct ModeCompareOptions {
    /// Minimum MAC for shape-based identity, in `[0, 1]`.
    pub mac_floor: f64,
    /// Maximum absolute frequency difference [cents], finite and non-negative.
    pub max_cents: f64,
}

/// One identity pair, including frequency differences outside the admitted band.
#[derive(Debug, Clone)]
pub struct ModePair {
    /// Reference natural frequency [Hz].
    pub reference_hz: f64,
    /// Candidate natural frequency [Hz].
    pub candidate_hz: f64,
    /// Signed difference `1200 log2(candidate/reference)` [cents].
    pub cents: f64,
    /// Reference viscous damping ratio.
    pub zeta_reference: f64,
    /// Candidate viscous damping ratio.
    pub zeta_candidate: f64,
    /// MAC when both tables carry shapes on the same channels.
    pub mac: Option<f64>,
    /// Whether this identity pair also meets the declared frequency band.
    /// A high-MAC pair is retained even when this is false.
    pub within_tolerance: bool,
}

/// A one-to-one table comparison; unmatched indices refer to the input tables.
#[derive(Debug, Clone)]
pub struct ModeTableComparison {
    /// Identity pairs in reference-table order.
    pub pairs: Vec<ModePair>,
    /// Reference modes without a candidate identity match.
    pub unmatched_reference: Vec<usize>,
    /// Candidate modes not used by any reference mode.
    pub unmatched_candidate: Vec<usize>,
}

/// Compare natural frequencies, damping ratios and mode-shape identities.
///
/// With nonempty shapes on the same channels, each reference mode takes the
/// highest-MAC unused candidate above the floor. Such pairs retain their signed
/// cents error even outside `max_cents`, with `within_tolerance=false`: a shifted
/// physical mode must remain visible. Otherwise the nearest unused frequency
/// within `max_cents` is paired, without claiming a MAC. Exact ties use the lower
/// candidate index. Greedy traversal follows reference order; no global optimal
/// assignment or statistical uncertainty/coverage is claimed.
///
/// Each table must use a common shape length (zero means unavailable). Shapes
/// must have finite components and be nonzero; frequency and damping are validated.
/// Confidence-interval fields are not used as matching tolerances.
///
/// # Errors
/// [`ModalIdError::Shape`] for invalid options or malformed mode tables.
pub fn compare_mode_tables(
    reference: &[Mode],
    candidate: &[Mode],
    opts: &ModeCompareOptions,
) -> Result<ModeTableComparison, ModalIdError> {
    if !opts.mac_floor.is_finite()
        || !(0.0..=1.0).contains(&opts.mac_floor)
        || !(opts.max_cents.is_finite() && opts.max_cents >= 0.0)
    {
        return Err(ModalIdError::Shape {
            what: "mode comparison needs MAC in [0,1] and finite non-negative cents",
        });
    }
    let channels = |table: &[Mode]| -> Result<(usize, Vec<f64>), ModalIdError> {
        let width = table.first().map_or(0, |mode| mode.shape.len());
        let mut scales = Vec::with_capacity(table.len());
        for mode in table {
            if !(mode.frequency_hz > 0.0 && mode.frequency_hz.is_finite())
                || !(mode.damping_ratio >= 0.0 && mode.damping_ratio.is_finite())
                || mode.shape.len() != width
            {
                return Err(ModalIdError::Shape {
                    what: "mode table frequency, damping or channel shape",
                });
            }
            let scale = shape_scale(&mode.shape);
            if width > 0 && !(scale > 0.0 && scale.is_finite()) {
                return Err(ModalIdError::Shape {
                    what: "mode shape needs finite components and nonzero amplitude",
                });
            }
            scales.push(scale);
        }
        Ok((width, scales))
    };
    let ((reference_channels, r_scales), (candidate_channels, c_scales)) =
        (channels(reference)?, channels(candidate)?);
    let use_mac = reference_channels > 0 && reference_channels == candidate_channels;
    // Keep one scalar per mode instead of copying every sensor shape. The
    // original calibrated residues remain intact and are scaled only in MAC.
    let cents = |r: f64, c: f64| {
        // Difference of logs also handles finite extreme frequencies whose
        // ratio could overflow or underflow before taking its logarithm.
        1200.0 * (fs_math::det::ln(c) - fs_math::det::ln(r)) / core::f64::consts::LN_2
    };
    let mut used = vec![false; candidate.len()];
    let mut result = ModeTableComparison {
        pairs: Vec::new(),
        unmatched_reference: Vec::new(),
        unmatched_candidate: Vec::new(),
    };
    for (i, r) in reference.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (j, c) in candidate.iter().enumerate() {
            if used[j] {
                continue;
            }
            let score = if use_mac {
                let value = scaled_mac(&r.shape, &c.shape, r_scales[i], c_scales[j]);
                if value < opts.mac_floor {
                    continue;
                }
                value
            } else {
                if cents(r.frequency_hz, c.frequency_hz).abs() > opts.max_cents {
                    continue;
                }
                -(r.frequency_hz - c.frequency_hz).abs()
            };
            if best.is_none_or(|(_, previous)| score > previous) {
                best = Some((j, score));
            }
        }
        if let Some((j, score)) = best {
            used[j] = true;
            let c = &candidate[j];
            let delta = cents(r.frequency_hz, c.frequency_hz);
            result.pairs.push(ModePair {
                reference_hz: r.frequency_hz,
                candidate_hz: c.frequency_hz,
                cents: delta,
                zeta_reference: r.damping_ratio,
                zeta_candidate: c.damping_ratio,
                mac: use_mac.then_some(score),
                within_tolerance: delta.abs() <= opts.max_cents,
            });
        } else {
            result.unmatched_reference.push(i);
        }
    }
    result.unmatched_candidate = used
        .iter()
        .enumerate()
        .filter_map(|(j, &paired)| (!paired).then_some(j))
        .collect();
    Ok(result)
}

/// Scalar exponential-window correction when both damping ratios are
/// expressed against the SAME supplied reference frequency. Returns the
/// corrected ratio and the decay contribution divided by that frequency;
/// negative corrected damping is clamped to zero.
///
/// A fitted windowed pole has a different natural frequency. Use
/// [`correct_exponential_window_pole`] for fitted poles; [`identify`] corrects
/// both frequency and damping through that exact pole translation.
#[must_use]
pub fn correct_exponential_window(zeta_measured: f64, omega_n: f64, tau: f64) -> (f64, f64) {
    let delta = 1.0 / (tau * omega_n);
    ((zeta_measured - delta).max(0.0), delta)
}

fn exponential_window_rate(tau: f64) -> Result<f64, ModalIdError> {
    if !tau.is_finite() || tau <= 0.0 || !(1.0 / tau).is_finite() {
        return Err(ModalIdError::Shape {
            what: "window tau must be positive and finite with a finite reciprocal",
        });
    }
    Ok(1.0 / tau)
}

/// Undo a common exponential response window on an identified Laplace pole.
///
/// Multiplying the impulse response by `exp(-t/tau)` translates its pole
/// from `p` to `p - 1/tau`. Undoing this shift preserves the damped angular
/// frequency (the imaginary part), but changes BOTH the natural frequency
/// `|p|` and the damping ratio `-Re(p)/|p|`. Residues are unchanged.
///
/// The measured pole must be finite and stable or lossless. If the declared
/// window explains more decay than was measured, the corrected real part is
/// clamped to zero, retaining the existing passive damping convention.
/// This is not evidence that the fitted decay or declared window was exact.
///
/// # Errors
/// [`ModalIdError::Shape`] for an invalid time constant or measured pole.
pub fn correct_exponential_window_pole(measured: C64, tau: f64) -> Result<C64, ModalIdError> {
    let rate = exponential_window_rate(tau)?;
    if !measured.re.is_finite() || !measured.im.is_finite() || measured.re > 0.0 {
        return Err(ModalIdError::Shape {
            what: "window correction needs a finite stable or lossless measured pole",
        });
    }
    Ok(C64::new((measured.re + rate).min(0.0), measured.im))
}

fn unwindow_parameters(wn: f64, zeta: f64, tau: Option<f64>) -> Result<(f64, f64), ModalIdError> {
    let Some(tau) = tau else {
        return Ok((wn, zeta));
    };
    if !wn.is_finite() || wn <= 0.0 || !zeta.is_finite() || !(0.0..1.0).contains(&zeta) {
        return Err(ModalIdError::Shape {
            what: "window correction needs a resolved finite complex modal pair",
        });
    }
    let wd = wn * fs_math::det::sqrt((1.0 - zeta) * (1.0 + zeta));
    let pole = correct_exponential_window_pole(C64::new(-zeta * wn, wd), tau)?;
    let corrected_wn = pole.abs();
    if !corrected_wn.is_finite() || corrected_wn <= 0.0 {
        return Err(ModalIdError::Shape {
            what: "corrected modal frequency is unresolved",
        });
    }
    Ok((corrected_wn, -pole.re / corrected_wn))
}

/// Identification options.
#[derive(Debug, Clone, Copy)]
pub struct IdentifyOptions {
    /// Model orders for the stabilization ladder (ascending).
    pub min_order: usize,
    /// Final (largest) order — also the identification order.
    pub max_order: usize,
    /// Order step.
    pub order_step: usize,
    /// SNR floor (linear power ratio); below it identification
    /// REFUSES.
    pub snr_floor: f64,
    /// Stabilization rule.
    pub rule: StabilizationRule,
    /// Positive finite exponential-window time constant `tau` [s]. Corrects
    /// natural frequency, damping, and split-sample spread by pole translation.
    /// `None` leaves the measured parameters unchanged.
    pub window_tau: Option<f64>,
}

impl Default for IdentifyOptions {
    fn default() -> Self {
        IdentifyOptions {
            // Step 2 with headroom past the expected order: the
            // required_runs=3 acceptance needs >= 3 consecutive
            // orders that can HOLD every true mode (executed: a
            // step-4 ladder ending exactly at the modal count
            // accepted 1 of 10 modes).
            min_order: 4,
            max_order: 28,
            order_step: 2,
            snr_floor: 10.0,
            rule: StabilizationRule::default(),
            window_tau: None,
        }
    }
}

/// Identification outcome: the mode table plus the full
/// machine-readable evidence trail.
#[derive(Debug, Clone)]
pub struct Identification {
    /// Accepted modes, ascending in frequency.
    pub modes: Vec<Mode>,
    /// Stabilization verdicts for every final-order pole.
    pub verdicts: Vec<PoleVerdict>,
    /// Estimated SNR that passed the gate.
    pub snr: f64,
    /// Per-order pole tables `(omega_n, zeta)` (the stabilization
    /// diagram, machine-readable).
    pub diagram: Vec<Vec<(f64, f64)>>,
    /// Raw (pre-window-correction) damping ratios per accepted mode
    /// (equal to the corrected ones when no window was declared), aligned
    /// with the final corrected-frequency order of `modes`.
    pub damping_raw: Vec<f64>,
    /// Frequencies [Hz] of stabilized poles DROPPED by the residue
    /// significance gate — recorded, never silently discarded.
    pub insignificant_freqs_hz: Vec<f64>,
}

/// Poles of a fitted model as `(omega_n, zeta)` pairs (conjugate
/// pairs only — real poles are not vibration modes).
fn model_poles(model: &RationalModel) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for t in &model.terms {
        if let fs_vfit::PoleTerm::Pair { pole, .. } = t {
            let wn = pole.abs();
            let zeta = -pole.re / wn.max(f64::MIN_POSITIVE);
            out.push((wn, zeta));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Full identification pipeline on the REFERENCE channel (channel 0):
/// SNR gate, per-order vector fits (stabilization ladder), verdicts,
/// then per-channel residues at the accepted poles (shapes), window
/// correction, and split-sample confidence intervals (even/odd
/// half-grids re-identified at fixed poles; the CI is the half-spread
/// of the refit pole parameters).
///
/// # Errors
/// [`ModalIdError::SnrTooLow`] below the floor; fit failures.
pub fn identify(data: &FrfData, opts: &IdentifyOptions) -> Result<Identification, ModalIdError> {
    identify_channels(data, opts, false)
}

/// Identify shared structural poles from ALL measured response channels jointly.
///
/// Unlike the reference-channel entry point, this path does not lose a mode
/// merely because channel 0 is at its node. It uses the original fs-vfit shared
/// denominator kernel, then the same stabilization, residue/shape, window
/// correction and significance owners as [identify]. Even/odd uncertainty
/// refits also use every channel. No response averaging or union of independent
/// fitted pole lists is used.
///
/// Channels must share the frequency grid, physical input and compatible
/// calibrated response units. Shapes are residues in the original channel
/// order. Coincident poles yield a combined residue; this does not identify
/// the multiplicity or a basis of a repeated eigenspace, nor a general MIMO
/// input/output residue factorization. The existing SNR and nearest-match
/// split-sample gates and their uncertainty limitations still apply.
///
/// # Errors
/// As [identify], including refusal from the shared-pole vector-fitting owner.
pub fn identify_multichannel(
    data: &FrfData,
    opts: &IdentifyOptions,
) -> Result<Identification, ModalIdError> {
    identify_channels(data, opts, true)
}

fn fit_identification_poles(
    omega: &[f64],
    responses: &[&[C64]],
    opts: &FitOptions,
    multichannel: bool,
) -> Result<Vec<(f64, f64)>, ModalIdError> {
    if multichannel {
        let (models, _) = fs_vfit::mimo::common_pole_vector_fit(omega, responses, opts)
            .map_err(|e| ModalIdError::Fit(e.to_string()))?;
        // Every channel model carries the shared denominator, including a
        // zero-residue nodal channel. Significance uses all channels below.
        Ok(model_poles(&models[0]))
    } else {
        let outcome =
            vector_fit(omega, responses[0], opts).map_err(|e| ModalIdError::Fit(e.to_string()))?;
        Ok(model_poles(&outcome.model))
    }
}

#[allow(clippy::too_many_lines)]
fn identify_channels(
    data: &FrfData,
    opts: &IdentifyOptions,
    multichannel: bool,
) -> Result<Identification, ModalIdError> {
    data.validate()?;
    if opts.order_step == 0 || opts.min_order == 0 || opts.max_order < opts.min_order {
        return Err(ModalIdError::Shape {
            what: "ladder needs min_order >= 1, order_step >= 1, max_order >= min_order",
        });
    }
    if let Some(tau) = opts.window_tau {
        exponential_window_rate(tau)?;
    }
    let snr = estimate_snr(data);
    if snr < opts.snr_floor {
        return Err(ModalIdError::SnrTooLow {
            snr,
            floor: opts.snr_floor,
        });
    }
    let omega = &data.omega;
    let responses: Vec<&[C64]> = if multichannel {
        data.channels
            .iter()
            .map(|channel| channel.h.as_slice())
            .collect()
    } else {
        vec![data.channels[0].h.as_slice()]
    };
    let fit_opts = FitOptions {
        fit_e: false,
        iterations: 60,
        ..FitOptions::new(opts.max_order)
    };
    // Stabilization ladder.
    let mut diagram: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut order = opts.min_order;
    while order <= opts.max_order {
        let fo = FitOptions { order, ..fit_opts };
        diagram.push(fit_identification_poles(
            omega,
            &responses,
            &fo,
            multichannel,
        )?);
        order += opts.order_step;
    }
    let verdicts = stabilization(&diagram, &opts.rule);
    // Accepted poles -> full pole set for the residue passes.
    let accepted: Vec<(f64, f64, usize)> = verdicts
        .iter()
        .filter(|v| v.accepted)
        .map(|v| {
            (
                v.frequency_hz * 2.0 * core::f64::consts::PI,
                v.damping_ratio,
                v.stable_orders,
            )
        })
        .collect();
    if accepted.is_empty() {
        return Err(ModalIdError::NoStablePoles);
    }
    // Merge near-duplicate accepted poles (a spare pole parked on an
    // already-identified resonance stabilizes too — executed: 201.000
    // and 201.002 Hz both accepted). The merge tolerance is FIVE
    // TIMES TIGHTER than the cross-order match tolerance: the two
    // roles differ, and merging at the match tolerance swallowed a
    // genuine 0.5%-separated close pair (executed).
    // Within a duplicate cluster keep the pole with the LONGEST
    // stable run (executed failure: keeping the first kept a spare
    // pole 0.1 Hz below the true mode and biased its damping 5e-4).
    let merge_tol = opts.rule.freq_tol / 5.0;
    let mut merged: Vec<(f64, f64, usize)> = Vec::with_capacity(accepted.len());
    for &(wn, zeta, runs) in &accepted {
        match merged.last_mut() {
            Some(last) if (wn - last.0).abs() <= merge_tol * wn => {
                if runs > last.2 {
                    *last = (wn, zeta, runs);
                }
            }
            _ => merged.push((wn, zeta, runs)),
        }
    }
    let accepted: Vec<(f64, f64)> = merged.into_iter().map(|(w, z, _)| (w, z)).collect();
    // terms_from_poles expects the EXPANDED conjugate-complete list
    // (its count reconciliation folds pairs to real otherwise —
    // executed: upper-half-only input silently produced zero shapes).
    let poles: Vec<C64> = accepted
        .iter()
        .flat_map(|&(wn, zeta)| {
            let re = -zeta * wn;
            let im = wn * fs_math::det::sqrt((1.0 - zeta * zeta).max(0.0));
            [C64::new(re, im), C64::new(re, -im)]
        })
        .collect();
    let terms = terms_from_poles(&poles);
    // Shapes: per-channel residues at the SHARED accepted poles.
    let mut shapes: Vec<Vec<C64>> = vec![Vec::new(); accepted.len()];
    let residue_opts = FitOptions {
        order: 2 * accepted.len(),
        ..fit_opts
    };
    let joint_residues = if multichannel {
        Some(
            fs_vfit::mimo::common_pole_residue_fit(omega, &responses, &terms, &residue_opts)
                .map_err(|e| ModalIdError::Fit(e.to_string()))?
                .0,
        )
    } else {
        None
    };
    for (channel_index, ch) in data.channels.iter().enumerate() {
        let single_model;
        let model = if let Some(models) = &joint_residues {
            &models[channel_index]
        } else {
            single_model = residue_fit_at_poles(omega, &ch.h, &terms, &residue_opts)
                .map_err(|e| ModalIdError::Fit(e.to_string()))?
                .model;
            &single_model
        };
        // Match model pair terms back to accepted poles by frequency.
        for (k, &(wn, _)) in accepted.iter().enumerate() {
            let mut best: Option<(f64, C64)> = None;
            for t in &model.terms {
                if let fs_vfit::PoleTerm::Pair { pole, residue } = t {
                    let d = (pole.abs() - wn).abs();
                    if best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, *residue));
                    }
                }
            }
            shapes[k].push(best.map_or(C64::ZERO, |(_, r)| r));
        }
    }
    // Residue-significance gate: a stable spare pole that models the
    // noise floor carries residues orders below the physical modes
    // (executed: a band-edge spare survived stabilization with a
    // ~1e-5-relative shape and poisoned MAC pairing). Drop modes whose
    // largest channel residue is below 1e-4 of the global largest.
    let mut peak = f64::MIN_POSITIVE;
    for sh in &shapes {
        for r in sh {
            peak = peak.max(r.abs());
        }
    }
    let significant: Vec<bool> = shapes
        .iter()
        .map(|sh| sh.iter().any(|r| r.abs() >= 1.0e-4 * peak))
        .collect();
    let insignificant_freqs_hz: Vec<f64> = accepted
        .iter()
        .zip(&significant)
        .filter_map(|(&(wn, _), &sig)| {
            if sig {
                None
            } else {
                Some(wn / (2.0 * core::f64::consts::PI))
            }
        })
        .collect();
    let accepted: Vec<(f64, f64)> = accepted
        .iter()
        .zip(&significant)
        .filter_map(|(&p, &sig)| if sig { Some(p) } else { None })
        .collect();
    let shapes: Vec<Vec<C64>> = shapes
        .into_iter()
        .zip(&significant)
        .filter_map(|(sh, &sig)| if sig { Some(sh) } else { None })
        .collect();
    // Split-sample CI: refit poles on even/odd half-grids at the final
    // order and report the half-spread of the matched parameters.
    let half = |parity: usize| -> Result<Vec<(f64, f64)>, ModalIdError> {
        let om: Vec<f64> = omega
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == parity)
            .map(|(_, &w)| w)
            .collect();
        let hh: Vec<Vec<C64>> = responses
            .iter()
            .map(|channel| {
                channel
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % 2 == parity)
                    .map(|(_, &v)| v)
                    .collect()
            })
            .collect();
        let references: Vec<&[C64]> = hh.iter().map(Vec::as_slice).collect();
        fit_identification_poles(&om, &references, &fit_opts, multichannel)
    };
    let (even, odd) = (half(0)?, half(1)?);
    // Nearest-match with a CAP (review finding: an uncapped nearest
    // silently pairs to a wrong pole; an unmatched half-grid fit must
    // yield an INVALID (NaN) interval, not a zero one).
    let nearest = |set: &[(f64, f64)], wn: f64| -> Option<(f64, f64)> {
        set.iter()
            .min_by(|a, b| (a.0 - wn).abs().total_cmp(&(b.0 - wn).abs()))
            .filter(|&&(w2, _)| (w2 - wn).abs() <= opts.rule.freq_tol * wn)
            .copied()
    };
    let mut modes = Vec::with_capacity(accepted.len());
    let mut damping_raw = Vec::with_capacity(accepted.len());
    for (k, &(wn, zeta)) in accepted.iter().enumerate() {
        let (f_ci, z_ci) = match (nearest(&even, wn), nearest(&odd, wn)) {
            (Some((fe, ze)), Some((fo_, zo))) => {
                // Match on the measured spectrum first, then transform each
                // half-grid estimate before reporting its physical spread.
                let (fe, ze) = unwindow_parameters(fe, ze, opts.window_tau)?;
                let (fo_, zo) = unwindow_parameters(fo_, zo, opts.window_tau)?;
                (
                    0.5 * (fe - fo_).abs() / (2.0 * core::f64::consts::PI),
                    0.5 * (ze - zo).abs(),
                )
            }
            // A half-grid that cannot re-find the pole means the
            // uncertainty is UNKNOWN: NaN, never zero.
            _ => (f64::NAN, f64::NAN),
        };
        damping_raw.push(zeta);
        let (wn_corr, zeta_corr) = unwindow_parameters(wn, zeta, opts.window_tau)?;
        modes.push(Mode {
            frequency_hz: wn_corr / (2.0 * core::f64::consts::PI),
            damping_ratio: zeta_corr,
            shape: shapes[k].clone(),
            frequency_ci_hz: f_ci,
            damping_ci: z_ci,
        });
    }
    if opts.window_tau.is_some() {
        // Undoing a common decay shift can reorder natural frequencies when
        // modes have different damping. Keep shapes and raw damping attached
        // to their own mode, rather than retaining the windowed ordering.
        let mut ordered: Vec<_> = modes.into_iter().zip(damping_raw).collect();
        ordered.sort_by(|a, b| a.0.frequency_hz.total_cmp(&b.0.frequency_hz));
        (modes, damping_raw) = ordered.into_iter().unzip();
    }
    Ok(Identification {
        modes,
        verdicts,
        snr,
        diagram,
        damping_raw,
        insignificant_freqs_hz,
    })
}
