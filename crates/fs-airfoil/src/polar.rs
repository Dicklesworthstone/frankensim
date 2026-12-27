//! Shared section polar built from cited `fs-matdb` airfoil cards
//! (bead `frankensim-rc-1109-root-3gc12.11.20.1`).
//!
//! Combines:
//! - **attached lift & quarter-chord moment** computed from exact Glauert
//!   thin-airfoil theory on the declared mean line (symmetric, parabolic, or
//!   NACA four-digit with arbitrary `p = x_f/c in (0, 1)`);
//! - **profile drag & stall angles** read verbatim from the cited card without
//!   extrapolation;
//! - **separated flow** from either the card's post-stall table, the analytic
//!   [`crate::flat_plate_separated`] model, or strict [`CoefficientTable::eval_strict`]
//!   residual tables;
//! - **fail-closed named refusals** outside the card's Reynolds-number and
//!   angle-of-attack domains.

#![deny(unsafe_code)]

use core::f64::consts::{LN_10, PI};

use fs_blake3::{ContentHash, hash_domain};
use fs_matdb::airfoil::validate_airfoil_property_key;
use fs_matdb::{ClaimSet, MaterialCard, NormalizedMaterialCardPack, PropertyValue};
use fs_math::det;

use crate::table::CoefficientTable;
use crate::{
    MAX_ABS_ALPHA_RAD, MAX_CAMBER_RATIO, Refusal, SectionCoefficients, admit_query, body_to_wind,
    flat_plate_separated, thin_airfoil,
};

/// Declared camber mean line used to compute attached-flow lift and
/// quarter-chord pitching moment via Glauert thin-airfoil theory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeanLine {
    /// Zero-camber symmetrical section (`alpha_0 = 0`, `cm_c/4 = 0`).
    Symmetric,
    /// Parabolic camber line peaking at mid-chord (`x_f/c = 0.5`).
    Parabolic {
        /// Maximum camber ratio `f/c` in `[0, MAX_CAMBER_RATIO]`.
        camber_ratio: f64,
    },
    /// NACA four-digit piecewise-parabolic camber line (`m` at `p = x_f/c`).
    ///
    /// Reduces bit-identically to [`Self::Parabolic`] when `max_camber_pos == 0.5`
    /// and to [`Self::Symmetric`] when `max_camber == 0.0`.
    NacaFourDigit {
        /// Maximum camber ratio `m = f/c` in `[0, MAX_CAMBER_RATIO]`.
        max_camber: f64,
        /// Chordwise location `p = x_f/c` of maximum camber (strictly inside `(0, 1)` when `m > 0`).
        max_camber_pos: f64,
    },
}

/// Aerodynamic flow regime reported alongside [`SectionCoefficients`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarRegime {
    /// Inside `[alpha_stall_neg(Re), alpha_stall_pos(Re)]`: lift and moment are
    /// computed from thin-airfoil theory on the declared mean line; drag is read
    /// from the cited card.
    Attached,
    /// Between stall onset and full separation (`(alpha_stall, alpha_sep)`).
    Transitional,
    /// At or beyond full separation (`alpha >= alpha_sep_pos` or `alpha <= alpha_sep_neg`).
    Separated,
}

/// Coefficients and analytical partial derivatives of the selected polar piece.
/// A coefficient table or regime seam can be nonsmooth: these partials describe
/// the selected branch, not a differentiability claim across that seam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarSample {
    /// The exact same coefficient values returned by [`SectionPolar::eval`].
    pub coefficients: SectionCoefficients,
    /// Partials with respect to geometric incidence [per radian].
    pub d_alpha: SectionCoefficients,
    /// Partials with respect to Reynolds number (not its logarithm).
    pub d_re: SectionCoefficients,
    /// Regime selected by the original coefficient evaluator.
    pub regime: PolarRegime,
}

/// Selection of how [`SectionPolar`] evaluates angles beyond the card's
/// attached stall envelope `[alpha_stall_neg(Re), alpha_stall_pos(Re)]`.
#[derive(Clone, Debug, PartialEq)]
pub enum SeparatedModel {
    /// Interpolate the card's own tabulated `section_lift_coefficient` and
    /// `section_profile_drag_coefficient` (and `section_moment_coefficient_quarter_chord`
    /// when present, else [`crate::flat_plate_separated`] moment) strictly within
    /// the card's angle-of-attack domain. Reproduces every post-stall knot exactly.
    CardTable,
    /// Blend with a smooth cubic Hermite weight `w = 3 t² - 2 t³` over
    /// `[alpha_stall, alpha_sep]` from the held stall state `(cl_thin(a_stall),
    /// cd_card(a_stall), cm_thin(a_stall))` into [`crate::flat_plate_separated`]
    /// rotated to wind axes (`C⁰` at `alpha_stall` without post-stall lift overshoot,
    /// `C¹` at `alpha_sep`).
    ///
    /// When `allow_alpha_beyond_card` is `false`, queries outside the card's
    /// declared drag/lift alpha span are refused; when `true`, separated queries
    /// are permitted across `[-pi, pi]` while still strictly enforcing the card's
    /// Reynolds-number domain `[re_min, re_max]`.
    FlatPlate {
        /// Whether angles outside the card's tabulated `alpha` span (still within `[-pi, pi]`)
        /// are admitted on the flat-plate branch.
        allow_alpha_beyond_card: bool,
    },
    /// Add strict [`CoefficientTable::eval_strict`] residuals to the
    /// [`crate::flat_plate_separated`] wind-axis baseline outside the attached range.
    ResidualTables {
        /// Residual lift table (`cl` increment over flat-plate baseline).
        lift_residual: Box<CoefficientTable>,
        /// Residual drag table (`cd` increment over flat-plate baseline).
        drag_residual: Box<CoefficientTable>,
        /// Optional residual quarter-chord moment table.
        moment_residual: Option<Box<CoefficientTable>>,
    },
}

/// One immutable, validated constant-Reynolds-number angle-of-attack curve
/// `(alpha_rad, value)`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReAlphaSlice {
    /// Reynolds number `Re > 0`.
    reynolds: f64,
    /// Precomputed `log10(Re)` for zero-allocation queries.
    log10_re: f64,
    /// Strictly increasing `(alpha_rad, value)` knots.
    knots: Vec<(f64, f64)>,
}

impl ReAlphaSlice {
    /// Construct and validate a constant-Reynolds-number slice.
    ///
    /// # Errors
    /// Returns `polar-card-invalid` on non-finite, non-positive `Re`, empty
    /// knot lists, or non-strictly-increasing abscissae.
    pub fn new(reynolds: f64, knots: Vec<(f64, f64)>) -> Result<Self, Refusal> {
        if !reynolds.is_finite() || reynolds <= 0.0 {
            return Err(polar_invalid("slice Reynolds number must be finite and positive"));
        }
        if knots.is_empty() {
            return Err(polar_invalid("slice knot table must not be empty"));
        }
        for (idx, &(a, v)) in knots.iter().enumerate() {
            if !a.is_finite() || !v.is_finite() {
                return Err(polar_invalid("slice knots must all be finite"));
            }
            if idx > 0 && a <= knots[idx - 1].0 {
                return Err(polar_invalid("slice alpha knots must be strictly increasing"));
            }
        }
        Ok(Self {
            reynolds,
            log10_re: log10_det(reynolds),
            knots,
        })
    }

    /// Reynolds number `Re > 0` for this slice.
    #[must_use]
    pub const fn reynolds(&self) -> f64 {
        self.reynolds
    }

    /// Validated strictly increasing `(alpha_rad, value)` knots.
    #[must_use]
    pub fn knots(&self) -> &[(f64, f64)] {
        &self.knots
    }

    fn contains_alpha(&self, alpha_rad: f64) -> bool {
        let lo = self.knots[0].0;
        let hi = self.knots[self.knots.len() - 1].0;
        alpha_rad >= lo && alpha_rad <= hi
    }

    fn eval_alpha(&self, alpha_rad: f64, channel: &str) -> Result<f64, Refusal> {
        let lo = self.knots[0].0;
        let hi = self.knots[self.knots.len() - 1].0;
        if alpha_rad < lo || alpha_rad > hi {
            return Err(alpha_refusal(alpha_rad, lo, hi, channel));
        }
        if alpha_rad == lo {
            return Ok(self.knots[0].1);
        }
        if alpha_rad == hi {
            return Ok(self.knots[self.knots.len() - 1].1);
        }
        let pos = self.knots.partition_point(|&(a, _)| a < alpha_rad);
        if self.knots[pos].0 == alpha_rad {
            return Ok(self.knots[pos].1);
        }
        let (a0, y0) = self.knots[pos - 1];
        let (a1, y1) = self.knots[pos];
        let t = (alpha_rad - a0) / (a1 - a0);
        Ok(y0 + t * (y1 - y0))
    }

    fn alpha_derivative(&self, alpha_rad: f64) -> f64 {
        if self.knots.len() == 1 {
            return 0.0;
        }
        let right = self.knots.partition_point(|&(a, _)| a < alpha_rad).max(1);
        let (a0, y0) = self.knots[right - 1];
        let (a1, y1) = self.knots[right];
        (y1 - y0) / (a1 - a0)
    }
}

/// Pure, provenance-bound airfoil section polar shared by `fs-wing` and `fs-airscrew`.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionPolar {
    pack_id: String,
    pack_hash: Option<ContentHash>,
    mean_line: MeanLine,
    thickness_ratio: f64,
    symmetric: bool,
    re_min: f64,
    re_max: f64,
    stall_pos_rad: Vec<(f64, f64)>,
    stall_neg_rad: Vec<(f64, f64)>,
    sep_pos_rad: Vec<(f64, f64)>,
    sep_neg_rad: Vec<(f64, f64)>,
    drag_slices: Vec<ReAlphaSlice>,
    lift_slices: Vec<ReAlphaSlice>,
    moment_slices: Vec<ReAlphaSlice>,
    aerodynamic_center_x: Vec<(f64, f64)>,
    separated: SeparatedModel,
}

/// Evaluate Glauert thin-airfoil theory on an explicit [`MeanLine`].
///
/// For `MeanLine::Symmetric` (`m = 0`), `cl = 2π α`, `cm_c/4 = 0`.
/// For `MeanLine::Parabolic { camber_ratio }` (and `NacaFourDigit` with
/// `max_camber_pos == 0.5`), this delegates identically to [`crate::thin_airfoil`].
/// For `MeanLine::NacaFourDigit { max_camber: m, max_camber_pos: p }`, it computes
/// the exact closed-form Fourier integrals `A_0, A_1, A_2` over `[0, theta_p]` and
/// `[theta_p, pi]` where `cos(theta_p) = 1 - 2p`:
/// - `cl = 2π (A_0 + A_1 / 2)`
/// - `cm_c/4 = (π / 4) (A_2 - A_1)`
/// - `cd = 0` (inviscid attached baseline).
///
/// # Errors
/// Returns query refusals from [`admit_query`] and `camber-outside-domain` for
/// invalid `m` or `p`.
pub fn thin_airfoil_mean_line(
    alpha_rad: f64,
    mean_line: MeanLine,
    log10_re: f64,
) -> Result<SectionCoefficients, Refusal> {
    admit_query(alpha_rad, log10_re)?;
    let (m, p) = match mean_line {
        MeanLine::Symmetric => return thin_airfoil(alpha_rad, 0.0, log10_re),
        MeanLine::Parabolic { camber_ratio } => {
            return thin_airfoil(alpha_rad, camber_ratio, log10_re);
        }
        MeanLine::NacaFourDigit {
            max_camber,
            max_camber_pos,
        } => (max_camber, max_camber_pos),
    };
    if !m.is_finite() || !p.is_finite() {
        return Err(Refusal {
            code: "non-finite-input",
            message: format!("mean line (m={m:?}, p={p:?}) must be finite"),
            ranked_repairs: vec!["supply finite camber ratio and camber position".into()],
        });
    }
    if !(0.0..=MAX_CAMBER_RATIO).contains(&m) {
        return Err(Refusal {
            code: "camber-outside-domain",
            message: format!("camber ratio {m} outside admitted [0, {MAX_CAMBER_RATIO}]"),
            ranked_repairs: vec!["camber is a fraction of chord (e.g. 0.02 for NACA 2412)".into()],
        });
    }
    if m == 0.0 {
        if !(0.0..=1.0).contains(&p) {
            return Err(Refusal {
                code: "camber-outside-domain",
                message: format!("camber position {p} outside admitted [0, 1]"),
                ranked_repairs: vec!["use 0.0 for symmetric sections".into()],
            });
        }
        return thin_airfoil(alpha_rad, 0.0, log10_re);
    }
    if p <= 0.0 || p >= 1.0 {
        return Err(Refusal {
            code: "camber-outside-domain",
            message: format!(
                "cambered NACA 4-digit max-camber position {p} must be strictly inside (0, 1)"
            ),
            ranked_repairs: vec!["use a chord fraction in (0, 1), e.g. 0.4 for NACA 2412".into()],
        });
    }
    if p == 0.5 {
        return thin_airfoil(alpha_rad, m, log10_re);
    }

    let cos_tp = 1.0 - 2.0 * p;
    let sin_tp = 2.0 * det::sqrt(p * (1.0 - p));
    let tp = det::atan2(sin_tp, cos_tp);
    let sin_2tp = 2.0 * sin_tp * cos_tp;

    let c1 = m / (p * p);
    let one_m_p = 1.0 - p;
    let c2 = m / (one_m_p * one_m_p);

    let i0_1 = sin_tp - tp * cos_tp;
    let i0_2 = -PI * cos_tp - i0_1;
    let a0 = alpha_rad - (c1 * i0_1 + c2 * i0_2) / PI;

    let i1_1 = 0.5 * tp - 0.25 * sin_2tp;
    let i1_2 = 0.5 * PI - i1_1;
    let a1 = (2.0 / PI) * (c1 * i1_1 + c2 * i1_2);

    let i2_1 = (sin_tp * sin_tp * sin_tp) / 3.0;
    let a2 = (2.0 / PI) * (c1 - c2) * i2_1;

    Ok(SectionCoefficients {
        cl: 2.0 * PI * (a0 + 0.5 * a1),
        cd: 0.0,
        cm_quarter: 0.25 * PI * (a2 - a1),
    })
}

/// Exact zero-lift angle of attack `alpha_0` [rad] for a [`MeanLine`] under
/// thin-airfoil theory (`cl(alpha_0) = 0`).
///
/// # Errors
/// Propagates mean-line validation errors from [`thin_airfoil_mean_line`].
pub fn zero_lift_angle_rad(mean_line: MeanLine) -> Result<f64, Refusal> {
    let at_zero = thin_airfoil_mean_line(0.0, mean_line, 6.0)?;
    Ok(-at_zero.cl / (2.0 * PI))
}

/// The angle of attack [rad] at which the stream meets the leading edge of a thin section smoothly, so that
/// `A_0 = 0` and nothing has to flow round the edge (Theodorsen's ideal angle). Zero for a symmetric or
/// parabolic line; positive when the deepest camber lies ahead of mid-chord.
///
/// # Errors
/// Propagates mean-line validation errors from [`thin_airfoil_mean_line`].
pub fn smooth_entry_angle_rad(mean_line: MeanLine) -> Result<f64, Refusal> {
    thin_airfoil_mean_line(0.0, mean_line, 6.0)?;
    let MeanLine::NacaFourDigit {
        max_camber: m,
        max_camber_pos: p,
    } = mean_line
    else {
        return Ok(0.0);
    };
    if m == 0.0 || p == 0.5 {
        return Ok(0.0);
    }
    let cos_tp = 1.0 - 2.0 * p;
    let sin_tp = 2.0 * det::sqrt(p * (1.0 - p));
    let ahead = sin_tp - det::atan2(sin_tp, cos_tp) * cos_tp;
    let behind = -PI * cos_tp - ahead;
    Ok((m / (p * p) * ahead + m / ((1.0 - p) * (1.0 - p)) * behind) / PI)
}

impl SectionPolar {
    /// Decode a canonical `.fsmcdpk` material card pack from bytes and build a
    /// [`SectionPolar`].
    ///
    /// # Errors
    /// Returns `polar-card-invalid` if pack decoding or airfoil schema checks fail.
    pub fn from_pack_bytes(bytes: &[u8], separated: SeparatedModel) -> Result<Self, Refusal> {
        let pack = NormalizedMaterialCardPack::from_bytes(bytes)
            .map_err(|e| polar_invalid(&format!("failed to decode airfoil material pack: {e}")))?;
        Self::from_material_pack(&pack, separated)
    }

    /// Decode a canonical `.fsmcdpk` material card pack after verifying its
    /// pinned [`ContentHash`], then build a [`SectionPolar`].
    ///
    /// # Errors
    /// Returns `polar-card-invalid` on hash mismatch, decode failure, or schema refusal.
    pub fn from_pack_bytes_verified(
        expected: ContentHash,
        bytes: &[u8],
        separated: SeparatedModel,
    ) -> Result<Self, Refusal> {
        let pack = NormalizedMaterialCardPack::from_bytes_verified(expected, bytes)
            .map_err(|e| polar_invalid(&format!("failed to verify airfoil material pack: {e}")))?;
        Self::from_material_pack(&pack, separated)
    }

    /// Build a [`SectionPolar`] directly from a verified `fs-matdb` material card pack.
    ///
    /// Every claim key in the pack is checked against [`validate_airfoil_property_key`].
    ///
    /// # Errors
    /// Returns `polar-card-invalid` if required geometry, stall, or drag claims are
    /// missing, fail dimension validation, or carry malformed validity domains;
    /// validates any [`SeparatedModel::ResidualTables`] strictly.
    pub fn from_material_pack(
        pack: &NormalizedMaterialCardPack,
        separated: SeparatedModel,
    ) -> Result<Self, Refusal> {
        Self::from_claims(
            pack.pack_id().to_owned(),
            Some(pack.content_hash()),
            pack.claims_pack().claims(),
            separated,
        )
    }

    /// Build a [`SectionPolar`] directly from a decoded `fs-matdb` [`MaterialCard`].
    ///
    /// Every claim key in the card is checked against [`validate_airfoil_property_key`].
    ///
    /// # Errors
    /// Same as [`Self::from_material_pack`].
    pub fn from_material_card(
        card: &MaterialCard,
        separated: SeparatedModel,
    ) -> Result<Self, Refusal> {
        Self::from_claims(
            card.id().to_string(),
            Some(card.content_hash()),
            card.claims(),
            separated,
        )
    }

    fn from_claims(
        pack_id: String,
        pack_hash: Option<ContentHash>,
        claims: &ClaimSet,
        separated: SeparatedModel,
    ) -> Result<Self, Refusal> {
        for (_, claim) in claims.claims_ordered() {
            validate_airfoil_property_key(&claim.key).map_err(|msg| {
                polar_invalid(&format!(
                    "claim {:?} failed airfoil schema check: {msg}",
                    claim.key.name()
                ))
            })?;
        }

        let (max_camber, camber_re) = read_single_scalar(claims, "airfoil_max_camber_ratio")?;
        let (max_camber_pos, cpos_re) = read_single_scalar(claims, "airfoil_max_camber_position")?;
        let (thickness_ratio, thick_re) = read_single_scalar(claims, "airfoil_thickness_ratio")?;
        let (sym_flag, sym_re) = read_single_scalar(claims, "airfoil_is_symmetric")?;
        let symmetric = if sym_flag == 1.0 {
            if max_camber != 0.0 {
                return Err(polar_invalid(
                    "airfoil_is_symmetric=1 requires airfoil_max_camber_ratio=0",
                ));
            }
            true
        } else if sym_flag == 0.0 {
            false
        } else {
            return Err(polar_invalid("airfoil_is_symmetric must be exactly 0 or 1"));
        };

        let mean_line = if max_camber == 0.0 {
            MeanLine::Symmetric
        } else if max_camber_pos == 0.5 {
            MeanLine::Parabolic {
                camber_ratio: max_camber,
            }
        } else {
            MeanLine::NacaFourDigit {
                max_camber,
                max_camber_pos,
            }
        };

        let (stall_pos_rad, sp_re) = read_re_curve(claims, "section_stall_angle_positive")?;
        let (stall_neg_rad, sn_re) = read_re_curve(claims, "section_stall_angle_negative")?;
        let (sep_pos_rad, ep_re) = read_re_curve(claims, "section_separated_angle_positive")?;
        let (sep_neg_rad, en_re) = read_re_curve(claims, "section_separated_angle_negative")?;
        let drag_slices = read_re_alpha_slices(claims, "section_profile_drag_coefficient")?;
        // Optional when `separated` is `FlatPlate` or `ResidualTables`; `from_parts` enforces
        // presence for `SeparatedModel::CardTable`.
        let lift_slices = read_optional_re_alpha_slices(claims, "section_lift_coefficient")?;
        let moment_slices =
            read_optional_re_alpha_slices(claims, "section_moment_coefficient_quarter_chord")?;
        let (aerodynamic_center_x, _) =
            read_optional_re_curve(claims, "section_aerodynamic_center_x_over_c")?;

        let mut polar = Self::from_parts(
            pack_id,
            pack_hash,
            mean_line,
            thickness_ratio,
            symmetric,
            stall_pos_rad,
            stall_neg_rad,
            sep_pos_rad,
            sep_neg_rad,
            drag_slices,
            lift_slices,
            moment_slices,
            aerodynamic_center_x,
            separated,
        )?;
        // Honor any narrower `reynolds_number` ValidityDomain declared on pack claims.
        for bound in [camber_re, cpos_re, thick_re, sym_re, sp_re, sn_re, ep_re, en_re]
            .into_iter()
            .flatten()
        {
            polar.re_min = polar.re_min.max(bound.0);
            polar.re_max = polar.re_max.min(bound.1);
        }
        if polar.re_min > polar.re_max {
            return Err(polar_invalid(
                "airfoil pack claims have an empty common reynolds_number validity domain",
            ));
        }
        verify_stall_ordering_domain(
            polar.re_min,
            polar.re_max,
            &polar.drag_slices,
            &polar.stall_pos_rad,
            &polar.stall_neg_rad,
            &polar.sep_pos_rad,
            &polar.sep_neg_rad,
        )?;
        Ok(polar)
    }

    /// Construct a [`SectionPolar`] from explicit validated curves (useful for
    /// analytic baselines and unit tests without synthesizing an on-disk pack).
    ///
    /// # Errors
    /// Returns `polar-card-invalid` or mean-line/table validation refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        pack_id: String,
        pack_hash: Option<ContentHash>,
        mean_line: MeanLine,
        thickness_ratio: f64,
        symmetric: bool,
        stall_pos_rad: Vec<(f64, f64)>,
        stall_neg_rad: Vec<(f64, f64)>,
        sep_pos_rad: Vec<(f64, f64)>,
        sep_neg_rad: Vec<(f64, f64)>,
        mut drag_slices: Vec<ReAlphaSlice>,
        mut lift_slices: Vec<ReAlphaSlice>,
        mut moment_slices: Vec<ReAlphaSlice>,
        aerodynamic_center_x: Vec<(f64, f64)>,
        separated: SeparatedModel,
    ) -> Result<Self, Refusal> {
        if pack_id.trim().is_empty() {
            return Err(polar_invalid("polar pack_id must not be empty"));
        }
        if !thickness_ratio.is_finite() || !(0.0..=0.5).contains(&thickness_ratio) {
            return Err(polar_invalid("thickness_ratio must be finite and in [0, 0.5]"));
        }
        thin_airfoil_mean_line(0.0, mean_line, 6.0)?;
        if symmetric && !matches!(mean_line, MeanLine::Symmetric) {
            return Err(polar_invalid("symmetric polar requires MeanLine::Symmetric"));
        }
        if drag_slices.is_empty() {
            return Err(polar_invalid("drag_slices must contain at least one Re slice"));
        }
        sort_and_verify_slices(&mut drag_slices, true, symmetric)?;
        if !lift_slices.is_empty() {
            sort_and_verify_slices(&mut lift_slices, false, symmetric)?;
        }
        if !moment_slices.is_empty() {
            sort_and_verify_slices(&mut moment_slices, false, symmetric)?;
        }
        if matches!(separated, SeparatedModel::CardTable) && lift_slices.is_empty() {
            return Err(polar_invalid(
                "SeparatedModel::CardTable requires section_lift_coefficient slices",
            ));
        }
        if let SeparatedModel::ResidualTables {
            lift_residual,
            drag_residual,
            moment_residual,
        } = &separated
        {
            admit_residual_table(lift_residual)?;
            admit_residual_table(drag_residual)?;
            if let Some(cm_res) = moment_residual {
                admit_residual_table(cm_res)?;
            }
        }
        verify_re_curve(&stall_pos_rad, "section_stall_angle_positive")?;
        verify_re_curve(&stall_neg_rad, "section_stall_angle_negative")?;
        verify_re_curve(&sep_pos_rad, "section_separated_angle_positive")?;
        verify_re_curve(&sep_neg_rad, "section_separated_angle_negative")?;
        if !aerodynamic_center_x.is_empty() {
            verify_re_curve(&aerodynamic_center_x, "section_aerodynamic_center_x_over_c")?;
        }

        let mut re_min = drag_slices[0].reynolds;
        let mut re_max = drag_slices[drag_slices.len() - 1].reynolds;
        for curve in [&stall_pos_rad, &stall_neg_rad, &sep_pos_rad, &sep_neg_rad] {
            re_min = re_min.max(curve[0].0);
            re_max = re_max.min(curve[curve.len() - 1].0);
        }
        if matches!(separated, SeparatedModel::CardTable) {
            re_min = re_min.max(lift_slices[0].reynolds);
            re_max = re_max.min(lift_slices[lift_slices.len() - 1].reynolds);
        }
        // Intersect with global fs-airfoil [1e4, 1e8] domain so `reynolds_domain()`,
        // `stall_angles_rad()`, `in_domain()`, and `eval()` report the exact same envelope.
        re_min = re_min.max(1.0e4);
        re_max = re_max.min(1.0e8);
        if re_min > re_max {
            return Err(polar_invalid(
                "drag, lift, and stall curves have an empty common Reynolds-number domain inside [1e4, 1e8]",
            ));
        }
        verify_stall_ordering_domain(
            re_min,
            re_max,
            &drag_slices,
            &stall_pos_rad,
            &stall_neg_rad,
            &sep_pos_rad,
            &sep_neg_rad,
        )?;

        Ok(Self {
            pack_id,
            pack_hash,
            mean_line,
            thickness_ratio,
            symmetric,
            re_min,
            re_max,
            stall_pos_rad,
            stall_neg_rad,
            sep_pos_rad,
            sep_neg_rad,
            drag_slices,
            lift_slices,
            moment_slices,
            aerodynamic_center_x,
            separated,
        })
    }

    /// Source pack identifier.
    #[must_use]
    pub fn pack_id(&self) -> &str {
        &self.pack_id
    }

    /// Content hash of the source `fs-matdb` pack, if loaded from a compiled pack.
    #[must_use]
    pub const fn pack_hash(&self) -> Option<ContentHash> {
        self.pack_hash
    }

    /// Declared camber mean line used for computed attached lift and moment.
    #[must_use]
    pub const fn mean_line(&self) -> MeanLine {
        self.mean_line
    }

    /// Declared maximum thickness-to-chord ratio `t/c`.
    #[must_use]
    pub const fn thickness_ratio(&self) -> f64 {
        self.thickness_ratio
    }

    /// Whether exact symmetrical-section reflection is enabled for `alpha < 0`.
    #[must_use]
    pub const fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    /// Admitted inclusive Reynolds-number domain `[re_min, re_max]`.
    #[must_use]
    pub const fn reynolds_domain(&self) -> (f64, f64) {
        (self.re_min, self.re_max)
    }

    /// Deterministic BLAKE3 digest covering provenance, mean line, regime curves,
    /// coefficient slices, and separated-flow model selection.
    #[must_use]
    pub fn identity_hash(&self) -> ContentHash {
        let mut buf = Vec::with_capacity(256);
        let push_f64 = |b: &mut Vec<u8>, x: f64| {
            let v = if x == 0.0 { 0.0 } else { x };
            b.extend_from_slice(&v.to_bits().to_le_bytes());
        };
        let push_len = |b: &mut Vec<u8>, n: usize| {
            b.extend_from_slice(&(n as u64).to_le_bytes());
        };
        let push_curve = |b: &mut Vec<u8>, pts: &[(f64, f64)]| {
            push_len(b, pts.len());
            for &(x, y) in pts {
                push_f64(b, x);
                push_f64(b, y);
            }
        };
        let push_slices = |b: &mut Vec<u8>, slices: &[ReAlphaSlice]| {
            push_len(b, slices.len());
            for s in slices {
                push_f64(b, s.reynolds);
                push_curve(b, &s.knots);
            }
        };
        push_len(&mut buf, self.pack_id.len());
        buf.extend_from_slice(self.pack_id.as_bytes());
        match self.pack_hash {
            Some(h) => {
                buf.push(1);
                buf.extend_from_slice(h.as_bytes());
            }
            None => buf.push(0),
        }
        match self.mean_line {
            MeanLine::Symmetric => buf.push(0),
            MeanLine::Parabolic { camber_ratio } => {
                buf.push(1);
                push_f64(&mut buf, camber_ratio);
            }
            MeanLine::NacaFourDigit {
                max_camber,
                max_camber_pos,
            } => {
                buf.push(2);
                push_f64(&mut buf, max_camber);
                push_f64(&mut buf, max_camber_pos);
            }
        }
        push_f64(&mut buf, self.thickness_ratio);
        buf.push(u8::from(self.symmetric));
        push_f64(&mut buf, self.re_min);
        push_f64(&mut buf, self.re_max);
        push_curve(&mut buf, &self.stall_pos_rad);
        push_curve(&mut buf, &self.stall_neg_rad);
        push_curve(&mut buf, &self.sep_pos_rad);
        push_curve(&mut buf, &self.sep_neg_rad);
        push_slices(&mut buf, &self.drag_slices);
        push_slices(&mut buf, &self.lift_slices);
        push_slices(&mut buf, &self.moment_slices);
        push_curve(&mut buf, &self.aerodynamic_center_x);
        match &self.separated {
            SeparatedModel::CardTable => buf.push(0),
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card,
            } => {
                buf.push(1);
                buf.push(u8::from(*allow_alpha_beyond_card));
            }
            SeparatedModel::ResidualTables {
                lift_residual,
                drag_residual,
                moment_residual,
            } => {
                buf.push(2);
                push_residual_table(&mut buf, lift_residual);
                push_residual_table(&mut buf, drag_residual);
                match moment_residual {
                    Some(t) => {
                        buf.push(1);
                        push_residual_table(&mut buf, t);
                    }
                    None => buf.push(0),
                }
            }
        }
        hash_domain("org.frankensim.fs-airfoil.section-polar.v1", &buf)
    }

    /// Allocation-free admission check matching [`Self::eval_with_regime`].
    #[must_use]
    pub fn in_domain(&self, alpha_rad: f64, re: f64) -> bool {
        if !alpha_rad.is_finite()
            || !re.is_finite()
            || alpha_rad.abs() > MAX_ABS_ALPHA_RAD
            || re < self.re_min
            || re > self.re_max
        {
            return false;
        }
        let log10_query = log10_det(re).clamp(crate::MIN_LOG10_RE, crate::MAX_LOG10_RE);
        let (Ok(stall_neg), Ok(stall_pos)) = (
            eval_re_curve(&self.stall_neg_rad, re),
            eval_re_curve(&self.stall_pos_rad, re),
        ) else {
            return false;
        };
        if alpha_rad >= stall_neg && alpha_rad <= stall_pos {
            let (aq, _) = self.fold_alpha_for(&self.drag_slices, alpha_rad);
            return slices_contain(&self.drag_slices, aq, re);
        }
        let (Ok(sep_neg), Ok(sep_pos)) = (
            eval_re_curve(&self.sep_neg_rad, re),
            eval_re_curve(&self.sep_pos_rad, re),
        ) else {
            return false;
        };
        let is_sep = alpha_rad >= sep_pos || alpha_rad <= sep_neg;
        match &self.separated {
            SeparatedModel::CardTable => {
                let (a_l, _) = self.fold_alpha_for(&self.lift_slices, alpha_rad);
                let (a_d, _) = self.fold_alpha_for(&self.drag_slices, alpha_rad);
                let ok_cm = self.moment_slices.is_empty() || {
                    let (a_m, _) = self.fold_alpha_for(&self.moment_slices, alpha_rad);
                    slices_contain(&self.moment_slices, a_m, re)
                };
                slices_contain(&self.lift_slices, a_l, re)
                    && slices_contain(&self.drag_slices, a_d, re)
                    && ok_cm
            }
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card,
            } => {
                if !allow_alpha_beyond_card {
                    let ref_slices = if !self.lift_slices.is_empty() {
                        &self.lift_slices
                    } else {
                        &self.drag_slices
                    };
                    let (aq, _) = self.fold_alpha_for(ref_slices, alpha_rad);
                    if !slices_contain(ref_slices, aq, re) {
                        return false;
                    }
                }
                if is_sep {
                    return true;
                }
                let is_pos = alpha_rad > stall_pos;
                let a_stall = if is_pos { stall_pos } else { stall_neg };
                self.stall_drag_in_domain(is_pos, a_stall, re)
            }
            SeparatedModel::ResidualTables {
                lift_residual,
                drag_residual,
                moment_residual,
            } => {
                let q = [alpha_rad, log10_query, 0.0];
                residual_in_domain(lift_residual, q)
                    && residual_in_domain(drag_residual, q)
                    && moment_residual
                        .as_deref()
                        .is_none_or(|t| residual_in_domain(t, q))
            }
        }
    }

    /// Admitted inclusive `(alpha_stall_neg, alpha_stall_pos)` [rad] at `re`,
    /// interpolated linearly in `log10(Re)` between exact card knots.
    ///
    /// # Errors
    /// Refuses outside `[re_min, re_max]` or on non-finite/non-positive `re`.
    pub fn stall_angles_rad(&self, re: f64) -> Result<(f64, f64), Refusal> {
        self.admit_re(re)?;
        Ok((
            eval_re_curve(&self.stall_neg_rad, re)?,
            eval_re_curve(&self.stall_pos_rad, re)?,
        ))
    }

    /// Admitted `(alpha_sep_neg, alpha_sep_pos)` [rad] at `re`, interpolated
    /// linearly in `log10(Re)` between exact card knots.
    ///
    /// # Errors
    /// Refuses outside `[re_min, re_max]` or on non-finite/non-positive `re`.
    pub fn separated_angles_rad(&self, re: f64) -> Result<(f64, f64), Refusal> {
        self.admit_re(re)?;
        Ok((
            eval_re_curve(&self.sep_neg_rad, re)?,
            eval_re_curve(&self.sep_pos_rad, re)?,
        ))
    }

    /// Optional experimental aerodynamic-center `x_ac / c` from the card at `re`.
    ///
    /// # Errors
    /// Refuses outside `[re_min, re_max]` or if the card carries no `a.c.` curve.
    pub fn card_aerodynamic_center_x(&self, re: f64) -> Result<f64, Refusal> {
        self.admit_re(re)?;
        if self.aerodynamic_center_x.is_empty() {
            return Err(polar_invalid("card carries no aerodynamic-center curve"));
        }
        eval_re_curve(&self.aerodynamic_center_x, re)
    }

    /// Direct lookup of the card's tabulated `section_lift_coefficient(alpha, Re)`
    /// (for separated flow and attached-range comparison against computed thin-airfoil lift).
    ///
    /// # Errors
    /// Refuses on non-finite input, outside `[re_min, re_max]`, outside the card's
    /// lift `alpha` span, or when the card has no lift table.
    pub fn card_lift(&self, alpha_rad: f64, re: f64) -> Result<f64, Refusal> {
        let (log10_raw, _) = self.admit_alpha_re_global(alpha_rad, re)?;
        if self.lift_slices.is_empty() {
            return Err(polar_invalid("card carries no lift table"));
        }
        let (a_query, sign) = self.fold_alpha_for(&self.lift_slices, alpha_rad);
        let raw = eval_slices(&self.lift_slices, a_query, re, log10_raw, "section_lift_coefficient")?;
        Ok(if sign < 0.0 { -raw } else { raw })
    }

    /// Direct lookup of the card's tabulated `section_profile_drag_coefficient(alpha, Re)`.
    ///
    /// # Errors
    /// Refuses on non-finite input, outside `[re_min, re_max]`, or outside the card's
    /// drag `alpha` span.
    pub fn card_drag(&self, alpha_rad: f64, re: f64) -> Result<f64, Refusal> {
        let (log10_raw, _) = self.admit_alpha_re_global(alpha_rad, re)?;
        let (a_query, _) = self.fold_alpha_for(&self.drag_slices, alpha_rad);
        eval_slices(
            &self.drag_slices,
            a_query,
            re,
            log10_raw,
            "section_profile_drag_coefficient",
        )
    }

    /// Direct lookup of the card's tabulated `section_moment_coefficient_quarter_chord(alpha, Re)`.
    ///
    /// # Errors
    /// Refuses outside domain or if the card omits a moment table.
    pub fn card_moment_quarter(&self, alpha_rad: f64, re: f64) -> Result<f64, Refusal> {
        let (log10_raw, _) = self.admit_alpha_re_global(alpha_rad, re)?;
        if self.moment_slices.is_empty() {
            return Err(polar_invalid("card carries no pitching-moment table"));
        }
        let (a_query, sign) = self.fold_alpha_for(&self.moment_slices, alpha_rad);
        let raw = eval_slices(
            &self.moment_slices,
            a_query,
            re,
            log10_raw,
            "section_moment_coefficient_quarter_chord",
        )?;
        Ok(if sign < 0.0 { -raw } else { raw })
    }

    /// Evaluate wind-axis `(cl, cd, cm_quarter)` at `(alpha_rad, re)`.
    ///
    /// # Errors
    /// `non-finite-input`, `reynolds-outside-domain`, `alpha-outside-domain`,
    /// or strict residual-table refusals.
    pub fn eval(&self, alpha_rad: f64, re: f64) -> Result<SectionCoefficients, Refusal> {
        self.eval_with_regime(alpha_rad, re).map(|(c, _)| c)
    }

    /// Evaluate coefficients and analytical partials without perturbing either
    /// input. Coefficient arithmetic and admission are unchanged from [`Self::eval`].
    ///
    /// At a linear-table knot, the lower interval supplies the one-sided slope,
    /// except at the admitted lower edge, where the upper interval is used.
    /// Symmetric half-range alpha tables apply this rule after reflection.
    /// A Reynolds neighbor that does not admit this alpha is not sampled: the
    /// other side is used, or zero if the admitted point has no Re direction.
    /// A singleton table axis contributes zero interpolation partial. At stall/separation boundaries
    /// the regime selected by [`Self::eval_with_regime`] owns the derivative.
    /// Residual-table seams retain the first covering patch's derivative.
    ///
    /// # Errors
    /// The same domain refusals as [`Self::eval`]; `polar-derivative-unrepresentable`
    /// if a valid table's slope cannot be represented as a finite binary64 value.
    pub fn eval_with_derivatives(&self, alpha_rad: f64, re: f64) -> Result<PolarSample, Refusal> {
        let (coefficients, regime) = self.eval_with_regime(alpha_rad, re)?;
        let log10_raw = log10_det(re);
        let log10_query = log10_raw.clamp(crate::MIN_LOG10_RE, crate::MAX_LOG10_RE);
        let zero = SectionCoefficients { cl: 0.0, cd: 0.0, cm_quarter: 0.0 };
        let (d_alpha, d_re) = if regime == PolarRegime::Attached {
            let (da, dr) = self.card_partials(&self.drag_slices, alpha_rad, re, log10_raw, false)?;
            (
                SectionCoefficients { cl: 2.0 * PI, cd: da, cm_quarter: 0.0 },
                SectionCoefficients { cd: dr, ..zero },
            )
        } else {
            match &self.separated {
                SeparatedModel::CardTable => {
                    let (la, lr) = self.card_partials(&self.lift_slices, alpha_rad, re, log10_raw, true)?;
                    let (da, dr) = self.card_partials(&self.drag_slices, alpha_rad, re, log10_raw, false)?;
                    let (ma, mr) = if self.moment_slices.is_empty() {
                        (flat_plate_partials(alpha_rad).cm_quarter, 0.0)
                    } else {
                        self.card_partials(&self.moment_slices, alpha_rad, re, log10_raw, true)?
                    };
                    (
                        SectionCoefficients { cl: la, cd: da, cm_quarter: ma },
                        SectionCoefficients { cl: lr, cd: dr, cm_quarter: mr },
                    )
                }
                SeparatedModel::FlatPlate { .. } if regime == PolarRegime::Separated => {
                    (flat_plate_partials(alpha_rad), zero)
                }
                SeparatedModel::FlatPlate { .. } => {
                    let (stall_neg, stall_pos) = self.stall_angles_rad(re)?;
                    let positive = alpha_rad > stall_pos;
                    let (stall_curve, sep_curve, a_stall) = if positive {
                        (&self.stall_pos_rad, &self.sep_pos_rad, stall_pos)
                    } else {
                        (&self.stall_neg_rad, &self.sep_neg_rad, stall_neg)
                    };
                    let a_sep = eval_re_curve(sep_curve, re)?;
                    let att = thin_airfoil_mean_line(a_stall, self.mean_line, log10_query)?;
                    let cd = self.eval_drag_at_stall(positive, a_stall, re, log10_raw)?;
                    let (cd_re, derivative_domain) = self.stall_drag_derivative(positive, a_stall, re, log10_raw)?;
                    let ds = re_curve_derivative(stall_curve, re, derivative_domain);
                    let de = re_curve_derivative(sep_curve, re, derivative_domain);
                    let fp = flat_plate_wind(alpha_rad, log10_query)?;
                    let dfp = flat_plate_partials(alpha_rad);
                    let width = a_sep - a_stall;
                    let t = (alpha_rad - a_stall) / width;
                    let w = t * t * (3.0 - 2.0 * t);
                    let dw_dt = 6.0 * t * (1.0 - t);
                    let dw_da = dw_dt / width;
                    let dw_dr = dw_dt * (-ds - t * (de - ds)) / width;
                    (
                        SectionCoefficients {
                            cl: w * dfp.cl + dw_da * (fp.cl - att.cl),
                            cd: w * dfp.cd + dw_da * (fp.cd - cd),
                            cm_quarter: w * dfp.cm_quarter + dw_da * (fp.cm_quarter - att.cm_quarter),
                        },
                        SectionCoefficients {
                            cl: (1.0 - w) * (2.0 * PI * ds) + dw_dr * (fp.cl - att.cl),
                            cd: (1.0 - w) * cd_re + dw_dr * (fp.cd - cd),
                            cm_quarter: dw_dr * (fp.cm_quarter - att.cm_quarter),
                        },
                    )
                }
                SeparatedModel::ResidualTables { lift_residual, drag_residual, moment_residual } => {
                    let q = [alpha_rad, log10_query, 0.0];
                    let dl = lift_residual.gradient_strict(q)?;
                    let dd = drag_residual.gradient_strict(q)?;
                    let dm = match moment_residual {
                        Some(table) => table.gradient_strict(q)?,
                        None => [0.0; 3],
                    };
                    let fp = flat_plate_partials(alpha_rad);
                    let dlog_dr = 1.0 / (LN_10 * re);
                    (
                        SectionCoefficients { cl: fp.cl + dl[0], cd: fp.cd + dd[0], cm_quarter: fp.cm_quarter + dm[0] },
                        SectionCoefficients { cl: dl[1] * dlog_dr, cd: dd[1] * dlog_dr, cm_quarter: dm[1] * dlog_dr },
                    )
                }
            }
        };
        if [d_alpha.cl, d_alpha.cd, d_alpha.cm_quarter, d_re.cl, d_re.cd, d_re.cm_quarter]
            .iter().any(|v| !v.is_finite())
        {
            return Err(Refusal {
                code: "polar-derivative-unrepresentable",
                message: "selected section-polar slope is not finite".into(),
                ranked_repairs: vec!["check coefficient magnitudes and knot spacing in the cited table".into()],
            });
        }
        Ok(PolarSample { coefficients, d_alpha, d_re, regime })
    }

    fn card_partials(
        &self,
        slices: &[ReAlphaSlice],
        alpha_rad: f64,
        re: f64,
        log10_re: f64,
        odd: bool,
    ) -> Result<(f64, f64), Refusal> {
        let (alpha, sign) = self.fold_alpha_for(slices, alpha_rad);
        let (da, dr) = slice_partials(slices, alpha, re, log10_re, self.reynolds_domain())?;
        let value_sign = if odd { sign } else { 1.0 };
        Ok((value_sign * sign * da, value_sign * dr))
    }

    fn stall_drag_derivative(
        &self,
        positive: bool,
        a_stall: f64,
        re: f64,
        log10_re: f64,
    ) -> Result<(f64, (f64, f64)), Refusal> {
        let Some((left, right)) = re_interval(
            self.drag_slices.len(),
            |i| self.drag_slices[i].reynolds,
            re,
            self.reynolds_domain(),
        ) else {
            return Ok((0.0, (re, re)));
        };
        let curve = if positive { &self.stall_pos_rad } else { &self.stall_neg_rad };
        let evaluate = |left: usize, right: usize| -> Result<(f64, (f64, f64)), Refusal> {
            let s0 = &self.drag_slices[left];
            let s1 = &self.drag_slices[right];
            let domain = if s0.reynolds == re { (re, self.re_max) } else { self.reynolds_domain() };
            let d_stall = re_curve_derivative(curve, re, domain);
            let at_slice = |s: &ReAlphaSlice| -> Result<(f64, f64), Refusal> {
                let (alpha, dr) = match eval_re_curve(curve, s.reynolds) {
                    Ok(a) => (a, 0.0),
                    Err(_) => (a_stall, d_stall),
                };
                let (aq, sign) = self.fold_alpha_for(&self.drag_slices, alpha);
                Ok((s.eval_alpha(aq, "section_profile_drag_coefficient")?, s.alpha_derivative(aq) * sign * dr))
            };
            let (y0, dy0) = at_slice(s0)?;
            let (y1, dy1) = at_slice(s1)?;
            let t = log10_blend(re, log10_re, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
            let dt = log10_blend_derivative(re, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
            Ok((dy0 + t * (dy1 - dy0) + dt * (y1 - y0), domain))
        };
        match evaluate(left, right) {
            Ok(result) => Ok(result),
            Err(error) => {
                let pos = self.drag_slices.partition_point(|s| s.reynolds < re);
                if self.drag_slices[pos].reynolds != re {
                    return Err(error);
                }
                if pos + 1 < self.drag_slices.len() && re < self.re_max
                    && let Ok(result) = evaluate(pos, pos + 1)
                {
                    return Ok(result);
                }
                // Only this exact Re slice admits the held stall value. Its
                // coefficient remains valid, but the model has no Re direction.
                Ok((0.0, (re, re)))
            }
        }
    }

    /// Evaluate wind-axis `(cl, cd, cm_quarter)` together with the active [`PolarRegime`].
    ///
    /// # Errors
    /// `non-finite-input`, `reynolds-outside-domain`, `alpha-outside-domain`,
    /// or strict residual-table refusals.
    pub fn eval_with_regime(
        &self,
        alpha_rad: f64,
        re: f64,
    ) -> Result<(SectionCoefficients, PolarRegime), Refusal> {
        let (log10_raw, log10_query) = self.admit_alpha_re_global(alpha_rad, re)?;
        let (stall_neg, stall_pos) = self.stall_angles_rad(re)?;
        let (sep_neg, sep_pos) = self.separated_angles_rad(re)?;

        if alpha_rad >= stall_neg && alpha_rad <= stall_pos {
            let inviscid = thin_airfoil_mean_line(alpha_rad, self.mean_line, log10_query)?;
            let (a_query, _) = self.fold_alpha_for(&self.drag_slices, alpha_rad);
            let cd = eval_slices(
                &self.drag_slices,
                a_query,
                re,
                log10_raw,
                "section_profile_drag_coefficient",
            )?;
            return Ok((
                SectionCoefficients {
                    cl: inviscid.cl,
                    cd,
                    cm_quarter: inviscid.cm_quarter,
                },
                PolarRegime::Attached,
            ));
        }

        let regime = if alpha_rad >= sep_pos || alpha_rad <= sep_neg {
            PolarRegime::Separated
        } else {
            PolarRegime::Transitional
        };

        match &self.separated {
            SeparatedModel::CardTable => {
                let cl = self.card_lift(alpha_rad, re)?;
                let cd = self.card_drag(alpha_rad, re)?;
                let cm_quarter = if !self.moment_slices.is_empty() {
                    self.card_moment_quarter(alpha_rad, re)?
                } else {
                    flat_plate_separated(alpha_rad, log10_query)?.cm_ref
                };
                Ok((
                    SectionCoefficients { cl, cd, cm_quarter },
                    regime,
                ))
            }
            SeparatedModel::FlatPlate {
                allow_alpha_beyond_card,
            } => {
                if !allow_alpha_beyond_card {
                    let ref_slices = if !self.lift_slices.is_empty() {
                        &self.lift_slices
                    } else {
                        &self.drag_slices
                    };
                    let (a_query, _) = self.fold_alpha_for(ref_slices, alpha_rad);
                    let _ = eval_slices(ref_slices, a_query, re, log10_raw, "card alpha domain")?;
                }
                let fp = flat_plate_wind(alpha_rad, log10_query)?;
                if regime == PolarRegime::Separated {
                    return Ok((fp, PolarRegime::Separated));
                }
                let is_pos = alpha_rad > stall_pos;
                let (a_stall, a_sep) = if is_pos {
                    (stall_pos, sep_pos)
                } else {
                    (stall_neg, sep_neg)
                };
                let att_inviscid = thin_airfoil_mean_line(a_stall, self.mean_line, log10_query)?;
                let att_cd = self.eval_drag_at_stall(is_pos, a_stall, re, log10_raw)?;
                let t = (alpha_rad - a_stall) / (a_sep - a_stall);
                let w = t * t * (3.0 - 2.0 * t);
                Ok((
                    SectionCoefficients {
                        cl: att_inviscid.cl + w * (fp.cl - att_inviscid.cl),
                        cd: att_cd + w * (fp.cd - att_cd),
                        cm_quarter: att_inviscid.cm_quarter + w * (fp.cm_quarter - att_inviscid.cm_quarter),
                    },
                    PolarRegime::Transitional,
                ))
            }
            SeparatedModel::ResidualTables {
                lift_residual,
                drag_residual,
                moment_residual,
            } => {
                let fp = flat_plate_wind(alpha_rad, log10_query)?;
                let q = [alpha_rad, log10_query, 0.0];
                let cl = fp.cl + lift_residual.eval_strict(q)?;
                let cd = fp.cd + drag_residual.eval_strict(q)?;
                let cm_quarter = match moment_residual {
                    Some(tbl) => fp.cm_quarter + tbl.eval_strict(q)?,
                    None => fp.cm_quarter,
                };
                if !cl.is_finite() || !cd.is_finite() || !cm_quarter.is_finite() || cd < 0.0 {
                    return Err(polar_invalid(
                        "separated residual table produced non-finite coefficient or negative drag",
                    ));
                }
                Ok((
                    SectionCoefficients { cl, cd, cm_quarter },
                    regime,
                ))
            }
        }
    }

    fn admit_re(&self, re: f64) -> Result<f64, Refusal> {
        if !re.is_finite() {
            return Err(Refusal {
                code: "non-finite-input",
                message: format!("re = {re:?} must be finite"),
                ranked_repairs: vec!["check upstream density/speed/chord/viscosity for NaN/inf".into()],
            });
        }
        if re < self.re_min || re > self.re_max {
            return Err(Refusal {
                code: "reynolds-outside-domain",
                message: format!(
                    "Re = {re} outside card {:?} admitted domain [{}, {}]",
                    self.pack_id, self.re_min, self.re_max
                ),
                ranked_repairs: vec![
                    "select an airfoil card measured/cited at this Reynolds number; SectionPolar does not extrapolate".into(),
                ],
            });
        }
        Ok(log10_det(re))
    }

    fn admit_alpha_re_global(&self, alpha_rad: f64, re: f64) -> Result<(f64, f64), Refusal> {
        if !alpha_rad.is_finite() {
            return Err(Refusal {
                code: "non-finite-input",
                message: format!("alpha_rad = {alpha_rad:?} must be finite"),
                ranked_repairs: vec!["check upstream flow incidence for NaN/inf".into()],
            });
        }
        let log10_raw = self.admit_re(re)?;
        // `det::ln(1e4) / LN_10` can fall 1-2 ULPs below `4.0` (e.g. `3.999999999999999`);
        // linear range `[re_min, re_max] ⊆ [1e4, 1e8]` was already strictly enforced above.
        // Keep `log10_raw` for slice interpolation so it matches `ReAlphaSlice.log10_re`.
        let log10_query = log10_raw.clamp(crate::MIN_LOG10_RE, crate::MAX_LOG10_RE);
        if alpha_rad.abs() > MAX_ABS_ALPHA_RAD {
            return Err(alpha_refusal(
                alpha_rad,
                -MAX_ABS_ALPHA_RAD,
                MAX_ABS_ALPHA_RAD,
                "angle_of_attack",
            ));
        }
        admit_query(alpha_rad, log10_query)?;
        Ok((log10_raw, log10_query))
    }

    fn stall_drag_in_domain(&self, positive: bool, a_stall: f64, re: f64) -> bool {
        let curve = if positive {
            &self.stall_pos_rad
        } else {
            &self.stall_neg_rad
        };
        let pos = self.drag_slices.partition_point(|s| s.reynolds < re);
        if pos == 0 || pos < self.drag_slices.len() && self.drag_slices[pos].reynolds == re {
            let (aq, _) = self.fold_alpha_for(&self.drag_slices, a_stall);
            return self.drag_slices[pos].contains_alpha(aq);
        }
        let s0 = &self.drag_slices[pos - 1];
        let s1 = &self.drag_slices[pos];
        let a0 = eval_re_curve(curve, s0.reynolds).unwrap_or(a_stall);
        let a1 = eval_re_curve(curve, s1.reynolds).unwrap_or(a_stall);
        let (a0_q, _) = self.fold_alpha_for(&self.drag_slices, a0);
        let (a1_q, _) = self.fold_alpha_for(&self.drag_slices, a1);
        s0.contains_alpha(a0_q) && s1.contains_alpha(a1_q)
    }

    fn eval_drag_at_stall(
        &self,
        positive: bool,
        a_stall: f64,
        re: f64,
        log10_raw: f64,
    ) -> Result<f64, Refusal> {
        let curve = if positive {
            &self.stall_pos_rad
        } else {
            &self.stall_neg_rad
        };
        let pos = self.drag_slices.partition_point(|s| s.reynolds < re);
        if pos == 0 || pos < self.drag_slices.len() && self.drag_slices[pos].reynolds == re {
            let (aq, _) = self.fold_alpha_for(&self.drag_slices, a_stall);
            return self.drag_slices[pos].eval_alpha(aq, "section_profile_drag_coefficient");
        }
        let s0 = &self.drag_slices[pos - 1];
        let s1 = &self.drag_slices[pos];
        // Evaluate each bracketing Re slice at its own stall angle when covered, avoiding
        // spurious out-of-domain errors when upper drag bounds vary slightly with Re
        // (e.g. NACA TR-824: 13.7 deg at 3.1e6 vs 14.0 deg at 5.7e6).
        let a0 = eval_re_curve(curve, s0.reynolds).unwrap_or(a_stall);
        let a1 = eval_re_curve(curve, s1.reynolds).unwrap_or(a_stall);
        let (a0_q, _) = self.fold_alpha_for(&self.drag_slices, a0);
        let (a1_q, _) = self.fold_alpha_for(&self.drag_slices, a1);
        let y0 = s0.eval_alpha(a0_q, "section_profile_drag_coefficient")?;
        let y1 = s1.eval_alpha(a1_q, "section_profile_drag_coefficient")?;
        let t = log10_blend(re, log10_raw, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
        Ok(y0 + t * (y1 - y0))
    }

    fn fold_alpha_for(&self, slices: &[ReAlphaSlice], alpha_rad: f64) -> (f64, f64) {
        if self.symmetric && alpha_rad < 0.0 && slices[0].knots[0].0 >= 0.0 {
            (-alpha_rad, -1.0)
        } else {
            (alpha_rad, 1.0)
        }
    }
}

fn flat_plate_wind(alpha_rad: f64, log10_re: f64) -> Result<SectionCoefficients, Refusal> {
    let body = flat_plate_separated(alpha_rad, log10_re)?;
    let (cl, cd) = body_to_wind(body.cn, body.ca, alpha_rad);
    Ok(SectionCoefficients {
        cl,
        cd,
        cm_quarter: body.cm_ref,
    })
}

fn flat_plate_partials(alpha_rad: f64) -> SectionCoefficients {
    let s = det::sin(alpha_rad);
    let c = det::cos(alpha_rad);
    let cd90 = crate::FLAT_PLATE_CD90;
    SectionCoefficients {
        cl: cd90 * (c * c - s * s),
        cd: 2.0 * cd90 * s * c,
        cm_quarter: -0.25 * cd90 * (c * (1.0 - c) + s * s),
    }
}

fn log10_det(x: f64) -> f64 {
    det::ln(x) / LN_10
}

fn polar_invalid(message: &str) -> Refusal {
    Refusal {
        code: "polar-card-invalid",
        message: message.to_owned(),
        ranked_repairs: vec![
            "compile the airfoil card with xtask matdb-pack against fs_matdb::airfoil schema".into(),
        ],
    }
}

fn alpha_refusal(alpha_rad: f64, lo: f64, hi: f64, channel: &str) -> Refusal {
    Refusal {
        code: "alpha-outside-domain",
        message: format!(
            "alpha = {alpha_rad} rad outside admitted {channel} domain [{lo}, {hi}] rad"
        ),
        ranked_repairs: vec![
            "keep incidence inside the cited card table or supply a full-circle card / flat-plate separated model".into(),
        ],
    }
}

fn sort_and_verify_slices(
    slices: &mut [ReAlphaSlice],
    require_nonneg: bool,
    symmetric: bool,
) -> Result<(), Refusal> {
    slices.sort_by(|a, b| a.reynolds.total_cmp(&b.reynolds));
    let first_half_range = slices.first().is_some_and(|s| s.knots[0].0 >= 0.0);
    for (idx, s) in slices.iter().enumerate() {
        if idx > 0 && s.reynolds <= slices[idx - 1].reynolds {
            return Err(polar_invalid("duplicate Reynolds-number slice in airfoil card"));
        }
        if symmetric && (s.knots[0].0 >= 0.0) != first_half_range {
            return Err(polar_invalid(
                "symmetric slice family cannot mix half-range [0, hi] and signed [-lo, hi] curves",
            ));
        }
        if require_nonneg && s.knots.iter().any(|&(_, cd)| cd < 0.0) {
            return Err(polar_invalid("negative profile drag coefficient in airfoil card"));
        }
    }
    Ok(())
}

fn admit_residual_table(table: &CoefficientTable) -> Result<(), Refusal> {
    for patch in &table.patches {
        for axis in &patch.surface.axes {
            axis.admit()?;
        }
        if patch.surface.coef.len() != patch.surface.n_total()
            || !patch.surface.coef.iter().all(|v| v.is_finite())
            || patch.surface.constraints.iter().any(|c| c.axis >= 3)
        {
            return Err(polar_invalid(
                "separated residual table coefficient storage or constraint axis is invalid",
            ));
        }
    }
    table.validate(1.0e-10)
}

fn residual_in_domain(table: &CoefficientTable, x: [f64; 3]) -> bool {
    for patch in &table.patches {
        let ax = &patch.surface.axes;
        if x[0] >= ax[0].lo && x[0] <= ax[0].hi {
            return ax
                .iter()
                .zip(x.iter())
                .skip(1)
                .all(|(axis, value)| axis.n_coef == 1 || (*value >= axis.lo && *value <= axis.hi));
        }
    }
    false
}

fn push_residual_table(buf: &mut Vec<u8>, table: &CoefficientTable) {
    buf.extend_from_slice(&(table.dossier_record.len() as u64).to_le_bytes());
    buf.extend_from_slice(table.dossier_record.as_bytes());
    buf.extend_from_slice(&(table.channel.len() as u64).to_le_bytes());
    buf.extend_from_slice(table.channel.as_bytes());
    buf.extend_from_slice(&(table.patches.len() as u64).to_le_bytes());
    for patch in &table.patches {
        for ax in &patch.surface.axes {
            buf.extend_from_slice(&ax.lo.to_bits().to_le_bytes());
            buf.extend_from_slice(&ax.hi.to_bits().to_le_bytes());
            buf.extend_from_slice(&(ax.n_coef as u64).to_le_bytes());
        }
        buf.extend_from_slice(&(patch.surface.coef.len() as u64).to_le_bytes());
        for &c in &patch.surface.coef {
            let v = if c == 0.0 { 0.0 } else { c };
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
}

fn slices_contain(slices: &[ReAlphaSlice], alpha_rad: f64, re: f64) -> bool {
    let lo = slices[0].reynolds;
    let hi = slices[slices.len() - 1].reynolds;
    if re < lo || re > hi {
        return false;
    }
    if re == lo {
        return slices[0].contains_alpha(alpha_rad);
    }
    if re == hi {
        return slices[slices.len() - 1].contains_alpha(alpha_rad);
    }
    let pos = slices.partition_point(|s| s.reynolds < re);
    if slices[pos].reynolds == re {
        return slices[pos].contains_alpha(alpha_rad);
    }
    slices[pos - 1].contains_alpha(alpha_rad) && slices[pos].contains_alpha(alpha_rad)
}

fn verify_stall_ordering_domain(
    re_min: f64,
    re_max: f64,
    drag_slices: &[ReAlphaSlice],
    stall_pos_rad: &[(f64, f64)],
    stall_neg_rad: &[(f64, f64)],
    sep_pos_rad: &[(f64, f64)],
    sep_neg_rad: &[(f64, f64)],
) -> Result<(), Refusal> {
    // Because every regime curve is piecewise linear in log10(Re), checking endpoints
    // and every union breakpoint inside [re_min, re_max] proves ordering across the
    // entire continuous Reynolds-number interval.
    let mut nodes = Vec::with_capacity(
        2 + drag_slices.len()
            + stall_pos_rad.len()
            + stall_neg_rad.len()
            + sep_pos_rad.len()
            + sep_neg_rad.len(),
    );
    nodes.push(re_min);
    nodes.push(re_max);
    for s in drag_slices {
        if s.reynolds >= re_min && s.reynolds <= re_max {
            nodes.push(s.reynolds);
        }
    }
    for curve in [stall_pos_rad, stall_neg_rad, sep_pos_rad, sep_neg_rad] {
        for &(r, _) in curve {
            if r >= re_min && r <= re_max {
                nodes.push(r);
            }
        }
    }
    nodes.sort_by(f64::total_cmp);
    nodes.dedup();
    for re in nodes {
        let s_pos = eval_re_curve(stall_pos_rad, re)?;
        let s_neg = eval_re_curve(stall_neg_rad, re)?;
        let sep_pos = eval_re_curve(sep_pos_rad, re)?;
        let sep_neg = eval_re_curve(sep_neg_rad, re)?;
        if !(sep_neg <= s_neg && s_neg < s_pos && s_pos <= sep_pos) {
            return Err(polar_invalid(
                "must satisfy sep_neg <= stall_neg < stall_pos <= sep_pos at every Re",
            ));
        }
    }
    Ok(())
}

fn verify_re_curve(knots: &[(f64, f64)], name: &str) -> Result<(), Refusal> {
    if knots.is_empty() {
        return Err(polar_invalid(&format!("{name} curve must not be empty")));
    }
    for (idx, &(re, val)) in knots.iter().enumerate() {
        if !re.is_finite() || re <= 0.0 || !val.is_finite() {
            return Err(polar_invalid(&format!(
                "{name} knots must have finite positive Re and finite values"
            )));
        }
        if idx > 0 && re <= knots[idx - 1].0 {
            return Err(polar_invalid(&format!(
                "{name} Re abscissae must be strictly increasing"
            )));
        }
    }
    Ok(())
}

fn eval_re_curve(knots: &[(f64, f64)], re: f64) -> Result<f64, Refusal> {
    let lo = knots[0].0;
    let hi = knots[knots.len() - 1].0;
    if re < lo || re > hi {
        return Err(Refusal {
            code: "reynolds-outside-domain",
            message: format!("Re = {re} outside curve domain [{lo}, {hi}]"),
            ranked_repairs: vec!["query within the card's cited Reynolds-number span".into()],
        });
    }
    if re == lo {
        return Ok(knots[0].1);
    }
    if re == hi {
        return Ok(knots[knots.len() - 1].1);
    }
    let pos = knots.partition_point(|&(r, _)| r < re);
    if knots[pos].0 == re {
        return Ok(knots[pos].1);
    }
    let (r0, y0) = knots[pos - 1];
    let (r1, y1) = knots[pos];
    let t = log10_blend(re, log10_det(re), r0, log10_det(r0), r1, log10_det(r1));
    Ok(y0 + t * (y1 - y0))
}

fn eval_slices(
    slices: &[ReAlphaSlice],
    alpha_rad: f64,
    re: f64,
    log10_re: f64,
    channel: &str,
) -> Result<f64, Refusal> {
    let lo = slices[0].reynolds;
    let hi = slices[slices.len() - 1].reynolds;
    if re < lo || re > hi {
        return Err(Refusal {
            code: "reynolds-outside-domain",
            message: format!("Re = {re} outside {channel} domain [{lo}, {hi}]"),
            ranked_repairs: vec!["query within the card's cited Reynolds-number span".into()],
        });
    }
    if re == lo {
        return slices[0].eval_alpha(alpha_rad, channel);
    }
    if re == hi {
        return slices[slices.len() - 1].eval_alpha(alpha_rad, channel);
    }
    let pos = slices.partition_point(|s| s.reynolds < re);
    if slices[pos].reynolds == re {
        return slices[pos].eval_alpha(alpha_rad, channel);
    }
    let s0 = &slices[pos - 1];
    let s1 = &slices[pos];
    let y0 = s0.eval_alpha(alpha_rad, channel)?;
    let y1 = s1.eval_alpha(alpha_rad, channel)?;
    let t = log10_blend(re, log10_re, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
    Ok(y0 + t * (y1 - y0))
}

fn log10_blend(re: f64, l_re: f64, r0: f64, l0: f64, r1: f64, l1: f64) -> f64 {
    let denom = l1 - l0;
    if denom > 0.0 {
        (l_re - l0) / denom
    } else {
        (re - r0) / (r1 - r0)
    }
}

fn log10_blend_derivative(re: f64, r0: f64, l0: f64, r1: f64, l1: f64) -> f64 {
    let denom = l1 - l0;
    if denom > 0.0 {
        1.0 / (re * LN_10 * denom)
    } else {
        1.0 / (r1 - r0)
    }
}

/// Lower interval at a knot; the inward interval at the admitted lower edge.
/// `re` has already passed the original value evaluator's domain admission.
fn re_interval(
    len: usize,
    at: impl Fn(usize) -> f64,
    re: f64,
    domain: (f64, f64),
) -> Option<(usize, usize)> {
    if len < 2 || domain.0 == domain.1 {
        return None;
    }
    let mut lo = 0;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if at(mid) < re { lo = mid + 1; } else { hi = mid; }
    }
    if lo < len && at(lo) == re {
        if lo > 0 && re > domain.0 {
            Some((lo - 1, lo))
        } else if lo + 1 < len && re < domain.1 {
            Some((lo, lo + 1))
        } else {
            None
        }
    } else if lo > 0 && lo < len {
        Some((lo - 1, lo))
    } else {
        None
    }
}

fn re_curve_derivative(knots: &[(f64, f64)], re: f64, domain: (f64, f64)) -> f64 {
    let Some((left, right)) = re_interval(knots.len(), |i| knots[i].0, re, domain) else {
        return 0.0;
    };
    let (r0, y0) = knots[left];
    let (r1, y1) = knots[right];
    (y1 - y0) * log10_blend_derivative(re, r0, log10_det(r0), r1, log10_det(r1))
}

fn slice_partials(
    slices: &[ReAlphaSlice],
    alpha: f64,
    re: f64,
    log10_re: f64,
    domain: (f64, f64),
) -> Result<(f64, f64), Refusal> {
    let pos = slices.partition_point(|s| s.reynolds < re);
    let exact = slices[pos].reynolds == re;
    let da = if exact {
        slices[pos].alpha_derivative(alpha)
    } else {
        let s0 = &slices[pos - 1];
        let s1 = &slices[pos];
        let t = log10_blend(re, log10_re, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
        let da0 = s0.alpha_derivative(alpha);
        da0 + t * (s1.alpha_derivative(alpha) - da0)
    };
    let mut interval = re_interval(slices.len(), |i| slices[i].reynolds, re, domain);
    if let Some((left, right)) = interval
        && (!slices[left].contains_alpha(alpha) || !slices[right].contains_alpha(alpha))
    {
        // A table can have different alpha spans at adjacent Reynolds slices.
        // At an admitted exact knot, use the other admissible side if it exists.
        interval = if exact && pos + 1 < slices.len() && re < domain.1
            && slices[pos + 1].contains_alpha(alpha)
        {
            Some((pos, pos + 1))
        } else {
            None
        };
    }
    let Some((left, right)) = interval else {
        return Ok((da, 0.0));
    };
    let s0 = &slices[left];
    let s1 = &slices[right];
    let y0 = s0.eval_alpha(alpha, "section derivative")?;
    let y1 = s1.eval_alpha(alpha, "section derivative")?;
    let dr = (y1 - y0) * log10_blend_derivative(re, s0.reynolds, s0.log10_re, s1.reynolds, s1.log10_re);
    Ok((da, dr))
}

type OptionalReBound = Option<(f64, f64)>;

fn read_single_scalar(
    claims: &fs_matdb::ClaimSet,
    name: &str,
) -> Result<(f64, OptionalReBound), Refusal> {
    let list = claims.claims_for(name);
    if list.len() != 1 {
        return Err(polar_invalid(&format!(
            "expected exactly 1 scalar claim for {name:?}, found {}",
            list.len()
        )));
    }
    let re_bound = list[0].1.validity.bounds().get("reynolds_number").copied();
    match list[0].1.value {
        PropertyValue::Scalar { value, .. } if value.is_finite() => Ok((value, re_bound)),
        _ => Err(polar_invalid(&format!("claim {name:?} must be a finite scalar"))),
    }
}

fn read_optional_re_curve(
    claims: &fs_matdb::ClaimSet,
    name: &str,
) -> Result<(Vec<(f64, f64)>, OptionalReBound), Refusal> {
    let list = claims.claims_for(name);
    if list.is_empty() {
        return Ok((Vec::new(), None));
    }
    if list.len() != 1 {
        return Err(polar_invalid(&format!(
            "expected at most 1 claim for {name:?}, found {}",
            list.len()
        )));
    }
    let re_bound = list[0].1.validity.bounds().get("reynolds_number").copied();
    match &list[0].1.value {
        PropertyValue::Curve {
            abscissa, knots, ..
        } if abscissa == "reynolds_number" => Ok((knots.clone(), re_bound)),
        PropertyValue::Scalar { value, .. } if value.is_finite() => {
            let (lo, hi) = re_bound.ok_or_else(|| {
                polar_invalid(&format!("{name:?} missing reynolds_number bounds"))
            })?;
            let pts = if lo == hi {
                vec![(lo, *value)]
            } else {
                vec![(lo, *value), (hi, *value)]
            };
            Ok((pts, Some((lo, hi))))
        }
        _ => Err(polar_invalid(&format!(
            "claim {name:?} must be a reynolds_number curve or bounded scalar"
        ))),
    }
}

fn read_re_curve(
    claims: &fs_matdb::ClaimSet,
    name: &str,
) -> Result<(Vec<(f64, f64)>, OptionalReBound), Refusal> {
    let (curve, bound) = read_optional_re_curve(claims, name)?;
    if curve.is_empty() {
        return Err(polar_invalid(&format!("missing required airfoil claim {name:?}")));
    }
    Ok((curve, bound))
}

fn read_optional_re_alpha_slices(
    claims: &fs_matdb::ClaimSet,
    name: &str,
) -> Result<Vec<ReAlphaSlice>, Refusal> {
    let list = claims.claims_for(name);
    let mut slices = Vec::with_capacity(list.len());
    for (_, claim) in list {
        let &(re_lo, re_hi) = claim
            .validity
            .bounds()
            .get("reynolds_number")
            .ok_or_else(|| {
                polar_invalid(&format!("{name:?} slice missing reynolds_number validity bound"))
            })?;
        if re_lo != re_hi {
            return Err(polar_invalid(&format!(
                "{name:?} slice must pin a single Reynolds number, got [{re_lo}, {re_hi}]"
            )));
        }
        let PropertyValue::Curve {
            abscissa, knots, ..
        } = &claim.value
        else {
            return Err(polar_invalid(&format!("{name:?} claim must be an angle_of_attack curve")));
        };
        if abscissa != "angle_of_attack" {
            return Err(polar_invalid(&format!(
                "{name:?} curve abscissa must be \"angle_of_attack\", got {abscissa:?}"
            )));
        }
        let restricted = if let Some(&(a_lo, a_hi)) = claim.validity.bounds().get("angle_of_attack")
        {
            restrict_curve_to_bounds(knots, a_lo, a_hi)?
        } else {
            knots.clone()
        };
        slices.push(ReAlphaSlice::new(re_lo, restricted)?);
    }
    Ok(slices)
}

fn restrict_curve_to_bounds(
    knots: &[(f64, f64)],
    a_lo: f64,
    a_hi: f64,
) -> Result<Vec<(f64, f64)>, Refusal> {
    if knots.is_empty() || !a_lo.is_finite() || !a_hi.is_finite() || a_lo > a_hi {
        return Err(polar_invalid("invalid angle_of_attack validity bounds on airfoil slice"));
    }
    let k_lo = knots[0].0;
    let k_hi = knots[knots.len() - 1].0;
    let lo = a_lo.max(k_lo);
    let hi = a_hi.min(k_hi);
    if lo > hi {
        return Err(polar_invalid(
            "airfoil slice angle_of_attack validity domain does not intersect curve knots",
        ));
    }
    if lo == k_lo && hi == k_hi {
        return Ok(knots.to_vec());
    }
    let slice = ReAlphaSlice::new(1.0, knots.to_vec())?;
    let mut out = Vec::with_capacity(knots.len() + 2);
    out.push((lo, slice.eval_alpha(lo, "angle_of_attack")?));
    for &(a, y) in knots {
        if a > lo && a < hi {
            out.push((a, y));
        }
    }
    if hi > lo {
        out.push((hi, slice.eval_alpha(hi, "angle_of_attack")?));
    }
    Ok(out)
}

fn read_re_alpha_slices(
    claims: &fs_matdb::ClaimSet,
    name: &str,
) -> Result<Vec<ReAlphaSlice>, Refusal> {
    let slices = read_optional_re_alpha_slices(claims, name)?;
    if slices.is_empty() {
        return Err(polar_invalid(&format!("missing required airfoil curves {name:?}")));
    }
    Ok(slices)
}
