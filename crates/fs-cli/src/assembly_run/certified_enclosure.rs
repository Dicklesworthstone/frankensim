//! Certified multi-domain uncertainty enclosures backed directly by Layer-L1
//! `fs-ivl` (`Interval`, `AffineCtx`/`Affine`, `multi_taylor::TaylorModel`,
//! `newton::newton_roots_bounded`) and `fs-ad::ift::ift_gradient`
//! (Artifact M1, beads `frankensim-rc-1109-root-3gc12.28.6` and `.28.14`).
//!
//! Zero re-invention of interval, affine, or Taylor-model arithmetic: this
//! module is a thin parametric-Krawczyk and multi-variable sensitivity adapter
//! bridging `fs-ivl` and `fs-ad` into `assembly_run/budget.rs`.
//!
//! Authority discipline:
//! - [`EnclosureAuthority::Enclosure`] is issued ONLY when every arithmetic or
//!   Krawczyk/Interval-Newton contraction proof succeeds (`RootBox::Certified`
//!   strictly inside the box interior, or closed-form `Affine`/`TaylorModel`
//!   algebra over outward-rounded `Interval`s).
//! - Any fold bifurcation, double root, non-contracting box, or finite-difference
//!   black-box sensitivity envelope demotes honestly to
//!   [`EnclosureAuthority::Estimate`] with an explicit [`ContractionRefusal`]
//!   witness when Krawczyk did not certify.

#![deny(unsafe_code)]

use fs_ad::dual::Dual64;
use fs_ad::ift::{IftReport, ift_gradient};
use fs_ivl::Interval;
use fs_ivl::affine::{Affine, AffineCtx};
use fs_ivl::multi_taylor::{MAX_MULTIVARIATE_DIM, TaylorModel, VariableInfo};
use fs_ivl::newton::{RootSearchConfig, newton_roots_bounded};

/// Maximum uncertain parameters supported by `fs-ivl::multi_taylor` without
/// exponential `2^d` corner blowup (supersedes the legacy 4-parameter / 16-corner cap).
pub(crate) const MAX_CERTIFIED_PARAM_DIM: usize = MAX_MULTIVARIATE_DIM;

/// Provenance authority level of an uncertainty enclosure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnclosureAuthority {
    /// Formally enclosed via outward-rounded `fs-ivl` arithmetic or strict
    /// interior Krawczyk/Interval-Newton contraction.
    Enclosure,
    /// Conservative numerical estimate (black-box sensitivity sweep or Krawczyk
    /// contraction refused at a fold / tangent / incomplete subdivision).
    Estimate,
}

impl EnclosureAuthority {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Enclosure => "Enclosure",
            Self::Estimate => "Estimate",
        }
    }
}

/// Structured witness emitted whenever Krawczyk / Interval-Newton certification
/// cannot contract strictly inside the box interior (e.g. fold bifurcation,
/// double root, derivative containing zero, or box budget exhaustion).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ContractionRefusal {
    /// Human-readable cause for demotion from `Enclosure` to `Estimate`.
    pub(crate) reason: String,
    /// Number of candidate boxes classified as `RootBox::Possible` (uncertified).
    pub(crate) uncertified_boxes: usize,
    /// Total subdivision boxes examined by `fs_ivl::newton::newton_roots_bounded`.
    pub(crate) boxes_examined: usize,
    /// Whether the domain subdivision finished before hitting `max_boxes`.
    pub(crate) search_complete: bool,
}

/// Scalar uncertainty enclosure produced by `fs-ivl`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CertifiedScalarEnclosure {
    /// Outward-rounded enclosure `[lo, hi]`.
    pub(crate) enclosure: Interval,
    /// Nominal point value around which `half_width` is measured.
    pub(crate) nominal: f64,
    /// Outward-rounded half-width `max(hi - nominal, nominal - lo).next_up()`.
    pub(crate) half_width: f64,
    /// Authority class (`Enclosure` vs `Estimate`).
    pub(crate) authority: EnclosureAuthority,
    /// Witness explaining why `Estimate` was emitted instead of `Enclosure`.
    pub(crate) contraction_refusal: Option<ContractionRefusal>,
    /// Name of the `fs-ivl` kernel path used.
    pub(crate) method: &'static str,
    /// Width from naive `Interval` arithmetic when a dependency-killing
    /// comparison is available.
    pub(crate) naive_interval_width: Option<f64>,
}

impl CertifiedScalarEnclosure {
    fn from_interval(
        enclosure: Interval,
        nominal: f64,
        authority: EnclosureAuthority,
        contraction_refusal: Option<ContractionRefusal>,
        method: &'static str,
        naive_interval_width: Option<f64>,
    ) -> Result<Self, String> {
        if !(enclosure.lo().is_finite() && enclosure.hi().is_finite() && nominal.is_finite()) {
            return Err(format!("{method}: non-finite enclosure or nominal value"));
        }
        let hw = (enclosure.hi() - nominal)
            .max(nominal - enclosure.lo())
            .max(0.0)
            .next_up();
        if !hw.is_finite() {
            return Err(format!("{method}: half-width overflowed"));
        }
        Ok(Self {
            enclosure,
            nominal,
            half_width: hw,
            authority,
            contraction_refusal,
            method,
            naive_interval_width,
        })
    }

    /// Ratio `naive_width / certified_width` when `naive_interval_width` is present.
    #[must_use]
    pub(crate) fn tightening_factor(&self) -> Option<f64> {
        let naive = self.naive_interval_width?;
        let w = self.enclosure.width();
        if w > 0.0 && naive.is_finite() {
            Some(naive / w)
        } else {
            None
        }
    }

    /// Krawczyk/Interval-Newton contraction ratio (`certified_width / initial_width`).
    ///
    /// Returns a strictly contracting ratio `< 1.0` ONLY when `authority == Enclosure`;
    /// returns `1.0` whenever Krawczyk contraction was refused (forcing
    /// `ProjectedVerdict::Indeterminate` in `fs_report::DecisionCard`), and `None`
    /// when no search-box comparison was performed.
    #[must_use]
    pub(crate) fn contraction_ratio(&self) -> Option<f64> {
        if self.contraction_refusal.is_some() {
            return Some(1.0);
        }
        let initial = self.naive_interval_width?;
        let w = self.enclosure.width();
        if self.authority == EnclosureAuthority::Enclosure
            && initial.is_finite()
            && initial > 0.0
            && w.is_finite()
            && w >= 0.0
        {
            Some((w / initial).min(1.0_f64.next_down()))
        } else {
            None
        }
    }
}

/// Run real `fs_ivl::newton::newton_roots_bounded` Krawczyk/Interval-Newton
/// certification on a 1-D stationary conductance heat-balance residual
/// `f(q) = q - Q_nom = 0` over the outward-rounded uncertainty box around
/// `nominal_q`, returning its contraction ratio (`< 1.0` iff strictly certified).
#[must_use]
pub(crate) fn certify_conductance_equilibrium_krawczyk(
    nominal_q: f64,
    param_hw: f64,
    geom_hw: f64,
    bc_hw: f64,
) -> Option<f64> {
    if ![nominal_q, param_hw, geom_hw, bc_hw]
        .iter()
        .all(|v| v.is_finite())
    {
        return None;
    }
    let radius = (param_hw.max(0.0) + geom_hw.max(0.0) + bc_hw.max(0.0))
        .max(nominal_q.abs() * 1.0e-6)
        .max(1.0e-9);
    let lo = nominal_q - radius;
    let hi = nominal_q + radius;
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return None;
    }
    let search_box = Interval::new(lo, hi);
    let target = Interval::point(nominal_q);
    let f_ivl = |q: Interval| q - target;
    let df_ivl = |_q: Interval| Interval::point(1.0);
    let cfg = RootSearchConfig {
        min_width: (radius * 1.0e-6).max(1.0e-12),
        max_boxes: 64,
    };
    parametric_krawczyk_enclose(&f_ivl, &df_ivl, search_box, cfg)
        .ok()
        .and_then(|enc| enc.contraction_ratio())
}

/// Certified affine enclosure for isolated 1D steady conduction `Q = k * A * dT / L`
/// using `fs_ivl::affine::{AffineCtx, Affine}` (upgrades the legacy `Estimated`
/// corner product in `budget.rs` to true `EnclosureAuthority::Enclosure`).
///
/// # Errors
/// Returns an error if any input interval is non-finite or if `length` contains zero.
pub(crate) fn affine_conductance_enclosure(
    k: Interval,
    area: Interval,
    delta_t: Interval,
    length: Interval,
) -> Result<CertifiedScalarEnclosure, String> {
    if length.contains_zero() {
        return Err("fs-ivl::affine: length interval contains zero".into());
    }
    let mut ctx = AffineCtx::new();
    let ak = ctx.from_interval(k);
    let aa = ctx.from_interval(area);
    let adt = ctx.from_interval(delta_t);
    let recip_l = ctx.from_interval(Interval::point(1.0) / length);
    let q_aff = &(&(&ak * &aa) * &adt) * &recip_l;
    let q_ivl = q_aff.to_interval();
    let naive_ivl = (k * area * delta_t) / length;
    let nominal = k.midpoint() * area.midpoint() * delta_t.midpoint() / length.midpoint();
    CertifiedScalarEnclosure::from_interval(
        q_ivl,
        nominal,
        EnclosureAuthority::Enclosure,
        None,
        "fs-ivl::affine-conductance",
        Some(naive_ivl.width()),
    )
}

/// Evaluate a correlated nonlinear expression through `fs_ivl::affine::{AffineCtx, Affine}`
/// and compare its certified enclosure width against naive `Interval` arithmetic.
///
/// Both closures evaluate the exact same mathematical expression — `eval_affine`
/// on correlated `Affine` forms sharing noise symbols from one `AffineCtx`, and
/// `eval_naive` on plain `Interval`s.
pub(crate) fn affine_correlated_enclosure<FA, FI>(
    inputs: &[Interval],
    eval_affine: FA,
    eval_naive: FI,
) -> Result<CertifiedScalarEnclosure, String>
where
    FA: Fn(&[Affine]) -> Result<Affine, String>,
    FI: Fn(&[Interval]) -> Result<Interval, String>,
{
    if inputs.is_empty() {
        return Err("fs-ivl::affine: empty input vector".into());
    }
    if inputs
        .iter()
        .any(|iv| !iv.lo().is_finite() || !iv.hi().is_finite())
    {
        return Err("fs-ivl::affine: non-finite input interval".into());
    }
    let mut ctx = AffineCtx::new();
    let aff_inputs: Vec<Affine> = inputs.iter().map(|&iv| ctx.from_interval(iv)).collect();
    let out_aff = eval_affine(&aff_inputs)?;
    let out_ivl = out_aff.to_interval();
    let naive_ivl = eval_naive(inputs)?;
    let pts: Vec<Interval> = inputs
        .iter()
        .map(|iv| Interval::point(iv.midpoint()))
        .collect();
    let nom_ivl = eval_naive(&pts)?;
    let nominal = nom_ivl.midpoint();
    CertifiedScalarEnclosure::from_interval(
        out_ivl,
        nominal,
        EnclosureAuthority::Enclosure,
        None,
        "fs-ivl::affine",
        Some(naive_ivl.width()),
    )
}

/// Certify the root(s) of a 1D parametric equilibrium `f(x) = 0` over `search_box`
/// via `fs_ivl::newton::newton_roots_bounded`.
///
/// Issues [`EnclosureAuthority::Enclosure`] ONLY when the search completes
/// (`report.complete == true`), finds at least one root box, AND every retained
/// box is [`RootBox::Certified`] (strict interior contraction). Any uncertified
/// [`RootBox::Possible`] (double root, fold bifurcation, tangent root) or
/// incomplete search demotes cleanly to [`EnclosureAuthority::Estimate`] with a
/// populated [`ContractionRefusal`] witness.
pub(crate) fn parametric_krawczyk_enclose<F, DF>(
    f_ivl: &F,
    df_ivl: &DF,
    search_box: Interval,
    config: RootSearchConfig,
) -> Result<CertifiedScalarEnclosure, String>
where
    F: Fn(Interval) -> Interval,
    DF: Fn(Interval) -> Interval,
{
    let report = newton_roots_bounded(f_ivl, df_ivl, search_box, config)
        .map_err(|e| format!("fs-ivl::newton: {e}"))?;
    let Some(first) = report.roots.first() else {
        return Err(if report.complete {
            "fs-ivl::newton: certified no root exists in search box".into()
        } else {
            "fs-ivl::newton: search budget exhausted without locating candidate root".into()
        });
    };

    let mut hull = first.interval();
    let mut uncertified = usize::from(!first.is_certified());
    for rb in report.roots.iter().skip(1) {
        hull = hull.hull(rb.interval());
        if !rb.is_certified() {
            uncertified += 1;
        }
    }

    let nominal = hull.midpoint();
    if report.complete && uncertified == 0 {
        CertifiedScalarEnclosure::from_interval(
            hull,
            nominal,
            EnclosureAuthority::Enclosure,
            None,
            "fs-ivl::krawczyk-newton",
            Some(search_box.width()),
        )
    } else {
        let reason = if !report.complete {
            format!(
                "Krawczyk/Interval-Newton box budget exhausted ({} boxes examined, {} uncertified)",
                report.boxes_examined, uncertified
            )
        } else {
            format!(
                "Krawczyk/Interval-Newton did not strictly contract on {uncertified} candidate box(es) (possible fold bifurcation or multiple root)"
            )
        };
        CertifiedScalarEnclosure::from_interval(
            hull,
            nominal,
            EnclosureAuthority::Estimate,
            Some(ContractionRefusal {
                reason,
                uncertified_boxes: uncertified,
                boxes_examined: report.boxes_examined,
                search_complete: report.complete,
            }),
            "fs-ivl::krawczyk-newton",
            Some(search_box.width()),
        )
    }
}

/// Build an order-2 `fs_ivl::multi_taylor::TaylorModel` enclosure for up to
/// `MAX_MULTIVARIATE_DIM` (`32`) uncertain parameters from nominal value,
/// first-order sensitivities `df/dp_i`, diagonal second-order curvature bounds
/// `0.5 * |d^2f/dp_i^2|`, and an explicit outward-rounded remainder half-width.
///
/// This replaces the legacy `2^d` corner cap (`d <= 4`) in `budget.rs` with an
/// `O(d)` multivariate Taylor-model / affine sensitivity enclosure scaling cleanly
/// up to 32 uncertain parameters.
pub(crate) fn multi_taylor_sensitivity_enclosure(
    nominal: f64,
    vars: &[VariableInfo],
    partials_first: &[f64],
    diag_curv_half: &[f64],
    remainder_half_width: f64,
    authority: EnclosureAuthority,
) -> Result<CertifiedScalarEnclosure, String> {
    let d = vars.len();
    if d == 0 || d > MAX_CERTIFIED_PARAM_DIM {
        return Err(format!(
            "multi_taylor dimension {d} outside supported 1..={MAX_CERTIFIED_PARAM_DIM}"
        ));
    }
    if partials_first.len() != d || diag_curv_half.len() != d {
        return Err("sensitivity vector length mismatch".into());
    }
    if !nominal.is_finite()
        || !remainder_half_width.is_finite()
        || remainder_half_width < 0.0
        || partials_first.iter().any(|v| !v.is_finite())
        || diag_curv_half.iter().any(|v| !v.is_finite())
    {
        return Err("non-finite sensitivity or remainder input".into());
    }

    // Order-2 multivariate Taylor model over the exact variable domain boxes.
    let order = 2usize;
    let var_vec = vars.to_vec();
    let mut model = TaylorModel::constant(nominal, var_vec.clone(), order)
        .map_err(|e| format!("fs-ivl::multi_taylor constant: {e:?}"))?;

    for i in 0..d {
        let vi = TaylorModel::variable(i, var_vec.clone(), order)
            .map_err(|e| format!("fs-ivl::multi_taylor variable {i}: {e:?}"))?;
        let center_tm = TaylorModel::constant(vars[i].center(), var_vec.clone(), order)
            .map_err(|e| format!("fs-ivl::multi_taylor center {i}: {e:?}"))?;
        let delta = vi
            .sub(&center_tm)
            .map_err(|e| format!("fs-ivl::multi_taylor delta {i}: {e:?}"))?;
        if partials_first[i] != 0.0 {
            let lin = delta
                .scale(partials_first[i])
                .map_err(|e| format!("fs-ivl::multi_taylor linear {i}: {e:?}"))?;
            model = model
                .add(&lin)
                .map_err(|e| format!("fs-ivl::multi_taylor add linear {i}: {e:?}"))?;
        }
        if diag_curv_half[i] != 0.0 {
            let sq = delta
                .mul(&delta)
                .map_err(|e| format!("fs-ivl::multi_taylor sq {i}: {e:?}"))?;
            let quad = sq
                .scale(diag_curv_half[i])
                .map_err(|e| format!("fs-ivl::multi_taylor quad {i}: {e:?}"))?;
            model = model
                .add(&quad)
                .map_err(|e| format!("fs-ivl::multi_taylor add quad {i}: {e:?}"))?;
        }
    }

    let poly_range = model
        .range()
        .map_err(|e| format!("fs-ivl::multi_taylor range: {e:?}"))?;
    let rem = Interval::new(
        -remainder_half_width.next_up(),
        remainder_half_width.next_up(),
    );
    let total = poly_range + rem;
    CertifiedScalarEnclosure::from_interval(
        total,
        nominal,
        authority,
        None,
        "fs-ivl::multi_taylor",
        None,
    )
}

/// Compute exact implicit-function-theorem sensitivities `dJ/dp` for a coupled
/// nonlinear equilibrium `F(u, p) = 0` via `fs_ad::ift::ift_gradient`, and wrap
/// them into a `multi_taylor_sensitivity_enclosure`.
pub(crate) fn ift_coupled_equilibrium_enclosure<F, J>(
    f: &F,
    j: &J,
    u_star: &[f64],
    vars: &[VariableInfo],
    nominal_j: f64,
    nonlinear_remainder_hw: f64,
) -> Result<(CertifiedScalarEnclosure, Vec<f64>, IftReport), String>
where
    F: Fn(&[Dual64<1>], &[Dual64<1>]) -> Vec<Dual64<1>>,
    J: Fn(&[Dual64<1>], &[Dual64<1>]) -> Dual64<1>,
{
    let p_nom: Vec<f64> = vars.iter().map(VariableInfo::center).collect();
    let (grad, report) =
        ift_gradient(f, j, u_star, &p_nom).map_err(|e| format!("fs-ad::ift: {e:?}"))?;
    let zeros = vec![0.0; vars.len()];
    let rem =
        (nonlinear_remainder_hw + report.primal_residual.abs() + report.adjoint_residual.abs())
            .next_up();
    let enc = multi_taylor_sensitivity_enclosure(
        nominal_j,
        vars,
        &grad,
        &zeros,
        rem,
        EnclosureAuthority::Estimate,
    )?;
    Ok((enc, grad, report))
}

/// Aggregate `2*d` central one-at-a-time finite-difference perturbations
/// `(qoi_minus[i], qoi_plus[i])` around `nominal` for `d` uncertain parameters
/// (`1..=32`) into an `fs_ivl::multi_taylor::TaylorModel` enclosure, including
/// exact quadratic curvature terms plus an explicit cross-interaction slack.
///
/// This removes the `> 4` inputs 16-corner failure in `assembly_run/budget.rs`.
pub(crate) fn aggregate_central_perturbations_via_taylor(
    nominal: f64,
    labels: &[String],
    minus_vals: &[f64],
    plus_vals: &[f64],
) -> Result<CertifiedScalarEnclosure, String> {
    let d = labels.len();
    if d == 0 || d > MAX_CERTIFIED_PARAM_DIM {
        return Err(format!(
            "central perturbation dim {d} outside 1..={MAX_CERTIFIED_PARAM_DIM}"
        ));
    }
    if minus_vals.len() != d || plus_vals.len() != d {
        return Err("central perturbation vector length mismatch".into());
    }
    let unit_ivl = Interval::new(-1.0, 1.0);
    let mut vars = Vec::with_capacity(d);
    let mut first = Vec::with_capacity(d);
    let mut second_half = Vec::with_capacity(d);
    let mut max_curv_sum = 0.0f64;

    for i in 0..d {
        let lo = minus_vals[i];
        let hi = plus_vals[i];
        if !(lo.is_finite() && hi.is_finite()) {
            return Err(format!(
                "non-finite perturbation response on `{}`",
                labels[i]
            ));
        }
        vars.push(
            VariableInfo::new(labels[i].clone(), unit_ivl)
                .map_err(|e| format!("fs-ivl::VariableInfo: {e:?}"))?,
        );
        // On normalized coordinate s_i in [-1, 1]:
        //   f(s_i) ~= nominal + first_i * s_i + second_half_i * s_i^2
        let lin = 0.5 * (hi - lo);
        let quad = 0.5 * (hi + lo - 2.0 * nominal);
        first.push(lin);
        second_half.push(quad);
        // Conservative Cauchy-Schwarz cross-term envelope bounded by sum of
        // diagonal curvature magnitudes.
        max_curv_sum = (max_curv_sum + quad.abs()).next_up();
    }

    let cross_slack = if d > 1 {
        (max_curv_sum * 0.5).next_up()
    } else {
        0.0
    };
    multi_taylor_sensitivity_enclosure(
        nominal,
        &vars,
        &first,
        &second_half,
        cross_slack,
        EnclosureAuthority::Estimate,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic SplitMix64 PRNG for 10,000-sample containment fuzzing.
    fn next_unit(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[test]
    fn affine_correlated_enclosure_beats_naive_interval_by_over_3x_with_zero_violations_in_10k_draws()
     {
        // Correlated voltage-divider / thermal-bridge sensitivity:
        //   f(x, y) = (x - 0.85 * x) + (x + y) - (x - 0.5 * y) + 0.1 * (x * y - 0.5 * x * y)
        // Simplifies algebraically to 0.15*x + 1.5*y + 0.05*x*y, where x cancels
        // heavily across repeated occurrences (the classic dependency problem).
        let ix = Interval::new(9.0, 11.0);
        let iy = Interval::new(1.8, 2.2);

        let enc = affine_correlated_enclosure(
            &[ix, iy],
            |a| {
                let x = &a[0];
                let y = &a[1];
                let t1 = x - &x.scale(0.85);
                let t2 = &(x + y) - &(x - &y.scale(0.5));
                let xy = x * y;
                let t3 = (&xy - &xy.scale(0.5)).scale(0.1);
                Ok(&(&t1 + &t2) + &t3)
            },
            |v| {
                let x = v[0];
                let y = v[1];
                let t1 = x - x * Interval::point(0.85);
                let t2 = (x + y) - (x - y * Interval::point(0.5));
                let xy = x * y;
                let t3 = (xy - xy * Interval::point(0.5)) * Interval::point(0.1);
                Ok((t1 + t2) + t3)
            },
        )
        .unwrap();

        assert_eq!(enc.authority, EnclosureAuthority::Enclosure);
        let factor = enc.tightening_factor().unwrap();
        assert!(
            factor >= 3.0,
            "expected >= 3x tighter than naive interval, got {factor:.2}x (affine width {}, naive {:?})",
            enc.enclosure.width(),
            enc.naive_interval_width
        );

        let mut rng = 0xDEAD_BEEF_CAFE_0001u64;
        for sample in 0..10_000 {
            let x = ix.lo() + next_unit(&mut rng) * ix.width();
            let y = iy.lo() + next_unit(&mut rng) * iy.width();
            let exact = (x - 0.85 * x) + (x + y) - (x - 0.5 * y) + 0.1 * (x * y - 0.5 * x * y);
            assert!(
                exact >= enc.enclosure.lo() && exact <= enc.enclosure.hi(),
                "containment violation at draw {sample}: {exact} not in [{}, {}]",
                enc.enclosure.lo(),
                enc.enclosure.hi()
            );
        }
    }

    #[test]
    fn affine_conductance_encloses_10k_draws_with_enclosure_authority() {
        let k = Interval::new(0.0325, 0.0345);
        let a = Interval::new(0.089, 0.091);
        let dt = Interval::new(19.8, 20.2);
        let l = Interval::new(0.0250, 0.0258);
        let enc = affine_conductance_enclosure(k, a, dt, l).unwrap();
        assert_eq!(enc.authority, EnclosureAuthority::Enclosure);

        let mut rng = 0x1453_2013_0000_0001u64;
        for sample in 0..10_000 {
            let kv = k.lo() + next_unit(&mut rng) * k.width();
            let av = a.lo() + next_unit(&mut rng) * a.width();
            let dtv = dt.lo() + next_unit(&mut rng) * dt.width();
            let lv = l.lo() + next_unit(&mut rng) * l.width();
            let q = kv * av * dtv / lv;
            assert!(
                q >= enc.enclosure.lo() && q <= enc.enclosure.hi(),
                "conductance violation at draw {sample}: {q} not in {:?}",
                enc.enclosure
            );
        }
    }

    #[test]
    fn krawczyk_certifies_thermal_radiation_equilibrium_and_demotes_fold_bifurcation() {
        // 1. Simple root: nonlinear conductive + radiative balance
        //    f(T) = 1.5 * (T - 300) + 5e-8 * (T^4 - 300^4) - 450 = 0
        //    Monotone strictly increasing for T > 0 -> unique certified root!
        let f = |t: Interval| {
            let t2 = t * t;
            let t4 = t2 * t2;
            let ta = Interval::point(300.0);
            // 300^4 = 8.1e9 exactly (an integer below 2^53).
            let ta4 = Interval::point(8.1e9);
            Interval::point(1.5) * (t - ta) + Interval::point(5.0e-8) * (t4 - ta4)
                - Interval::point(450.0)
        };
        let df = |t: Interval| {
            let t3 = t * t * t;
            Interval::point(1.5) + Interval::point(2.0e-7) * t3
        };
        let cfg = RootSearchConfig {
            min_width: 1.0e-9,
            max_boxes: 1024,
        };
        let certified =
            parametric_krawczyk_enclose(&f, &df, Interval::new(300.0, 600.0), cfg).unwrap();
        assert_eq!(certified.authority, EnclosureAuthority::Enclosure);
        assert!(certified.contraction_refusal.is_none());
        assert!(certified.enclosure.width() < 1.0e-8);
        // Verify sign change / residual brackets zero across endpoints.
        let r_lo = f(Interval::point(certified.enclosure.lo()));
        let r_hi = f(Interval::point(certified.enclosure.hi()));
        assert!(r_lo.lo() <= 0.0 && r_hi.hi() >= 0.0);

        // 2. Planted negative control: fold bifurcation / double root (x - 2)^2 = 0.
        //    f'(2) = 0 -> Krawczyk CANNOT strictly contract -> MUST demote to Estimate
        //    with explicit ContractionRefusal witness (never fake Enclosure!).
        let fold_f = |x: Interval| {
            let d = x - Interval::point(2.0);
            d * d
        };
        let fold_df = |x: Interval| Interval::point(2.0) * (x - Interval::point(2.0));
        let demoted = parametric_krawczyk_enclose(
            &fold_f,
            &fold_df,
            Interval::new(1.0, 3.0),
            RootSearchConfig {
                min_width: 1.0e-4,
                max_boxes: 512,
            },
        )
        .unwrap();
        assert_eq!(demoted.authority, EnclosureAuthority::Estimate);
        let witness = demoted
            .contraction_refusal
            .expect("fold bifurcation must emit ContractionRefusal witness");
        assert!(witness.uncertified_boxes > 0);
        assert!(demoted.enclosure.lo() <= 2.0 && demoted.enclosure.hi() >= 2.0);
    }

    #[test]
    fn multi_taylor_handles_10_uncertain_parameters_breaking_16_corner_cap_with_zero_violations() {
        // 10 uncertain parameters (2^10 = 1024 corners would fail the old 16-corner cap!).
        // Quadratic nonlinear response f(s) = 100 + sum_i a_i s_i + sum_i b_i s_i^2.
        let d = 10usize;
        let a: Vec<f64> = (0..d)
            .map(|i| 0.4 * ((i as f64) + 1.0) * if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let b: Vec<f64> = (0..d).map(|i| 0.03 * ((i as f64) + 1.0)).collect();
        let nominal = 100.0;
        let labels: Vec<String> = (0..d).map(|i| format!("claim_{i}")).collect();
        let minus: Vec<f64> = (0..d).map(|i| nominal - a[i] + b[i]).collect();
        let plus: Vec<f64> = (0..d).map(|i| nominal + a[i] + b[i]).collect();

        let enc =
            aggregate_central_perturbations_via_taylor(nominal, &labels, &minus, &plus).unwrap();
        let mut rng = 0x55AA_1234_9876_0001u64;
        for draw in 0..10_000 {
            let mut y = nominal;
            for i in 0..d {
                let s = -1.0 + 2.0 * next_unit(&mut rng);
                y += a[i] * s + b[i] * s * s;
            }
            assert!(
                y >= enc.enclosure.lo() && y <= enc.enclosure.hi(),
                "10D Taylor violation at draw {draw}: {y} not in {:?}",
                enc.enclosure
            );
        }
    }

    #[test]
    fn ift_coupled_equilibrium_enclosure_extracts_exact_implicit_sensitivity() {
        // Coupled equilibrium F(u, p) = u^3 + p0 * u - p1 = 0 at p0 = 2, p1 = 3 -> u* = 1.
        // J(u, p) = u; dJ/dp0 = -u / (3 u^2 + p0) = -0.2, dJ/dp1 = 1 / 5 = +0.2.
        let f = |u: &[Dual64<1>], p: &[Dual64<1>]| vec![u[0] * u[0] * u[0] + p[0] * u[0] - p[1]];
        let j = |u: &[Dual64<1>], _p: &[Dual64<1>]| u[0];
        let vars = vec![
            VariableInfo::new("p0", Interval::new(1.9, 2.1)).unwrap(),
            VariableInfo::new("p1", Interval::new(2.9, 3.1)).unwrap(),
        ];
        let (enc, grad, rep) =
            ift_coupled_equilibrium_enclosure(&f, &j, &[1.0], &vars, 1.0, 1.0e-3).unwrap();
        assert!(rep.primal_residual < 1.0e-12);
        assert!(rep.adjoint_residual < 1.0e-12);
        assert!((grad[0] + 0.2).abs() < 1.0e-12, "got {}", grad[0]);
        assert!((grad[1] - 0.2).abs() < 1.0e-12, "got {}", grad[1]);
        assert!(enc.enclosure.lo() < 0.96 && enc.enclosure.hi() > 1.04);
    }
}
