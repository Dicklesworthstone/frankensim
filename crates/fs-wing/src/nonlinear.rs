//! Nonlinear section closure (bead wf-root-guzez.5.3.2, E4.2-ii). Plan
//! §5.2 planform layer: the production force path couples the SECTION
//! data (camber, stall — supplied by the caller as a closure over
//! (surface, alpha_eff)) against the 3-D induced flow, via a
//! WARM-STARTED SAFEGUARDED Picard iteration:
//!
//!   per strip s:  α_eff = α_geo − w_ind/V,  Γ_target = ½·V·c·cl(α_eff),
//!   Γ ← Γ + ω·(Γ_target − Γ), with ω halved (down to ω_min) whenever the
//!   residual repeatedly grows or an opposing residual mode stops contracting.
//!   Halving stays on the current continuation path — never a silent jump.
//!
//! Chordwise rows keep the LINEAR solve's row-split ratios (the hinge
//! pressure arm survives the strip-level closure). Every solve reports
//! residual, iteration count, and a BRANCH IDENTITY (fs-blake3 of the
//! per-strip regime pattern): same inputs → same branch id bitwise;
//! consumers detect branch changes across ticks and apply the plan's
//! continuation-or-refuse rule.
//!
//! Factorization/operator reuse: the influence operator carries a
//! geometry hash; solving with panels that no longer match it is a typed
//! refusal (`influence-operator-stale`) — the reuse rule is enforced, not
//! advisory.

use crate::images::GroundPlane;
use crate::{
    MAX_PANELS, Panel, PanelIncidentFlow, Refusal, SolveReport, solve_weissinger_linear,
    solve_weissinger_linear_with_ground, solve_weissinger_linear_with_incident,
};
use fs_blake3::hash_domain;
use fs_math::det;

/// Explicit bounded continuation of an accepted section solution.
pub mod continuation;

#[path = "nonlinear/section.rs"]
mod section;
pub use section::{SectionFlow, SectionFrame};

/// Iteration cap (refusals at cap AND cap+1 by the safeguard test).
// 600, not 200: the full wing+canard multisurface system converges
// linearly at ~0.94/iteration through the cross-coupling (measured in
// E4.6a-ii), needing ~370 iterations to GAMMA_TOL; single-surface cases
// stay well under 100.
pub const MAX_ITERATIONS: u32 = 600;
/// Convergence tolerance on the relative circulation update.
pub const GAMMA_TOL: f64 = 1.0e-10;
/// Relaxation start / floor.
pub const OMEGA_START: f64 = 0.7;
/// Relaxation floor before refusing.
pub const OMEGA_MIN: f64 = 0.02;
// The original row-share fallback floor. Explicit continuation refuses a
// multirow split at this floor instead of treating equal shares as resolved.
const ROW_SUM_FLOOR: f64 = 1e-14;

fn refuse(code: &'static str, message: String, repair: &str) -> Refusal {
    Refusal {
        code,
        message,
        ranked_repairs: vec![repair.into()],
    }
}

/// One spanwise strip: the panel rows it owns (front row first), its
/// chord, and its geometric incidence offset [rad] (twist/deflection).
#[derive(Clone, Debug, PartialEq)]
pub struct StripSpec {
    /// Indices into the panel slice, front (quarter-chord) row first.
    pub panel_indices: Vec<usize>,
    /// Strip chord [m].
    pub chord_m: f64,
    /// Geometric incidence offset [rad], relative to the declared section
    /// chord in framed solves and the body x-axis in the legacy entry points.
    pub twist_rad: f64,
}

/// Regime a strip converged in (drives the branch identity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StripRegime {
    /// |α_eff| inside the attached range of the closure.
    Attached,
    /// In the closure's blend band.
    Blended,
    /// Fully separated.
    Separated,
}

/// The per-solve nonlinear report (plan §5.2 required fields).
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearReport {
    /// Converged circulations per panel.
    pub gamma: Vec<f64>,
    /// Final residual (max relative strip update).
    pub residual: f64,
    /// Iterations used.
    pub iterations: u32,
    /// Branch identity: fs-blake3 of the per-strip regime pattern.
    pub branch_id: String,
    /// Per-strip regimes.
    pub regimes: Vec<StripRegime>,
    /// Effective incidence [rad] at the accepted circulation, in strip order.
    /// Includes geometric twist and trailing-sheet induction exactly once.
    /// Section drag/moment consumers use this same incidence as the lift law.
    pub alpha_eff_rad: Vec<f64>,
    /// Total negative body-z force component [N]; not wind-axis lift.
    pub total_lift_n: f64,
    /// Circulatory Kutta–Joukowsky force [N] in frd body axes, using the
    /// same incident velocities and circulation as `total_lift_n`.
    /// Its z component is exactly `-total_lift_n`. Profile drag, thrust,
    /// weight and a separate induced-drag model are not included.
    /// Section incidence/induction follows the selected solver entry point:
    /// legacy body-xz or explicit normal-section frames.
    pub total_force_n: [f64; 3],
}

/// The section closure the caller supplies: cl(strip index, α_eff [rad])
/// plus the regime the closure was in (the caller owns regime boundaries;
/// fs-wing records them into the branch identity).
pub type SectionClosure<'a> = &'a dyn Fn(usize, f64) -> (f64, StripRegime);

/// Map an [`fs_airfoil::polar::PolarRegime`] onto [`StripRegime`].
#[must_use]
pub const fn strip_regime_from_polar(regime: fs_airfoil::polar::PolarRegime) -> StripRegime {
    match regime {
        fs_airfoil::polar::PolarRegime::Attached => StripRegime::Attached,
        fs_airfoil::polar::PolarRegime::Transitional => StripRegime::Blended,
        fs_airfoil::polar::PolarRegime::Separated => StripRegime::Separated,
    }
}

/// Adapter letting `fs-wing` nonlinear solvers read a shared
/// [`fs_airfoil::polar::SectionPolar`] with per-strip Reynolds numbers
/// (bead `frankensim-rc-1109-root-3gc12.11.20.1`).
///
/// Because [`SectionClosure`] itself is infallible, any out-of-domain
/// `(alpha_eff, Re)` query encountered during fixed-point iteration records
/// the first typed [`fs_airfoil::Refusal`] in an interior cell and yields
/// `(f64::NAN, StripRegime::Separated)` so the caller can inspect
/// [`Self::take_refusal`] (and the nonlinear solver never accepts a silent
/// extrapolation).
#[derive(Debug)]
pub struct PolarStripAdapter<'a> {
    polar: &'a fs_airfoil::polar::SectionPolar,
    strip_reynolds: &'a [f64],
    first_refusal: core::cell::RefCell<Option<fs_airfoil::Refusal>>,
}

impl<'a> PolarStripAdapter<'a> {
    /// Construct a strip adapter, eagerly checking that every strip's Reynolds
    /// number lies inside `polar.reynolds_domain()`.
    ///
    /// # Errors
    /// Returns the polar's typed `reynolds-outside-domain` / `non-finite-input`
    /// refusal (or `strip-reynolds-empty` if `strip_reynolds` is empty).
    pub fn new(
        polar: &'a fs_airfoil::polar::SectionPolar,
        strip_reynolds: &'a [f64],
    ) -> Result<Self, fs_airfoil::Refusal> {
        if strip_reynolds.is_empty() {
            return Err(fs_airfoil::Refusal {
                code: "strip-reynolds-empty",
                message: "at least one spanwise strip Reynolds number is required".to_owned(),
                ranked_repairs: vec!["provide Re = rho * V * chord / mu for each strip".into()],
            });
        }
        for &re in strip_reynolds {
            let _ = polar.stall_angles_rad(re)?;
        }
        Ok(Self {
            polar,
            strip_reynolds,
            first_refusal: core::cell::RefCell::new(None),
        })
    }

    /// Directly evaluate one strip's `(cl, StripRegime)` with typed refusal.
    ///
    /// # Errors
    /// Propagates [`fs_airfoil::polar::SectionPolar::eval_with_regime`] refusals
    /// or `strip-index-outside-domain` if `strip_index >= strip_reynolds.len()`.
    pub fn eval_strip(
        &self,
        strip_index: usize,
        alpha_eff_rad: f64,
    ) -> Result<(f64, StripRegime), fs_airfoil::Refusal> {
        let Some(&re) = self.strip_reynolds.get(strip_index) else {
            return Err(fs_airfoil::Refusal {
                code: "strip-index-outside-domain",
                message: format!(
                    "strip index {strip_index} outside 0..{}",
                    self.strip_reynolds.len()
                ),
                ranked_repairs: vec!["pass one Reynolds number per StripSpec".into()],
            });
        };
        let (coeff, regime) = self.polar.eval_with_regime(alpha_eff_rad, re)?;
        Ok((coeff.cl, strip_regime_from_polar(regime)))
    }

    /// Evaluate via the infallible [`SectionClosure`] signature, latching the
    /// first refusal into [`Self::take_refusal`] and returning `NaN` on error so
    /// the enclosing solver refuses immediately instead of extrapolating.
    pub fn call(&self, strip_index: usize, alpha_eff_rad: f64) -> (f64, StripRegime) {
        match self.eval_strip(strip_index, alpha_eff_rad) {
            Ok(pair) => pair,
            Err(refusal) => {
                let mut slot = self.first_refusal.borrow_mut();
                if slot.is_none() {
                    *slot = Some(refusal);
                }
                (f64::NAN, StripRegime::Separated)
            }
        }
    }

    /// Take the first [`fs_airfoil::Refusal`] latched during [`Self::call`], if any.
    pub fn take_refusal(&self) -> Option<fs_airfoil::Refusal> {
        self.first_refusal.borrow_mut().take()
    }

    /// Combine a nonlinear solver result with any latched polar refusal.
    ///
    /// - If `solve` returned `Ok(report)` after discarding an out-of-domain trial or
    ///   finite-difference probe during Newton backtracking, every converged strip
    ///   `(s, report.alpha_eff_rad[s])` is re-validated against the polar; when all
    ///   converged strips lie inside the domain, the discarded trial refusal is
    ///   cleared and `Ok(report)` is returned.
    /// - If `solve` returned `Err`, any latched polar refusal is preferred over a
    ///   generic solver non-convergence error.
    ///
    /// # Errors
    /// Returns the root-cause polar refusal converted to [`Refusal`], or the
    /// solver's own [`Refusal`].
    pub fn finish(&self, solve: Result<NonlinearReport, Refusal>) -> Result<NonlinearReport, Refusal> {
        let latched = self.take_refusal();
        match solve {
            Ok(report) => {
                for (s, &alpha_eff) in report.alpha_eff_rad.iter().enumerate() {
                    if let Err(err) = self.eval_strip(s, alpha_eff) {
                        return Err(Refusal {
                            code: err.code,
                            message: err.message,
                            ranked_repairs: err.ranked_repairs,
                        });
                    }
                }
                Ok(report)
            }
            Err(solver_err) => match latched {
                Some(polar_err) => Err(Refusal {
                    code: polar_err.code,
                    message: polar_err.message,
                    ranked_repairs: polar_err.ranked_repairs,
                }),
                None => Err(solver_err),
            },
        }
    }
}

/// A reusable influence operator: geometry-hashed so stale reuse refuses.
#[derive(Clone, Debug)]
pub struct InfluenceOperator {
    geometry_hash: String,
    panel_incident_hash: Option<String>,
    ground: Option<GroundPlane>,
    /// The linear solution (cold-start Γ and row-split ratios).
    linear: SolveReport,
}

fn panel_incident_hash(flow: PanelIncidentFlow<'_>) -> String {
    let mut payload = Vec::with_capacity((flow.control_mps.len() + flow.bound_mps.len()) * 24);
    for point in flow.control_mps.iter().chain(flow.bound_mps) {
        for value in point {
            payload.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    hash_domain("org.frankensim.fs-wing.panel-incident.v1", &payload).to_hex()
}

fn geometry_hash(panels: &[Panel], freestream: [f64; 3]) -> String {
    let mut payload = Vec::with_capacity(panels.len() * 8 * 13 + 24);
    for p in panels {
        for v in
            p.a.iter()
                .chain(p.b.iter())
                .chain(p.ctrl.iter())
                .chain(p.normal.iter())
        {
            payload.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        payload.extend_from_slice(&p.width_m.to_bits().to_le_bytes());
    }
    for v in freestream {
        payload.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    hash_domain("org.frankensim.fs-wing.influence-geometry.v1", &payload).to_hex()
}

impl InfluenceOperator {
    /// Build (and linear-solve) the operator for this exact geometry.
    ///
    /// # Errors
    /// Linear-solve refusals pass through.
    pub fn build(panels: &[Panel], freestream: [f64; 3], rho: f64) -> Result<Self, Refusal> {
        let linear = solve_weissinger_linear(panels, freestream, rho)?;
        Ok(InfluenceOperator {
            geometry_hash: geometry_hash(panels, freestream),
            panel_incident_hash: None,
            ground: None,
            linear,
        })
    }

    /// Build (and linear-solve) the operator with exact vortex images across a
    /// certified flat [`GroundPlane`] in the panel/body coordinate frame.
    ///
    /// Both the linear chordwise row-split solution and any subsequent
    /// nonlinear lifting-line solve consuming this operator include the exact
    /// mirror horseshoe system.
    ///
    /// # Errors
    /// Linear-solve refusals plus `ground-plane-invalid`, `ground-uncertified`,
    /// and `aircraft-below-ground`.
    pub fn build_with_ground(
        panels: &[Panel],
        freestream: [f64; 3],
        rho: f64,
        ground: GroundPlane,
    ) -> Result<Self, Refusal> {
        let linear = solve_weissinger_linear_with_ground(panels, freestream, rho, None, &ground)?;
        Ok(InfluenceOperator {
            geometry_hash: geometry_hash(panels, freestream),
            panel_incident_hash: None,
            ground: Some(ground),
            linear,
        })
    }

    /// Prepare native row loading from the actual control-point velocities.
    ///
    /// The accepted control and bound samples belong to this operator snapshot;
    /// a subsequent solve must supply the same trace. Changed motion or wind
    /// requires rebuilding, even when the panel geometry itself is unchanged.
    ///
    /// # Errors
    /// The original linear geometry/conditioning and panel-flow admissions.
    pub fn build_with_panel_incident(
        panels: &[Panel],
        wake_reference_mps: [f64; 3],
        rho: f64,
        incident: PanelIncidentFlow<'_>,
    ) -> Result<Self, Refusal> {
        let linear =
            solve_weissinger_linear_with_incident(panels, wake_reference_mps, rho, incident)?;
        Ok(Self {
            geometry_hash: geometry_hash(panels, wake_reference_mps),
            panel_incident_hash: Some(panel_incident_hash(incident)),
            ground: None,
            linear,
        })
    }

    /// The certified ground plane bound to this operator, if any.
    #[must_use]
    pub const fn ground(&self) -> Option<GroundPlane> {
        self.ground
    }

    /// The linear (cold-start) solution.
    #[must_use]
    pub fn linear(&self) -> &SolveReport {
        &self.linear
    }
}

/// The warm-started safeguarded nonlinear solve.
///
/// Uniform freestream supplies the incident velocity of every strip. Axial
/// wash is added to its x component before computing incidence, chord-plane
/// speed, circulation and force, exactly as in the explicit-incident entry.
///
/// # Errors
/// `influence-operator-stale` (panels/freestream no longer match the
/// operator's geometry hash — the reuse rule); `strips-invalid`;
/// `freestream-invalid` (nonpositive/nonfinite density);
/// `incident-flow-invalid` (invalid/reversed washed chordwise flow);
/// `nonlinear-did-not-converge` (iteration cap or relaxation floor hit;
/// the message reports residual/ω/iterations — never a silent fallback
/// to the linear answer).
#[allow(clippy::too_many_arguments)] // the physics inputs are irreducible
pub fn solve_nonlinear(
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    freestream: [f64; 3],
    rho: f64,
    closure: SectionClosure<'_>,
    strip_du_axial: Option<&[f64]>,
    warm_start: Option<&[f64]>,
) -> Result<NonlinearReport, Refusal> {
    solve_nonlinear_impl(
        op,
        panels,
        strips,
        freestream,
        rho,
        closure,
        None,
        strip_du_axial,
        warm_start,
        None,
        None,
        None,
    )
}

/// Nonlinear closure with one incident body-frame relative-air velocity per
/// strip. Axial prop wash adds to the local x component BEFORE computing its
/// angle of attack and chord-plane speed; both the circulation and returned
/// Kutta–Joukowsky lift use that same local velocity. Spanwise velocity does not
/// artificially increase the 2-D section speed. The common `freestream` still
/// defines the frozen straight trailing-leg geometry and linear row ratios.
/// This is a quasi-steady strip model, not chord-resolved unsteady gust memory.
///
/// # Errors
/// As [`solve_nonlinear`]; `incident-flow-invalid` for a count mismatch,
/// non-finite local velocity, or non-positive local chordwise flow after wash.
#[allow(clippy::too_many_arguments)]
pub fn solve_nonlinear_with_incident(
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    freestream: [f64; 3],
    rho: f64,
    closure: SectionClosure<'_>,
    strip_incident_mps: &[[f64; 3]],
    strip_du_axial: Option<&[f64]>,
    warm_start: Option<&[f64]>,
) -> Result<NonlinearReport, Refusal> {
    solve_nonlinear_impl(
        op,
        panels,
        strips,
        freestream,
        rho,
        closure,
        Some(strip_incident_mps),
        strip_du_axial,
        warm_start,
        None,
        None,
        None,
    )
}

/// Nonlinear closure in one admitted normal-section frame per strip.
///
/// `incident_mps` contains the complete accepted local velocities, including
/// wash/gust/rigid-motion contributions already expressed in the panel frame.
/// No body-axis scalar wash is inferred. Section speed excludes spanwise flow;
/// the prepared trailing-sheet projection differentiates local incidence as
/// `(Uc*Wn - Un*Wc)/(Uc^2 + Un^2)`, including chordwise induction at finite
/// incidence. Circulation uses the frozen incident section speed and the
/// existing first-order induction model. Forces use the full accepted vectors.
///
/// All rows owned by a strip must have the frame's directed span and chord/span
/// lifting plane. Swept layouts supply the physical normal-section chord.
/// This is not an exact finite-induced-angle or reverse-flow section model.
///
/// # Errors
/// The existing solve refusals, `section-frame-invalid` for a missing or
/// incompatible frame, or `incident-flow-invalid` for non-forward local flow.
#[allow(clippy::too_many_arguments)]
pub fn solve_nonlinear_with_section_frames(
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    freestream: [f64; 3],
    rho: f64,
    closure: SectionClosure<'_>,
    frames: &[SectionFrame],
    incident_mps: &[[f64; 3]],
    warm_start: Option<&[f64]>,
) -> Result<NonlinearReport, Refusal> {
    solve_nonlinear_impl(
        op,
        panels,
        strips,
        freestream,
        rho,
        closure,
        Some(incident_mps),
        None,
        warm_start,
        Some(frames),
        None,
        None,
    )
}

/// Nonlinear strip closure with panel-resolved boundary loading and forces.
///
/// `strip_incident_mps` remains the explicitly selected representative flow of
/// each two-dimensional section law. Actual control samples determine the
/// linear chord-row split; actual bound samples determine every panel force.
/// These roles are distinct: this does not infer an unsteady/pitch-rate polar
/// from two point samples. All samples must have positive flow in their owning
/// normal-section chord direction. The common reference sets straight wakes.
///
/// # Errors
/// Original framed-solve refusals; a changed/missing cached panel trace refuses
/// with `influence-operator-stale`. No linear fallback follows a closure failure.
#[allow(clippy::too_many_arguments)]
pub fn solve_nonlinear_with_panel_incident(
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    wake_reference_mps: [f64; 3],
    rho: f64,
    closure: SectionClosure<'_>,
    frames: &[SectionFrame],
    strip_incident_mps: &[[f64; 3]],
    panel_incident: PanelIncidentFlow<'_>,
    warm_start: Option<&[f64]>,
) -> Result<NonlinearReport, Refusal> {
    solve_nonlinear_impl(
        op,
        panels,
        strips,
        wake_reference_mps,
        rho,
        closure,
        Some(strip_incident_mps),
        None,
        warm_start,
        Some(frames),
        None,
        Some(panel_incident),
    )
}

#[allow(clippy::too_many_arguments)]
fn solve_nonlinear_impl(
    op: &InfluenceOperator,
    panels: &[Panel],
    strips: &[StripSpec],
    freestream: [f64; 3],
    rho: f64,
    closure: SectionClosure<'_>,
    strip_incident_mps: Option<&[[f64; 3]]>,
    strip_du_axial: Option<&[f64]>,
    warm_start: Option<&[f64]>,
    section_frames: Option<&[SectionFrame]>,
    mut continuation: Option<&mut continuation::Guard<'_>>,
    panel_incident: Option<PanelIncidentFlow<'_>>,
) -> Result<NonlinearReport, Refusal> {
    if geometry_hash(panels, freestream) != op.geometry_hash {
        return Err(refuse(
            "influence-operator-stale",
            "panels/freestream do not match the operator's geometry hash".into(),
            "rebuild the operator — canard deflection, warp, attitude, or images changed it",
        ));
    }
    if let Some(flow) = panel_incident {
        flow.admit(panels.len())?;
    }
    if panel_incident.map(panel_incident_hash) != op.panel_incident_hash {
        return Err(refuse(
            "influence-operator-stale",
            "panel incident velocities do not match the prepared row loading".into(),
            "rebuild the operator after changing control or bound flow samples",
        ));
    }
    if section_frames.is_none() && (!rho.is_finite() || rho <= 0.0) {
        return Err(refuse(
            "freestream-invalid",
            format!("density {rho} must be finite and positive"),
            "supply air density in kg/m^3",
        ));
    }
    let n = panels.len();
    if n > MAX_PANELS {
        return Err(refuse("panel-count-invalid", format!("{n}"), "cap"));
    }
    if warm_start
        .is_some_and(|values| values.len() != n || !values.iter().all(|value| value.is_finite()))
    {
        return Err(refuse(
            "strips-invalid",
            "warm circulation must have one finite value per panel".into(),
            "supply a complete accepted circulation on the same panel ownership",
        ));
    }
    let mut owned = vec![false; n];
    for s in strips {
        if s.panel_indices.is_empty()
            || !s.chord_m.is_finite()
            || !(s.chord_m > 0.0)
            || !s.twist_rad.is_finite()
        {
            return Err(refuse(
                "strips-invalid",
                "empty strip or bad chord/twist".into(),
                "fix layout",
            ));
        }
        for &i in &s.panel_indices {
            if i >= n || owned[i] {
                return Err(refuse(
                    "strips-invalid",
                    format!("panel {i} missing or doubly owned"),
                    "each panel belongs to exactly one strip",
                ));
            }
            owned[i] = true;
        }
    }
    if strips.is_empty() || owned.iter().any(|v| !v) {
        return Err(refuse(
            "strips-invalid",
            "every panel must belong to exactly one nonempty strip".into(),
            "supply the complete strip ownership before applying section forces",
        ));
    }
    if let Some(frames) = section_frames {
        if frames.len() != strips.len() || strip_incident_mps.is_none() {
            return Err(refuse(
                "section-frame-invalid",
                "one section frame and complete incident vector per strip are required".into(),
                "provide the admitted normal-section layout and accepted local flow",
            ));
        }
        if !rho.is_finite() || rho <= 0.0 || strips.iter().any(|strip| !strip.chord_m.is_finite()) {
            return Err(refuse(
                "strips-invalid",
                "finite positive density and normal-section chords are required".into(),
                "supply physical density and each strip's normal-section chord",
            ));
        }
        for (frame, strip) in frames.iter().zip(strips) {
            for &j in &strip.panel_indices {
                frame.admit_panel(&panels[j])?;
                if let Some(flow) = panel_incident {
                    frame.flow(flow.control_mps[j])?;
                    frame.flow(flow.bound_mps[j])?;
                }
            }
        }
    }
    let vmag = (freestream[0] * freestream[0]
        + freestream[1] * freestream[1]
        + freestream[2] * freestream[2])
        .sqrt();
    let stream = [
        freestream[0] / vmag,
        freestream[1] / vmag,
        freestream[2] / vmag,
    ];
    if let Some(du) = strip_du_axial
        && (du.len() != strips.len() || !du.iter().all(|v| v.is_finite()))
    {
        return Err(refuse(
            "strips-invalid",
            "strip_du_axial length/finiteness".into(),
            "one finite axial increment per strip (prop slipstream)",
        ));
    }
    if strip_incident_mps.is_some_and(|incident| incident.len() != strips.len()) {
        return Err(refuse(
            "incident-flow-invalid",
            "one incident velocity per strip is required".into(),
            "sample every owning strip at the same physical tick",
        ));
    }
    // Uniform and explicit incident inputs share one local-flow owner. Wash
    // changes the chordwise component, never the three-dimensional speed
    // norm; section incidence and the returned force must use that same flow.
    let mut local_velocity = Vec::with_capacity(strips.len());
    for s in 0..strips.len() {
        let mut velocity = strip_incident_mps.map_or(freestream, |incident| incident[s]);
        if section_frames.is_none() {
            velocity[0] += strip_du_axial.map_or(0.0, |du| du[s]);
            let speed = (velocity[0] * velocity[0] + velocity[2] * velocity[2]).sqrt();
            if !velocity.iter().all(|v| v.is_finite())
                || velocity[0] <= 0.0
                || !(speed > 0.0 && speed.is_finite())
            {
                return Err(refuse(
                    "incident-flow-invalid",
                    format!("strip {s} has invalid/reversed chordwise flow {velocity:?}"),
                    "this section model requires finite positive chordwise relative flow",
                ));
            }
        }
        // Framed flow is already complete; its local forward direction is
        // admitted below and need not have a positive global x component.
        local_velocity.push(velocity);
    }
    // All incident values and vortex geometry are fixed during this solve.
    // Cache the expensive Biot–Savart coefficients once; the Picard loop
    // retains the original gamma[j] * coefficient[j] accumulation order.
    let mut downwash = Vec::with_capacity(strips.len());
    let mut section_flow = Vec::with_capacity(strips.len());
    let mut panel_strip = vec![0; n];
    for (s, strip) in strips.iter().enumerate() {
        let front = &panels[strip.panel_indices[0]];
        let mid = [
            (front.a[0] + front.b[0]) / 2.0,
            (front.a[1] + front.b[1]) / 2.0,
            (front.a[2] + front.b[2]) / 2.0,
        ];
        let framed_flow = section_frames
            .map(|frames| frames[s].flow(local_velocity[s]))
            .transpose()?;
        downwash.push(
            panels
                .iter()
                .map(|p| {
                    let mut velocity = crate::trailing_velocity_pub(mid, p.a, p.b, stream);
                    if let Some(ground) = op.ground {
                        let image = ground.image_horseshoe_velocity(mid, p.a, p.b, stream);
                        velocity = [
                            velocity[0] + image[0],
                            velocity[1] + image[1],
                            velocity[2] + image[2],
                        ];
                    }
                    framed_flow.map_or(velocity[2], |flow| flow.induction_velocity(velocity))
                })
                .collect::<Vec<_>>(),
        );
        for &panel in &strip.panel_indices {
            panel_strip[panel] = s;
        }
        section_flow.push(if let Some(flow) = framed_flow {
            (flow.incidence_rad, flow.speed_mps, flow.speed_mps)
        } else {
            let v = local_velocity[s];
            let speed = (v[0] * v[0] + v[2] * v[2]).sqrt();
            (det::atan2(v[2], v[0]), speed, speed)
        });
    }
    // Row-split ratios from the linear solution; strip totals start from
    // the warm start (or the linear totals).
    let lin = &op.linear.gamma;
    let mut ratios: Vec<Vec<f64>> = Vec::with_capacity(strips.len());
    let mut strip_gamma: Vec<f64> = Vec::with_capacity(strips.len());
    for s in strips {
        let total: f64 = s.panel_indices.iter().map(|&i| lin[i]).sum();
        if panel_incident.is_some() && s.panel_indices.len() > 1 {
            let magnitude: f64 = s.panel_indices.iter().map(|&i| lin[i].abs()).sum();
            if total.abs() <= ROW_SUM_FLOOR.max(64.0 * f64::EPSILON * magnitude)
                && magnitude > ROW_SUM_FLOOR
            {
                return Err(refuse(
                    "panel-row-loading-degenerate",
                    "opposing chord-row circulations have an unresolved strip total".into(),
                    "the strip closure cannot normalize this resolved loading; use a resolved aerodynamic model",
                ));
            }
        }
        let r: Vec<f64> = if total.abs() > ROW_SUM_FLOOR {
            s.panel_indices.iter().map(|&i| lin[i] / total).collect()
        } else {
            vec![1.0 / s.panel_indices.len() as f64; s.panel_indices.len()]
        };
        ratios.push(r);
        strip_gamma.push(match warm_start {
            Some(ws) => s.panel_indices.iter().map(|&i| ws[i]).sum(),
            None => total,
        });
    }
    if let Some(guard) = &mut continuation {
        guard.prepare(panels, strips, freestream, lin, section_frames)?;
    }
    let mut gamma = vec![0.0f64; n];
    let scatter = |strip_gamma: &[f64], gamma: &mut Vec<f64>| {
        for (s, spec) in strips.iter().enumerate() {
            for (k, &i) in spec.panel_indices.iter().enumerate() {
                gamma[i] = strip_gamma[s] * ratios[s][k];
            }
        }
    };
    scatter(&strip_gamma, &mut gamma);
    let mut residual = f64::INFINITY;
    let mut regimes = vec![StripRegime::Attached; strips.len()];
    let mut iterations = 0u32;
    if let Some(guard) = &mut continuation {
        let solved = guard.solve(
            &strip_gamma,
            strips,
            &ratios,
            &downwash,
            &section_flow,
            closure,
            n,
        )?;
        strip_gamma = solved.gamma;
        scatter(&strip_gamma, &mut gamma);
        residual = solved.residual;
        regimes = solved.regimes;
        iterations = solved.iterations;
    } else {
        let mut omega = OMEGA_START;
        let mut growth_streak = 0u32;
        let mut next = vec![0.0; strips.len()];
        let mut previous_mismatch = vec![0.0f64; strips.len()];
        let mut oscillation_streak = 0u32;
        let mut newton_attempted = false;
        while iterations < MAX_ITERATIONS {
            iterations += 1;
            let mut worst = 0.0f64;
            // Common scaling keeps the residual angle/norm comparison finite
            // without changing the convergence metric or the circulation update.
            let mut comparison_scale = 0.0f64;
            let mut previous_norm_sq = 0.0f64;
            let mut current_norm_sq = 0.0f64;
            let mut direction_dot = 0.0f64;
            for (s, spec) in strips.iter().enumerate() {
                let mut w = 0.0;
                for (j, coefficient) in downwash[s].iter().enumerate() {
                    let term = gamma[j] * coefficient;
                    w += term;
                }
                // Sign chain (settled EMPIRICALLY by the battery's physical
                // fixtures): in this basis the lift-up circulation sign is
                // negative and the trailing kernel returns w < 0 for the
                // lift-up system, so the downwash correction enters with a
                // PLUS — the attached fixture (tracks the exact linear
                // solve) and the weight-class camber fixture jointly pin the
                // composite sign; a wrong sign fails both.
                let (alpha_incident, speed_induction, speed_circulation) = section_flow[s];
                let alpha_eff = alpha_incident + spec.twist_rad + (w / speed_induction);
                let (cl, regime) = closure(s, alpha_eff);
                if !cl.is_finite() {
                    return Err(refuse(
                        "nonlinear-did-not-converge",
                        format!(
                            "closure returned non-finite cl at strip {s} (alpha_eff {alpha_eff})"
                        ),
                        "the closure must be finite over the reachable alpha range; NEVER fall back silently to the linear answer",
                    ));
                }
                regimes[s] = regime;
                // Prop slipstream: the washed strip sees a higher local speed
                // (axial increment du) — the REAL prop->wing coupling arm.
                let v_local = speed_circulation;
                // The solver's Γ sign convention (BC with −z normals, a→b
                // along +y) is NEGATIVE for lift-up — the first battery run
                // converged to −5420 N because the closure assumed the
                // opposite sign. Match the solver, not the textbook.
                let target = -0.5 * v_local * spec.chord_m * cl;
                let mismatch = target - strip_gamma[s];
                if !mismatch.is_finite() {
                    return Err(refuse(
                        "nonlinear-did-not-converge",
                        format!("non-finite circulation mismatch at strip {s}"),
                        "the closure and circulation must remain finite; NEVER fall back silently to the linear answer",
                    ));
                }
                let prior = previous_mismatch[s];
                let component_scale = prior.abs().max(mismatch.abs());
                if component_scale > comparison_scale {
                    let ratio = comparison_scale / component_scale;
                    let squared = ratio * ratio;
                    previous_norm_sq *= squared;
                    current_norm_sq *= squared;
                    direction_dot *= squared;
                    comparison_scale = component_scale;
                }
                if comparison_scale > 0.0 {
                    let old_scaled = prior / comparison_scale;
                    let new_scaled = mismatch / comparison_scale;
                    previous_norm_sq += old_scaled * old_scaled;
                    current_norm_sq += new_scaled * new_scaled;
                    direction_dot += old_scaled * new_scaled;
                }
                previous_mismatch[s] = mismatch;
                // Residual = the OMEGA-INDEPENDENT fixed-point mismatch (the
                // step-size metric shrank with every safeguard halving and
                // faked progress — a measured lesson).
                worst = worst.max((target - strip_gamma[s]).abs() / (strip_gamma[s].abs() + 1e-9));
                // Statement-split (guzez.7.2.1): a + omega*(t-a) is a
                // fusable mul-add; bind the update first.
                let upd = omega * (target - strip_gamma[s]);
                next[s] = strip_gamma[s] + upd;
            }
            // The scalar relative residual can alternate as a strip passes near
            // zero, and an unstable mode may grow less than 25% each time. Both
            // evade the legacy two-growth guard indefinitely. Two successive
            // residual reversals (angle >120 degrees) with no norm contraction
            // identify that oscillatory mode independently of the denominator.
            // The epsilon allowance recognizes a roundoff-level two-cycle; it
            // does not relax GAMMA_TOL or accept any circulation as converged.
            let opposing = direction_dot < 0.0
                && 4.0 * direction_dot * direction_dot > previous_norm_sq * current_norm_sq;
            let noncontracting = previous_norm_sq > 0.0
                && current_norm_sq >= previous_norm_sq * (1.0 - 64.0 * f64::EPSILON);
            if worst >= GAMMA_TOL && opposing && noncontracting {
                oscillation_streak += 1;
            } else {
                oscillation_streak = 0;
            }
            if oscillation_streak >= 2 {
                omega *= 0.5;
                oscillation_streak = 0;
                growth_streak = 0;
                if omega < OMEGA_MIN {
                    return Err(refuse(
                        "nonlinear-did-not-converge",
                        format!(
                            "oscillation relaxation floor: residual {worst:e} at iteration {iterations}"
                        ),
                        "the current branch did not contract within the admitted relaxation range; NEVER fall back silently to the linear answer",
                    ));
                }
                // Reevaluate the same current state with the smaller relaxation;
                // no extrapolation, cold restart, or search for another branch.
                continue;
            }
            // Judge divergence using the physical circulation mismatch, not
            // its state-dependent acceptance denominator. A strip crossing
            // zero can make |target-Gamma|/(|Gamma|+1e-9) grow even while every
            // physical mode contracts. Repeatedly damping that crossing can
            // exhaust the budget on a well-resolved attached solution. The
            // shared scaling above preserves the norm ratio without overflow;
            // the original componentwise tolerance below remains unchanged.
            if previous_norm_sq > 0.0 && current_norm_sq > 1.25 * 1.25 * previous_norm_sq {
                growth_streak += 1;
                if growth_streak >= 2 {
                    // Two CONSECUTIVE growths: halve the relaxation and RETRY
                    // from the current state (safeguard; never accept a
                    // persistently growing step). A SINGLE growth is accepted:
                    // in a multisurface system a settling surface legitimately
                    // forces a one-iteration residual spike on the surfaces it
                    // washes (canard -> wing, measured in E4.6a-ii), and
                    // halving on first growth floors omega during a convergent
                    // joint transient. A truly divergent closure grows every
                    // iteration and still hits the floor refusal.
                    omega *= 0.5;
                    growth_streak = 0;
                    if omega < OMEGA_MIN {
                        return Err(refuse(
                            "nonlinear-did-not-converge",
                            format!(
                                "relaxation floor: residual {residual:e} at iteration {iterations}"
                            ),
                            "the closure/geometry pair is outside the admitted domain; NEVER fall back silently to the linear answer",
                        ));
                    }
                    continue;
                }
            } else {
                growth_streak = 0;
            }
            core::mem::swap(&mut strip_gamma, &mut next);
            scatter(&strip_gamma, &mut gamma);
            residual = worst;
            if residual < GAMMA_TOL {
                break;
            }
            // Ground-effect multisurface layouts (biplane + canard + twin rudders +
            // mirror images) can contract slowly under fixed-omega Jacobi Picard after
            // an oscillation cut even when deep inside the local basin of a smooth root.
            // Polish locally with safeguarded damped Newton on the IDENTICAL fixed-point
            // equation while keeping free-air (`op.ground.is_none()`) bit-identical.
            if op.ground.is_some()
                && !newton_attempted
                && iterations >= 200
                && residual < 1.0e-2
                && iterations + 16 < MAX_ITERATIONS
            {
                newton_attempted = true;
                let ns = strips.len();
                let mut strip_dw = vec![0.0_f64; ns * ns];
                for s in 0..ns {
                    for t in 0..ns {
                        let mut acc = 0.0_f64;
                        for (row_k, &j) in strips[t].panel_indices.iter().enumerate() {
                            let term = downwash[s][j] * ratios[t][row_k];
                            acc += term;
                        }
                        strip_dw[s * ns + t] = acc;
                    }
                }
                let eval_eq = |sg: &[f64], f_out: &mut [f64], reg_out: &mut [StripRegime]| -> Option<(f64, f64)> {
                    let mut norm2 = 0.0_f64;
                    let mut max_rel = 0.0_f64;
                    for (s, spec) in strips.iter().enumerate() {
                        let mut w = 0.0_f64;
                        for t in 0..ns {
                            let term = sg[t] * strip_dw[s * ns + t];
                            w += term;
                        }
                        let (alpha_inc, speed_ind, speed_circ) = section_flow[s];
                        let alpha_eff = alpha_inc + spec.twist_rad + w / speed_ind;
                        let (cl, reg) = closure(s, alpha_eff);
                        if !cl.is_finite() {
                            return None;
                        }
                        reg_out[s] = reg;
                        let target = -0.5 * speed_circ * spec.chord_m * cl;
                        let fs = sg[s] - target;
                        if !fs.is_finite() {
                            return None;
                        }
                        f_out[s] = fs;
                        let sq = fs * fs;
                        norm2 += sq;
                        max_rel = max_rel.max(fs.abs() / (sg[s].abs() + 1.0e-9));
                    }
                    Some((norm2, max_rel))
                };
                let mut f_cur = vec![0.0_f64; ns];
                let mut reg_cur = regimes.clone();
                if let Some((mut norm2_cur, mut rel_cur)) = eval_eq(&strip_gamma, &mut f_cur, &mut reg_cur) {
                    let mut jac = vec![0.0_f64; ns * ns];
                    let mut perm: Vec<usize> = (0..ns).collect();
                    let mut delta = vec![0.0_f64; ns];
                    let mut cand = vec![0.0_f64; ns];
                    let mut f_cand = vec![0.0_f64; ns];
                    let mut reg_cand = reg_cur.clone();
                    for _ in 0..16 {
                        if rel_cur < GAMMA_TOL || iterations >= MAX_ITERATIONS {
                            break;
                        }
                        iterations += 1;
                        // Assemble exact strip Jacobian with central-difference section slope.
                        let mut singular = false;
                        for (s, spec) in strips.iter().enumerate() {
                            let mut w = 0.0_f64;
                            for t in 0..ns {
                                let term = strip_gamma[t] * strip_dw[s * ns + t];
                                w += term;
                            }
                            let (alpha_inc, speed_ind, speed_circ) = section_flow[s];
                            let alpha_eff = alpha_inc + spec.twist_rad + w / speed_ind;
                            let h_a = 1.0e-6;
                            let (cl_p, _) = closure(s, alpha_eff + h_a);
                            let (cl_m, _) = closure(s, alpha_eff - h_a);
                            let cl_prime = (cl_p - cl_m) / (2.0 * h_a);
                            if !cl_prime.is_finite() {
                                singular = true;
                                break;
                            }
                            let scale = 0.5 * (speed_circ / speed_ind) * spec.chord_m * cl_prime;
                            for t in 0..ns {
                                let diag = if s == t { 1.0 } else { 0.0 };
                                let off = scale * strip_dw[s * ns + t];
                                jac[s * ns + t] = diag + off;
                            }
                        }
                        if singular {
                            break;
                        }
                        // Deterministic partial-pivoting LU solve of jac * delta = -f_cur.
                        for (idx, slot) in perm.iter_mut().enumerate() {
                            *slot = idx;
                        }
                        for k in 0..ns {
                            let mut piv = k;
                            let mut best = jac[perm[k] * ns + k].abs();
                            for r in (k + 1)..ns {
                                let mag = jac[perm[r] * ns + k].abs();
                                if mag > best {
                                    best = mag;
                                    piv = r;
                                }
                            }
                            if !best.is_finite() || best <= 1.0e-14 {
                                singular = true;
                                break;
                            }
                            perm.swap(k, piv);
                            let pk = perm[k];
                            let diag = jac[pk * ns + k];
                            for r in (k + 1)..ns {
                                let pr = perm[r];
                                let factor = jac[pr * ns + k] / diag;
                                jac[pr * ns + k] = factor;
                                for c in (k + 1)..ns {
                                    let upd = factor * jac[pk * ns + c];
                                    jac[pr * ns + c] -= upd;
                                }
                            }
                        }
                        if singular {
                            break;
                        }
                        for r in 0..ns {
                            let pr = perm[r];
                            let mut s = -f_cur[pr];
                            for c in 0..r {
                                let upd = jac[pr * ns + c] * delta[c];
                                s -= upd;
                            }
                            delta[r] = s;
                        }
                        for r in (0..ns).rev() {
                            let pr = perm[r];
                            let mut s = delta[r];
                            for c in (r + 1)..ns {
                                let upd = jac[pr * ns + c] * delta[c];
                                s -= upd;
                            }
                            delta[r] = s / jac[pr * ns + r];
                        }
                        if !delta.iter().all(|v| v.is_finite()) {
                            break;
                        }
                        let mut step = 1.0_f64;
                        let mut accepted = false;
                        for _ in 0..8 {
                            for s in 0..ns {
                                let move_s = step * delta[s];
                                cand[s] = strip_gamma[s] + move_s;
                            }
                            if let Some((n2, rel)) = eval_eq(&cand, &mut f_cand, &mut reg_cand)
                                && (n2 < norm2_cur || rel < GAMMA_TOL)
                            {
                                strip_gamma.copy_from_slice(&cand);
                                f_cur.copy_from_slice(&f_cand);
                                reg_cur.copy_from_slice(&reg_cand);
                                norm2_cur = n2;
                                rel_cur = rel;
                                accepted = true;
                                break;
                            }
                            step *= 0.5;
                        }
                        if !accepted {
                            break;
                        }
                    }
                    scatter(&strip_gamma, &mut gamma);
                    regimes.copy_from_slice(&reg_cur);
                    residual = rel_cur;
                    if residual < GAMMA_TOL {
                        break;
                    }
                }
            }
        }
    }
    if residual >= GAMMA_TOL {
        return Err(refuse(
            "nonlinear-did-not-converge",
            format!("iteration cap {MAX_ITERATIONS}: residual {residual:e}"),
            "raise the strip resolution or check the closure's regularity",
        ));
    }
    // Reuse the prepared trailing-sheet operator at the accepted gamma.
    // Reconstructing incidence from cl loses its sign/branch near stall, while
    // using only geometric incidence silently drops the induction correction.
    let alpha_eff_rad = strips
        .iter()
        .enumerate()
        .map(|(s, strip)| {
            let mut w = 0.0;
            for (j, coefficient) in downwash[s].iter().enumerate() {
                let term = gamma[j] * coefficient;
                w += term;
            }
            let (incident, induction_speed, _) = section_flow[s];
            incident + strip.twist_rad + w / induction_speed
        })
        .collect();
    // Branch identity: the regime pattern, content-hashed.
    let mut pattern = Vec::with_capacity(strips.len());
    for r in &regimes {
        pattern.push(match r {
            StripRegime::Attached => 0u8,
            StripRegime::Blended => 1,
            StripRegime::Separated => 2,
        });
    }
    let branch_id = hash_domain("org.frankensim.fs-wing.branch.v1", &pattern).to_hex();
    // Kutta–Joukowsky force and the existing body-z lift receipt.
    let mut total = 0.0;
    let mut total_force_n = [0.0; 3];
    for (j, p) in panels.iter().enumerate() {
        let freestream =
            panel_incident.map_or(local_velocity[panel_strip[j]], |flow| flow.bound_mps[j]);
        let seg = [p.b[0] - p.a[0], p.b[1] - p.a[1], p.b[2] - p.a[2]];
        // Statement-split (guzez.7.2.1): no within-expression
        // mul-sub/mul-add for LLVM to contract into FMA.
        let fx1 = freestream[1] * seg[2];
        let fx2 = freestream[2] * seg[1];
        let fy1 = freestream[2] * seg[0];
        let fy2 = freestream[0] * seg[2];
        let fz1 = freestream[0] * seg[1];
        let fz2 = freestream[1] * seg[0];
        let f = [fx1 - fx2, fy1 - fy2, fz1 - fz2];
        let term = -rho * gamma[j] * f[2];
        total += term;
        let force_scale = rho * gamma[j];
        let force_x = force_scale * f[0];
        let force_y = force_scale * f[1];
        total_force_n[0] += force_x;
        total_force_n[1] += force_y;
    }
    // Preserve the existing lift accumulation and its exact z projection.
    total_force_n[2] = -total;
    if panel_incident.is_some() && !total_force_n.iter().all(|value| value.is_finite()) {
        return Err(refuse(
            "nonlinear-did-not-converge",
            "resolved panel forces are not representable".into(),
            "reduce the physical input range; no partial force receipt is returned",
        ));
    }
    Ok(NonlinearReport {
        gamma,
        residual,
        iterations,
        branch_id,
        regimes,
        alpha_eff_rad,
        total_lift_n: total,
        total_force_n,
    })
}
