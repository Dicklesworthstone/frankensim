//! Compose a [`BernoulliAperture`] onto a characteristic line.
//!
//! The time port is the TMM reflectance FIR
//! ([`crate::driving_point`]). Reed lay is an [`fs_dcontact`] obstacle
//! whose Hunt–Crossley `χ` is matched to the existing viscous damper
//! (not a private impact law). Observer absorption is applied once
//! by realize (ISO 9613-1). Vocal folds, lip reeds, and relief
//! valves are the same objects.

use crate::acoustic_realize::AcousticRealizeError;
use crate::bernoulli_aperture::BernoulliAperture;
use crate::thin_plate::PlateBank;
use crate::unilateral_contact::slit_contact_coefficients;
use fs_dcontact::Obstacle;
use fs_duct::{Duct, Termination};
use fs_material::gas::GasState;
use fs_math::det;
use fs_scenario::BeatingReed;

mod contact;
pub(crate) use contact::{
    JunctionPressure, OpeningPropagator, step_with_opening as step_profiled_aperture,
    step_opening_account,
};
pub(crate) mod loaded;

/// Realize mouthpiece pressure from a beating reed on a TMM bore.
///
/// Since the block render API landed (music bead 3ez8g.2.1) this is a
/// thin wrapper over [`crate::render::ReedBoreVoice`]: the voice owns the
/// per-sample loop; this one-shot path builds it, renders `n` samples in
/// one block, and swaps the caller's plate bank in and out so refusal
/// semantics (bank untouched on error) and results stay byte-identical to
/// the pre-API code. Two paths, one loop body — they cannot drift.
///
/// # Errors
/// Domain, TMM, or solver refusals.
#[allow(clippy::too_many_arguments)] // one coherent realization record
pub fn realize_reed_bore(
    physics: &Duct,
    gas: &GasState,
    reed: BeatingReed,
    termination: Termination,
    plates: &mut PlateBank,
    listener_m: f64,
    sample_rate_hz: u32,
    n: usize,
    wall: Option<&fs_phs::WallPin>,
) -> Result<Vec<f64>, AcousticRealizeError> {
    realize_reed_bore_with_ladder(
        physics,
        gas,
        reed,
        termination,
        plates,
        listener_m,
        sample_rate_hz,
        n,
        wall,
        None,
    )
    .map(|(hist, _)| hist)
}

/// Realize mouthpiece pressure from a beating reed on a TMM bore with an
/// explicit [`crate::driving_point::LineLadder`], returning the pressure
/// history together with the [`crate::driving_point::LineRealization`] receipt.
///
/// # Errors
/// Domain, TMM, ladder-convergence, or solver refusals.
#[allow(clippy::too_many_arguments)] // one coherent realization record
pub fn realize_reed_bore_with_ladder(
    physics: &Duct,
    gas: &GasState,
    reed: BeatingReed,
    termination: Termination,
    plates: &mut PlateBank,
    listener_m: f64,
    sample_rate_hz: u32,
    n: usize,
    wall: Option<&fs_phs::WallPin>,
    ladder: Option<&crate::driving_point::LineLadder>,
) -> Result<(Vec<f64>, crate::driving_point::LineRealization), AcousticRealizeError> {
    let mut voice = crate::render::ReedBoreVoice::new_with_ladder(
        physics,
        gas,
        reed,
        termination,
        PlateBank::default(),
        listener_m,
        sample_rate_hz,
        n,
        wall,
        ladder,
    )?;
    // Move the caller's bank in only after every fallible admission step
    // has succeeded, and back out unconditionally, so a refusal leaves it
    // untouched and success returns the post-render plate state exactly
    // as the pre-API loop did.
    core::mem::swap(voice.plate_bank_mut(), plates);
    let mut p_bore_hist = vec![0.0; n];
    let result = voice.step_block(&mut p_bore_hist);
    core::mem::swap(voice.plate_bank_mut(), plates);
    result?;
    Ok((p_bore_hist, voice.line_realization().clone()))
}

pub(crate) fn blowing_envelope(reed: BeatingReed, t: f64) -> f64 {
    if reed.attack_s <= 0.0 {
        return reed.blowing_pressure_pa;
    }
    if t >= reed.attack_s {
        return reed.blowing_pressure_pa;
    }
    let x = t / reed.attack_s;
    reed.blowing_pressure_pa * 0.5 * (1.0 - det::cos(core::f64::consts::PI * x))
}

/// Effective pressure area consistent with the declared static closing point:
/// k H = P_c A. This is an effective modal area, not a measured surface mesh.
/// A zero stiffness retains the legacy 25 mm face-length reduction, whose
/// stiffness is itself derived from the closing pressure.
pub(crate) fn reed_pressure_face(reed: BeatingReed) -> f64 {
    if reed.stiffness_n_m > 0.0 {
        (reed.stiffness_n_m / reed.closing_pressure_pa) * reed.rest_opening_m
    } else {
        reed.width_m * 0.025
    }
}

/// Shared primitive-domain admission for characteristic and ODE reed paths.
/// Zero mass/stiffness retain the existing quasistatic/derived-stiffness cases.
pub(crate) fn reed_parameters_valid(reed: BeatingReed) -> bool {
    [reed.rest_opening_m, reed.width_m, reed.closing_pressure_pa]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
        && [
            reed.blowing_pressure_pa,
            reed.attack_s,
            reed.mass_kg,
            reed.stiffness_n_m,
            reed.damping_ratio,
        ]
        .iter()
        .all(|x| x.is_finite() && *x >= 0.0)
}

pub(crate) fn reed_structural(reed: BeatingReed) -> (f64, f64) {
    let face = reed_pressure_face(reed);
    let k = if reed.stiffness_n_m > 0.0 {
        reed.stiffness_n_m
    } else {
        reed.closing_pressure_pa * face / reed.rest_opening_m
    };
    let r_damp = 2.0 * reed.damping_ratio * det::sqrt((k * reed.mass_kg).max(0.0));
    (k, r_damp)
}

pub(crate) fn aperture_of(reed: BeatingReed) -> BernoulliAperture {
    BernoulliAperture {
        rest_opening_m: reed.rest_opening_m,
        width_m: reed.width_m,
        closing_pressure_pa: reed.closing_pressure_pa,
    }
}

/// Positive velocity widens the opening and draws fluid out of the bore.
/// Conjugate to F = -A (Pmouth - Pbore): F v = deltaP * Uswept.
/// Silva et al., arXiv:0810.2870, Eq. 27: Ujet = Ubore + A dy/dt.
pub(crate) fn reed_swept_flow(face_m2: f64, opening_velocity_m_s: f64) -> f64 {
    -face_m2 * opening_velocity_m_s
}

/// Aperture-junction solver mode (bead frankensim-2s4i5).
///
/// `Strict` is the default: bounded bracket expansion followed by
/// deterministic bisection to floating-point resolution. `FastNewton` is a
/// DECLARED FAST MODE (the fs-rand ziggurat precedent): island Newton
/// on the analytic Jacobian with a monotone-descent guard that hands
/// every cornered sample to the strict path. It is not bitwise-equal
/// to the strict path and must never become the default until it
/// earns the same proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReedSolverMode {
    /// Deterministic bisection — the certification default.
    #[default]
    Strict,
    /// Declared fast mode: guarded analytic-Jacobian Newton.
    FastNewton,
}

/// Per-voice counters backing the fast-mode fallback-hit-rate receipt
/// (bead frankensim-2s4i5).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FastSolveStats {
    /// Samples resolved by Newton without fallback.
    pub newton_samples: u64,
    /// Samples handed to the strict path (cornered or non-monotone).
    pub fallback_samples: u64,
}

impl FastSolveStats {
    /// Fraction of solver-work samples that needed the strict path.
    /// The closed-branch early-out is shared structure, not solver
    /// work, and counts in neither numerator nor denominator.
    #[must_use]
    pub fn fallback_rate(&self) -> f64 {
        let total = self.newton_samples + self.fallback_samples;
        if total == 0 {
            0.0
        } else {
            self.fallback_samples as f64 / total as f64
        }
    }
}

/// Flow dead zone: `fs_phs::bernoulli_volume_flow` returns exactly 0
/// for `|dp| < 1e-12`; there the residual slope is the wave term alone.
const FLOW_DEAD_ZONE_PA: f64 = 1.0e-12;
/// Corner guard: below this |dp| the Bernoulli sqrt kink makes the
/// analytic slope unreliable, so the sample goes to the strict path.
/// Far below any physically meaningful reed pressure (uPa scale).
const NEWTON_CORNER_PA: f64 = 1.0e-6;
/// Newton cap before handing the sample to the strict path.
const NEWTON_MAX_ITERS: usize = 12;
/// Line-search halvings allowed before the sample is declared
/// cornered (4 halvings cover a 16x overshoot).
const NEWTON_BACKTRACK_MAX: u32 = 4;
/// Relative pressure-step tolerance, with a 1 Pa absolute reference scale.
/// Strict mode instead refines a sign-changing pressure bracket until
/// its endpoints are adjacent floating-point values.
const NEWTON_STEP_TOL: f64 = 1.0e-9;

// Arithmetic bisection near zero may cross the full binary64 exponent
// range before reaching adjacent values, including subnormals. A fixed
// 96-step cap is insufficient even for a 1e-20 Pa root in a kPa bracket.
// Leave two extra steps beyond MAX_EXP - MIN_EXP + MANTISSA_DIGITS.
const STRICT_MAX_BISECTIONS: usize = 2100;

/// Analytic `d f / d p_plus` of [`reed_flow_mismatch`] at `p_plus`.
///
/// With `dp = p_m − ((1+r0)·p_plus + p_minus_hist)`:
/// `f = U(dp) + u_body − ((1−r0)·p_plus − p_minus_hist)/zc`, so
/// `f' = −(1+r0)·U'(dp) − (1−r0)/zc`. The Bernoulli law is smooth in
/// the aperture interior (`U' = w·(o'·g + o·g')`) but has an unbounded
/// slope as `|dp| → 0`; [`NEWTON_CORNER_PA`] refuses those samples.
#[allow(clippy::too_many_arguments)] // mirrors reed_flow_mismatch
fn reed_flow_jacobian(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    p_plus: f64,
) -> Option<f64> {
    let dp = p_m - ((1.0 + r0) * p_plus + p_minus_hist);
    if !dp.is_finite() || dp.abs() < NEWTON_CORNER_PA {
        return None;
    }
    let open_raw = 1.0 - dp / reed.closing_pressure_pa;
    if !open_raw.is_finite() {
        return None;
    }
    let opening = reed.rest_opening_m * open_raw.clamp(0.0, 1.0);
    // Interior derivative of the clamp; saturated ends are flat.
    let d_opening = if open_raw > 0.0 && open_raw < 1.0 {
        -reed.rest_opening_m / reed.closing_pressure_pa
    } else {
        0.0
    };
    let du_dp_wave_term = -(1.0 - r0) / zc;
    if dp.abs() < FLOW_DEAD_ZONE_PA {
        return Some(du_dp_wave_term);
    }
    let g = dp.signum() * fs_math::det::sqrt(2.0 * dp.abs() / rho);
    let g_prime = 1.0 / (rho * fs_math::det::sqrt(2.0 * dp.abs() / rho));
    let du_dp_flow = reed.width_m * (d_opening * g + opening * g_prime);
    let jacobian = -(1.0 + r0) * du_dp_flow + du_dp_wave_term;
    if jacobian.is_finite() && jacobian.abs() > f64::MIN_POSITIVE {
        Some(jacobian)
    } else {
        None
    }
}

/// Declared fast mode: guarded island Newton on the analytic Jacobian.
///
/// Convergence uses a pressure-step tolerance. Any cornered sample —
/// sqrt kink, non-finite state,
/// vanishing slope, non-monotone residual, or iteration cap — is
/// handed untouched to the strict bisection and counted in
/// `stats.fallback_samples`. The strict path remains the
/// certification default; this mode exists so a measured budget row
/// can price the upgrade.
#[allow(clippy::too_many_arguments)] // one coherent junction record
pub(crate) fn solve_reed_wave_fast(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    guess: f64,
    u_body: f64,
    stats: &mut FastSolveStats,
) -> Result<f64, AcousticRealizeError> {
    solve_reed_wave_fast_tolerance(
        reed,
        rho,
        zc,
        r0,
        p_minus_hist,
        p_m,
        guess,
        u_body,
        stats,
        NEWTON_STEP_TOL,
    )
}

// Same guarded Newton algorithm, with an explicit dimensionless relative
// pressure-step tolerance for convergence studies. No physics/control changes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_reed_wave_fast_tolerance(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    guess: f64,
    u_body: f64,
    stats: &mut FastSolveStats,
    step_tolerance: f64,
) -> Result<f64, AcousticRealizeError> {
    if !step_tolerance.is_finite() || step_tolerance <= 0.0 || step_tolerance > 1.0 {
        return Err(AcousticRealizeError::InvalidDescription {
            what: "Newton step tolerance must be in (0, 1]",
        });
    }
    // Shared closed-branch early-out: identical bytes in both modes
    // (no aperture flow at all), so it is not a solver-work sample.
    if let Some(closed_plus) = closed_reed_wave(reed, zc, r0, p_minus_hist, p_m, u_body) {
        return Ok(closed_plus);
    }
    let mut p = guess;
    let mut f = reed_flow_mismatch(reed, rho, zc, r0, p_minus_hist, p_m, p, u_body);
    if !f.is_finite() {
        stats.fallback_samples += 1;
        return solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body);
    }
    for _ in 0..NEWTON_MAX_ITERS {
        let Some(j) = reed_flow_jacobian(reed, rho, zc, r0, p_minus_hist, p_m, p) else {
            stats.fallback_samples += 1;
            return solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body);
        };
        // Damped Newton: the raw step may overshoot the root from a
        // cold seed (measured: |f_new| can exceed |f| by <20% with the
        // true root lying BETWEEN the iterates). Halve the step until
        // the residual magnitude strictly decreases; a cornered sample
        // that never improves hands itself to the strict path.
        let full_step = -f / j;
        if !full_step.is_finite() {
            stats.fallback_samples += 1;
            return solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body);
        }
        let mut applied = full_step;
        let mut p_new = p + applied;
        let mut f_new = reed_flow_mismatch(reed, rho, zc, r0, p_minus_hist, p_m, p_new, u_body);
        let mut halvings = 0_u32;
        while (!f_new.is_finite() || f_new.abs() >= f.abs()) && halvings < NEWTON_BACKTRACK_MAX {
            applied *= 0.5;
            p_new = p + applied;
            f_new = reed_flow_mismatch(reed, rho, zc, r0, p_minus_hist, p_m, p_new, u_body);
            halvings += 1;
        }
        if !f_new.is_finite() || f_new.abs() >= f.abs() {
            stats.fallback_samples += 1;
            return solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body);
        }
        // Converged on an UNDOUBLED full step; a backtracked step means
        // "still descending", never "done".
        let converged = halvings == 0 && full_step.abs() <= step_tolerance * (1.0 + p_new.abs());
        p = p_new;
        f = f_new;
        if converged {
            stats.newton_samples += 1;
            return Ok(p);
        }
    }
    stats.fallback_samples += 1;
    solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body)
}

#[allow(clippy::too_many_arguments)] // one coherent reed-step record
pub(crate) fn step_massive_reed(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    p_minus: f64,
    p_m: f64,
    y: f64,
    v: f64,
    dt: f64,
    u_body: f64,
    lay: Option<&Obstacle>,
    mode: ReedSolverMode,
    stats: &mut FastSolveStats,
) -> Result<(f64, f64, f64), AcousticRealizeError> {
    let result = match lay {
        Some(obstacle) => contact::step(
            reed, rho, zc, p_minus, p_m, y, v, dt, u_body, obstacle,
        )?,
        None => {
            // Contact-free motion uses the SAME implicit midpoint opening and
            // swept-face flow as the contact/material path. The old closed form
            // survives only as a root predictor inside that common equation.
            let next = contact::step_with_contact_response(
                reed,
                rho,
                zc,
                p_minus,
                p_m,
                y,
                v,
                dt,
                u_body,
                |opening| Ok(opening.max(0.0)),
                None,
                contact::OpeningPropagator::Midpoint,
                |opening, moving| {
                    solve_moving_aperture_wave(
                        reed.width_m,
                        opening,
                        rho,
                        zc,
                        p_minus,
                        p_m,
                        moving,
                    )
                },
                |_after, _velocity| {
                    Ok(fs_dcontact::AffineContactResponse {
                        elastic_force: 0.0,
                        force: 0.0,
                        dissipated_power: 0.0,
                    })
                },
            )?;
            (next.outgoing, next.opening, next.velocity)
        }
    };
    if mode == ReedSolverMode::FastNewton {
        // The quasistatic pressure Newton does not describe a moving aperture.
        stats.fallback_samples += 1;
    }
    Ok(result)
}

// Closed-form frozen-opening reduction retained only to seed the common implicit
// moving-opening solve. It is not a physical stepping API: final flow must be
// reevaluated at the midpoint opening and the same midpoint swept-face velocity.
#[allow(clippy::too_many_arguments)]
pub(super) fn massive_reed_predictor(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    p_minus: f64,
    p_m: f64,
    y: f64,
    v: f64,
    dt: f64,
    u_body: f64,
) -> Result<(f64, f64, f64), AcousticRealizeError> {
    if ![
        rho,
        zc,
        p_minus,
        p_m,
        y,
        v,
        dt,
        u_body,
        reed.mass_kg,
        reed.rest_opening_m,
        reed.width_m,
        reed.closing_pressure_pa,
        reed.stiffness_n_m,
        reed.damping_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
        || rho <= 0.0
        || zc <= 0.0
        || dt <= 0.0
        || reed.mass_kg <= 0.0
        || reed.rest_opening_m <= 0.0
        || reed.width_m <= 0.0
        || reed.closing_pressure_pa <= 0.0
        || reed.stiffness_n_m < 0.0
        || reed.damping_ratio < 0.0
    {
        return Err(AcousticRealizeError::Reed {
            what: "massive reed predictor requires finite admitted mechanics and positive time step",
        });
    }
    let face = reed_pressure_face(reed);
    let (k, r_damp) = reed_structural(reed);
    let half_dt = 0.5 * dt;
    let mass_mid = reed.mass_kg + half_dt * r_damp + half_dt * half_dt * k;
    let v_free =
        (reed.mass_kg * v - half_dt * k * (y - reed.rest_opening_m)) / mass_mid;
    let beta = half_dt * face / mass_mid;
    let load = 1.0 + zc * face * beta;
    let drive =
        (p_m - 2.0 * p_minus - zc * (reed_swept_flow(face, v_free) + u_body)) / load;
    if !mass_mid.is_finite()
        || mass_mid <= 0.0
        || !load.is_finite()
        || load <= 0.0
        || !v_free.is_finite()
        || !drive.is_finite()
    {
        return Err(AcousticRealizeError::Reed {
            what: "massive reed predictor left the finite set",
        });
    }
    let jet_pressure = solve_moving_aperture_wave(
        reed.width_m,
        y.max(0.0),
        rho,
        zc / load,
        0.0,
        drive,
        0.0,
    )?;
    let dp = drive - jet_pressure;
    let p_plus = p_m - p_minus - dp;
    let v_mid = v_free - beta * dp;
    let y1 = y + dt * v_mid;
    let v1 = 2.0 * v_mid - v;
    if !p_plus.is_finite() || !y1.is_finite() || !v1.is_finite() {
        return Err(AcousticRealizeError::Reed {
            what: "massive reed predictor left the finite set",
        });
    }
    Ok((p_plus, y1, v1))
}

/// Fixed-state characteristic junction, shared by any moving slit valve.
/// `Uwave = Ujet + Umoving`, with `p = p+ + p-` and
/// `Uwave = (p+ - p-)/Z`. At fixed opening the residual is monotone.
/// Its root lies between zero jet flow and zero pressure drop, including
/// reversed flow. No quasistatic closing-pressure law enters this solve.
#[allow(clippy::too_many_arguments)]
fn solve_moving_aperture_wave(
    width: f64,
    opening: f64,
    rho: f64,
    zc: f64,
    p_minus: f64,
    p_m: f64,
    moving_flow: f64,
) -> Result<f64, AcousticRealizeError> {
    let no_jet = p_minus + zc * moving_flow;
    let no_drop = p_m - p_minus;
    if !no_jet.is_finite() || !no_drop.is_finite() || !opening.is_finite() {
        return Err(AcousticRealizeError::Reed {
            what: "moving aperture junction left the finite set",
        });
    }
    if opening == 0.0 {
        return Ok(no_jet);
    }
    let mut lo = no_jet.min(no_drop);
    let mut hi = no_jet.max(no_drop);
    for _ in 0..64 {
        let p_plus = f64::midpoint(lo, hi);
        let jet = fs_phs::bernoulli_volume_flow(width, opening, p_m - (p_plus + p_minus), rho);
        let mismatch = jet + moving_flow - (p_plus - p_minus) / zc;
        if !mismatch.is_finite() {
            return Err(AcousticRealizeError::Reed {
                what: "moving aperture flow left the finite set",
            });
        }
        if mismatch > 0.0 {
            lo = p_plus;
        } else {
            hi = p_plus;
        }
    }
    Ok(f64::midpoint(lo, hi))
}

/// A closed slit has zero jet flow, but a moving body still supplies flow:
/// `(1-r0) p_plus - p_minus_hist = Zc Ubody`. Closure must be checked at
/// this loaded pressure: body motion can reopen an otherwise closed slit.
/// A singular or nonfinite candidate cannot establish the closed branch.
fn closed_reed_wave(
    reed: BeatingReed,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    u_body: f64,
) -> Option<f64> {
    let denom = 1.0 - r0;
    if denom == 0.0 {
        return None;
    }
    let p_plus = (p_minus_hist + zc * u_body) / denom;
    let p_bore = p_plus + (p_minus_hist + r0 * p_plus);
    let dp = p_m - p_bore;
    (p_plus.is_finite() && dp.is_finite() && dp >= reed.closing_pressure_pa).then_some(p_plus)
}

#[allow(clippy::too_many_arguments)] // one coherent junction record
pub(crate) fn solve_reed_wave_strict(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    guess: f64,
    u_body: f64,
) -> Result<f64, AcousticRealizeError> {
    solve_reed_wave_with_residual(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body,
        |outgoing| Ok(reed_flow_mismatch(reed, rho, zc, r0, p_minus_hist, p_m, outgoing, u_body)))
}

/// Solve one beating-reed characteristic wave junction in the selected
/// [`ReedSolverMode`] (`Strict` bisection or declared fast `FastNewton`).
///
/// # Errors
/// Invalid parameters or unbracketed/non-finite junction state.
#[allow(clippy::too_many_arguments)]
pub fn solve_reed_wave_mode(
    mode: ReedSolverMode,
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    guess: f64,
    u_body: f64,
    stats: &mut FastSolveStats,
) -> Result<f64, AcousticRealizeError> {
    match mode {
        ReedSolverMode::Strict => {
            solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body)
        }
        ReedSolverMode::FastNewton => {
            solve_reed_wave_fast(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body, stats)
        }
    }
}

/// The same strict characteristic junction with the shared material slit law.
/// The actual gap is pressure-dependent on this quasistatic branch; it is not
/// frozen at the preceding sample or replaced by the reed's rest opening.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_reed_wave_viscous(
    reed: BeatingReed, rho: f64, zc: f64, r0: f64, p_minus_hist: f64,
    p_m: f64, guess: f64, u_body: f64,
    slit: crate::bernoulli_aperture::viscous::ViscousSlit,
) -> Result<f64, AcousticRealizeError> {
    solve_reed_wave_with_residual(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body,
        |outgoing| reed_viscous_flow_mismatch(reed, rho, zc, r0, p_minus_hist,
            p_m, outgoing, u_body, slit))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reed_viscous_flow_mismatch(
    reed: BeatingReed, rho: f64, zc: f64, r0: f64, p_minus_hist: f64,
    p_m: f64, p_plus: f64, u_body: f64,
    slit: crate::bernoulli_aperture::viscous::ViscousSlit,
) -> Result<f64, AcousticRealizeError> {
    let p_minus = p_minus_hist + r0 * p_plus;
    let dp = p_m - (p_plus + p_minus);
    let flow = slit.evaluate(reed.width_m, aperture_of(reed).opening_m(dp), rho, dp)?;
    Ok(flow.flow_m3_s + u_body - (p_plus - p_minus) / zc)
}

// Keep bracket selection, closure and binary64 refinement in one owner for
// both constitutive laws. The legacy closure keeps its original arithmetic.
#[allow(clippy::too_many_arguments)]
fn solve_reed_wave_with_residual(
    reed: BeatingReed, rho: f64, zc: f64, r0: f64, p_minus_hist: f64,
    p_m: f64, guess: f64, u_body: f64,
    residual: impl Fn(f64) -> Result<f64, AcousticRealizeError>,
) -> Result<f64, AcousticRealizeError> {
    if ![rho, zc, r0, p_minus_hist, p_m, guess, u_body]
        .iter()
        .all(|v| v.is_finite())
        || rho <= 0.0
        || zc <= 0.0
    {
        return Err(AcousticRealizeError::Reed {
            what: "reed junction requires finite inputs and positive density and impedance",
        });
    }
    if let Some(closed_plus) = closed_reed_wave(reed, zc, r0, p_minus_hist, p_m, u_body) {
        return Ok(closed_plus);
    }
    let mut span = (2.0 * reed.closing_pressure_pa)
        .max(2.0 * p_m.abs())
        .max(1.0);
    let mut lo = guess - span;
    let mut hi = guess + span;
    let mut f_lo = residual(lo)?;
    let mut f_hi = residual(hi)?;
    // Preserve the local bracket when it succeeds; otherwise expand a
    // symmetric bracket. Compare signs without multiplying small residuals.
    for _ in 0..32 {
        if !f_lo.is_finite() || !f_hi.is_finite() {
            return Err(AcousticRealizeError::Reed {
                what: "reed bracket flow left the finite set",
            });
        }
        if f_lo == 0.0 {
            return Ok(lo);
        }
        if f_hi == 0.0 {
            return Ok(hi);
        }
        if f_lo.is_sign_positive() != f_hi.is_sign_positive() {
            break;
        }
        lo = -span;
        hi = span;
        span *= 2.0;
        f_lo = residual(lo)?;
        f_hi = residual(hi)?;
    }
    if !f_lo.is_finite()
        || !f_hi.is_finite()
        || (f_lo != 0.0 && f_hi != 0.0 && f_lo.is_sign_positive() == f_hi.is_sign_positive())
    {
        return Err(AcousticRealizeError::Reed {
            what: "reed root could not be bracketed within 32 expansions",
        });
    }
    // No flow tolerance scaled by pressure: finish at an exact residual
    // zero or adjacent representable pressure endpoints. Multiple roots
    // remain possible; this is deterministic selection, not a uniqueness claim.
    for _ in 0..STRICT_MAX_BISECTIONS {
        let mid = f64::midpoint(lo, hi);
        if mid == lo || mid == hi || f_lo == 0.0 || f_hi == 0.0 {
            return Ok(if f_lo.abs() <= f_hi.abs() { lo } else { hi });
        }
        let f_mid = residual(mid)?;
        if !f_mid.is_finite() {
            return Err(AcousticRealizeError::Reed {
                what: "reed bisection flow left the finite set",
            });
        }
        if f_mid == 0.0 {
            return Ok(mid);
        }
        if f_lo.is_sign_positive() != f_mid.is_sign_positive() {
            hi = mid;
            f_hi = f_mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
    }
    Err(AcousticRealizeError::Reed {
        what: "reed pressure bracket did not converge within the binary64 refinement budget",
    })
}

/// Default deterministic bisection path with a shared closed-flow solve.
/// All callers that
/// do not explicitly opt into [`ReedSolverMode::FastNewton`] land here.
#[allow(clippy::too_many_arguments)] // one coherent junction record
#[allow(clippy::unnecessary_wraps)] // uniform Result surface across the reed solvers
pub(crate) fn solve_reed_wave(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    guess: f64,
    u_body: f64,
) -> Result<f64, AcousticRealizeError> {
    solve_reed_wave_strict(reed, rho, zc, r0, p_minus_hist, p_m, guess, u_body)
}

#[allow(clippy::too_many_arguments)] // one coherent junction record
pub(crate) fn reed_flow_mismatch(
    reed: BeatingReed,
    rho: f64,
    zc: f64,
    r0: f64,
    p_minus_hist: f64,
    p_m: f64,
    p_plus: f64,
    u_body: f64,
) -> f64 {
    let p_minus = p_minus_hist + r0 * p_plus;
    let p_bore = p_plus + p_minus;
    let dp = p_m - p_bore;
    let flow = aperture_of(reed).volume_flow(dp, rho);
    let u_wave = (p_plus - p_minus) / zc;
    flow + u_body - u_wave
}

#[cfg(test)]
mod fast_mode_tests {
    use super::*;

    use fs_material::gas::{GasSpec, GasState};
    use fs_scenario::BeatingReed;

    /// The contact-free massive reed step WITHOUT the closure stop: the free implicit midpoint scheme whose identities the
    /// tests below assert (junction at the midpoint opening, midpoint swept-face velocity, linear energy balance). With the
    /// stop on, a step that would end below zero opening ends shut with end velocity 0 and no longer satisfies those
    /// identities by construction; `contact::tests` covers the stop.
    #[allow(clippy::too_many_arguments)]
    fn step_without_stop(
        reed: BeatingReed, rho: f64, zc: f64, p_minus: f64, p_m: f64, y: f64, v: f64, dt: f64, u_body: f64,
    ) -> (f64, f64, f64) {
        let next = contact::step_with_contact_response_and_stop(
            reed, rho, zc, p_minus, p_m, y, v, dt, u_body,
            |opening| Ok(opening.max(0.0)), None, contact::OpeningPropagator::Midpoint,
            |opening, moving| solve_moving_aperture_wave(
                reed.width_m, opening, rho, zc, p_minus, p_m, moving),
            |_after, _velocity| Ok(fs_dcontact::AffineContactResponse {
                elastic_force: 0.0, force: 0.0, dissipated_power: 0.0,
            }),
            false,
        ).unwrap();
        (next.outgoing, next.opening, next.velocity)
    }

    const BORE_RADIUS_M: f64 = 0.0022;

    fn air20_at(pressure_pa: f64) -> GasState {
        GasState::try_new(&GasSpec::dry_air_ussa1976(), 293.15, pressure_pa).expect("air")
    }

    fn air20() -> GasState {
        air20_at(101_325.0)
    }

    fn reed() -> BeatingReed {
        BeatingReed {
            rest_opening_m: 4.0e-4,
            width_m: 0.013,
            closing_pressure_pa: 6_000.0,
            blowing_pressure_pa: 2_800.0,
            attack_s: 0.008,
            mass_kg: 0.0,
            stiffness_n_m: 0.0,
            damping_ratio: 0.35,
        }
    }

    fn fixture_impedance(gas: &GasState) -> f64 {
        let area = core::f64::consts::PI * BORE_RADIUS_M * BORE_RADIUS_M;
        gas.characteristic_impedance / area
    }

    // G1: manufacture a physical pressure drop and its algebraic steady flow,
    // then infer the source pressure from the independent wave equations. This
    // exercises the actual pressure-dependent opening, signed flow, closure,
    // and nonzero sub-picopascal flow without the inviscid dead zone.
    #[test]
    fn viscous_characteristic_roots_follow_poiseuille_and_closure_limits() {
        let gas = air20();
        let law = crate::bernoulli_aperture::viscous::ViscousSlit::from_gas(&gas, 0.001).unwrap();
        let source = reed();
        let zc = 1000.0;
        for reflection in [-0.7, 0.0, 0.65] {
            for drop in [-100.0_f64, -1e-13, 0.0, 1e-13, 100.0, 5000.0, 5999.9, 6000.0, 7000.0] {
                let opening = source.rest_opening_m * (1.0 - drop/source.closing_pressure_pa).clamp(0.0, 1.0);
                let flow = if opening == 0.0 { 0.0 } else {
                    let resistance = 12.0 * gas.dynamic_viscosity * 0.001 / opening.powi(2);
                    let speed = 2.0 * drop / (resistance
                        + (resistance*resistance + 2.0*gas.density*drop.abs()).sqrt());
                    source.width_m * opening * speed
                };
                let expected = zc * flow / (1.0 - reflection);
                let mouth = drop + (1.0 + reflection) * expected;
                let actual = solve_reed_wave_viscous(source, gas.density, zc,
                    reflection, 0.0, mouth, 0.0, 0.0, law).unwrap();
                assert!((actual-expected).abs() <= 2e-8*expected.abs().max(f64::MIN_POSITIVE),
                    "drop={drop} reflection={reflection}: {actual} != {expected}");
                if drop != 0.0 && opening > 0.0 { assert!(actual != 0.0); }
                if drop.abs() <= 1e-13 && drop != 0.0 {
                    let poiseuille = source.width_m * opening.powi(3) * drop
                        / (12.0 * gas.dynamic_viscosity * 0.001);
                    assert!((flow / poiseuille - 1.0).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn g1_closed_reed_conserves_body_flow_with_reflected_waves() {
        let gas = air20();
        let zc = fixture_impedance(&gas);
        for reflection in [-0.8, 0.0, 0.8] {
            for incoming in [-70.0, 70.0] {
                for body in [-2e-6, 0.0, 2e-6] {
                    let mut stats = FastSolveStats::default();
                    let strict = solve_reed_wave_strict(
                        reed(),
                        gas.density,
                        zc,
                        reflection,
                        incoming,
                        12000.0,
                        0.0,
                        body,
                    )
                    .unwrap();
                    let fast = solve_reed_wave_fast(
                        reed(),
                        gas.density,
                        zc,
                        reflection,
                        incoming,
                        12000.0,
                        0.0,
                        body,
                        &mut stats,
                    )
                    .unwrap();
                    assert_eq!(strict.to_bits(), fast.to_bits());
                    let returned = incoming + reflection * strict;
                    assert!(12000.0 - strict - returned >= reed().closing_pressure_pa);
                    assert!(((strict - returned) / zc - body).abs() < 1e-19);
                    assert_eq!(stats, FastSolveStats::default());
                }
            }
        }
    }

    #[test]
    fn g1_body_flow_can_reopen_a_quasistatic_reed() {
        let gas = air20();
        let zc = fixture_impedance(&gas);
        // At 8 kPa and zero body flow the slit closes. With no incoming wave,
        // body flow producing an 8 kPa outgoing wave equalizes the pressures:
        // the opening is H, jet flow is zero, and all flow is body-supplied.
        let body = 8000.0 / zc;
        assert_eq!(
            reed_flow_mismatch(reed(), gas.density, zc, 0.0, 0.0, 8000.0, 8000.0, body),
            0.0,
            "the analytic equal-pressure state must conserve flow"
        );
        assert!(closed_reed_wave(reed(), zc, 0.0, 0.0, 8000.0, 0.0).is_some());
        assert!(closed_reed_wave(reed(), zc, 0.0, 0.0, 8000.0, body).is_none());
        let strict =
            solve_reed_wave_strict(reed(), gas.density, zc, 0.0, 0.0, 8000.0, 8000.0, body)
                .unwrap();
        let fast = solve_reed_wave_fast(
            reed(),
            gas.density,
            zc,
            0.0,
            0.0,
            8000.0,
            8000.0,
            body,
            &mut FastSolveStats::default(),
        )
        .unwrap();
        assert_eq!(strict, 8000.0, "Zc={zc}, body={body}, rho={}", gas.density);
        assert_eq!(fast, strict);
    }

    #[test]
    fn closed_reed_shortcut_does_not_accept_singular_or_nonfinite_pressure() {
        for (reflection, incoming, mouth) in [
            (1.0, 0.0, 12000.0),
            (1.0, 70.0, 12000.0),
            (0.0, f64::NEG_INFINITY, 12000.0),
            (0.0, 0.0, f64::INFINITY),
        ] {
            assert!(closed_reed_wave(reed(), 1e7, reflection, incoming, mouth, 0.0).is_none());
        }
    }

    #[test]
    fn g1_reed_declared_damping_controls_actual_velocity_decay() {
        let gas = air20();
        for damping_ratio in [0.0, 0.1, 0.7] {
            let reed = BeatingReed {
                mass_kg: 1e-5,
                stiffness_n_m: 500.0,
                damping_ratio,
                ..reed()
            };
            let dt = 1e-6;
            let velocity = 0.1;
            let damping = 2.0 * damping_ratio * (500.0_f64 * 1e-5).sqrt();
            let midpoint_mass =
                reed.mass_kg + 0.5 * dt * damping + 0.25 * dt * dt * reed.stiffness_n_m;
            let free_mid_velocity = reed.mass_kg * velocity / midpoint_mass;
            let (_, _, next_velocity) = step_massive_reed(
                reed,
                gas.density,
                fixture_impedance(&gas),
                0.0,
                0.0,
                reed.rest_opening_m,
                velocity,
                dt,
                // Cancel swept-face flow to isolate structural damping.
                reed_pressure_face(reed) * free_mid_velocity,
                None,
                ReedSolverMode::Strict,
                &mut FastSolveStats::default(),
            )
            .unwrap();
            // Midpoint spring motion stores energy even when damping is zero.
            let expected = 2.0 * free_mid_velocity - velocity;
            assert!((next_velocity - expected).abs() < 1e-14);
            assert!(next_velocity < velocity && next_velocity > 0.0);
        }
    }

    #[test]
    fn g1_massive_reed_junction_uses_actual_opening_and_face_flow() {
        let gas = air20();
        let reed = BeatingReed {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            ..reed()
        };
        let zc = fixture_impedance(&gas);
        let face = reed_pressure_face(reed);
        let mut closed_cells = 0;
        for opening in [0.0, 0.25 * reed.rest_opening_m, reed.rest_opening_m] {
            for velocity in [-0.1, 0.0, 0.1] {
                for mouth in [-3000.0, 0.0, 12000.0] {
                    let incoming = 70.0;
                    let body_flow = 2e-7;
                    let (outgoing, next_opening, next_velocity) = step_without_stop(
                        reed, gas.density, zc, incoming, mouth, opening, velocity, 1e-6, body_flow,
                    );
                    let dp = mouth - (outgoing + incoming);
                    // Independent signed Bernoulli reference, not the solver helper.
                    // The step solves the junction at the clamped MIDPOINT opening of its
                    // implicit midpoint motion (contact::step_with_contact_response), the
                    // opening the swept-face flow is conjugate to, not at the starting one.
                    // This test predates that change (da2da0935, 938435817) and used `opening`.
                    let jet_at = |height: f64| {
                        reed.width_m * height * (2.0 * dp.abs() / gas.density).sqrt() * dp.signum()
                    };
                    let flow_opening = f64::midpoint(opening, next_opening).max(0.0);
                    let jet = jet_at(flow_opening);
                    let wave = (outgoing - incoming) / zc;
                    let midpoint_velocity = 0.5 * (velocity + next_velocity);
                    assert!((wave - jet + face * midpoint_velocity - body_flow).abs() < 1e-16);
                    if opening == 0.0 && velocity == 0.0 && mouth == -3000.0 {
                        // Negative: the starting-opening reference is the one this test used to
                        // carry. On the first cell where the slit opens within the step it
                        // misses the identity by about 7e-9, seven orders over the bound above,
                        // so the identity can tell the midpoint opening from the starting one.
                        assert!(flow_opening > 0.0);
                        let at_start = wave - jet_at(opening) + face * midpoint_velocity - body_flow;
                        assert!(at_start.abs() > 1e-12, "starting opening missed by {at_start}");
                    }
                    // Midpoint pressure/face work cancels; jet loss is nonnegative.
                    let pressure_force = -face * dp;
                    let loss = dp * (wave - body_flow) - pressure_force * midpoint_velocity;
                    assert!((loss - dp * jet).abs() < 1e-12);
                    assert!(dp * jet >= 0.0);
                    if flow_opening == 0.0 {
                        closed_cells += 1;
                        let expected = incoming + zc * (-face * midpoint_velocity + body_flow);
                        assert!((outgoing - expected).abs() < 1e-12 * (1.0 + outgoing.abs()));
                    }
                }
            }
        }
        // The closed-slit branch must really run: it is keyed on the midpoint opening.
        assert!(closed_cells > 0);
    }

    #[test]
    fn g1_massive_reed_midpoint_closes_linear_energy_with_bore_work() {
        let gas = air20();
        let zc = fixture_impedance(&gas);
        for damping_ratio in [0.0, 0.35] {
            let reed = BeatingReed {
                mass_kg: 1e-5,
                stiffness_n_m: 500.0,
                damping_ratio,
                ..reed()
            };
            let damping = 2.0 * damping_ratio * (reed.stiffness_n_m * reed.mass_kg).sqrt();
            let energy = |y: f64, v: f64| {
                0.5 * reed.mass_kg * v * v
                    + 0.5 * reed.stiffness_n_m * (y - reed.rest_opening_m).powi(2)
            };
            for dt in [1e-6, 2e-5, 2e-4] {
                for y in [0.0, 0.5 * reed.rest_opening_m, 1.2 * reed.rest_opening_m] {
                    for v in [-0.2, 0.1] {
                        for mouth in [-500.0, 0.0, 500.0] {
                            let incoming = 75.0;
                            let body = 2e-7;
                            let (outgoing, y1, v1) = step_without_stop(
                                reed, gas.density, zc, incoming, mouth, y, v, dt, body,
                            );
                            let vm = 0.5 * (v + v1);
                            let dp = mouth - outgoing - incoming;
                            // Jet loss at the clamped MIDPOINT opening the step solves at
                            // (da2da0935, 938435817); this test used the starting opening `y`.
                            let jet_at = |height: f64| {
                                reed.width_m
                                    * height
                                    * (2.0 * dp.abs() / gas.density).sqrt()
                                    * dp.signum()
                            };
                            let jet = jet_at(f64::midpoint(y, y1).max(0.0));
                            let flow = (outgoing - incoming) / zc;
                            let supply = dt * dp * (flow - body);
                            let loss = dt * (dp * jet + damping * vm * vm);
                            let change = energy(y1, v1) - energy(y, v);
                            assert!(loss >= 0.0);
                            assert!(
                                (change + loss - supply).abs() < 2e-17,
                                "linear energy defect {} at dt={dt}",
                                change + loss - supply
                            );
                            if damping_ratio == 0.0
                                && dt == 1e-6
                                && y == 0.0
                                && v == 0.1
                                && mouth == -500.0
                            {
                                // Negative: the starting-opening loss was this test's reference.
                                // On the first cell where the slit opens within the step it
                                // misses the energy identity by about 1.2e-11, almost six orders
                                // over the bound above.
                                let at_start =
                                    change + dt * (dp * jet_at(y) + damping * vm * vm) - supply;
                                assert!(
                                    at_start.abs() > 1e-13,
                                    "starting opening missed by {at_start}"
                                );
                            }
                            assert!((y1 - y - dt * vm).abs() < 1e-18);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn g1_massive_reed_midpoint_retains_generic_lay_force() {
        let gas = air20();
        let reed = BeatingReed {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            ..reed()
        };
        let lay = crate::unilateral_contact::slit_lay(1e8, 2.0)
            .unwrap()
            .with_internal_loss(5.0)
            .unwrap();
        let y = -1e-4;
        let dt = 1e-6;
        let (_, damping) = reed_structural(reed);
        for v in [-0.2, 0.1, 0.3] {
            let (pressure, y1, v1) = step_massive_reed(
                reed,
                gas.density,
                fixture_impedance(&gas),
                0.0,
                0.0,
                y,
                v,
                dt,
                0.0,
                Some(&lay),
                ReedSolverMode::Strict,
                &mut FastSolveStats::default(),
            )
            .unwrap();
            // The accepted step uses the finite-step contact potential, not
            // the force frozen at y. Loss remains evaluated at midpoint velocity.
            let vm = 0.5 * (v + v1);
            let (elastic, contact_damping) =
                crate::unilateral_contact::slit_contact_discrete_coefficients(&lay, y, y1).unwrap();
            let expected = (elastic - contact_damping * vm).max(0.0);
            let reconstructed = reed.mass_kg * (v1 - v) / dt
                + reed.stiffness_n_m * (0.5 * (y + y1) - reed.rest_opening_m)
                + damping * 0.5 * (v + v1)
                - reed_pressure_face(reed) * pressure;
            assert!((reconstructed - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn g1_reed_contact_loss_removes_energy_during_velocity_reversal() {
        let gas = air20();
        let reed = BeatingReed {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            ..reed()
        };
        let lay = crate::unilateral_contact::slit_lay(1e8, 2.0)
            .unwrap()
            .with_internal_loss(5.0)
            .unwrap();
        let (y, v) = (-1e-4, -0.2);
        let old_loss = lay.dissipative_modal_forces(1, &[y, v], &[v]).unwrap()[0];
        for dt in [1e-4, 5e-4] {
            let (pressure, y1, v1) = step_massive_reed(
                reed,
                gas.density,
                fixture_impedance(&gas),
                0.0,
                0.0,
                y,
                v,
                dt,
                0.0,
                Some(&lay),
                ReedSolverMode::Strict,
                &mut FastSolveStats::default(),
            )
            .unwrap();
            let vm = 0.5 * (v + v1);
            assert!(vm > 0.0, "fixture must reverse direction within the step");
            let (elastic, contact_damping) =
                crate::unilateral_contact::slit_contact_discrete_coefficients(&lay, y, y1).unwrap();
            let loss = (elastic - contact_damping * vm).max(0.0) - elastic;
            assert!(
                old_loss * vm > 0.0,
                "old-velocity loss is an energy source here"
            );
            assert!(loss * vm < 0.0, "midpoint loss must remove energy");
            assert!(elastic + loss >= 0.0, "contact must not attract");
            let (_, damping) = reed_structural(reed);
            let force = reed.mass_kg * (v1 - v) / dt
                + reed.stiffness_n_m * (0.5 * (y + y1) - reed.rest_opening_m)
                + damping * vm
                - reed_pressure_face(reed) * pressure;
            assert!(
                (force - elastic - loss).abs() < 1e-10,
                "the actual step must use the dissipative force"
            );
        }
    }

    #[test]
    fn g1_massive_reed_isolated_midpoint_conserves_energy_and_refines_phase() {
        let gas = air20();
        let reed = BeatingReed {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            damping_ratio: 0.0,
            ..reed()
        };
        let amplitude = 1e-5;
        let omega = (reed.stiffness_n_m / reed.mass_kg).sqrt();
        let duration = 1.0 / omega;
        let mut errors = Vec::new();
        for steps in [8, 16, 32] {
            let dt = duration / f64::from(steps);
            let (mut y, mut v) = (reed.rest_opening_m + amplitude, 0.0);
            for _ in 0..steps {
                // Independent zero-pressure midpoint velocity supplies the
                // counterflow that isolates the mechanical oscillator.
                let vm = (reed.mass_kg * v
                    - 0.5 * dt * reed.stiffness_n_m * (y - reed.rest_opening_m))
                    / (reed.mass_kg + 0.25 * dt * dt * reed.stiffness_n_m);
                let (p, y1, v1) = step_massive_reed(
                    reed,
                    gas.density,
                    fixture_impedance(&gas),
                    0.0,
                    0.0,
                    y,
                    v,
                    dt,
                    reed_pressure_face(reed) * vm,
                    None,
                    ReedSolverMode::Strict,
                    &mut FastSolveStats::default(),
                )
                .unwrap();
                assert!(p.abs() < 1e-10);
                (y, v) = (y1, v1);
                let normalized_energy = ((y - reed.rest_opening_m) / amplitude).powi(2)
                    + (v / (omega * amplitude)).powi(2);
                assert!((normalized_energy - 1.0).abs() < 1e-12);
            }
            let error = (((y - reed.rest_opening_m) / amplitude - 1.0_f64.cos()).powi(2)
                + (v / (omega * amplitude) + 1.0_f64.sin()).powi(2))
            .sqrt();
            errors.push(error);
        }
        for pair in errors.windows(2) {
            assert!(pair[0] / pair[1] > 3.9 && pair[0] / pair[1] < 4.1);
        }
    }

    #[test]
    fn g3_massive_reed_mass_changes_dynamic_bore_pressure_at_fixed_compliance() {
        let gas = air20();
        let base = BeatingReed {
            mass_kg: 1e-5,
            stiffness_n_m: 500.0,
            ..reed()
        };
        let omega = (base.stiffness_n_m / base.mass_kg).sqrt();
        // A 10 mm radius load avoids the almost pressure-clamped limit of
        // the narrow default fixture, which hides small-signal reed motion.
        let zc = gas.characteristic_impedance / (core::f64::consts::PI * 0.01_f64.powi(2));
        let dt = 1e-6;
        let mut traces = Vec::new();
        for mass in [base.mass_kg, 4.0 * base.mass_kg] {
            let reed = BeatingReed {
                mass_kg: mass,
                ..base
            };
            assert_eq!(reed_pressure_face(reed), reed_pressure_face(base));
            let (mut y, mut v) = (reed.rest_opening_m, 0.0);
            let mut trace = Vec::new();
            for sample in 0..20_000 {
                // A matched characteristic load isolates the exciter response.
                let mouth = 500.0 * (omega * f64::from(sample) * dt).sin();
                let (pressure, next_y, next_v) = step_massive_reed(
                    reed,
                    gas.density,
                    zc,
                    0.0,
                    mouth,
                    y,
                    v,
                    dt,
                    0.0,
                    None,
                    ReedSolverMode::Strict,
                    &mut FastSolveStats::default(),
                )
                .unwrap();
                (y, v) = (next_y, next_v);
                assert!(y > 0.0, "driven fixture must avoid lay contact");
                if sample >= 10_000 {
                    trace.push(pressure);
                }
            }
            traces.push(trace);
        }
        let difference: f64 = traces[0]
            .iter()
            .zip(&traces[1])
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let reference: f64 = traces[0].iter().map(|a| a * a).sum();
        assert!(
            difference > 1e-4 * reference,
            "mass must change bore pressure, not just an unobserved displacement: relative squared difference {}",
            difference / reference
        );
    }

    #[test]
    fn g1_massive_reed_pressure_force_matches_declared_closing_pressure() {
        let gas = air20();
        for stiffness in [100.0, 800.0] {
            for closing in [3_000.0, 9_000.0] {
                let reed = BeatingReed {
                    mass_kg: 1e-5,
                    stiffness_n_m: stiffness,
                    closing_pressure_pa: closing,
                    ..reed()
                };
                let face = reed_pressure_face(reed);
                assert!((closing * face - stiffness * reed.rest_opening_m).abs() < 1e-15);
                let dt = 1e-6;
                let mouth = 0.5 * closing;
                let (p_plus, _, velocity) = step_massive_reed(
                    reed,
                    gas.density,
                    fixture_impedance(&gas),
                    0.0,
                    mouth,
                    reed.rest_opening_m,
                    0.0,
                    dt,
                    0.0,
                    None,
                    ReedSolverMode::Strict,
                    &mut FastSolveStats::default(),
                )
                .unwrap();
                // Midpoint spring and damping forces act during the step,
                // although both vanish at the initial rest state.
                let (_, damping) = reed_structural(reed);
                let expected = -stiffness * reed.rest_opening_m * ((mouth - p_plus) / closing) * dt
                    / (reed.mass_kg + 0.5 * dt * damping + 0.25 * dt * dt * stiffness);
                assert!((velocity - expected).abs() < 1e-13);
            }
        }
        let legacy = reed();
        let (stiffness, _) = reed_structural(legacy);
        assert_eq!(reed_pressure_face(legacy), legacy.width_m * 0.025);
        assert!(
            (stiffness * legacy.rest_opening_m
                - legacy.closing_pressure_pa * reed_pressure_face(legacy))
            .abs()
                < 1e-15
        );
    }

    #[test]
    fn fixture_impedance_is_derived_from_declared_gas_state() {
        let sea_level = air20();
        let reduced_pressure = air20_at(90_000.0);
        let area = core::f64::consts::PI * BORE_RADIUS_M * BORE_RADIUS_M;
        for gas in [sea_level, reduced_pressure] {
            assert_eq!(
                fixture_impedance(&gas).to_bits(),
                (gas.characteristic_impedance / area).to_bits()
            );
        }
        assert_ne!(
            fixture_impedance(&sea_level).to_bits(),
            fixture_impedance(&reduced_pressure).to_bits(),
            "fixture impedance must retain the declared pressure dependence"
        );
    }

    #[test]
    fn jacobian_matches_central_finite_difference_in_smooth_regions() {
        let reed = reed();
        let gas = air20();
        let rho = gas.density;
        let zc = fixture_impedance(&gas);
        // Interior points: away from the dp ≈ 0 kink, both clamp ends,
        // and the flow dead zone.
        let cases = [
            (0.0_f64, 500.0_f64, 1_000.0_f64),
            (0.0, -300.0, 2_000.0),
            (-0.4, 150.0, 3_000.0),
            (0.9, -80.0, -500.0),
        ];
        for &(r0, h, pm) in &cases {
            for &p in &[-400.0, -50.0, 0.0, 250.0, 900.0] {
                let j = reed_flow_jacobian(reed, rho, zc, r0, h, pm, p)
                    .unwrap_or_else(|| panic!("corner refused at r0={r0} h={h} pm={pm} p={p}"));
                let eps = 1.0e-3 * (1.0 + p.abs());
                let f_hi = reed_flow_mismatch(reed, rho, zc, r0, h, pm, p + eps, 0.0);
                let f_lo = reed_flow_mismatch(reed, rho, zc, r0, h, pm, p - eps, 0.0);
                let fd = (f_hi - f_lo) / (2.0 * eps);
                let rel = ((j - fd) / fd.abs().max(1.0e-30)).abs();
                assert!(
                    rel < 1.0e-5,
                    "J mismatch at r0={r0} h={h} pm={pm} p={p}: analytic {j} vs FD {fd}"
                );
            }
        }
    }

    #[test]
    fn corner_regions_are_refused_not_guessed() {
        let reed = reed();
        let gas = air20();
        let rho = gas.density;
        let zc = fixture_impedance(&gas);
        // Drive dp → 0: with r0 = 0, dp = pm − p − h, so the
        // equal-pressure point is p = pm − h; the sqrt-kink guard must
        // refuse its neighborhood.
        let p_equal = reed.blowing_pressure_pa - 100.0; // h := 100
        for p in [p_equal - 1.0e-9, p_equal, p_equal + 1.0e-9] {
            assert!(
                reed_flow_jacobian(reed, rho, zc, 0.0, 100.0, reed.blowing_pressure_pa, p)
                    .is_none(),
                "kink neighborhood must refuse at p={p}"
            );
        }
    }

    #[test]
    fn g1_strict_reed_balances_flow_across_loading_and_reflection() {
        let reed = reed();
        let gas = air20();
        let zc = fixture_impedance(&gas);
        for reflection in [-0.4, 0.0, 0.8] {
            for incoming in [-200.0, 120.0, 1e6] {
                for mouth in [-500.0, 200.0, 2800.0, 6000.0, 8000.0] {
                    for body in [-2e-6, 0.0, 2e-6] {
                        let outgoing = solve_reed_wave_strict(
                            reed,
                            gas.density,
                            zc,
                            reflection,
                            incoming,
                            mouth,
                            0.0,
                            body,
                        )
                        .unwrap();
                        let returned = incoming + reflection * outgoing;
                        let dp = mouth - outgoing - returned;
                        // Independent constitutive evaluation in SI units.
                        let opening = reed.rest_opening_m
                            * (1.0 - dp / reed.closing_pressure_pa).clamp(0.0, 1.0);
                        let jet = reed.width_m
                            * opening
                            * dp.signum()
                            * (2.0 * dp.abs() / gas.density).sqrt();
                        let wave = (outgoing - returned) / zc;
                        let scale = jet.abs() + wave.abs() + body.abs();
                        // Even zero net flow subtracts two nonzero pressure
                        // waves. Include their floating-point cancellation error.
                        let roundoff = 32.0 * f64::EPSILON * (outgoing.abs() + returned.abs()) / zc;
                        assert!(
                            (jet + body - wave).abs() <= 1e-10 * scale + roundoff,
                            "flow defect {} m^3/s, scale={scale}, r={reflection}, incoming={incoming}, mouth={mouth}",
                            jet + body - wave
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn strict_reed_resolves_small_pressure_roots() {
        // Within the declared Bernoulli dead zone, zero body flow and
        // reflection leave the exact linear root p_plus = p_minus.
        // Its floating-point resolution is unrelated to the closing pressure
        // used to initialize the bracket.
        for incoming in [-1e-100, -1e-20, 1e-20, 1e-100] {
            let outgoing = solve_reed_wave_strict(reed(), 1.2, 1.0, 0.0, incoming, 0.0, 5.0, 0.0)
                .expect("small nonzero root must resolve");
            assert_eq!(outgoing.to_bits(), incoming.to_bits());
        }
    }

    #[test]
    fn strict_reed_refuses_unbracketed_and_nonfinite_junctions() {
        let gas = air20();
        let zc = fixture_impedance(&gas);
        // r0=1 and zero history fix the characteristic flow at zero.
        // More body flow than the aperture can carry leaves no root.
        for (reflection, body) in [(1.0, -1.0), (0.0, f64::NAN)] {
            assert!(solve_reed_wave_strict(
                reed(), gas.density, zc, reflection, 0.0, 2800.0, 0.0, body,
            )
            .is_err());
        }
    }

    #[test]
    fn fast_newton_matches_resolved_strict_roots_and_conserves_flow() {
        let reed = reed();
        let gas = air20();
        let rho = gas.density;
        let zc = fixture_impedance(&gas);
        let mut stats = FastSolveStats::default();
        // The flow scale is a volume flow, not a mouth pressure.
        let flow_scale =
            reed.width_m * reed.rest_opening_m * (2.0 * reed.closing_pressure_pa / rho).sqrt();
        let mut max_dev = 0.0_f64;
        for k in 0..64 {
            let pm = 200.0 + 120.0 * f64::from(k);
            let h = 40.0 * f64::from(k % 7) - 120.0;
            let guess = 0.25 * pm + 30.0 * f64::from(k % 5) + 7.0;
            let strict = solve_reed_wave_strict(reed, rho, zc, 0.0, h, pm, guess, 0.0)
                .expect("strict solves");
            let fast = solve_reed_wave_fast(reed, rho, zc, 0.0, h, pm, guess, 0.0, &mut stats)
                .expect("fast solves");
            let dev = (fast - strict).abs();
            for pressure in [strict, fast] {
                let residual = reed_flow_mismatch(reed, rho, zc, 0.0, h, pm, pressure, 0.0);
                assert!(
                    residual.abs() <= 1e-10 * flow_scale,
                    "flow defect {residual:e} m^3/s at k={k}"
                );
            }
            let allowed = 1e-8 * (1.0 + strict.abs());
            max_dev = max_dev.max(dev);
            assert!(
                dev <= allowed,
                "root deviation {dev:e} Pa exceeds {allowed:e} Pa at k={k}"
            );
        }
        println!("receipt: aperture-newton battery max|p_fast-p_strict| = {max_dev:e} Pa");
        // MEASURED (this battery, damped-Newton solver): ~43% of
        // cold-seeded samples defer to bisection - a flat residual
        // (|J|~1e-7) makes far-off guesses genuinely hard, and the
        // deferred samples return byte-identical strict output, so
        // the cost is performance-only. The production-shaped
        // fallback receipt lives in tests/reed_newton_fusion.rs
        // (warm-seeded render loop). Bound set from that measurement,
        // not from optimism.
        assert!(
            stats.fallback_rate() <= 0.5,
            "unexpected fallback rate on smooth battery: {stats:?}"
        );
    }

    #[test]
    fn cornered_guess_hands_to_strict_and_still_matches() {
        let reed = reed();
        let gas = air20();
        let rho = gas.density;
        let zc = fixture_impedance(&gas);
        let mut stats = FastSolveStats::default();
        // A guess landing EXACTLY on the kink (dp = 0) must hand the
        // sample to the strict path and return the strict root.
        let pm = 2_800.0;
        let h = 100.0;
        let corner_guess = pm - h; // dp := pm − 2·guess − 0·… = 0 here
        let strict = solve_reed_wave_strict(reed, rho, zc, 0.0, h, pm, corner_guess, 0.0)
            .expect("strict solves");
        let fast = solve_reed_wave_fast(reed, rho, zc, 0.0, h, pm, corner_guess, 0.0, &mut stats)
            .expect("cornered fast defers to strict");
        assert_eq!(stats.fallback_samples, 1);
        assert_eq!(stats.newton_samples, 0);
        assert_eq!(fast.to_bits(), strict.to_bits()); // byte-identical handoff, never weakened
    }
}
