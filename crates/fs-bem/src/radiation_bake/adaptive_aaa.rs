//! Adaptive greedy AAA barycentric rational frequency-sweep driver for
//! exterior Helmholtz radiation-load bakes.
//!
//! Instead of solving the BEM system independently at every frequency of a
//! dense uniform grid, this driver:
//! 1. Validates mesh resolution across the entire requested band upfront via
//!    [`GeometryPolicy`] (refusing `TooCoarse` before doing any work — never
//!    extrapolating past mesh resolution).
//! 2. Solves real Helmholtz BEM anchors at endpoints, interior seeds, and any
//!    caller-supplied modal hint indices.
//! 3. Fits a conjugate-symmetric barycentric AAA rational interpolant
//!    (Nakatsukasa, Sète & Trefethen, *SIAM J. Sci. Comput.* 2018) using
//!    `fs_la::factor::svd_jacobi` directly in `fs-bem`'s `e^{-i omega t}`
//!    convention.
//! 4. Adaptively places new direct BEM solves at frequencies with the largest
//!    two-order rational discrepancy or passivity-margin dip (`Re Z` near 0).
//! 5. Runs mandatory held-out midpoint **real BEM verification solves** before
//!    admitting interpolated rows. If `max_direct_solves` is exhausted before
//!    held-out error drops below `rel_tol`, returns a typed refusal rather
//!    than silently publishing an unverified table.
//!
//! Evidence honesty: every output row carries [`AdaptiveRowProvenance`] so
//! directly solved rows (`DirectSolve`) and rational-interpolated rows
//! (`RationalInterpolated`) are never conflated.

use fs_exec::CancelGate;
use fs_la::factor::svd_jacobi;
use fs_math::c64::C64;
use fs_solver::gcro_dr::{GcroDrConfig, RecycledSubspace};

use crate::helmholtz::iterative::{
    IterativeError, IterativeOptions, solve_radiation_iterative_recycled,
};
use crate::helmholtz::{
    Formulation, HelmholtzError, Medium, RadiationSolution, solve_radiation,
};
use crate::panel3d::SpherePanels;
use crate::radiation_policy::GeometryPolicy;

/// Provenance tag distinguishing directly solved BEM frequencies from
/// rational-interpolated rows (zero evidence laundering).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdaptiveRowProvenance {
    /// Produced by an exact Helmholtz BEM solve at this frequency.
    DirectSolve,
    /// Produced by the verified barycentric AAA rational interpolant bounded
    /// by independent held-out BEM checkpoint solves.
    RationalInterpolated {
        /// Worst relative error measured on held-out real BEM checkpoints.
        max_checkpoint_rel_err: f64,
    },
}

/// One frequency row in an [`AdaptiveRadiationLoadBake`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveRadiationLoadRow {
    /// Angular frequency [rad/s].
    pub omega: f64,
    /// Wavenumber `omega / c` [1/m].
    pub k: f64,
    /// `ka` at equivalent mouth radius `sqrt(S / pi)`.
    pub mouth_ka: f64,
    /// Area-averaged specific acoustic impedance `Z_s(omega)` [Pa s/m].
    pub z_specific: C64,
    /// Duct-side acoustic impedance `Z_s / S_mouth` [Pa s/m^3].
    pub z_acoustic: C64,
    /// Formulation selected by [`GeometryPolicy`] at this wavenumber.
    pub formulation: Formulation,
    /// Passivity margin `Re z_specific` [Pa s/m] (`>= 0` for passive rows).
    pub passivity_margin: f64,
    /// Whether this row came from a direct BEM solve or verified AAA interpolation.
    pub provenance: AdaptiveRowProvenance,
}

/// Complete adaptive radiation-load bake with explicit verification receipts.
#[derive(Debug, Clone)]
pub struct AdaptiveRadiationLoadBake {
    /// Caller-supplied immutable source identity.
    pub source_id: String,
    /// Driven mouth area [m^2].
    pub mouth_area_m2: f64,
    /// Total panel count on exterior surface.
    pub panel_count: usize,
    /// Number of driven mouth panels.
    pub driven_count: usize,
    /// Surface fingerprint from direct BEM solves.
    pub surface_fingerprint: u64,
    /// Medium.
    pub medium: Medium,
    /// Frequency rows aligned 1:1 with the caller's strictly increasing `omegas`.
    pub rows: Vec<AdaptiveRadiationLoadRow>,
    /// Total real BEM solves executed (anchors + verification checkpoints).
    pub direct_solves: usize,
    /// Number of rows filled via verified AAA rational interpolation.
    pub interpolated_rows: usize,
    /// Worst relative impedance error observed across held-out real BEM
    /// checkpoints (`0.0` when all rows were directly solved).
    pub max_checkpoint_rel_err: f64,
    /// Number of barycentric AAA support pairs used in the final model.
    pub aaa_support_count: usize,
}

impl AdaptiveRadiationLoadBake {
    /// Smallest passivity margin across all rows [Pa s/m].
    #[must_use]
    pub fn worst_passivity_margin(&self) -> f64 {
        self.rows
            .iter()
            .map(|r| r.passivity_margin)
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether every row satisfies `Re z_specific >= -relative_tolerance * |z_specific|`.
    #[must_use]
    pub fn is_passive(&self, relative_tolerance: f64) -> bool {
        self.rows
            .iter()
            .all(|r| r.passivity_margin >= -relative_tolerance * r.z_specific.abs())
    }
}

/// Controls and hard resource caps for [`bake_radiation_load_adaptive`].
#[derive(Debug, Clone)]
pub struct AdaptiveBakeOptions {
    /// Target relative impedance accuracy on held-out real BEM checkpoints.
    pub rel_tol: f64,
    /// Hard cap on total real BEM solves (including verification checkpoints).
    pub max_direct_solves: usize,
    /// Minimum initial anchor solves before adaptive selection starts (`>= 3`).
    pub initial_anchors: usize,
    /// Number of held-out midpoint BEM solves required to certify convergence (`>= 1`).
    pub checkpoint_count: usize,
    /// Relative passivity tolerance for interpolated rows (`Re Z >= -tol * |Z|`).
    pub passivity_rel_tol: f64,
    /// Optional caller-provided grid indices (e.g. from `fs-modal`) forced into
    /// the initial anchor set so known sharp resonances are never missed.
    pub seed_indices: Vec<usize>,
}

impl Default for AdaptiveBakeOptions {
    fn default() -> Self {
        Self {
            rel_tol: 5.0e-3,
            max_direct_solves: 16,
            initial_anchors: 5,
            checkpoint_count: 2,
            passivity_rel_tol: 1.0e-3,
            seed_indices: Vec::new(),
        }
    }
}

/// Typed refusal surface for adaptive frequency-sweep bakes.
#[derive(Debug, Clone)]
pub enum AdaptiveBakeError {
    /// Underlying Helmholtz BEM or geometry-policy refusal.
    Helmholtz(HelmholtzError),
    /// Matrix-free iterative FMM/GCRO-DR refusal (including cancellation).
    Iterative(IterativeError),
    /// Malformed adaptive options (`rel_tol <= 0`, `max_direct_solves < 3`, etc.).
    InvalidOptions {
        /// Human-readable reason.
        what: &'static str,
    },
    /// `max_direct_solves` expired before held-out real BEM checkpoints cleared
    /// `rel_tol` and passivity checks (refuse loudly; never publish unverified rows).
    VerificationBudgetExhausted {
        /// Direct BEM solves spent.
        direct_solves: usize,
        /// Worst relative error seen on held-out real BEM verification solves.
        max_checkpoint_rel_err: f64,
        /// Requested target tolerance.
        target_rel_tol: f64,
    },
}

impl From<HelmholtzError> for AdaptiveBakeError {
    fn from(err: HelmholtzError) -> Self {
        Self::Helmholtz(err)
    }
}

impl From<IterativeError> for AdaptiveBakeError {
    fn from(err: IterativeError) -> Self {
        Self::Iterative(err)
    }
}

impl core::fmt::Display for AdaptiveBakeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Helmholtz(e) => write!(f, "adaptive radiation bake helmholtz refusal: {e}"),
            Self::Iterative(e) => write!(f, "adaptive radiation bake iterative refusal: {e}"),
            Self::InvalidOptions { what } => {
                write!(f, "adaptive radiation bake invalid options: {what}")
            }
            Self::VerificationBudgetExhausted {
                direct_solves,
                max_checkpoint_rel_err,
                target_rel_tol,
            } => write!(
                f,
                "adaptive radiation bake exhausted {direct_solves} direct solves: \
                 held-out error {max_checkpoint_rel_err:.3e} exceeds target {target_rel_tol:.3e}"
            ),
        }
    }
}

impl std::error::Error for AdaptiveBakeError {}

/// Adaptive greedy AAA frequency-sweep bake over dense `omegas`, backed by
/// real [`solve_radiation`] BEM evaluations and mandatory held-out midpoint
/// verification.
///
/// # Errors
/// Returns [`AdaptiveBakeError`] on bad parameters, `TooCoarse` mesh
/// resolution anywhere in `omegas`, solver refusals, or verification budget
/// exhaustion.
pub fn bake_radiation_load_adaptive(
    surface: &SpherePanels,
    driven: &[bool],
    omegas: &[f64],
    medium: Medium,
    source_id: &str,
    options: &AdaptiveBakeOptions,
) -> Result<AdaptiveRadiationLoadBake, AdaptiveBakeError> {
    bake_radiation_load_adaptive_with(
        surface,
        driven,
        omegas,
        medium,
        source_id,
        options,
        |k, formulation, velocity| {
            solve_radiation(surface, k, medium, velocity, formulation)
                .map_err(AdaptiveBakeError::from)
        },
    )
}

/// Adaptive greedy AAA frequency-sweep bake powered by the matrix-free FMM +
/// GCRO-DR recycled iterative Helmholtz solver (`solve_radiation_iterative_recycled`).
///
/// Composes adaptive rational frequency reduction with cross-frequency Krylov
/// subspace recycling while retaining mandatory held-out real BEM verification,
/// formulation-boundary subspace clearing, and cooperative [`CancelGate`]
/// cancellation.
///
/// # Errors
/// Returns [`AdaptiveBakeError`] on invalid options, `TooCoarse` resolution,
/// iterative solver/cancellation refusal, or verification budget exhaustion.
#[allow(clippy::too_many_arguments)]
pub fn bake_radiation_load_adaptive_iterative_recycled(
    surface: &SpherePanels,
    driven: &[bool],
    omegas: &[f64],
    medium: Medium,
    source_id: &str,
    options: &AdaptiveBakeOptions,
    iterative_options: &IterativeOptions,
    gcro_config: GcroDrConfig,
    gate: &CancelGate,
) -> Result<AdaptiveRadiationLoadBake, AdaptiveBakeError> {
    let mut subspace = RecycledSubspace::new(2 * surface.areas().len());
    let mut last_formulation: Option<Formulation> = None;
    bake_radiation_load_adaptive_with(
        surface,
        driven,
        omegas,
        medium,
        source_id,
        options,
        |k, formulation, velocity| {
            if last_formulation.is_some_and(|prev| prev != formulation) {
                subspace.clear();
            }
            last_formulation = Some(formulation);
            solve_radiation_iterative_recycled(
                surface,
                k,
                medium,
                velocity,
                formulation,
                iterative_options,
                gcro_config,
                &mut subspace,
                gate,
            )
            .map(|(solution, _, _)| solution)
            .map_err(AdaptiveBakeError::from)
        },
    )
}

/// Generic adaptive frequency-sweep driver accepting any admitted Helmholtz
/// solver closure (dense direct or matrix-free iterative).
///
/// # Errors
/// Propagates [`AdaptiveBakeError`] on validation, solver, or verification
/// refusal.
pub fn bake_radiation_load_adaptive_with<F>(
    surface: &SpherePanels,
    driven: &[bool],
    omegas: &[f64],
    medium: Medium,
    source_id: &str,
    options: &AdaptiveBakeOptions,
    mut solve: F,
) -> Result<AdaptiveRadiationLoadBake, AdaptiveBakeError>
where
    F: FnMut(f64, Formulation, &[C64]) -> Result<RadiationSolution, AdaptiveBakeError>,
{
    if !options.rel_tol.is_finite() || options.rel_tol <= 0.0 || options.rel_tol >= 1.0 {
        return Err(AdaptiveBakeError::InvalidOptions {
            what: "rel_tol must be finite and inside (0, 1)",
        });
    }
    if options.max_direct_solves < 3 {
        return Err(AdaptiveBakeError::InvalidOptions {
            what: "max_direct_solves must be at least 3",
        });
    }
    if options.initial_anchors < 3 || options.checkpoint_count == 0 {
        return Err(AdaptiveBakeError::InvalidOptions {
            what: "initial_anchors >= 3 and checkpoint_count >= 1 required",
        });
    }
    if !options.passivity_rel_tol.is_finite() || options.passivity_rel_tol < 0.0 {
        return Err(AdaptiveBakeError::InvalidOptions {
            what: "passivity_rel_tol must be finite and non-negative",
        });
    }

    let n_panels = surface.areas().len();
    if driven.len() != n_panels {
        return Err(HelmholtzError::ShapeMismatch {
            what: "driven mask length must equal the panel count",
        }
        .into());
    }
    if omegas.is_empty() {
        return Err(HelmholtzError::BadParameter {
            what: "at least one bake frequency",
        }
        .into());
    }
    if !omegas.windows(2).all(|w| w[0].is_finite() && w[1] > w[0])
        || !(omegas[0].is_finite() && omegas[0] > 0.0)
    {
        return Err(HelmholtzError::BadParameter {
            what: "bake frequencies must be finite, positive, strictly increasing",
        }
        .into());
    }
    for &idx in &options.seed_indices {
        if idx >= omegas.len() {
            return Err(AdaptiveBakeError::InvalidOptions {
                what: "seed index out of bounds for omegas",
            });
        }
    }

    let mouth_area: f64 = surface
        .areas()
        .iter()
        .zip(driven)
        .filter(|&(_, &d)| d)
        .map(|(a, _)| *a)
        .sum();
    let driven_count = driven.iter().filter(|&&d| d).count();
    if driven_count == 0 {
        return Err(HelmholtzError::BadParameter {
            what: "at least one driven mouth panel",
        }
        .into());
    }
    let policy = GeometryPolicy::new(surface)?;
    let mouth_radius = (mouth_area / core::f64::consts::PI).sqrt();
    let velocity: Vec<C64> = driven
        .iter()
        .map(|&d| if d { C64::ONE } else { C64::ZERO })
        .collect();

    // Pre-validate every target wavenumber's formulation (so invalid bands refuse upfront).
    let mut formulations = Vec::with_capacity(omegas.len());
    for &omega in omegas {
        let k = omega / medium.sound_speed;
        formulations.push(policy.formulation(k)?);
    }

    let m = omegas.len();
    let mut solved_z: Vec<Option<C64>> = vec![None; m];
    let mut direct_solves = 0usize;
    let mut fingerprint = 0u64;

    let mut run_direct = |idx: usize,
                          solved_z: &mut [Option<C64>],
                          direct_solves: &mut usize,
                          fingerprint: &mut u64|
     -> Result<C64, AdaptiveBakeError> {
        if let Some(existing) = solved_z[idx] {
            return Ok(existing);
        }
        let omega = omegas[idx];
        let k = omega / medium.sound_speed;
        let sol = solve(k, formulations[idx], &velocity)?;
        *fingerprint = sol.surface_fingerprint;
        let mut num = C64::ZERO;
        for i in 0..n_panels {
            if driven[i] {
                num = num + sol.pressure[i].scale(surface.areas()[i]);
            }
        }
        let z_specific = num.scale(1.0 / mouth_area);
        solved_z[idx] = Some(z_specific);
        *direct_solves += 1;
        Ok(z_specific)
    };

    // Short-circuit: if grid is tiny and fits entirely within initial_anchors or max_direct_solves <= m,
    // solve every point directly when m <= initial_anchors.
    if m <= options.initial_anchors.min(options.max_direct_solves) {
        for idx in 0..m {
            run_direct(idx, &mut solved_z, &mut direct_solves, &mut fingerprint)?;
        }
        let rows = materialize_rows(
            omegas,
            &formulations,
            &solved_z,
            None,
            0.0,
            medium.sound_speed,
            mouth_radius,
            mouth_area,
        );
        return Ok(AdaptiveRadiationLoadBake {
            source_id: source_id.to_string(),
            mouth_area_m2: mouth_area,
            panel_count: n_panels,
            driven_count,
            surface_fingerprint: fingerprint,
            medium,
            rows,
            direct_solves,
            interpolated_rows: 0,
            max_checkpoint_rel_err: 0.0,
            aaa_support_count: direct_solves,
        });
    }

    // Stage 1: Seed endpoints + evenly spaced interior anchors + caller modal hints.
    let mut initial_picks: Vec<usize> = Vec::new();
    let target_seed = options.initial_anchors.min(options.max_direct_solves).min(m);
    for s in 0..target_seed {
        let idx = (s * (m - 1)) / (target_seed - 1);
        if !initial_picks.contains(&idx) {
            initial_picks.push(idx);
        }
    }
    for &hint in &options.seed_indices {
        if !initial_picks.contains(&hint) && initial_picks.len() < options.max_direct_solves {
            initial_picks.push(hint);
        }
    }
    // Also place anchors right around any PlainCbie -> BurtonMiller formulation transition
    // so the rational model never straddles an unanchored formulation seam.
    for idx in 1..m {
        if formulations[idx] != formulations[idx - 1] {
            for edge in [idx - 1, idx] {
                if !initial_picks.contains(&edge)
                    && initial_picks.len() < options.max_direct_solves
                {
                    initial_picks.push(edge);
                }
            }
        }
    }
    initial_picks.sort_unstable();

    for idx in initial_picks {
        run_direct(idx, &mut solved_z, &mut direct_solves, &mut fingerprint)?;
    }

    // Stage 2 + Stage 3: Greedy AAA refinement + mandatory held-out BEM verification.
    let mut last_checkpoint_err = f64::INFINITY;
    loop {
        let anchors: Vec<(usize, f64, C64)> = solved_z
            .iter()
            .enumerate()
            .filter_map(|(i, z)| z.map(|val| (i, omegas[i], val)))
            .collect();

        // If every frequency has been directly solved, we are exact!
        if anchors.len() == m {
            let rows = materialize_rows(
                omegas,
                &formulations,
                &solved_z,
                None,
                0.0,
                medium.sound_speed,
                mouth_radius,
                mouth_area,
            );
            return Ok(AdaptiveRadiationLoadBake {
                source_id: source_id.to_string(),
                mouth_area_m2: mouth_area,
                panel_count: n_panels,
                driven_count,
                surface_fingerprint: fingerprint,
                medium,
                rows,
                direct_solves,
                interpolated_rows: 0,
                max_checkpoint_rel_err: 0.0,
                aaa_support_count: anchors.len(),
            });
        }

        // Fit full barycentric AAA model and a nested coarse comparison model for
        // expected-loss uncertainty acquisition.
        let model_full = BarycentricAaa::fit(&anchors);
        let coarse_anchors = thin_anchors_keep_ends(&anchors);
        let model_coarse = BarycentricAaa::fit(&coarse_anchors);

        // Score every unsolved frequency by (model discrepancy + 50x passivity-dip risk).
        let mut worst_idx: Option<usize> = None;
        let mut worst_score = -1.0_f64;
        let mut worst_model_diff = 0.0_f64;
        let mut any_nonpassive = false;

        for idx in 0..m {
            if solved_z[idx].is_some() {
                continue;
            }
            let z_full = model_full.eval(omegas[idx]);
            let z_coarse = model_coarse.eval(omegas[idx]);
            let mag = z_full.abs().max(1.0e-12);
            let rel_diff = if z_full.re.is_finite() && z_full.im.is_finite() {
                (z_full - z_coarse).abs() / mag
            } else {
                1.0e6
            };
            let passivity_dip = if !z_full.re.is_finite()
                || z_full.re < -options.passivity_rel_tol * mag
            {
                any_nonpassive = true;
                50.0 * ((-z_full.re) / mag).max(0.05)
            } else {
                0.0
            };
            let score = rel_diff + passivity_dip;
            worst_model_diff = worst_model_diff.max(rel_diff);
            if score > worst_score {
                worst_score = score;
                worst_idx = Some(idx);
            }
        }

        let remaining_budget = options.max_direct_solves.saturating_sub(direct_solves);

        // Decide whether to run held-out checkpoints now (either surrogate uncertainty is
        // small enough, or remaining budget is just enough for the mandatory checkpoints).
        let ready_for_checkpoints =
            (!any_nonpassive && worst_model_diff <= options.rel_tol * 1.5)
                || remaining_budget <= options.checkpoint_count;

        if ready_for_checkpoints {
            let unsolved_count = m - anchors.len();
            let n_checks = options
                .checkpoint_count
                .min(unsolved_count)
                .min(remaining_budget);
            if n_checks == 0 {
                return Err(AdaptiveBakeError::VerificationBudgetExhausted {
                    direct_solves,
                    max_checkpoint_rel_err: last_checkpoint_err,
                    target_rel_tol: options.rel_tol,
                });
            }
            let checkpoints = pick_widest_gap_checkpoints(omegas, &solved_z, n_checks);
            let mut max_err = 0.0_f64;
            for &cp_idx in &checkpoints {
                let pred = model_full.eval(omegas[cp_idx]);
                let truth =
                    run_direct(cp_idx, &mut solved_z, &mut direct_solves, &mut fingerprint)?;
                let rel_err = (truth - pred).abs() / truth.abs().max(1.0e-12);
                max_err = max_err.max(rel_err);
            }
            last_checkpoint_err = max_err;

            // Refit with the newly solved checkpoints included (never discard real solves!).
            let updated_anchors: Vec<(usize, f64, C64)> = solved_z
                .iter()
                .enumerate()
                .filter_map(|(i, z)| z.map(|val| (i, omegas[i], val)))
                .collect();
            let final_model = BarycentricAaa::fit(&updated_anchors);

            // Audit passivity across ALL rows (direct + interpolated).
            let rows = materialize_rows(
                omegas,
                &formulations,
                &solved_z,
                Some(&final_model),
                max_err,
                medium.sound_speed,
                mouth_radius,
                mouth_area,
            );
            let all_finite = rows
                .iter()
                .all(|r| r.z_specific.re.is_finite() && r.z_specific.im.is_finite());
            let all_passive = rows
                .iter()
                .all(|r| r.passivity_margin >= -options.passivity_rel_tol * r.z_specific.abs());

            if (updated_anchors.len() == m || max_err <= options.rel_tol)
                && all_finite
                && all_passive
            {
                let interpolated_rows = m.saturating_sub(updated_anchors.len());
                return Ok(AdaptiveRadiationLoadBake {
                    source_id: source_id.to_string(),
                    mouth_area_m2: mouth_area,
                    panel_count: n_panels,
                    driven_count,
                    surface_fingerprint: fingerprint,
                    medium,
                    rows,
                    direct_solves,
                    interpolated_rows,
                    max_checkpoint_rel_err: if interpolated_rows == 0 { 0.0 } else { max_err },
                    aaa_support_count: final_model.support_count(),
                });
            }

            if direct_solves >= options.max_direct_solves {
                return Err(AdaptiveBakeError::VerificationBudgetExhausted {
                    direct_solves,
                    max_checkpoint_rel_err: last_checkpoint_err,
                    target_rel_tol: options.rel_tol,
                });
            }
            // Otherwise loop back and keep refining with the checkpoints now in anchors!
            continue;
        }

        // Greedy refinement step: solve the highest-uncertainty/passivity-risk frequency.
        if let Some(pick) = worst_idx {
            run_direct(pick, &mut solved_z, &mut direct_solves, &mut fingerprint)?;
        } else {
            break;
        }
    }

    Err(AdaptiveBakeError::VerificationBudgetExhausted {
        direct_solves,
        max_checkpoint_rel_err: last_checkpoint_err,
        target_rel_tol: options.rel_tol,
    })
}

#[allow(clippy::too_many_arguments)]
fn materialize_rows(
    omegas: &[f64],
    formulations: &[Formulation],
    solved_z: &[Option<C64>],
    model: Option<&BarycentricAaa>,
    max_checkpoint_rel_err: f64,
    sound_speed: f64,
    mouth_radius: f64,
    mouth_area: f64,
) -> Vec<AdaptiveRadiationLoadRow> {
    let mut rows = Vec::with_capacity(omegas.len());
    for (idx, &omega) in omegas.iter().enumerate() {
        let k = omega / sound_speed;
        let mouth_ka = k * mouth_radius;
        let (z_specific, provenance) = if let Some(z) = solved_z[idx] {
            (z, AdaptiveRowProvenance::DirectSolve)
        } else {
            let z = model
                .expect("model present whenever any row is interpolated")
                .eval(omega);
            (
                z,
                AdaptiveRowProvenance::RationalInterpolated {
                    max_checkpoint_rel_err,
                },
            )
        };
        let z_acoustic = z_specific.scale(1.0 / mouth_area);
        rows.push(AdaptiveRadiationLoadRow {
            omega,
            k,
            mouth_ka,
            z_specific,
            z_acoustic,
            formulation: formulations[idx],
            passivity_margin: z_specific.re,
            provenance,
        });
    }
    rows
}

fn thin_anchors_keep_ends(anchors: &[(usize, f64, C64)]) -> Vec<(usize, f64, C64)> {
    if anchors.len() <= 3 {
        return anchors.to_vec();
    }
    let mut out = Vec::new();
    for (pos, &item) in anchors.iter().enumerate() {
        if pos == 0 || pos + 1 == anchors.len() || pos % 2 == 0 {
            out.push(item);
        }
    }
    out
}

fn pick_widest_gap_checkpoints(
    omegas: &[f64],
    solved_z: &[Option<C64>],
    count: usize,
) -> Vec<usize> {
    let solved_indices: Vec<usize> = solved_z
        .iter()
        .enumerate()
        .filter_map(|(i, z)| z.map(|_| i))
        .collect();
    // Rank every open interval (a, b) between adjacent solved indices that contains
    // at least one unsolved index by its frequency span (omega[b] - omega[a]).
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for w in solved_indices.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b > a + 1 {
            let mid = a + (b - a) / 2;
            let span = omegas[b] - omegas[a];
            candidates.push((span, mid));
        }
    }
    candidates.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    let mut picks: Vec<usize> = candidates
        .into_iter()
        .take(count)
        .map(|(_, idx)| idx)
        .collect();
    // If fewer gaps than `count`, top up with remaining unsolved indices deterministically.
    if picks.len() < count {
        for (i, z) in solved_z.iter().enumerate() {
            if z.is_none() && !picks.contains(&i) {
                picks.push(i);
                if picks.len() == count {
                    break;
                }
            }
        }
    }
    picks.sort_unstable();
    picks
}

/// Conjugate-symmetric barycentric AAA rational approximant on `s = i * omega`.
///
/// Represents `r(s) = (sum_k w_k f_k / (s - z_k)) / (sum_k w_k / (s - z_k))`
/// over conjugate support pairs `(i*w_j, Z_j)` and `(-i*w_j, conj(Z_j))`,
/// preserving `r(-i*w) = conj(r(i*w))` identically and interpolating every
/// support point exactly.
struct BarycentricAaa {
    /// Support frequencies (scaled to `[-1, 1]` via `scale` for conditioning).
    z_support: Vec<C64>,
    f_support: Vec<C64>,
    weights: Vec<C64>,
    omega_scale: f64,
}

impl BarycentricAaa {
    fn fit(anchors: &[(usize, f64, C64)]) -> Self {
        let omega_scale = anchors
            .iter()
            .map(|&(_, w, _)| w.abs())
            .fold(1.0_f64, f64::max);
        let n = anchors.len();
        if n <= 2 {
            // Tiny support fallback: exact linear barycentric weights.
            let mut z_support = Vec::with_capacity(2 * n);
            let mut f_support = Vec::with_capacity(2 * n);
            let mut weights = Vec::with_capacity(2 * n);
            for &(_, w, f) in anchors {
                let s = C64::new(0.0, w / omega_scale);
                z_support.push(s);
                f_support.push(f);
                weights.push(C64::ONE);
                z_support.push(s.conj());
                f_support.push(f.conj());
                weights.push(C64::ONE);
            }
            return Self {
                z_support,
                f_support,
                weights,
                omega_scale,
            };
        }

        // Overdetermined AAA Loewner partition: choose `sup_count = (n / 2).clamp(1, 10)`
        // evenly spaced support anchors so `tst_idx.len() >= sup_idx.len()` (`rows >= cols`)
        // for every `n >= 3`, avoiding underdetermined Froissart doublets.
        let sup_count = (n / 2).clamp(1, 10).min(n - 1);
        let mut is_sup = vec![false; n];
        if sup_count == 1 {
            is_sup[n / 2] = true;
        } else {
            for s in 0..sup_count {
                let idx = (s * (n - 1)) / (sup_count - 1);
                is_sup[idx] = true;
            }
        }
        let mut sup_idx: Vec<usize> = Vec::with_capacity(sup_count);
        let mut tst_idx: Vec<usize> = Vec::with_capacity(n - sup_count);
        for (i, &flag) in is_sup.iter().enumerate() {
            if flag {
                sup_idx.push(i);
            } else {
                tst_idx.push(i);
            }
        }

        // Conjugate-augmented support and test sets.
        let mut z_sup = Vec::with_capacity(sup_idx.len() * 2);
        let mut f_sup = Vec::with_capacity(sup_idx.len() * 2);
        for &i in &sup_idx {
            let (_, w, f) = anchors[i];
            let s = C64::new(0.0, w / omega_scale);
            z_sup.push(s);
            f_sup.push(f);
            z_sup.push(s.conj());
            f_sup.push(f.conj());
        }
        let mut z_tst = Vec::with_capacity(tst_idx.len() * 2);
        let mut f_tst = Vec::with_capacity(tst_idx.len() * 2);
        for &i in &tst_idx {
            let (_, w, f) = anchors[i];
            let s = C64::new(0.0, w / omega_scale);
            z_tst.push(s);
            f_tst.push(f);
            z_tst.push(s.conj());
            f_tst.push(f.conj());
        }

        // Build realified Loewner matrix L (2*nr x 2*nc) over real basis of conjugate pairs:
        // For each pair (s, conj(s)), weights satisfy w_{2k+1} = conj(w_{2k}) = a_k - i b_k,
        // so the real unknown vector has length `2 * sup_idx.len()`: [a_0, b_0, a_1, b_1, ...].
        let nc_pairs = sup_idx.len();
        let nt_pairs = tst_idx.len();
        let rows = nt_pairs * 2;
        let cols = nc_pairs * 2;
        let mut mat = vec![0.0_f64; rows * cols];
        for r_pair in 0..nt_pairs {
            let zr = z_tst[2 * r_pair];
            let fr = f_tst[2 * r_pair];
            for c_pair in 0..nc_pairs {
                let zc = z_sup[2 * c_pair];
                let fc = f_sup[2 * c_pair];
                let l_pos = (fr - fc) * (zr - zc).recip();
                let l_neg = (fr - fc.conj()) * (zr - zc.conj()).recip();
                // Contribution of w = a + i b (and conj(w) = a - i b at conj pair):
                //   a * (l_pos + l_neg) + b * i * (l_pos - l_neg)
                let col_a = l_pos + l_neg;
                let diff = l_pos - l_neg;
                let col_b = C64::new(-diff.im, diff.re);
                mat[(2 * r_pair) * cols + (2 * c_pair)] = col_a.re;
                mat[(2 * r_pair + 1) * cols + (2 * c_pair)] = col_a.im;
                mat[(2 * r_pair) * cols + (2 * c_pair + 1)] = col_b.re;
                mat[(2 * r_pair + 1) * cols + (2 * c_pair + 1)] = col_b.im;
            }
        }

        // Right singular vector for the SMALLEST singular value of `mat`.
        // `svd_jacobi` expects `rows >= cols`; if `rows < cols`, pad with zero rows.
        let svd_rows = rows.max(cols);
        let mut padded = vec![0.0_f64; svd_rows * cols];
        padded[..rows * cols].copy_from_slice(&mat);
        let svd = svd_jacobi(&padded, svd_rows, cols);
        let last_col = cols - 1;
        let mut weights = Vec::with_capacity(nc_pairs * 2);
        for c_pair in 0..nc_pairs {
            let a = svd.v[(2 * c_pair) * cols + last_col];
            let b = svd.v[(2 * c_pair + 1) * cols + last_col];
            let w = C64::new(a, b);
            weights.push(w);
            weights.push(w.conj());
        }

        // Guard against degenerate zero weights.
        let w_norm_sq: f64 = weights.iter().map(|w| w.re * w.re + w.im * w.im).sum();
        if !w_norm_sq.is_finite() || w_norm_sq <= 1.0e-28 {
            for w in &mut weights {
                *w = C64::ONE;
            }
        }

        Self {
            z_support: z_sup,
            f_support: f_sup,
            weights,
            omega_scale,
        }
    }

    fn support_count(&self) -> usize {
        self.z_support.len() / 2
    }

    fn eval(&self, omega: f64) -> C64 {
        let s = C64::new(0.0, omega / self.omega_scale);
        let mut num = C64::ZERO;
        let mut den = C64::ZERO;
        for ((&zj, &fj), &wj) in self
            .z_support
            .iter()
            .zip(&self.f_support)
            .zip(&self.weights)
        {
            let diff = s - zj;
            if diff.abs() <= 1.0e-14 {
                return fj;
            }
            let term = wj * diff.recip();
            num = num + term * fj;
            den = den + term;
        }
        if den.abs() <= 1.0e-30 {
            return self.f_support[0];
        }
        num * den.recip()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_aaa_bake_reproduces_dense_pulsating_sphere_in_far_fewer_solves() {
        let radius = 1.0_f64;
        // Level 1 drops below six panels per wavelength before ka = 1.85.
        let surface = SpherePanels::icosphere(radius, 2).expect("icosphere");
        let n = surface.areas().len();
        let medium = Medium::air();
        let c = medium.sound_speed;
        let driven = vec![true; n];

        // Dense 21-frequency grid in the PlainCbie band (ka in [0.15, 1.85]).
        let m = 21usize;
        let omegas: Vec<f64> = (0..m)
            .map(|i| {
                let ka = 0.15 + 1.70 * (i as f64) / ((m - 1) as f64);
                ka * c / radius
            })
            .collect();

        // Reference full dense bake (21 real BEM solves).
        let dense = crate::radiation_bake::bake_radiation_load(
            &surface,
            &driven,
            &omegas,
            medium,
            2,
            "test/adaptive-ref/v1",
        )
        .expect("dense bake");

        // Adaptive AAA bake capped at <= 10 real BEM solves (< half of dense!).
        let opts = AdaptiveBakeOptions {
            rel_tol: 5.0e-3,
            max_direct_solves: 10,
            initial_anchors: 5,
            checkpoint_count: 2,
            passivity_rel_tol: 1.0e-3,
            seed_indices: Vec::new(),
        };
        let adaptive = bake_radiation_load_adaptive(
            &surface,
            &driven,
            &omegas,
            medium,
            "test/adaptive-aaa/v1",
            &opts,
        )
        .expect("adaptive AAA bake must converge within 10 solves");

        assert_eq!(adaptive.rows.len(), m);
        assert!(
            adaptive.direct_solves <= 10,
            "expected <= 10 direct solves, got {}",
            adaptive.direct_solves
        );
        assert!(
            adaptive.interpolated_rows >= 11,
            "expected >= 11 interpolated rows, got {}",
            adaptive.interpolated_rows
        );
        assert!(adaptive.is_passive(1.0e-3));
        assert!(adaptive.max_checkpoint_rel_err <= opts.rel_tol);

        // Verify EVERY row (including all interpolated rows!) matches the true dense BEM table.
        let mut worst_rel = 0.0_f64;
        let mut direct_count = 0usize;
        let mut interp_count = 0usize;
        for (ar, dr) in adaptive.rows.iter().zip(&dense.rows) {
            let rel = (ar.z_specific - dr.z_specific).abs() / dr.z_specific.abs();
            worst_rel = worst_rel.max(rel);
            match ar.provenance {
                AdaptiveRowProvenance::DirectSolve => {
                    direct_count += 1;
                    assert!(rel < 1.0e-12, "direct anchor must match dense bake bit-closely");
                }
                AdaptiveRowProvenance::RationalInterpolated {
                    max_checkpoint_rel_err,
                } => {
                    interp_count += 1;
                    assert!(max_checkpoint_rel_err <= opts.rel_tol);
                }
            }
        }
        assert_eq!(direct_count, adaptive.direct_solves);
        assert_eq!(interp_count, adaptive.interpolated_rows);
        assert!(
            worst_rel < 5.0e-3,
            "adaptive AAA worst relative error {worst_rel:.3e} exceeded 5e-3 across 21 frequencies"
        );
    }

    #[test]
    fn adaptive_aaa_refuses_when_budget_is_too_tight_for_requested_tolerance() {
        // The whole grid must reach the verification-budget check.
        let surface = SpherePanels::icosphere(1.0, 2).expect("icosphere");
        let n = surface.areas().len();
        let medium = Medium::air();
        let c = medium.sound_speed;
        let driven = vec![true; n];
        let omegas: Vec<f64> = (0..15)
            .map(|i| (0.2 + 1.5 * (i as f64) / 14.0) * c)
            .collect();

        // Impossibly tight tolerance with only 4 total solves -> MUST refuse honestly!
        let opts = AdaptiveBakeOptions {
            rel_tol: 1.0e-12,
            max_direct_solves: 4,
            initial_anchors: 3,
            checkpoint_count: 1,
            passivity_rel_tol: 1.0e-6,
            seed_indices: Vec::new(),
        };
        let res = bake_radiation_load_adaptive(
            &surface,
            &driven,
            &omegas,
            medium,
            "test/adaptive-refuse/v1",
            &opts,
        );
        assert!(
            matches!(res, Err(AdaptiveBakeError::VerificationBudgetExhausted { .. })),
            "expected honest VerificationBudgetExhausted refusal, got {res:?}"
        );
    }

    #[test]
    fn adaptive_aaa_iterative_recycled_matches_dense_and_honors_cancellation() {
        let surface = SpherePanels::icosphere(1.0, 2).expect("icosphere");
        let n = surface.areas().len();
        let medium = Medium::air();
        let c = medium.sound_speed;
        let driven = vec![true; n];
        // k in [2.25, 2.75] lies cleanly in Burton-Miller (above plain_limit ~2.17)
        // with > 6 panels per wavelength on s=2 (320 panels).
        let omegas: Vec<f64> = (0..13)
            .map(|i| (2.25 + 0.50 * (i as f64) / 12.0) * c)
            .collect();

        let adaptive_opts = AdaptiveBakeOptions {
            rel_tol: 5.0e-3,
            max_direct_solves: 10,
            initial_anchors: 4,
            checkpoint_count: 2,
            passivity_rel_tol: 1.0e-3,
            seed_indices: Vec::new(),
        };
        let iter_opts = IterativeOptions {
            tol: 1e-8,
            restart: 30,
            max_iters: 240,
            fmm_order: 4,
            leaf_capacity: 32,
            ..IterativeOptions::default()
        };
        let gcro_cfg = GcroDrConfig {
            restart: 20,
            recycle_dim: 6,
            ..GcroDrConfig::default()
        };

        let dense_ref = bake_radiation_load_adaptive(
            &surface,
            &driven,
            &omegas,
            medium,
            "test/adaptive-dense/v1",
            &adaptive_opts,
        )
        .expect("dense adaptive bake");

        let gate = CancelGate::new_clock_free();
        let iter_rec = bake_radiation_load_adaptive_iterative_recycled(
            &surface,
            &driven,
            &omegas,
            medium,
            "test/adaptive-iter-gcro/v1",
            &adaptive_opts,
            &iter_opts,
            gcro_cfg,
            &gate,
        )
        .expect("iterative recycled adaptive bake");

        assert_eq!(iter_rec.rows.len(), omegas.len());
        assert!(iter_rec.direct_solves < omegas.len());
        assert!(iter_rec.interpolated_rows > 0);
        for (ir, dr) in iter_rec.rows.iter().zip(&dense_ref.rows) {
            let rel = (ir.z_specific - dr.z_specific).abs() / dr.z_specific.abs().max(1e-30);
            assert!(
                rel < 1.0e-2,
                "iterative recycled AAA row at omega={} drifted {rel:.3e} from dense adaptive",
                ir.omega
            );
        }

        // Cancelled gate fails closed with AdaptiveBakeError::Iterative(Cancelled).
        gate.request();
        let err = bake_radiation_load_adaptive_iterative_recycled(
            &surface,
            &driven,
            &omegas,
            medium,
            "test/adaptive-iter-cancel/v1",
            &adaptive_opts,
            &iter_opts,
            gcro_cfg,
            &gate,
        )
        .expect_err("cancelled gate must refuse");
        assert!(
            matches!(err, AdaptiveBakeError::Iterative(IterativeError::Cancelled { .. })),
            "expected Iterative(Cancelled), got {err:?}"
        );
    }
}
