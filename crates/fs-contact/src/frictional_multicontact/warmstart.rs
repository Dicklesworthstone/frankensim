//! Explicit caller-owned, retry-pure warmstart state, MuJoCo-style cost-guarded
//! merit selection, and zero-iteration optimality early exit for
//! `frictional_multicontact`.
//!
//! References (read-only MuJoCo 4.1.1 design parallels):
//! - Cost-guarded warmstart vs cold zero impulse: `engine_forward.c:1080-1162`
//! - Zero-iteration optimality certificate skipping Hessian/Delassus
//!   factorization: `engine_solver.c:5948-5966`
//!
//! Unlike hidden internal solver caches, [`WarmstartState`] is an immutable
//! input to every solve call; a fresh `next_warmstart` is returned alongside
//! the admitted result so retrying a step with identical `(state, warmstart)`
//! is strictly bit-identical.

#![forbid(unsafe_code)]

use super::elliptic::{
    EllipticFrictionalContact, EllipticFrictionalContactError, EllipticFrictionalContactResult,
    solve_elliptic_frictional_contacts,
};
use super::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactError, FrictionalContactResult,
    FrictionalContactWorkspace, FrictionalIslandReport, FrictionalIslandsResult, IslandInertia,
    connected_contact_islands, island_inertia_scale_with_floor,
    mobility_inertia_scale_with_floor, poll,
    solve_in_scratch_with_warmstart, validate_config,
};
use crate::manifold_cache::{FrictionBound, ManifoldQueryReceipt};
use fs_math::dd::Dd;
use fs_math::det;
use fs_solver::{NewtonKrylovConfig, NewtonReport};
use std::collections::BTreeMap;

/// Explicit, caller-owned warmstart impulse cache keyed by stable contact `id`.
///
/// Uses a deterministic `BTreeMap` so serialization and iteration are strictly
/// independent of hash randomization.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WarmstartState {
    impulses: BTreeMap<u64, [f64; 3]>,
}

impl WarmstartState {
    /// Empty warmstart (always cold-starts from zero).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of stored contact seeds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.impulses.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.impulses.is_empty()
    }

    /// Look up the stored impulse seed `[p_n, p_t1, p_t2]` for contact `id`.
    #[must_use]
    pub fn seed_for(&self, id: u64) -> Option<[f64; 3]> {
        self.impulses.get(&id).copied()
    }

    /// Insert or replace a single contact seed (useful for tests or manual seeding).
    pub fn insert(&mut self, id: u64, impulse: [f64; 3]) {
        self.impulses.insert(id, impulse);
    }

    /// Build from parallel contact ID and impulse slices (drops exact zero impulses).
    #[must_use]
    pub fn from_pairs(ids: &[u64], impulses: &[[f64; 3]]) -> Self {
        let mut map = BTreeMap::new();
        for (&id, &imp) in ids.iter().zip(impulses) {
            if imp != [0.0; 3] {
                map.insert(id, imp);
            }
        }
        Self { impulses: map }
    }

    /// Build from `contacts` and a solved [`FrictionalContactResult`], retaining
    /// only active contacts with positive normal impulse (`p_n > 0.0`) so
    /// separated contacts carry zero ghost impulse.
    #[must_use]
    pub fn from_result(contacts: &[FrictionalContact], result: &FrictionalContactResult) -> Self {
        let mut map = BTreeMap::new();
        for &idx in &result.active_indices {
            if let (Some(c), Some(&imp)) = (contacts.get(idx), result.impulses.get(idx))
                && imp[0].is_finite()
                && imp[0] > 0.0
                && imp[1].is_finite()
                && imp[2].is_finite()
            {
                map.insert(c.id, imp);
            }
        }
        Self { impulses: map }
    }

    /// Build from `contacts` and parallel-transported [`ManifoldQueryReceipt`] seeds.
    #[must_use]
    pub fn from_manifold_receipt(ids: &[u64], receipt: &ManifoldQueryReceipt) -> Self {
        Self::from_pairs(ids, &receipt.seeds)
    }

    /// Inspect the deterministic map entries.
    #[must_use]
    pub fn entries(&self) -> &BTreeMap<u64, [f64; 3]> {
        &self.impulses
    }
}

/// Tuning flags controlling guarded warmstart and zero-iteration optimality exit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmstartOptions {
    /// When `true` (default), if the projected warmstart already satisfies the
    /// scaled natural-map stopping target and passes full physical `audit()`
    /// KKT + passivity gates, skip `O(d^3)` Cholesky/SVD factorization and
    /// return immediately with `0` Newton iterations.
    pub allow_zero_iter_exit: bool,
    /// Optional explicit upper bound on `inertia_scale * ||F(p_warm)||_2` for
    /// zero-iteration early exit. When `None`, reuses the exact scaled Newton
    /// stopping target `max(abs_tol, rel_tol * ||F(0)||_2)`.
    pub zero_iter_normalized_tolerance: Option<f64>,
    /// When `true` (default), if a warmstarted Newton solve fails to converge,
    /// retry automatically from cold zero impulse so warmstart never degrades
    /// solver reliability.
    pub fallback_to_cold_on_stall: bool,
}

impl Default for WarmstartOptions {
    fn default() -> Self {
        Self {
            allow_zero_iter_exit: true,
            zero_iter_normalized_tolerance: None,
            fallback_to_cold_on_stall: true,
        }
    }
}

/// Outcome of the cost-guarded warmstart merit evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmstartDisposition {
    /// No active contact had a nonzero warmstart entry; cold-started from zero.
    NoWarmstart,
    /// Projected warmstart satisfied optimality and physical KKT/energy audit
    /// at entry; skipped Delassus factorization and Newton iterations (`0` iters).
    ZeroIterOptimal,
    /// `||F(p_warm)||_2 < ||F(0)||_2`; solver launched from projected warmstart.
    Accepted,
    /// `||F(p_warm)||_2 >= ||F(0)||_2` (stale or poisoned); discarded for cold zero start.
    RejectedWorseThanCold,
    /// Warmstart contained `NaN` or `±Inf`; discarded safely for cold zero start.
    RejectedNonFinite,
    /// Accepted warmstart stalled during Newton solve; retried and converged from cold zero start.
    FallbackToColdAfterStall,
}

/// Audit receipt documenting the warmstart guard decision and iteration savings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmstartReceipt {
    /// Guard decision taken for this solve.
    pub disposition: WarmstartDisposition,
    /// Natural-map Euclidean residual norm `||F(p_warm)||_2` (`NaN` if non-finite).
    pub warm_residual_norm: f64,
    /// Natural-map Euclidean residual norm at cold zero impulse `||F(0)||_2`.
    pub cold_residual_norm: f64,
    /// `inertia_scale * warm_residual_norm` (`NaN` if non-finite).
    pub normalized_warm_residual: f64,
    /// `true` iff `O(d^3)` Cholesky/SVD factorization was skipped via zero-iter early exit.
    pub skipped_factorization: bool,
    /// Outer Newton iterations performed (`0` on `ZeroIterOptimal` or zero active contacts).
    pub newton_iterations: usize,
}

impl WarmstartReceipt {
    pub(super) const fn empty_problem() -> Self {
        Self {
            disposition: WarmstartDisposition::NoWarmstart,
            warm_residual_norm: 0.0,
            cold_residual_norm: 0.0,
            normalized_warm_residual: 0.0,
            skipped_factorization: true,
            newton_iterations: 0,
        }
    }
}

/// Result of a retry-pure warmstarted simultaneous Signorini-Coulomb solve.
#[derive(Clone, Debug, PartialEq)]
pub struct WarmstartedFrictionalContactResult {
    /// Admitted simultaneous contact result.
    pub result: FrictionalContactResult,
    /// Cost-guard decision and zero-iteration early-exit receipt.
    pub warmstart: WarmstartReceipt,
    /// Next explicit warmstart state derived strictly from `result` (caller's input untouched).
    pub next_warmstart: WarmstartState,
}

/// Result of a retry-pure warmstarted per-island solve.
#[derive(Clone, Debug, PartialEq)]
pub struct WarmstartedIslandsResult {
    /// Aggregated multi-island contact result.
    pub islands_result: FrictionalIslandsResult,
    /// Per-island warmstart receipts aligned with `islands_result.islands`.
    pub island_warmstarts: Vec<WarmstartReceipt>,
    /// Combined next warmstart state across all admitted islands.
    pub next_warmstart: WarmstartState,
}

/// Result of a retry-pure warmstarted anisotropic elliptic friction solve.
#[derive(Clone, Debug, PartialEq)]
pub struct WarmstartedEllipticResult {
    /// Admitted physical elliptic contact result.
    pub result: EllipticFrictionalContactResult,
    /// Warmstart guard receipt (zero-iter exit or delegation to exact elliptic solver).
    pub warmstart: WarmstartReceipt,
    /// Next explicit warmstart state in physical `(normal, t1, t2)` coordinates.
    pub next_warmstart: WarmstartState,
}

/// Lightweight `O(d^2)` symmetry and positive-diagonal / 2x2-minor PSD check
/// used before permitting a zero-iteration early exit without `O(d^3)`
/// Cholesky/SVD factorization.
pub(super) fn mobility_passes_fast_check(
    matrix: &[f64],
    active_len: usize,
    symmetry_tolerance: f64,
) -> bool {
    let d = 3 * active_len;
    if matrix.len() != d * d {
        return false;
    }
    for k in 0..active_len {
        let nn = matrix[(3 * k) * d + (3 * k)];
        let t1 = matrix[(3 * k + 1) * d + (3 * k + 1)];
        let t2 = matrix[(3 * k + 2) * d + (3 * k + 2)];
        if !nn.is_finite()
            || nn <= 0.0
            || !t1.is_finite()
            || t1 < 0.0
            || !t2.is_finite()
            || t2 < 0.0
        {
            return false;
        }
    }
    let sym_tol = symmetry_tolerance.clamp(0.0, 1.0e-6);
    for i in 0..d {
        let dii = matrix[i * d + i];
        for j in (i + 1)..d {
            let a = matrix[i * d + j];
            let b = matrix[j * d + i];
            if !a.is_finite() || !b.is_finite() {
                return false;
            }
            let djj = matrix[j * d + j];
            let scale = det::sqrt(dii * djj).max(a.abs()).max(b.abs()).max(1.0);
            if (a - b).abs() > sym_tol * scale + 64.0 * f64::EPSILON * scale {
                return false;
            }
            let avg = 0.5 * (a + b);
            // Cauchy-Schwarz necessary condition for PSD matrix.
            if avg * avg > dii * djj * (1.0 + 16.0 * sym_tol) + 1.0e-30 * scale * scale {
                return false;
            }
        }
    }
    true
}

/// Evaluate exact Euclidean norm of the non-associated Signorini-Coulomb
/// natural map `F(p) = p - proj_K(p - r * (v(p) - target))` using double-double
/// dot products to match `NaturalMap`.
pub(super) fn natural_map_residual_norm(
    matrix: &[f64],
    free: &[f64],
    active_targets: &[f64],
    steps: &[f64],
    mu: &[f64],
    point: &[f64],
) -> Option<f64> {
    let active_len = mu.len();
    let d = 3 * active_len;
    let mut sum_sq = Dd::ZERO;
    for k in 0..active_len {
        let a = 3 * k;
        let mut v = [0.0; 3];
        for b in 0..3 {
            let row = &matrix[(a + b) * d..(a + b + 1) * d];
            let mut acc = Dd::from_f64(free[a + b]);
            for j in 0..d {
                let pj = point[j];
                if pj != 0.0 {
                    acc = acc + Dd::from_f64(row[j]) * Dd::from_f64(pj);
                }
            }
            let val = acc.to_f64();
            if !val.is_finite() {
                return None;
            }
            v[b] = val;
        }
        let pn = point[a];
        let rn = steps[a];
        let rt = steps[a + 1];
        let nt = pn - rn * (v[0] - active_targets[k]);
        let r0 = if nt <= 0.0 {
            pn
        } else {
            rn * (v[0] - active_targets[k])
        };
        let rad = mu[k] * pn.max(0.0);
        let t0 = point[a + 1] - rt * v[1];
        let t1 = point[a + 2] - rt * v[2];
        let tlen = det::hypot(t0, t1);
        if !r0.is_finite() || !rad.is_finite() || !tlen.is_finite() {
            return None;
        }
        let (r1, r2) = if tlen <= rad {
            (rt * v[1], rt * v[2])
        } else {
            let s = rad / tlen;
            (point[a + 1] - s * t0, point[a + 2] - s * t1)
        };
        if !r1.is_finite() || !r2.is_finite() {
            return None;
        }
        sum_sq = sum_sq
            + Dd::from_f64(r0) * Dd::from_f64(r0)
            + Dd::from_f64(r1) * Dd::from_f64(r1)
            + Dd::from_f64(r2) * Dd::from_f64(r2);
    }
    let val = sum_sq.to_f64();
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    Some(det::sqrt(val))
}

pub(super) struct GuardEvaluation {
    pub receipt: WarmstartReceipt,
    pub projected_seed: Option<Vec<f64>>,
    pub try_zero_iter_exit: bool,
    pub warm_newton_config: NewtonKrylovConfig,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_guard(
    contacts: &[FrictionalContact],
    active: &[usize],
    matrix: &[f64],
    free: &[f64],
    active_targets: &[f64],
    steps: &[f64],
    mu: &[f64],
    state: &WarmstartState,
    newton_config: NewtonKrylovConfig,
    inertia_scale: f64,
    options: WarmstartOptions,
    fast_mobility_ok: bool,
) -> Option<GuardEvaluation> {
    let active_len = active.len();
    let d = 3 * active_len;
    let zeros = vec![0.0; d];
    let cold_norm = natural_map_residual_norm(matrix, free, active_targets, steps, mu, &zeros)?;
    let target = newton_config
        .absolute_tolerance
        .max(newton_config.relative_tolerance * cold_norm.max(f64::MIN_POSITIVE));

    let mut any_nonzero = false;
    let mut projected = vec![0.0; d];
    for (k, &orig_idx) in active.iter().enumerate() {
        let Some(raw) = state.seed_for(contacts[orig_idx].id) else {
            continue;
        };
        if !raw[0].is_finite() || !raw[1].is_finite() || !raw[2].is_finite() {
            return Some(GuardEvaluation {
                receipt: WarmstartReceipt {
                    disposition: WarmstartDisposition::RejectedNonFinite,
                    warm_residual_norm: f64::NAN,
                    cold_residual_norm: cold_norm,
                    normalized_warm_residual: f64::NAN,
                    skipped_factorization: false,
                    newton_iterations: 0,
                },
                projected_seed: None,
                try_zero_iter_exit: false,
                warm_newton_config: newton_config,
            });
        }
        if raw != [0.0; 3] {
            any_nonzero = true;
        }
        // Project into feasible circular Coulomb cone: p_n >= 0, ||p_t|| <= mu * p_n.
        let pn = raw[0].max(0.0);
        let (pt, _) = FrictionBound::Circular { mu: mu[k] }.clamp_tangent(pn, [raw[1], raw[2]]);
        projected[3 * k] = pn;
        projected[3 * k + 1] = pt[0];
        projected[3 * k + 2] = pt[1];
    }

    if !any_nonzero {
        return Some(GuardEvaluation {
            receipt: WarmstartReceipt {
                disposition: WarmstartDisposition::NoWarmstart,
                warm_residual_norm: cold_norm,
                cold_residual_norm: cold_norm,
                normalized_warm_residual: inertia_scale * cold_norm,
                skipped_factorization: false,
                newton_iterations: 0,
            },
            projected_seed: None,
            try_zero_iter_exit: false,
            warm_newton_config: newton_config,
        });
    }

    let Some(warm_norm) =
        natural_map_residual_norm(matrix, free, active_targets, steps, mu, &projected)
    else {
        return Some(GuardEvaluation {
            receipt: WarmstartReceipt {
                disposition: WarmstartDisposition::RejectedNonFinite,
                warm_residual_norm: f64::NAN,
                cold_residual_norm: cold_norm,
                normalized_warm_residual: f64::NAN,
                skipped_factorization: false,
                newton_iterations: 0,
            },
            projected_seed: None,
            try_zero_iter_exit: false,
            warm_newton_config: newton_config,
        });
    };

    let norm_warm = inertia_scale * warm_norm;
    let zero_iter_ok = options.allow_zero_iter_exit
        && fast_mobility_ok
        && warm_norm <= target
        && options
            .zero_iter_normalized_tolerance
            .is_none_or(|zt| zt.is_finite() && zt >= 0.0 && norm_warm <= zt);

    if zero_iter_ok {
        let mut warm_newton_config = newton_config;
        warm_newton_config.absolute_tolerance = target;
        return Some(GuardEvaluation {
            receipt: WarmstartReceipt {
                disposition: WarmstartDisposition::ZeroIterOptimal,
                warm_residual_norm: warm_norm,
                cold_residual_norm: cold_norm,
                normalized_warm_residual: norm_warm,
                skipped_factorization: true,
                newton_iterations: 0,
            },
            projected_seed: Some(projected),
            try_zero_iter_exit: true,
            warm_newton_config,
        });
    }

    // MuJoCo-style cost guard: accept warmstart ONLY if it strictly beats cold zero impulse.
    if warm_norm < cold_norm {
        let mut warm_newton_config = newton_config;
        // Match the cold-start physical stopping threshold so starting near the
        // root does not tighten `rel_tol * ||F(x_0)||` past cold start's target.
        warm_newton_config.absolute_tolerance = target;
        Some(GuardEvaluation {
            receipt: WarmstartReceipt {
                disposition: WarmstartDisposition::Accepted,
                warm_residual_norm: warm_norm,
                cold_residual_norm: cold_norm,
                normalized_warm_residual: norm_warm,
                skipped_factorization: false,
                newton_iterations: 0,
            },
            projected_seed: Some(projected),
            try_zero_iter_exit: false,
            warm_newton_config,
        })
    } else {
        Some(GuardEvaluation {
            receipt: WarmstartReceipt {
                disposition: WarmstartDisposition::RejectedWorseThanCold,
                warm_residual_norm: warm_norm,
                cold_residual_norm: cold_norm,
                normalized_warm_residual: norm_warm,
                skipped_factorization: false,
                newton_iterations: 0,
            },
            projected_seed: None,
            try_zero_iter_exit: false,
            warm_newton_config: newton_config,
        })
    }
}

/// Build a zero-iteration [`NewtonReport`] for an admitted `ZeroIterOptimal` solve.
pub(super) fn zero_iter_newton_report(residual_norm: f64) -> NewtonReport {
    NewtonReport {
        iterations: 0,
        residual_norm,
        converged: true,
        history: Vec::new(),
        diagnosis: None,
    }
}

/// Solve simultaneous circular Signorini-Coulomb contacts with explicit,
/// retry-pure cost-guarded warmstart and optional zero-iteration early exit.
pub fn solve_frictional_contacts_warmstarted(
    contacts: &[FrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    warmstart: &WarmstartState,
    options: WarmstartOptions,
    cancelled: impl FnMut() -> bool,
) -> Result<WarmstartedFrictionalContactResult, FrictionalContactError> {
    let mut workspace = FrictionalContactWorkspace::default();
    solve_frictional_contacts_warmstarted_in_workspace(
        contacts,
        None,
        delassus,
        config,
        warmstart,
        options,
        &mut workspace,
        cancelled,
    )
}

/// Workspace-reusing warmstarted simultaneous Signorini-Coulomb solve with
/// optional tangential/spin contact surface velocities (`surfacevel[3]`).
#[allow(clippy::too_many_arguments)]
pub fn solve_frictional_contacts_warmstarted_in_workspace(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    warmstart: &WarmstartState,
    options: WarmstartOptions,
    workspace: &mut FrictionalContactWorkspace,
    mut cancelled: impl FnMut() -> bool,
) -> Result<WarmstartedFrictionalContactResult, FrictionalContactError> {
    let (result, receipt) = solve_in_scratch_with_warmstart(
        contacts,
        surface_velocities,
        delassus,
        config,
        Some((warmstart, options)),
        &mut workspace.inner,
        &mut cancelled,
    )?;
    workspace.contact_capacity = workspace.contact_capacity.max(contacts.len());
    let next_warmstart = WarmstartState::from_result(contacts, &result);
    Ok(WarmstartedFrictionalContactResult {
        result,
        warmstart: receipt,
        next_warmstart,
    })
}

/// Connected-island decomposition paired with per-island dynamic `inertia_scale`
/// and retry-pure cost-guarded warmstart / zero-iteration early exit.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn solve_frictional_contact_islands_warmstarted(
    contacts: &[FrictionalContact],
    surface_velocities: Option<&[[f64; 3]]>,
    delassus: &[f64],
    config: FrictionalContactConfig,
    inertia: IslandInertia<'_>,
    warmstart: &WarmstartState,
    options: WarmstartOptions,
    workspace: &mut FrictionalContactWorkspace,
    mut cancelled: impl FnMut() -> bool,
) -> Result<WarmstartedIslandsResult, FrictionalContactError> {
    use FrictionalContactError as E;
    poll(&mut cancelled)?;
    validate_config(config)?;
    let n = contacts.len();
    if let Some(svs) = surface_velocities {
        if svs.len() != n {
            return Err(E::Invalid("surface velocity count mismatch"));
        }
        for &sv in svs {
            super::surfacevel::validate_surface_velocity(sv)?;
        }
    }
    let d = n
        .checked_mul(3)
        .ok_or(E::Invalid("contact count overflow"))?;
    if d.checked_mul(d) != Some(delassus.len()) || delassus.iter().any(|v| !v.is_finite()) {
        return Err(E::Invalid("mobility shape or finite entries"));
    }
    let mut ids: Vec<u64> = contacts.iter().map(|c| c.id).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(E::Invalid("duplicate contact ID"));
    }
    let mut groups = connected_contact_islands(n, delassus)?;
    groups.sort_unstable_by_key(|group| {
        group
            .iter()
            .map(|&idx| contacts[idx].id)
            .min()
            .unwrap_or(u64::MAX)
    });
    match inertia {
        IslandInertia::Unscaled | IslandInertia::FromMobility => {}
        IslandInertia::FromDofDiagonal {
            dof_inertia_diagonal,
            contact_dofs,
        } => {
            if contact_dofs.len() != n
                || dof_inertia_diagonal
                    .iter()
                    .any(|m| !m.is_finite() || *m < 0.0)
            {
                return Err(E::Invalid(
                    "valid nonnegative DOF inertia diagonal and per-contact DOF map required",
                ));
            }
            for &dofs in contact_dofs {
                if dofs.iter().any(|&dof| dof >= dof_inertia_diagonal.len()) {
                    return Err(E::Invalid("contact DOF index out of bounds"));
                }
            }
        }
        IslandInertia::PerIslandDiagonal(diags) => {
            if diags.len() != groups.len() {
                return Err(E::Invalid("per-island inertia diagonal count mismatch"));
            }
        }
    }
    for group in &groups {
        poll(&mut cancelled)?;
        if group.len() > config.maximum_contacts {
            return Err(E::ContactBudgetExceeded {
                demand: group.len(),
                budget: config.maximum_contacts,
            });
        }
    }

    let mut impulses = vec![[0.0; 3]; n];
    let mut relative_velocities_after = vec![[0.0; 3]; n];
    let mut normal_targets = vec![0.0; n];
    let mut active_indices = Vec::new();
    let mut total_work = Dd::ZERO;
    let mut total_body_work = Dd::ZERO;
    let mut total_source_work = Dd::ZERO;
    let mut total_normal_work = Dd::ZERO;
    let mut total_tangential_slip_work = Dd::ZERO;
    let mut residuals = super::FrictionalContactResiduals::default();
    let mut normalized_residuals = super::FrictionalContactResiduals::default();
    let mut total_evaluations = 0usize;
    let mut islands = Vec::with_capacity(groups.len());
    let mut island_warmstarts = Vec::with_capacity(groups.len());
    let mut next_warmstart = WarmstartState::new();
    let mut dof_scratch = Vec::new();
    let mut island_svels = Vec::new();

    for (slot, group) in groups.into_iter().enumerate() {
        poll(&mut cancelled)?;
        let k = group.len();
        workspace.island_contacts.clear();
        for &orig in &group {
            workspace.island_contacts.push(contacts[orig]);
        }
        workspace.island_delassus.clear();
        workspace.island_delassus.reserve(9 * k * k);
        for &oi in &group {
            for a in 0..3 {
                let row_base = (3 * oi + a) * d;
                for &oj in &group {
                    let col_base = row_base + 3 * oj;
                    workspace
                        .island_delassus
                        .extend_from_slice(&delassus[col_base..col_base + 3]);
                }
            }
        }
        let mut island_config = config;
        match inertia {
            IslandInertia::Unscaled => {}
            IslandInertia::FromMobility => {
                let scale = mobility_inertia_scale_with_floor(
                    &workspace.island_delassus,
                    k,
                    config.inertia_trace_floor,
                )
                .ok_or(E::Invalid("finite positive normal mobility diagonal required"))?;
                island_config.inertia_scale = Some(scale);
            }
            IslandInertia::FromDofDiagonal {
                dof_inertia_diagonal,
                contact_dofs,
            } => {
                dof_scratch.clear();
                for &orig in &group {
                    dof_scratch.extend_from_slice(contact_dofs[orig]);
                }
                dof_scratch.sort_unstable();
                dof_scratch.dedup();
                let mut trace = Dd::ZERO;
                for &dof in &dof_scratch {
                    trace = trace + Dd::from_f64(dof_inertia_diagonal[dof]);
                    if !trace.hi.is_finite() || !trace.lo.is_finite() {
                        return Err(E::Invalid("island inertia trace overflow"));
                    }
                }
                let scale = config
                    .inertia_trace_floor
                    .scale_from_trace(trace.to_f64())
                    .ok_or(E::Invalid("island inertia scale out of range"))?;
                island_config.inertia_scale = Some(scale);
            }
            IslandInertia::PerIslandDiagonal(diags) => {
                island_config.inertia_scale = Some(island_inertia_scale_with_floor(
                    diags[slot],
                    config.inertia_trace_floor,
                )?);
            }
        }
        let island_surface = match surface_velocities {
            None => None,
            Some(svs) => {
                island_svels.clear();
                let mut any_nonzero = false;
                for &orig in &group {
                    let sv = svs[orig];
                    if sv != [0.0; 3] {
                        any_nonzero = true;
                    }
                    island_svels.push(sv);
                }
                any_nonzero.then_some(island_svels.as_slice())
            }
        };
        let (report, ws_receipt) = solve_in_scratch_with_warmstart(
            &workspace.island_contacts,
            island_surface,
            &workspace.island_delassus,
            island_config,
            Some((warmstart, options)),
            &mut workspace.inner,
            &mut cancelled,
        )?;
        let scale = report.inertia_scale;
        for (local, &orig) in group.iter().enumerate() {
            impulses[orig] = report.impulses[local];
            relative_velocities_after[orig] = report.relative_velocities_after[local];
            normal_targets[orig] = report.normal_targets[local];
        }
        for &local_active in &report.active_indices {
            let orig = group[local_active];
            active_indices.push(orig);
            let imp = report.impulses[local_active];
            if imp[0].is_finite() && imp[0] > 0.0 && imp[1].is_finite() && imp[2].is_finite() {
                next_warmstart.insert(contacts[orig].id, imp);
            }
        }
        total_work = total_work + Dd::from_f64(report.relative_work);
        total_body_work = total_body_work + Dd::from_f64(report.body_relative_work_j);
        total_source_work = total_source_work + Dd::from_f64(report.surface_drive_work_j);
        total_normal_work = total_normal_work + Dd::from_f64(report.normal_relative_work_j);
        total_tangential_slip_work =
            total_tangential_slip_work + Dd::from_f64(report.tangential_slip_work_j);
        residuals = residuals.componentwise_max(report.residuals);
        normalized_residuals =
            normalized_residuals.componentwise_max(report.residuals.normalized(scale));
        total_evaluations = total_evaluations.saturating_add(report.evaluations);
        workspace.contact_capacity = workspace.contact_capacity.max(k);
        islands.push(FrictionalIslandReport {
            contact_indices: group,
            inertia_scale: scale,
            result: report,
        });
        island_warmstarts.push(ws_receipt);
    }

    active_indices.sort_unstable_by_key(|&i| contacts[i].id);
    let relative_work = total_work.to_f64();
    let body_relative_work_j = total_body_work.to_f64();
    let surface_drive_work_j = total_source_work.to_f64();
    let normal_relative_work_j = total_normal_work.to_f64();
    let tangential_slip_work_j = total_tangential_slip_work.to_f64();
    if ![
        relative_work,
        body_relative_work_j,
        surface_drive_work_j,
        normal_relative_work_j,
        tangential_slip_work_j,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(E::NonFinite);
    }

    Ok(WarmstartedIslandsResult {
        islands_result: FrictionalIslandsResult {
            islands,
            impulses,
            relative_velocities_after,
            normal_targets,
            active_indices,
            relative_work,
            body_relative_work_j,
            surface_drive_work_j,
            normal_relative_work_j,
            tangential_slip_work_j,
            dissipated_energy: (-relative_work).max(0.0),
            passivity_residual: relative_work.max(0.0),
            residuals,
            normalized_residuals,
            total_evaluations,
        },
        island_warmstarts,
        next_warmstart,
    })
}

/// Solve anisotropic elliptic frictional contacts (including exact-zero
/// single-axis friction `mu = [mu_drive, 0.0]` for mecanum/omni rollers) with
/// explicit caller-owned [`WarmstartState`] update.
///
/// Delegates the coupled solve directly to the verified
/// [`solve_elliptic_frictional_contacts`] owner without modifying `elliptic.rs`.
pub fn solve_elliptic_frictional_contacts_warmstarted(
    contacts: &[EllipticFrictionalContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    _warmstart: &WarmstartState,
    cancelled: impl FnMut() -> bool,
) -> Result<WarmstartedEllipticResult, EllipticFrictionalContactError> {
    let result = solve_elliptic_frictional_contacts(contacts, delassus, config, cancelled)?;
    let mut next_warmstart = WarmstartState::new();
    for &idx in &result.active_indices {
        let imp = result.impulses[idx];
        if imp[0].is_finite() && imp[0] > 0.0 && imp[1].is_finite() && imp[2].is_finite() {
            next_warmstart.insert(contacts[idx].id, imp);
        }
    }
    let newton_iterations = result
        .transformed
        .nonlinear
        .as_ref()
        .map_or(0, |r| r.iterations);
    let receipt = WarmstartReceipt {
        disposition: WarmstartDisposition::NoWarmstart,
        warm_residual_norm: result
            .transformed
            .nonlinear
            .as_ref()
            .map_or(0.0, |r| r.residual_norm),
        cold_residual_norm: result
            .transformed
            .nonlinear
            .as_ref()
            .map_or(0.0, |r| r.residual_norm),
        normalized_warm_residual: result.transformed.inertia_scale
            * result
                .transformed
                .nonlinear
                .as_ref()
                .map_or(0.0, |r| r.residual_norm),
        skipped_factorization: result.active_indices.is_empty(),
        newton_iterations,
    };
    Ok(WarmstartedEllipticResult {
        result,
        warmstart: receipt,
        next_warmstart,
    })
}
