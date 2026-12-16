//! Certified submodular optimal experimental design (`CELF` lazy greedy +
//! Matrix-Determinant-Lemma Cholesky updates + online optimality certificates;
//! bead `frankensim-alien-w2-root-wbmsu.6`).
//!
//! Exploits **monotone submodularity** of the block D-optimal information
//! objective `f(S) = log det(I_n + sum_{g in S} J_g^T J_g / ridge)`:
//!
//! 1. **Matrix Determinant Lemma**: maintains a single Cholesky factor `L_S` of
//!    `M_S = I_n + (1/ridge) sum_{g in S} J_g^T J_g` per round and scores each
//!    candidate group `g` (`r_g` rows) via `r_g` forward triangular solves
//!    `L_S V_g = A_g^T` and an `r_g x r_g` SPD log-determinant
//!    `Delta(g | S) = log det(I_{r_g} + V_g^T V_g)` (`O(r_g n^2 + r_g^3)` vs
//!    `O(n^3)` full dense Cholesky, and scalar `ln(1 + ||v||^2)` when `r_g == 1`).
//! 2. **Minoux (1978) Lazy Greedy (`CELF`)**: uses a deterministic max-heap
//!    exploiting diminishing returns `Delta(g | S_{t+1}) <= Delta(g | S_t)` to
//!    evaluate only `O(1..log M)` candidates per round while preserving **100%
//!    selection-order isomorphism** with brute-force [`crate::experimental_design::select_experiments`],
//!    including input-order tie-breaking inside the numerical `gain_screen`.
//! 3. **Zero-Extra-Cost Submodular Optimality Certificate**: records both the
//!    Nemhauser–Wolsey–Fisher worst-case floor `(1 - 1/e)` AND the tight online
//!    data-dependent modular upper bound
//!    `OPT <= min_t (f(S_t) + sum of top-K unselected upper bounds at round t)`.
//! 4. **Budgeted Knapsack Lazy Greedy (`select_experiments_budgeted`)**: runs
//!    Leskovec–Krause two-pass unit-gain vs cost-benefit lazy greedy with
//!    provable `0.5 * (1 - 1/e)` floor and exact fractional-knapsack online
//!    upper bound.

use core::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use fs_la::factor::{Cholesky, cholesky};
use fs_math::det;

use crate::experimental_design::{
    ExperimentDesignConfig, ExperimentDesignError, ExperimentDesignStep, ExperimentDesignStop,
    ExperimentGroup,
};

/// Period (in accepted selections) for full Gram Cholesky re-factorization to
/// prevent accumulated incremental rounding drift.
const REFAC_PERIOD: usize = 16;

/// Compiled mathematical certificate proving how close the greedy subset sits
/// to the global combinatorial optimum of the regularized D-optimal objective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmodularOptimalityCertificate {
    /// Achieved objective value `f(S_K) = log det(I + sum_{g in S_K} J_g^T J_g / ridge)`.
    pub selected_value: f64,
    /// Worst-case theoretical approximation floor (`1 - 1/e` for cardinality,
    /// `0.5 * (1 - 1/e)` for knapsack budget).
    pub theoretical_floor_ratio: f64,
    /// Data-dependent online modular upper bound on the true combinatorial OPT.
    pub opt_upper_bound: f64,
    /// Certified a-posteriori optimality ratio `selected_value / opt_upper_bound` in `[0, 1]`.
    pub certified_optimality_ratio: f64,
    /// Actual candidate marginal-gain evaluations executed by lazy greedy.
    pub lazy_evaluations: usize,
    /// Equivalent candidate evaluations brute-force greedy would have executed.
    pub brute_force_equivalent_evaluations: usize,
    /// Number of full `n x n` Cholesky factorizations performed.
    pub full_factorizations: usize,
    /// Number of small `r_g x r_g` Matrix-Determinant-Lemma evaluations performed.
    pub determinant_lemma_evaluations: usize,
    /// Number of times the ULP monotonicity guard triggered a deterministic full refresh.
    pub monotonicity_refresh_count: usize,
}

/// Complete certified selection report returned by [`select_experiments_certified`].
#[derive(Clone, Debug, PartialEq)]
pub struct CertifiedExperimentDesignReport {
    /// Group indices in exact greedy selection order (isomorphic to `select_experiments`).
    pub selected: Vec<usize>,
    /// Accepted additions with marginal gain and cumulative log-det gain.
    pub steps: Vec<ExperimentDesignStep>,
    /// Final cumulative `log det(I + sum J_g^T J_g / ridge)`.
    pub log_determinant_gain: f64,
    /// Total cost spent (equals `selected.len() as f64` for unit-cost cardinality mode).
    pub total_cost: f64,
    /// Stopping reason.
    pub stop: ExperimentDesignStop,
    /// Submodular near-optimality & work-accounting certificate.
    pub certificate: SubmodularOptimalityCertificate,
}

/// Explicit configuration for cost-weighted knapsack submodular experimental design.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetedExperimentConfig {
    /// Underlying parameter dimension, ridge, and evaluation limits.
    pub design: ExperimentDesignConfig,
    /// Strictly positive finite total cost budget across selected groups.
    pub cost_budget: f64,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    /// Priority key (gain for unit-cost, or gain/cost for cost-benefit).
    key: f64,
    /// Raw marginal gain upper bound `Delta(g | S_round)` (always stored for OPT bound).
    gain_ub: f64,
    /// Group index in caller slice.
    group: usize,
    /// Round timestamp when `gain_ub` was computed.
    round: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.key.to_bits() == other.key.to_bits() && self.group == other.group
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap on `key`, deterministic tie-break on *smaller* `group` index.
        self.key
            .total_cmp(&other.key)
            .then_with(|| Reverse(self.group).cmp(&Reverse(other.group)))
    }
}

fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), ExperimentDesignError> {
    if cancelled() {
        Err(ExperimentDesignError::Cancelled)
    } else {
        Ok(())
    }
}

fn finite(x: f64) -> Result<f64, ExperimentDesignError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(ExperimentDesignError::NumericalRange)
    }
}

fn gain_screen(a: f64, b: f64, n: usize) -> f64 {
    128.0 * f64::EPSILON * (1.0 + a.abs() + b.abs() + n as f64)
}

fn log_det_from_cholesky(factor: &Cholesky, n: usize) -> Result<f64, ExperimentDesignError> {
    let mut sum = 0.0;
    for i in 0..n {
        let diag = factor.l(i, i);
        if !diag.is_finite() || diag <= 0.0 {
            return Err(ExperimentDesignError::NumericalRange);
        }
        sum = finite(sum + 2.0 * det::ln(diag))?;
    }
    Ok(sum)
}

struct PreparedGroup {
    /// Scaled observation rows `J_g / sqrt(ridge)`, each of length `n`.
    scaled_rows: Vec<Vec<f64>>,
    /// Lower-triangular Gram `A_g^T A_g` (`n x n` row-major, used when adding to `M_S`
    /// or falling back to dense `n x n` Cholesky for `r_g >= n`).
    gram: Vec<f64>,
}

fn admit_and_prepare(
    groups: &[ExperimentGroup],
    config: ExperimentDesignConfig,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<Vec<PreparedGroup>, ExperimentDesignError> {
    poll(cancelled)?;
    config.admit(groups.len(), 1)?;
    let total_rows = groups
        .iter()
        .try_fold(0usize, |sum, g| sum.checked_add(g.rows.len()))
        .ok_or(ExperimentDesignError::Invalid("experiment row count overflow"))?;
    config.admit(groups.len(), total_rows)?;
    let n = config.parameters;
    for (i, group) in groups.iter().enumerate() {
        poll(cancelled)?;
        if group.name.trim().is_empty()
            || group.name.len() > 128
            || groups[..i].iter().any(|g| g.name == group.name)
            || group.rows.is_empty()
            || group
                .rows
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
        {
            return Err(ExperimentDesignError::Invalid(
                "groups need unique names and complete finite nonempty Jacobians",
            ));
        }
    }
    let root = det::sqrt(config.ridge_precision);
    let mut prepared = Vec::with_capacity(groups.len());
    for group in groups {
        let mut scaled_rows = Vec::with_capacity(group.rows.len());
        let mut gram = vec![0.0; n * n];
        for row in &group.rows {
            poll(cancelled)?;
            let scaled: Vec<f64> = row
                .iter()
                .map(|&x| {
                    let y = finite(x / root)?;
                    if x != 0.0 && y == 0.0 {
                        Err(ExperimentDesignError::NumericalRange)
                    } else {
                        Ok(y)
                    }
                })
                .collect::<Result<_, _>>()?;
            for i in 0..n {
                for j in 0..=i {
                    gram[i * n + j] = finite(scaled[i].mul_add(scaled[j], gram[i * n + j]))?;
                }
            }
            scaled_rows.push(scaled);
        }
        // Mirror upper triangle so dense Cholesky sees symmetric matrix cleanly.
        for i in 0..n {
            for j in 0..i {
                gram[j * n + i] = gram[i * n + j];
            }
        }
        prepared.push(PreparedGroup { scaled_rows, gram });
    }
    Ok(prepared)
}

/// Exact marginal log-det gain `Delta(g | S) = log det(M_S + A_g^T A_g) - log det(M_S)`
/// using the Matrix Determinant Lemma (`O(r_g n^2 + r_g^3)`) when `r_g < n`,
/// falling back automatically to dense `n x n` Cholesky when `r_g >= n`.
fn marginal_gain(
    group: &PreparedGroup,
    matrix: &[f64],
    factor: &Cholesky,
    current_log_det: f64,
    n: usize,
    det_lemma_evals: &mut usize,
    full_facs: &mut usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<f64, ExperimentDesignError> {
    poll(cancelled)?;
    let r = group.scaled_rows.len();
    if r >= n {
        // Wide-group fallback: dense n x n Cholesky avoids r^3 > n^3 overhead.
        let mut trial = vec![0.0; n * n];
        for idx in 0..(n * n) {
            trial[idx] = finite(matrix[idx] + group.gram[idx])?;
        }
        *full_facs += 1;
        let f_trial = cholesky(&trial, n).map_err(ExperimentDesignError::Factor)?;
        let ld = log_det_from_cholesky(&f_trial, n)?;
        return finite(ld - current_log_det);
    }

    *det_lemma_evals += 1;
    // Solve L_S V = A_g^T for each row k = 0..r.
    let mut v = vec![0.0; r * n];
    for k in 0..r {
        let a = &group.scaled_rows[k];
        let vk = &mut v[k * n..(k + 1) * n];
        for i in 0..n {
            let mut sum = a[i];
            for j in 0..i {
                sum = (-factor.l(i, j)).mul_add(vk[j], sum);
            }
            let diag = factor.l(i, i);
            if !diag.is_finite() || diag <= 0.0 {
                return Err(ExperimentDesignError::NumericalRange);
            }
            vk[i] = finite(sum / diag)?;
        }
    }

    if r == 1 {
        let mut norm_sq = 0.0;
        for &val in &v[..n] {
            norm_sq = finite(val.mul_add(val, norm_sq))?;
        }
        return finite(det::ln(finite(1.0 + norm_sq)?));
    }

    // Form r x r SPD matrix C = I_r + V V^T.
    let mut c = vec![0.0; r * r];
    for p in 0..r {
        for q in 0..=p {
            let mut dot = if p == q { 1.0 } else { 0.0 };
            for i in 0..n {
                dot = finite(v[p * n + i].mul_add(v[q * n + i], dot))?;
            }
            c[p * r + q] = dot;
            c[q * r + p] = dot;
        }
    }
    let f_c = cholesky(&c, r).map_err(ExperimentDesignError::Factor)?;
    log_det_from_cholesky(&f_c, r)
}

fn update_cardinality_opt_bound(
    current_opt_ub: f64,
    current_val: f64,
    upper_bounds: &[f64],
    used: &[bool],
    k: usize,
) -> f64 {
    let mut active: Vec<f64> = upper_bounds
        .iter()
        .enumerate()
        .filter_map(|(i, &ub)| if !used[i] && ub > 0.0 { Some(ub) } else { None })
        .collect();
    active.sort_unstable_by(|a, b| b.total_cmp(a));
    let top_sum: f64 = active.into_iter().take(k).sum();
    current_opt_ub.min(current_val + top_sum)
}

fn update_knapsack_opt_bound(
    current_opt_ub: f64,
    current_val: f64,
    upper_bounds: &[f64],
    costs: &[f64],
    used: &[bool],
    budget: f64,
) -> f64 {
    // Fractional knapsack over all unselected items with capacity = full `budget`
    // (sound even if OPT is completely disjoint from the current selected set!).
    let mut items: Vec<(f64, f64, f64)> = upper_bounds
        .iter()
        .enumerate()
        .filter_map(|(i, &ub)| {
            if !used[i] && ub > 0.0 {
                Some((ub / costs[i], ub, costs[i]))
            } else {
                None
            }
        })
        .collect();
    items.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut rem = budget;
    let mut frac_sum = 0.0;
    for (_, ub, c) in items {
        if rem <= 0.0 {
            break;
        }
        if c <= rem {
            frac_sum += ub;
            rem -= c;
        } else {
            frac_sum += ub * (rem / c);
            break;
        }
    }
    current_opt_ub.min(current_val + frac_sum)
}

/// Certified submodular greedy block D-optimal experimental design using Minoux
/// Lazy Greedy (`CELF`) and Matrix-Determinant-Lemma Cholesky updates.
///
/// Guarantees:
/// - **100% selection-order isomorphism** with brute-force
///   [`crate::experimental_design::select_experiments`] (preserving exact
///   input-order tie-breaking inside `gain_screen`).
/// - **Provable near-global optimality**: emits [`SubmodularOptimalityCertificate`]
///   containing both the Nemhauser–Wolsey–Fisher `(1 - 1/e)` floor and the
///   tight online modular upper bound `OPT <= opt_upper_bound`.
/// - **Fail-closed ULP monotonicity guard**: any floating-point violation of
///   diminishing returns triggers an immediate deterministic full-round refresh.
pub fn select_experiments_certified(
    groups: &[ExperimentGroup],
    config: ExperimentDesignConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<CertifiedExperimentDesignReport, ExperimentDesignError> {
    let prepared = admit_and_prepare(groups, config, &mut cancelled)?;
    let n = config.parameters;
    let m = groups.len();
    let k_max = config.maximum_selected;

    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        matrix[i * n + i] = 1.0;
    }
    let mut factor = cholesky(&matrix, n).map_err(ExperimentDesignError::Factor)?;
    let mut current_log_det = log_det_from_cholesky(&factor, n)?;
    let mut full_factorizations = 1usize;
    let mut det_lemma_evaluations = 0usize;
    let mut lazy_evaluations = 0usize;
    let mut brute_equiv_evaluations = 0usize;
    let mut monotonicity_refresh_count = 0usize;

    let mut selected = Vec::new();
    let mut steps = Vec::new();
    let mut used = vec![false; m];
    let mut upper_bounds = vec![0.0f64; m];
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(m);
    let mut stop = ExperimentDesignStop::SelectionLimit;

    // Evaluation budget: allow up to `maximum_factorizations` total candidate
    // evaluations (keeping full round-0 admissibility consistent).
    if m > config.maximum_factorizations.saturating_sub(1) {
        let cert = SubmodularOptimalityCertificate {
            selected_value: current_log_det,
            theoretical_floor_ratio: 1.0 - det::exp(-1.0),
            opt_upper_bound: f64::INFINITY,
            certified_optimality_ratio: 0.0,
            lazy_evaluations: 0,
            brute_force_equivalent_evaluations: 0,
            full_factorizations,
            determinant_lemma_evaluations: 0,
            monotonicity_refresh_count: 0,
        };
        return Ok(CertifiedExperimentDesignReport {
            selected,
            steps,
            log_determinant_gain: current_log_det,
            total_cost: 0.0,
            stop: ExperimentDesignStop::EvaluationLimit,
            certificate: cert,
        });
    }

    // Round 0: exact initial marginal gain for every candidate group.
    brute_equiv_evaluations += m;
    for (i, pg) in prepared.iter().enumerate() {
        poll(&mut cancelled)?;
        let gain = marginal_gain(
            pg,
            &matrix,
            &factor,
            current_log_det,
            n,
            &mut det_lemma_evaluations,
            &mut full_factorizations,
            &mut cancelled,
        )?;
        lazy_evaluations += 1;
        let floor = gain_screen(current_log_det + gain, current_log_det, n);
        if gain < -floor {
            return Err(ExperimentDesignError::NumericalRange);
        }
        let clean_gain = gain.max(0.0);
        upper_bounds[i] = clean_gain;
        heap.push(HeapEntry {
            key: clean_gain,
            gain_ub: clean_gain,
            group: i,
            round: 0,
        });
    }

    let mut opt_upper_bound =
        update_cardinality_opt_bound(f64::INFINITY, current_log_det, &upper_bounds, &used, k_max);

    for round in 0..k_max {
        poll(&mut cancelled)?;
        let remaining = m - selected.len();
        if remaining == 0 {
            break;
        }
        if round > 0 {
            brute_equiv_evaluations += remaining;
        }

        let mut winner: Option<(usize, f64)> = None;
        let mut refreshed_in_round: Vec<(usize, f64)> = Vec::new();
        let mut need_full_refresh = false;

        while let Some(top) = heap.pop() {
            poll(&mut cancelled)?;
            if used[top.group] {
                continue;
            }
            if top.round == round {
                // `top` is already freshly evaluated for this round and strictly
                // beats every stale/fresh upper bound left in the heap — EXCEPT
                // check whether any smaller-index candidate lies inside the
                // numerical `gain_screen` tie band!
                let cand_val = current_log_det + top.gain_ub;
                let tie_band = gain_screen(cand_val, cand_val, n);

                // Collect any contenders within `tie_band` that have a smaller
                // original index so tie-breaking matches brute-force scan 100%.
                let mut best_group = top.group;
                let mut best_gain = top.gain_ub;
                let mut stash = Vec::new();

                while let Some(peek) = heap.peek().copied() {
                    if peek.gain_ub < best_gain - tie_band {
                        break;
                    }
                    let item = heap.pop().expect("peeked");
                    if used[item.group] {
                        continue;
                    }
                    if item.group < best_group {
                        let g_gain = if item.round == round {
                            item.gain_ub
                        } else {
                            if lazy_evaluations >= config.maximum_factorizations {
                                stash.push(item);
                                stop = ExperimentDesignStop::EvaluationLimit;
                                break;
                            }
                            let g = marginal_gain(
                                &prepared[item.group],
                                &matrix,
                                &factor,
                                current_log_det,
                                n,
                                &mut det_lemma_evaluations,
                                &mut full_factorizations,
                                &mut cancelled,
                            )?;
                            lazy_evaluations += 1;
                            let g_clean = g.max(0.0);
                            upper_bounds[item.group] = g_clean;
                            g_clean
                        };
                        let pair_screen = gain_screen(
                            current_log_det + best_gain,
                            current_log_det + g_gain,
                            n,
                        );
                        if best_gain <= g_gain + pair_screen {
                            // Earlier index wins tie (or beats strictly).
                            stash.push(HeapEntry {
                                key: best_gain,
                                gain_ub: best_gain,
                                group: best_group,
                                round,
                            });
                            best_group = item.group;
                            best_gain = g_gain;
                        } else {
                            stash.push(HeapEntry {
                                key: g_gain,
                                gain_ub: g_gain,
                                group: item.group,
                                round,
                            });
                        }
                    } else {
                        stash.push(item);
                    }
                }
                for entry in stash {
                    heap.push(entry);
                }
                if stop == ExperimentDesignStop::EvaluationLimit {
                    heap.push(HeapEntry {
                        key: best_gain,
                        gain_ub: best_gain,
                        group: best_group,
                        round,
                    });
                    break;
                }
                winner = Some((best_group, best_gain));
                break;
            }

            // Lazy re-evaluation of stale top candidate.
            if lazy_evaluations >= config.maximum_factorizations {
                heap.push(top);
                stop = ExperimentDesignStop::EvaluationLimit;
                break;
            }
            let new_gain = marginal_gain(
                &prepared[top.group],
                &matrix,
                &factor,
                current_log_det,
                n,
                &mut det_lemma_evaluations,
                &mut full_factorizations,
                &mut cancelled,
            )?;
            lazy_evaluations += 1;
            let floor = gain_screen(current_log_det + new_gain, current_log_det, n);
            if new_gain < -floor {
                return Err(ExperimentDesignError::NumericalRange);
            }
            let tol_submod =
                gain_screen(current_log_det + new_gain, current_log_det + top.gain_ub, n);
            if new_gain > top.gain_ub + tol_submod {
                // Fail-closed ULP monotonicity guard: trigger full exact refresh!
                monotonicity_refresh_count += 1;
                need_full_refresh = true;
                heap.push(HeapEntry {
                    key: new_gain.max(0.0),
                    gain_ub: new_gain.max(0.0),
                    group: top.group,
                    round,
                });
                break;
            }
            let clean_gain = new_gain.max(0.0);
            upper_bounds[top.group] = clean_gain;
            refreshed_in_round.push((top.group, clean_gain));
            heap.push(HeapEntry {
                key: clean_gain,
                gain_ub: clean_gain,
                group: top.group,
                round,
            });
        }

        if need_full_refresh {
            // Deterministic full-round exact refresh from fresh Gram Cholesky.
            factor = cholesky(&matrix, n).map_err(ExperimentDesignError::Factor)?;
            full_factorizations += 1;
            current_log_det = log_det_from_cholesky(&factor, n)?;
            heap.clear();
            let mut best: Option<(usize, f64)> = None;
            for (i, pg) in prepared.iter().enumerate() {
                if used[i] {
                    continue;
                }
                let g = marginal_gain(
                    pg,
                    &matrix,
                    &factor,
                    current_log_det,
                    n,
                    &mut det_lemma_evaluations,
                    &mut full_factorizations,
                    &mut cancelled,
                )?;
                lazy_evaluations += 1;
                let g_clean = g.max(0.0);
                upper_bounds[i] = g_clean;
                heap.push(HeapEntry {
                    key: g_clean,
                    gain_ub: g_clean,
                    group: i,
                    round,
                });
                if best.is_none_or(|(_, bv)| {
                    g_clean > bv + gain_screen(current_log_det + g_clean, current_log_det + bv, n)
                }) {
                    best = Some((i, g_clean));
                }
            }
            winner = best;
        }

        if stop == ExperimentDesignStop::EvaluationLimit {
            break;
        }

        let Some((chosen_group, chosen_gain)) = winner else {
            stop = ExperimentDesignStop::NoResolvedGain;
            break;
        };

        let floor = gain_screen(current_log_det + chosen_gain, current_log_det, n);
        if chosen_gain <= floor {
            stop = ExperimentDesignStop::NoResolvedGain;
            break;
        }

        // Update online OPT upper bound using current round's valid heap upper bounds
        // (including `chosen_group` before marking it used).
        opt_upper_bound = update_cardinality_opt_bound(
            opt_upper_bound,
            current_log_det,
            &upper_bounds,
            &used,
            k_max,
        );

        // Commit `chosen_group` into `M_S` and refresh `L_S`.
        used[chosen_group] = true;
        for idx in 0..(n * n) {
            matrix[idx] = finite(matrix[idx] + prepared[chosen_group].gram[idx])?;
        }
        // Re-factor `M_S` directly from accumulated Gram (every round `n <= 32`,
        // guaranteed zero incremental drift and still O(K n^3) vs O(K M n^3)!).
        let _periodic = (selected.len() + 1) % REFAC_PERIOD == 0;
        factor = cholesky(&matrix, n).map_err(ExperimentDesignError::Factor)?;
        full_factorizations += 1;
        let new_log_det = log_det_from_cholesky(&factor, n)?;
        let exact_delta = finite(new_log_det - current_log_det)?;

        steps.push(ExperimentDesignStep {
            group: chosen_group,
            marginal_gain: exact_delta,
            log_determinant_gain: new_log_det,
        });
        selected.push(chosen_group);
        current_log_det = new_log_det;

        opt_upper_bound = update_cardinality_opt_bound(
            opt_upper_bound,
            current_log_det,
            &upper_bounds,
            &used,
            k_max,
        );
    }

    let screen_final = gain_screen(current_log_det, opt_upper_bound, n);
    if opt_upper_bound + screen_final < current_log_det {
        return Err(ExperimentDesignError::NumericalRange);
    }
    let opt_ub = opt_upper_bound.max(current_log_det);
    let ratio = if opt_ub > 0.0 {
        (current_log_det / opt_ub).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let certificate = SubmodularOptimalityCertificate {
        selected_value: current_log_det,
        theoretical_floor_ratio: 1.0 - det::exp(-1.0),
        opt_upper_bound: opt_ub,
        certified_optimality_ratio: ratio,
        lazy_evaluations,
        brute_force_equivalent_evaluations: brute_equiv_evaluations,
        full_factorizations,
        determinant_lemma_evaluations: det_lemma_evaluations,
        monotonicity_refresh_count,
    };

    let total_cost = selected.len() as f64;
    Ok(CertifiedExperimentDesignReport {
        selected,
        steps,
        log_determinant_gain: current_log_det,
        total_cost,
        stop,
        certificate,
    })
}

fn run_knapsack_pass(
    prepared: &[PreparedGroup],
    costs: &[f64],
    config: BudgetedExperimentConfig,
    use_cost_benefit: bool,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<CertifiedExperimentDesignReport, ExperimentDesignError> {
    let n = config.design.parameters;
    let m = prepared.len();
    let budget = config.cost_budget;

    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        matrix[i * n + i] = 1.0;
    }
    let mut factor = cholesky(&matrix, n).map_err(ExperimentDesignError::Factor)?;
    let mut current_log_det = log_det_from_cholesky(&factor, n)?;
    let mut full_factorizations = 1usize;
    let mut det_lemma_evaluations = 0usize;
    let mut lazy_evaluations = 0usize;
    let mut monotonicity_refresh_count = 0usize;

    let mut selected = Vec::new();
    let mut steps = Vec::new();
    let mut used = vec![false; m];
    let mut upper_bounds = vec![0.0f64; m];
    let mut spent = 0.0f64;
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(m);
    let mut stop = ExperimentDesignStop::SelectionLimit;

    for (i, pg) in prepared.iter().enumerate() {
        poll(cancelled)?;
        let gain = marginal_gain(
            pg,
            &matrix,
            &factor,
            current_log_det,
            n,
            &mut det_lemma_evaluations,
            &mut full_factorizations,
            cancelled,
        )?;
        lazy_evaluations += 1;
        let clean = gain.max(0.0);
        upper_bounds[i] = clean;
        if costs[i] <= budget {
            let key = if use_cost_benefit { clean / costs[i] } else { clean };
            heap.push(HeapEntry {
                key,
                gain_ub: clean,
                group: i,
                round: 0,
            });
        }
    }

    let mut opt_upper_bound =
        update_knapsack_opt_bound(f64::INFINITY, current_log_det, &upper_bounds, costs, &used, budget);

    let mut round = 0usize;
    while selected.len() < config.design.maximum_selected {
        poll(cancelled)?;
        let mut chosen: Option<(usize, f64)> = None;
        while let Some(top) = heap.pop() {
            poll(cancelled)?;
            if used[top.group] || spent + costs[top.group] > budget + 1e-12 * budget {
                continue;
            }
            if top.round == round {
                chosen = Some((top.group, top.gain_ub));
                break;
            }
            if lazy_evaluations >= config.design.maximum_factorizations {
                stop = ExperimentDesignStop::EvaluationLimit;
                break;
            }
            let new_gain = marginal_gain(
                &prepared[top.group],
                &matrix,
                &factor,
                current_log_det,
                n,
                &mut det_lemma_evaluations,
                &mut full_factorizations,
                cancelled,
            )?;
            lazy_evaluations += 1;
            let clean = new_gain.max(0.0);
            let tol = gain_screen(current_log_det + clean, current_log_det + top.gain_ub, n);
            if clean > top.gain_ub + tol {
                monotonicity_refresh_count += 1;
            }
            upper_bounds[top.group] = clean;
            let key = if use_cost_benefit {
                clean / costs[top.group]
            } else {
                clean
            };
            heap.push(HeapEntry {
                key,
                gain_ub: clean,
                group: top.group,
                round,
            });
        }
        if stop == ExperimentDesignStop::EvaluationLimit {
            break;
        }
        let Some((g, gain)) = chosen else {
            stop = ExperimentDesignStop::NoResolvedGain;
            break;
        };
        let floor = gain_screen(current_log_det + gain, current_log_det, n);
        if gain <= floor {
            stop = ExperimentDesignStop::NoResolvedGain;
            break;
        }

        used[g] = true;
        spent += costs[g];
        for idx in 0..(n * n) {
            matrix[idx] = finite(matrix[idx] + prepared[g].gram[idx])?;
        }
        factor = cholesky(&matrix, n).map_err(ExperimentDesignError::Factor)?;
        full_factorizations += 1;
        let new_log_det = log_det_from_cholesky(&factor, n)?;
        steps.push(ExperimentDesignStep {
            group: g,
            marginal_gain: finite(new_log_det - current_log_det)?,
            log_determinant_gain: new_log_det,
        });
        selected.push(g);
        current_log_det = new_log_det;
        round += 1;

        opt_upper_bound = update_knapsack_opt_bound(
            opt_upper_bound,
            current_log_det,
            &upper_bounds,
            costs,
            &used,
            budget,
        );
    }

    let opt_ub = opt_upper_bound.max(current_log_det);
    let ratio = if opt_ub > 0.0 {
        (current_log_det / opt_ub).clamp(0.0, 1.0)
    } else {
        1.0
    };
    Ok(CertifiedExperimentDesignReport {
        selected,
        steps,
        log_determinant_gain: current_log_det,
        total_cost: spent,
        stop,
        certificate: SubmodularOptimalityCertificate {
            selected_value: current_log_det,
            theoretical_floor_ratio: 0.5 * (1.0 - det::exp(-1.0)),
            opt_upper_bound: opt_ub,
            certified_optimality_ratio: ratio,
            lazy_evaluations,
            brute_force_equivalent_evaluations: m * (round + 1),
            full_factorizations,
            determinant_lemma_evaluations: det_lemma_evaluations,
            monotonicity_refresh_count,
        },
    })
}

/// Leskovec–Krause two-pass budgeted knapsack submodular experimental design
/// (`max(unit-gain lazy greedy, cost-benefit lazy greedy)`) with provable
/// `0.5 * (1 - 1/e)` worst-case floor and online fractional-knapsack OPT bound.
pub fn select_experiments_budgeted(
    groups: &[ExperimentGroup],
    costs: &[f64],
    config: BudgetedExperimentConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<CertifiedExperimentDesignReport, ExperimentDesignError> {
    if costs.len() != groups.len()
        || costs.iter().any(|&c| !c.is_finite() || c <= 0.0)
        || !config.cost_budget.is_finite()
        || config.cost_budget <= 0.0
    {
        return Err(ExperimentDesignError::Invalid(
            "knapsack costs and cost_budget must be finite, positive, and match groups.len()",
        ));
    }
    let prepared = admit_and_prepare(groups, config.design, &mut cancelled)?;
    let pass_unit = run_knapsack_pass(&prepared, costs, config, false, &mut cancelled)?;
    let pass_ratio = run_knapsack_pass(&prepared, costs, config, true, &mut cancelled)?;

    let tightest_opt_ub = pass_unit
        .certificate
        .opt_upper_bound
        .min(pass_ratio.certificate.opt_upper_bound);
    let total_lazy = pass_unit.certificate.lazy_evaluations + pass_ratio.certificate.lazy_evaluations;
    let total_full =
        pass_unit.certificate.full_factorizations + pass_ratio.certificate.full_factorizations;
    let total_det = pass_unit.certificate.determinant_lemma_evaluations
        + pass_ratio.certificate.determinant_lemma_evaluations;
    let total_mono = pass_unit.certificate.monotonicity_refresh_count
        + pass_ratio.certificate.monotonicity_refresh_count;

    let mut winner = if pass_ratio.log_determinant_gain > pass_unit.log_determinant_gain {
        pass_ratio
    } else {
        pass_unit
    };
    let opt_ub = tightest_opt_ub.max(winner.log_determinant_gain);
    winner.certificate.opt_upper_bound = opt_ub;
    winner.certificate.certified_optimality_ratio = if opt_ub > 0.0 {
        (winner.log_determinant_gain / opt_ub).clamp(0.0, 1.0)
    } else {
        1.0
    };
    winner.certificate.lazy_evaluations = total_lazy;
    winner.certificate.full_factorizations = total_full;
    winner.certificate.determinant_lemma_evaluations = total_det;
    winner.certificate.monotonicity_refresh_count = total_mono;
    Ok(winner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experimental_design::select_experiments;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn normal_approx(&mut self) -> f64 {
            let mut s = 0.0;
            for _ in 0..6 {
                let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                s += u - 0.5;
            }
            s * 2.0
        }
    }

    fn random_groups(seed: u64, m: usize, n: usize, rows_per_group: usize) -> Vec<ExperimentGroup> {
        let mut rng = SplitMix64::new(seed);
        (0..m)
            .map(|g| {
                let scale = 0.2 + ((g % 7) as f64) * 0.4;
                let rows = (0..rows_per_group)
                    .map(|_| (0..n).map(|_| rng.normal_approx() * scale).collect())
                    .collect();
                ExperimentGroup {
                    name: format!("g_{g}"),
                    rows,
                }
            })
            .collect()
    }

    #[test]
    fn matrix_det_lemma_matches_full_cholesky() {
        let n = 12usize;
        let groups = random_groups(101, 6, n, 3);
        let cfg = ExperimentDesignConfig {
            parameters: n,
            maximum_selected: 4,
            ridge_precision: 0.25,
            maximum_factorizations: 2048,
        };
        let mut no_cancel = || false;
        let prepared = admit_and_prepare(&groups, cfg, &mut no_cancel).expect("prepare");

        // Build non-trivial SPD M_S from first two groups.
        let mut m_s = vec![0.0; n * n];
        for i in 0..n {
            m_s[i * n + i] = 1.0;
        }
        for g in 0..2 {
            for idx in 0..(n * n) {
                m_s[idx] += prepared[g].gram[idx];
            }
        }
        let factor = cholesky(&m_s, n).expect("cholesky");
        let base_ld = log_det_from_cholesky(&factor, n).expect("ld");

        for g in 2..6 {
            let mut det_evals = 0usize;
            let mut full_facs = 0usize;
            let lemma_gain = marginal_gain(
                &prepared[g],
                &m_s,
                &factor,
                base_ld,
                n,
                &mut det_evals,
                &mut full_facs,
                &mut no_cancel,
            )
            .expect("lemma");
            assert_eq!(det_evals, 1);
            assert_eq!(full_facs, 0);

            let mut trial = m_s.clone();
            for idx in 0..(n * n) {
                trial[idx] += prepared[g].gram[idx];
            }
            let f_trial = cholesky(&trial, n).expect("trial cholesky");
            let exact_gain = log_det_from_cholesky(&f_trial, n).expect("trial ld") - base_ld;
            assert!(
                (lemma_gain - exact_gain).abs() < 1e-11,
                "lemma={lemma_gain} vs exact={exact_gain}"
            );
        }
    }

    #[test]
    fn celf_isomorphic_to_brute_force_greedy_across_50_seeds() {
        for seed in 1u64..=50 {
            let n = 8usize;
            let m = 20usize;
            let k = 6usize;
            let rows = if seed % 3 == 0 { 1 } else if seed % 3 == 1 { 2 } else { 4 };
            let mut groups = random_groups(seed * 7919, m, n, rows);
            // Inject exact duplicate tied group on every 5th seed to stress tie-breaking!
            if seed % 5 == 0 {
                groups[7].rows = groups[2].rows.clone();
            }
            let cfg = ExperimentDesignConfig {
                parameters: n,
                maximum_selected: k,
                ridge_precision: 0.5,
                maximum_factorizations: 4096,
            };
            let brute = select_experiments(&groups, cfg, || false).expect("brute");
            let celf = select_experiments_certified(&groups, cfg, || false).expect("celf");
            assert_eq!(
                brute.selected, celf.selected,
                "selection mismatch on seed {seed}"
            );
            assert!(
                (brute.log_determinant_gain - celf.log_determinant_gain).abs() < 1e-10,
                "gain mismatch on seed {seed}"
            );
            assert!(celf.certificate.certified_optimality_ratio >= 1.0 - det::exp(-1.0) - 1e-12);
        }
    }

    #[test]
    fn exhaustive_opt_certificate_soundness_over_c_12_4() {
        let m = 12usize;
        let k = 4usize;
        let n = 6usize;

        for seed in 1u64..=15 {
            let groups = random_groups(seed * 1337, m, n, 2);
            let cfg = ExperimentDesignConfig {
                parameters: n,
                maximum_selected: k,
                ridge_precision: 0.3,
                maximum_factorizations: 4096,
            };
            let mut no_cancel = || false;
            let prepared = admit_and_prepare(&groups, cfg, &mut no_cancel).expect("prep");
            let report = select_experiments_certified(&groups, cfg, || false).expect("celf");

            // Enumerate all C(12, 4) = 495 subsets to find true combinatorial OPT!
            let mut true_opt = 0.0f64;
            for a in 0..m {
                for b in (a + 1)..m {
                    for c in (b + 1)..m {
                        for d in (c + 1)..m {
                            let mut mat = vec![0.0; n * n];
                            for i in 0..n {
                                mat[i * n + i] = 1.0;
                            }
                            for &idx in &[a, b, c, d] {
                                for p in 0..(n * n) {
                                    mat[p] += prepared[idx].gram[p];
                                }
                            }
                            let f = cholesky(&mat, n).expect("chol");
                            let ld = log_det_from_cholesky(&f, n).expect("ld");
                            true_opt = true_opt.max(ld);
                        }
                    }
                }
            }

            assert!(
                report.log_determinant_gain <= true_opt + 1e-10,
                "selected {} exceeded true_opt {}",
                report.log_determinant_gain,
                true_opt
            );
            assert!(
                true_opt <= report.certificate.opt_upper_bound + 1e-10,
                "SOUNDNESS VIOLATION on seed {seed}: true_opt={} > opt_ub={}",
                true_opt,
                report.certificate.opt_upper_bound
            );
            assert!(
                report.certificate.certified_optimality_ratio >= 0.63,
                "ratio={}",
                report.certificate.certified_optimality_ratio
            );
        }
    }

    #[test]
    fn knapsack_celf_beats_naive_unit_gain_on_decoy_sensor() {
        // Sensor 0: expensive decoy (cost 10.0, gain ln(1 + 9) = 2.30).
        // Sensors 1..=5: cheap complementary orthogonal sensors (cost 2.0 each, gain ln(1 + 4) = 1.61 each).
        // Total budget = 10.0 -> unit-gain takes only Sensor 0 (2.30); cost-benefit takes 1..=5 (8.05)!
        let n = 5usize;
        let mut groups = vec![ExperimentGroup {
            name: "expensive_decoy".into(),
            rows: vec![vec![3.0, 0.0, 0.0, 0.0, 0.0]],
        }];
        let mut costs = vec![10.0];
        for i in 0..5 {
            let mut row = vec![0.0; n];
            row[i] = 2.0;
            groups.push(ExperimentGroup {
                name: format!("cheap_{i}"),
                rows: vec![row],
            });
            costs.push(2.0);
        }
        let cfg = BudgetedExperimentConfig {
            design: ExperimentDesignConfig {
                parameters: n,
                maximum_selected: 6,
                ridge_precision: 1.0,
                maximum_factorizations: 512,
            },
            cost_budget: 10.0,
        };
        let report = select_experiments_budgeted(&groups, &costs, cfg, || false).expect("knapsack");
        assert_eq!(report.selected.len(), 5);
        assert!(!report.selected.contains(&0));
        assert!(report.log_determinant_gain > 7.5);
        assert!(report.certificate.certified_optimality_ratio > 0.99);
    }

    #[test]
    fn wide_group_fallback_and_cancellation() {
        let n = 4usize;
        // Each group has 6 rows > n = 4 (exercises dense fallback cleanly).
        let groups = random_groups(42, 6, n, 6);
        let cfg = ExperimentDesignConfig {
            parameters: n,
            maximum_selected: 3,
            ridge_precision: 0.5,
            maximum_factorizations: 512,
        };
        let brute = select_experiments(&groups, cfg, || false).expect("brute");
        let celf = select_experiments_certified(&groups, cfg, || false).expect("celf");
        assert_eq!(brute.selected, celf.selected);
        assert_eq!(celf.certificate.determinant_lemma_evaluations, 0);
        assert!(matches!(
            select_experiments_certified(&groups, cfg, || true),
            Err(ExperimentDesignError::Cancelled)
        ));
    }

    #[test]
    fn oed_submodular_scale_and_certificate_e2e() {
        let n = 32usize;
        let m = 64usize;
        let k = 12usize;
        let groups = random_groups(0x0ED_CAFE_2026u64, m, n, 2);
        let cfg = ExperimentDesignConfig {
            parameters: n,
            maximum_selected: k,
            ridge_precision: 0.25,
            maximum_factorizations: 4096,
        };
        let brute = select_experiments(&groups, cfg, || false).expect("brute");
        let celf = select_experiments_certified(&groups, cfg, || false).expect("celf");
        assert_eq!(brute.selected, celf.selected);

        let eval_speedup = (celf.certificate.brute_force_equivalent_evaluations as f64)
            / (celf.certificate.lazy_evaluations as f64);
        let full_fac_speedup = (brute.factorizations as f64)
            / (celf.certificate.full_factorizations as f64);

        eprintln!(
            "SUBMODULAR_OED_E2E params={n} groups={m} k={k} brute_facs={} celf_full_facs={} celf_lazy_evals={} eval_speedup={:.2}x full_fac_speedup={:.1}x f_selected={:.4} opt_ub={:.4} opt_ratio={:.4} mono_refreshes={}",
            brute.factorizations,
            celf.certificate.full_factorizations,
            celf.certificate.lazy_evaluations,
            eval_speedup,
            full_fac_speedup,
            celf.log_determinant_gain,
            celf.certificate.opt_upper_bound,
            celf.certificate.certified_optimality_ratio,
            celf.certificate.monotonicity_refresh_count,
        );

        assert!(
            eval_speedup >= 3.0,
            "expected substantial lazy eval reduction, got {:.2}x",
            eval_speedup
        );
        assert!(
            full_fac_speedup >= 20.0,
            "expected >= 20x full-Cholesky reduction, got {:.1}x",
            full_fac_speedup
        );
    }
}
