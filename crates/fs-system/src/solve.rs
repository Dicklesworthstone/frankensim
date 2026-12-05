//! Linear solve for a block's interface Jacobian.
//!
//! A block has one unknown per scalar port side in a loop, and most of them
//! are copies: a spring's end rate is minus a mass's rate, a mode's force is
//! a ratio times the contact's. [`Condensed`] substitutes those away in an
//! order found at sealing and leaves the unknowns that close the loops (the
//! force sum on each mass, the rate sum at a contact). When the kept system
//! has narrow banded or bordered-block-diagonal (BBD) structure—such as a
//! chain of masses coupled through a shared thermal body—[`Condensed`] orders
//! high-degree hubs to the border, applies Reverse Cuthill–McKee (RCM) to the
//! core, and factors it in place with zero-allocation banded-with-border LU
//! and threshold partial pivoting (`O(n * (bw + b)^2)`). Denser or small kept
//! blocks use plain dense Gaussian elimination with partial pivoting. Both
//! solve the same linear system, so the Newton iteration matches a full dense
//! solve to machine precision.
//!
//! The factors are kept apart from the solve, so a block whose Jacobian does
//! not change from step to step is factored once.

use core::ops::Range;
use std::collections::VecDeque;

use crate::wiring::blocks_in_dependency_order;

/// Outcome of banded-with-border factorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BbdFactorOutcome {
    /// Factored cleanly with threshold partial pivoting inside the band + Schur border.
    Ok,
    /// Matrix is singular or contains non-finite values.
    Singular,
    /// A core pivot was small relative to a border row; retry on full dense storage.
    NeedsDenseFallback,
}

/// Pre-allocated zero-allocation workspace for a Bordered-Banded (BBD) kept
/// matrix:
/// ```text
/// [ A_cc  A_cb ]   A_cc: core x core banded (lower half-bw kl, upper ku)
/// [ A_bc  A_bb ]   A_cb: core x border, A_bc: border x core, A_bb: border x border
/// ```
#[derive(Default)]
struct BandedBbd {
    core: usize,
    border: usize,
    kl: usize,
    ku: usize,
    /// Row stride `2 * kl + ku + 1` in `band`: entry `(r, c)` lives at
    /// `r * stride + (c + kl - r)`.
    stride: usize,
    band: Vec<f64>,
    ab: Vec<f64>,
    ba: Vec<f64>,
    bb: Vec<f64>,
    core_pivots: Vec<usize>,
    bb_pivots: Vec<usize>,
    /// True only if the last `factor` fell back to `Condensed::dense`.
    used_dense_fallback: bool,
}

impl BandedBbd {
    fn new(core: usize, border: usize, kl: usize, ku: usize) -> Self {
        let stride = 2 * kl + ku + 1;
        Self {
            core,
            border,
            kl,
            ku,
            stride,
            band: vec![0.0; core * stride],
            ab: vec![0.0; core * border],
            ba: vec![0.0; border * core],
            bb: vec![0.0; border * border],
            core_pivots: vec![0; core],
            bb_pivots: vec![0; border],
            used_dense_fallback: false,
        }
    }

    fn clear(&mut self) {
        self.band.fill(0.0);
        self.ab.fill(0.0);
        self.ba.fill(0.0);
        self.bb.fill(0.0);
        self.used_dense_fallback = false;
    }

    #[inline]
    fn add_entry(&mut self, row: usize, col: usize, value: f64) {
        if row < self.core {
            if col < self.core {
                debug_assert!(col + self.kl >= row && col <= row + self.ku);
                self.band[row * self.stride + (col + self.kl - row)] += value;
            } else {
                self.ab[row * self.border + (col - self.core)] += value;
            }
        } else if col < self.core {
            self.ba[(row - self.core) * self.core + col] += value;
        } else {
            self.bb[(row - self.core) * self.border + (col - self.core)] += value;
        }
    }

    fn workspace_bytes(&self) -> usize {
        use core::mem::size_of;
        (self.band.len() + self.ab.len() + self.ba.len() + self.bb.len()) * size_of::<f64>()
            + (self.core_pivots.len() + self.bb_pivots.len()) * size_of::<usize>()
    }

    /// Factor `S = [A_cc, A_cb; A_bc, A_bb]` in place with LAPACK-style
    /// banded partial pivoting in `A_cc` and Schur complement accumulation
    /// into `A_bb`.
    fn factor(&mut self) -> BbdFactorOutcome {
        const BORDER_PIVOT_THRESHOLD: f64 = 1.0e-3;
        let core = self.core;
        let border = self.border;
        let kl = self.kl;
        let u_bw = kl + self.ku;
        let stride = self.stride;

        for j in 0..core {
            let row_end = (j + kl + 1).min(core);
            let col_end = (j + u_bw + 1).min(core);
            let active = col_end - j;

            let mut pivot_row = j;
            let mut max_band = 0.0_f64;
            for r in j..row_end {
                let entry = self.band[r * stride + (j + kl - r)];
                if !entry.is_finite() {
                    return BbdFactorOutcome::Singular;
                }
                let mag = entry.abs();
                if mag > max_band {
                    max_band = mag;
                    pivot_row = r;
                }
            }

            let mut max_border = 0.0_f64;
            for br in 0..border {
                let entry = self.ba[br * core + j];
                if !entry.is_finite() {
                    return BbdFactorOutcome::Singular;
                }
                max_border = max_border.max(entry.abs());
            }

            if max_band == 0.0 {
                return if max_border > 0.0 {
                    BbdFactorOutcome::NeedsDenseFallback
                } else {
                    BbdFactorOutcome::Singular
                };
            }
            if border > 0 && max_band < BORDER_PIVOT_THRESHOLD * max_border {
                return BbdFactorOutcome::NeedsDenseFallback;
            }

            self.core_pivots[j] = pivot_row;
            if pivot_row != j {
                let j_off = j * stride + kl;
                let p_off = pivot_row * stride + (j + kl - pivot_row);
                let (head, tail) = self.band.split_at_mut(p_off);
                head[j_off..j_off + active].swap_with_slice(&mut tail[..active]);
                if border > 0 {
                    let (ab_head, ab_tail) = self.ab.split_at_mut(pivot_row * border);
                    ab_head[j * border..j * border + border]
                        .swap_with_slice(&mut ab_tail[..border]);
                }
            }

            let j_off = j * stride + kl;
            let diag = self.band[j_off];
            if !(diag.is_finite() && diag != 0.0) {
                return BbdFactorOutcome::Singular;
            }

            for r in (j + 1)..row_end {
                let r_off = r * stride + (j + kl - r);
                let factor = self.band[r_off] / diag;
                self.band[r_off] = factor;
                if factor != 0.0 {
                    let (head, tail) = self.band.split_at_mut(r_off);
                    let row_j = &head[j_off..j_off + active];
                    let row_r = &mut tail[..active];
                    for d in 1..active {
                        row_r[d] -= factor * row_j[d];
                    }
                    if border > 0 {
                        let (ab_head, ab_tail) = self.ab.split_at_mut(r * border);
                        let ab_j = &ab_head[j * border..j * border + border];
                        let ab_r = &mut ab_tail[..border];
                        for bc in 0..border {
                            ab_r[bc] -= factor * ab_j[bc];
                        }
                    }
                }
            }

            if border > 0 {
                let row_j = &self.band[j_off..j_off + active];
                let ab_j = &self.ab[j * border..j * border + border];
                for br in 0..border {
                    let ba_base = br * core + j;
                    let factor = self.ba[ba_base] / diag;
                    self.ba[ba_base] = factor;
                    if factor != 0.0 {
                        let ba_row = &mut self.ba[ba_base..ba_base + active];
                        for d in 1..active {
                            ba_row[d] -= factor * row_j[d];
                        }
                        let bb_row = &mut self.bb[br * border..br * border + border];
                        for bc in 0..border {
                            bb_row[bc] -= factor * ab_j[bc];
                        }
                    }
                }
            }
        }

        if border > 0 && !factor_dense(&mut self.bb, &mut self.bb_pivots, border) {
            return BbdFactorOutcome::Singular;
        }
        BbdFactorOutcome::Ok
    }

    /// Solve `S x = rhs` in place using the factors from [`Self::factor`].
    fn solve(&self, rhs: &mut [f64]) -> bool {
        let core = self.core;
        let border = self.border;
        let kl = self.kl;
        let u_bw = kl + self.ku;
        let stride = self.stride;
        debug_assert_eq!(rhs.len(), core + border);

        for j in 0..core {
            let pivot = self.core_pivots[j];
            if pivot != j {
                rhs.swap(j, pivot);
            }
            let xj = rhs[j];
            if xj != 0.0 {
                let row_end = (j + kl + 1).min(core);
                for r in (j + 1)..row_end {
                    let factor = self.band[r * stride + (j + kl - r)];
                    if factor != 0.0 {
                        rhs[r] -= factor * xj;
                    }
                }
                for br in 0..border {
                    let factor = self.ba[br * core + j];
                    if factor != 0.0 {
                        rhs[core + br] -= factor * xj;
                    }
                }
            }
        }

        if border > 0 {
            if !solve_factored(
                &self.bb,
                &self.bb_pivots,
                &mut rhs[core..core + border],
                border,
            ) {
                return false;
            }
            for r in 0..core {
                let ab_row = &self.ab[r * border..r * border + border];
                let mut sum = 0.0;
                for bc in 0..border {
                    sum += ab_row[bc] * rhs[core + bc];
                }
                rhs[r] -= sum;
            }
        }

        for j in (0..core).rev() {
            let col_end = (j + u_bw + 1).min(core);
            let active = col_end - j;
            let row_j = &self.band[j * stride + kl..j * stride + kl + active];
            let mut sum = rhs[j];
            for d in 1..active {
                sum -= row_j[d] * rhs[j + d];
            }
            rhs[j] = sum / row_j[0];
        }

        rhs.iter().all(|v| v.is_finite())
    }
}

/// A matrix `I + A` with the pattern of `A` fixed, solved by substitution
/// where the pattern allows it and by bordered-banded or dense LU for the rest.
///
/// The unknowns are split at planning. Those that *follow* take places
/// `0..follow` in an order in which each depends only on kept unknowns and on
/// followers before it, so their part of the matrix is unit lower triangular
/// and costs a substitution. The *kept* unknowns take the places after; what
/// remains for them once the followers are substituted is solved either with
/// zero-allocation banded-with-border LU (when narrow band + small border
/// cuts factorization work by at least 2x) or with dense LU.
#[derive(Default)]
pub(crate) struct Condensed {
    /// How many unknowns follow.
    follow: usize,
    /// Place of each unknown.
    place: Vec<usize>,
    /// Per place, where its column of `A` is in `rows` and `values`.
    columns: Vec<Range<usize>>,
    /// Row of each entry, as a place, ascending within a column.
    rows: Vec<usize>,
    values: Vec<f64>,
    /// Per kept unknown, where the followers its column reaches are in
    /// `reached`: their places, ascending.
    reach: Vec<Range<usize>>,
    reached: Vec<usize>,
    /// Exact structural nonzero kept rows (0..kept, sorted, always including
    /// the diagonal) per kept column after follower elimination.
    kept_row_ranges: Vec<Range<usize>>,
    kept_rows: Vec<usize>,
    /// Optional zero-allocation banded-with-border backend for sparse kept blocks.
    bbd: Option<BandedBbd>,
    /// The kept unknowns' dense matrix (empty when `bbd` is active unless the
    /// rare border-pivot fallback is invoked), row-major; after [`Self::factor`],
    /// its factors.
    dense: Vec<f64>,
    pivots: Vec<usize>,
    /// One value per place; zero between calls.
    work: Vec<f64>,
    /// One value per follower; zero between calls.
    carry: Vec<f64>,
}

impl Condensed {
    /// Plan for a matrix whose column `j` may have entries, besides the
    /// identity's, in the rows `pattern[j]`.
    ///
    /// An unknown can follow if nothing it depends on depends on it. Where
    /// unknowns depend on each other in a ring, the ones that depend on the
    /// most members of the ring are kept, no two of them neighbours in one
    /// round, until no ring is left; of a ring that is one plain cycle, one
    /// is kept. For masses joined by springs that keeps the force sum on
    /// each mass and lets every spring end follow; for modes that share one
    /// contact it keeps the contact's rate alone. The choice is a rule, not
    /// a search for the fewest: keeping more than needed costs time only.
    pub(crate) fn plan(pattern: &[Vec<usize>]) -> Self {
        let m = pattern.len();
        let (follows, order) = followers(pattern);
        let follow = order.len();
        let mut place = vec![0_usize; m];
        for (at, &unknown) in order.iter().enumerate() {
            place[unknown] = at;
        }
        let mut unknown_at = order;
        for unknown in 0..m {
            if !follows[unknown] {
                place[unknown] = unknown_at.len();
                unknown_at.push(unknown);
            }
        }
        let kept = m - follow;

        // First build follower/kept column adjacency to discover the exact
        // structural sparsity of the kept Schur-complement matrix S.
        let initial_kept_cols = kept_sparsity(pattern, &unknown_at, &place, follow, kept);
        let bbd_plan = plan_bbd_ordering(&initial_kept_cols);
        let bbd = if let Some((perm, core, border, kl, ku)) = bbd_plan {
            // Re-index kept unknowns in place so factor/solve need no runtime
            // permutation. `perm[new_pos] = old_pos`.
            let old_kept: Vec<usize> = unknown_at[follow..].to_vec();
            for (new_pos, &old_pos) in perm.iter().enumerate() {
                let unknown = old_kept[old_pos];
                unknown_at[follow + new_pos] = unknown;
                place[unknown] = follow + new_pos;
            }
            Some(BandedBbd::new(core, border, kl, ku))
        } else {
            None
        };

        let mut columns = Vec::with_capacity(m);
        let mut rows = Vec::new();
        for (at, &unknown) in unknown_at.iter().enumerate() {
            let start = rows.len();
            rows.extend(pattern[unknown].iter().map(|&row| place[row]));
            rows[start..].sort_unstable();
            debug_assert!(at >= follow || rows[start..].iter().all(|&row| row > at));
            columns.push(start..rows.len());
        }
        // The followers each kept column reaches, plus the exact structural
        // kept rows touched by each kept column after follower substitution.
        let mut reach = Vec::with_capacity(kept);
        let mut reached = Vec::new();
        let mut kept_row_ranges = Vec::with_capacity(kept);
        let mut kept_rows = Vec::new();
        let mut seen_follow = vec![false; follow];
        let mut seen_kept = vec![false; kept];
        for k_idx in 0..kept {
            let kept_place = follow + k_idx;
            let start = reached.len();
            let k_start = kept_rows.len();
            let mut next = start;
            seen_kept[k_idx] = true;
            kept_rows.push(k_idx);
            for &row in &rows[columns[kept_place].clone()] {
                if row < follow {
                    if !seen_follow[row] {
                        seen_follow[row] = true;
                        reached.push(row);
                    }
                } else {
                    let kr = row - follow;
                    if !seen_kept[kr] {
                        seen_kept[kr] = true;
                        kept_rows.push(kr);
                    }
                }
            }
            while next < reached.len() {
                let at = reached[next];
                next += 1;
                for &row in &rows[columns[at].clone()] {
                    if row < follow {
                        if !seen_follow[row] {
                            seen_follow[row] = true;
                            reached.push(row);
                        }
                    } else {
                        let kr = row - follow;
                        if !seen_kept[kr] {
                            seen_kept[kr] = true;
                            kept_rows.push(kr);
                        }
                    }
                }
            }
            reached[start..].sort_unstable();
            for &at in &reached[start..] {
                seen_follow[at] = false;
            }
            kept_rows[k_start..].sort_unstable();
            for &kr in &kept_rows[k_start..] {
                seen_kept[kr] = false;
            }
            reach.push(start..reached.len());
            kept_row_ranges.push(k_start..kept_rows.len());
        }
        let (dense, pivots) = if bbd.is_some() {
            (Vec::new(), Vec::new())
        } else {
            (vec![0.0; kept * kept], vec![0; kept])
        };
        Self {
            follow,
            place,
            values: vec![0.0; rows.len()],
            columns,
            rows,
            reach,
            reached,
            kept_row_ranges,
            kept_rows,
            bbd,
            dense,
            pivots,
            work: vec![0.0; m],
            carry: vec![0.0; follow],
        }
    }
}

/// Exact structural nonzero kept rows (0..kept) per kept column after follower
/// substitution, used to analyze the kept graph before finalizing `place`.
fn kept_sparsity(
    pattern: &[Vec<usize>],
    unknown_at: &[usize],
    place: &[usize],
    follow: usize,
    kept: usize,
) -> Vec<Vec<usize>> {
    if kept < 8 {
        return Vec::new();
    }
    let mut result = Vec::with_capacity(kept);
    let mut seen_follow = vec![false; follow];
    let mut seen_kept = vec![false; kept];
    let mut queue = Vec::new();
    for k_idx in 0..kept {
        queue.clear();
        let mut col_rows = Vec::new();
        seen_kept[k_idx] = true;
        col_rows.push(k_idx);
        for &raw_row in &pattern[unknown_at[follow + k_idx]] {
            let row = place[raw_row];
            if row < follow {
                if !seen_follow[row] {
                    seen_follow[row] = true;
                    queue.push(row);
                }
            } else {
                let kr = row - follow;
                if !seen_kept[kr] {
                    seen_kept[kr] = true;
                    col_rows.push(kr);
                }
            }
        }
        let mut head = 0;
        while head < queue.len() {
            let at = queue[head];
            head += 1;
            for &raw_row in &pattern[unknown_at[at]] {
                let row = place[raw_row];
                if row < follow {
                    if !seen_follow[row] {
                        seen_follow[row] = true;
                        queue.push(row);
                    }
                } else {
                    let kr = row - follow;
                    if !seen_kept[kr] {
                        seen_kept[kr] = true;
                        col_rows.push(kr);
                    }
                }
            }
        }
        for &at in &queue {
            seen_follow[at] = false;
        }
        for &kr in &col_rows {
            seen_kept[kr] = false;
        }
        result.push(col_rows);
    }
    result
}

/// Analyze the kept Schur-complement sparsity graph for Bordered-Banded (BBD)
/// structure. Returns `Some((perm, core, border, kl, ku))` where
/// `perm[new_pos] = old_pos` if banded-with-border LU saves at least 2x factor
/// work over dense LU.
fn plan_bbd_ordering(kept_cols: &[Vec<usize>]) -> Option<(Vec<usize>, usize, usize, usize, usize)> {
    let kept = kept_cols.len();
    if kept < 8 {
        return None;
    }
    // Build symmetric undirected adjacency of S (excluding self-loops).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); kept];
    for (col, rows) in kept_cols.iter().enumerate() {
        for &row in rows {
            if row != col {
                adj[col].push(row);
                adj[row].push(col);
            }
        }
    }
    for neighbors in &mut adj {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    // Identify high-degree global hubs to place in the border.
    let hub_threshold = (kept / 2).max(4);
    let mut is_border = vec![false; kept];
    let mut border_nodes = Vec::new();
    for (v, neighbors) in adj.iter().enumerate() {
        if neighbors.len() > hub_threshold {
            is_border[v] = true;
            border_nodes.push(v);
        }
    }
    let border = border_nodes.len();
    let core = kept - border;
    if core < 4 || border > kept / 2 {
        return None;
    }

    // Core-induced adjacency for RCM bandwidth minimization.
    let mut core_adj: Vec<Vec<usize>> = vec![Vec::new(); kept];
    for v in 0..kept {
        if !is_border[v] {
            core_adj[v] = adj[v].iter().copied().filter(|&u| !is_border[u]).collect();
        }
    }
    let core_deg: Vec<usize> = core_adj.iter().map(Vec::len).collect();
    for (v, neighbors) in core_adj.iter_mut().enumerate() {
        if !is_border[v] {
            neighbors.sort_unstable_by_key(|&u| (core_deg[u], u));
        }
    }

    // Deterministic Reverse Cuthill-McKee over each connected component of core.
    let mut visited = vec![false; kept];
    let mut perm = Vec::with_capacity(kept);
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut dist = vec![usize::MAX; kept];
    for seed in 0..kept {
        if is_border[seed] || visited[seed] {
            continue;
        }
        // Collect component nodes via BFS to pick a pseudo-peripheral start.
        comp.clear();
        queue.clear();
        visited[seed] = true;
        queue.push_back(seed);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &w in &core_adj[u] {
                if !visited[w] {
                    visited[w] = true;
                    queue.push_back(w);
                }
            }
        }
        // Two-sweep George-Liu pseudo-peripheral node search.
        let mut start = *comp
            .iter()
            .min_by_key(|&&u| (core_adj[u].len(), u))
            .expect("non-empty component");
        for _ in 0..2 {
            for &u in &comp {
                dist[u] = usize::MAX;
            }
            queue.clear();
            dist[start] = 0;
            queue.push_back(start);
            let mut max_d = 0_usize;
            while let Some(u) = queue.pop_front() {
                let du = dist[u];
                if du > max_d {
                    max_d = du;
                }
                for &w in &core_adj[u] {
                    if dist[w] == usize::MAX {
                        dist[w] = du + 1;
                        queue.push_back(w);
                    }
                }
            }
            let next_start = *comp
                .iter()
                .filter(|&&u| dist[u] == max_d)
                .min_by_key(|&&u| (core_adj[u].len(), u))
                .expect("component has furthest node");
            if next_start == start {
                break;
            }
            start = next_start;
        }
        // BFS from pseudo-peripheral start in ascending degree order, then reverse.
        for &u in &comp {
            dist[u] = usize::MAX;
        }
        queue.clear();
        let comp_start = perm.len();
        dist[start] = 0;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            perm.push(u);
            for &w in &core_adj[u] {
                if dist[w] == usize::MAX {
                    dist[w] = 0;
                    queue.push_back(w);
                }
            }
        }
        perm[comp_start..].reverse();
    }
    perm.extend(border_nodes);
    debug_assert_eq!(perm.len(), kept);

    // Measure post-ordering lower and upper half-bandwidths of A_cc.
    let mut inv = vec![0_usize; kept];
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        inv[old_pos] = new_pos;
    }
    let mut kl = 0_usize;
    let mut ku = 0_usize;
    for (old_col, rows) in kept_cols.iter().enumerate() {
        let new_col = inv[old_col];
        if new_col >= core {
            continue;
        }
        for &old_row in rows {
            let new_row = inv[old_row];
            if new_row >= core {
                continue;
            }
            if new_row > new_col {
                kl = kl.max(new_row - new_col);
            } else {
                ku = ku.max(new_col - new_row);
            }
        }
    }

    let stride = 2 * kl + ku + 1;
    if stride >= core {
        return None;
    }
    let dense_work = kept.saturating_mul(kept).saturating_mul(kept) / 3;
    let bbd_work = core
        .saturating_mul(kl + border)
        .saturating_mul(kl + ku + border)
        .saturating_add(border.saturating_mul(border).saturating_mul(border) / 3);
    if bbd_work.saturating_mul(2) >= dense_work {
        return None;
    }
    Some((perm, core, border, kl, ku))
}

/// Which unknowns of `pattern` follow, and the order to substitute them in:
/// each after everything it depends on. See [`Condensed::plan`].
fn followers(pattern: &[Vec<usize>]) -> (Vec<bool>, Vec<usize>) {
    let m = pattern.len();
    // For each row, the columns with an entry in it: what it depends on.
    let mut feeders: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (column, rows) in pattern.iter().enumerate() {
        for &row in rows {
            feeders[row].push(column);
        }
    }
    let mut follows = vec![true; m];
    loop {
        let dependents: Vec<Vec<usize>> = (0..m)
            .map(|column| {
                if follows[column] {
                    pattern[column].iter().copied().filter(|&row| follows[row]).collect()
                } else {
                    Vec::new()
                }
            })
            .collect();
        let groups = blocks_in_dependency_order(&dependents);
        let mut ring = vec![usize::MAX; m];
        let mut deferred = vec![false; m];
        let mut any = false;
        for (id, group) in groups.iter().enumerate() {
            if group.len() == 1 && !dependents[group[0]].contains(&group[0]) {
                continue;
            }
            any = true;
            for &unknown in group {
                ring[unknown] = id;
            }
            let within =
                |unknown: usize| feeders[unknown].iter().filter(|&&from| ring[from] == id).count();
            let most = group.iter().map(|&unknown| within(unknown)).max().unwrap_or(0);
            for &unknown in group {
                if deferred[unknown] || within(unknown) != most {
                    continue;
                }
                follows[unknown] = false;
                if most == 1 {
                    // Every member depends on one other: a plain cycle,
                    // open once any one of it is kept.
                    break;
                }
                for &near in feeders[unknown].iter().chain(&pattern[unknown]) {
                    if ring[near] == id {
                        deferred[near] = true;
                    }
                }
            }
        }
        if !any {
            let order = groups
                .into_iter()
                .map(|group| group[0])
                .filter(|&unknown| follows[unknown])
                .collect();
            return (follows, order);
        }
    }
}

impl Condensed {
    /// How many unknowns are solved together; the rest follow from them.
    pub(crate) fn kept(&self) -> usize {
        self.place.len() - self.follow
    }

    /// Number of follower unknowns eliminated by substitution.
    pub(crate) fn follow_count(&self) -> usize {
        self.follow
    }

    /// Original unknown indices that follow, in exact substitution order.
    pub(crate) fn follower_order(&self) -> Vec<usize> {
        let mut order = vec![0_usize; self.follow];
        for (unknown, &at) in self.place.iter().enumerate() {
            if at < self.follow {
                order[at] = unknown;
            }
        }
        order
    }

    /// Original unknown indices kept in the dense loop-closing system, in pivot order.
    pub(crate) fn kept_unknowns(&self) -> Vec<usize> {
        let kept = self.kept();
        let mut order = vec![0_usize; kept];
        for (unknown, &at) in self.place.iter().enumerate() {
            if at >= self.follow {
                order[at - self.follow] = unknown;
            }
        }
        order
    }

    /// Number of stored structural off-diagonal entries in `A`.
    pub(crate) fn nnz(&self) -> usize {
        self.rows.len()
    }

    /// Bytes of pre-allocated static workspace owned by this condensed solver.
    pub(crate) fn workspace_bytes(&self) -> usize {
        use core::mem::size_of;
        self.place.len() * size_of::<usize>()
            + self.columns.len() * size_of::<Range<usize>>()
            + self.rows.len() * size_of::<usize>()
            + self.values.len() * size_of::<f64>()
            + self.reach.len() * size_of::<Range<usize>>()
            + self.reached.len() * size_of::<usize>()
            + self.kept_row_ranges.len() * size_of::<Range<usize>>()
            + self.kept_rows.len() * size_of::<usize>()
            + self.bbd.as_ref().map_or(0, BandedBbd::workspace_bytes)
            + self.dense.len() * size_of::<f64>()
            + self.pivots.len() * size_of::<usize>()
            + self.work.len() * size_of::<f64>()
            + self.carry.len() * size_of::<f64>()
    }

    #[cfg(test)]
    pub(crate) fn bbd_shape(&self) -> Option<(usize, usize, usize, usize)> {
        self.bbd
            .as_ref()
            .map(|b| (b.core, b.border, b.kl, b.ku))
    }

    /// Where the entry of `row` in `column` is kept, for [`Self::subtract`].
    /// The entry must be in the planned pattern.
    pub(crate) fn slot(&self, row: usize, column: usize) -> usize {
        let range = self.columns[self.place[column]].clone();
        let at = self.rows[range.clone()]
            .binary_search(&self.place[row])
            .expect("an entry of the planned pattern");
        range.start + at
    }

    /// Make the matrix the identity again.
    pub(crate) fn clear(&mut self) {
        self.values.fill(0.0);
    }

    /// Set the stored off-diagonal entry at `slot` directly (used when
    /// refreshing only dynamic feedforward follower entries over cached linear
    /// Schur-complement factors).
    #[inline]
    pub(crate) fn set_slot(&mut self, slot: usize, value: f64) {
        self.values[slot] = value;
    }

    /// Read the stored off-diagonal entry at `slot`.
    #[inline]
    pub(crate) fn slot_value(&self, slot: usize) -> f64 {
        self.values[slot]
    }

    /// Subtract `value` from the entry at `slot`.
    #[inline]
    pub(crate) fn subtract(&mut self, slot: usize, value: f64) {
        self.values[slot] -= value;
    }

    /// For each original unknown index `0..m`, whether that row is kept or can
    /// reach any kept unknown along directed off-diagonal entries of `A`.
    /// Entries whose row has `reaches_kept[row] == false` live strictly in the
    /// feedforward follower tail and never influence the kept Schur complement
    /// `S` or its LU factors.
    pub(crate) fn reaches_kept(&self) -> Vec<bool> {
        let m = self.place.len();
        let follow = self.follow;
        let mut reaches_place = vec![false; m];
        for r in follow..m {
            reaches_place[r] = true;
        }
        // Every follower column `at < follow` only feeds rows `row > at`, so a
        // single backward pass computes exact reachability to `follow..m`.
        for at in (0..follow).rev() {
            reaches_place[at] = self.rows[self.columns[at].clone()]
                .iter()
                .any(|&row| reaches_place[row]);
        }
        (0..m).map(|orig| reaches_place[self.place[orig]]).collect()
    }

    /// Assemble the kept Schur-complement column `index` into `self.work[follow..]`.
    #[inline]
    fn assemble_kept_column(&mut self, index: usize) {
        let follow = self.follow;
        for entry in self.columns[follow + index].clone() {
            self.work[self.rows[entry]] += self.values[entry];
        }
        for &at in &self.reached[self.reach[index].clone()] {
            let through = core::mem::take(&mut self.work[at]);
            if through != 0.0 {
                for entry in self.columns[at].clone() {
                    self.work[self.rows[entry]] -= self.values[entry] * through;
                }
            }
        }
    }

    /// Assemble and factor the kept system in dense storage (used directly
    /// when `bbd` is `None`, or as a rare cold fallback when a core pivot is
    /// tiny relative to a border row).
    fn factor_kept_dense(&mut self) -> bool {
        let follow = self.follow;
        let kept = self.kept();
        if self.dense.len() != kept * kept {
            self.dense.resize(kept * kept, 0.0);
            self.pivots.resize(kept, 0);
        }
        self.dense.fill(0.0);
        for index in 0..kept {
            self.dense[index * kept + index] = 1.0;
            self.assemble_kept_column(index);
            for row_idx in self.kept_row_ranges[index].clone() {
                let row = self.kept_rows[row_idx];
                self.dense[row * kept + index] += core::mem::take(&mut self.work[follow + row]);
            }
        }
        debug_assert!(self.work.iter().all(|&x| x == 0.0));
        factor_dense(&mut self.dense, &mut self.pivots, kept)
    }

    /// Substitute the followers out of the kept unknowns' equations and
    /// factor what remains. Returns `false` if that matrix is singular; the
    /// factors must then not be used.
    pub(crate) fn factor(&mut self) -> bool {
        let follow = self.follow;
        let kept = self.kept();
        if self.bbd.is_some() {
            // Take the BBD workspace out briefly so we can scatter from
            // `self.work` without aliasing `self`. Zero allocation.
            let mut bbd = self.bbd.take().expect("checked is_some");
            bbd.clear();
            for index in 0..kept {
                bbd.add_entry(index, index, 1.0);
                self.assemble_kept_column(index);
                for row_idx in self.kept_row_ranges[index].clone() {
                    let row = self.kept_rows[row_idx];
                    let val = core::mem::take(&mut self.work[follow + row]);
                    if val != 0.0 {
                        bbd.add_entry(row, index, val);
                    }
                }
            }
            debug_assert!(self.work.iter().all(|&x| x == 0.0));
            let outcome = bbd.factor();
            match outcome {
                BbdFactorOutcome::Ok => {
                    self.bbd = Some(bbd);
                    true
                }
                BbdFactorOutcome::Singular => {
                    self.bbd = Some(bbd);
                    false
                }
                BbdFactorOutcome::NeedsDenseFallback => {
                    bbd.used_dense_fallback = true;
                    self.bbd = Some(bbd);
                    self.factor_kept_dense()
                }
            }
        } else {
            self.factor_kept_dense()
        }
    }

    /// Solve `(I + A) x = b` with the factors of [`Self::factor`]; `b`
    /// becomes `x`. Returns `false` if the solution is not finite.
    pub(crate) fn solve(&mut self, b: &mut [f64]) -> bool {
        let follow = self.follow;
        let kept = self.kept();
        debug_assert_eq!(b.len(), self.place.len());
        for (&value, &at) in b.iter().zip(&self.place) {
            self.work[at] = value;
        }
        // Followers in order, as if the kept unknowns were zero; each passes
        // its value on to the equations after it.
        for at in 0..follow {
            let value = self.work[at];
            if value != 0.0 {
                for entry in self.columns[at].clone() {
                    self.work[self.rows[entry]] -= self.values[entry] * value;
                }
            }
        }
        let solved = match self.bbd.as_ref() {
            Some(bbd) if !bbd.used_dense_fallback => bbd.solve(&mut self.work[follow..]),
            _ if kept == 1 => {
                let pivot = self.dense[0];
                if pivot != 0.0 && pivot.is_finite() {
                    self.work[follow] /= pivot;
                    self.work[follow].is_finite()
                } else {
                    false
                }
            }
            _ => solve_factored(&self.dense, &self.pivots, &mut self.work[follow..], kept),
        };
        // What the kept unknowns add to each follower, by the same
        // substitution.
        for index in 0..kept {
            let value = self.work[follow + index];
            if value != 0.0 {
                for entry in self.columns[follow + index].clone() {
                    let row = self.rows[entry];
                    if row >= follow {
                        break;
                    }
                    self.carry[row] += self.values[entry] * value;
                }
            }
        }
        for at in 0..follow {
            let value = core::mem::take(&mut self.carry[at]);
            self.work[at] -= value;
            if value != 0.0 {
                for entry in self.columns[at].clone() {
                    let row = self.rows[entry];
                    if row >= follow {
                        break;
                    }
                    self.carry[row] -= self.values[entry] * value;
                }
            }
        }
        let mut finite = solved;
        for (value, &at) in b.iter_mut().zip(&self.place) {
            *value = core::mem::take(&mut self.work[at]);
            finite &= value.is_finite();
        }
        finite
    }
}

/// Factor a row-major `n x n` matrix in place as `P A = L U` with partial
/// pivoting. `a` then holds `U` on and above the diagonal and the multipliers
/// of the unit lower triangle `L` below it; `pivots[k]` is the row exchanged
/// with row `k`.
///
/// Returns `false` if a pivot is zero or not finite; `a` is then partly
/// eliminated and must not be used.
pub(crate) fn factor_dense(a: &mut [f64], pivots: &mut [usize], n: usize) -> bool {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(pivots.len(), n);
    for column in 0..n {
        let mut pivot_row = column;
        let mut pivot = a[column * n + column].abs();
        for row in column + 1..n {
            let candidate = a[row * n + column].abs();
            if candidate > pivot {
                pivot = candidate;
                pivot_row = row;
            }
        }
        if !(pivot.is_finite() && pivot > 0.0) {
            return false;
        }
        pivots[column] = pivot_row;
        if pivot_row != column {
            // Whole rows, so the multipliers already stored move with them.
            for k in 0..n {
                a.swap(column * n + k, pivot_row * n + k);
            }
        }
        let diagonal = a[column * n + column];
        for row in column + 1..n {
            let factor = a[row * n + column] / diagonal;
            a[row * n + column] = factor;
            if factor != 0.0 {
                for k in column + 1..n {
                    a[row * n + k] -= factor * a[column * n + k];
                }
            }
        }
    }
    true
}

/// Solve `A x = b` with the factors of [`factor_dense`]; `b` becomes `x`.
///
/// Returns `false` if the solution is not finite.
pub(crate) fn solve_factored(a: &[f64], pivots: &[usize], b: &mut [f64], n: usize) -> bool {
    debug_assert_eq!(a.len(), n * n);
    debug_assert_eq!(pivots.len(), n);
    debug_assert_eq!(b.len(), n);
    for (row, &exchanged) in pivots.iter().enumerate() {
        b.swap(row, exchanged);
    }
    for column in 0..n {
        for row in column + 1..n {
            let factor = a[row * n + column];
            if factor != 0.0 {
                b[row] -= factor * b[column];
            }
        }
    }
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in row + 1..n {
            sum -= a[row * n + k] * b[k];
        }
        b[row] = sum / a[row * n + row];
    }
    b.iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::{Condensed, factor_dense, solve_factored};

    /// Deterministic values in `(-0.5, 0.5)`.
    fn values(mut seed: u64) -> impl FnMut() -> f64 {
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        }
    }

    /// `I + A` on `pattern` with entries of size up to `size`, planned and
    /// as a dense row-major matrix.
    fn filled(pattern: &[Vec<usize>], size: f64, next: &mut impl FnMut() -> f64) -> (Condensed, Vec<f64>) {
        let m = pattern.len();
        let mut condensed = Condensed::plan(pattern);
        let mut dense = vec![0.0; m * m];
        for diagonal in 0..m {
            dense[diagonal * m + diagonal] = 1.0;
        }
        for (column, rows) in pattern.iter().enumerate() {
            for &row in rows {
                let value = 2.0 * size * next();
                condensed.subtract(condensed.slot(row, column), value);
                dense[row * m + column] -= value;
            }
        }
        (condensed, dense)
    }

    /// Masses in a line with a spring between neighbours, as the kernel
    /// sees them: unknown `i < n` is the force sum on mass `i`; spring `s`
    /// has an end rate at each of its two masses. A spring's forces depend
    /// on both its ends, an end on its mass's force.
    fn line(n: usize) -> Vec<Vec<usize>> {
        let mut pattern = vec![Vec::new(); n + 2 * (n - 1)];
        for spring in 0..n - 1 {
            for (end, mass) in [(n + 2 * spring, spring), (n + 2 * spring + 1, spring + 1)] {
                pattern[mass].push(end);
                pattern[end] = vec![spring, spring + 1];
            }
        }
        pattern
    }

    /// One hub that sums `n` spokes, each of which copies the hub.
    fn star(n: usize) -> Vec<Vec<usize>> {
        let mut pattern = vec![(1..=n).collect::<Vec<_>>()];
        pattern.extend((0..n).map(|_| vec![0]));
        pattern
    }

    #[test]
    fn the_unknowns_kept_are_the_ones_that_close_the_loops() {
        // Each mass's force sum, and none of the 2 (n - 1) spring ends.
        for n in [2_usize, 3, 8, 48] {
            let plan = Condensed::plan(&line(n));
            assert_eq!(plan.kept(), n, "line of {n}");
            assert!((0..n).all(|mass| plan.place[mass] >= plan.follow));
        }
        // The hub's sum alone.
        let plan = Condensed::plan(&star(200));
        assert_eq!(plan.kept(), 1);
        assert_eq!(plan.place[0], 200);
        // A chain has no loop, so nothing is kept; a plain cycle is opened
        // at one unknown, and an unknown that depends on itself is kept.
        let chain: Vec<Vec<usize>> = (0..6).map(|at| if at < 5 { vec![at + 1] } else { vec![] }).collect();
        assert_eq!(Condensed::plan(&chain).kept(), 0);
        let cycle: Vec<Vec<usize>> = (0..7).map(|at| vec![(at + 1) % 7]).collect();
        assert_eq!(Condensed::plan(&cycle).kept(), 1);
        let own = vec![vec![0, 1], vec![]];
        let plan = Condensed::plan(&own);
        assert_eq!((plan.kept(), plan.place[0]), (1, 1));
        // The same pattern gives the same plan.
        let (a, b) = (Condensed::plan(&line(9)), Condensed::plan(&line(9)));
        assert_eq!((a.place, a.rows, a.reached), (b.place, b.rows, b.reached));
        assert_eq!(Condensed::plan(&[]).kept(), 0);
    }

    #[test]
    fn the_rule_keeps_no_two_neighbours_in_a_round_and_counts_within_a_ring() {
        // Every unknown depends on every other. One is kept and the rest,
        // its neighbours, wait for the next round; in the end one follows.
        // Keeping every unknown of the largest count at once would keep all.
        for m in [3_usize, 6] {
            let full: Vec<Vec<usize>> =
                (0..m).map(|column| (0..m).filter(|&row| row != column).collect()).collect();
            assert_eq!(Condensed::plan(&full).kept(), m - 1, "{m} unknowns");
        }
        // A pair that depend on each other, and a cycle of four of which
        // two also depend on the pair. The cycle is a plain cycle whatever
        // feeds it from outside, so one of it is kept: two in all. Counting
        // what an unknown depends on outside its own ring would keep both
        // of the fed ones.
        let fed = vec![vec![1, 2, 4], vec![0, 2, 4], vec![3], vec![4], vec![5], vec![2]];
        let plan = Condensed::plan(&fed);
        assert_eq!(plan.kept(), 2);
        assert!(plan.place[0] >= plan.follow && plan.place[2] >= plan.follow);
    }

    #[test]
    fn patterns_drawn_at_random_solve_what_dense_elimination_solves() {
        let mut next = values(0x1234_5678_9ABC_DEF1);
        let mut kept_some = 0_u32;
        let mut followed_some = 0_u32;
        for trial in 0..600_usize {
            let m = 1 + trial % 14;
            let pattern: Vec<Vec<usize>> = if trial % 2 == 0 {
                // Any entry, about one in four.
                (0..m).map(|_| (0..m).filter(|_| next() > 0.25).collect()).collect()
            } else {
                // As the kernel makes them: each unknown is an input of a
                // component, each row reads one or two components, and a
                // column has an entry in every row that reads its owner.
                let components = 1 + trial % 5;
                let pick = |value: f64| ((value + 0.5) * components as f64) as usize % components;
                let owner: Vec<usize> = (0..m).map(|_| pick(next())).collect();
                let reads: Vec<[usize; 2]> = (0..m).map(|_| [pick(next()), pick(next())]).collect();
                (0..m)
                    .map(|column| (0..m).filter(|&row| reads[row].contains(&owner[column])).collect())
                    .collect()
            };
            let (mut condensed, matrix) = filled(&pattern, 0.1, &mut next);
            kept_some += u32::from(condensed.kept() > 0);
            followed_some += u32::from(condensed.follow > 0);
            let mut factors = matrix.clone();
            let mut pivots = vec![0; m];
            assert!(factor_dense(&mut factors, &mut pivots, m), "trial {trial}");
            assert!(condensed.factor(), "trial {trial}");
            let right: Vec<f64> = (0..m).map(|_| next()).collect();
            let mut got = right.clone();
            assert!(condensed.solve(&mut got));
            let mut want = right;
            assert!(solve_factored(&factors, &pivots, &mut want, m));
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() <= 1.0e-12 * (1.0 + b.abs()), "trial {trial}: {a} vs {b}");
            }
        }
        // Both parts of the solve were exercised.
        assert!(kept_some > 200 && followed_some > 200, "{kept_some} {followed_some}");
    }

    #[test]
    fn substitution_and_the_kept_factors_solve_what_dense_elimination_solves() {
        let mut next = values(0x2545_F491_4F6C_DD1D);
        // Every unknown depends on every other: nearly all are kept.
        let full: Vec<Vec<usize>> =
            (0..6).map(|column| (0..6).filter(|&row| row != column).collect()).collect();
        // Rings that share members, a tail that only follows, self entries.
        let mixed = vec![
            vec![1, 4], vec![2, 0], vec![0, 2, 5], vec![3, 0], vec![3], vec![6], vec![7], vec![],
        ];
        let cycle: Vec<Vec<usize>> = (0..7).map(|at| vec![(at + 1) % 7]).collect();
        let chain: Vec<Vec<usize>> = (0..6).map(|at| if at < 5 { vec![at + 1] } else { vec![] }).collect();
        // One kept unknown that reaches a follower both directly and
        // through two others: what they pass on has to arrive before that
        // follower passes its own value on.
        let rejoined = vec![vec![1, 3, 4], vec![2], vec![3], vec![0], vec![0]];
        assert_eq!(Condensed::plan(&rejoined).kept(), 1);
        for (pattern, size) in [
            (line(2), 0.5), (line(12), 0.5), (star(30), 0.15), (full, 0.15), (mixed, 0.4),
            (cycle, 0.5), (chain, 0.5), (rejoined, 0.5), (Vec::new(), 0.5),
        ] {
            let m = pattern.len();
            let (mut condensed, matrix) = filled(&pattern, size, &mut next);
            assert!(condensed.factor());
            let mut factors = matrix.clone();
            let mut pivots = vec![0; m];
            assert!(factor_dense(&mut factors, &mut pivots, m));
            for _ in 0..3 {
                let right: Vec<f64> = (0..m).map(|_| next()).collect();
                let mut got = right.clone();
                assert!(condensed.solve(&mut got));
                let mut want = right.clone();
                assert!(solve_factored(&factors, &pivots, &mut want, m));
                for (a, b) in got.iter().zip(&want) {
                    assert!((a - b).abs() <= 1.0e-13 * (1.0 + b.abs()), "{a} vs {b} ({m} unknowns)");
                }
                // The factors are not used up: the same right-hand side
                // again gives the same bits, and the workspaces are clean.
                let mut again = right.clone();
                assert!(condensed.solve(&mut again));
                assert_eq!(
                    again.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    got.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                assert!(condensed.work.iter().chain(&condensed.carry).all(|&x| x == 0.0));
            }
            // Cleared and filled with other values, it is another matrix.
            condensed.clear();
            assert!(condensed.factor());
            let mut same: Vec<f64> = (0..m).map(|_| next()).collect();
            let before = same.clone();
            assert!(condensed.solve(&mut same));
            assert_eq!(same, before);
        }
    }

    #[test]
    fn a_singular_kept_matrix_and_an_overflowing_solution_are_refused() {
        // x0 = x1 and x1 = x0: one is kept, and its equation is 0 = b.
        let pattern = vec![vec![1], vec![0]];
        let mut condensed = Condensed::plan(&pattern);
        condensed.subtract(condensed.slot(1, 0), 1.0);
        condensed.subtract(condensed.slot(0, 1), 1.0);
        assert!(!condensed.factor());
        // A follower that overflows.
        let chain = vec![vec![1], vec![]];
        let mut condensed = Condensed::plan(&chain);
        condensed.subtract(condensed.slot(1, 0), f64::MAX);
        assert!(condensed.factor());
        let mut b = vec![4.0, f64::MAX];
        assert!(!condensed.solve(&mut b));
        // It can be used again afterwards.
        let mut b = vec![0.0, 3.0];
        assert!(condensed.solve(&mut b));
        assert_eq!(b, [0.0, 3.0]);

        // A plan that refused a singular matrix, or was factored and never
        // solved, is as good as new once cleared and filled again.
        let pattern = line(5);
        let mut next = values(0x0DDB_A11C_0FFE_E123);
        let (mut fresh, _) = filled(&pattern, 0.4, &mut next);
        let mut next = values(0x0DDB_A11C_0FFE_E123);
        let mut used = Condensed::plan(&pattern);
        for (column, rows) in pattern.iter().enumerate() {
            for &row in rows {
                // Entries that are not numbers reach every workspace.
                used.subtract(used.slot(row, column), f64::NAN);
            }
        }
        assert!(!used.factor());
        for _ in 0..2 {
            used.clear();
            for (column, rows) in pattern.iter().enumerate() {
                for &row in rows {
                    used.subtract(used.slot(row, column), 0.8 * next());
                }
            }
            assert!(used.factor());
            next = values(0x0DDB_A11C_0FFE_E123);
        }
        assert!(fresh.factor());
        let right: Vec<f64> = (0..pattern.len()).map(|at| 0.3 + at as f64).collect();
        let (mut a, mut b) = (right.clone(), right);
        assert!(used.solve(&mut a) && fresh.solve(&mut b));
        assert_eq!(
            a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    /// Factor and solve in one call; `a` is replaced by its factors.
    fn solve_dense(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
        let mut pivots = vec![0; n];
        factor_dense(a, &mut pivots, n) && solve_factored(a, &pivots, b, n)
    }

    /// Elimination applied to the right-hand side as it goes, with no kept
    /// factors: the solve this module had before the factors were kept.
    fn eliminate(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
        for column in 0..n {
            let mut pivot_row = column;
            let mut pivot = a[column * n + column].abs();
            for row in column + 1..n {
                let candidate = a[row * n + column].abs();
                if candidate > pivot {
                    pivot = candidate;
                    pivot_row = row;
                }
            }
            if !(pivot.is_finite() && pivot > 0.0) {
                return false;
            }
            if pivot_row != column {
                for k in 0..n {
                    a.swap(column * n + k, pivot_row * n + k);
                }
                b.swap(column, pivot_row);
            }
            let diagonal = a[column * n + column];
            for row in column + 1..n {
                let factor = a[row * n + column] / diagonal;
                if factor != 0.0 {
                    for k in column..n {
                        a[row * n + k] -= factor * a[column * n + k];
                    }
                    b[row] -= factor * b[column];
                }
            }
        }
        for row in (0..n).rev() {
            let mut sum = b[row];
            for k in row + 1..n {
                sum -= a[row * n + k] * b[k];
            }
            b[row] = sum / a[row * n + row];
        }
        b.iter().all(|value| value.is_finite())
    }

    #[test]
    fn solves_a_system_that_needs_pivoting() {
        // First pivot is zero without a row exchange.
        let mut a = vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
        // b = a * [1, 2, 1].
        let mut b = vec![5.0, 3.0, 4.0];
        assert!(solve_dense(&mut a, &mut b, 3));
        let expected = [1.0, 2.0, 1.0];
        for (got, want) in b.iter().zip(expected) {
            assert!((got - want).abs() <= 1.0e-14, "{got} vs {want}");
        }
    }

    #[test]
    fn refuses_a_singular_matrix() {
        let mut a = vec![1.0, 2.0, 2.0, 4.0];
        let mut b = vec![1.0, 2.0];
        assert!(!solve_dense(&mut a, &mut b, 2));
    }

    #[test]
    fn an_empty_system_is_solved() {
        assert!(solve_dense(&mut [], &mut [], 0));
    }

    #[test]
    fn kept_factors_solve_every_right_hand_side_to_the_bit_of_one_elimination() {
        // Matrices that exchange rows at several columns, with zeros that
        // make some multipliers vanish. Deterministic pseudo-random entries.
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        for n in [1_usize, 2, 5, 12] {
            let matrix: Vec<f64> = (0..n * n)
                .map(|entry| {
                    let value = next();
                    // A seventh of the entries are zero (never a whole
                    // column at these sizes), the diagonal small.
                    if entry % 7 == 3 {
                        0.0
                    } else if entry % (n + 1) == 0 {
                        1.0e-3 * value
                    } else {
                        value
                    }
                })
                .collect();
            let mut factors = matrix.clone();
            let mut pivots = vec![0; n];
            assert!(factor_dense(&mut factors, &mut pivots, n));
            assert!(n < 5 || pivots.iter().enumerate().any(|(row, &to)| row != to));
            for _ in 0..3 {
                let right: Vec<f64> = (0..n).map(|_| next()).collect();
                let mut kept = right.clone();
                assert!(solve_factored(&factors, &pivots, &mut kept, n));
                let mut once = right.clone();
                assert!(eliminate(&mut matrix.clone(), &mut once, n));
                for (a, b) in kept.iter().zip(&once) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                // And it is a solution.
                for row in 0..n {
                    let product: f64 = (0..n).map(|k| matrix[row * n + k] * kept[k]).sum();
                    assert!((product - right[row]).abs() <= 1.0e-9, "{product} vs {}", right[row]);
                }
            }
        }
    }

    /// `n` masses in a line joined by springs, plus `hubs` global border nodes
    /// (such as shared thermal bodies) coupled to every mass.
    fn bordered_line(n: usize, hubs: usize) -> Vec<Vec<usize>> {
        let mut pattern = line(n);
        let base = pattern.len();
        for _ in 0..hubs {
            pattern.push((0..n).collect());
        }
        for hub in 0..hubs {
            for mass in 0..n {
                pattern[mass].push(base + hub);
            }
        }
        pattern
    }

    #[test]
    fn banded_and_bordered_chains_pick_bbd_and_match_dense_with_pivoting() {
        let mut next = values(0xCAFE_BABE_1234_5678);

        // Pure tridiagonal chain of 48 masses -> (48, 0, 1, 1)
        let l48 = line(48);
        let plan_l48 = Condensed::plan(&l48);
        assert_eq!(plan_l48.bbd_shape(), Some((48, 0, 1, 1)));
        assert!(plan_l48.dense.is_empty());

        // Scrambled vertex labels of a 24-mass line: RCM recovers bw = 1.
        let l24 = line(24);
        let perm: Vec<usize> = (0..l24.len()).map(|i| (i * 17 + 5) % l24.len()).collect();
        let mut inv = vec![0; l24.len()];
        for (old, &new) in perm.iter().enumerate() {
            inv[new] = old;
        }
        let scrambled: Vec<Vec<usize>> = (0..l24.len())
            .map(|new_col| {
                let mut rows: Vec<usize> = l24[inv[new_col]].iter().map(|&r| perm[r]).collect();
                rows.sort_unstable();
                rows
            })
            .collect();
        assert_eq!(Condensed::plan(&scrambled).bbd_shape(), Some((24, 0, 1, 1)));

        // Bordered chains with 1 and 2 hubs (like damped chain heating shared bodies).
        for (n, hubs) in [(16_usize, 1_usize), (48, 1), (32, 2)] {
            let pattern = bordered_line(n, hubs);
            let plan = Condensed::plan(&pattern);
            assert_eq!(plan.bbd_shape(), Some((n, hubs, 1, 1)), "n={n} hubs={hubs}");
            assert!(plan.dense.is_empty());

            // Use large off-diagonal entries (size = 3.0) to force partial
            // pivoting row swaps inside the band.
            let m = pattern.len();
            let (mut condensed, matrix) = filled(&pattern, 3.0, &mut next);
            assert!(condensed.factor(), "n={n} hubs={hubs}");
            assert!(
                !condensed.bbd.as_ref().unwrap().used_dense_fallback,
                "well-conditioned bordered chain must stay on zero-alloc BBD path"
            );

            let mut dense_factors = matrix.clone();
            let mut pivots = vec![0; m];
            assert!(factor_dense(&mut dense_factors, &mut pivots, m));

            for _ in 0..3 {
                let right: Vec<f64> = (0..m).map(|_| next()).collect();
                let mut got = right.clone();
                let mut want = right.clone();
                assert!(condensed.solve(&mut got));
                assert!(solve_factored(&dense_factors, &pivots, &mut want, m));
                for (a, b) in got.iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= 1.0e-11 * (1.0 + b.abs()),
                        "n={n} hubs={hubs}: {a} vs {b}"
                    );
                }
                assert!(condensed.work.iter().chain(&condensed.carry).all(|&x| x == 0.0));
            }
        }
    }

    #[test]
    fn bbd_handles_singular_core_fallback_and_planted_singular_or_nan_refusals() {
        // 1. Singular core + nonsingular border -> triggers dense fallback cleanly.
        let pattern = bordered_line(10, 1);
        let m = pattern.len();
        let mut condensed = Condensed::plan(&pattern);
        assert_eq!(condensed.bbd_shape(), Some((10, 1, 1, 1)));
        let mut dense = vec![0.0; m * m];
        for i in 0..m {
            dense[i * m + i] = 1.0;
        }
        let mut next = values(0xFEED_FACE_0123_4567);
        for (col, rows) in pattern.iter().enumerate() {
            for &row in rows {
                let val = 0.4 * next();
                condensed.subtract(condensed.slot(row, col), val);
                dense[row * m + col] -= val;
            }
        }
        // Make mass 0's self-coupled spring path cancel the diagonal 1.0 in A_cc,
        // while keeping the hub coupling nonzero (border pivot needed).
        // Add a direct self-loop pattern so we can zero a core diagonal cleanly:
        let mut saddle = vec![Vec::new(); 11];
        for i in 0..10 {
            saddle[i].push(i);
            if i + 1 < 10 {
                saddle[i].push(i + 1);
                saddle[i + 1].push(i);
            }
            saddle[i].push(10);
            saddle[10].push(i);
        }
        saddle[10].push(10);
        for row in &mut saddle {
            row.sort_unstable();
            row.dedup();
        }
        let mut c_sad = Condensed::plan(&saddle);
        assert_eq!(c_sad.bbd_shape(), Some((10, 1, 1, 1)));
        let mut d_sad = vec![0.0; 11 * 11];
        for i in 0..11 {
            d_sad[i * 11 + i] = 1.0;
        }
        // Zero out (0, 0) and (1, 0) in A_cc so column 0 has zero band pivot,
        // while border entry (10, 0) = -2.0 and (0, 10) = -2.0 keep S nonsingular.
        for (r, c, v) in [
            (0, 0, 1.0),
            (10, 0, 2.0),
            (0, 10, 2.0),
            (10, 10, 0.5),
            (1, 2, 0.3),
            (2, 1, -0.2),
        ] {
            c_sad.subtract(c_sad.slot(r, c), v);
            d_sad[r * 11 + c] -= v;
        }
        assert!(c_sad.factor());
        assert!(c_sad.bbd.as_ref().unwrap().used_dense_fallback);
        let mut rhs: Vec<f64> = (0..11).map(|i| 0.5 + i as f64).collect();
        let mut want = rhs.clone();
        assert!(c_sad.solve(&mut rhs));
        assert!(solve_dense(&mut d_sad, &mut want, 11));
        for (a, b) in rhs.iter().zip(&want) {
            assert!((a - b).abs() <= 1.0e-12 * (1.0 + b.abs()), "{a} vs {b}");
        }

        // 2. Planted NaN and planted exact zero column on BBD are refused cleanly,
        // and subsequent reuse recovers bit-identical results.
        let mut nan_bbd = Condensed::plan(&pattern);
        for (col, rows) in pattern.iter().enumerate() {
            for &row in rows {
                nan_bbd.subtract(nan_bbd.slot(row, col), f64::NAN);
            }
        }
        assert!(!nan_bbd.factor());
        assert!(nan_bbd.work.iter().all(|&x| x == 0.0));
        nan_bbd.clear();
        assert!(nan_bbd.factor());
        let mut b = vec![1.25; m];
        assert!(nan_bbd.solve(&mut b));
        assert!(b.iter().all(|&v| v == 1.25));

        // Zero entire column 0 on `saddle` -> truly singular -> returns false.
        c_sad.clear();
        c_sad.subtract(c_sad.slot(0, 0), 1.0);
        assert!(!c_sad.factor());
        assert!(c_sad.work.iter().all(|&x| x == 0.0));
    }

    #[test]
    #[ignore = "benchmark: run with --release -- --ignored --nocapture"]
    fn bench_bbd_vs_dense_factor_and_solve() {
        use std::time::Instant;
        println!("n    hubs  kept  bbd_shape          bbd_ns/iter  dense_ns/iter  speedup  bbd_bytes  dense_bytes");
        let mut next = values(0x1357_9BDF_2468_ACE0);
        for (n, hubs, reps) in [
            (16_usize, 1_usize, 5_000_u32),
            (48, 1, 2_000),
            (128, 1, 400),
            (256, 1, 80),
        ] {
            let pattern = bordered_line(n, hubs);
            let (mut bbd_solver, _) = filled(&pattern, 0.25, &mut next);
            let kept = bbd_solver.kept();
            let shape = bbd_solver.bbd_shape();
            let bbd_bytes = bbd_solver.workspace_bytes();
            let mut rhs: Vec<f64> = (0..pattern.len()).map(|i| 0.1 + i as f64 * 1e-3).collect();
            let mut buf = rhs.clone();

            // Force a dense-only clone for exact apples-to-apples timing on the same kept size.
            let mut dense_solver = Condensed::plan(&pattern);
            dense_solver.values.copy_from_slice(&bbd_solver.values);
            dense_solver.bbd = None;
            dense_solver.dense = vec![0.0; kept * kept];
            dense_solver.pivots = vec![0; kept];
            let dense_bytes = dense_solver.workspace_bytes();

            // Warm up
            assert!(bbd_solver.factor());
            assert!(bbd_solver.solve(&mut buf));
            buf.copy_from_slice(&rhs);
            assert!(dense_solver.factor());
            assert!(dense_solver.solve(&mut buf));

            let t0 = Instant::now();
            for _ in 0..reps {
                assert!(bbd_solver.factor());
                buf.copy_from_slice(&rhs);
                assert!(bbd_solver.solve(&mut buf));
            }
            let bbd_ns = t0.elapsed().as_nanos() as f64 / f64::from(reps);

            let t1 = Instant::now();
            for _ in 0..reps {
                assert!(dense_solver.factor());
                buf.copy_from_slice(&rhs);
                assert!(dense_solver.solve(&mut buf));
            }
            let dense_ns = t1.elapsed().as_nanos() as f64 / f64::from(reps);
            rhs[0] += buf[0] * 0.0;
            println!(
                "{n:>3}  {hubs:>4}  {kept:>4}  {shape:?}  {bbd_ns:>11.1}  {dense_ns:>13.1}  {:>6.1}x  {bbd_bytes:>9}  {dense_bytes:>11}",
                dense_ns / bbd_ns
            );
        }
    }
}
