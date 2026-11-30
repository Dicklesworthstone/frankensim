//! Deterministic max-plus (tropical) critical-path & makespan analytics.
//!
//! Operates in the max-plus semiring (`oplus = max`, `otimes = +`) with exact
//! directed-rounding enclosures (`next_down()` / `next_up()`) matching the
//! mathematical contract of `fs-tropical::TaskDag` and Karp's maximum cycle
//! mean (`max_cycle_mean`), kept dependency-free inside `fs-mbd` so zero new
//! Cargo edges are added to `fs-mbd/Cargo.toml`.

use core::fmt;

/// The max-plus additive identity (`-inf`): absence of a precedence edge.
pub const TROPICAL_NEG_INF: f64 = f64::NEG_INFINITY;

/// Maximum task nodes admitted to one critical-path analysis.
pub const MAX_KITCHEN_DAG_NODES: usize = 4_096;

/// Maximum precedence edges admitted to one critical-path analysis.
pub const MAX_KITCHEN_DAG_EDGES: usize = 65_536;

/// Maximum matrix dimension admitted to Karp's cycle-mean analysis.
pub const MAX_CYCLE_MATRIX_NODES: usize = 256;

/// Structured error returned by max-plus critical-path or cycle-mean analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TropicalAnalysisError {
    /// The precedence graph contains a directed cycle (no finite acyclic makespan).
    Cyclic,
    /// A precedence edge referenced an out-of-range node index.
    BadEdge {
        /// Offending node index.
        node: usize,
    },
    /// A task latency was NaN, infinite, or strictly negative.
    InvalidLatency {
        /// Offending task index.
        node: usize,
        /// Stable domain explanation.
        reason: &'static str,
    },
    /// Node or edge count exceeded deterministic bounds.
    ResourceLimit {
        /// Bounded resource name.
        resource: &'static str,
        /// Admitted ceiling.
        limit: usize,
        /// Observed request count.
        observed: usize,
    },
    /// Dense cycle-mean matrix was not square or had invalid weights.
    InvalidMatrix {
        /// Diagnosis.
        reason: &'static str,
    },
    /// Path accumulation overflowed IEEE-754 `f64`.
    NumericalOverflow,
}

impl fmt::Display for TropicalAnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cyclic => f.write_str("kitchen task precedence graph contains a cycle"),
            Self::BadEdge { node } => {
                write!(
                    f,
                    "kitchen task precedence edge references missing node {node}"
                )
            }
            Self::InvalidLatency { node, reason } => {
                write!(f, "kitchen task {node} latency {reason}")
            }
            Self::ResourceLimit {
                resource,
                limit,
                observed,
            } => write!(
                f,
                "tropical {resource} limit {limit} exceeded by {observed}"
            ),
            Self::InvalidMatrix { reason } => write!(f, "invalid tropical weight matrix: {reason}"),
            Self::NumericalOverflow => f.write_str("max-plus critical-path accumulation overflow"),
        }
    }
}

impl std::error::Error for TropicalAnalysisError {}

/// Directed-rounding certified max-plus critical-path analysis of a kitchen shift DAG.
#[derive(Debug, Clone, PartialEq)]
pub struct KitchenCriticalPath {
    /// Total shift makespan (longest path length) [s].
    pub makespan_s: f64,
    /// Directed-rounding lower bound on real-valued makespan [s].
    pub makespan_lo_s: f64,
    /// Directed-rounding upper bound on real-valued makespan [s].
    pub makespan_hi_s: f64,
    /// True when directed bounds prove a unique critical path.
    pub path_is_unique: bool,
    /// Ordered task indices from source to sink along the critical path.
    pub path: Vec<usize>,
    /// Per-task total slack [s] (`0.0` on the critical path).
    pub slack_s: Vec<f64>,
    /// Earliest finish time for every task node [s].
    pub earliest_finish_s: Vec<f64>,
    /// Strictly highest positive-latency bottleneck task on a unique critical path.
    pub bottleneck_task: Option<usize>,
}

/// Acyclic task DAG with non-negative realized latencies (`transit + wait + door + process`).
#[derive(Debug, Clone, PartialEq)]
pub struct TropicalTaskDag {
    latencies_s: Vec<f64>,
    release_times_s: Vec<f64>,
    edges: Vec<(usize, usize)>,
}

impl TropicalTaskDag {
    /// Construct a task DAG with per-task durations [s] and zero release offsets.
    #[must_use]
    pub fn new(latencies_s: Vec<f64>) -> Self {
        let n = latencies_s.len();
        Self {
            latencies_s,
            release_times_s: vec![0.0; n],
            edges: Vec::new(),
        }
    }

    /// Construct a task DAG with explicit per-task release times [s] and durations [s].
    #[must_use]
    pub fn with_release_times(latencies_s: Vec<f64>, release_times_s: Vec<f64>) -> Self {
        Self {
            latencies_s,
            release_times_s,
            edges: Vec::new(),
        }
    }

    /// Add a precedence edge `from -> to`.
    #[must_use]
    pub fn with_edge(mut self, from: usize, to: usize) -> Self {
        self.edges.push((from, to));
        self
    }

    /// Add a precedence edge `from -> to` in place.
    pub fn add_edge(&mut self, from: usize, to: usize) {
        self.edges.push((from, to));
    }

    /// Compute exact max-plus critical path, directed bounds, per-task slack, and bottleneck.
    pub fn critical_path(&self) -> Result<KitchenCriticalPath, TropicalAnalysisError> {
        let n = self.latencies_s.len();
        if n > MAX_KITCHEN_DAG_NODES {
            return Err(TropicalAnalysisError::ResourceLimit {
                resource: "task nodes",
                limit: MAX_KITCHEN_DAG_NODES,
                observed: n,
            });
        }
        if self.release_times_s.len() != n {
            return Err(TropicalAnalysisError::InvalidLatency {
                node: 0,
                reason: "release_times length must match latencies length",
            });
        }
        if self.edges.len() > MAX_KITCHEN_DAG_EDGES {
            return Err(TropicalAnalysisError::ResourceLimit {
                resource: "task edges",
                limit: MAX_KITCHEN_DAG_EDGES,
                observed: self.edges.len(),
            });
        }
        for (idx, (&lat, &rel)) in self
            .latencies_s
            .iter()
            .zip(&self.release_times_s)
            .enumerate()
        {
            if !lat.is_finite() || lat < 0.0 {
                return Err(TropicalAnalysisError::InvalidLatency {
                    node: idx,
                    reason: "must be finite and non-negative",
                });
            }
            if !rel.is_finite() || rel < 0.0 {
                return Err(TropicalAnalysisError::InvalidLatency {
                    node: idx,
                    reason: "release time must be finite and non-negative",
                });
            }
        }
        for &(u, v) in &self.edges {
            if u >= n {
                return Err(TropicalAnalysisError::BadEdge { node: u });
            }
            if v >= n {
                return Err(TropicalAnalysisError::BadEdge { node: v });
            }
        }
        if n == 0 {
            return Ok(KitchenCriticalPath {
                makespan_s: 0.0,
                makespan_lo_s: 0.0,
                makespan_hi_s: 0.0,
                path_is_unique: false,
                path: Vec::new(),
                slack_s: Vec::new(),
                earliest_finish_s: Vec::new(),
                bottleneck_task: None,
            });
        }

        let mut adj = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        let mut indegree = vec![0usize; n];
        for &(u, v) in &self.edges {
            adj[u].push(v);
            preds[v].push(u);
            indegree[v] += 1;
        }
        let mut stack: Vec<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
        let mut order = Vec::with_capacity(n);
        while let Some(u) = stack.pop() {
            order.push(u);
            for &v in &adj[u] {
                indegree[v] -= 1;
                if indegree[v] == 0 {
                    stack.push(v);
                }
            }
        }
        if order.len() != n {
            return Err(TropicalAnalysisError::Cyclic);
        }

        let mut ef = vec![0.0_f64; n];
        let mut ef_lo = vec![0.0_f64; n];
        let mut ef_hi = vec![0.0_f64; n];
        let mut best_pred = vec![None; n];

        for &u in &order {
            let mut best_p = TROPICAL_NEG_INF;
            let mut pred_lo = self.release_times_s[u];
            let mut pred_hi = self.release_times_s[u];
            for &p in &preds[u] {
                if ef[p] > best_p {
                    best_p = ef[p];
                    best_pred[u] = Some(p);
                }
                pred_lo = pred_lo.max(ef_lo[p]);
                pred_hi = pred_hi.max(ef_hi[p]);
            }
            let start = best_p.max(self.release_times_s[u]);
            // If release time strictly dominates all predecessors, this task starts the critical chain.
            if self.release_times_s[u] > best_p {
                best_pred[u] = None;
            }
            ef[u] = start + self.latencies_s[u];
            if !ef[u].is_finite() {
                return Err(TropicalAnalysisError::NumericalOverflow);
            }
            ef_lo[u] = (pred_lo + self.latencies_s[u]).next_down();
            ef_hi[u] = (pred_hi + self.latencies_s[u]).next_up();
        }

        let terminals: Vec<usize> = (0..n).filter(|&i| adj[i].is_empty()).collect();
        let makespan_s = terminals.iter().map(|&i| ef[i]).fold(0.0_f64, f64::max);
        let makespan_lo_s = terminals.iter().map(|&i| ef_lo[i]).fold(0.0_f64, f64::max);
        let makespan_hi_s = terminals.iter().map(|&i| ef_hi[i]).fold(0.0_f64, f64::max);

        let sink = terminals
            .iter()
            .copied()
            .max_by(|&a, &b| ef[a].total_cmp(&ef[b]))
            .ok_or(TropicalAnalysisError::Cyclic)?;

        let mut path = vec![sink];
        let mut cur = sink;
        while let Some(p) = best_pred[cur] {
            path.push(p);
            cur = p;
        }
        path.reverse();

        let mut path_is_unique = terminals
            .iter()
            .copied()
            .filter(|&i| i != sink)
            .all(|i| ef_lo[sink] > ef_hi[i]);
        for pair in path.windows(2) {
            let chosen = pair[0];
            let child = pair[1];
            path_is_unique &= preds[child]
                .iter()
                .filter(|&&cand| cand != chosen)
                .all(|&cand| ef_lo[chosen] > ef_hi[cand]);
        }

        let mut lf = vec![makespan_s; n];
        for &u in order.iter().rev() {
            if !adj[u].is_empty() {
                let mut latest = makespan_s;
                for &v in &adj[u] {
                    latest = latest.min(lf[v] - self.latencies_s[v]);
                }
                lf[u] = latest;
            }
        }
        let slack_s: Vec<f64> = (0..n).map(|i| (lf[i] - ef[i]).max(0.0)).collect();

        let bottleneck_task = if path_is_unique {
            let mut ranked: Vec<usize> = path
                .iter()
                .copied()
                .filter(|&t| self.latencies_s[t] > 0.0)
                .collect();
            ranked.sort_by(|&a, &b| self.latencies_s[b].total_cmp(&self.latencies_s[a]));
            match ranked.as_slice() {
                [] => None,
                [only] => Some(*only),
                [first, second, ..] => {
                    if self.latencies_s[*first]
                        .total_cmp(&self.latencies_s[*second])
                        .is_eq()
                    {
                        None
                    } else {
                        Some(*first)
                    }
                }
            }
        } else {
            None
        };

        Ok(KitchenCriticalPath {
            makespan_s,
            makespan_lo_s,
            makespan_hi_s,
            path_is_unique,
            path,
            slack_s,
            earliest_finish_s: ef,
            bottleneck_task,
        })
    }
}

/// Karp's tropical eigenvalue (maximum cycle mean) for steady-state pipelined
/// kitchen throughput [s/batch]. Returns `Ok(None)` if the graph has no cycles.
#[allow(clippy::needless_range_loop)]
pub fn max_cycle_mean(matrix: &[Vec<f64>]) -> Result<Option<f64>, TropicalAnalysisError> {
    let n = matrix.len();
    if n > MAX_CYCLE_MATRIX_NODES {
        return Err(TropicalAnalysisError::ResourceLimit {
            resource: "matrix nodes",
            limit: MAX_CYCLE_MATRIX_NODES,
            observed: n,
        });
    }
    for row in matrix {
        if row.len() != n {
            return Err(TropicalAnalysisError::InvalidMatrix {
                reason: "matrix must be square",
            });
        }
        for &w in row {
            if w != TROPICAL_NEG_INF && !w.is_finite() {
                return Err(TropicalAnalysisError::InvalidMatrix {
                    reason: "weights must be finite or NEG_INF",
                });
            }
        }
    }
    if n == 0 {
        return Ok(None);
    }

    let mut d = vec![vec![TROPICAL_NEG_INF; n]; n + 1];
    for v in 0..n {
        d[0][v] = 0.0;
    }
    for k in 1..=n {
        for v in 0..n {
            let mut best = TROPICAL_NEG_INF;
            for (u, row) in matrix.iter().enumerate() {
                if d[k - 1][u] != TROPICAL_NEG_INF && row[v] != TROPICAL_NEG_INF {
                    let cand = d[k - 1][u] + row[v];
                    if !cand.is_finite() {
                        return Err(TropicalAnalysisError::NumericalOverflow);
                    }
                    best = best.max(cand);
                }
            }
            d[k][v] = best;
        }
    }

    let mut lambda = TROPICAL_NEG_INF;
    for v in 0..n {
        if d[n][v] == TROPICAL_NEG_INF {
            continue;
        }
        let mut worst = f64::INFINITY;
        for k in 0..n {
            if d[k][v] == TROPICAL_NEG_INF {
                continue;
            }
            let mean = (d[n][v] - d[k][v]) / (n - k) as f64;
            if !mean.is_finite() {
                return Err(TropicalAnalysisError::NumericalOverflow);
            }
            worst = worst.min(mean);
        }
        if worst.is_finite() {
            lambda = lambda.max(worst);
        }
    }
    if lambda == TROPICAL_NEG_INF {
        Ok(None)
    } else {
        Ok(Some(lambda))
    }
}

/// Deterministic nearest-rank percentile on a slice of tick values (`p` in `[0, 100]`).
#[must_use]
pub fn deterministic_percentile_u64(values: &[u64], percentile: u8) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let p = usize::from(percentile.min(100));
    if p == 0 {
        return sorted[0];
    }
    let rank = (p * sorted.len()).div_ceil(100);
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}
