//! Compositional max-plus multi-rate co-simulation latency and critical-circuit
//! bounds for `fs-ports` (Alien-Artifact Family 11; bead
//! `frankensim-alien-w2-root-wbmsu.13`).
//!
//! Wires L1 `fs-tropical` directly onto `fs-ports` coupled component graphs and
//! Wave 1's [`crate::dirac_egraph::find_minimal_tear_set`] tear-set extraction
//! without changing the frozen Component v1 contract (`COMPONENT_ABI_VERSION == 1`):
//!
//! - **Acyclic macro-step makespan**: cuts feedback tear edges (or accepts
//!   explicit tear-edge flags), multiplies each component's worst-case
//!   micro-step cost `w_i` by its multi-rate substep multiplicity `m_i` and
//!   algebraic-loop iteration cap `k_iter`, and evaluates exact max-plus
//!   makespan, critical path, per-component slack, and honest tied-path
//!   detection via `fs_tropical::TaskDag`.
//! - **Cyclic pipelined throughput (tropical eigenvalue)**: compiles the
//!   complete cyclic coupling graph (including feedback/tear edges) into a
//!   max-plus weight matrix (within `MAX_TROPICAL_MATRIX_NODES`) and computes
//!   the exact steady-state minimum cycle period via Karp's
//!   `fs_tropical::max_cycle_mean` and bounded `fs_tropical::brute_force_max_cycle`.
//! - **Audit loop**: provides a thin bridge to `fs_tropical::RecommendationAudit`
//!   so realized macro-step timings validate or refute predicted bottleneck wins.

use crate::dirac_egraph::{DiracEGraphError, find_minimal_tear_set};
use fs_tropical::{
    AuditEntry, MAX_BRUTE_FORCE_NODES, MAX_TASK_DAG_EDGES, MAX_TASK_DAG_NODES,
    MAX_TROPICAL_MATRIX_NODES, NEG_INF, RecommendationAudit, TaskDag, TropicalError,
    brute_force_max_cycle, max_cycle_mean,
};

/// One physics component participating in a multi-rate coupled macro-step.
#[derive(Debug, Clone, PartialEq)]
pub struct CoSimComponentTiming {
    /// Human-readable component name for diagnostic reports.
    pub name: String,
    /// Worst-case single micro-step duration (microseconds or consistent work units, `>= 0`).
    pub micro_step_us: f64,
    /// Number of micro-steps per coupled macro-step (`>= 1`).
    pub substeps: u32,
    /// Maximum algebraic-loop / IQN-ILS iterations executed per macro-step (`>= 1`).
    pub max_coupling_iters: u32,
}

impl CoSimComponentTiming {
    /// Effective worst-case stage duration inside one macro-step.
    #[must_use]
    pub fn effective_stage_us(&self) -> f64 {
        self.micro_step_us * f64::from(self.substeps) * f64::from(self.max_coupling_iters)
    }
}

/// Directed coupling dependency `(from -> to)` with optional data-transfer
/// overhead and feedback-tear flag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoSimCouplingEdge {
    /// Upstream component index.
    pub from: usize,
    /// Downstream component index.
    pub to: usize,
    /// Interface transfer / mapping overhead along this edge (`>= 0`, microseconds).
    pub transfer_overhead_us: f64,
    /// True if this edge closes an algebraic feedback loop (broken during one
    /// forward sweep, retained for cyclic pipelined throughput analysis).
    pub is_feedback_tear: bool,
}

/// Status of the cyclic Karp tropical-eigenvalue analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycleAnalysisStatus {
    /// Graph had no directed cycles (acyclic pipeline).
    Acyclic,
    /// Karp's maximum cycle mean was computed. Circuit enumeration has a smaller cap.
    Computed,
    /// Component count exceeded `fs_tropical::MAX_TROPICAL_MATRIX_NODES` (`256`);
    /// acyclic makespan remains valid while cyclic eigenvalue was omitted honestly.
    ExceedsMatrixCap,
}

/// Structured refusal for invalid co-simulation timing graphs or capacity caps.
#[derive(Debug, Clone, PartialEq)]
pub enum ScheduleBoundsError {
    /// Empty component list or exceeds `fs_tropical::MAX_TASK_DAG_NODES`.
    InvalidComponentCount {
        /// Supplied component count.
        count: usize,
    },
    /// Edge count exceeds `fs_tropical::MAX_TASK_DAG_EDGES`.
    TooManyEdges {
        /// Supplied edge count.
        edges: usize,
    },
    /// Component had non-finite/negative cost or zero substeps/iterations.
    InvalidComponentTiming {
        /// Offending component index.
        component: usize,
        /// Explanation.
        reason: &'static str,
    },
    /// Edge referenced an out-of-range component or negative/non-finite overhead.
    InvalidEdge {
        /// Edge index.
        edge_index: usize,
        /// Explanation.
        reason: &'static str,
    },
    /// Non-tear edges still contained a directed cycle (caller must mark or
    /// auto-tear feedback edges before acyclic makespan evaluation).
    UntornCycleRemaining,
    /// Underlying `fs_tropical` or `dirac_egraph` refusal.
    Tropical(TropicalError),
    /// Underlying tear-set extraction refusal.
    TearSet(DiracEGraphError),
}

impl From<TropicalError> for ScheduleBoundsError {
    fn from(err: TropicalError) -> Self {
        Self::Tropical(err)
    }
}

impl From<DiracEGraphError> for ScheduleBoundsError {
    fn from(err: DiracEGraphError) -> Self {
        Self::TearSet(err)
    }
}

/// Compositional max-plus worst-case latency and cyclic throughput certificate
/// for a multi-rate coupled co-simulation graph (Alien-Artifact Family 11).
#[derive(Debug, Clone, PartialEq)]
pub struct CoSimLatencyCertificate {
    /// Exact worst-case acyclic macro-step makespan (microseconds).
    pub macro_makespan_us: f64,
    /// One critical path (component indices from entry to exit with zero slack).
    pub critical_path_components: Vec<usize>,
    /// Per-component slack (microseconds); shortening a component by `<= slack`
    /// cannot reduce `macro_makespan_us`.
    pub per_component_slack_us: Vec<f64>,
    /// Certified unique bottleneck component when a single unique critical path
    /// exists; `None` whenever parallel critical paths tie honestly!
    pub unique_bottleneck: Option<usize>,
    /// True iff multiple parallel critical paths tie at `macro_makespan_us`.
    pub tied_critical_paths: bool,
    /// Ordered `tune_next` component ranking from `fs_tropical::TaskDag`.
    pub tune_next_order: Vec<usize>,
    /// Steady-state pipelined tropical eigenvalue (maximum cycle mean,
    /// microseconds/cycle) when the full coupling graph contains directed cycles.
    pub tropical_eigenvalue_us: Option<f64>,
    /// Supporting critical circuit when `n <= MAX_BRUTE_FORCE_NODES`.
    pub critical_circuit: Option<Vec<usize>>,
    /// Disposition of the cyclic Karp eigenvalue pass.
    pub cycle_status: CycleAnalysisStatus,
    /// Number of feedback edges torn to form the acyclic forward sweep DAG.
    pub tear_edges_used: usize,
    /// True when `n <= MAX_BRUTE_FORCE_NODES` and Karp's eigenvalue was
    /// agrees with enumeration within `1e-11 * (1 + abs(mean))`.
    pub verified_against_bruteforce: bool,
}

/// Automatically tear feedback loops using Wave 1's
/// [`crate::dirac_egraph::find_minimal_tear_set`] (marking incoming edges of
/// minimal feedback-vertex tear nodes as feedback tear edges) and then compile
/// the full [`CoSimLatencyCertificate`].
pub fn analyze_cosim_schedule_auto_tear(
    components: &[CoSimComponentTiming],
    edges: &[CoSimCouplingEdge],
) -> Result<CoSimLatencyCertificate, ScheduleBoundsError> {
    let n = components.len();
    if n == 0 || n > MAX_TASK_DAG_NODES {
        return Err(ScheduleBoundsError::InvalidComponentCount { count: n });
    }
    let raw_pairs: Vec<(usize, usize)> = edges.iter().map(|e| (e.from, e.to)).collect();
    let tear_report = find_minimal_tear_set(n, &raw_pairs)?;
    let tear_nodes = &tear_report.tear_nodes;

    let mut tagged = edges.to_vec();
    for edge in &mut tagged {
        if edge.from == edge.to || tear_nodes.contains(&edge.to) {
            edge.is_feedback_tear = true;
        }
    }
    analyze_cosim_schedule(components, &tagged)
}

/// Compile a [`CoSimLatencyCertificate`] for a multi-rate coupled system whose
/// feedback edges are explicitly tagged `is_feedback_tear = true`.
pub fn analyze_cosim_schedule(
    components: &[CoSimComponentTiming],
    edges: &[CoSimCouplingEdge],
) -> Result<CoSimLatencyCertificate, ScheduleBoundsError> {
    let n = components.len();
    if n == 0 || n > MAX_TASK_DAG_NODES {
        return Err(ScheduleBoundsError::InvalidComponentCount { count: n });
    }
    if edges.len() > MAX_TASK_DAG_EDGES {
        return Err(ScheduleBoundsError::TooManyEdges { edges: edges.len() });
    }

    let mut stage_costs = Vec::with_capacity(n);
    for (idx, c) in components.iter().enumerate() {
        if !c.micro_step_us.is_finite() || c.micro_step_us < 0.0 {
            return Err(ScheduleBoundsError::InvalidComponentTiming {
                component: idx,
                reason: "micro_step_us must be finite and >= 0",
            });
        }
        if c.substeps == 0 || c.max_coupling_iters == 0 {
            return Err(ScheduleBoundsError::InvalidComponentTiming {
                component: idx,
                reason: "substeps and max_coupling_iters must be >= 1",
            });
        }
        let eff = c.effective_stage_us();
        if !eff.is_finite() {
            return Err(ScheduleBoundsError::InvalidComponentTiming {
                component: idx,
                reason: "effective_stage_us overflowed",
            });
        }
        stage_costs.push(eff);
    }

    for (ei, e) in edges.iter().enumerate() {
        if e.from >= n || e.to >= n {
            return Err(ScheduleBoundsError::InvalidEdge {
                edge_index: ei,
                reason: "component index out of bounds",
            });
        }
        if !e.transfer_overhead_us.is_finite() || e.transfer_overhead_us < 0.0 {
            return Err(ScheduleBoundsError::InvalidEdge {
                edge_index: ei,
                reason: "transfer_overhead_us must be finite and >= 0",
            });
        }
    }

    // Build acyclic TaskDag over non-tear edges. Because `fs_tropical::TaskDag`
    // places weights on nodes, insert synthetic transfer-overhead nodes only
    // when an edge carries positive `transfer_overhead_us > 0.0` (preserving exact
    // longest-path makespan and per-component slack!).
    let mut node_latencies = stage_costs.clone();
    let mut dag_edges: Vec<(usize, usize)> = Vec::new();
    let mut tear_edges_used = 0usize;

    for e in edges {
        if e.is_feedback_tear {
            tear_edges_used += 1;
            continue;
        }
        if e.transfer_overhead_us > 0.0 {
            let transfer_node = node_latencies.len();
            if transfer_node >= MAX_TASK_DAG_NODES {
                return Err(ScheduleBoundsError::InvalidComponentCount {
                    count: transfer_node + 1,
                });
            }
            node_latencies.push(e.transfer_overhead_us);
            dag_edges.push((e.from, transfer_node));
            dag_edges.push((transfer_node, e.to));
        } else {
            dag_edges.push((e.from, e.to));
        }
    }

    if dag_edges.len() > MAX_TASK_DAG_EDGES {
        return Err(ScheduleBoundsError::TooManyEdges {
            edges: dag_edges.len(),
        });
    }

    let mut dag = TaskDag::new(node_latencies);
    for (u, v) in dag_edges {
        dag = dag.with_edge(u, v);
    }

    let cp = match dag.critical_path() {
        Ok(cp) => cp,
        Err(TropicalError::Cyclic) => return Err(ScheduleBoundsError::UntornCycleRemaining),
        Err(e) => return Err(ScheduleBoundsError::Tropical(e)),
    };
    let tune_raw = dag.tune_next()?;
    let bottleneck_raw = dag.bottleneck()?;

    // Project critical path, slack, and tune_next back onto the `n` real components.
    let critical_path_components: Vec<usize> = cp
        .path
        .iter()
        .copied()
        .filter(|&id| id < n)
        .collect();
    let per_component_slack_us = cp.slack[..n].to_vec();
    let tune_next_order: Vec<usize> = tune_raw.into_iter().filter(|&id| id < n).collect();
    let unique_bottleneck = bottleneck_raw.filter(|&id| id < n);
    // If `tune_next` returned empty despite positive makespan (fs_tropical's exact
    // tied-path honesty rule!), mark `tied_critical_paths = true`.
    let tied_critical_paths = cp.makespan > 0.0 && tune_next_order.is_empty();

    // Cyclic pipelined throughput analysis (Karp's tropical eigenvalue) over ALL
    // edges (including feedback tear edges). Edge weight w(u -> v) = stage_cost[u] + transfer(u, v).
    let (tropical_eigenvalue_us, critical_circuit_out, cycle_status, verified_against_bruteforce) =
        if n > MAX_TROPICAL_MATRIX_NODES {
            (None, None, CycleAnalysisStatus::ExceedsMatrixCap, false)
        } else {
            let mut mat = vec![vec![NEG_INF; n]; n];
            for e in edges {
                let w = stage_costs[e.from] + e.transfer_overhead_us;
                mat[e.from][e.to] = mat[e.from][e.to].max(w);
            }
            match max_cycle_mean(&mat)? {
                None => (None, None, CycleAnalysisStatus::Acyclic, false),
                Some(lambda) => {
                    // Enumeration yields both the circuit and its independent mean.
                    let (circuit, verified) = if n <= MAX_BRUTE_FORCE_NODES {
                        brute_force_max_cycle(&mat)?.map_or((None, false), |(cycle, mean)| {
                            let agrees = (lambda - mean).abs() <= 1e-11 * (1.0 + lambda.abs());
                            (Some(cycle), agrees)
                        })
                    } else {
                        (None, false)
                    };
                    (Some(lambda), circuit, CycleAnalysisStatus::Computed, verified)
                }
            }
        };

    Ok(CoSimLatencyCertificate {
        macro_makespan_us: cp.makespan,
        critical_path_components,
        per_component_slack_us,
        unique_bottleneck,
        tied_critical_paths,
        tune_next_order,
        tropical_eigenvalue_us,
        critical_circuit: critical_circuit_out,
        cycle_status,
        tear_edges_used,
        verified_against_bruteforce,
    })
}

/// Thin helper constructing a fresh `fs_tropical::RecommendationAudit` to
/// validate predicted co-simulation bottleneck speedups against realized runs.
#[must_use]
pub fn new_cosim_recommendation_audit() -> RecommendationAudit {
    RecommendationAudit::new()
}

/// Record one predicted-vs-realized bottleneck optimization outcome into `audit`.
pub fn record_cosim_audit_entry(
    audit: &mut RecommendationAudit,
    predicted_bottleneck: usize,
    predicted_gain: f64,
    realized_gain: f64,
) -> Result<(), ScheduleBoundsError> {
    audit.record(AuditEntry {
        recommended: predicted_bottleneck,
        predicted_gain,
        realized_gain,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comp(name: &str, us: f64, substeps: u32, iters: u32) -> CoSimComponentTiming {
        CoSimComponentTiming {
            name: name.into(),
            micro_step_us: us,
            substeps,
            max_coupling_iters: iters,
        }
    }

    #[test]
    fn cosim_acyclic_makespan_and_slack_invariance() {
        // Fluid (0): 50 us x 10 substeps = 500 us
        // Structure (1): 120 us x 2 substeps = 240 us (runs in parallel with Thermal)
        // Thermal (2): 80 us x 1 substep = 80 us (slack = 170 us including transfer)
        // Reducer (3): 60 us x 1 substep = 60 us
        // Edges: 0->1 (10 us overhead), 0->2 (0 us), 1->3 (0 us), 2->3 (0 us).
        // Critical path: 0 -> (10) -> 1 -> 3 = 500 + 10 + 240 + 60 = 810 us.
        let comps = vec![
            comp("fluid", 50.0, 10, 1),
            comp("structure", 120.0, 2, 1),
            comp("thermal", 80.0, 1, 1),
            comp("reducer", 60.0, 1, 1),
        ];
        let edges = vec![
            CoSimCouplingEdge { from: 0, to: 1, transfer_overhead_us: 10.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 0, to: 2, transfer_overhead_us: 0.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 1, to: 3, transfer_overhead_us: 0.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 2, to: 3, transfer_overhead_us: 0.0, is_feedback_tear: false },
        ];
        let cert = analyze_cosim_schedule(&comps, &edges).expect("schedule");
        assert!((cert.macro_makespan_us - 810.0).abs() < 1e-12);
        assert_eq!(cert.critical_path_components, vec![0, 1, 3]);
        assert!((cert.per_component_slack_us[2] - 170.0).abs() < 1e-12);
        assert_eq!(cert.unique_bottleneck, Some(0));
        assert!(!cert.tied_critical_paths);
        assert_eq!(cert.cycle_status, CycleAnalysisStatus::Acyclic);

        // Shortening non-critical Thermal (2) by 70 us (<= 170 slack) leaves makespan unchanged!
        let mut comps_fast_thermal = comps.clone();
        comps_fast_thermal[2].micro_step_us = 10.0;
        let cert2 = analyze_cosim_schedule(&comps_fast_thermal, &edges).expect("fast thermal");
        assert!((cert2.macro_makespan_us - 810.0).abs() < 1e-12);

        // Shortening critical Fluid (0) by 10 us/substep (100 us total) cuts makespan by 100 us!
        let mut comps_fast_fluid = comps;
        comps_fast_fluid[0].micro_step_us = 40.0;
        let cert3 = analyze_cosim_schedule(&comps_fast_fluid, &edges).expect("fast fluid");
        assert!((cert3.macro_makespan_us - 710.0).abs() < 1e-12);
        let mut audit = new_cosim_recommendation_audit();
        let gain = cert.macro_makespan_us - cert3.macro_makespan_us;
        record_cosim_audit_entry(&mut audit, cert.unique_bottleneck.unwrap(), 100.0, gain)
            .unwrap();
        assert_eq!(audit.hit_rate(), 1.0);
    }

    #[test]
    fn g0_cycle_mean_survives_the_enumeration_cap() {
        let n = MAX_BRUTE_FORCE_NODES + 1;
        let components = vec![comp("stage", 2.0, 1, 1); n];
        let mut edges: Vec<_> = (0..n)
            .map(|from| CoSimCouplingEdge {
                from,
                to: (from + 1) % n,
                transfer_overhead_us: 1.0,
                is_feedback_tear: false,
            })
            .collect();
        assert!(matches!(
            analyze_cosim_schedule(&components, &edges),
            Err(ScheduleBoundsError::UntornCycleRemaining)
        ));
        edges[n - 1].is_feedback_tear = true;
        let cert = analyze_cosim_schedule(&components, &edges).unwrap();
        assert_eq!(cert.macro_makespan_us, (3 * n - 1) as f64);
        assert_eq!(cert.tropical_eigenvalue_us, Some(3.0));
        assert_eq!(cert.cycle_status, CycleAnalysisStatus::Computed);
        assert_eq!(cert.critical_circuit, None);
        assert!(!cert.verified_against_bruteforce);
    }

    #[test]
    fn cosim_tied_critical_paths_honesty() {
        // Symmetric two-branch DAG: 0 -> 1 -> 3 and 0 -> 2 -> 3 with identical 100 us branches.
        let comps = vec![
            comp("in", 20.0, 1, 1),
            comp("branch_a", 100.0, 1, 1),
            comp("branch_b", 100.0, 1, 1),
            comp("out", 20.0, 1, 1),
        ];
        let edges = vec![
            CoSimCouplingEdge { from: 0, to: 1, transfer_overhead_us: 0.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 0, to: 2, transfer_overhead_us: 0.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 1, to: 3, transfer_overhead_us: 0.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 2, to: 3, transfer_overhead_us: 0.0, is_feedback_tear: false },
        ];
        let cert = analyze_cosim_schedule(&comps, &edges).expect("tied");
        assert!((cert.macro_makespan_us - 140.0).abs() < 1e-12);
        assert!(cert.tied_critical_paths);
        assert_eq!(cert.unique_bottleneck, None);
    }

    #[test]
    fn dirac_egraph_tear_set_to_tropical_certificate_e2e() {
        // Coupled FSI + Thermal feedback network:
        // 0 (Fluid, 40us x 4 substeps x 3 IQN iters = 480us) <-> 1 (Solid, 150us x 1 x 3 = 450us)
        // 1 -> 2 (Thermal, 60us) -> 0 (slow feedback)
        let comps = vec![
            comp("fluid_lbm", 40.0, 4, 3),
            comp("solid_fem", 150.0, 1, 3),
            comp("thermal", 60.0, 1, 1),
        ];
        let edges = vec![
            CoSimCouplingEdge { from: 0, to: 1, transfer_overhead_us: 15.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 1, to: 0, transfer_overhead_us: 15.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 1, to: 2, transfer_overhead_us: 5.0, is_feedback_tear: false },
            CoSimCouplingEdge { from: 2, to: 0, transfer_overhead_us: 5.0, is_feedback_tear: false },
        ];

        let cert = analyze_cosim_schedule_auto_tear(&comps, &edges).expect("auto tear");
        // Dominant cycle is 0 <-> 1: ((480 + 15) + (450 + 15)) / 2 = 480.0 us/hop!
        // Secondary cycle 0 -> 1 -> 2 -> 0: ((480+15) + (450+5) + (60+5)) / 3 = 338.33 us/hop.
        let lambda = cert.tropical_eigenvalue_us.expect("cyclic eigenvalue");
        assert!((lambda - 480.0).abs() < 1e-10, "lambda={lambda}");
        assert!(cert.verified_against_bruteforce);
        assert!(cert.tear_edges_used >= 1);
        assert_eq!(cert.cycle_status, CycleAnalysisStatus::Computed);

        eprintln!(
            "TROPICAL_COSIM_E2E makespan_us={:.1} tear_edges={} crit_path={:?} lambda_us={:.1} crit_circuit={:?} bf_verified={}",
            cert.macro_makespan_us,
            cert.tear_edges_used,
            cert.critical_path_components,
            lambda,
            cert.critical_circuit,
            cert.verified_against_bruteforce,
        );
    }

    #[test]
    fn cosim_invalid_inputs_refuse_typed() {
        let bad = vec![comp("bad", -1.0, 1, 1)];
        assert!(matches!(
            analyze_cosim_schedule(&bad, &[]),
            Err(ScheduleBoundsError::InvalidComponentTiming { component: 0, .. })
        ));
        let zero_sub = vec![comp("z", 10.0, 0, 1)];
        assert!(matches!(
            analyze_cosim_schedule(&zero_sub, &[]),
            Err(ScheduleBoundsError::InvalidComponentTiming { component: 0, .. })
        ));
    }
}
