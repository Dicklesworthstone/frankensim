//! Tropical `(max, +)` compositional pre-flight resource enforcer for
//! `AGENTS.md` RULE 1.1 (at most 16 GiB RAM, 8 cores, 3600 s wall time),
//! backed directly by Layer-L1 [`fs_tropical`] and [`fs_session`]
//! (bead `frankensim-rc-1109-root-3gc12.28.29`, Artifact G11).
//!
//! Instead of waiting for post-hoc OOM kills or shell timeouts after tens of
//! gigabytes have already been allocated, this gate evaluates a lightweight
//! compositional task-DAG over solver stages BEFORE allocating solver arrays:
//! - Acyclic pipeline makespan, critical path, slack, and unique bottleneck
//!   stage come from [`fs_tropical::TaskDag::critical_path`] and
//!   [`fs_tropical::TaskDag::bottleneck`].
//! - Multi-rate periodic co-simulation loops are bounded via Karp's tropical
//!   eigenvalue [`fs_tropical::max_cycle_mean`] and
//!   [`fs_tropical::critical_circuit`].
//! - Peak concurrent RAM and cores across parallel DAG branches are computed by
//!   exact sweep-line composition over the tropical earliest-start schedule
//!   (sequential chains take `max` via [`fs_tropical::oplus`]; overlapping
//!   parallel branches sum concurrent RAM and cores).
//! - Expected-loss decision theory chooses between `Admit`,
//!   `SuggestCoarserRung`, and `RefusePreflight` using the calibrated asymmetric
//!   loss matrix (`host_oom_crash = 10_000`, `false_refusal = 5`,
//!   `clean_admit = 0`).
//! - Empirical bound soundness and tuning hit rate feed directly into
//!   [`fs_tropical::RecommendationAudit`].
//!
//! Fail-closed contract:
//! - Any stage with [`SolverFamily::Unknown`] refuses with
//!   `preflight.missing_resource_curve` rather than admitting optimistically.
//! - Any unintended cycle in an acyclic stage graph propagates
//!   [`TropicalError::Cyclic`] into a hard preflight refusal.
//! - Any composed peak RAM above `RULE_1_1_MAX_HOST_BYTES` (16 GiB), peak
//!   concurrent cores above `RULE_1_1_MAX_THREADS` (8), or critical-path
//!   makespan above `RULE_1_1_MAX_WALL_S` (3600 s) refuses BEFORE solver
//!   workspace allocation unless an explicit validated [`OwnerBudgetOverride`]
//!   is supplied (or `PreflightMode::Shadow` is explicitly selected for
//!   shadow telemetry collection).

#![deny(unsafe_code)]

use std::fmt::Write as _;
use std::time::Instant;

use fs_fsim::{AdmittedAssembly, AssemblyAnalysisMode};
use fs_scenario::assembly::draft::{DraftGeometrySource, FidelityRung, PrimitiveShape, StepPolicy};
use fs_session::{
    ActionableRefusal, HostPreflight, OsLimitProbe, OwnerBudgetOverride, PreflightAdmission,
    RULE_1_1_MAX_HOST_BYTES, RULE_1_1_MAX_THREADS, RULE_1_1_MAX_WALL_S, Rule11Limits,
};
use fs_tropical::{
    AuditEntry, CriticalPath, NEG_INF, RecommendationAudit, TaskDag, TropicalError,
    critical_circuit, max_cycle_mean, oplus, otimes,
};

use crate::cli_output::push_json_string;

/// Budget cap for the preflight evaluator itself (10 ms wall time target).
pub const PREFLIGHT_SELF_WALL_BUDGET_MS: f64 = 10.0;
/// Budget cap for the preflight evaluator itself (1 MiB RAM target).
pub const PREFLIGHT_SELF_RAM_BUDGET_BYTES: u64 = 1024 * 1024;
/// Borderline utilization threshold (80% of ceiling triggers coarser-rung advisory).
pub const BORDERLINE_UTILIZATION_RATIO: f64 = 0.80;

/// Calibrated solver families with conservative pre-flight resource curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverFamily {
    /// 3D D3Q19 LBM + solid conduction voxel CHT (`cooling-cht` and voxel assemblies).
    VoxelCht,
    /// Coupled ODE/DAE port-Hamiltonian `fs-system` assembly integration.
    AssemblySystem,
    /// Outer design-optimization or UQ sweep over an assembly evaluator.
    StudySweep,
    /// Dense boundary-element acoustic impedance matrix ($O(N^2)$ RAM, $O(N^3)$ LU).
    BemAcoustic,
    /// Sparse finite-element thermal/structural conduction solver.
    FemConduction,
    /// Standalone Lattice-Boltzmann fluid lattice.
    LbmFluid,
    /// Kitchen appliance coupled thermal/food/ventilation workflow.
    KitchenAppliance,
    /// V&V scorecard harvest / case-matrix orchestration.
    VvHarvest,
    /// Undeclared solver family — MUST fail closed!
    Unknown,
}

impl SolverFamily {
    /// Stable machine-readable family identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VoxelCht => "voxel-cht",
            Self::AssemblySystem => "assembly-system",
            Self::StudySweep => "study-sweep",
            Self::BemAcoustic => "bem-acoustic",
            Self::FemConduction => "fem-conduction",
            Self::LbmFluid => "lbm-fluid",
            Self::KitchenAppliance => "kitchen-appliance",
            Self::VvHarvest => "vv-harvest",
            Self::Unknown => "unknown",
        }
    }

    /// Return the calibrated conservative resource service curve for this
    /// solver family, or `None` for [`Self::Unknown`] (fail-closed!).
    #[must_use]
    pub const fn resource_curve(self) -> Option<ResourceCurve> {
        match self {
            Self::VoxelCht => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 16 * 1024 * 1024,
                linear_ram_bytes_per_dof: 384, // 2x19 f64 D3Q19 + T + solid + scratch
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 0,
                base_wall_ms: 8.0,
                linear_wall_ns_per_dof_step: 140.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.72,
            }),
            Self::AssemblySystem => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 256 * 1024,
                linear_ram_bytes_per_dof: 8_192,
                quadratic_ram_bytes_per_dof2: 16, // dense Jacobian + LU work
                trace_ram_bytes_per_dof_step: 48, // retained EntitySample + ledger rows
                base_wall_ms: 2.0,
                linear_wall_ns_per_dof_step: 6_500.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.25,
            }),
            Self::StudySweep => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 16 * 1024 * 1024,
                linear_ram_bytes_per_dof: 16_384,
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 64,
                base_wall_ms: 15.0,
                linear_wall_ns_per_dof_step: 12_000.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.80,
            }),
            Self::BemAcoustic => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 32 * 1024 * 1024,
                linear_ram_bytes_per_dof: 4_096,
                // Dense complex f64 BEM impedance matrix (16 B/entry) + LU factor & RHS workspace (~48 B * N^2).
                // At N = 38_000 nodes (vibraphone bar+resonator BEM), 48 * 38_000^2 ≈ 69.3 GiB (> 65 GiB).
                quadratic_ram_bytes_per_dof2: 48,
                trace_ram_bytes_per_dof_step: 0,
                base_wall_ms: 20.0,
                linear_wall_ns_per_dof_step: 2_500.0,
                // O(N^3) dense LU per frequency step (~2.0 ns * N^3 / cores).
                cubic_wall_ns_per_dof3: 2.0,
                parallel_efficiency: 0.78,
            }),
            Self::FemConduction => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 12 * 1024 * 1024,
                linear_ram_bytes_per_dof: 512,
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 8,
                base_wall_ms: 6.0,
                linear_wall_ns_per_dof_step: 320.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.70,
            }),
            Self::LbmFluid => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 16 * 1024 * 1024,
                linear_ram_bytes_per_dof: 320,
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 0,
                base_wall_ms: 8.0,
                linear_wall_ns_per_dof_step: 110.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.75,
            }),
            Self::KitchenAppliance => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 8 * 1024 * 1024,
                linear_ram_bytes_per_dof: 1_024,
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 32,
                base_wall_ms: 5.0,
                linear_wall_ns_per_dof_step: 1_500.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.50,
            }),
            Self::VvHarvest => Some(ResourceCurve {
                family: self,
                base_ram_bytes: 32 * 1024 * 1024,
                linear_ram_bytes_per_dof: 4_096,
                quadratic_ram_bytes_per_dof2: 0,
                trace_ram_bytes_per_dof_step: 0,
                base_wall_ms: 15.0,
                linear_wall_ns_per_dof_step: 2_000.0,
                cubic_wall_ns_per_dof3: 0.0,
                parallel_efficiency: 0.75,
            }),
            Self::Unknown => None,
        }
    }
}

/// Calibrated conservative resource service curve for a solver family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResourceCurve {
    /// Solver family this curve models.
    pub family: SolverFamily,
    /// Fixed runtime overhead in bytes (arenas, tables, metadata).
    pub base_ram_bytes: u64,
    /// Linear memory cost per degree of freedom in bytes.
    pub linear_ram_bytes_per_dof: u64,
    /// Quadratic dense-operator memory cost per `dof^2` in bytes (e.g., BEM).
    pub quadratic_ram_bytes_per_dof2: u64,
    /// Retained trajectory memory cost per `dof * steps` in bytes.
    pub trace_ram_bytes_per_dof_step: u64,
    /// Fixed startup/teardown wall latency in milliseconds.
    pub base_wall_ms: f64,
    /// Linear per-`(dof * steps)` wall latency in nanoseconds (single-core).
    pub linear_wall_ns_per_dof_step: f64,
    /// Dense cubic per-`(dof^3 * steps)` wall latency in nanoseconds (single-core).
    pub cubic_wall_ns_per_dof3: f64,
    /// Amdahl parallel efficiency factor in `(0, 1]` for multi-core scaling.
    pub parallel_efficiency: f64,
}

impl ResourceCurve {
    /// Conservative upper-bound peak RAM in bytes (overflow-saturating).
    #[must_use]
    pub fn peak_ram_bytes(&self, dof: u64, steps: u64) -> u64 {
        let d = u128::from(dof);
        let s = u128::from(steps.max(1));
        let base = u128::from(self.base_ram_bytes);
        let lin = d.saturating_mul(u128::from(self.linear_ram_bytes_per_dof));
        let quad = d
            .saturating_mul(d)
            .saturating_mul(u128::from(self.quadratic_ram_bytes_per_dof2));
        let trace = d
            .saturating_mul(s)
            .saturating_mul(u128::from(self.trace_ram_bytes_per_dof_step));
        let total = base
            .saturating_add(lin)
            .saturating_add(quad)
            .saturating_add(trace);
        u64::try_from(total).unwrap_or(u64::MAX)
    }

    /// Conservative upper-bound wall time in milliseconds.
    #[must_use]
    pub fn wall_ms(&self, dof: u64, steps: u64, cores: u32) -> f64 {
        let d = dof as f64;
        let s = steps.max(1) as f64;
        let c = f64::from(cores.max(1));
        let eff = self.parallel_efficiency.clamp(0.05, 1.0);
        // Amdahl speedup: 1 / ((1 - eff) + eff / c)
        let speedup = 1.0 / ((1.0 - eff) + eff / c);
        let lin_ms = (self.linear_wall_ns_per_dof_step * d * s) * 1.0e-6;
        let cubic_ms = (self.cubic_wall_ns_per_dof3 * d * d * d * s) * 1.0e-6;
        let total = self.base_wall_ms + (lin_ms + cubic_ms) / speedup;
        if total.is_finite() {
            total
        } else {
            f64::MAX * 0.25
        }
    }

    /// Compute the largest integer `dof` that fits within both `ram_limit_bytes`
    /// and `wall_limit_ms` (binary search over `[1, current_dof]`).
    #[must_use]
    pub fn max_fitting_dof(
        &self,
        current_dof: u64,
        steps: u64,
        cores: u32,
        ram_limit_bytes: u64,
        wall_limit_ms: f64,
    ) -> u64 {
        if current_dof == 0 {
            return 0;
        }
        let fits = |dof: u64| {
            self.peak_ram_bytes(dof, steps) <= ram_limit_bytes
                && self.wall_ms(dof, steps, cores) <= wall_limit_ms
        };
        if !fits(1) {
            return 0;
        }
        if fits(current_dof) {
            return current_dof;
        }
        let mut lo = 1_u64;
        let mut hi = current_dof;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// One logical stage in a pre-flight resource pipeline DAG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineStage {
    /// Human-readable stage name (e.g. `"bem-impedance-lu"`, `"run-transient"`).
    pub name: String,
    /// Calibrated solver family owning this stage's resource curve.
    pub family: SolverFamily,
    /// Degrees of freedom (cells, nodes, states, or cases).
    pub dof: u64,
    /// Discrete time steps, frequencies, or outer iterations.
    pub steps: u64,
    /// Requested concurrent CPU cores for this stage.
    pub cores: u32,
    /// Additional explicitly declared memory bytes (e.g. retained pack buffers).
    pub extra_ram_bytes: u64,
}

impl PipelineStage {
    /// Construct a new pipeline stage.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        family: SolverFamily,
        dof: u64,
        steps: u64,
        cores: u32,
    ) -> Self {
        Self {
            name: name.into(),
            family,
            dof,
            steps,
            cores: cores.max(1),
            extra_ram_bytes: 0,
        }
    }

    /// Attach additional explicitly declared memory bytes.
    #[must_use]
    pub const fn with_extra_ram_bytes(mut self, extra_ram_bytes: u64) -> Self {
        self.extra_ram_bytes = extra_ram_bytes;
        self
    }
}

/// Explicit multi-rate periodic co-simulation coupling loop analyzed via Karp's
/// tropical eigenvalue (`max_cycle_mean`) and `critical_circuit`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultirateLoop {
    /// Stage names indexing the dense `n x n` coupling matrix (`n <= 10`).
    pub stage_names: Vec<String>,
    /// Max-plus coupling latency matrix in milliseconds (`NEG_INF` = no edge).
    pub weight_matrix_ms: Vec<Vec<f64>>,
    /// Number of periodic co-simulation macro-cycles planned.
    pub macro_cycles: u64,
}

/// Compositional task DAG evaluated before solver memory allocation.
#[derive(Debug, Clone, PartialEq)]
pub struct PreflightPipeline {
    /// Descriptive subject label (assembly name, study id, or command).
    pub subject: String,
    /// Ordered stages in the pipeline.
    pub stages: Vec<PipelineStage>,
    /// Precedence edges `(from_idx, to_idx)`.
    pub edges: Vec<(usize, usize)>,
    /// Optional explicit multi-rate periodic coupling loop.
    pub multirate_loop: Option<MultirateLoop>,
}

impl PreflightPipeline {
    /// Create an empty pipeline for `subject`.
    #[must_use]
    pub fn new(subject: impl Into<String>) -> Self {
        Self {
            subject: subject.into(),
            stages: Vec::new(),
            edges: Vec::new(),
            multirate_loop: None,
        }
    }

    /// Append a stage and return its index.
    pub fn push_stage(&mut self, stage: PipelineStage) -> usize {
        let idx = self.stages.len();
        self.stages.push(stage);
        idx
    }

    /// Add a precedence edge `from -> to`.
    pub fn add_edge(&mut self, from: usize, to: usize) {
        self.edges.push((from, to));
    }

    /// Attach an explicit multi-rate periodic loop for tropical eigenvalue checks.
    pub fn set_multirate_loop(&mut self, multirate: MultirateLoop) {
        self.multirate_loop = Some(multirate);
    }
}

/// Operating mode for the Tropical pre-flight enforcer (supports clean rollback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreflightMode {
    /// Log predicted vs ceiling envelopes and allow execution (shadow telemetry).
    Shadow,
    /// Refuse execution before allocating solver workspaces when ceilings are exceeded.
    Enforce,
}

impl PreflightMode {
    /// Stable label for receipts and diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shadow => "shadow",
            Self::Enforce => "enforce",
        }
    }

    /// Resolve mode from `FRANKENSIM_PREFLIGHT_MODE` (`shadow` vs `enforce`),
    /// defaulting fail-closed to [`Self::Enforce`].
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("FRANKENSIM_PREFLIGHT_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("shadow") => Self::Shadow,
            _ => Self::Enforce,
        }
    }
}

/// Latent resource state for the G11 expected-loss decision core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreflightState {
    /// Comfortably below RULE 1.1 ceilings (`< 80%` utilization).
    WithinBudget,
    /// High utilization (`[80%, 100%]`) with non-trivial exceedance risk.
    Borderline,
    /// Predicted envelope exceeds RULE 1.1 RAM, core, or wall ceiling.
    OomOrTimeout,
}

impl PreflightState {
    /// Stable state label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WithinBudget => "within_budget",
            Self::Borderline => "borderline",
            Self::OomOrTimeout => "oom_or_timeout",
        }
    }
}

/// Bayes-optimal decision action selected by the G11 loss matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreflightAction {
    /// Admit directly without modification.
    Admit,
    /// Admit with explicit warning recommending a coarser fidelity rung / fewer nodes.
    SuggestCoarserRung,
    /// Hard pre-flight refusal before workspace allocation.
    RefusePreflight,
}

impl PreflightAction {
    /// Stable action label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Admit => "admit",
            Self::SuggestCoarserRung => "suggest_coarser_rung",
            Self::RefusePreflight => "refuse_preflight",
        }
    }
}

/// Asymmetric expected-loss matrix mandated by Artifact G11.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreflightLossMatrix {
    /// Catastrophic loss of a host OOM crash or runaway wall timeout.
    pub host_oom_crash: f64,
    /// Friction cost of refusing a borderline or runnable job.
    pub false_refusal: f64,
    /// Loss of a clean admission within budget.
    pub clean_admit: f64,
    /// Mild advisory cost of warning on a borderline job.
    pub coarser_rung_advisory: f64,
}

impl Default for PreflightLossMatrix {
    fn default() -> Self {
        Self {
            host_oom_crash: 10_000.0,
            false_refusal: 5.0,
            clean_admit: 0.0,
            coarser_rung_advisory: 1.5,
        }
    }
}

impl PreflightLossMatrix {
    /// Choose the Bayes-optimal action minimizing expected loss given utilization
    /// `u = max(ram_ratio, wall_ratio, core_ratio)`.
    #[must_use]
    pub fn decide(&self, utilization: f64) -> (PreflightState, PreflightAction, f64) {
        let state = if utilization > 1.0 || !utilization.is_finite() {
            PreflightState::OomOrTimeout
        } else if utilization >= BORDERLINE_UTILIZATION_RATIO {
            PreflightState::Borderline
        } else {
            PreflightState::WithinBudget
        };

        // Calibrated exceedance probability p(OOM/timeout | u):
        // - u <= 0.80: conservative curve implies negligible exceedance (< 1e-4)
        // - 0.80 < u <= 1.0: smooth rise up to 0.04 at u = 1.0 (below 5/10000? no,
        //   for borderline [0.80, 1.0] we surface SuggestCoarserRung; for u > 1.0
        //   p_exceed approaches 1.0 so RefusePreflight strictly dominates).
        let (p_within, p_border, p_exceed) = match state {
            PreflightState::WithinBudget => (0.9999, 0.0001, 0.0),
            PreflightState::Borderline => {
                let frac = ((utilization - BORDERLINE_UTILIZATION_RATIO)
                    / (1.0 - BORDERLINE_UTILIZATION_RATIO))
                    .clamp(0.0, 1.0);
                let p_exc = 0.0002 * frac;
                (0.2 * (1.0 - frac), 1.0 - 0.2 * (1.0 - frac) - p_exc, p_exc)
            }
            PreflightState::OomOrTimeout => (0.0, 0.02, 0.98),
        };

        let loss_admit = p_within * self.clean_admit
            + p_border * (self.coarser_rung_advisory * 2.0)
            + p_exceed * self.host_oom_crash;
        let loss_suggest = p_within * self.coarser_rung_advisory
            + p_border * self.coarser_rung_advisory
            + p_exceed * (0.85 * self.host_oom_crash);
        let loss_refuse = (p_within + p_border) * self.false_refusal + p_exceed * self.clean_admit;

        let (action, best_loss) = if state == PreflightState::OomOrTimeout
            || (loss_refuse <= loss_admit && loss_refuse <= loss_suggest)
        {
            (PreflightAction::RefusePreflight, loss_refuse)
        } else if loss_suggest < loss_admit {
            (PreflightAction::SuggestCoarserRung, loss_suggest)
        } else {
            (PreflightAction::Admit, loss_admit)
        };
        (state, action, best_loss)
    }
}

/// Configuration for evaluating a [`PreflightPipeline`].
#[derive(Debug, Clone)]
pub struct PreflightConfig {
    /// Enforcement vs shadow mode.
    pub mode: PreflightMode,
    /// Standing RULE 1.1 limits (may be tightened by caller assembly/study budgets).
    pub limits: Rule11Limits,
    /// Optional explicit written owner authorization overriding RULE 1.1 ceilings.
    pub owner_override: Option<OwnerBudgetOverride>,
    /// Expected-loss matrix.
    pub loss_matrix: PreflightLossMatrix,
    /// Optional OS probe override (defaults to `OsLimitProbe::fallback()` in unit
    /// tests or `HostPreflight::from_host()` in production).
    pub os_probe: Option<OsLimitProbe>,
}

impl Default for PreflightConfig {
    fn default() -> Self {
        Self {
            mode: PreflightMode::from_env(),
            limits: Rule11Limits::STANDING,
            owner_override: None,
            loss_matrix: PreflightLossMatrix::default(),
            os_probe: None,
        }
    }
}

impl PreflightConfig {
    /// Narrow the effective ceilings against a caller-declared assembly or study
    /// budget (never raising above RULE 1.1 without an explicit owner override).
    #[must_use]
    pub fn with_declared_budget(mut self, wall_budget_s: f64, mem_budget_bytes: u64) -> Self {
        if wall_budget_s.is_finite() && wall_budget_s > 0.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let wall_ceil = wall_budget_s.ceil() as u64;
            self.limits.max_wall_s = self.limits.max_wall_s.min(wall_ceil.max(1));
        }
        if mem_budget_bytes > 0 {
            self.limits.max_host_bytes = self.limits.max_host_bytes.min(mem_budget_bytes);
        }
        self
    }

    /// Return effective ceilings after validating any explicit `OwnerBudgetOverride`.
    fn effective_ceilings(&self) -> Result<(u64, u32, u64, Option<String>), ActionableRefusal> {
        let mut max_bytes = self.limits.max_host_bytes;
        let mut max_threads = self.limits.max_threads;
        let mut max_wall_s = self.limits.max_wall_s;
        let mut override_digest = None;

        if let Some(ov) = &self.owner_override {
            ov.validate()?;
            if let Some(b) = ov.max_host_bytes {
                max_bytes = b;
            }
            if let Some(t) = ov.max_threads {
                max_threads = t;
            }
            if let Some(w) = ov.max_wall_s {
                max_wall_s = w;
            }
            override_digest = Some(ov.digest().to_hex());
        } else {
            // Without an explicit validated written override, never exceed standing RULE 1.1.
            max_bytes = max_bytes.min(RULE_1_1_MAX_HOST_BYTES);
            max_threads = max_threads.min(RULE_1_1_MAX_THREADS);
            max_wall_s = max_wall_s.min(RULE_1_1_MAX_WALL_S);
        }

        // Cross-check against HostPreflight OS ceilings when available.
        let host = match self.os_probe {
            Some(probe) => HostPreflight::with_probe(probe),
            None => HostPreflight::from_host(),
        };
        if self.owner_override.is_none() {
            max_bytes = max_bytes.min(host.effective_host_bytes_ceiling());
            max_threads = max_threads.min(host.effective_threads_ceiling());
            max_wall_s = max_wall_s.min(host.effective_wall_s_ceiling());
        }

        Ok((max_bytes, max_threads, max_wall_s, override_digest))
    }
}

/// Complete structured evaluation receipt produced by the Tropical pre-flight gate.
#[derive(Debug, Clone, PartialEq)]
pub struct PreflightReport {
    /// Subject evaluated.
    pub subject: String,
    /// Enforcement or shadow mode used.
    pub mode: PreflightMode,
    /// Latent budget state.
    pub state: PreflightState,
    /// Decision-theoretic action.
    pub action: PreflightAction,
    /// Minimum expected loss achieved by `action`.
    pub expected_loss: f64,
    /// Composed peak concurrent RAM across parallel DAG branches in bytes.
    pub predicted_peak_ram_bytes: u64,
    /// Effective RAM ceiling in bytes.
    pub limit_ram_bytes: u64,
    /// Tropical critical-path makespan in milliseconds.
    pub predicted_wall_ms: f64,
    /// Directed-rounding lower bound on tropical makespan in milliseconds.
    pub predicted_wall_lo_ms: f64,
    /// Directed-rounding upper bound on tropical makespan in milliseconds.
    pub predicted_wall_hi_ms: f64,
    /// Effective wall-clock ceiling in milliseconds.
    pub limit_wall_ms: f64,
    /// Peak concurrent CPU cores across overlapping DAG stages.
    pub predicted_peak_cores: u32,
    /// Effective CPU core ceiling.
    pub limit_cores: u32,
    /// Stage names along the tropical critical path (source -> sink).
    pub critical_path: Vec<String>,
    /// Certified unique bottleneck stage name (from `TaskDag::bottleneck()`), if unique.
    pub bottleneck_stage: Option<String>,
    /// Fallback dominant RAM stage name when RAM exceeds ceiling.
    pub dominant_ram_stage: Option<String>,
    /// Concrete recommended maximum DOF for the bottleneck stage so it fits inside ceilings.
    pub recommended_max_dof: Option<u64>,
    /// Multi-rate tropical eigenvalue (maximum cycle mean in ms/cycle), if cyclic loop attached.
    pub multirate_cycle_mean_ms: Option<f64>,
    /// Multi-rate critical circuit stage names, if cyclic loop attached.
    pub multirate_critical_circuit: Option<Vec<String>>,
    /// Wall-clock self-overhead of running this pre-flight check in milliseconds.
    pub preflight_eval_ms: f64,
    /// Validated `OwnerBudgetOverride` BLAKE3 digest when an override was used.
    pub owner_override_digest: Option<String>,
    /// Underlying `HostPreflight` admission receipt when admitted.
    pub host_admission: Option<PreflightAdmission>,
}

impl PreflightReport {
    /// Render canonical single-line deterministic JSON for telemetry and E2E logs.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"schema\":\"frankensim.preflight.tropical.v1\",\"subject\":");
        push_json_string(&mut out, &self.subject);
        out.push_str(",\"mode\":");
        push_json_string(&mut out, self.mode.as_str());
        out.push_str(",\"state\":");
        push_json_string(&mut out, self.state.as_str());
        out.push_str(",\"verdict\":");
        push_json_string(&mut out, self.action.as_str());
        let _ = write!(
            out,
            ",\"expected_loss\":{:.6},\"predicted_ram_bytes\":{},\"predicted_ram_mb\":{:.3},\"limit_ram_bytes\":{},\"predicted_ms\":{:.3},\"predicted_lo_ms\":{:.3},\"predicted_hi_ms\":{:.3},\"limit_ms\":{:.3},\"predicted_cores\":{},\"limit_cores\":{},\"preflight_eval_ms\":{:.4}",
            self.expected_loss,
            self.predicted_peak_ram_bytes,
            self.predicted_peak_ram_bytes as f64 / (1024.0 * 1024.0),
            self.limit_ram_bytes,
            self.predicted_wall_ms,
            self.predicted_wall_lo_ms,
            self.predicted_wall_hi_ms,
            self.limit_wall_ms,
            self.predicted_peak_cores,
            self.limit_cores,
            self.preflight_eval_ms,
        );
        out.push_str(",\"bottleneck\":");
        match &self.bottleneck_stage {
            Some(b) => push_json_string(&mut out, b),
            None => out.push_str("null"),
        }
        out.push_str(",\"dominant_ram_stage\":");
        match &self.dominant_ram_stage {
            Some(s) => push_json_string(&mut out, s),
            None => out.push_str("null"),
        }
        out.push_str(",\"recommended_max_dof\":");
        match self.recommended_max_dof {
            Some(d) => {
                let _ = write!(out, "{d}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"critical_path\":[");
        for (i, stage) in self.critical_path.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(&mut out, stage);
        }
        out.push(']');
        out.push_str(",\"multirate_cycle_mean_ms\":");
        match self.multirate_cycle_mean_ms {
            Some(m) => {
                let _ = write!(out, "{m:.6}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"owner_override_digest\":");
        match &self.owner_override_digest {
            Some(d) => push_json_string(&mut out, d),
            None => out.push_str("null"),
        }
        out.push('}');
        out
    }
}

/// Terminal verdict of [`evaluate_preflight`].
#[derive(Debug, Clone, PartialEq)]
pub enum PreflightVerdict {
    /// Pipeline cleared pre-flight ceilings (possibly with a borderline coarser-rung advisory).
    Admitted(PreflightReport),
    /// Exceeded ceilings, but `PreflightMode::Shadow` logged and permitted execution.
    ShadowAllowed {
        /// Evaluated resource report.
        report: PreflightReport,
        /// The refusal that enforce mode would have emitted.
        would_refuse: ActionableRefusal,
    },
    /// Pipeline refused BEFORE solver workspace allocation.
    Refused {
        /// Evaluated resource report (if graph validation succeeded).
        report: Option<PreflightReport>,
        /// Actionable structured refusal receipt.
        refusal: ActionableRefusal,
    },
}

impl PreflightVerdict {
    /// True if execution may proceed.
    #[must_use]
    pub const fn is_allowed(&self) -> bool {
        matches!(self, Self::Admitted(_) | Self::ShadowAllowed { .. })
    }

    /// Extract the refusal if execution was blocked.
    #[must_use]
    pub const fn refusal(&self) -> Option<&ActionableRefusal> {
        match self {
            Self::Refused { refusal, .. } => Some(refusal),
            Self::Admitted(_) | Self::ShadowAllowed { .. } => None,
        }
    }

    /// Extract the report when available.
    #[must_use]
    pub const fn report(&self) -> Option<&PreflightReport> {
        match self {
            Self::Admitted(r) | Self::ShadowAllowed { report: r, .. } => Some(r),
            Self::Refused { report, .. } => report.as_ref(),
        }
    }
}

/// Compute per-stage earliest start and finish times in the `(max, +)` semiring
/// (`oplus` / `otimes`), matching `TaskDag::critical_path()`, so we can perform
/// exact concurrent RAM and core sweep-line composition across parallel branches.
fn schedule_intervals(
    latencies: &[f64],
    edges: &[(usize, usize)],
) -> Result<Vec<(f64, f64)>, TropicalError> {
    let n = latencies.len();
    let mut adj = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {
        if u >= n {
            return Err(TropicalError::BadEdge { node: u });
        }
        if v >= n {
            return Err(TropicalError::BadEdge { node: v });
        }
        adj[u].push(v);
        preds[v].push(u);
        indeg[v] += 1;
    }
    let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push(v);
            }
        }
    }
    if order.len() != n {
        return Err(TropicalError::Cyclic);
    }

    let mut es = vec![0.0_f64; n];
    let mut ef = vec![0.0_f64; n];
    for &u in &order {
        let start = preds[u]
            .iter()
            .fold(NEG_INF, |acc, &p| oplus(acc, ef[p]))
            .max(0.0);
        es[u] = start;
        ef[u] = otimes(start, latencies[u]);
    }
    Ok(es.into_iter().zip(ef).collect())
}

/// Compute exact peak concurrent RAM (bytes) and peak concurrent cores over
/// scheduled `[es, ef]` intervals.
///
/// Sequential chains (`[0, 10]` then `[10, 25]`) never overlap, so their peak
/// RAM is `max(ram_a, ram_b)` (via `oplus`), whereas concurrent parallel
/// branches (`[0, 10]` and `[0, 12]`) overlap and sum their RAM and cores.
fn peak_concurrent_envelope(
    intervals: &[(f64, f64)],
    stage_ram: &[u64],
    stage_cores: &[u32],
) -> (u64, u32) {
    if intervals.is_empty() {
        return (0, 0);
    }
    // Sweep events: (time, kind, stage_idx) where End (0) precedes Start (1) at
    // identical timestamps so back-to-back sequential stages do NOT double-count.
    let mut events: Vec<(f64, u8, usize)> = Vec::with_capacity(intervals.len() * 2);
    let mut max_ram = 0_u64;
    let mut max_cores = 0_u32;
    for (i, &(start, end)) in intervals.iter().enumerate() {
        // Zero-duration stages still contribute at their instant via max.
        max_ram = max_ram.max(stage_ram[i]);
        max_cores = max_cores.max(stage_cores[i]);
        if end > start {
            events.push((start, 1, i));
            events.push((end, 0, i));
        }
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut cur_ram = 0_u128;
    let mut cur_cores = 0_u64;
    for (_, kind, idx) in events {
        if kind == 1 {
            cur_ram = cur_ram.saturating_add(u128::from(stage_ram[idx]));
            cur_cores = cur_cores.saturating_add(u64::from(stage_cores[idx]));
            let clamped_ram = u64::try_from(cur_ram).unwrap_or(u64::MAX);
            let clamped_cores = u32::try_from(cur_cores).unwrap_or(u32::MAX);
            max_ram = max_ram.max(clamped_ram);
            max_cores = max_cores.max(clamped_cores);
        } else {
            cur_ram = cur_ram.saturating_sub(u128::from(stage_ram[idx]));
            cur_cores = cur_cores.saturating_sub(u64::from(stage_cores[idx]));
        }
    }
    (max_ram, max_cores)
}

/// Evaluate a [`PreflightPipeline`] under [`PreflightConfig`] using Layer-L1
/// [`fs_tropical`] BEFORE allocating any solver workspace.
#[must_use]
pub fn evaluate_preflight(
    pipeline: &PreflightPipeline,
    config: &PreflightConfig,
) -> PreflightVerdict {
    let started = Instant::now();

    let (limit_ram_bytes, limit_cores, limit_wall_s, owner_override_digest) =
        match config.effective_ceilings() {
            Ok(c) => c,
            Err(refusal) => {
                return PreflightVerdict::Refused {
                    report: None,
                    refusal,
                };
            }
        };
    let limit_wall_ms = (limit_wall_s as f64) * 1000.0;

    // 1. Validate every stage has a declared resource curve (fail-closed on Unknown!).
    let mut stage_curves = Vec::with_capacity(pipeline.stages.len());
    let mut stage_ram = Vec::with_capacity(pipeline.stages.len());
    let mut stage_latencies = Vec::with_capacity(pipeline.stages.len());
    let mut stage_cores = Vec::with_capacity(pipeline.stages.len());

    for (idx, stage) in pipeline.stages.iter().enumerate() {
        let Some(curve) = stage.family.resource_curve() else {
            let refusal = ActionableRefusal::new(
                "preflight.missing_resource_curve",
                "preflight",
                format!("stages[{idx}].{}", stage.name),
                format!(
                    "stage '{}' uses solver family '{}' which lacks a calibrated RULE 1.1 resource service curve",
                    stage.name,
                    stage.family.as_str()
                ),
                "register a conservative ResourceCurve for this solver family in crates/fs-cli/src/preflight_budget.rs before running",
                None,
            );
            return PreflightVerdict::Refused {
                report: None,
                refusal,
            };
        };
        let ram = curve
            .peak_ram_bytes(stage.dof, stage.steps)
            .saturating_add(stage.extra_ram_bytes);
        let eff_cores = stage.cores.max(1);
        let wall = curve.wall_ms(stage.dof, stage.steps, eff_cores);
        stage_curves.push(curve);
        stage_ram.push(ram);
        stage_latencies.push(wall);
        stage_cores.push(eff_cores);
    }

    // 2. Build fs_tropical::TaskDag and solve exact max-plus critical path.
    let mut dag = TaskDag::new(stage_latencies.clone());
    for &(from, to) in &pipeline.edges {
        dag = dag.with_edge(from, to);
    }
    let cp: CriticalPath = match dag.critical_path() {
        Ok(cp) => cp,
        Err(err) => {
            let code = match err {
                TropicalError::Cyclic => "preflight.tropical_cyclic_dag",
                TropicalError::BadEdge { .. } => "preflight.tropical_bad_edge",
                _ => "preflight.tropical_invalid_dag",
            };
            let refusal = ActionableRefusal::new(
                code,
                "preflight",
                format!("pipeline.{}", pipeline.subject),
                format!("tropical pre-flight DAG rejected: {err}"),
                "remove unintended dependency cycles from the acyclic stage graph, or model explicit periodic co-simulation via MultirateLoop",
                None,
            );
            return PreflightVerdict::Refused {
                report: None,
                refusal,
            };
        }
    };

    let bottleneck_idx = dag.bottleneck().ok().flatten();
    let tune_order = dag.tune_next().unwrap_or_default();
    let intervals = match schedule_intervals(&stage_latencies, &pipeline.edges) {
        Ok(iv) => iv,
        Err(err) => {
            let refusal = ActionableRefusal::new(
                "preflight.tropical_schedule_error",
                "preflight",
                format!("pipeline.{}", pipeline.subject),
                format!("tropical schedule composition failed: {err}"),
                "fix invalid stage edges or cycles in the pre-flight task graph",
                None,
            );
            return PreflightVerdict::Refused {
                report: None,
                refusal,
            };
        }
    };

    let (predicted_peak_ram_bytes, predicted_peak_cores) =
        peak_concurrent_envelope(&intervals, &stage_ram, &stage_cores);

    // 3. Optional multi-rate periodic co-simulation loop via Karp's max_cycle_mean.
    let mut multirate_cycle_mean_ms = None;
    let mut multirate_critical_circuit = None;
    let mut predicted_wall_ms = cp.makespan;
    let mut predicted_wall_lo_ms = cp.makespan_lo;
    let mut predicted_wall_hi_ms = cp.makespan_hi;

    if let Some(mr) = &pipeline.multirate_loop {
        match max_cycle_mean(&mr.weight_matrix_ms) {
            Ok(Some(lambda_ms)) => {
                multirate_cycle_mean_ms = Some(lambda_ms);
                if let Ok(Some(circuit)) = critical_circuit(&mr.weight_matrix_ms) {
                    multirate_critical_circuit = Some(
                        circuit
                            .into_iter()
                            .map(|idx| {
                                mr.stage_names
                                    .get(idx)
                                    .cloned()
                                    .unwrap_or_else(|| format!("stage-{idx}"))
                            })
                            .collect(),
                    );
                }
                let loop_total_ms = lambda_ms.max(0.0) * (mr.macro_cycles as f64);
                predicted_wall_ms = oplus(predicted_wall_ms, loop_total_ms);
                predicted_wall_lo_ms = oplus(predicted_wall_lo_ms, loop_total_ms.next_down());
                predicted_wall_hi_ms = oplus(predicted_wall_hi_ms, loop_total_ms.next_up());
            }
            Ok(None) => {}
            Err(err) => {
                let refusal = ActionableRefusal::new(
                    "preflight.multirate_tropical_error",
                    "preflight",
                    format!("pipeline.{}.multirate", pipeline.subject),
                    format!("multi-rate tropical eigenvalue analysis failed: {err}"),
                    "provide a square finite/NEG_INF multi-rate latency matrix within fs-tropical bounds",
                    None,
                );
                return PreflightVerdict::Refused {
                    report: None,
                    refusal,
                };
            }
        }
    }

    // 4. Identify bottleneck & dominant RAM stage + compute concrete coarser-rung recommendation.
    let dominant_ram_idx = stage_ram
        .iter()
        .enumerate()
        .max_by_key(|&(_, &r)| r)
        .map(|(i, _)| i);
    let bottleneck_stage = bottleneck_idx.map(|i| pipeline.stages[i].name.clone());
    let dominant_ram_stage = dominant_ram_idx.map(|i| pipeline.stages[i].name.clone());
    let critical_path: Vec<String> = cp
        .path
        .iter()
        .filter_map(|&i| pipeline.stages.get(i).map(|s| s.name.clone()))
        .collect();

    let ram_ratio = (predicted_peak_ram_bytes as f64) / (limit_ram_bytes.max(1) as f64);
    let wall_ratio = predicted_wall_ms / limit_wall_ms.max(1.0);
    let core_ratio = f64::from(predicted_peak_cores) / f64::from(limit_cores.max(1));
    let max_utilization = ram_ratio.max(wall_ratio).max(core_ratio);

    let (state, action, expected_loss) = config.loss_matrix.decide(max_utilization);

    // Compute exact fitting DOF for the highest-impact offending stage.
    let target_idx = if ram_ratio >= wall_ratio {
        dominant_ram_idx
    } else {
        bottleneck_idx
            .or_else(|| tune_order.first().copied())
            .or(dominant_ram_idx)
    };
    let recommended_max_dof = target_idx.map(|idx| {
        let st = &pipeline.stages[idx];
        let curve = stage_curves[idx];
        let ram_budget_for_stage = limit_ram_bytes.saturating_sub(st.extra_ram_bytes);
        curve.max_fitting_dof(
            st.dof,
            st.steps,
            st.cores.min(limit_cores.max(1)),
            ram_budget_for_stage,
            limit_wall_ms,
        )
    });

    // Cross-check with HostPreflight when admitted without owner override.
    let host_admission =
        if action != PreflightAction::RefusePreflight && config.owner_override.is_none() {
            let host = match config.os_probe {
                Some(probe) => HostPreflight::with_probe(probe),
                None => HostPreflight::from_host(),
            };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let req_wall_s = (predicted_wall_ms / 1000.0).ceil().max(1.0) as u64;
            host.check_request(
                predicted_peak_ram_bytes,
                predicted_peak_cores.max(1),
                req_wall_s,
            )
            .ok()
        } else {
            None
        };

    let preflight_eval_ms = started.elapsed().as_secs_f64() * 1000.0;
    let report = PreflightReport {
        subject: pipeline.subject.clone(),
        mode: config.mode,
        state,
        action,
        expected_loss,
        predicted_peak_ram_bytes,
        limit_ram_bytes,
        predicted_wall_ms,
        predicted_wall_lo_ms,
        predicted_wall_hi_ms,
        limit_wall_ms,
        predicted_peak_cores,
        limit_cores,
        critical_path,
        bottleneck_stage: bottleneck_stage.clone(),
        dominant_ram_stage: dominant_ram_stage.clone(),
        recommended_max_dof,
        multirate_cycle_mean_ms,
        multirate_critical_circuit,
        preflight_eval_ms,
        owner_override_digest,
        host_admission,
    };

    if action == PreflightAction::RefusePreflight {
        let (code, reason) = if predicted_peak_ram_bytes > limit_ram_bytes {
            (
                "preflight.rule_1_1_memory_exceeded",
                format!(
                    "composed peak RAM {:.2} GiB ({} bytes) exceeds ceiling {:.2} GiB ({} bytes) at stage '{}'",
                    predicted_peak_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    predicted_peak_ram_bytes,
                    limit_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    limit_ram_bytes,
                    dominant_ram_stage.as_deref().unwrap_or("unknown"),
                ),
            )
        } else if predicted_peak_cores > limit_cores {
            (
                "preflight.rule_1_1_threads_exceeded",
                format!(
                    "composed concurrent cores {} exceeds ceiling {}",
                    predicted_peak_cores, limit_cores
                ),
            )
        } else {
            (
                "preflight.rule_1_1_wall_exceeded",
                format!(
                    "tropical critical-path makespan {:.1} s exceeds ceiling {:.1} s (bottleneck stage '{}')",
                    predicted_wall_ms / 1000.0,
                    limit_wall_ms / 1000.0,
                    bottleneck_stage.as_deref().unwrap_or("tied/multi-rate"),
                ),
            )
        };
        let fix = match (target_idx.and_then(|i| pipeline.stages.get(i)), recommended_max_dof) {
            (Some(st), Some(max_dof)) if max_dof > 0 && max_dof < st.dof => format!(
                "select a coarser fidelity rung or reduce stage '{}' DOF from {} to <= {} (or reduce steps/cores, or supply an explicit written OwnerBudgetOverride per AGENTS.md RULE 1.1)",
                st.name, st.dof, max_dof
            ),
            (Some(st), _) => format!(
                "select a coarser fidelity rung, reduce horizon/steps or concurrent cores on stage '{}', or supply an explicit written OwnerBudgetOverride per AGENTS.md RULE 1.1",
                st.name
            ),
            _ => "select a coarser fidelity rung, reduce DOF/horizon/cores, or supply an explicit written OwnerBudgetOverride per AGENTS.md RULE 1.1".to_string(),
        };
        let refusal = ActionableRefusal::new(
            code,
            "preflight",
            format!("pipeline.{}", pipeline.subject),
            reason,
            fix,
            Some(predicted_peak_ram_bytes),
        );
        match config.mode {
            PreflightMode::Shadow => PreflightVerdict::ShadowAllowed {
                report,
                would_refuse: refusal,
            },
            PreflightMode::Enforce => PreflightVerdict::Refused {
                report: Some(report),
                refusal,
            },
        }
    } else {
        PreflightVerdict::Admitted(report)
    }
}

/// Calibration ledger wrapping [`fs_tropical::RecommendationAudit`] to verify
/// conservative bound soundness (`predicted >= actual`) and recommendation
/// hit rate before promoting shadow advisories.
#[derive(Debug, Clone, Default)]
pub struct PreflightCalibrationAudit {
    tropical_audit: RecommendationAudit,
    total_observations: usize,
    ram_sound_observations: usize,
    wall_sound_observations: usize,
}

impl PreflightCalibrationAudit {
    /// Create an empty calibration ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a realized execution against its pre-flight prediction and update
    /// the underlying [`fs_tropical::RecommendationAudit`].
    pub fn record_realized(
        &mut self,
        recommended_stage: usize,
        predicted_ram_bytes: u64,
        actual_ram_bytes: u64,
        predicted_wall_ms: f64,
        actual_wall_ms: f64,
        predicted_gain_ms: f64,
        realized_gain_ms: f64,
    ) -> Result<(), TropicalError> {
        self.tropical_audit.record(AuditEntry {
            recommended: recommended_stage,
            predicted_gain: predicted_gain_ms.max(0.0),
            realized_gain: realized_gain_ms,
        })?;
        self.total_observations += 1;
        if predicted_ram_bytes >= actual_ram_bytes {
            self.ram_sound_observations += 1;
        }
        if predicted_wall_ms >= actual_wall_ms {
            self.wall_sound_observations += 1;
        }
        Ok(())
    }

    /// Fraction of recorded runs where `predicted_ram >= actual_ram`.
    #[must_use]
    pub fn ram_soundness_rate(&self) -> f64 {
        if self.total_observations == 0 {
            1.0
        } else {
            self.ram_sound_observations as f64 / self.total_observations as f64
        }
    }

    /// Fraction of recorded runs where `predicted_wall_ms >= actual_wall_ms`.
    #[must_use]
    pub fn wall_soundness_rate(&self) -> f64 {
        if self.total_observations == 0 {
            1.0
        } else {
            self.wall_sound_observations as f64 / self.total_observations as f64
        }
    }

    /// Delegate hit rate directly to [`fs_tropical::RecommendationAudit::hit_rate`].
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        self.tropical_audit.hit_rate()
    }

    /// Delegate promotion check directly to [`fs_tropical::RecommendationAudit::promoted`].
    pub fn promoted(&self, min_samples: usize, min_hit_rate: f64) -> Result<bool, TropicalError> {
        self.tropical_audit.promoted(min_samples, min_hit_rate)
    }

    /// Number of recorded observations.
    #[must_use]
    pub const fn observations(&self) -> usize {
        self.total_observations
    }
}

// ---------------------------------------------------------------------------
// High-level pipeline builders for FrankenSim CLI workflows
// ---------------------------------------------------------------------------

/// Build the compositional pre-flight DAG for `frankensim run <assembly.fsim>`.
#[must_use]
pub fn pipeline_for_assembly(
    admitted: &AdmittedAssembly,
    analysis: AssemblyAnalysisMode,
) -> PreflightPipeline {
    let input = admitted.draft.input();
    let cores = u32::try_from(admitted.cores.max(1)).unwrap_or(u32::MAX);
    let parts_dof = (input.parts.len().max(1) as u64).saturating_mul(4);

    let steps: u64 = match analysis {
        AssemblyAnalysisMode::Transient => {
            let dt = match input.time_plan.step_policy {
                StepPolicy::Fixed { dt } => dt.value,
                StepPolicy::Adaptive { dt_initial, .. } => dt_initial.value,
            };
            if dt.is_finite() && dt > 0.0 && input.time_plan.horizon.value.is_finite() {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let raw = (input.time_plan.horizon.value / dt).ceil().max(1.0) as u64;
                raw.min(crate::assembly_run::MAX_TRANSIENT_STEPS as u64)
            } else {
                1
            }
        }
        AssemblyAnalysisMode::Harmonic => (admitted.harmonic_frequencies_hz.len().max(1)) as u64,
        AssemblyAnalysisMode::Modal => (admitted.modal_max_modes.max(1)) as u64,
        AssemblyAnalysisMode::Stationary => 1,
    };

    // Detect if any part requests LatticeBoltzmann voxel flow or dense BoundaryElement panels.
    let mut voxel_cells = 0_u64;
    let mut bem_panels = 0_u64;
    for part in &input.parts {
        for rung in &part.fidelity.rungs {
            match rung {
                FidelityRung::LatticeBoltzmann { dx } if dx.value.is_finite() && dx.value > 0.0 => {
                    let cells = match &part.geometry {
                        DraftGeometrySource::Primitive(PrimitiveShape::Box { lx, ly, lz })
                            if lx.value > 0.0 && ly.value > 0.0 && lz.value > 0.0 =>
                        {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let nx = (lx.value / dx.value).ceil().max(1.0) as u64;
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let ny = (ly.value / dx.value).ceil().max(1.0) as u64;
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let nz = (lz.value / dx.value).ceil().max(1.0) as u64;
                            nx.saturating_mul(ny).saturating_mul(nz)
                        }
                        _ => 4_096,
                    };
                    voxel_cells = voxel_cells.saturating_add(cells);
                }
                FidelityRung::BoundaryElement { panels } => {
                    bem_panels = bem_panels.saturating_add(u64::from(*panels));
                }
                _ => {}
            }
        }
    }

    let mut pipe = PreflightPipeline::new(format!("assembly:{}", admitted.name));
    let s_admit = pipe.push_stage(PipelineStage::new(
        "admit-and-lower",
        SolverFamily::AssemblySystem,
        parts_dof,
        1,
        1,
    ));
    let s_run = if bem_panels > 0 {
        pipe.push_stage(PipelineStage::new(
            "run-bem-acoustic",
            SolverFamily::BemAcoustic,
            bem_panels,
            steps,
            cores,
        ))
    } else if voxel_cells > 0 {
        pipe.push_stage(PipelineStage::new(
            "run-voxel-cht",
            SolverFamily::VoxelCht,
            voxel_cells,
            steps,
            cores,
        ))
    } else {
        pipe.push_stage(PipelineStage::new(
            format!("run-{}", analysis.as_str()),
            SolverFamily::AssemblySystem,
            parts_dof,
            steps,
            cores,
        ))
    };
    let s_report = pipe.push_stage(PipelineStage::new(
        "probe-and-report",
        SolverFamily::AssemblySystem,
        parts_dof,
        1,
        1,
    ));
    pipe.add_edge(s_admit, s_run);
    pipe.add_edge(s_run, s_report);
    pipe
}

/// Build the compositional pre-flight DAG for `frankensim study <study.fsim>`.
#[must_use]
pub fn pipeline_for_study(
    study_name: &str,
    base_assembly: &AdmittedAssembly,
    analysis: AssemblyAnalysisMode,
    planned_evals: usize,
    extra_mem_bytes: u64,
) -> PreflightPipeline {
    let base = pipeline_for_assembly(base_assembly, analysis);
    let evals = (planned_evals.max(1)) as u64;
    let cores = u32::try_from(base_assembly.cores.max(1)).unwrap_or(u32::MAX);
    let base_dof = base.stages.get(1).map_or(8, |s| s.dof);
    let base_steps = base.stages.get(1).map_or(1, |s| s.steps);

    let mut pipe = PreflightPipeline::new(format!("study:{study_name}"));
    let s_setup = pipe.push_stage(
        PipelineStage::new("study-setup", SolverFamily::StudySweep, base_dof, 1, 1)
            .with_extra_ram_bytes(extra_mem_bytes),
    );
    let s_eval = pipe.push_stage(
        PipelineStage::new(
            "study-eval-sweep",
            SolverFamily::StudySweep,
            base_dof.saturating_mul(evals),
            base_steps,
            cores,
        )
        .with_extra_ram_bytes(extra_mem_bytes),
    );
    let s_persist = pipe.push_stage(PipelineStage::new(
        "study-report-persist",
        SolverFamily::StudySweep,
        evals,
        1,
        1,
    ));
    pipe.add_edge(s_setup, s_eval);
    pipe.add_edge(s_eval, s_persist);
    pipe
}

/// Build the compositional pre-flight DAG for 3D voxel CHT (`cooling-cht`).
#[must_use]
pub fn pipeline_for_voxel_cht(
    subject: impl Into<String>,
    nx: usize,
    ny: usize,
    nz: usize,
    steps: usize,
    cores: u32,
) -> PreflightPipeline {
    let cells = (nx as u64)
        .saturating_mul(ny as u64)
        .saturating_mul(nz as u64);
    let mut pipe = PreflightPipeline::new(subject);
    let s_mesh = pipe.push_stage(PipelineStage::new(
        "voxel-grid-init",
        SolverFamily::LbmFluid,
        cells,
        1,
        1,
    ));
    let s_solve = pipe.push_stage(PipelineStage::new(
        "voxel-cht-advance",
        SolverFamily::VoxelCht,
        cells,
        steps.max(1) as u64,
        cores.max(1),
    ));
    let s_post = pipe.push_stage(PipelineStage::new(
        "voxel-cht-ledger",
        SolverFamily::KitchenAppliance,
        cells.min(4096),
        1,
        1,
    ));
    pipe.add_edge(s_mesh, s_solve);
    pipe.add_edge(s_solve, s_post);
    pipe
}

/// Build the compositional pre-flight DAG for dense acoustic BEM (models the
/// 2026-11-12 65 GiB vibraphone BEM OOM hazard).
#[must_use]
pub fn pipeline_for_bem_acoustic(
    subject: impl Into<String>,
    boundary_nodes: u64,
    frequencies: u64,
    cores: u32,
) -> PreflightPipeline {
    let mut pipe = PreflightPipeline::new(subject);
    let s_mesh = pipe.push_stage(PipelineStage::new(
        "bem-surface-quadrature",
        SolverFamily::FemConduction,
        boundary_nodes,
        1,
        1,
    ));
    let s_lu = pipe.push_stage(PipelineStage::new(
        "bem-impedance-lu",
        SolverFamily::BemAcoustic,
        boundary_nodes,
        frequencies.max(1),
        cores.max(1),
    ));
    let s_rad = pipe.push_stage(PipelineStage::new(
        "bem-farfield-radiation",
        SolverFamily::FemConduction,
        boundary_nodes,
        frequencies.max(1),
        cores.max(1),
    ));
    pipe.add_edge(s_mesh, s_lu);
    pipe.add_edge(s_lu, s_rad);
    pipe
}

/// Build the compositional pre-flight DAG for `kitchen-run`.
#[must_use]
pub fn pipeline_for_kitchen(
    subject: impl Into<String>,
    stations: usize,
    steps: usize,
    cores: u32,
) -> PreflightPipeline {
    let dof = (stations.max(1) as u64).saturating_mul(16);
    let mut pipe = PreflightPipeline::new(subject);
    let s_init = pipe.push_stage(PipelineStage::new(
        "kitchen-init",
        SolverFamily::KitchenAppliance,
        dof,
        1,
        1,
    ));
    let s_step = pipe.push_stage(PipelineStage::new(
        "kitchen-coupled-advance",
        SolverFamily::KitchenAppliance,
        dof,
        steps.max(1) as u64,
        cores.max(1),
    ));
    pipe.add_edge(s_init, s_step);
    pipe
}

/// Build the compositional pre-flight DAG for `xtask vv-harvest`.
#[must_use]
pub fn pipeline_for_vv_harvest(
    subject: impl Into<String>,
    cases: usize,
    max_case_dof: u64,
    cores: u32,
) -> PreflightPipeline {
    let mut pipe = PreflightPipeline::new(subject);
    let s_harvest = pipe.push_stage(PipelineStage::new(
        "vv-harvest-matrix",
        SolverFamily::VvHarvest,
        max_case_dof.max(1),
        cases.max(1) as u64,
        cores.max(1),
    ));
    let s_scorecard = pipe.push_stage(PipelineStage::new(
        "vv-scorecard-seal",
        SolverFamily::VvHarvest,
        cases.max(1) as u64,
        1,
        1,
    ));
    pipe.add_edge(s_harvest, s_scorecard);
    pipe
}

/// Convenience helper checking an admitted assembly against standing RULE 1.1
/// before `assembly_run` allocates solver workspaces, returning a structured
/// `SolveRefusal` on deny.
pub(crate) fn check_assembly_preflight(
    admitted: &AdmittedAssembly,
    analysis: AssemblyAnalysisMode,
) -> Result<PreflightReport, crate::solve::SolveRefusal> {
    let pipe = pipeline_for_assembly(admitted, analysis);
    let cfg = PreflightConfig::default();
    match evaluate_preflight(&pipe, &cfg) {
        PreflightVerdict::Admitted(report) | PreflightVerdict::ShadowAllowed { report, .. } => {
            Ok(report)
        }
        PreflightVerdict::Refused { refusal, .. } => Err(crate::stage_driver::staged_refusal(
            "cli-solve-budget",
            "admit",
            format!(
                "tropical pre-flight refused: {} ({})",
                refusal.message, refusal.code
            ),
            refusal.fix,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(mode: PreflightMode) -> PreflightConfig {
        PreflightConfig {
            mode,
            limits: Rule11Limits::STANDING,
            owner_override: None,
            loss_matrix: PreflightLossMatrix::default(),
            os_probe: Some(OsLimitProbe::fallback()),
        }
    }

    #[test]
    fn vibraphone_65_gib_bem_scene_refuses_under_10ms_before_allocation() {
        // 2026-11-12 vibraphone BEM failure mode: 39,000 boundary nodes -> ~68.2 GiB dense LU.
        let pipe = pipeline_for_bem_acoustic("vibraphone-lc4-bem-39k", 39_000, 64, 8);
        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));

        assert!(
            !verdict.is_allowed(),
            "65+ GiB BEM scene MUST be refused pre-flight"
        );
        let refusal = verdict.refusal().expect("refusal receipt");
        assert_eq!(refusal.code, "preflight.rule_1_1_memory_exceeded");
        assert!(refusal.message.contains("bem-impedance-lu"));
        assert!(refusal.fix.contains("coarser fidelity rung"));

        let report = verdict.report().expect("report attached");
        assert!(
            report.predicted_peak_ram_bytes > 65 * 1024 * 1024 * 1024,
            "expected > 65 GiB prediction, got {}",
            report.predicted_peak_ram_bytes
        );
        assert!(
            report.preflight_eval_ms < PREFLIGHT_SELF_WALL_BUDGET_MS,
            "pre-flight evaluation must finish in < 10 ms, took {:.3} ms",
            report.preflight_eval_ms
        );
        assert!(
            report
                .recommended_max_dof
                .is_some_and(|d| d > 0 && d < 39_000),
            "must compute a concrete fitting DOF recommendation, got {:?}",
            report.recommended_max_dof
        );
        let json = report.to_json();
        assert!(json.contains("\"verdict\":\"refuse_preflight\""));
        assert!(json.contains("\"dominant_ram_stage\":\"bem-impedance-lu\""));
    }

    #[test]
    fn over_3600s_wall_scene_refuses_and_identifies_unique_bottleneck() {
        // Low RAM (~256 MiB) but huge step count so wall time exceeds 3600 s!
        let mut pipe = PreflightPipeline::new("long-transient-cht");
        let s0 = pipe.push_stage(PipelineStage::new(
            "init",
            SolverFamily::LbmFluid,
            100_000,
            10,
            4,
        ));
        let s1 = pipe.push_stage(PipelineStage::new(
            "run-marathonic-cht",
            SolverFamily::VoxelCht,
            500_000,
            250_000,
            1,
        ));
        let s2 = pipe.push_stage(PipelineStage::new(
            "finalize",
            SolverFamily::KitchenAppliance,
            128,
            1,
            1,
        ));
        pipe.add_edge(s0, s1);
        pipe.add_edge(s1, s2);

        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));
        assert!(!verdict.is_allowed());
        let refusal = verdict.refusal().expect("wall refusal");
        assert_eq!(refusal.code, "preflight.rule_1_1_wall_exceeded");
        let report = verdict.report().expect("report");
        assert_eq!(
            report.bottleneck_stage.as_deref(),
            Some("run-marathonic-cht")
        );
        assert!(report.predicted_wall_ms > (RULE_1_1_MAX_WALL_S as f64) * 1000.0);
    }

    #[test]
    fn parallel_branches_sum_concurrent_ram_and_cores_while_sequential_takes_max() {
        // Sequential chain of two 9 GiB voxel stages -> peak RAM is 9 GiB (ADMITS!).
        // 24_000_000 cells * 384 B ≈ 8.58 GiB each.
        let mut seq = PreflightPipeline::new("sequential-two-stage");
        let a = seq.push_stage(PipelineStage::new(
            "stage-a",
            SolverFamily::VoxelCht,
            24_000_000,
            10,
            4,
        ));
        let b = seq.push_stage(PipelineStage::new(
            "stage-b",
            SolverFamily::VoxelCht,
            24_000_000,
            10,
            4,
        ));
        seq.add_edge(a, b);

        let v_seq = evaluate_preflight(&seq, &test_config(PreflightMode::Enforce));
        assert!(
            v_seq.is_allowed(),
            "sequential 9 GiB + 9 GiB should peak at 9 GiB and admit"
        );
        let r_seq = v_seq.report().unwrap();
        assert_eq!(r_seq.predicted_peak_cores, 4);
        assert!(r_seq.predicted_peak_ram_bytes < 10 * 1024 * 1024 * 1024);

        // Same two stages in PARALLEL (no edge) -> 17.2 GiB concurrent RAM & 8 cores (REFUSES!).
        let mut par = PreflightPipeline::new("parallel-two-stage");
        par.push_stage(PipelineStage::new(
            "branch-a",
            SolverFamily::VoxelCht,
            24_000_000,
            10,
            4,
        ));
        par.push_stage(PipelineStage::new(
            "branch-b",
            SolverFamily::VoxelCht,
            24_000_000,
            10,
            4,
        ));
        let v_par = evaluate_preflight(&par, &test_config(PreflightMode::Enforce));
        assert!(
            !v_par.is_allowed(),
            "parallel 9 GiB || 9 GiB exceeds 16 GiB ceiling"
        );
        assert_eq!(
            v_par.refusal().unwrap().code,
            "preflight.rule_1_1_memory_exceeded"
        );
        let r_par = v_par.report().unwrap();
        assert_eq!(r_par.predicted_peak_cores, 8);
        assert!(r_par.predicted_peak_ram_bytes > RULE_1_1_MAX_HOST_BYTES);
    }

    #[test]
    fn parallel_cores_above_rule_1_1_eight_cores_refuse() {
        let mut pipe = PreflightPipeline::new("too-many-cores");
        pipe.push_stage(PipelineStage::new(
            "branch-a",
            SolverFamily::AssemblySystem,
            16,
            10,
            5,
        ));
        pipe.push_stage(PipelineStage::new(
            "branch-b",
            SolverFamily::AssemblySystem,
            16,
            10,
            5,
        ));
        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));
        assert!(!verdict.is_allowed());
        assert_eq!(
            verdict.refusal().unwrap().code,
            "preflight.rule_1_1_threads_exceeded"
        );
        assert_eq!(verdict.report().unwrap().predicted_peak_cores, 10);
    }

    #[test]
    fn cyclic_dag_fails_closed_via_tropical_error_cyclic() {
        let mut pipe = PreflightPipeline::new("cyclic-dag");
        let a = pipe.push_stage(PipelineStage::new(
            "a",
            SolverFamily::AssemblySystem,
            10,
            10,
            1,
        ));
        let b = pipe.push_stage(PipelineStage::new(
            "b",
            SolverFamily::AssemblySystem,
            10,
            10,
            1,
        ));
        pipe.add_edge(a, b);
        pipe.add_edge(b, a);

        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));
        assert!(!verdict.is_allowed());
        assert_eq!(
            verdict.refusal().unwrap().code,
            "preflight.tropical_cyclic_dag"
        );
    }

    #[test]
    fn missing_resource_curve_fails_closed() {
        let mut pipe = PreflightPipeline::new("unknown-family");
        pipe.push_stage(PipelineStage::new(
            "mystery",
            SolverFamily::Unknown,
            10,
            10,
            1,
        ));
        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));
        assert!(!verdict.is_allowed());
        assert_eq!(
            verdict.refusal().unwrap().code,
            "preflight.missing_resource_curve"
        );
    }

    #[test]
    fn multirate_periodic_loop_uses_karp_max_cycle_mean_and_critical_circuit() {
        let mut pipe = PreflightPipeline::new("multirate-cosim");
        pipe.push_stage(PipelineStage::new(
            "macro-setup",
            SolverFamily::AssemblySystem,
            8,
            10,
            1,
        ));
        // 3-node co-sim loop: cycle (0 -> 1 -> 0) has mean (250 + 350)/2 = 300 ms/cycle.
        // Over 20_000 macro-cycles, 20_000 * 300 ms = 6_000 s > 3600 s!
        pipe.set_multirate_loop(MultirateLoop {
            stage_names: vec![
                "fluid-substep".into(),
                "solid-substep".into(),
                "probe-sync".into(),
            ],
            weight_matrix_ms: vec![
                vec![NEG_INF, 250.0, 20.0],
                vec![350.0, NEG_INF, NEG_INF],
                vec![10.0, NEG_INF, NEG_INF],
            ],
            macro_cycles: 20_000,
        });

        let verdict = evaluate_preflight(&pipe, &test_config(PreflightMode::Enforce));
        assert!(!verdict.is_allowed());
        assert_eq!(
            verdict.refusal().unwrap().code,
            "preflight.rule_1_1_wall_exceeded"
        );
        let report = verdict.report().unwrap();
        let lambda = report.multirate_cycle_mean_ms.expect("tropical eigenvalue");
        assert!((lambda - 300.0).abs() < 1e-9);
        assert_eq!(
            report.multirate_critical_circuit.as_deref(),
            Some(&["fluid-substep".to_string(), "solid-substep".to_string()][..])
        );
    }

    #[test]
    fn shadow_mode_and_explicit_owner_override_behave_honestly() {
        let pipe = pipeline_for_bem_acoustic("vibraphone-override-test", 38_000, 1, 8);

        // Shadow mode allows while emitting full refusal diagnostic.
        let shadow = evaluate_preflight(&pipe, &test_config(PreflightMode::Shadow));
        assert!(shadow.is_allowed());
        assert!(matches!(shadow, PreflightVerdict::ShadowAllowed { .. }));

        // Blank OwnerBudgetOverride refuses fail-closed.
        let mut bad_cfg = test_config(PreflightMode::Enforce);
        bad_cfg.owner_override = Some(OwnerBudgetOverride {
            approved_by: "   ".into(),
            approval_reference: "ticket-1".into(),
            max_host_bytes: Some(128 * 1024 * 1024 * 1024),
            max_threads: None,
            max_wall_s: Some(72_000),
        });
        let bad = evaluate_preflight(&pipe, &bad_cfg);
        assert!(!bad.is_allowed());
        assert_eq!(
            bad.refusal().unwrap().code,
            "preflight.invalid_owner_override"
        );

        // Valid written OwnerBudgetOverride admits and records BLAKE3 digest.
        let mut good_cfg = test_config(PreflightMode::Enforce);
        good_cfg.owner_override = Some(OwnerBudgetOverride {
            approved_by: "jemanuel".into(),
            approval_reference: "written-approval-2026-12-18".into(),
            max_host_bytes: Some(128 * 1024 * 1024 * 1024),
            max_threads: Some(8),
            max_wall_s: Some(36_000),
        });
        let good = evaluate_preflight(&pipe, &good_cfg);
        assert!(good.is_allowed());
        assert!(good.report().unwrap().owner_override_digest.is_some());
    }

    #[test]
    fn recommendation_audit_tracks_soundness_and_promotion_gate() {
        let mut audit = PreflightCalibrationAudit::new();
        for i in 0..5 {
            audit
                .record_realized(
                    1,
                    64 * 1024 * 1024,
                    (16 + i) * 1024 * 1024,
                    250.0,
                    80.0 + i as f64,
                    40.0,
                    35.0,
                )
                .unwrap();
        }
        assert_eq!(audit.observations(), 5);
        assert!((audit.ram_soundness_rate() - 1.0).abs() < 1e-12);
        assert!((audit.wall_soundness_rate() - 1.0).abs() < 1e-12);
        assert!((audit.hit_rate() - 1.0).abs() < 1e-12);
        assert!(audit.promoted(5, 0.80).unwrap());
        assert!(!audit.promoted(6, 0.80).unwrap());
    }
}
