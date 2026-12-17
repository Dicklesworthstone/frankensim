//! fs-dfo — derivative-free optimization engines (plan §9.3): CMA-ES in
//! its information-geometric form (natural-gradient flow on the Gaussian
//! family — the framing that DICTATES the step-size/covariance couplings
//! and buys invariance properties by construction), BIPOP restarts, and
//! a Nelder–Mead polish baseline.
//!
//! Layer: L4 ASCENT. Engines are IR-agnostic (closure objectives) by
//! design — routing from the fs-opt problem IR is a small wiring bead
//! once that crate stabilizes (deliberate collision avoidance; see bead
//! 7tv.4's comment trail).
//!
//! DETERMINISM: stochastic sampling flows from keyed Philox streams; DIRECT
//! uses a deterministic box partition. Ordering uses `total_cmp` or explicitly
//! versioned deterministic tie policies. In particular, NSGA-III equal-rank
//! mating keeps the first ordered uniform draw instead of treating the lower
//! live population index as fitter. Seeded evolution is a pure function of the
//! seed (bitwise rerun-tested and golden-hashed).

pub mod cma;
pub mod cma_family;
/// Bounded global exploration with resumable physical evaluations.
pub mod differential_evolution;
/// E7 robust design-optimization studies, colored Pareto atlases, and
/// evidence-monotone digital-twin posterior updates (`e7.design_studies`).
pub mod design_studies;
/// Deterministic rectangle-partition global search with bounded resumable work.
pub mod direct;
pub mod dro;
pub mod moo;
/// Exact-budget multiobjective optimizer portfolio and restart allocation with
/// anytime-valid e-process decisions (`7tv.24.15`).
pub mod moo_portfolio;
pub mod neldermead;
pub mod ot;
/// Feature-gated Pareto-front sheaf, simplicial topology, and continuation
/// theorem ratchets with independent checkers and executable no-claim (`7tv.24.18`).
#[cfg(feature = "pareto-topology-ratchets")]
pub mod pareto_topology;
/// Deterministic policy optimization: GQA Transformer policies, PPO+GAE, Muon/AdamW, HPO.
pub mod policy_opt;
pub mod population;
pub mod steer;
pub mod wfg;
/// Registered WFG1–WFG9 multiobjective quality profile, preregistered seeds,
/// matched budgets, and independent metric authority (`7tv.24.17`).
pub mod wfg_profile;

pub use fs_robust::{EmpiricalCvarReport, RobustError, empirical_cvar};

pub use cma::{
    BIPOP_ADMISSION_SCHEMA_VERSION, BIPOP_EVALUATION_SCHEMA_VERSION, BIPOP_REPORT_SCHEMA_VERSION,
    BIPOP_RESTART_SCHEMA_VERSION, BIPOP_ROOT_IDENTITY_KIND, BIPOP_ROOT_IDENTITY_SCHEMA_DECLARATION,
    BIPOP_ROOT_IDENTITY_SCHEMA_VERSION, BIPOP_STUDY_IDENTITY_DOMAIN,
    BIPOP_STUDY_IDENTITY_SCHEMA_DECLARATION, BIPOP_STUDY_IDENTITY_SCHEMA_VERSION,
    BIPOP_TRACE_IDENTITY_DOMAIN, BIPOP_TRACE_IDENTITY_SCHEMA_DECLARATION,
    BIPOP_TRACE_IDENTITY_SCHEMA_VERSION, BipopAdmission, BipopError, BipopEvaluationRecord,
    BipopLane, BipopLedgerError, BipopReplayAdmissionError, BipopReport, BipopRestartRecord,
    BipopRootInputs, BipopStudyAdmissionError, BipopStudyIdentity, BipopTraceIdentity, CmaParams,
    CmaReport, CmaStopReason, admit_bipop, bipop_cmaes, cmaes, try_bipop_cmaes,
};
pub use cma_family::{
    CMA_FAMILY_STREAM_KERNEL, CmaAdmission, CmaAsk, CmaBest, CmaComplexity, CmaComplexityOrder,
    CmaConfig, CmaFamily, CmaFamilyError, CmaOptimizer, CmaShapeSnapshot, CmaSnapshot, admit_cma,
};
pub use dro::{DroReport, wasserstein_worst_case};
pub use moo::{
    HvArchive, Individual, MoeadParams, NsgaParams, crowding_distance, das_dennis, dominates,
    hypervolume, knee_point, mc_hypervolume, moead, non_dominated_sort, nsga2, nsga3,
    nsga3_tournament,
};
pub use neldermead::nelder_mead;
pub use ot::{OtReport, cost_sq_1d, monotone_cost_1d, sinkhorn};
pub use population::{
    PopulationCandidate, PopulationCheckpoint, PopulationEvaluation, PopulationEvaluator,
    PopulationGeneration, PopulationLimits, PopulationProvenance, PopulationPublishError,
    PopulationPublisher, PopulationRefusal,
};
pub use steer::{SteerEvent, SteeredStudy, StudyState};

/// Crate version, re-exported for provenance stamping.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
