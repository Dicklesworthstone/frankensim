//! Registered WFG1–WFG9 multiobjective quality profile with preregistered seeds,
//! matched evaluation budgets, paired distribution summaries, and independent
//! metric authority (`frankensim-epic-ascent-7tv.24.17`).
//!
//! # Key invariants
//! - Immutable registered problem specs over `WfgVariant::Wfg1..=Wfg9` bound to
//!   [`crate::wfg::WfgProblem::replay_identity`].
//! - Preserves `<= 0.25` strictly as the existing conformance tripwire and
//!   records `<= 0.05` separately as an aspirational profile goal.
//! - Preregistered, duplicate-free seed panel bound into the profile digest:
//!   seed cherry-picking, seed substitution, dropped failures, optional-stopping
//!   truncation, and mismatched budgets are refused deterministically.
//! - Independent nondominated/deduplication filter, IGD+ (normalized & raw),
//!   coverage, and exact 2-D/3-D hypervolume cross-checked against
//!   [`crate::moo::hypervolume`] so metric disagreement fails closed.
//! - Wall time is explicitly diagnostic only and excluded from authority hashes.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use fs_blake3::Blake3 as Blake3Hasher;
use fs_exec::Cx;
use fs_math::det;
use fs_robust::empirical_cvar;

use crate::moo::{NsgaParams, das_dennis, hypervolume as moo_hypervolume, nsga2, nsga3};
use crate::wfg::{WfgError, WfgProblem, WfgVariant};

/// Canonical schema version for registered WFG1–WFG9 quality profiles.
pub const WFG_QUALITY_PROFILE_SCHEMA_VERSION: &str = "fs-dfo.wfg-quality-profile.v1";
/// Existing calibrated conformance tripwire (distinct from aspirational goal).
pub const WFG_CONFORMANCE_TRIPWIRE: f64 = 0.25;
/// Separately labeled aspirational profile goal (never replaces the 0.25 tripwire).
pub const WFG_ASPIRATIONAL_PROFILE_GOAL: f64 = 0.05;
/// Relative/absolute tolerance for independent metric authority cross-checks.
pub const METRIC_DISAGREEMENT_TOL: f64 = 1.0e-7;

/// Comparison algorithms admitted by the WFG1–WFG9 quality profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WfgAlgorithm {
    /// Reference-point NSGA-III (`fs_dfo::moo::nsga3`).
    Nsga3,
    /// Crowding-distance NSGA-II (`fs_dfo::moo::nsga2`).
    Nsga2,
}

impl WfgAlgorithm {
    /// Stable canonical identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nsga3 => "nsga3",
            Self::Nsga2 => "nsga2",
        }
    }
}

/// Adverse landscape stratum of each canonical WFG1–WFG9 family member.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum WfgAdverseStratum {
    /// WFG1: mixed convex/nonconvex + flat bias.
    MixedBiased,
    /// WFG2: convex disconnected front + nonseparable distance.
    DisconnectedConvex,
    /// WFG3: degenerate 1-D linear front + nonseparable distance.
    DegenerateLinear,
    /// WFG4: separable multimodal concave front.
    MultimodalConcave,
    /// WFG5: separable deceptive concave front.
    DeceptiveConcave,
    /// WFG6: nonseparable concave front.
    NonseparableConcave,
    /// WFG7–WFG8: parameter-biased concave front.
    ParameterBiasedConcave,
    /// WFG9: parameter-biased, deceptive, multimodal, nonseparable concave front.
    CompositeAdverseConcave,
}

impl WfgAdverseStratum {
    /// Canonical stratum classification for a WFG family member.
    #[must_use]
    pub const fn for_variant(variant: WfgVariant) -> Self {
        match variant {
            WfgVariant::Wfg1 => Self::MixedBiased,
            WfgVariant::Wfg2 => Self::DisconnectedConvex,
            WfgVariant::Wfg3 => Self::DegenerateLinear,
            WfgVariant::Wfg4 => Self::MultimodalConcave,
            WfgVariant::Wfg5 => Self::DeceptiveConcave,
            WfgVariant::Wfg6 => Self::NonseparableConcave,
            WfgVariant::Wfg7 | WfgVariant::Wfg8 => Self::ParameterBiasedConcave,
            WfgVariant::Wfg9 => Self::CompositeAdverseConcave,
        }
    }

    /// Stable canonical display label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MixedBiased => "mixed-biased",
            Self::DisconnectedConvex => "disconnected-convex",
            Self::DegenerateLinear => "degenerate-linear",
            Self::MultimodalConcave => "multimodal-concave",
            Self::DeceptiveConcave => "deceptive-concave",
            Self::NonseparableConcave => "nonseparable-concave",
            Self::ParameterBiasedConcave => "parameter-biased-concave",
            Self::CompositeAdverseConcave => "composite-adverse-concave",
        }
    }
}

/// Typed refusals for WFG1–WFG9 quality profile admission, execution, and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WfgProfileError {
    /// Schema or policy threshold mismatch (e.g., tampering with 0.25 tripwire or 0.05 goal).
    InvalidProfileContract(&'static str),
    /// Underlying WFG problem admission failed.
    InvalidWfgProblem(WfgError),
    /// Preregistered seed panel is empty, contains duplicates, or mismatches the profile.
    SeedPanelViolation(&'static str),
    /// Evaluation budget mismatch, overshoot, or undershoot between runs/algorithms.
    BudgetViolation(&'static str),
    /// Reference Pareto front is empty, non-finite, wrong-dimension, duplicated, dominated, or out of bounds.
    CorruptedReferenceFront(&'static str),
    /// Optional-stopping truncation or missing family/algorithm/seed coverage.
    IncompletePanelOrOptionalStopping(&'static str),
    /// Independent metric recomputation disagreed with producer/recorded metrics.
    IndependentMetricDisagreement(&'static str),
    /// Digest tamper or stale profile identity binding.
    DigestOrIdentityMismatch(&'static str),
    /// Cooperative cancellation fired cleanly before publication.
    Cancelled,
    /// Injected or runtime objective fault during evaluation.
    EvaluationFault(&'static str),
}

impl core::fmt::Display for WfgProfileError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidProfileContract(msg) => write!(f, "invalid WFG profile contract: {msg}"),
            Self::InvalidWfgProblem(err) => write!(f, "invalid WFG problem: {err}"),
            Self::SeedPanelViolation(msg) => write!(f, "seed panel violation: {msg}"),
            Self::BudgetViolation(msg) => write!(f, "budget violation: {msg}"),
            Self::CorruptedReferenceFront(msg) => write!(f, "corrupted reference front: {msg}"),
            Self::IncompletePanelOrOptionalStopping(msg) => {
                write!(f, "incomplete panel or optional stopping: {msg}")
            }
            Self::IndependentMetricDisagreement(msg) => {
                write!(f, "independent metric disagreement: {msg}")
            }
            Self::DigestOrIdentityMismatch(msg) => {
                write!(f, "digest or identity mismatch: {msg}")
            }
            Self::Cancelled => f.write_str("WFG quality profile cancelled"),
            Self::EvaluationFault(msg) => write!(f, "evaluation fault: {msg}"),
        }
    }
}

impl std::error::Error for WfgProfileError {}

impl From<WfgError> for WfgProfileError {
    fn from(value: WfgError) -> Self {
        Self::InvalidWfgProblem(value)
    }
}

/// One registered immutable WFG problem specification inside a quality profile.
#[derive(Debug, Clone, PartialEq)]
pub struct WfgFamilyProblemSpec {
    /// Canonical WFG1–WFG9 variant.
    pub variant: WfgVariant,
    /// Number of objectives `M` (2 or 3 for exact independent HV).
    pub objectives: usize,
    /// Position parameters `k`.
    pub position_parameters: usize,
    /// Distance parameters `l`.
    pub distance_parameters: usize,
    /// Hypervolume reference point `r` (canonical `[2*1 + 1, ..., 2*M + 1]`).
    pub hv_reference: Vec<f64>,
    /// Adverse landscape stratum.
    pub stratum: WfgAdverseStratum,
    /// Bound `WfgProblem::replay_identity().root()`.
    pub problem_identity_root: u64,
}

impl WfgFamilyProblemSpec {
    /// Validate and construct a registered WFG family problem entry.
    pub fn new(
        variant: WfgVariant,
        objectives: usize,
        position_parameters: usize,
        distance_parameters: usize,
    ) -> Result<Self, WfgProfileError> {
        if !(2..=3).contains(&objectives) {
            return Err(WfgProfileError::InvalidProfileContract(
                "exact independent HV authority requires 2 or 3 objectives",
            ));
        }
        let problem = WfgProblem::new(
            variant,
            objectives,
            position_parameters,
            distance_parameters,
        )?;
        let hv_reference: Vec<f64> = (1..=objectives).map(|m| 2.0 * m as f64 + 1.0).collect();
        Ok(Self {
            variant,
            objectives,
            position_parameters,
            distance_parameters,
            hv_reference,
            stratum: WfgAdverseStratum::for_variant(variant),
            problem_identity_root: problem.replay_identity().root(),
        })
    }

    /// Instantiate the underlying immutable [`WfgProblem`].
    pub fn instantiate(&self) -> Result<WfgProblem, WfgProfileError> {
        Ok(WfgProblem::new(
            self.variant,
            self.objectives,
            self.position_parameters,
            self.distance_parameters,
        )?)
    }

    /// Total decision dimension `k + l`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.position_parameters + self.distance_parameters
    }

    /// Objective scale vector `[2, 4, ..., 2M]`.
    #[must_use]
    pub fn objective_scales(&self) -> Vec<f64> {
        (1..=self.objectives).map(|m| 2.0 * m as f64).collect()
    }
}

/// Immutable versioned WFG1–WFG9 quality profile specification.
#[derive(Debug, Clone, PartialEq)]
pub struct WfgQualityProfile {
    /// Schema version string.
    pub schema_version: String,
    /// Registered problems (canonical WFG1–WFG9 order).
    pub problems: Vec<WfgFamilyProblemSpec>,
    /// Comparison algorithms executed under strictly matched budgets.
    pub algorithms: Vec<WfgAlgorithm>,
    /// Preregistered, duplicate-free, non-cherry-picked seed panel.
    pub seed_panel: Vec<u64>,
    /// Matched population size (even, >= 4).
    pub population_size: usize,
    /// Matched generation count (>= 1).
    pub generations: usize,
    /// Matched exact evaluation budget `population_size * (generations + 1)`.
    pub matched_evaluation_budget: usize,
    /// SBX crossover distribution index.
    pub eta_c: f64,
    /// Polynomial mutation distribution index.
    pub eta_m: f64,
    /// Das-Dennis reference divisions for NSGA-III.
    pub das_dennis_divisions: usize,
    /// Normalized-space coverage radius tolerance.
    pub coverage_tolerance: f64,
    /// Tail confidence level for CVaR reporting (e.g. 0.75 or 0.90).
    pub cvar_alpha: f64,
    /// Reference-front grid resolution per position axis.
    pub reference_grid_steps: usize,
    /// Preserved conformance tripwire (`== 0.25`).
    pub conformance_tripwire: f64,
    /// Separately labeled aspirational profile goal (`== 0.05`).
    pub aspirational_goal: f64,
    /// Wall time is explicitly diagnostic only unless separately authorized.
    pub wall_time_diagnostic_only: bool,
}

impl WfgQualityProfile {
    /// Build a canonical registered WFG1–WFG9 profile covering all nine families
    /// with preregistered deterministic seeds and strictly matched budgets.
    pub fn canonical_wfg1_9(
        objectives: usize,
        position_parameters: usize,
        distance_parameters: usize,
        population_size: usize,
        generations: usize,
        seed_panel: Vec<u64>,
    ) -> Result<Self, WfgProfileError> {
        let mut problems = Vec::with_capacity(9);
        for variant in WfgVariant::ALL {
            problems.push(WfgFamilyProblemSpec::new(
                variant,
                objectives,
                position_parameters,
                distance_parameters,
            )?);
        }
        let das_dennis_divisions = if objectives == 2 { 11 } else { 4 };
        let matched_evaluation_budget = population_size
            .checked_mul(generations.saturating_add(1))
            .ok_or(WfgProfileError::BudgetViolation(
                "evaluation budget overflow",
            ))?;
        let profile = Self {
            schema_version: WFG_QUALITY_PROFILE_SCHEMA_VERSION.to_string(),
            problems,
            algorithms: vec![WfgAlgorithm::Nsga3, WfgAlgorithm::Nsga2],
            seed_panel,
            population_size,
            generations,
            matched_evaluation_budget,
            eta_c: 20.0,
            eta_m: 20.0,
            das_dennis_divisions,
            coverage_tolerance: 0.20,
            cvar_alpha: 0.75,
            reference_grid_steps: if objectives == 2 { 48 } else { 10 },
            conformance_tripwire: WFG_CONFORMANCE_TRIPWIRE,
            aspirational_goal: WFG_ASPIRATIONAL_PROFILE_GOAL,
            wall_time_diagnostic_only: true,
        };
        profile.validate()?;
        Ok(profile)
    }

    /// Validate all structural, budget, seed-panel, and threshold invariants.
    pub fn validate(&self) -> Result<(), WfgProfileError> {
        if self.schema_version != WFG_QUALITY_PROFILE_SCHEMA_VERSION {
            return Err(WfgProfileError::InvalidProfileContract(
                "unsupported WFG quality profile schema version",
            ));
        }
        if self.conformance_tripwire.to_bits() != WFG_CONFORMANCE_TRIPWIRE.to_bits() {
            return Err(WfgProfileError::InvalidProfileContract(
                "conformance tripwire must remain exactly 0.25",
            ));
        }
        if self.aspirational_goal.to_bits() != WFG_ASPIRATIONAL_PROFILE_GOAL.to_bits() {
            return Err(WfgProfileError::InvalidProfileContract(
                "aspirational goal must remain exactly 0.05",
            ));
        }
        if !self.wall_time_diagnostic_only {
            return Err(WfgProfileError::InvalidProfileContract(
                "wall time must remain diagnostic-only unless separately authorized",
            ));
        }
        if self.problems.is_empty() {
            return Err(WfgProfileError::InvalidProfileContract(
                "profile must register at least one WFG problem",
            ));
        }
        let mut seen_variants = BTreeSet::new();
        for spec in &self.problems {
            let rebuilt = WfgFamilyProblemSpec::new(
                spec.variant,
                spec.objectives,
                spec.position_parameters,
                spec.distance_parameters,
            )?;
            if rebuilt != *spec {
                return Err(WfgProfileError::InvalidProfileContract(
                    "registered problem spec disagrees with immutable WfgProblem definition",
                ));
            }
            if !seen_variants.insert(spec.variant.name()) {
                return Err(WfgProfileError::InvalidProfileContract(
                    "duplicate WFG variant in profile",
                ));
            }
        }
        if self.algorithms.is_empty() {
            return Err(WfgProfileError::InvalidProfileContract(
                "at least one comparison algorithm required",
            ));
        }
        let unique_algs: BTreeSet<WfgAlgorithm> = self.algorithms.iter().copied().collect();
        if unique_algs.len() != self.algorithms.len() {
            return Err(WfgProfileError::InvalidProfileContract(
                "duplicate algorithm in profile",
            ));
        }
        if self.seed_panel.is_empty() {
            return Err(WfgProfileError::SeedPanelViolation(
                "preregistered seed panel cannot be empty",
            ));
        }
        let unique_seeds: BTreeSet<u64> = self.seed_panel.iter().copied().collect();
        if unique_seeds.len() != self.seed_panel.len() {
            return Err(WfgProfileError::SeedPanelViolation(
                "preregistered seed panel contains duplicate seeds",
            ));
        }
        if self.population_size < 4 || !self.population_size.is_multiple_of(2) {
            return Err(WfgProfileError::BudgetViolation(
                "population_size must be an even integer >= 4",
            ));
        }
        if self.generations == 0 {
            return Err(WfgProfileError::BudgetViolation(
                "generations must be >= 1",
            ));
        }
        let expected_budget = self
            .population_size
            .checked_mul(self.generations + 1)
            .ok_or(WfgProfileError::BudgetViolation(
                "matched_evaluation_budget overflow",
            ))?;
        if self.matched_evaluation_budget != expected_budget {
            return Err(WfgProfileError::BudgetViolation(
                "matched_evaluation_budget != population_size * (generations + 1)",
            ));
        }
        if !self.eta_c.is_finite()
            || self.eta_c <= 0.0
            || !self.eta_m.is_finite()
            || self.eta_m <= 0.0
            || !self.coverage_tolerance.is_finite()
            || self.coverage_tolerance <= 0.0
            || !self.cvar_alpha.is_finite()
            || !(0.0..1.0).contains(&self.cvar_alpha)
            || self.das_dennis_divisions == 0
            || self.reference_grid_steps < 2
        {
            return Err(WfgProfileError::InvalidProfileContract(
                "invalid continuous/grid hyperparameter in profile",
            ));
        }
        Ok(())
    }

    /// Canonical BLAKE3 profile identity binding every problem, algorithm,
    /// preregistered seed, budget, and threshold.
    #[must_use]
    pub fn profile_digest(&self) -> [u8; 32] {
        let mut h = Blake3Hasher::new();
        h.update(b"fs-dfo/wfg-quality-profile/v1");
        h.update(self.schema_version.as_bytes());
        h.update(&[0xff]);
        h.update(&(self.problems.len() as u64).to_le_bytes());
        for p in &self.problems {
            h.update(p.variant.name().as_bytes());
            h.update(&[0]);
            h.update(&(p.objectives as u64).to_le_bytes());
            h.update(&(p.position_parameters as u64).to_le_bytes());
            h.update(&(p.distance_parameters as u64).to_le_bytes());
            h.update(&p.problem_identity_root.to_le_bytes());
            for &r in &p.hv_reference {
                h.update(&r.to_bits().to_le_bytes());
            }
        }
        h.update(&(self.algorithms.len() as u64).to_le_bytes());
        for &alg in &self.algorithms {
            h.update(alg.as_str().as_bytes());
            h.update(&[0]);
        }
        h.update(&(self.seed_panel.len() as u64).to_le_bytes());
        for &s in &self.seed_panel {
            h.update(&s.to_le_bytes());
        }
        h.update(&(self.population_size as u64).to_le_bytes());
        h.update(&(self.generations as u64).to_le_bytes());
        h.update(&(self.matched_evaluation_budget as u64).to_le_bytes());
        h.update(&self.eta_c.to_bits().to_le_bytes());
        h.update(&self.eta_m.to_bits().to_le_bytes());
        h.update(&(self.das_dennis_divisions as u64).to_le_bytes());
        h.update(&self.coverage_tolerance.to_bits().to_le_bytes());
        h.update(&self.cvar_alpha.to_bits().to_le_bytes());
        h.update(&(self.reference_grid_steps as u64).to_le_bytes());
        h.update(&self.conformance_tripwire.to_bits().to_le_bytes());
        h.update(&self.aspirational_goal.to_bits().to_le_bytes());
        h.update(&[u8::from(self.wall_time_diagnostic_only)]);
        *h.finalize().as_bytes()
    }
}

// ============================================================================
// Exact analytical reference Pareto front generator + corruption validator
// ============================================================================

fn eval_reference_shape(variant: WfgVariant, positioned: &[f64]) -> Vec<f64> {
    let m = positioned.len();
    match variant {
        WfgVariant::Wfg1 => {
            let mut s = convex_shape_ref(positioned);
            let waves = 5.0;
            let denom = 2.0 * waves * core::f64::consts::PI;
            let ripple = det::cos(denom.mul_add(positioned[0], core::f64::consts::FRAC_PI_2)) / denom;
            s[m - 1] = 1.0 - positioned[0] - ripple;
            s
        }
        WfgVariant::Wfg2 => {
            let mut s = convex_shape_ref(positioned);
            let ripple = det::cos(5.0 * positioned[0] * core::f64::consts::PI);
            s[m - 1] = 1.0 - positioned[0] * ripple * ripple;
            s
        }
        WfgVariant::Wfg3 => {
            let mut deg = vec![0.5; m];
            deg[0] = positioned[0];
            deg[m - 1] = 0.0;
            linear_shape_ref(&deg)
        }
        WfgVariant::Wfg4
        | WfgVariant::Wfg5
        | WfgVariant::Wfg6
        | WfgVariant::Wfg7
        | WfgVariant::Wfg8
        | WfgVariant::Wfg9 => concave_shape_ref(positioned),
    }
}

fn convex_shape_ref(u: &[f64]) -> Vec<f64> {
    let m = u.len();
    let mut prefix = Vec::with_capacity(m);
    let mut prod = 1.0;
    prefix.push(prod);
    for &c in &u[..m - 1] {
        prod *= 1.0 - det::cos(c * core::f64::consts::FRAC_PI_2);
        prefix.push(prod);
    }
    let mut out = Vec::with_capacity(m);
    for obj in 1..=m {
        let idx = m - obj;
        let val = if obj == 1 {
            prefix[idx]
        } else {
            prefix[idx] * (1.0 - det::sin(u[idx] * core::f64::consts::FRAC_PI_2))
        };
        out.push(val);
    }
    out
}

fn linear_shape_ref(u: &[f64]) -> Vec<f64> {
    let m = u.len();
    let mut prefix = Vec::with_capacity(m);
    let mut prod = 1.0;
    prefix.push(prod);
    for &c in &u[..m - 1] {
        prod *= c;
        prefix.push(prod);
    }
    let mut out = Vec::with_capacity(m);
    for obj in 1..=m {
        let idx = m - obj;
        let val = if obj == 1 {
            prefix[idx]
        } else {
            prefix[idx] * (1.0 - u[idx])
        };
        out.push(val);
    }
    out
}

fn concave_shape_ref(u: &[f64]) -> Vec<f64> {
    let m = u.len();
    let mut prefix = Vec::with_capacity(m);
    let mut prod = 1.0;
    prefix.push(prod);
    for &c in &u[..m - 1] {
        prod *= det::sin(c * core::f64::consts::FRAC_PI_2);
        prefix.push(prod);
    }
    let mut out = Vec::with_capacity(m);
    for obj in 1..=m {
        let idx = m - obj;
        let val = if obj == 1 {
            prefix[idx]
        } else {
            prefix[idx] * det::cos(u[idx] * core::f64::consts::FRAC_PI_2)
        };
        out.push(val);
    }
    out
}

/// Generate the exact analytical Pareto-optimal reference front (with `distance = 0`)
/// for a registered WFG1–WFG9 specification.
pub fn generate_reference_front(
    spec: &WfgFamilyProblemSpec,
    grid_steps: usize,
) -> Result<Vec<Vec<f64>>, WfgProfileError> {
    if grid_steps < 2 {
        return Err(WfgProfileError::CorruptedReferenceFront(
            "reference_grid_steps must be >= 2",
        ));
    }
    let m = spec.objectives;
    let scales = spec.objective_scales();
    let mut raw = Vec::new();

    if spec.variant == WfgVariant::Wfg3 || m == 2 {
        for i in 0..=grid_steps {
            let u0 = i as f64 / grid_steps as f64;
            let mut pos = vec![0.5; m];
            pos[0] = u0;
            pos[m - 1] = 0.0;
            let h = eval_reference_shape(spec.variant, &pos);
            let pt: Vec<f64> = h.iter().zip(&scales).map(|(&hv, &sv)| hv * sv).collect();
            raw.push(pt);
        }
    } else if m == 3 {
        for i in 0..=grid_steps {
            let u0 = i as f64 / grid_steps as f64;
            for j in 0..=grid_steps {
                let u1 = j as f64 / grid_steps as f64;
                let pos = [u0, u1, 0.0];
                let h = eval_reference_shape(spec.variant, &pos);
                let pt: Vec<f64> = h.iter().zip(&scales).map(|(&hv, &sv)| hv * sv).collect();
                raw.push(pt);
            }
        }
    } else {
        return Err(WfgProfileError::InvalidProfileContract(
            "reference generator supports 2 or 3 objectives",
        ));
    }

    let front = independent_nondominated_dedup(&raw, 1.0e-12)?;
    validate_reference_front(spec, &front)?;
    Ok(front)
}

/// Validate a supplied reference Pareto front against every structural and
/// dominance invariant (refuses corruption, truncation, duplicates, domination,
/// or out-of-range coordinates).
pub fn validate_reference_front(
    spec: &WfgFamilyProblemSpec,
    front: &[Vec<f64>],
) -> Result<(), WfgProfileError> {
    if front.len() < 2 {
        return Err(WfgProfileError::CorruptedReferenceFront(
            "reference front must have at least 2 distinct points",
        ));
    }
    let m = spec.objectives;
    let scales = spec.objective_scales();
    for pt in front {
        if pt.len() != m {
            return Err(WfgProfileError::CorruptedReferenceFront(
                "reference point objective dimension mismatch",
            ));
        }
        for (axis, &v) in pt.iter().enumerate() {
            if !v.is_finite() {
                return Err(WfgProfileError::CorruptedReferenceFront(
                    "reference front contains non-finite coordinate",
                ));
            }
            if v < -1.0e-12 || v > scales[axis] + 1.0e-9 || v >= spec.hv_reference[axis] {
                return Err(WfgProfileError::CorruptedReferenceFront(
                    "reference front coordinate outside true front bounds [0, 2m]",
                ));
            }
        }
    }
    for i in 0..front.len() {
        for j in (i + 1)..front.len() {
            let same = front[i]
                .iter()
                .zip(&front[j])
                .all(|(a, b)| (a - b).abs() <= 1.0e-12);
            if same {
                return Err(WfgProfileError::CorruptedReferenceFront(
                    "reference front contains duplicate points",
                ));
            }
            if independent_dominates(&front[i], &front[j])
                || independent_dominates(&front[j], &front[i])
            {
                return Err(WfgProfileError::CorruptedReferenceFront(
                    "reference front contains mutually dominated points",
                ));
            }
        }
    }
    Ok(())
}

/// Canonical digest of a reference front (order-independent via deterministic sort).
#[must_use]
pub fn reference_front_digest(front: &[Vec<f64>]) -> [u8; 32] {
    let mut sorted = front.to_vec();
    sorted.sort_by(|a, b| cmp_point_total(a, b));
    let mut h = Blake3Hasher::new();
    h.update(b"fs-dfo/wfg-reference-front/v1");
    h.update(&(sorted.len() as u64).to_le_bytes());
    for pt in &sorted {
        h.update(&(pt.len() as u64).to_le_bytes());
        for &v in pt {
            h.update(&v.to_bits().to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

// ============================================================================
// Independent metric authority (zero shared calls to fs_dfo::moo)
// ============================================================================

fn cmp_point_total(a: &[f64], b: &[f64]) -> core::cmp::Ordering {
    for (x, y) in a.iter().zip(b) {
        let ord = x.total_cmp(y);
        if ord != core::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

/// Independent strict Pareto dominance check (minimization): `a` dominates `b` iff
/// `a_m <= b_m` for all `m` and `a_m < b_m` for at least one `m`.
#[must_use]
pub fn independent_dominates(a: &[f64], b: &[f64]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let mut strictly_better = false;
    for (&x, &y) in a.iter().zip(b) {
        if x > y {
            return false;
        }
        if x < y {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Independently filter a front to strictly nondominated, deduplicated points
/// in deterministic lexicographic order (invariant to input permutation).
pub fn independent_nondominated_dedup(
    points: &[Vec<f64>],
    dedup_tol: f64,
) -> Result<Vec<Vec<f64>>, WfgProfileError> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let m = points[0].len();
    if m == 0 {
        return Err(WfgProfileError::InvalidProfileContract(
            "zero objective dimension",
        ));
    }
    let mut clean = Vec::with_capacity(points.len());
    for pt in points {
        if pt.len() != m || pt.iter().any(|v| !v.is_finite()) {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "front contains non-finite or mismatched-dimension point",
            ));
        }
        clean.push(pt.clone());
    }
    clean.sort_by(|a, b| cmp_point_total(a, b));
    let mut deduped: Vec<Vec<f64>> = Vec::with_capacity(clean.len());
    for pt in clean {
        let is_dup = deduped.iter().any(|existing| {
            existing
                .iter()
                .zip(&pt)
                .all(|(x, y)| (x - y).abs() <= dedup_tol)
        });
        if !is_dup {
            deduped.push(pt);
        }
    }
    let mut nd = Vec::with_capacity(deduped.len());
    for i in 0..deduped.len() {
        let mut dominated = false;
        for j in 0..deduped.len() {
            if i != j && independent_dominates(&deduped[j], &deduped[i]) {
                dominated = true;
                break;
            }
        }
        if !dominated {
            nd.push(deduped[i].clone());
        }
    }
    Ok(nd)
}

/// Independent IGD+ (Ishibuchi et al. 2015) with optional per-axis scale normalization.
/// When `scales` is `Some(s)`, coordinates are divided by `s[axis]` before distance evaluation.
pub fn independent_igd_plus(
    approx_front: &[Vec<f64>],
    reference_front: &[Vec<f64>],
    scales: Option<&[f64]>,
) -> Result<f64, WfgProfileError> {
    if reference_front.is_empty() || approx_front.is_empty() {
        return Err(WfgProfileError::IndependentMetricDisagreement(
            "IGD+ requires non-empty approximation and reference fronts",
        ));
    }
    let m = reference_front[0].len();
    if let Some(s) = scales {
        if s.len() != m || s.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(WfgProfileError::InvalidProfileContract(
                "invalid axis normalization scales",
            ));
        }
    }
    let mut total = 0.0_f64;
    for r in reference_front {
        if r.len() != m {
            return Err(WfgProfileError::CorruptedReferenceFront(
                "reference point dimension mismatch in IGD+",
            ));
        }
        let mut best = f64::INFINITY;
        for a in approx_front {
            if a.len() != m {
                return Err(WfgProfileError::IndependentMetricDisagreement(
                    "approx point dimension mismatch in IGD+",
                ));
            }
            let mut sq = 0.0_f64;
            for axis in 0..m {
                let inv_scale = scales.map_or(1.0, |s| 1.0 / s[axis]);
                let diff = (a[axis] - r[axis]) * inv_scale;
                if diff > 0.0 {
                    sq = diff.mul_add(diff, sq);
                }
            }
            let dist = det::sqrt(sq);
            if dist < best {
                best = dist;
            }
        }
        total += best;
    }
    Ok(total / reference_front.len() as f64)
}

/// Independent exact hypervolume for 2-D and 3-D fronts (minimization).
/// Completely separate implementation from [`crate::moo::hypervolume`].
pub fn independent_hypervolume_exact(
    front: &[Vec<f64>],
    reference: &[f64],
) -> Result<f64, WfgProfileError> {
    let m = reference.len();
    if !(2..=3).contains(&m) || reference.iter().any(|v| !v.is_finite()) {
        return Err(WfgProfileError::InvalidProfileContract(
            "independent exact HV supports finite 2-D or 3-D reference points",
        ));
    }
    // Filter to points strictly dominating the reference point.
    let mut dominated_pts: Vec<Vec<f64>> = Vec::new();
    for pt in front {
        if pt.len() != m || pt.iter().any(|v| !v.is_finite()) {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "invalid point in exact HV",
            ));
        }
        if pt.iter().zip(reference).all(|(a, r)| a < r) {
            dominated_pts.push(pt.clone());
        }
    }
    if dominated_pts.is_empty() {
        return Ok(0.0);
    }
    if m == 2 {
        Ok(hv_2d_sweep(&dominated_pts, reference[0], reference[1]))
    } else {
        // Exact 3-D slicing along axis 2 (z): sort by z ascending; each slice
        // [z_k, z_{k+1}] has active 2-D projection of all points with z <= z_k.
        dominated_pts.sort_by(|a, b| a[2].total_cmp(&b[2]));
        let mut vol = 0.0_f64;
        let mut active_2d: Vec<Vec<f64>> = Vec::with_capacity(dominated_pts.len());
        let mut idx = 0usize;
        while idx < dominated_pts.len() {
            let z_cur = dominated_pts[idx][2];
            while idx < dominated_pts.len() && dominated_pts[idx][2].to_bits() == z_cur.to_bits() {
                active_2d.push(vec![dominated_pts[idx][0], dominated_pts[idx][1]]);
                idx += 1;
            }
            let z_next = if idx < dominated_pts.len() {
                dominated_pts[idx][2]
            } else {
                reference[2]
            };
            let dz = z_next - z_cur;
            if dz > 0.0 {
                let area = hv_2d_sweep(&active_2d, reference[0], reference[1]);
                vol = area.mul_add(dz, vol);
            }
        }
        Ok(vol)
    }
}

fn hv_2d_sweep(pts: &[Vec<f64>], rx: f64, ry: f64) -> f64 {
    let mut sorted: Vec<(f64, f64)> = pts
        .iter()
        .filter(|p| p[0] < rx && p[1] < ry)
        .map(|p| (p[0], p[1]))
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut area = 0.0_f64;
    let mut best_y = ry;
    for (x, y) in sorted {
        if y < best_y {
            area = (rx - x).mul_add(best_y - y, area);
            best_y = y;
        }
    }
    area
}

/// Independent normalized-space coverage fraction: fraction of reference points
/// that have at least one nondominated approximation point within `tol` in
/// normalized Euclidean distance.
pub fn independent_coverage(
    approx_front: &[Vec<f64>],
    reference_front: &[Vec<f64>],
    scales: &[f64],
    tol: f64,
) -> Result<f64, WfgProfileError> {
    if reference_front.is_empty() {
        return Err(WfgProfileError::CorruptedReferenceFront(
            "empty reference front in coverage",
        ));
    }
    let m = scales.len();
    let mut covered = 0usize;
    for r in reference_front {
        let hit = approx_front.iter().any(|a| {
            let mut sq = 0.0_f64;
            for axis in 0..m {
                let d = (a[axis] - r[axis]) / scales[axis];
                sq = d.mul_add(d, sq);
            }
            det::sqrt(sq) <= tol
        });
        if hit {
            covered += 1;
        }
    }
    Ok(covered as f64 / reference_front.len() as f64)
}

// ============================================================================
// Seed run records, distribution summaries, paired comparison, & report verification
// ============================================================================

/// Outcome of one matched-budget `(problem, algorithm, seed)` run.
#[derive(Debug, Clone, PartialEq)]
pub struct WfgSeedRunMetrics {
    /// Registered WFG variant.
    pub variant: WfgVariant,
    /// Executed algorithm.
    pub algorithm: WfgAlgorithm,
    /// Preregistered seed.
    pub seed: u64,
    /// Exact evaluations consumed (must equal `matched_evaluation_budget`).
    pub evaluations_used: usize,
    /// Raw returned front cardinality before filtering.
    pub raw_front_size: usize,
    /// Deduplicated, strictly nondominated front cardinality.
    pub nondominated_front_size: usize,
    /// Independent normalized IGD+ (comparable to `0.25` tripwire and `0.05` goal).
    pub normalized_igd_plus: f64,
    /// Independent unnormalized (raw-scale) IGD+.
    pub raw_igd_plus: f64,
    /// Independent exact hypervolume.
    pub hypervolume_independent: f64,
    /// Producer [`crate::moo::hypervolume`] cross-check value.
    pub hypervolume_moo: f64,
    /// Reference-front coverage fraction in `[0, 1]`.
    pub coverage_fraction: f64,
    /// Canonical BLAKE3 digest of the filtered nondominated front.
    pub front_digest: [u8; 32],
}

/// Distribution summary across the full preregistered seed panel for one
/// `(problem, algorithm)` pair.
#[derive(Debug, Clone, PartialEq)]
pub struct WfgFamilyDistributionSummary {
    /// Registered WFG variant.
    pub variant: WfgVariant,
    /// Adverse landscape stratum.
    pub stratum: WfgAdverseStratum,
    /// Algorithm summarized.
    pub algorithm: WfgAlgorithm,
    /// Number of preregistered seeds summarized (must equal full seed panel length).
    pub seed_count: usize,
    /// Median normalized IGD+.
    pub median_igd_plus: f64,
    /// Worst-case (maximum) normalized IGD+.
    pub worst_igd_plus: f64,
    /// Upper-tail CVaR of normalized IGD+ at `profile.cvar_alpha`.
    pub cvar_igd_plus: f64,
    /// Median exact hypervolume.
    pub median_hypervolume: f64,
    /// Worst-case (minimum) exact hypervolume.
    pub worst_hypervolume: f64,
    /// Median normalized coverage fraction.
    pub median_coverage: f64,
    /// Worst-case (minimum) normalized coverage fraction.
    pub worst_coverage: f64,
    /// Existing conformance tripwire verdict (`worst_igd_plus <= 0.25`).
    pub passes_conformance_tripwire: bool,
    /// Distinct aspirational profile goal verdict (`median_igd_plus <= 0.05`).
    pub meets_aspirational_goal: bool,
}

/// Seed-paired comparison between two algorithms on identical preregistered
/// seeds and strictly matched budgets.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedAlgorithmComparison {
    /// Registered WFG variant.
    pub variant: WfgVariant,
    /// Baseline algorithm (e.g., `Nsga2`).
    pub baseline: WfgAlgorithm,
    /// Challenger algorithm (e.g., `Nsga3`).
    pub challenger: WfgAlgorithm,
    /// Matched evaluation budget used by both algorithms.
    pub matched_budget: usize,
    /// Number of paired preregistered seeds.
    pub paired_seeds: usize,
    /// Median paired IGD+ delta (`challenger - baseline`; negative favors challenger).
    pub median_igd_plus_delta: f64,
    /// Worst-case paired IGD+ delta (`max(challenger - baseline)`).
    pub worst_igd_plus_delta: f64,
    /// Median paired hypervolume delta (`challenger - baseline`; positive favors challenger).
    pub median_hv_delta: f64,
    /// Count of seeds where challenger strictly improved normalized IGD+.
    pub challenger_igd_wins: usize,
}

/// Aggregated adverse-stratum quality summary.
#[derive(Debug, Clone, PartialEq)]
pub struct StratumSummary {
    /// Adverse landscape stratum.
    pub stratum: WfgAdverseStratum,
    /// Algorithm summarized.
    pub algorithm: WfgAlgorithm,
    /// Number of WFG family members in this stratum.
    pub problem_count: usize,
    /// Worst normalized IGD+ across all problems and seeds in this stratum.
    pub stratum_worst_igd_plus: f64,
    /// Mean of per-problem median IGD+ values.
    pub stratum_mean_median_igd_plus: f64,
    /// Fraction of problems in this stratum passing the `0.25` conformance tripwire.
    pub conformance_pass_fraction: f64,
    /// Fraction of problems in this stratum meeting the `0.05` aspirational goal.
    pub aspirational_goal_fraction: f64,
}

/// Complete, sealed WFG1–WFG9 quality profile execution report.
#[derive(Debug, Clone, PartialEq)]
pub struct WfgQualityProfileReport {
    /// Immutable profile specification executed.
    pub profile: WfgQualityProfile,
    /// Bound profile digest.
    pub profile_digest: [u8; 32],
    /// Reference-front digests keyed by variant name.
    pub reference_digests: BTreeMap<String, [u8; 32]>,
    /// Per-(variant, algorithm, seed) metrics.
    pub seed_runs: Vec<WfgSeedRunMetrics>,
    /// Per-(variant, algorithm) distribution summaries.
    pub summaries: Vec<WfgFamilyDistributionSummary>,
    /// Paired algorithm comparisons on identical seeds & budgets.
    pub paired_comparisons: Vec<PairedAlgorithmComparison>,
    /// Adverse-strata rollups.
    pub strata: Vec<StratumSummary>,
    /// Explicit no-claim disclosure (wall time is diagnostic only).
    pub no_claim_notice: String,
    /// Canonical BLAKE3 report digest.
    pub report_digest: [u8; 32],
}

fn median_sorted(values: &[f64]) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

/// Compute the canonical BLAKE3 digest of a [`WfgQualityProfileReport`].
#[must_use]
pub fn compute_report_digest(report: &WfgQualityProfileReport) -> [u8; 32] {
    let mut h = Blake3Hasher::new();
    h.update(b"fs-dfo/wfg-quality-report/v1");
    h.update(&report.profile_digest);
    h.update(&(report.reference_digests.len() as u64).to_le_bytes());
    for (name, dig) in &report.reference_digests {
        h.update(name.as_bytes());
        h.update(&[0]);
        h.update(dig);
    }
    h.update(&(report.seed_runs.len() as u64).to_le_bytes());
    for run in &report.seed_runs {
        h.update(run.variant.name().as_bytes());
        h.update(&[0]);
        h.update(run.algorithm.as_str().as_bytes());
        h.update(&[0]);
        h.update(&run.seed.to_le_bytes());
        h.update(&(run.evaluations_used as u64).to_le_bytes());
        h.update(&(run.nondominated_front_size as u64).to_le_bytes());
        h.update(&run.normalized_igd_plus.to_bits().to_le_bytes());
        h.update(&run.raw_igd_plus.to_bits().to_le_bytes());
        h.update(&run.hypervolume_independent.to_bits().to_le_bytes());
        h.update(&run.hypervolume_moo.to_bits().to_le_bytes());
        h.update(&run.coverage_fraction.to_bits().to_le_bytes());
        h.update(&run.front_digest);
    }
    h.update(&(report.summaries.len() as u64).to_le_bytes());
    for s in &report.summaries {
        h.update(s.variant.name().as_bytes());
        h.update(&[0]);
        h.update(s.stratum.as_str().as_bytes());
        h.update(&[0]);
        h.update(s.algorithm.as_str().as_bytes());
        h.update(&[0]);
        h.update(&(s.seed_count as u64).to_le_bytes());
        h.update(&s.median_igd_plus.to_bits().to_le_bytes());
        h.update(&s.worst_igd_plus.to_bits().to_le_bytes());
        h.update(&s.cvar_igd_plus.to_bits().to_le_bytes());
        h.update(&s.median_hypervolume.to_bits().to_le_bytes());
        h.update(&s.worst_hypervolume.to_bits().to_le_bytes());
        h.update(&s.median_coverage.to_bits().to_le_bytes());
        h.update(&s.worst_coverage.to_bits().to_le_bytes());
        h.update(&[
            u8::from(s.passes_conformance_tripwire),
            u8::from(s.meets_aspirational_goal),
        ]);
    }
    h.update(&(report.paired_comparisons.len() as u64).to_le_bytes());
    for p in &report.paired_comparisons {
        h.update(p.variant.name().as_bytes());
        h.update(&[0]);
        h.update(p.baseline.as_str().as_bytes());
        h.update(&[0]);
        h.update(p.challenger.as_str().as_bytes());
        h.update(&[0]);
        h.update(&(p.matched_budget as u64).to_le_bytes());
        h.update(&(p.paired_seeds as u64).to_le_bytes());
        h.update(&p.median_igd_plus_delta.to_bits().to_le_bytes());
        h.update(&p.worst_igd_plus_delta.to_bits().to_le_bytes());
        h.update(&p.median_hv_delta.to_bits().to_le_bytes());
        h.update(&(p.challenger_igd_wins as u64).to_le_bytes());
    }
    h.update(&(report.strata.len() as u64).to_le_bytes());
    for st in &report.strata {
        h.update(st.stratum.as_str().as_bytes());
        h.update(&[0]);
        h.update(st.algorithm.as_str().as_bytes());
        h.update(&[0]);
        h.update(&(st.problem_count as u64).to_le_bytes());
        h.update(&st.stratum_worst_igd_plus.to_bits().to_le_bytes());
        h.update(&st.stratum_mean_median_igd_plus.to_bits().to_le_bytes());
        h.update(&st.conformance_pass_fraction.to_bits().to_le_bytes());
        h.update(&st.aspirational_goal_fraction.to_bits().to_le_bytes());
    }
    h.update(report.no_claim_notice.as_bytes());
    *h.finalize().as_bytes()
}

/// Execute the full registered WFG1–WFG9 quality profile under strictly matched
/// evaluation budgets with cooperative cancellation and independent metric authority.
pub fn run_wfg_quality_profile(
    profile: &WfgQualityProfile,
    cx: &Cx<'_>,
) -> Result<WfgQualityProfileReport, WfgProfileError> {
    profile.validate()?;
    let profile_digest = profile.profile_digest();

    let mut reference_fronts: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    let mut reference_digests: BTreeMap<String, [u8; 32]> = BTreeMap::new();
    for spec in &profile.problems {
        if cx.checkpoint().is_err() {
            return Err(WfgProfileError::Cancelled);
        }
        let rf = generate_reference_front(spec, profile.reference_grid_steps)?;
        reference_digests.insert(spec.variant.name().to_string(), reference_front_digest(&rf));
        reference_fronts.insert(spec.variant.name().to_string(), rf);
    }

    let mut seed_runs = Vec::new();
    let mut summaries = Vec::new();
    let mut paired_comparisons = Vec::new();

    for spec in &profile.problems {
        let problem = spec.instantiate()?;
        let dim = spec.dimension();
        let scales = spec.objective_scales();
        let rf = reference_fronts
            .get(spec.variant.name())
            .ok_or(WfgProfileError::CorruptedReferenceFront("missing reference front"))?;
        let directions = das_dennis(spec.objectives, profile.das_dennis_divisions);

        let mut per_alg_runs: BTreeMap<WfgAlgorithm, Vec<WfgSeedRunMetrics>> = BTreeMap::new();
        for &algorithm in &profile.algorithms {
            let mut runs_for_alg = Vec::with_capacity(profile.seed_panel.len());
            for &seed in &profile.seed_panel {
                if cx.checkpoint().is_err() {
                    return Err(WfgProfileError::Cancelled);
                }
                let params = NsgaParams {
                    pop: profile.population_size,
                    generations: profile.generations,
                    eta_c: profile.eta_c,
                    eta_m: profile.eta_m,
                    p_mut: 1.0 / dim as f64,
                    seed,
                };
                let mut eval_count = 0usize;
                let mut fault: Option<&'static str> = None;
                let mut eval_fn = |x: &[f64]| -> Vec<f64> {
                    eval_count += 1;
                    match problem.evaluate_normalized(x) {
                        Ok(eval) => eval.into_objectives(),
                        Err(_) => {
                            fault = Some("WFG evaluator refused normalized coordinate");
                            vec![f64::NAN; spec.objectives]
                        }
                    }
                };
                let raw_front = match algorithm {
                    WfgAlgorithm::Nsga3 => {
                        nsga3(&mut eval_fn, dim, (0.0, 1.0), &directions, &params)
                    }
                    WfgAlgorithm::Nsga2 => nsga2(&mut eval_fn, dim, (0.0, 1.0), &params),
                };
                if let Some(msg) = fault {
                    return Err(WfgProfileError::EvaluationFault(msg));
                }
                if eval_count != profile.matched_evaluation_budget {
                    return Err(WfgProfileError::BudgetViolation(
                        "actual evaluation count disagreed with matched_evaluation_budget",
                    ));
                }
                let raw_pts: Vec<Vec<f64>> = raw_front.iter().map(|ind| ind.f.clone()).collect();
                let nd_front = independent_nondominated_dedup(&raw_pts, 1.0e-12)?;
                let normalized_igd_plus = independent_igd_plus(&nd_front, rf, Some(&scales))?;
                let raw_igd_plus = independent_igd_plus(&nd_front, rf, None)?;
                let hv_ind = independent_hypervolume_exact(&nd_front, &spec.hv_reference)?;
                let hv_moo = moo_hypervolume(&nd_front, &spec.hv_reference);
                let hv_tol = METRIC_DISAGREEMENT_TOL * hv_ind.abs().max(hv_moo.abs()).max(1.0);
                if (hv_ind - hv_moo).abs() > hv_tol {
                    return Err(WfgProfileError::IndependentMetricDisagreement(
                        "independent exact HV disagreed with fs_dfo::moo::hypervolume",
                    ));
                }
                let coverage = independent_coverage(
                    &nd_front,
                    rf,
                    &scales,
                    profile.coverage_tolerance,
                )?;
                let run_metrics = WfgSeedRunMetrics {
                    variant: spec.variant,
                    algorithm,
                    seed,
                    evaluations_used: eval_count,
                    raw_front_size: raw_pts.len(),
                    nondominated_front_size: nd_front.len(),
                    normalized_igd_plus,
                    raw_igd_plus,
                    hypervolume_independent: hv_ind,
                    hypervolume_moo: hv_moo,
                    coverage_fraction: coverage,
                    front_digest: reference_front_digest(&nd_front),
                };
                runs_for_alg.push(run_metrics.clone());
                seed_runs.push(run_metrics);
            }

            let igds: Vec<f64> = runs_for_alg.iter().map(|r| r.normalized_igd_plus).collect();
            let hvs: Vec<f64> = runs_for_alg
                .iter()
                .map(|r| r.hypervolume_independent)
                .collect();
            let covs: Vec<f64> = runs_for_alg.iter().map(|r| r.coverage_fraction).collect();
            let worst_igd = igds
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let median_igd = median_sorted(&igds);
            let cvar_report = empirical_cvar(&igds, profile.cvar_alpha).map_err(|_| {
                WfgProfileError::IndependentMetricDisagreement("empirical_cvar refused IGD+ sample")
            })?;
            let worst_hv = hvs.iter().copied().fold(f64::INFINITY, f64::min);
            let median_hv = median_sorted(&hvs);
            let worst_cov = covs.iter().copied().fold(f64::INFINITY, f64::min);
            let median_cov = median_sorted(&covs);

            summaries.push(WfgFamilyDistributionSummary {
                variant: spec.variant,
                stratum: spec.stratum,
                algorithm,
                seed_count: runs_for_alg.len(),
                median_igd_plus: median_igd,
                worst_igd_plus: worst_igd,
                cvar_igd_plus: cvar_report.cvar(),
                median_hypervolume: median_hv,
                worst_hypervolume: worst_hv,
                median_coverage: median_cov,
                worst_coverage: worst_cov,
                passes_conformance_tripwire: worst_igd <= profile.conformance_tripwire,
                meets_aspirational_goal: median_igd <= profile.aspirational_goal,
            });
            per_alg_runs.insert(algorithm, runs_for_alg);
        }

        // Paired comparison for (Nsga2 baseline vs Nsga3 challenger) when both are present.
        if let (Some(base), Some(chal)) = (
            per_alg_runs.get(&WfgAlgorithm::Nsga2),
            per_alg_runs.get(&WfgAlgorithm::Nsga3),
        ) {
            let mut igd_deltas = Vec::with_capacity(base.len());
            let mut hv_deltas = Vec::with_capacity(base.len());
            let mut wins = 0usize;
            for (b, c) in base.iter().zip(chal.iter()) {
                if b.seed != c.seed || b.evaluations_used != c.evaluations_used {
                    return Err(WfgProfileError::BudgetViolation(
                        "paired comparison seeds or budgets diverged",
                    ));
                }
                let d_igd = c.normalized_igd_plus - b.normalized_igd_plus;
                let d_hv = c.hypervolume_independent - b.hypervolume_independent;
                if d_igd < 0.0 {
                    wins += 1;
                }
                igd_deltas.push(d_igd);
                hv_deltas.push(d_hv);
            }
            let worst_delta = igd_deltas
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            paired_comparisons.push(PairedAlgorithmComparison {
                variant: spec.variant,
                baseline: WfgAlgorithm::Nsga2,
                challenger: WfgAlgorithm::Nsga3,
                matched_budget: profile.matched_evaluation_budget,
                paired_seeds: base.len(),
                median_igd_plus_delta: median_sorted(&igd_deltas),
                worst_igd_plus_delta: worst_delta,
                median_hv_delta: median_sorted(&hv_deltas),
                challenger_igd_wins: wins,
            });
        }
    }

    // Aggregate adverse strata deterministically via BTreeMap.
    let mut stratum_buckets: BTreeMap<(WfgAdverseStratum, WfgAlgorithm), Vec<&WfgFamilyDistributionSummary>> =
        BTreeMap::new();
    for s in &summaries {
        stratum_buckets
            .entry((s.stratum, s.algorithm))
            .or_default()
            .push(s);
    }
    let mut strata = Vec::with_capacity(stratum_buckets.len());
    for ((stratum, algorithm), items) in stratum_buckets {
        let count = items.len();
        let worst = items
            .iter()
            .map(|s| s.worst_igd_plus)
            .fold(f64::NEG_INFINITY, f64::max);
        let mean_med = items.iter().map(|s| s.median_igd_plus).sum::<f64>() / count as f64;
        let conf_pass = items
            .iter()
            .filter(|s| s.passes_conformance_tripwire)
            .count() as f64
            / count as f64;
        let asp_pass = items.iter().filter(|s| s.meets_aspirational_goal).count() as f64
            / count as f64;
        strata.push(StratumSummary {
            stratum,
            algorithm,
            problem_count: count,
            stratum_worst_igd_plus: worst,
            stratum_mean_median_igd_plus: mean_med,
            conformance_pass_fraction: conf_pass,
            aspirational_goal_fraction: asp_pass,
        });
    }

    let mut report = WfgQualityProfileReport {
        profile: profile.clone(),
        profile_digest,
        reference_digests,
        seed_runs,
        summaries,
        paired_comparisons,
        strata,
        no_claim_notice: "Conformance tripwire (<=0.25) and aspirational goal (<=0.05) are distinct; wall time is diagnostic only unless separately authorized; finite-budget WFG1-9 evidence is not a general convergence theorem.".to_string(),
        report_digest: [0u8; 32],
    };
    report.report_digest = compute_report_digest(&report);
    Ok(report)
}

/// Independently audit a retained [`WfgQualityProfileReport`] against an
/// expected immutable [`WfgQualityProfile`]: refuses seed substitution,
/// optional-stopping truncation, budget mismatch, reference corruption,
/// metric disagreement, threshold conflation, or digest tamper.
pub fn verify_wfg_quality_report(
    expected_profile: &WfgQualityProfile,
    report: &WfgQualityProfileReport,
) -> Result<(), WfgProfileError> {
    expected_profile.validate()?;
    report.profile.validate()?;

    let expected_pd = expected_profile.profile_digest();
    if report.profile_digest != expected_pd || report.profile.profile_digest() != expected_pd {
        return Err(WfgProfileError::DigestOrIdentityMismatch(
            "report profile_digest disagrees with expected preregistered profile",
        ));
    }
    if compute_report_digest(report) != report.report_digest {
        return Err(WfgProfileError::DigestOrIdentityMismatch(
            "report_digest mismatch (tampered payload)",
        ));
    }

    // Recompute every reference front digest independently to detect reference corruption.
    for spec in &expected_profile.problems {
        let rf = generate_reference_front(spec, expected_profile.reference_grid_steps)?;
        let expected_rf_digest = reference_front_digest(&rf);
        match report.reference_digests.get(spec.variant.name()) {
            Some(&got) if got == expected_rf_digest => {}
            _ => {
                return Err(WfgProfileError::CorruptedReferenceFront(
                    "reference front digest missing or disagrees with exact analytical front",
                ));
            }
        }
    }

    // Enforce complete panel coverage: no optional stopping, no dropped seeds, no extra budget.
    let expected_runs = expected_profile.problems.len()
        * expected_profile.algorithms.len()
        * expected_profile.seed_panel.len();
    if report.seed_runs.len() != expected_runs {
        return Err(WfgProfileError::IncompletePanelOrOptionalStopping(
            "seed_runs length disagrees with full preregistered (problems x algorithms x seeds) panel",
        ));
    }
    let expected_seeds: BTreeSet<u64> = expected_profile.seed_panel.iter().copied().collect();
    let mut seen_keys: BTreeSet<(&'static str, WfgAlgorithm, u64)> = BTreeSet::new();
    for run in &report.seed_runs {
        if !expected_seeds.contains(&run.seed) {
            return Err(WfgProfileError::SeedPanelViolation(
                "run uses a seed outside the preregistered seed panel",
            ));
        }
        if run.evaluations_used != expected_profile.matched_evaluation_budget {
            return Err(WfgProfileError::BudgetViolation(
                "run evaluation count disagrees with matched_evaluation_budget",
            ));
        }
        if !seen_keys.insert((run.variant.name(), run.algorithm, run.seed)) {
            return Err(WfgProfileError::SeedPanelViolation(
                "duplicate (variant, algorithm, seed) entry",
            ));
        }
        let hv_tol = METRIC_DISAGREEMENT_TOL
            * run
                .hypervolume_independent
                .abs()
                .max(run.hypervolume_moo.abs())
                .max(1.0);
        if (run.hypervolume_independent - run.hypervolume_moo).abs() > hv_tol {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "recorded independent and moo hypervolume disagree",
            ));
        }
        if !run.normalized_igd_plus.is_finite()
            || run.normalized_igd_plus < 0.0
            || !run.coverage_fraction.is_finite()
            || !(0.0..=1.0).contains(&run.coverage_fraction)
        {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "non-finite or out-of-range metric in seed run",
            ));
        }
    }

    // Recompute summary statistics independently and verify tripwire vs aspirational goal separation.
    let expected_summaries = expected_profile.problems.len() * expected_profile.algorithms.len();
    if report.summaries.len() != expected_summaries {
        return Err(WfgProfileError::IncompletePanelOrOptionalStopping(
            "summaries count disagrees with (problems x algorithms)",
        ));
    }
    for s in &report.summaries {
        if s.seed_count != expected_profile.seed_panel.len() {
            return Err(WfgProfileError::IncompletePanelOrOptionalStopping(
                "summary seed_count disagrees with full seed panel",
            ));
        }
        let matching: Vec<&WfgSeedRunMetrics> = report
            .seed_runs
            .iter()
            .filter(|r| r.variant == s.variant && r.algorithm == s.algorithm)
            .collect();
        if matching.len() != expected_profile.seed_panel.len() {
            return Err(WfgProfileError::IncompletePanelOrOptionalStopping(
                "missing seed runs for summary entry",
            ));
        }
        let igds: Vec<f64> = matching.iter().map(|r| r.normalized_igd_plus).collect();
        let hvs: Vec<f64> = matching.iter().map(|r| r.hypervolume_independent).collect();
        let covs: Vec<f64> = matching.iter().map(|r| r.coverage_fraction).collect();
        let exp_worst = igds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_med = median_sorted(&igds);
        let exp_cvar = empirical_cvar(&igds, expected_profile.cvar_alpha)
            .map_err(|_| WfgProfileError::IndependentMetricDisagreement("empirical_cvar failed"))?
            .cvar();
        let exp_med_hv = median_sorted(&hvs);
        let exp_worst_hv = hvs.iter().copied().fold(f64::INFINITY, f64::min);
        let exp_med_cov = median_sorted(&covs);
        let exp_worst_cov = covs.iter().copied().fold(f64::INFINITY, f64::min);
        if (s.worst_igd_plus - exp_worst).abs() > 1e-12
            || (s.median_igd_plus - exp_med).abs() > 1e-12
            || (s.cvar_igd_plus - exp_cvar).abs() > 1e-12
            || (s.median_hypervolume - exp_med_hv).abs() > 1e-10 * exp_med_hv.abs().max(1.0)
            || (s.worst_hypervolume - exp_worst_hv).abs() > 1e-10 * exp_worst_hv.abs().max(1.0)
            || (s.median_coverage - exp_med_cov).abs() > 1e-12
            || (s.worst_coverage - exp_worst_cov).abs() > 1e-12
        {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "summary median/worst/CVaR/HV/coverage disagrees with seed runs",
            ));
        }
        if s.passes_conformance_tripwire != (exp_worst <= WFG_CONFORMANCE_TRIPWIRE) {
            return Err(WfgProfileError::InvalidProfileContract(
                "conformance tripwire verdict disagrees with <= 0.25 rule",
            ));
        }
        if s.meets_aspirational_goal != (exp_med <= WFG_ASPIRATIONAL_PROFILE_GOAL) {
            return Err(WfgProfileError::InvalidProfileContract(
                "aspirational goal verdict disagrees with <= 0.05 rule",
            ));
        }
    }

    // Verify paired comparisons independently against retained seed runs.
    for p in &report.paired_comparisons {
        if p.matched_budget != expected_profile.matched_evaluation_budget
            || p.paired_seeds != expected_profile.seed_panel.len()
        {
            return Err(WfgProfileError::BudgetViolation(
                "paired comparison budget or seed count disagrees with profile",
            ));
        }
        let mut igd_deltas = Vec::with_capacity(expected_profile.seed_panel.len());
        let mut hv_deltas = Vec::with_capacity(expected_profile.seed_panel.len());
        let mut wins = 0usize;
        for &seed in &expected_profile.seed_panel {
            let b = report
                .seed_runs
                .iter()
                .find(|r| r.variant == p.variant && r.algorithm == p.baseline && r.seed == seed)
                .ok_or(WfgProfileError::IncompletePanelOrOptionalStopping(
                    "missing baseline seed run for paired comparison",
                ))?;
            let c = report
                .seed_runs
                .iter()
                .find(|r| r.variant == p.variant && r.algorithm == p.challenger && r.seed == seed)
                .ok_or(WfgProfileError::IncompletePanelOrOptionalStopping(
                    "missing challenger seed run for paired comparison",
                ))?;
            let d_igd = c.normalized_igd_plus - b.normalized_igd_plus;
            let d_hv = c.hypervolume_independent - b.hypervolume_independent;
            if d_igd < 0.0 {
                wins += 1;
            }
            igd_deltas.push(d_igd);
            hv_deltas.push(d_hv);
        }
        let exp_med_igd = median_sorted(&igd_deltas);
        let exp_worst_igd = igd_deltas
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let exp_med_hv = median_sorted(&hv_deltas);
        if (p.median_igd_plus_delta - exp_med_igd).abs() > 1e-12
            || (p.worst_igd_plus_delta - exp_worst_igd).abs() > 1e-12
            || (p.median_hv_delta - exp_med_hv).abs() > 1e-10 * exp_med_hv.abs().max(1.0)
            || p.challenger_igd_wins != wins
        {
            return Err(WfgProfileError::IndependentMetricDisagreement(
                "paired comparison delta or win count disagrees with seed runs",
            ));
        }
    }

    Ok(())
}
