//! Frozen-coefficient point-neutron kinetics, distinct from decay heat.
//!
//! The neutron amplitude `n` and effective precursor coordinates `C_i` obey
//! `n' = (rho-beta)n/Lambda + sum(lambda_i C_i) + S` and
//! `C_i' = beta_i n/Lambda - lambda_i C_i`. Their common normalization is
//! supplied by the caller. Neither an amplitude nor its time integral is a
//! fission count without a separately admitted flux/rate normalization.
//!
//! Constant-reactivity/source intervals delegate to the shared positive
//! first-order reaction propagator in [`fs_la::decay::reaction`] (`A = (Y - I)
//! diag(lambda)`), mapping neutrons to node `0` and precursors to nodes `1..=g`
//! with bounded yields in `[0, 2]` (`R >= (beta - rho) / Lambda`, self-yield
//! `1 + (rho - beta) / (Lambda * R)`, precursor yield `beta_i / (Lambda * R)`).
//! Population integrals come from `fs-la`'s population-integral maps and
//! uniform external sources flow through [`fs_la::decay::reaction::source`].
//! Reusing a [`PointKineticsWorkspace`] via [`PointKineticsState::trial_into`]
//! or [`PointKineticsState::advance_with_workspace`] performs zero warm heap
//! allocations. The original positive shifted Taylor exponential is retained as
//! [`PointKineticsState::trial_taylor_reference`] for regression comparison.
//!
//! Stiffness increases the scaling count logarithmically (with closed-form
//! two-state exact exchange/damping when applicable), not through explicit
//! prompt-lifetime substeps. No benchmark or cross-ISA replay claim is made.
//!
//! Series truncation and balance admission are budgeted. These are numerical
//! estimates, not interval certificates, data uncertainty bounds, or proof of a
//! spatial/thermal reactor model. See Argonne SAS4A/SASSYS-1, sections 4.2 and
//! 4.3, for the point-kinetics equations.

use fs_la::decay::reaction::source::ReactionSourcePlan;
use fs_la::decay::reaction::{ReactionAdvance, ReactionEdge, ReactionPlan, ReactionScratch};
use fs_la::decay::{DecayError, DecayLimits, MAX_DECAY_NODES};
use std::sync::Arc;

const MAX_REACTION_SQUARINGS: usize = 2048;
const MAX_REACTION_SERIES_TERMS: usize = 256;

/// One effective delayed-neutron group, not a delayed-energy reservoir.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayedNeutronGroup {
    /// Dimensionless effective fraction beta_i, in [0, 1).
    pub delayed_fraction: f64,
    /// Positive precursor decay constant [1/s].
    pub decay_constant_s_inv: f64,
}

/// Immutable caller-identified parameters for a fixed spatial/spectral shape.
#[derive(Clone, Debug, PartialEq)]
pub struct PointKineticsModel {
    data_id: String,
    generation_time_s: f64,
    groups: Vec<DelayedNeutronGroup>,
    delayed_fraction: f64,
}

impl PointKineticsModel {
    /// Admit explicit effective neutron data. No isotope constants, initial
    /// precursor equilibrium, or criticality calculation are supplied here.
    pub fn new(
        data_id: String,
        generation_time_s: f64,
        groups: Vec<DelayedNeutronGroup>,
    ) -> Result<Self, KineticsError> {
        if data_id.trim().is_empty() || !positive(generation_time_s) {
            return Err(KineticsError::InvalidInput(
                "data identity and positive generation time required",
            ));
        }
        if groups.iter().any(|group| {
            !nonnegative(group.delayed_fraction) || !positive(group.decay_constant_s_inv)
        }) {
            return Err(KineticsError::InvalidInput("invalid delayed-neutron group"));
        }
        let delayed_fraction = checked_sum(groups.iter().map(|group| group.delayed_fraction))?;
        if delayed_fraction >= 1.0 {
            return Err(KineticsError::InvalidInput(
                "total delayed fraction must be less than one",
            ));
        }
        Ok(Self {
            data_id,
            generation_time_s,
            groups,
            delayed_fraction,
        })
    }

    /// Original data/revision/applicability label; this label is not validation.
    #[must_use]
    pub fn data_id(&self) -> &str {
        &self.data_id
    }

    /// Effective prompt neutron generation time [s].
    #[must_use]
    pub const fn generation_time_s(&self) -> f64 {
        self.generation_time_s
    }

    /// Ordered, immutable neutron precursor data.
    #[must_use]
    pub fn groups(&self) -> &[DelayedNeutronGroup] {
        &self.groups
    }

    /// Sum of the effective delayed fractions.
    #[must_use]
    pub const fn delayed_fraction(&self) -> f64 {
        self.delayed_fraction
    }

    /// Explicitly construct the precursor coordinates for constant `n`.
    /// Calling this is an authored equilibrium-history assumption; `new` on
    /// the state always requires its own complete initial precursor vector.
    pub fn equilibrium_precursors(
        &self,
        neutron_population: f64,
    ) -> Result<Vec<f64>, KineticsError> {
        if !nonnegative(neutron_population) {
            return Err(KineticsError::InvalidInput("invalid neutron population"));
        }
        self.groups
            .iter()
            .map(|group| {
                finite(
                    (group.delayed_fraction / self.generation_time_s) / group.decay_constant_s_inv
                        * neutron_population,
                )
            })
            .collect()
    }
}

/// Work limits and absolute numerical tolerances for one accepted interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KineticsBudget {
    /// Maximum number of delayed-neutron groups; dense dimension is groups + 3.
    pub max_delayed_groups: usize,
    /// Maximum matrix squarings after scaling the positive operator.
    pub max_squarings: u32,
    /// Maximum nonconstant terms in the initial Taylor exponential.
    pub max_taylor_terms: usize,
    /// Allowed estimated L1 error of the population/precursor vector and
    /// allowed absolute population-balance residual, in the caller's units.
    pub population_tolerance: f64,
    /// Allowed estimated error in integral(n dt), in population units times s.
    pub integral_tolerance_population_s: f64,
}

impl KineticsBudget {
    fn validate(self) -> Result<(), KineticsError> {
        if !nonnegative(self.population_tolerance)
            || !nonnegative(self.integral_tolerance_population_s)
        {
            return Err(KineticsError::InvalidInput(
                "kinetics tolerances must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

/// Reusable heap buffers for allocation-free point-kinetics steps backed by
/// [`fs_la::decay::reaction`].
#[derive(Clone, Debug)]
pub struct PointKineticsWorkspace {
    rates: Vec<f64>,
    edges: Vec<ReactionEdge>,
    initial: Vec<f64>,
    injected: Vec<f64>,
    integrals: Vec<f64>,
    advance: ReactionAdvance,
    homogeneous_plan: ReactionPlan,
    source_plan: ReactionSourcePlan,
    scratch: ReactionScratch,
}

impl Default for PointKineticsWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl PointKineticsWorkspace {
    /// Construct an empty workspace; buffers grow on demand during the first
    /// step and are reused on subsequent steps without heap allocations.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rates: Vec::new(),
            edges: Vec::new(),
            initial: Vec::new(),
            injected: Vec::new(),
            integrals: Vec::new(),
            advance: ReactionAdvance::default(),
            homogeneous_plan: ReactionPlan::empty(),
            source_plan: ReactionSourcePlan::empty(),
            scratch: ReactionScratch::default(),
        }
    }

    /// Pre-allocate all buffers for up to `groups` delayed-neutron groups so
    /// even the first homogeneous or externally forced step allocates nothing.
    #[must_use]
    pub fn with_delayed_groups(groups: usize) -> Self {
        let nodes = groups.saturating_add(1);
        let max_edges = groups.saturating_mul(2).saturating_add(1);
        Self {
            rates: Vec::with_capacity(nodes),
            edges: Vec::with_capacity(max_edges),
            initial: Vec::with_capacity(nodes),
            injected: Vec::with_capacity(nodes),
            integrals: Vec::with_capacity(nodes),
            advance: ReactionAdvance {
                populations: Vec::with_capacity(nodes),
                removals: Vec::with_capacity(nodes),
                balance_residuals: Vec::with_capacity(nodes),
                population_balance_residual: 0.0,
            },
            homogeneous_plan: ReactionPlan::with_capacity(nodes),
            source_plan: ReactionSourcePlan::with_capacity(nodes),
            scratch: ReactionScratch::with_capacity(nodes),
        }
    }
}

/// Accepted neutron amplitude and effective precursor history.
/// Clone is an independent checkpoint; only immutable model data are shared.
#[derive(Clone, Debug, PartialEq)]
pub struct PointKineticsState {
    model: Arc<PointKineticsModel>,
    neutron_population: f64,
    precursor_populations: Vec<f64>,
}

impl PointKineticsState {
    /// Supply the actual initial history, in one consistent normalization.
    pub fn new(
        model: Arc<PointKineticsModel>,
        neutron_population: f64,
        precursor_populations: Vec<f64>,
    ) -> Result<Self, KineticsError> {
        if !nonnegative(neutron_population)
            || precursor_populations.len() != model.groups.len()
            || !precursor_populations.iter().copied().all(nonnegative)
        {
            return Err(KineticsError::InvalidInput(
                "invalid neutron or precursor inventory",
            ));
        }
        checked_sum(
            std::iter::once(neutron_population).chain(precursor_populations.iter().copied()),
        )?;
        Ok(Self {
            model,
            neutron_population,
            precursor_populations,
        })
    }

    /// Immutable source parameters.
    #[must_use]
    pub fn model(&self) -> &PointKineticsModel {
        &self.model
    }

    /// Current neutron amplitude, in the caller's fixed normalization.
    #[must_use]
    pub const fn neutron_population(&self) -> f64 {
        self.neutron_population
    }

    /// Current effective precursor coordinates in the original group order.
    #[must_use]
    pub fn precursor_populations(&self) -> &[f64] {
        &self.precursor_populations
    }

    /// Prepare a complete independent candidate on [`fs_la::decay::reaction`].
    /// Reactivity `rho` is finite and less than one; source is nonnegative
    /// population units per second. Coefficients are frozen over this interval.
    /// Coupled feedback and time variation require explicitly partitioned,
    /// independently refined steps.
    pub fn trial(
        &self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<(Self, KineticsStep), KineticsError> {
        let mut workspace = PointKineticsWorkspace::with_delayed_groups(self.model.groups.len());
        let mut next = self.clone();
        let step = self.trial_into(
            duration_s,
            reactivity,
            external_source_per_s,
            budget,
            &mut workspace,
            &mut next,
            checkpoint,
        )?;
        Ok((next, step))
    }

    /// Evaluate a candidate step into `out`, reusing `workspace` with zero warm
    /// heap allocations when `workspace` and `out` already have capacity for
    /// `self.model().groups().len()`. Any refusal or cancellation leaves `out`
    /// unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn trial_into(
        &self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        workspace: &mut PointKineticsWorkspace,
        out: &mut Self,
        checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<KineticsStep, KineticsError> {
        let step = self.evaluate_into(
            duration_s,
            reactivity,
            external_source_per_s,
            budget,
            workspace,
            checkpoint,
        )?;
        if !Arc::ptr_eq(&out.model, &self.model) {
            out.model = Arc::clone(&self.model);
        }
        out.neutron_population = workspace.advance.populations[0];
        out.precursor_populations.clear();
        out.precursor_populations
            .extend_from_slice(&workspace.advance.populations[1..]);
        Ok(step)
    }

    /// Atomically advance `self` in place using `workspace` with zero warm heap
    /// allocations. Any refusal or cancellation leaves `self` untouched.
    pub fn advance_with_workspace(
        &mut self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        workspace: &mut PointKineticsWorkspace,
        checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<KineticsStep, KineticsError> {
        let step = self.evaluate_into(
            duration_s,
            reactivity,
            external_source_per_s,
            budget,
            workspace,
            checkpoint,
        )?;
        self.neutron_population = workspace.advance.populations[0];
        self.precursor_populations
            .copy_from_slice(&workspace.advance.populations[1..]);
        Ok(step)
    }

    fn evaluate_into(
        &self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        workspace: &mut PointKineticsWorkspace,
        mut checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<KineticsStep, KineticsError> {
        checkpoint()?;
        budget.validate()?;
        if !nonnegative(duration_s)
            || !reactivity.is_finite()
            || reactivity >= 1.0
            || !nonnegative(external_source_per_s)
        {
            return Err(KineticsError::InvalidInput(
                "invalid duration, reactivity, or neutron source",
            ));
        }
        let group_count = self.model.groups.len();
        if group_count > budget.max_delayed_groups {
            return Err(KineticsError::Budget("delayed-neutron groups"));
        }
        let nodes = group_count
            .checked_add(1)
            .ok_or(KineticsError::Arithmetic)?;
        if nodes > MAX_DECAY_NODES {
            return Err(KineticsError::Budget("delayed-neutron groups"));
        }
        let initial_population = checked_sum(
            std::iter::once(self.neutron_population)
                .chain(self.precursor_populations.iter().copied()),
        )?;
        let external_neutrons = finite(external_source_per_s * duration_s)?;
        if duration_s > 0.0 && external_source_per_s > 0.0 && external_neutrons == 0.0 {
            return Err(KineticsError::Arithmetic);
        }
        if duration_s == 0.0 || (initial_population == 0.0 && external_neutrons == 0.0) {
            checkpoint()?;
            workspace.advance.populations.clear();
            workspace.advance.populations.push(self.neutron_population);
            workspace
                .advance
                .populations
                .extend_from_slice(&self.precursor_populations);
            return Ok(KineticsStep {
                duration_s,
                ..KineticsStep::default()
            });
        }
        if budget.max_taylor_terms == 0 {
            return Err(KineticsError::Budget("Taylor terms"));
        }

        // Map point kinetics onto A = (Y - I) diag(lambda) with R >= (beta - rho) / Lambda
        // chosen so every reaction yield stays strictly bounded in [0, 2] across all
        // rho < 1 without singular cancellation near prompt critical (rho == beta):
        // - rho <= 0, beta - rho > 0: R = (beta - rho)/Lambda, y_{0,0} = 0, y_{i,0} = beta_i/(beta - rho)
        // - rho == 0, beta == 0:      R = 0, no neutron outgoing edges
        // - 0 < rho < 2*beta:         R = beta/Lambda, y_{0,0} = rho/beta, y_{i,0} = beta_i/beta
        // - rho >= 2*beta (rho > 0):  R = (rho - beta)/Lambda, y_{0,0} = 2, y_{i,0} = beta_i/(rho - beta)
        let beta = self.model.delayed_fraction;
        let lambda_gen = self.model.generation_time_s;
        let (neutron_rate, denom_fraction, self_yield) = if reactivity <= 0.0 {
            let denom = finite(beta - reactivity)?;
            if denom == 0.0 {
                (0.0, 0.0, 0.0)
            } else {
                let rate = finite(denom / lambda_gen)?;
                if rate == 0.0 {
                    return Err(KineticsError::Arithmetic);
                }
                (rate, denom, 0.0)
            }
        } else if reactivity < 2.0 * beta {
            let rate = finite(beta / lambda_gen)?;
            let y00 = finite(reactivity / beta)?;
            if rate == 0.0 || y00 == 0.0 {
                return Err(KineticsError::Arithmetic);
            }
            (rate, beta, y00)
        } else {
            let denom = finite(reactivity - beta)?;
            let rate = finite(denom / lambda_gen)?;
            if denom == 0.0 || rate == 0.0 {
                return Err(KineticsError::Arithmetic);
            }
            (rate, denom, 2.0)
        };

        workspace.rates.clear();
        workspace.rates.push(neutron_rate);
        workspace.edges.clear();
        if self_yield > 0.0 {
            workspace.edges.push(ReactionEdge {
                parent: 0,
                daughter: 0,
                yield_per_removal: self_yield,
            });
        }
        for (index, group) in self.model.groups.iter().enumerate() {
            checkpoint()?;
            let node = index + 1;
            workspace.rates.push(group.decay_constant_s_inv);
            if group.delayed_fraction > 0.0 {
                let y_prec = finite(group.delayed_fraction / denom_fraction)?;
                if y_prec == 0.0 {
                    return Err(KineticsError::Arithmetic);
                }
                workspace.edges.push(ReactionEdge {
                    parent: 0,
                    daughter: node,
                    yield_per_removal: y_prec,
                });
            }
            workspace.edges.push(ReactionEdge {
                parent: node,
                daughter: 0,
                yield_per_removal: 1.0,
            });
        }

        workspace.initial.clear();
        workspace.initial.push(self.neutron_population);
        workspace
            .initial
            .extend_from_slice(&self.precursor_populations);

        let initial_norm = finite(initial_population + external_neutrons)?;
        let default_limits = DecayLimits::default();
        let min_rel = 16.0 * f64::EPSILON;
        let mut rel_tol = default_limits.relative_tolerance;
        if budget.population_tolerance > 0.0 && initial_norm > 0.0 {
            let target = (budget.population_tolerance / initial_norm) * 0.1;
            if target.is_finite() && target > 0.0 && target < rel_tol {
                rel_tol = target.max(min_rel);
            }
        }
        if budget.integral_tolerance_population_s > 0.0 && initial_norm > 0.0 && duration_s > 0.0 {
            let denom = initial_norm * duration_s;
            if denom.is_finite() && denom > 0.0 {
                let target = (budget.integral_tolerance_population_s / denom) * 0.1;
                if target.is_finite() && target > 0.0 && target < rel_tol {
                    rel_tol = target.max(min_rel);
                }
            }
        }
        let limits = DecayLimits {
            maximum_nodes: nodes,
            maximum_edges: workspace.edges.len().max(1),
            maximum_squarings: (budget.max_squarings as usize).min(MAX_REACTION_SQUARINGS),
            maximum_series_terms: budget.max_taylor_terms.min(MAX_REACTION_SERIES_TERMS),
            maximum_work: default_limits.maximum_work,
            relative_tolerance: rel_tol,
        };

        let mut cancel_error: Option<KineticsError> = None;
        let run_result: Result<(usize, usize), DecayError> = {
            let mut cancelled = || {
                if cancel_error.is_some() {
                    return true;
                }
                match checkpoint() {
                    Ok(()) => false,
                    Err(err) => {
                        cancel_error = Some(err);
                        true
                    }
                }
            };
            if external_neutrons == 0.0 {
                workspace
                    .homogeneous_plan
                    .reprepare_with_population_integrals_into(
                        &workspace.rates,
                        &workspace.edges,
                        duration_s,
                        limits,
                        &mut workspace.scratch,
                        &mut cancelled,
                    )
                    .and_then(|()| {
                        workspace.homogeneous_plan.apply_into(
                            &workspace.initial,
                            &mut workspace.advance,
                            &mut cancelled,
                        )
                    })
                    .and_then(|()| {
                        workspace.homogeneous_plan.integrate_populations_into(
                            &workspace.initial,
                            &mut workspace.integrals,
                            &mut cancelled,
                        )
                    })
                    .map(|()| {
                        (
                            workspace.homogeneous_plan.squarings(),
                            workspace.homogeneous_plan.series_terms(),
                        )
                    })
            } else {
                workspace.injected.clear();
                workspace.injected.push(external_neutrons);
                workspace.injected.resize(nodes, 0.0);
                workspace
                    .source_plan
                    .reprepare_with_population_integrals_into(
                        &workspace.rates,
                        &workspace.edges,
                        duration_s,
                        limits,
                        &mut workspace.scratch,
                        &mut cancelled,
                    )
                    .and_then(|()| {
                        workspace.source_plan.apply_into(
                            &workspace.initial,
                            &workspace.injected,
                            &mut workspace.advance,
                            &mut cancelled,
                        )
                    })
                    .and_then(|()| {
                        workspace.source_plan.integrate_populations_into(
                            &workspace.initial,
                            &workspace.injected,
                            &mut workspace.integrals,
                            &mut cancelled,
                        )
                    })
                    .map(|()| {
                        let homo = workspace.source_plan.homogeneous_plan();
                        (homo.squarings(), homo.series_terms())
                    })
            }
        };
        let (squarings_usize, series_terms) =
            run_result.map_err(|err| map_decay_error(err, &mut cancel_error))?;

        if let Some(err) = cancel_error {
            return Err(err);
        }
        if workspace.advance.populations.len() != nodes
            || workspace.integrals.len() != nodes
            || !workspace
                .advance
                .populations
                .iter()
                .copied()
                .all(nonnegative)
        {
            return Err(KineticsError::Arithmetic);
        }
        let final_population = checked_sum(workspace.advance.populations.iter().copied())?;
        let integral = finite(workspace.integrals[0])?;
        if !nonnegative(integral) {
            return Err(KineticsError::Arithmetic);
        }
        let reactivity_production = finite((reactivity / lambda_gen) * integral)?;
        let balance_residual = checked_sum(
            std::iter::once(workspace.advance.populations[0] - self.neutron_population)
                .chain(
                    workspace.advance.populations[1..]
                        .iter()
                        .zip(&self.precursor_populations)
                        .map(|(&end, &start)| end - start),
                )
                .chain([-reactivity_production, -external_neutrons]),
        )?;
        let node_residual_l1 = checked_sum(
            workspace
                .advance
                .balance_residuals
                .iter()
                .map(|value| value.abs()),
        )?;
        let population_scale = initial_norm.max(final_population);
        let population_error = finite(
            node_residual_l1
                + balance_residual.abs()
                + limits.relative_tolerance * population_scale
                + f64::MIN_POSITIVE * (nodes * nodes) as f64,
        )?;
        let integral_error =
            finite(population_error * duration_s + f64::EPSILON * integral + f64::MIN_POSITIVE)?;
        if population_error > budget.population_tolerance
            || balance_residual.abs() > budget.population_tolerance
        {
            return Err(KineticsError::Budget("population accuracy"));
        }
        if integral_error > budget.integral_tolerance_population_s {
            return Err(KineticsError::Budget("integrated population accuracy"));
        }
        let squarings = u32::try_from(squarings_usize).map_err(|_| KineticsError::Arithmetic)?;
        checkpoint()?;
        Ok(KineticsStep {
            duration_s,
            integrated_population_s: integral,
            external_neutrons,
            population_balance_residual: balance_residual,
            population_error_estimate: population_error,
            integral_error_estimate_population_s: integral_error,
            taylor_terms: series_terms,
            squarings,
        })
    }

    /// Legacy dense shifted Taylor exponential path, retained intact as the
    /// regression reference for [`Self::trial`].
    pub fn trial_taylor_reference(
        &self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        mut checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<(Self, KineticsStep), KineticsError> {
        checkpoint()?;
        budget.validate()?;
        if !nonnegative(duration_s)
            || !reactivity.is_finite()
            || reactivity >= 1.0
            || !nonnegative(external_source_per_s)
        {
            return Err(KineticsError::InvalidInput(
                "invalid duration, reactivity, or neutron source",
            ));
        }
        if self.model.groups.len() > budget.max_delayed_groups {
            return Err(KineticsError::Budget("delayed-neutron groups"));
        }
        let initial_population = checked_sum(
            std::iter::once(self.neutron_population)
                .chain(self.precursor_populations.iter().copied()),
        )?;
        let external_neutrons = finite(external_source_per_s * duration_s)?;
        if duration_s > 0.0 && external_source_per_s > 0.0 && external_neutrons == 0.0 {
            return Err(KineticsError::Arithmetic);
        }
        if duration_s == 0.0 || (initial_population == 0.0 && external_neutrons == 0.0) {
            checkpoint()?;
            return Ok((
                self.clone(),
                KineticsStep {
                    duration_s,
                    ..KineticsStep::default()
                },
            ));
        }
        if budget.max_taylor_terms == 0 {
            return Err(KineticsError::Budget("Taylor terms"));
        }

        // In normalized time u=t/dt the source coordinate is S*dt, and the
        // last coordinate is integral(n du). Thus neither source magnitude
        // nor the physical units of the requested integral inflate scaling.
        let dim = self
            .model
            .groups
            .len()
            .checked_add(3)
            .ok_or(KineticsError::Arithmetic)?;
        let source_index = dim - 2;
        let integral_index = dim - 1;
        let mut matrix = zero_matrix(dim)?;
        let prompt_rate =
            finite((reactivity - self.model.delayed_fraction) / self.model.generation_time_s)?;
        matrix[0] = finite(prompt_rate * duration_s)?;
        let mut shift = (-matrix[0]).max(0.0);
        for (index, group) in self.model.groups.iter().enumerate() {
            checkpoint()?;
            let row = index + 1;
            let decay = finite(group.decay_constant_s_inv * duration_s)?;
            let production =
                finite((group.delayed_fraction / self.model.generation_time_s) * duration_s)?;
            matrix[row] = decay;
            matrix[row * dim] = production;
            matrix[row * dim + row] = -decay;
            shift = shift.max(decay);
        }
        matrix[source_index] = 1.0;
        matrix[integral_index * dim] = 1.0;
        let physical_norm = matrix_one_norm(&matrix, dim)?;
        for index in 0..dim {
            matrix[index * dim + index] = finite(matrix[index * dim + index] + shift)?;
        }
        let shifted_norm = matrix_one_norm(&matrix, dim)?;
        let mut scaled_norm = shifted_norm;
        let mut scale = 1.0;
        let mut squarings = 0;
        while scaled_norm > 0.5 {
            checkpoint()?;
            if squarings >= budget.max_squarings {
                return Err(KineticsError::Budget("matrix squarings"));
            }
            scaled_norm *= 0.5;
            scale *= 0.5;
            squarings += 1;
        }
        if scale == 0.0 {
            return Err(KineticsError::Arithmetic);
        }
        for entry in &mut matrix {
            *entry *= scale;
        }
        let shifted_scale = finite(shift * scale)?;
        let unshift = (-shifted_scale).exp();

        // The Taylor matrix is nonnegative. After term k, successive norm
        // ratios are at most ||B||/(k+1), giving a geometric series-tail bound.
        let mut term = identity_matrix(dim)?;
        let mut exponential = term.clone();
        let mut tail = f64::INFINITY;
        let mut term_roundoff = 0.0;
        let mut sum_roundoff = 0.0;
        let mut terms = 0;
        for order in 1..=budget.max_taylor_terms {
            checkpoint()?;
            let previous_norm = matrix_one_norm(&term, dim)?;
            term = matrix_product(&term, &matrix, dim, &mut checkpoint)?;
            let reciprocal = 1.0 / order as f64;
            for entry in &mut term {
                *entry *= reciprocal;
            }
            let term_norm = matrix_one_norm(&term, dim)?;
            term_roundoff = finite(
                term_roundoff * scaled_norm * reciprocal
                    + gamma(2 * dim + 2) * previous_norm * scaled_norm * reciprocal,
            )?;
            for (value, addition) in exponential.iter_mut().zip(&term) {
                *value = finite(*value + addition)?;
            }
            let exponential_norm = matrix_one_norm(&exponential, dim)?;
            sum_roundoff = finite(sum_roundoff + term_roundoff + f64::EPSILON * exponential_norm)?;
            let ratio = scaled_norm / (order as f64 + 1.0);
            tail = finite(term_norm * ratio / (1.0 - ratio))?;
            terms = order;
            if tail <= f64::EPSILON * exponential_norm * 0.125 {
                break;
            }
        }
        // Include coefficient formation, summation and exp/scale roundoff as
        // an estimate. libm is not interval-enclosed, so this is not a proof.
        let mut matrix_error = finite(
            (tail + sum_roundoff) * unshift
                + 8.0 * f64::EPSILON * (physical_norm + shifted_norm) * scale,
        )?;
        for entry in &mut exponential {
            *entry = finite(*entry * unshift)?;
        }
        matrix_error =
            finite(matrix_error + 2.0 * f64::EPSILON * matrix_one_norm(&exponential, dim)?)?;
        for _ in 0..squarings {
            checkpoint()?;
            let norm = matrix_one_norm(&exponential, dim)?;
            let squared = matrix_product(&exponential, &exponential, dim, &mut checkpoint)?;
            matrix_error =
                finite(matrix_error * (2.0 * norm + matrix_error) + gamma(2 * dim) * norm * norm)?;
            exponential = squared;
        }

        let mut initial = Vec::with_capacity(dim);
        initial.push(self.neutron_population);
        initial.extend_from_slice(&self.precursor_populations);
        initial.push(external_neutrons);
        initial.push(0.0);
        let initial_norm = finite(initial_population + external_neutrons)?;
        let operator_norm = matrix_one_norm(&exponential, dim)?;
        let mut final_values = vec![0.0; dim];
        for row in 0..dim {
            checkpoint()?;
            final_values[row] = checked_sum(
                (0..dim).map(|column| exponential[row * dim + column] * initial[column]),
            )?;
        }
        let integral = finite(final_values[integral_index] * duration_s)?;
        let population_error = finite(
            matrix_error * initial_norm
                + gamma(2 * dim) * operator_norm * initial_norm
                + f64::EPSILON * external_neutrons * operator_norm
                + f64::MIN_POSITIVE * (dim * dim) as f64,
        )?;
        let integral_error = finite(population_error * duration_s + f64::EPSILON * integral)?;
        let reactivity_production = finite((reactivity / self.model.generation_time_s) * integral)?;
        let balance_residual = checked_sum(
            std::iter::once(final_values[0] - self.neutron_population)
                .chain(
                    final_values[1..source_index]
                        .iter()
                        .zip(&self.precursor_populations)
                        .map(|(&end, &start)| end - start),
                )
                .chain([-reactivity_production, -external_neutrons]),
        )?;
        if population_error > budget.population_tolerance
            || balance_residual.abs() > budget.population_tolerance
        {
            return Err(KineticsError::Budget("population accuracy"));
        }
        if integral_error > budget.integral_tolerance_population_s {
            return Err(KineticsError::Budget("integrated population accuracy"));
        }
        let next = Self::new(
            Arc::clone(&self.model),
            final_values[0],
            final_values[1..source_index].to_vec(),
        )?;
        checkpoint()?;
        Ok((
            next,
            KineticsStep {
                duration_s,
                integrated_population_s: integral,
                external_neutrons,
                population_balance_residual: balance_residual,
                population_error_estimate: population_error,
                integral_error_estimate_population_s: integral_error,
                taylor_terms: terms,
                squarings,
            },
        ))
    }

    /// Publish only a fully accepted candidate; any refusal leaves self intact.
    pub fn advance(
        &mut self,
        duration_s: f64,
        reactivity: f64,
        external_source_per_s: f64,
        budget: KineticsBudget,
        checkpoint: impl FnMut() -> Result<(), KineticsError>,
    ) -> Result<KineticsStep, KineticsError> {
        let (next, report) = self.trial(
            duration_s,
            reactivity,
            external_source_per_s,
            budget,
            checkpoint,
        )?;
        *self = next;
        Ok(report)
    }
}

/// Integrated source response and numerical work of an accepted interval.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KineticsStep {
    /// Accepted interval duration [s].
    pub duration_s: f64,
    /// Integral of neutron amplitude, in population units times seconds.
    pub integrated_population_s: f64,
    /// Authored external source integrated over the interval, S*dt.
    pub external_neutrons: f64,
    /// delta(n + sum C_i) - rho/Lambda * integral(n dt) - S*dt.
    pub population_balance_residual: f64,
    /// Absolute population-vector L1 numerical error estimate, not a certificate.
    pub population_error_estimate: f64,
    /// Absolute numerical error estimate of the integral, in population*s.
    pub integral_error_estimate_population_s: f64,
    /// Terms used in the small scaled exponential, excluding the identity.
    pub taylor_terms: usize,
    /// Matrix squarings, bounded independently of the Taylor terms.
    pub squarings: u32,
}

/// Explicit temperature-feedback fit; coefficients carry no automatic isotope
/// or reactor authority. Logarithmic fits can represent a supplied Doppler
/// model, while linear fits represent a locally calibrated derivative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemperatureFeedbackLaw {
    /// rho(T)-rho(Tref) = coefficient * (T-Tref).
    Linear { coefficient_per_kelvin: f64 },
    /// rho(T)-rho(Tref) = coefficient * ln(T/Tref).
    Logarithmic { coefficient: f64 },
}

/// One identified feedback law with an admitted absolute-temperature domain.
#[derive(Clone, Debug, PartialEq)]
pub struct TemperatureFeedback {
    data_id: String,
    reference_temperature_k: f64,
    minimum_temperature_k: f64,
    maximum_temperature_k: f64,
    law: TemperatureFeedbackLaw,
}

impl TemperatureFeedback {
    /// Admit a fit and its domain. The reference temperature must be in-domain.
    pub fn new(
        data_id: String,
        reference_temperature_k: f64,
        minimum_temperature_k: f64,
        maximum_temperature_k: f64,
        law: TemperatureFeedbackLaw,
    ) -> Result<Self, KineticsError> {
        let coefficient = match law {
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin,
            } => coefficient_per_kelvin,
            TemperatureFeedbackLaw::Logarithmic { coefficient } => coefficient,
        };
        if data_id.trim().is_empty()
            || !coefficient.is_finite()
            || !positive(minimum_temperature_k)
            || !positive(maximum_temperature_k)
            || !reference_temperature_k.is_finite()
            || reference_temperature_k < minimum_temperature_k
            || reference_temperature_k > maximum_temperature_k
        {
            return Err(KineticsError::InvalidInput(
                "invalid temperature-feedback fit or domain",
            ));
        }
        Ok(Self {
            data_id,
            reference_temperature_k,
            minimum_temperature_k,
            maximum_temperature_k,
            law,
        })
    }

    /// Caller-provided identity of this feedback fit.
    #[must_use]
    pub fn data_id(&self) -> &str {
        &self.data_id
    }

    #[cfg(feature = "component")]
    pub(crate) fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.reference_temperature_k.to_bits());
        words.push(self.minimum_temperature_k.to_bits());
        words.push(self.maximum_temperature_k.to_bits());
        match self.law {
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin,
            } => {
                words.push(1);
                words.push(coefficient_per_kelvin.to_bits());
            }
            TemperatureFeedbackLaw::Logarithmic { coefficient } => {
                words.push(2);
                words.push(coefficient.to_bits());
            }
        }
    }

    /// Evaluate only within the admitted domain. Add the returned shift to
    /// independently authored control/reference reactivity before `trial`.
    /// This evaluator does not itself close a thermal feedback iteration.
    pub fn reactivity_shift(&self, temperature_k: f64) -> Result<f64, KineticsError> {
        if !temperature_k.is_finite()
            || temperature_k < self.minimum_temperature_k
            || temperature_k > self.maximum_temperature_k
        {
            return Err(KineticsError::InvalidInput(
                "temperature is outside feedback-fit domain",
            ));
        }
        match self.law {
            TemperatureFeedbackLaw::Linear {
                coefficient_per_kelvin,
            } => finite(coefficient_per_kelvin * (temperature_k - self.reference_temperature_k)),
            TemperatureFeedbackLaw::Logarithmic { coefficient } => {
                let relative =
                    (temperature_k - self.reference_temperature_k) / self.reference_temperature_k;
                let logarithm = if relative.is_finite() && relative > -1.0 {
                    relative.ln_1p()
                } else {
                    temperature_k.ln() - self.reference_temperature_k.ln()
                };
                finite(coefficient * logarithm)
            }
        }
    }
}

/// Explicit linear worth of one tracked nuclide in the declared neutron region.
///
/// The shift is `coefficient_per_nucleus * (N - reference_nuclei)`. The caller
/// must calibrate this fit for the same region, geometry and population
/// normalization as its neutron model. A microscopic absorption cross section
/// is not a reactivity coefficient; no spatial importance or criticality is
/// inferred here. The finite inventory domain is checked at each evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositionFeedback {
    data_id: String,
    nuclide: crate::irradiation::NuclideId,
    reference_nuclei: f64,
    minimum_nuclei: f64,
    maximum_nuclei: f64,
    coefficient_per_nucleus: f64,
}

impl CompositionFeedback {
    /// Admit the identity, inventory normalization, worth and applicability.
    pub fn new(
        data_id: String,
        nuclide: crate::irradiation::NuclideId,
        reference_nuclei: f64,
        minimum_nuclei: f64,
        maximum_nuclei: f64,
        coefficient_per_nucleus: f64,
    ) -> Result<Self, KineticsError> {
        if data_id.trim().is_empty()
            || !nonnegative(reference_nuclei)
            || !nonnegative(minimum_nuclei)
            || !nonnegative(maximum_nuclei)
            || reference_nuclei < minimum_nuclei
            || reference_nuclei > maximum_nuclei
            || !coefficient_per_nucleus.is_finite()
        {
            return Err(KineticsError::InvalidInput(
                "invalid composition-feedback fit or domain",
            ));
        }
        let fit = Self {
            data_id,
            nuclide,
            reference_nuclei,
            minimum_nuclei,
            maximum_nuclei,
            coefficient_per_nucleus,
        };
        fit.reactivity_shift(minimum_nuclei)?;
        fit.reactivity_shift(maximum_nuclei)?;
        Ok(fit)
    }

    /// Caller-supplied identity and version of this calibrated worth fit.
    #[must_use]
    pub fn data_id(&self) -> &str {
        &self.data_id
    }

    /// Physical identity used to find the inventory, independent of node order.
    #[must_use]
    pub fn nuclide(&self) -> crate::irradiation::NuclideId {
        self.nuclide
    }

    /// Evaluate at an absolute number of nuclei, not a number density.
    pub fn reactivity_shift(&self, nuclei: f64) -> Result<f64, KineticsError> {
        if !nuclei.is_finite() || nuclei < self.minimum_nuclei || nuclei > self.maximum_nuclei {
            return Err(KineticsError::InvalidInput(
                "inventory is outside composition-feedback domain",
            ));
        }
        finite(self.coefficient_per_nucleus * (nuclei - self.reference_nuclei))
    }
}

/// Refusal without publication of a neutron history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KineticsError {
    /// Invalid model, state, feedback, interval or accuracy input.
    InvalidInput(&'static str),
    /// Caller-supplied work or numerical accuracy limit exceeded.
    Budget(&'static str),
    /// Required arithmetic or storage cannot be represented.
    Arithmetic,
    /// Caller checkpoint requested cancellation.
    Cancelled,
}

impl core::fmt::Display for KineticsError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(detail) => write!(formatter, "invalid kinetics input: {detail}"),
            Self::Budget(detail) => write!(formatter, "kinetics budget exceeded: {detail}"),
            Self::Arithmetic => {
                formatter.write_str("kinetics arithmetic or storage is not representable")
            }
            Self::Cancelled => formatter.write_str("kinetics advance cancelled"),
        }
    }
}
impl std::error::Error for KineticsError {}

fn map_decay_error(err: DecayError, cancel_error: &mut Option<KineticsError>) -> KineticsError {
    if let Some(saved) = cancel_error.take() {
        return saved;
    }
    match err {
        DecayError::Cancelled => KineticsError::Cancelled,
        DecayError::Budget {
            quantity: "reaction squarings",
            ..
        } => KineticsError::Budget("matrix squarings"),
        DecayError::Budget {
            quantity: "reaction nodes",
            ..
        } => KineticsError::Budget("delayed-neutron groups"),
        DecayError::Budget { quantity, .. } => KineticsError::Budget(quantity),
        DecayError::SeriesNotConverged { .. } => KineticsError::Budget("Taylor terms"),
        DecayError::Balance { .. } => KineticsError::Budget("population accuracy"),
        DecayError::Unrepresentable(_) => KineticsError::Arithmetic,
        DecayError::Invalid(detail) => KineticsError::InvalidInput(detail),
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
fn finite(value: f64) -> Result<f64, KineticsError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(KineticsError::Arithmetic)
    }
}

fn checked_sum(values: impl IntoIterator<Item = f64>) -> Result<f64, KineticsError> {
    let (mut total, mut correction) = (0.0_f64, 0.0_f64);
    for value in values {
        let next = finite(total + value)?;
        correction += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    finite(total + correction)
}

fn zero_matrix(dim: usize) -> Result<Vec<f64>, KineticsError> {
    let count = dim.checked_mul(dim).ok_or(KineticsError::Arithmetic)?;
    let mut matrix = Vec::new();
    matrix
        .try_reserve_exact(count)
        .map_err(|_| KineticsError::Budget("matrix memory"))?;
    matrix.resize(count, 0.0);
    Ok(matrix)
}

fn identity_matrix(dim: usize) -> Result<Vec<f64>, KineticsError> {
    let mut matrix = zero_matrix(dim)?;
    for index in 0..dim {
        matrix[index * dim + index] = 1.0;
    }
    Ok(matrix)
}

fn matrix_one_norm(matrix: &[f64], dim: usize) -> Result<f64, KineticsError> {
    let mut norm = 0.0_f64;
    for column in 0..dim {
        norm = norm.max(checked_sum(
            (0..dim).map(|row| matrix[row * dim + column].abs()),
        )?);
    }
    Ok(norm)
}

fn matrix_product(
    left: &[f64],
    right: &[f64],
    dim: usize,
    checkpoint: &mut impl FnMut() -> Result<(), KineticsError>,
) -> Result<Vec<f64>, KineticsError> {
    let mut product = zero_matrix(dim)?;
    for row in 0..dim {
        checkpoint()?;
        // All entries are nonnegative: no cancellation, pivoting or post-hoc
        // clipping can turn a negative population into an accepted candidate.
        for inner in 0..dim {
            let value = left[row * dim + inner];
            if value == 0.0 {
                continue;
            }
            for column in 0..dim {
                product[row * dim + column] += value * right[inner * dim + column];
            }
        }
        if !product[row * dim..(row + 1) * dim]
            .iter()
            .copied()
            .all(nonnegative)
        {
            return Err(KineticsError::Arithmetic);
        }
    }
    Ok(product)
}

fn gamma(operations: usize) -> f64 {
    let scaled = operations as f64 * f64::EPSILON;
    scaled / (1.0 - scaled)
}

#[cfg(test)]
mod tests;
