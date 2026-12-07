//! Constant production through the original positive reaction/count owner.
//!
//! For an interval of length t, Fbar = integral(P)/t and Gbar = integral(C)/t
//! map uniformly injected totals J into surviving populations and removals.
//! Thus N1=P*N0+Fbar*J and removals=C*N0+Gbar*J retain actual production ages,
//! repeated visits in cycles, finite sinks and declared product multiplicity.
//! These maps need not have coefficients below one or conserve population.
//!
//! Source terms reuse the same nonnegative shifted powers and semigroup
//! composition as `ReactionPlan`; no inverse generator, quadrature or added
//! numerical nuclides are used. Noncyclic scalar source diagonals are restored
//! at every scale. Source rates are not part of preparation, which is reusable
//! across independent initial inventories and nonnegative injection vectors.
//! A continuing source has fresh material even after old inventories exhaust:
//! unrepresented source coefficients receive no vanished-tail exemption.
//! Optional residence maps also integrate the populations under that source:
//! integral(N) = J*N0 + (K/t)*injected, where J=integral(P) and
//! K=integral((t-s)*P(s)). Zero-removal receivers retain their actual residence;
//! the second integral is evaluated directly rather than dividing event counts.

use super::{
    DecayError, DecayLimits, ReactionAdvance, ReactionEdge, ReactionPlan, ReactionScratch, Sum,
    charge, det, poll, positive_or_zero, reset_vec, scale_population_integral_into,
};

/// Reusable unchanged-rate reaction history with uniform external production.
#[derive(Clone, Debug)]
pub struct ReactionSourcePlan {
    homogeneous: ReactionPlan,
    source_population: Vec<f64>,
    source_removals: Vec<f64>,
    source_population_integral: Vec<f64>,
    has_source_population_integral: bool,
}

impl ReactionSourcePlan {
    /// Construct an empty, unprepared plan whose heap capacities can be
    /// populated and reused via [`Self::reprepare_into`] or
    /// [`Self::reprepare_with_population_integrals_into`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            homogeneous: ReactionPlan::empty(),
            source_population: Vec::new(),
            source_removals: Vec::new(),
            source_population_integral: Vec::new(),
            has_source_population_integral: false,
        }
    }

    /// Pre-allocate an empty plan sized for `nodes` reaction states so warm
    /// re-preparations require zero heap allocations.
    #[must_use]
    pub fn with_capacity(nodes: usize) -> Self {
        let nn = nodes.saturating_mul(nodes);
        Self {
            homogeneous: ReactionPlan::with_capacity(nodes),
            source_population: Vec::with_capacity(nn),
            source_removals: Vec::with_capacity(nn),
            source_population_integral: Vec::with_capacity(nn),
            has_source_population_integral: false,
        }
    }

    /// Prepare both responses under the original node/edge/work limits. Callers
    /// supply representable integrated injection counts per application, so no
    /// source vector or fabricated source species becomes part of this map.
    pub fn prepare(
        rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DecayError> {
        let mut plan = Self::empty();
        let mut scratch = ReactionScratch::default();
        plan.reprepare_into(
            rates_per_s,
            edges,
            duration_s,
            limits,
            &mut scratch,
            cancelled,
        )?;
        Ok(plan)
    }

    /// Re-prepare in place reusing the heap capacities of `self` and `scratch`.
    /// Performs zero warm heap allocations when capacities already accommodate
    /// `rates_per_s.len()`. Invalid input pre-checks leave `self` unchanged; a
    /// mid-preparation failure clears `node_count()` to zero while retaining
    /// buffer capacity.
    pub fn reprepare_into(
        &mut self,
        rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        scratch: &mut ReactionScratch,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        self.homogeneous.reprepare_impl(
            rates_per_s,
            edges,
            duration_s,
            limits,
            true,
            false,
            scratch,
            cancelled,
        )?;
        self.source_population.clear();
        self.source_population
            .extend_from_slice(&scratch.source_maps.population);
        self.source_removals.clear();
        self.source_removals
            .extend_from_slice(&scratch.source_maps.removals);
        self.has_source_population_integral = false;
        Ok(())
    }

    /// Also retain population-time maps for initial and uniformly injected
    /// constituents, including stable receiving nodes. This opt-in prepares one
    /// extra positive series block and semigroup product under the same limits;
    /// ordinary source callers retain their original work and storage costs.
    /// Preparation is independent of the initial inventory and injection totals.
    pub fn prepare_with_population_integrals(
        rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DecayError> {
        let mut plan = Self::empty();
        let mut scratch = ReactionScratch::default();
        plan.reprepare_with_population_integrals_into(
            rates_per_s,
            edges,
            duration_s,
            limits,
            &mut scratch,
            cancelled,
        )?;
        Ok(plan)
    }

    /// In-place equivalent of [`Self::prepare_with_population_integrals`],
    /// reusing the capacities of `self` and `scratch` with zero warm heap
    /// allocations.
    pub fn reprepare_with_population_integrals_into(
        &mut self,
        rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        scratch: &mut ReactionScratch,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        self.homogeneous.reprepare_impl(
            rates_per_s,
            edges,
            duration_s,
            limits,
            true,
            true,
            scratch,
            &mut cancelled,
        )?;
        let n = self.homogeneous.nodes;
        // One retained copy plus two dimensional scalings and independent
        // removal/residence identities. Charge before populating the buffers.
        let step = (|| -> Result<(), DecayError> {
            charge(&mut self.homogeneous.work, 13 * n * n, limits.maximum_work)?;
            scale_population_integral_into(
                n,
                self.homogeneous.duration_s,
                &self.homogeneous.rates,
                &self.homogeneous.reachable,
                self.homogeneous.tolerance,
                &scratch.source_maps.population,
                &mut self.homogeneous.population_integral,
                &self.homogeneous.integrated,
                &mut cancelled,
            )?;
            scale_population_integral_into(
                n,
                self.homogeneous.duration_s,
                &self.homogeneous.rates,
                &self.homogeneous.reachable,
                self.homogeneous.tolerance,
                &scratch.source_maps.residence_population,
                &mut self.source_population_integral,
                &scratch.source_maps.removals,
                &mut cancelled,
            )?;
            poll(&mut cancelled)?;
            Ok(())
        })();
        if let Err(err) = step {
            self.homogeneous.invalidate();
            self.has_source_population_integral = false;
            return Err(err);
        }
        self.homogeneous.has_population_integral = true;
        self.source_population.clear();
        self.source_population
            .extend_from_slice(&scratch.source_maps.population);
        self.source_removals.clear();
        self.source_removals
            .extend_from_slice(&scratch.source_maps.removals);
        self.has_source_population_integral = true;
        Ok(())
    }

    /// Original population/removal maps, including the full preparation work.
    #[must_use]
    pub fn homogeneous_plan(&self) -> &ReactionPlan {
        &self.homogeneous
    }

    /// Row-major Fbar: endpoint populations per uniformly injected constituent.
    #[must_use]
    pub fn source_population_matrix(&self) -> &[f64] {
        &self.source_population
    }

    /// Row-major Gbar: integrated removals per uniformly injected constituent.
    #[must_use]
    pub fn source_removal_matrix(&self) -> &[f64] {
        &self.source_removals
    }

    /// Optional row-major J [s]: integrated population per initial constituent.
    #[must_use]
    pub fn population_integral_matrix(&self) -> Option<&[f64]> {
        self.homogeneous.population_integral_matrix()
    }

    /// Optional row-major K/t [s]: integrated population per constituent
    /// injected uniformly over the interval. At zero duration this map is zero.
    #[must_use]
    pub fn source_population_integral_matrix(&self) -> Option<&[f64]> {
        self.has_source_population_integral
            .then_some(self.source_population_integral.as_slice())
    }

    /// Return each node's population-time integral for the same constant source
    /// used by `apply`. `injected` contains totals, not rates; zero duration
    /// requires zero injection. This operation leaves both inputs unchanged.
    pub fn integrate_populations(
        &self,
        populations: &[f64],
        injected: &[f64],
    ) -> Result<Vec<f64>, DecayError> {
        self.integrate_populations_with_cancel(populations, injected, || false)
    }

    /// Checked source-aged residence with a checkpoint at each bounded row.
    /// Initial and supplied contributions are accumulated separately without
    /// subtracting endpoints or inheriting an exhausted-inventory exemption.
    pub fn integrate_populations_with_cancel(
        &self,
        populations: &[f64],
        injected: &[f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<f64>, DecayError> {
        let mut answer = Vec::with_capacity(self.homogeneous.nodes);
        self.integrate_populations_into(populations, injected, &mut answer, cancelled)?;
        Ok(answer)
    }

    /// In-place equivalent of [`Self::integrate_populations_with_cancel`],
    /// reusing `out`'s allocation.
    pub fn integrate_populations_into(
        &self,
        populations: &[f64],
        injected: &[f64],
        out: &mut Vec<f64>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        poll(&mut cancelled)?;
        let plan = &self.homogeneous;
        let n = plan.nodes;
        if n == 0 {
            return Err(DecayError::Invalid("reaction plan is not prepared"));
        }
        let initial_integral = plan
            .population_integral_matrix()
            .ok_or(DecayError::Invalid(
                "population integral maps were not prepared",
            ))?;
        let source_integral =
            self.source_population_integral_matrix()
                .ok_or(DecayError::Invalid(
                    "source population integral maps were not prepared",
                ))?;
        if populations.len() != n
            || injected.len() != n
            || !populations
                .iter()
                .chain(injected)
                .copied()
                .all(positive_or_zero)
        {
            return Err(DecayError::Invalid(
                "one finite nonnegative initial population and injection per reaction node required",
            ));
        }
        if plan.duration_s == 0.0 && injected.iter().any(|&value| value > 0.0) {
            return Err(DecayError::Invalid(
                "zero duration cannot contain uniform reaction injection",
            ));
        }
        out.clear();
        for i in 0..n {
            poll(&mut cancelled)?;
            let mut residence = Sum::default();
            plan.add_population_integral(&mut residence, initial_integral, i, populations)?;
            plan.add_population_integral(&mut residence, source_integral, i, injected)?;
            let value = residence.total();
            if !positive_or_zero(value) {
                return Err(DecayError::Unrepresentable("integrated source population"));
            }
            out.push(value);
        }
        poll(&mut cancelled)?;
        Ok(())
    }

    /// Apply to initial populations and totals injected uniformly over the
    /// interval. Zero duration requires zero injection; an instantaneous dose
    /// belongs in the initial inventory rather than this constant source.
    pub fn apply(
        &self,
        populations: &[f64],
        injected: &[f64],
    ) -> Result<ReactionAdvance, DecayError> {
        self.apply_with_cancel(populations, injected, || false)
    }

    /// Evaluate an independent candidate with bounded row checkpoints and
    /// original-order, source-aware reaction balances. Inputs are unchanged.
    pub fn apply_with_cancel(
        &self,
        populations: &[f64],
        injected: &[f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<ReactionAdvance, DecayError> {
        let mut answer = ReactionAdvance::default();
        self.apply_into(populations, injected, &mut answer, cancelled)?;
        Ok(answer)
    }

    /// In-place equivalent of [`Self::apply_with_cancel`], reusing the vector
    /// capacities inside `out` for zero warm heap allocations.
    pub fn apply_into(
        &self,
        populations: &[f64],
        injected: &[f64],
        out: &mut ReactionAdvance,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        poll(&mut cancelled)?;
        let plan = &self.homogeneous;
        let n = plan.nodes;
        if n == 0 {
            return Err(DecayError::Invalid("reaction plan is not prepared"));
        }
        if populations.len() != n
            || injected.len() != n
            || !populations
                .iter()
                .chain(injected)
                .copied()
                .all(positive_or_zero)
        {
            return Err(DecayError::Invalid(
                "one finite nonnegative initial population and injection per reaction node required",
            ));
        }
        if injected.iter().all(|&value| value == 0.0) {
            return plan.apply_into(populations, out, cancelled);
        }
        if plan.duration_s == 0.0 {
            return Err(DecayError::Invalid(
                "zero duration cannot contain uniform reaction injection",
            ));
        }
        plan.apply_into(populations, out, &mut cancelled)?;
        for i in 0..n {
            poll(&mut cancelled)?;
            let mut population = Sum::default();
            let mut removals = Sum::default();
            population.add(out.populations[i]);
            removals.add(out.removals[i]);
            for (j, &injection) in injected.iter().enumerate() {
                let at = i * n + j;
                if injection > 1.0 && plan.reachable[at] {
                    let p = self.source_population[at];
                    let c = self.source_removals[at];
                    if p == 0.0
                        || p.is_subnormal()
                        || c.is_subnormal()
                        || (c == 0.0 && plan.rates[i] > 0.0)
                    {
                        return Err(DecayError::Unrepresentable(
                            "injection may amplify an unrepresented reaction source coefficient",
                        ));
                    }
                }
                population.product(self.source_population[at], injection);
                removals.product(self.source_removals[at], injection);
            }
            out.populations[i] = population.total();
            out.removals[i] = removals.total();
        }
        // Keep initial and supplied counts separate: adding a tiny feed to a
        // large initial inventory first can erase its entire balance debit.
        out.population_balance_residual = plan.check_balance_into(
            populations,
            Some(injected),
            &out.populations,
            &out.removals,
            n,
            &mut out.balance_residuals,
        )?;
        poll(&mut cancelled)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct SourceTerms {
    nodes: usize,
    population_term: Vec<f64>,
    removal_term: Vec<f64>,
    population_sum: Vec<Sum>,
    removal_sum: Vec<Sum>,
    has_residence: bool,
    // Normalized second integral K/t^2. A separate positive block is necessary
    // because a zero-rate receiver has residence but no corresponding removals.
    residence_term: Vec<f64>,
    residence_sum: Vec<Sum>,
}

impl SourceTerms {
    pub(super) fn with_capacity(nodes: usize) -> Self {
        let nn = nodes.saturating_mul(nodes);
        Self {
            nodes: 0,
            population_term: Vec::with_capacity(nn),
            removal_term: Vec::with_capacity(nn),
            population_sum: Vec::with_capacity(nn),
            removal_sum: Vec::with_capacity(nn),
            has_residence: false,
            residence_term: Vec::with_capacity(nn),
            residence_sum: Vec::with_capacity(nn),
        }
    }

    pub(super) fn reset(&mut self, nodes: usize, with_residence: bool) {
        let nn = nodes * nodes;
        self.nodes = nodes;
        reset_vec(&mut self.population_term, nn, 0.0);
        reset_vec(&mut self.removal_term, nn, 0.0);
        reset_vec(&mut self.population_sum, nn, Sum::default());
        reset_vec(&mut self.removal_sum, nn, Sum::default());
        self.has_residence = with_residence;
        if with_residence {
            reset_vec(&mut self.residence_term, nn, 0.0);
            reset_vec(&mut self.residence_sum, nn, Sum::default());
        } else {
            self.residence_term.clear();
            self.residence_sum.clear();
        }
    }

    // Right-multiplication of the shifted block powers needs no new GEMM:
    // Z_k=(mu*Z_{k-1}+Pterm_{k-1})/k, W_k=(mu*W_{k-1}+Cterm_{k-1})/k.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self,
        pterm: &[f64],
        cterm: &[f64],
        mu: f64,
        k: usize,
        work: &mut u64,
        maximum_work: u64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        for i in 0..self.nodes {
            poll(cancelled)?;
            charge(
                work,
                (16 + 8 * usize::from(self.has_residence)) * self.nodes,
                maximum_work,
            )?;
            for j in 0..self.nodes {
                let at = i * self.nodes + j;
                if self.has_residence {
                    // Use the preceding source-population term before it is
                    // advanced: H_k=(mu*H_{k-1}+Fterm_{k-1})/k.
                    let mut h = Sum::default();
                    h.product(mu, self.residence_term[at]);
                    h.add(self.population_term[at]);
                    self.residence_term[at] = h.total() / k as f64;
                    self.residence_sum[at].add(self.residence_term[at]);
                }
                let mut p = Sum::default();
                p.product(mu, self.population_term[at]);
                p.add(pterm[at]);
                self.population_term[at] = p.total() / k as f64;
                let mut c = Sum::default();
                c.product(mu, self.removal_term[at]);
                c.add(cterm[at]);
                self.removal_term[at] = c.total() / k as f64;
                self.population_sum[at].add(self.population_term[at]);
                self.removal_sum[at].add(self.removal_term[at]);
            }
        }
        Ok(())
    }

    pub(super) fn converged(&self, tail: f64, residence_tail: f64, tolerance: f64) -> bool {
        self.population_sum
            .iter()
            .chain(&self.removal_sum)
            .all(|entry| {
                let value = entry.total();
                value == 0.0 || tail <= tolerance * value
            })
            && (!self.has_residence
                || self.residence_sum.iter().all(|entry| {
                    let value = entry.total();
                    value == 0.0 || residence_tail <= tolerance * value
                }))
    }

    pub(super) fn finish_into(
        &self,
        maps: &mut SourceMaps,
        rates: &[f64],
        net_rates: &[f64],
        cyclic: &[bool],
        time: f64,
        damping: f64,
    ) -> Result<(), DecayError> {
        let nn = self.nodes * self.nodes;
        maps.population.clear();
        maps.population.extend(
            self.population_sum
                .iter()
                .map(|entry| damping * entry.total()),
        );
        maps.removals.clear();
        maps.removals
            .extend(self.removal_sum.iter().map(|entry| damping * entry.total()));
        reset_vec(&mut maps.next_population, nn, 0.0);
        reset_vec(&mut maps.next_removals, nn, 0.0);
        maps.has_residence = self.has_residence;
        if self.has_residence {
            maps.residence_population.clear();
            maps.residence_population.extend(
                self.residence_sum
                    .iter()
                    .map(|entry| damping * entry.total()),
            );
            reset_vec(&mut maps.residence_next_population, nn, 0.0);
        } else {
            maps.residence_population.clear();
            maps.residence_next_population.clear();
        }
        maps.refresh_diagonals(rates, net_rates, cyclic, time)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct SourceMaps {
    pub(super) population: Vec<f64>,
    pub(super) removals: Vec<f64>,
    next_population: Vec<f64>,
    next_removals: Vec<f64>,
    pub(super) has_residence: bool,
    pub(super) residence_population: Vec<f64>,
    residence_next_population: Vec<f64>,
}

impl SourceMaps {
    pub(super) fn with_capacity(nodes: usize) -> Self {
        let nn = nodes.saturating_mul(nodes);
        Self {
            population: Vec::with_capacity(nn),
            removals: Vec::with_capacity(nn),
            next_population: Vec::with_capacity(nn),
            next_removals: Vec::with_capacity(nn),
            has_residence: false,
            residence_population: Vec::with_capacity(nn),
            residence_next_population: Vec::with_capacity(nn),
        }
    }

    pub(super) fn reset_identity(&mut self, n: usize, with_residence: bool) {
        let nn = n * n;
        reset_vec(&mut self.population, nn, 0.0);
        reset_vec(&mut self.removals, nn, 0.0);
        self.next_population.clear();
        self.next_removals.clear();
        self.has_residence = with_residence;
        if with_residence {
            reset_vec(&mut self.residence_population, nn, 0.0);
        } else {
            self.residence_population.clear();
        }
        self.residence_next_population.clear();
        for i in 0..n {
            self.population[i * n + i] = 1.0;
            if with_residence {
                self.residence_population[i * n + i] = 0.5;
            }
        }
    }

    fn refresh_diagonals(
        &mut self,
        rates: &[f64],
        net_rates: &[f64],
        cyclic: &[bool],
        time: f64,
    ) -> Result<(), DecayError> {
        let n = rates.len();
        for i in 0..n {
            if !cyclic[i] {
                let at = i * n + i;
                (self.population[at], self.removals[at]) =
                    source_diagonal(rates[i], net_rates[i], time)?;
                if self.has_residence {
                    self.residence_population[at] =
                        source_residence_diagonal(self.population[at], net_rates[i], time)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn double(
        &mut self,
        p: &[f64],
        c: &[f64],
        rates: &[f64],
        net_rates: &[f64],
        cyclic: &[bool],
        time: f64,
        work: &mut u64,
        maximum_work: u64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        let n = rates.len();
        for i in 0..n {
            poll(cancelled)?;
            charge(
                work,
                n * (2 * n + 4 + usize::from(self.has_residence) * (n + 4)),
                maximum_work,
            )?;
            for j in 0..n {
                let at = i * n + j;
                if self.has_residence {
                    // K(2h)=K(h)+h*J(h)+P(h)*K(h). Divide by (2h)^2
                    // while all terms are nonnegative and bounded in age.
                    let mut h = Sum::default();
                    h.add(self.residence_population[at]);
                    h.add(self.population[at]);
                    for k in 0..n {
                        h.product(p[i * n + k], self.residence_population[k * n + j]);
                    }
                    self.residence_next_population[at] = 0.25 * h.total();
                }
                let mut f = Sum::default();
                let mut cf = Sum::default();
                f.add(self.population[at]);
                for k in 0..n {
                    f.product(p[i * n + k], self.population[k * n + j]);
                    cf.product(c[i * n + k], self.population[k * n + j]);
                }
                self.next_population[at] = 0.5 * f.total();
                let mut g = Sum::default();
                g.add(self.removals[at]);
                g.add(0.5 * cf.total());
                self.next_removals[at] = g.total();
            }
        }
        core::mem::swap(&mut self.population, &mut self.next_population);
        core::mem::swap(&mut self.removals, &mut self.next_removals);
        if self.has_residence {
            core::mem::swap(
                &mut self.residence_population,
                &mut self.residence_next_population,
            );
        }
        self.refresh_diagonals(rates, net_rates, cyclic, time)
    }
}

// Fbar=phi1(-r*t), Gbar=lambda*t*phi2(-r*t), with r=lambda-production_self.
// Independent phi2 evaluation retains tiny removal counts and net-zero self
// returns. Large positive exposures avoid forming lambda*t or an infinite r*t.
fn source_diagonal(rate: f64, net_rate: f64, time: f64) -> Result<(f64, f64), DecayError> {
    let x = net_rate * time;
    let (population, removals) = if x.abs() < 0.01 {
        let phi2 = source_phi2_small(x);
        (1.0 - x * phi2, (rate * time) * phi2)
    } else {
        let phi1 = if x.is_infinite() && x > 0.0 {
            (1.0 / net_rate) / time
        } else {
            -det::expm1(-x) / x
        };
        (phi1, (rate / net_rate) * (1.0 - phi1))
    };
    if !positive_or_zero(population) || !positive_or_zero(removals) {
        return Err(DecayError::Unrepresentable(
            "scalar reaction-source population or removal count",
        ));
    }
    Ok((population, removals))
}

fn source_phi2_small(x: f64) -> f64 {
    0.5 + x
        * (-1.0 / 6.0
            + x * (1.0 / 24.0
                + x * (-1.0 / 120.0 + x * (1.0 / 720.0 + x * (-1.0 / 5040.0 + x / 40320.0)))))
}

fn source_residence_diagonal(population: f64, net_rate: f64, time: f64) -> Result<f64, DecayError> {
    let x = net_rate * time;
    let value = if x.abs() < 0.01 {
        source_phi2_small(x)
    } else if x.is_infinite() && x > 0.0 {
        (1.0 / net_rate) / time
    } else {
        (1.0 - population) / x
    };
    if !positive_or_zero(value) {
        return Err(DecayError::Unrepresentable(
            "scalar reaction-source population integral",
        ));
    }
    Ok(value)
}

#[cfg(test)]
#[path = "source/tests.rs"]
mod tests;
