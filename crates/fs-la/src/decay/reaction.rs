//! Prepared first-order reactions with explicit removal and product multiplicity.
//!
//! For column populations, A = (Y - I) diag(lambda). An edge supplies one
//! entry of Y; duplicate entries add. Columns need not sum to one: finite
//! sinks, cycles and several products per removal are represented without
//! renormalizing their yields. The caller owns reaction identities and units.
//!
//! Preparation retains P = exp(A t) and C = integral diag(lambda) exp(A s) ds.
//! Applying C counts removals of daughters born DURING the interval. A caller
//! with competing channels partitions C_i by the channel rate / lambda_i;
//! it must not infer events by subtracting endpoint populations.
//! Optional population integrals J = integral exp(A s) ds [s] reuse the
//! normalized population map from the uniform-production owner below. Stable
//! receiving nodes retain their residence without an artificial removal clock
//! or division of their zero removal count. Ordinary preparation is unchanged.
//!
//! Nonnegative uniformization of the population/count block is followed by
//! P(2h)=P(h)P(h), C(2h)=C(h)+C(h)P(h). Scalar survival and count diagonals
//! are refreshed at every scale for nodes with no nontrivial return cycle.
//! This preserves slow removal in the presence of unrelated stiff components.
//! Cyclic blocks retain their full return paths and never receive that scalar
//! replacement. The positive-series tail test and final node/total balances
//! are numerical admission, not a certified floating-point forward-error bound.
//! Extreme cyclic stiffness, multiplication or unrepresented transfers may
//! refuse; no clipping, yield normalization or invented conservation is used.
//! A closed two-state exchange uses its exact equilibrium and transient modes,
//! retaining repeated-event and uniform-source residence integrals without
//! accumulating roundoff over arbitrarily many exchange lifetimes.
//! Noncyclic same-node survival uses the original scalar attenuation owner to
//! preserve a representable inventory even when its cached exponential vanishes.

use super::{
    DecayError, DecayLimits, MAX_DECAY_EDGES, MAX_DECAY_NODES, MAX_SERIES_TERMS, MAX_SQUARINGS,
    Sum, cap, charge, det, poll, positive_or_zero,
};

/// Uniform production through the same positive reaction/count propagation.
#[path = "reaction/source.rs"]
pub mod source;

#[path = "reaction/exchange.rs"]
mod exchange;

#[path = "reaction/small.rs"]
mod small;

/// An expected number of products per removal of a parent. Repeated endpoints
/// add, self-products are allowed, and a parent with no edges is a finite sink.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReactionEdge {
    pub parent: usize,
    pub daughter: usize,
    pub yield_per_removal: f64,
}

/// Endpoint populations and counts from one unchanged-rate interval.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReactionAdvance {
    pub populations: Vec<f64>,
    /// Integral lambda_i N_i(s) ds, including repeated visits in a cycle.
    pub removals: Vec<f64>,
    /// N1_i - N0_i - injected_i + removals_i - sum_j Y_ij removals_j,
    /// uncorrected. The homogeneous plan has zero injected counts.
    pub balance_residuals: Vec<f64>,
    /// Total population change less injected counts and
    /// sum_i (sum_j Y_ji - 1) removals_i.
    /// This does not assume population conservation for multiplying reactions.
    pub population_balance_residual: f64,
}

/// Reusable dense scratch buffers for zero-allocation in-place preparation of
/// [`ReactionPlan`] and [`source::ReactionSourcePlan`].
#[derive(Clone, Debug, Default)]
pub struct ReactionScratch {
    sums: Vec<Sum>,
    production: Vec<f64>,
    cyclic: Vec<bool>,
    net_rates: Vec<f64>,
    scaled: Vec<f64>,
    scaled_removal: Vec<f64>,
    incoming_offsets: Vec<usize>,
    incoming_entries: Vec<(usize, f64)>,
    term_p: Vec<f64>,
    term_c: Vec<f64>,
    next_p: Vec<f64>,
    next_c: Vec<f64>,
    sum_p: Vec<Sum>,
    sum_c: Vec<Sum>,
    source_terms: source::SourceTerms,
    pub(super) source_maps: source::SourceMaps,
    bal_initial: Vec<f64>,
    bal_pop: Vec<f64>,
    bal_rem: Vec<f64>,
    bal_res: Vec<f64>,
    tail_order: Vec<usize>,
    tail_taken: Vec<bool>,
    tail_known: Vec<bool>,
}

impl ReactionScratch {
    /// Pre-allocate scratch storage for reaction networks of up to `nodes`
    /// states so even the first in-place preparation avoids heap growth.
    #[must_use]
    pub fn with_capacity(nodes: usize) -> Self {
        let nn = nodes.saturating_mul(nodes);
        Self {
            sums: Vec::with_capacity(nn),
            production: Vec::with_capacity(nn),
            cyclic: Vec::with_capacity(nodes),
            net_rates: Vec::with_capacity(nodes),
            scaled: Vec::with_capacity(nn),
            scaled_removal: Vec::with_capacity(nodes),
            incoming_offsets: Vec::with_capacity(nodes.saturating_add(1)),
            incoming_entries: Vec::with_capacity(nn),
            term_p: Vec::with_capacity(nn),
            term_c: Vec::with_capacity(nn),
            next_p: Vec::with_capacity(nn),
            next_c: Vec::with_capacity(nn),
            sum_p: Vec::with_capacity(nn),
            sum_c: Vec::with_capacity(nn),
            source_terms: source::SourceTerms::with_capacity(nodes),
            source_maps: source::SourceMaps::with_capacity(nodes),
            bal_initial: Vec::with_capacity(nodes),
            bal_pop: Vec::with_capacity(nodes),
            bal_rem: Vec::with_capacity(nodes),
            bal_res: Vec::with_capacity(nodes),
            tail_order: Vec::with_capacity(nodes),
            tail_taken: Vec::with_capacity(nodes),
            tail_known: Vec::with_capacity(nodes),
        }
    }
}

pub(super) fn reset_vec<T: Clone>(vec: &mut Vec<T>, len: usize, value: T) {
    vec.clear();
    vec.resize(len, value);
}

/// Immutable bounded dense maps, reusable across independent inventories.
#[derive(Clone, Debug)]
pub struct ReactionPlan {
    nodes: usize,
    duration_s: f64,
    rates: Vec<f64>,
    yields: Vec<f64>,
    net_yields: Vec<f64>,
    transition: Vec<f64>,
    integrated: Vec<f64>,
    population_integral: Vec<f64>,
    has_population_integral: bool,
    reachable: Vec<bool>,
    tails: Vec<Tail>,
    squarings: usize,
    series_terms: usize,
    work: u64,
    tolerance: f64,
}

#[derive(Clone, Copy, Debug)]
struct Tail {
    minimum_rate: f64,
    steps: usize,
    log_weight: f64,
}

impl Tail {
    const UNKNOWN: Self = Self {
        minimum_rate: 0.0,
        steps: 0,
        log_weight: 0.0,
    };

    // For an acyclic path, the remaining transient population is bounded by
    // the path's multiplicity times an Erlang survival tail. Summing path
    // weights also bounds a network with yields greater than one. Cyclic paths
    // receive no exhaustion exemption. The margin is deliberately conservative.
    fn vanishes(self, population: f64, duration: f64) -> bool {
        if self.minimum_rate <= 0.0 || !self.log_weight.is_finite() {
            return false;
        }
        let exposure = self.minimum_rate * duration;
        if exposure.is_infinite() {
            return true;
        }
        if exposure <= 0.0 || exposure < self.steps as f64 {
            return false;
        }
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut log_factorial = 0.0;
        for k in (1..=self.steps).rev() {
            term *= k as f64 / exposure;
            sum += term;
            log_factorial += det::ln(k as f64);
        }
        det::ln(population) + self.log_weight - exposure + self.steps as f64 * det::ln(exposure)
            - log_factorial
            + det::ln(sum)
            < -746.0
    }
}

impl ReactionPlan {
    /// Construct an empty, unprepared plan whose heap capacities can be
    /// populated and reused via [`Self::reprepare_into`] or
    /// [`Self::reprepare_with_population_integrals_into`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            nodes: 0,
            duration_s: 0.0,
            rates: Vec::new(),
            yields: Vec::new(),
            net_yields: Vec::new(),
            transition: Vec::new(),
            integrated: Vec::new(),
            population_integral: Vec::new(),
            has_population_integral: false,
            reachable: Vec::new(),
            tails: Vec::new(),
            squarings: 0,
            series_terms: 0,
            work: 0,
            tolerance: 0.0,
        }
    }

    /// Pre-allocate an empty plan sized for `nodes` reaction states so warm
    /// re-preparations require zero heap allocations.
    #[must_use]
    pub fn with_capacity(nodes: usize) -> Self {
        let nn = nodes.saturating_mul(nodes);
        Self {
            nodes: 0,
            duration_s: 0.0,
            rates: Vec::with_capacity(nodes),
            yields: Vec::with_capacity(nn),
            net_yields: Vec::with_capacity(nodes),
            transition: Vec::with_capacity(nn),
            integrated: Vec::with_capacity(nn),
            population_integral: Vec::with_capacity(nn),
            has_population_integral: false,
            reachable: Vec::with_capacity(nn),
            tails: Vec::with_capacity(nn),
            squarings: 0,
            series_terms: 0,
            work: 0,
            tolerance: 0.0,
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.nodes = 0;
        self.duration_s = 0.0;
        self.has_population_integral = false;
    }

    /// Prepare nonnegative, finite, unchanged removal rates and product yields.
    /// Zero-rate nodes have no active production even if an inactive edge was
    /// supplied. Zero duration gives identity populations and zero counts.
    /// All resources, numerical admission and errors use the original decay
    /// owner's limits; no existing closed/acyclic contract is relaxed.
    pub fn prepare(
        removal_rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DecayError> {
        let mut plan = Self::empty();
        let mut scratch = ReactionScratch::default();
        plan.reprepare_into(
            removal_rates_per_s,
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
    /// `removal_rates_per_s.len()`. Invalid input pre-checks leave `self`
    /// unchanged; a mid-preparation failure clears `node_count()` to zero while
    /// retaining allocated capacities.
    pub fn reprepare_into(
        &mut self,
        removal_rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        scratch: &mut ReactionScratch,
        cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        self.reprepare_impl(
            removal_rates_per_s,
            edges,
            duration_s,
            limits,
            false,
            false,
            scratch,
            cancelled,
        )
    }

    /// Retain J = integral exp(A s) ds [s], including zero-removal receiving
    /// nodes. The existing uniform-source series, scalar diagonals, semigroup
    /// and numerical admission supply J/t; this wrapper scales that same map.
    /// Source-removal preparation and the additional scaling/application work
    /// are explicit costs of this opt-in path. Ordinary/source preparation
    /// retain their original behavior and work limits.
    pub fn prepare_with_population_integrals(
        removal_rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, DecayError> {
        let mut plan = Self::empty();
        let mut scratch = ReactionScratch::default();
        plan.reprepare_with_population_integrals_into(
            removal_rates_per_s,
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
        removal_rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        scratch: &mut ReactionScratch,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        self.reprepare_impl(
            removal_rates_per_s,
            edges,
            duration_s,
            limits,
            true,
            false,
            scratch,
            &mut cancelled,
        )?;
        let n = self.nodes;
        let step = (|| -> Result<(), DecayError> {
            charge(&mut self.work, 6 * n * n, limits.maximum_work)?;
            scale_population_integral_into(
                n,
                self.duration_s,
                &self.rates,
                &self.reachable,
                self.tolerance,
                &scratch.source_maps.population,
                &mut self.population_integral,
                &self.integrated,
                &mut cancelled,
            )?;
            poll(&mut cancelled)?;
            Ok(())
        })();
        if let Err(err) = step {
            self.invalidate();
            return Err(err);
        }
        self.has_population_integral = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reprepare_impl(
        &mut self,
        removal_rates_per_s: &[f64],
        edges: &[ReactionEdge],
        duration_s: f64,
        limits: DecayLimits,
        with_source: bool,
        with_source_integrals: bool,
        scratch: &mut ReactionScratch,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        poll(&mut cancelled)?;
        let n = removal_rates_per_s.len();
        if limits.maximum_nodes == 0
            || limits.maximum_nodes > MAX_DECAY_NODES
            || limits.maximum_edges > MAX_DECAY_EDGES
            || limits.maximum_squarings > MAX_SQUARINGS
            || limits.maximum_series_terms == 0
            || limits.maximum_series_terms > MAX_SERIES_TERMS
            || limits.maximum_work == 0
            || !limits.relative_tolerance.is_finite()
            || limits.relative_tolerance <= 0.0
            || limits.relative_tolerance >= 1.0
        {
            return Err(DecayError::Invalid(
                "finite bounded reaction limits required",
            ));
        }
        cap("reaction nodes", n, limits.maximum_nodes)?;
        cap("reaction edges", edges.len(), limits.maximum_edges)?;
        if n == 0
            || !positive_or_zero(duration_s)
            || !removal_rates_per_s.iter().copied().all(positive_or_zero)
        {
            return Err(DecayError::Invalid(
                "nonempty finite nonnegative rates and duration required",
            ));
        }
        let nn = n * n;
        let mut work = 0;
        charge(&mut work, nn + edges.len(), limits.maximum_work)?;
        reset_vec(&mut scratch.sums, nn, Sum::default());
        for edge in edges {
            poll(&mut cancelled)?;
            if edge.parent >= n
                || edge.daughter >= n
                || !edge.yield_per_removal.is_finite()
                || edge.yield_per_removal <= 0.0
            {
                return Err(DecayError::Invalid(
                    "valid reaction endpoints and positive yields required",
                ));
            }
            scratch.sums[edge.daughter * n + edge.parent].add(edge.yield_per_removal);
        }
        // Pre-checks passed; mutate `self` and invalidate on any subsequent failure.
        let result = self.reprepare_body(
            n,
            removal_rates_per_s,
            duration_s,
            limits,
            work,
            with_source,
            with_source_integrals,
            scratch,
            &mut cancelled,
        );
        if result.is_err() {
            self.invalidate();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn reprepare_body(
        &mut self,
        n: usize,
        removal_rates_per_s: &[f64],
        duration_s: f64,
        limits: DecayLimits,
        work: u64,
        with_source: bool,
        with_source_integrals: bool,
        scratch: &mut ReactionScratch,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        let nn = n * n;
        self.nodes = n;
        self.duration_s = duration_s;
        self.has_population_integral = false;
        self.squarings = 0;
        self.series_terms = 0;
        self.work = work;
        self.tolerance = limits.relative_tolerance;
        self.rates.clear();
        self.rates.extend_from_slice(removal_rates_per_s);
        self.yields.clear();
        self.yields
            .extend(scratch.sums.iter().copied().map(Sum::total));
        if !self.yields.iter().copied().all(positive_or_zero) {
            return Err(DecayError::Unrepresentable("summed reaction yield"));
        }
        reset_vec(&mut self.net_yields, n, 0.0);
        for j in 0..n {
            let mut sum = Sum::default();
            sum.add(-1.0);
            for i in 0..n {
                sum.add(self.yields[i * n + j]);
            }
            self.net_yields[j] = sum.total();
            if !self.net_yields[j].is_finite() {
                return Err(DecayError::Unrepresentable("net reaction multiplicity"));
            }
        }
        reset_vec(&mut self.transition, nn, 0.0);
        reset_vec(&mut self.integrated, nn, 0.0);
        reset_vec(&mut self.reachable, nn, false);
        reset_vec(&mut self.tails, nn, Tail::UNKNOWN);
        for i in 0..n {
            self.transition[i * n + i] = 1.0;
            self.reachable[i * n + i] = true;
        }
        let shift = removal_rates_per_s.iter().copied().fold(0.0, f64::max);
        if duration_s == 0.0 || shift == 0.0 {
            if with_source {
                charge(
                    &mut self.work,
                    (2 + usize::from(with_source_integrals)) * nn,
                    limits.maximum_work,
                )?;
                scratch.source_maps.reset_identity(n, with_source_integrals);
            }
            poll(cancelled)?;
            return Ok(());
        }
        // Exactly one product in the other state, with no self-product or
        // sink: this is the analytically solvable conservative exchange block.
        // Do not normalize nearly conservative authored reaction yields.
        if n == 2
            && self.rates.iter().all(|&rate| rate > 0.0)
            && self.yields == [0.0, 1.0, 1.0, 0.0]
        {
            return exchange::prepare_into(
                self,
                with_source.then_some(&mut scratch.source_maps),
                &mut scratch.bal_res,
                limits,
                with_source_integrals,
                cancelled,
            );
        }
        if let Some(pair) = exchange::damped_pair(self, limits, cancelled)? {
            return pair.finish_into(
                self,
                with_source.then_some(&mut scratch.source_maps),
                &mut scratch.bal_res,
                with_source_integrals,
                cancelled,
            );
        }
        reset_vec(&mut scratch.production, nn, 0.0);
        let mut maximum_production = 0.0_f64;
        for j in 0..n {
            poll(cancelled)?;
            let mut sum = Sum::default();
            for i in 0..n {
                let at = i * n + j;
                scratch.production[at] = self.yields[at] * self.rates[j];
                if !positive_or_zero(scratch.production[at])
                    || (self.yields[at] > 0.0
                        && self.rates[j] > 0.0
                        && scratch.production[at] == 0.0)
                {
                    return Err(DecayError::Unrepresentable("reaction production rate"));
                }
                if scratch.production[at] > 0.0 {
                    self.reachable[at] = true;
                }
                sum.add(scratch.production[at]);
            }
            let total = sum.total();
            if !positive_or_zero(total) {
                return Err(DecayError::Unrepresentable(
                    "total reaction production rate",
                ));
            }
            maximum_production = maximum_production.max(total);
        }
        // The 1-norm of the shifted population/count block is no larger than
        // h*(shift + maximum column production). Halving also handles a rate
        // times duration that overflows before scaling; no inverse tiny rate.
        let mut time = duration_s;
        while shift * time + maximum_production * time > 0.5 {
            poll(cancelled)?;
            cap(
                "reaction squarings",
                self.squarings + 1,
                limits.maximum_squarings,
            )?;
            let half = time * 0.5;
            if half == 0.0 || half + half != time {
                return Err(DecayError::Unrepresentable("reaction base interval"));
            }
            time = half;
            self.squarings += 1;
        }
        charge(&mut self.work, n * n * n, limits.maximum_work)?;
        for k in 0..n {
            poll(cancelled)?;
            for i in 0..n {
                for j in 0..n {
                    self.reachable[i * n + j] |=
                        self.reachable[i * n + k] && self.reachable[k * n + j];
                }
            }
        }
        reset_vec(&mut scratch.cyclic, n, false);
        for i in 0..n {
            scratch.cyclic[i] =
                (0..n).any(|j| j != i && self.reachable[i * n + j] && self.reachable[j * n + i]);
        }
        scratch.net_rates.clear();
        for i in 0..n {
            scratch
                .net_rates
                .push(self.rates[i] - scratch.production[i * n + i]);
        }
        prepare_tails(
            self,
            &scratch.production,
            &scratch.net_rates,
            &scratch.cyclic,
            &mut scratch.tail_order,
            &mut scratch.tail_taken,
            &mut scratch.tail_known,
            limits,
            cancelled,
        )?;
        if small::needs_extended_precision(self, &scratch.cyclic) {
            return small::prepare_into(
                self,
                with_source.then_some(&mut scratch.source_maps),
                &mut scratch.bal_res,
                shift,
                time,
                limits,
                with_source_integrals,
                cancelled,
            );
        }
        let mu = shift * time;
        reset_vec(&mut scratch.scaled, nn, 0.0);
        reset_vec(&mut scratch.scaled_removal, n, 0.0);
        for i in 0..n {
            scratch.scaled_removal[i] = self.rates[i] * time;
            if self.rates[i] > 0.0 && scratch.scaled_removal[i] == 0.0 {
                return Err(DecayError::Unrepresentable("scaled direct removal"));
            }
            for j in 0..n {
                let at = i * n + j;
                scratch.scaled[at] = scratch.production[at] * time;
                if scratch.production[at] > 0.0 && scratch.scaled[at] == 0.0 {
                    return Err(DecayError::Unrepresentable(
                        "scaled direct reaction transfer",
                    ));
                }
                if i == j {
                    scratch.scaled[at] += (shift - self.rates[i]) * time;
                }
            }
        }
        let mut block_norm = mu;
        for j in 0..n {
            let mut sum = Sum::default();
            sum.add(scratch.scaled_removal[j]);
            for i in 0..n {
                sum.add(scratch.scaled[i * n + j]);
            }
            block_norm = block_norm.max(sum.total());
        }
        if !positive_or_zero(block_norm) || block_norm > 0.500_000_000_000_001 {
            return Err(DecayError::Unrepresentable(
                "scaled positive reaction operator",
            ));
        }
        scratch.incoming_offsets.clear();
        scratch.incoming_entries.clear();
        scratch.incoming_offsets.push(0);
        for i in 0..n {
            for j in 0..n {
                let val = scratch.scaled[i * n + j];
                if val > 0.0 {
                    scratch.incoming_entries.push((j, val));
                }
            }
            scratch
                .incoming_offsets
                .push(scratch.incoming_entries.len());
        }
        let nonzero_terms = scratch.incoming_entries.len();
        scratch.term_p.clear();
        scratch.term_p.extend_from_slice(&self.transition);
        reset_vec(&mut scratch.term_c, nn, 0.0);
        reset_vec(&mut scratch.next_p, nn, 0.0);
        reset_vec(&mut scratch.next_c, nn, 0.0);
        reset_vec(&mut scratch.sum_p, nn, Sum::default());
        reset_vec(&mut scratch.sum_c, nn, Sum::default());
        for i in 0..n {
            scratch.sum_p[i * n + i].add(1.0);
        }
        if with_source {
            charge(
                &mut self.work,
                (6 + 3 * usize::from(with_source_integrals)) * nn,
                limits.maximum_work,
            )?;
            scratch.source_terms.reset(n, with_source_integrals);
        }
        let mut norm_term = 1.0;
        // A tighter base-series allowance accounts for the number of repeated
        // compositions. Roundoff is still assessed by the final balances.
        let mut base_tolerance = limits.relative_tolerance * 0.125;
        for _ in 0..self.squarings {
            base_tolerance *= 0.5;
        }
        let mut converged = false;
        for k in 1..=limits.maximum_series_terms {
            if with_source {
                scratch.source_terms.step(
                    &scratch.term_p,
                    &scratch.term_c,
                    mu,
                    k,
                    &mut self.work,
                    limits.maximum_work,
                    cancelled,
                )?;
            }
            charge(
                &mut self.work,
                n * (nonzero_terms + 2 * n),
                limits.maximum_work,
            )?;
            for i in 0..n {
                poll(cancelled)?;
                let row_start = scratch.incoming_offsets[i];
                let row_end = scratch.incoming_offsets[i + 1];
                for j in 0..n {
                    let at = i * n + j;
                    let mut product = Sum::default();
                    for &(p, coefficient) in &scratch.incoming_entries[row_start..row_end] {
                        product.product(coefficient, scratch.term_p[p * n + j]);
                    }
                    scratch.next_p[at] = product.total() / k as f64;
                    let mut count = Sum::default();
                    count.product(scratch.scaled_removal[i], scratch.term_p[at]);
                    count.product(mu, scratch.term_c[at]);
                    scratch.next_c[at] = count.total() / k as f64;
                    scratch.sum_p[at].add(scratch.next_p[at]);
                    scratch.sum_c[at].add(scratch.next_c[at]);
                }
            }
            core::mem::swap(&mut scratch.term_p, &mut scratch.next_p);
            core::mem::swap(&mut scratch.term_c, &mut scratch.next_c);
            self.series_terms = k;
            let previous_norm_term = norm_term;
            norm_term *= block_norm / k as f64;
            let tail =
                norm_term * (block_norm / (k + 1) as f64) / (1.0 - block_norm / (k + 2) as f64);
            // Requiring at least n+1 terms exposes every shortest path in both
            // blocks. A common absolute tail compared to every represented
            // positive entry avoids dropping small but resolved branches.
            if k >= n + 1 + usize::from(with_source) + usize::from(with_source_integrals)
                && scratch.sum_p.iter().chain(&scratch.sum_c).all(|entry| {
                    let value = entry.total();
                    value == 0.0 || tail <= base_tolerance * value
                })
                && (!with_source || {
                    // An integrated block's kth term is bounded by
                    // block_norm^(k-1)/(k-1)!, one order below P/C.
                    let source_tail = norm_term / (1.0 - block_norm / (k + 1) as f64);
                    // The second integral's first omitted term is bounded
                    // by block_norm^(k-1)/(2*(k-1)!). Retaining the previous
                    // norm term avoids dividing by a tiny or zero norm.
                    let residence_tail = 0.5 * previous_norm_term / (1.0 - block_norm / k as f64);
                    scratch
                        .source_terms
                        .converged(source_tail, residence_tail, base_tolerance)
                })
            {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(DecayError::SeriesNotConverged {
                terms: self.series_terms,
            });
        }
        let damping = det::exp(-mu);
        self.transition.clear();
        self.transition
            .extend(scratch.sum_p.iter().map(|entry| damping * entry.total()));
        self.integrated.clear();
        self.integrated
            .extend(scratch.sum_c.iter().map(|entry| damping * entry.total()));
        restore_diagonals(self, &scratch.net_rates, &scratch.cyclic, time)?;
        if with_source {
            charge(
                &mut self.work,
                (2 + usize::from(with_source_integrals)) * nn
                    + (1 + usize::from(with_source_integrals)) * n,
                limits.maximum_work,
            )?;
            scratch.source_terms.finish_into(
                &mut scratch.source_maps,
                &self.rates,
                &scratch.net_rates,
                &scratch.cyclic,
                time,
                damping,
            )?;
        }
        for _ in 0..self.squarings {
            if with_source {
                scratch.source_maps.double(
                    &self.transition,
                    &self.integrated,
                    &self.rates,
                    &scratch.net_rates,
                    &scratch.cyclic,
                    time + time,
                    &mut self.work,
                    limits.maximum_work,
                    cancelled,
                )?;
            }
            charge(&mut self.work, 2 * n * n * n, limits.maximum_work)?;
            for i in 0..n {
                poll(cancelled)?;
                for j in 0..n {
                    let mut population = Sum::default();
                    let mut count = Sum::default();
                    count.add(self.integrated[i * n + j]);
                    for k in 0..n {
                        population.product(self.transition[i * n + k], self.transition[k * n + j]);
                        count.product(self.integrated[i * n + k], self.transition[k * n + j]);
                    }
                    scratch.next_p[i * n + j] = population.total();
                    scratch.next_c[i * n + j] = count.total();
                }
            }
            core::mem::swap(&mut self.transition, &mut scratch.next_p);
            core::mem::swap(&mut self.integrated, &mut scratch.next_c);
            time += time;
            restore_diagonals(self, &scratch.net_rates, &scratch.cyclic, time)?;
        }
        charge(&mut self.work, nn * (n + 3), limits.maximum_work)?;
        for j in 0..n {
            poll(cancelled)?;
            scratch.bal_initial.clear();
            scratch.bal_pop.clear();
            scratch.bal_rem.clear();
            for i in 0..n {
                scratch.bal_initial.push(if i == j { 1.0 } else { 0.0 });
                scratch.bal_pop.push(self.transition[i * n + j]);
                scratch.bal_rem.push(self.integrated[i * n + j]);
            }
            self.check_balance_into(
                &scratch.bal_initial,
                None,
                &scratch.bal_pop,
                &scratch.bal_rem,
                j,
                &mut scratch.bal_res,
            )?;
        }
        if with_source {
            charge(&mut self.work, nn * (n + 3), limits.maximum_work)?;
            for j in 0..n {
                poll(cancelled)?;
                scratch.bal_initial.clear();
                scratch.bal_pop.clear();
                scratch.bal_rem.clear();
                for i in 0..n {
                    scratch.bal_initial.push(if i == j { 1.0 } else { 0.0 });
                    scratch
                        .bal_pop
                        .push(scratch.source_maps.population[i * n + j]);
                    scratch
                        .bal_rem
                        .push(scratch.source_maps.removals[i * n + j]);
                }
                // A source column satisfies Fbar-I+(I-Y)Gbar=0, the same
                // unit-input balance as one homogeneous map column.
                self.check_balance_into(
                    &scratch.bal_initial,
                    None,
                    &scratch.bal_pop,
                    &scratch.bal_rem,
                    j,
                    &mut scratch.bal_res,
                )?;
            }
        }
        poll(cancelled)?;
        Ok(())
    }

    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.nodes
    }
    #[must_use]
    pub const fn duration_s(&self) -> f64 {
        self.duration_s
    }
    /// Row-major P: endpoint populations per initial constituent. Use `apply`
    /// to preserve scaled noncyclic same-node survivors after late underflow.
    #[must_use]
    pub fn transition_matrix(&self) -> &[f64] {
        &self.transition
    }
    /// Row-major C: independently integrated removals per initial constituent.
    #[must_use]
    pub fn integrated_removal_matrix(&self) -> &[f64] {
        &self.integrated
    }
    /// Optional row-major J [s]: integrated population per initial constituent.
    /// Includes residence in stable receiving nodes. Use the checked application
    /// method when a large inventory could amplify an unrepresented coefficient.
    #[must_use]
    pub fn population_integral_matrix(&self) -> Option<&[f64]> {
        self.has_population_integral
            .then_some(self.population_integral.as_slice())
    }
    #[must_use]
    pub const fn squarings(&self) -> usize {
        self.squarings
    }
    #[must_use]
    pub const fn series_terms(&self) -> usize {
        self.series_terms
    }
    #[must_use]
    pub const fn preparation_work(&self) -> u64 {
        self.work
    }

    pub fn apply(&self, populations: &[f64]) -> Result<ReactionAdvance, DecayError> {
        self.apply_with_cancel(populations, || false)
    }

    /// Apply without mutating input. Noncyclic same-node survival scales its
    /// scalar exponential before a late tail rounds away. Other unrepresented
    /// population/count coefficients retain their original range checks.
    pub fn apply_with_cancel(
        &self,
        populations: &[f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<ReactionAdvance, DecayError> {
        let mut out = ReactionAdvance::default();
        self.apply_into(populations, &mut out, cancelled)?;
        Ok(out)
    }

    /// In-place equivalent of [`Self::apply_with_cancel`], reusing the vector
    /// capacities inside `out` for zero warm heap allocations.
    pub fn apply_into(
        &self,
        populations: &[f64],
        out: &mut ReactionAdvance,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        poll(&mut cancelled)?;
        let n = self.nodes;
        if n == 0 {
            return Err(DecayError::Invalid("reaction plan is not prepared"));
        }
        if populations.len() != n || !populations.iter().copied().all(positive_or_zero) {
            return Err(DecayError::Invalid(
                "one finite nonnegative population per reaction node required",
            ));
        }
        reset_vec(&mut out.populations, n, 0.0);
        reset_vec(&mut out.removals, n, 0.0);
        for i in 0..n {
            poll(&mut cancelled)?;
            let mut amount = Sum::default();
            let mut count = Sum::default();
            for (j, &initial) in populations.iter().enumerate() {
                let at = i * n + j;
                // A noncyclic diagonal has no returning path. Its tail entry
                // retains the exact admitted net rate, including self-products.
                // Cyclic diagonals keep an unknown (zero-rate) tail bound.
                let scaled_diagonal = i == j
                    && self.transition[at] < f64::MIN_POSITIVE
                    && self.tails[at].minimum_rate > 0.0;
                if self.duration_s > 0.0 && initial > 1.0 && self.reachable[at] {
                    let p = self.transition[at];
                    if !scaled_diagonal
                        && (p == 0.0 || p.is_subnormal())
                        && !(p == 0.0 && self.tails[at].vanishes(initial, self.duration_s))
                    {
                        return Err(DecayError::Unrepresentable(
                            "inventory may amplify an unrepresented reaction population",
                        ));
                    }
                    let c = self.integrated[at];
                    if self.rates[i] > 0.0 && (c == 0.0 || c.is_subnormal()) {
                        return Err(DecayError::Unrepresentable(
                            "inventory may amplify an unrepresented removal count",
                        ));
                    }
                }
                if scaled_diagonal {
                    amount.add(fs_math::decay::attenuate(
                        initial,
                        self.tails[at].minimum_rate * self.duration_s,
                    ));
                } else {
                    amount.product(self.transition[at], initial);
                }
                count.product(self.integrated[at], initial);
            }
            out.populations[i] = amount.total();
            out.removals[i] = count.total();
        }
        out.population_balance_residual = self.check_balance_into(
            populations,
            None,
            &out.populations,
            &out.removals,
            n,
            &mut out.balance_residuals,
        )?;
        poll(&mut cancelled)?;
        Ok(())
    }

    /// Apply the optional J map to obtain each node's population-time integral.
    pub fn integrate_populations(&self, populations: &[f64]) -> Result<Vec<f64>, DecayError> {
        self.integrate_populations_with_cancel(populations, || false)
    }

    /// Return J*N0 without changing the plan or inventory. A zero-removal node
    /// may have a nonzero integral even when its integrated removal count is zero.
    /// Cumulative residence has no exhausted-tail exemption: missing positive
    /// coefficients or products refuse instead of silently erasing fluence.
    pub fn integrate_populations_with_cancel(
        &self,
        populations: &[f64],
        cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<f64>, DecayError> {
        let mut answer = Vec::with_capacity(self.nodes);
        self.integrate_populations_into(populations, &mut answer, cancelled)?;
        Ok(answer)
    }

    /// In-place equivalent of [`Self::integrate_populations_with_cancel`],
    /// reusing `out`'s allocation.
    pub fn integrate_populations_into(
        &self,
        populations: &[f64],
        out: &mut Vec<f64>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), DecayError> {
        poll(&mut cancelled)?;
        let n = self.nodes;
        if n == 0 {
            return Err(DecayError::Invalid("reaction plan is not prepared"));
        }
        let integral = self
            .population_integral_matrix()
            .ok_or(DecayError::Invalid(
                "population integral maps were not prepared",
            ))?;
        if populations.len() != n || !populations.iter().copied().all(positive_or_zero) {
            return Err(DecayError::Invalid(
                "one finite nonnegative population per reaction node required",
            ));
        }
        out.clear();
        for i in 0..n {
            poll(&mut cancelled)?;
            let mut residence = Sum::default();
            self.add_population_integral(&mut residence, integral, i, populations)?;
            let value = residence.total();
            if !positive_or_zero(value) {
                return Err(DecayError::Unrepresentable("integrated population"));
            }
            out.push(value);
        }
        poll(&mut cancelled)?;
        Ok(())
    }

    // Shared checked accumulation for initial and uniformly injected residence.
    // The two vectors stay separate, including when a small feed would vanish
    // if it were first added to a much larger initial population.
    fn add_population_integral(
        &self,
        sum: &mut Sum,
        integral: &[f64],
        row: usize,
        populations: &[f64],
    ) -> Result<(), DecayError> {
        for (j, &population) in populations.iter().enumerate() {
            let at = row * self.nodes + j;
            let coefficient = integral[at];
            if self.duration_s > 0.0
                && population > 0.0
                && self.reachable[at]
                && (coefficient == 0.0 || (population > 1.0 && coefficient.is_subnormal()))
            {
                return Err(DecayError::Unrepresentable(
                    "inventory requires an unrepresented population integral coefficient",
                ));
            }
            let contribution = coefficient * population;
            if !positive_or_zero(contribution)
                || (coefficient > 0.0 && population > 0.0 && contribution == 0.0)
            {
                return Err(DecayError::Unrepresentable(
                    "integrated population contribution",
                ));
            }
            sum.product(coefficient, population);
        }
        Ok(())
    }

    pub(super) fn check_balance_into(
        &self,
        initial: &[f64],
        injected: Option<&[f64]>,
        populations: &[f64],
        removals: &[f64],
        column: usize,
        residuals: &mut Vec<f64>,
    ) -> Result<f64, DecayError> {
        let n = self.nodes;
        if !populations
            .iter()
            .chain(removals)
            .copied()
            .all(positive_or_zero)
        {
            return Err(DecayError::Unrepresentable(
                "nonnegative reaction maps or inventory",
            ));
        }
        residuals.clear();
        for i in 0..n {
            let mut residual = Sum::default();
            let mut scale = Sum::default();
            for value in [populations[i], -initial[i], removals[i]] {
                residual.add(value);
                scale.add(value.abs());
            }
            if let Some(injected) = injected {
                residual.add(-injected[i]);
                scale.add(injected[i]);
            }
            for j in 0..n {
                residual.product(-self.yields[i * n + j], removals[j]);
                scale.product(self.yields[i * n + j], removals[j]);
            }
            let value = residual.total();
            admit_balance(i, column, value, scale.total(), self.tolerance)?;
            residuals.push(value);
        }
        // This form retains conservation for zero-net-yield cycles without
        // subtracting two enormous, nearly equal cyclic event totals.
        let mut residual = Sum::default();
        let mut scale = Sum::default();
        for i in 0..n {
            residual.add(populations[i]);
            residual.add(-initial[i]);
            if let Some(injected) = injected {
                residual.add(-injected[i]);
                scale.add(injected[i]);
            }
            residual.product(-self.net_yields[i], removals[i]);
            scale.add(populations[i]);
            scale.add(initial[i]);
            scale.product(self.net_yields[i].abs(), removals[i]);
        }
        let value = residual.total();
        admit_balance(n, column, value, scale.total(), self.tolerance)?;
        Ok(value)
    }
}

// Both J/t and K/t^2 become population-time maps after multiplying by
// duration. Their independent removal maps admit the same row identity.
#[allow(clippy::too_many_arguments)]
pub(super) fn scale_population_integral_into(
    n: usize,
    duration_s: f64,
    rates: &[f64],
    reachable: &[bool],
    tolerance: f64,
    src: &[f64],
    dst: &mut Vec<f64>,
    removals: &[f64],
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), DecayError> {
    dst.clear();
    for i in 0..n {
        poll(cancelled)?;
        for j in 0..n {
            let at = i * n + j;
            let coefficient = src[at];
            // Duration is an extensive multiplier just as injected count
            // is for ReactionSourcePlan. Do not amplify vanished or
            // subnormal normalized entries into an apparently resolved J.
            if duration_s > 1.0
                && reachable[at]
                && (coefficient == 0.0 || coefficient.is_subnormal())
            {
                return Err(DecayError::Unrepresentable(
                    "duration may amplify an unrepresented population integral coefficient",
                ));
            }
            let value = duration_s * coefficient;
            if !positive_or_zero(value) || (duration_s > 0.0 && coefficient > 0.0 && value == 0.0) {
                return Err(DecayError::Unrepresentable(
                    "dimensional population integral",
                ));
            }
            dst.push(value);
            // Independently integrated removals must remain consistent
            // with residence where a real removal rate exists. Zero-rate
            // rows keep the source owner's direct positive population map.
            let mut residual = Sum::default();
            residual.add(removals[at]);
            residual.product(-rates[i], value);
            let mut scale = Sum::default();
            scale.add(removals[at]);
            scale.product(rates[i], value);
            admit_balance(i, j, residual.total(), scale.total(), tolerance)?;
        }
    }
    Ok(())
}

fn admit_balance(
    row: usize,
    column: usize,
    residual: f64,
    scale: f64,
    tolerance: f64,
) -> Result<(), DecayError> {
    let allowance = tolerance * scale;
    if !residual.is_finite() || !scale.is_finite() || residual.abs() > allowance {
        Err(DecayError::Balance {
            row,
            column,
            residual,
            allowance,
        })
    } else {
        Ok(())
    }
}

fn restore_diagonals(
    plan: &mut ReactionPlan,
    net_rates: &[f64],
    cyclic: &[bool],
    time: f64,
) -> Result<(), DecayError> {
    for i in 0..plan.nodes {
        if cyclic[i] {
            continue;
        }
        let rate = net_rates[i];
        let exposure = rate * time;
        let population = det::exp(-exposure);
        let count = if plan.rates[i] == 0.0 {
            0.0
        } else if rate == 0.0 {
            plan.rates[i] * time
        } else if exposure.abs() < 0.5 {
            // exprel avoids the inverse of a tiny rate, including a net
            // rate almost cancelled by self-return products.
            let mean = if exposure == 0.0 {
                1.0
            } else {
                -det::expm1(-exposure) / exposure
            };
            (plan.rates[i] * time) * mean
        } else {
            (plan.rates[i] / rate) * -det::expm1(-exposure)
        };
        if !positive_or_zero(population) || !positive_or_zero(count) {
            return Err(DecayError::Unrepresentable(
                "scalar reaction survival or count",
            ));
        }
        plan.transition[i * plan.nodes + i] = population;
        plan.integrated[i * plan.nodes + i] = count;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_tails(
    plan: &mut ReactionPlan,
    production: &[f64],
    net_rates: &[f64],
    cyclic: &[bool],
    order: &mut Vec<usize>,
    taken: &mut Vec<bool>,
    known: &mut Vec<bool>,
    limits: DecayLimits,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<(), DecayError> {
    let n = plan.nodes;
    for i in 0..n {
        if !cyclic[i] {
            plan.tails[i * n + i] = Tail {
                minimum_rate: net_rates[i],
                steps: 0,
                log_weight: 0.0,
            };
        }
    }
    if cyclic.iter().any(|&value| value) {
        return Ok(());
    }
    charge(&mut plan.work, n * n * (n + 1), limits.maximum_work)?;
    order.clear();
    reset_vec(taken, n, false);
    for _ in 0..n {
        poll(cancelled)?;
        let node = (0..n).find(|&i| {
            !taken[i] && (0..n).all(|j| j == i || production[i * n + j] == 0.0 || taken[j])
        });
        let Some(node) = node else {
            return Err(DecayError::Invalid("reaction DAG ordering"));
        };
        taken[node] = true;
        order.push(node);
    }
    for source in 0..n {
        poll(cancelled)?;
        reset_vec(known, n, false);
        known[source] = true;
        for &parent in order.iter() {
            if !known[parent] {
                continue;
            }
            let tail = plan.tails[parent * n + source];
            for daughter in 0..n {
                let at = daughter * n + parent;
                if daughter == parent || production[at] == 0.0 {
                    continue;
                }
                let candidate = Tail {
                    minimum_rate: tail.minimum_rate.min(net_rates[daughter]),
                    steps: tail.steps + 1,
                    log_weight: if net_rates[parent] > 0.0 {
                        tail.log_weight + det::ln(production[at]) - det::ln(net_rates[parent])
                    } else {
                        f64::INFINITY
                    },
                };
                let target = &mut plan.tails[daughter * n + source];
                if known[daughter] {
                    target.minimum_rate = target.minimum_rate.min(candidate.minimum_rate);
                    target.steps = target.steps.max(candidate.steps);
                    // max(a,b)+ln(2) bounds log(exp(a)+exp(b)); an upper
                    // bound is sufficient and does not discard a tiny path.
                    target.log_weight =
                        target.log_weight.max(candidate.log_weight) + core::f64::consts::LN_2;
                } else {
                    *target = candidate;
                }
                known[daughter] = true;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "reaction/tests.rs"]
mod tests;
