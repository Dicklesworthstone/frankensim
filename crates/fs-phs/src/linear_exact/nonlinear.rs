//! Original-energy exponential discrete gradients for a declared quadratic part.
//!
//! Write H(x)=xᵀQx/2+U(x), D=J−R. Over one interval hold f=DG U(x0,x1)
//! and evolve x'=D(Qx+f)+Gu through the existing complete exact linear owner.
//! The endpoint solves that SAME trajectory's implicit equation. Consequently
//! ΔH=∫(Qx+f)·dx and the original R dissipates ∫(Qx+f)ᵀR(Qx+f)dt.
//! This is the exponential discrete-gradient construction of Li and Wu (2016),
//! DOI 10.1137/15M1023257. Q, physical coefficients and state order never change.
//!
//! Only the quadratic propagation is exact. The nonlinear effort is discrete;
//! its heat/output are not the pointwise continuous nonlinear trajectory's
//! heat/output. Smooth convergence and nonlinear/contact temporal resolution
//! still require time refinement. A converged energy account is not an accuracy
//! certificate, uniqueness proof, or permission to ignore an excitation band.

use super::{
    DenseExponentialBudget, LinearSplitBudget, MAX_LINEAR_EXPONENTIAL_BLOCK_DIM, Sum, finite,
    positive_heat::PositiveHeat, prepared::PreparedQuadraticFlow,
    prepared_tones::power::TonePower, prepared_zoh::energetic_scale_into, refuse,
    split_quadratic_with_block_dimension,
};
use crate::{
    PhsError, PortHamiltonian, PreparedStepError, PreparedStepRecord, QuadraticStorage,
    ResistanceWitness, StepRecord, Storage, discrete_gradient_into_unchecked,
    quadratic_midpoint_remainder, storage_energy_change,
};
use fs_la::LuWorkspace;
use fs_math::det;

const MAX_NEWTON: usize = 50;
const MAX_BACKTRACK: usize = 24;
const RELATIVE_RESIDUAL: f64 = 1e-13;

type Feedback<'a> = (usize, &'a mut dyn FnMut(f64, f64) -> Result<f64, PhsError>);

struct Remainder<'a> {
    original: &'a dyn Storage,
    q: &'a [f64],
    exact: bool,
}
impl Storage for Remainder<'_> {
    fn discrete_gradient_rule(&self) -> Option<&dyn crate::ConstitutiveDiscreteGradient> {
        if self.exact { None }
        else { self.original.discrete_gradient_rule().map(|_| self as &dyn crate::ConstitutiveDiscreteGradient) }
    }

    fn hamiltonian(&self, x: &[f64]) -> f64 {
        if self.exact {
            return 0.0;
        }
        self.original.hamiltonian(x) - 0.5 * super::quadratic(self.q, x)
    }
    fn gradient(&self, x: &[f64], out: &mut [f64]) {
        if self.exact {
            out.fill(0.0);
            return;
        }
        self.original.gradient(x, out);
        let n = x.len();
        for i in 0..n {
            out[i] -= (0..n).map(|j| self.q[i * n + j] * x[j]).sum::<f64>();
        }
    }
    fn midpoint_energy_remainder(&self, a: &[f64], b: &[f64], mid: &[f64]) -> Option<f64> {
        if self.exact {
            return Some(0.0);
        }
        // Keep the original constitutive cancellation-stable numerator. A
        // large energy datum must not enter a difference of residual energies.
        Some(
            self.original.midpoint_energy_remainder(a, b, mid)?
                - quadratic_midpoint_remainder(self.q, a, b, mid),
        )
    }
}

impl crate::ConstitutiveDiscreteGradient for Remainder<'_> {
    fn evaluate(&self, a: &[f64], b: &[f64], mid: &[f64], out: &mut [f64]) {
        let Some(rule) = self.original.discrete_gradient_rule() else {
            out.fill(f64::NAN);
            return;
        };
        rule.evaluate(a, b, mid, out);
        super::constitutive::add_quadratic_mean(self.q, a, b, mid, -1.0, out);
    }

    fn end_jacobian_action(
        &self, a: &[f64], b: &[f64], direction: &[f64], out: &mut [f64],
    ) -> bool {
        let Some(rule) = self.original.discrete_gradient_rule() else { return false; };
        if !rule.end_jacobian_action(a, b, direction, out) { return false; }
        super::constitutive::add_quadratic_end_action(self.q, direction, -1.0, out);
        out.iter().all(|value| value.is_finite())
    }
}

mod channels;
#[cfg(test)]
mod channel_tests;

enum Power {
    Held(PositiveHeat),
    Tones(TonePower),
}

#[derive(Clone, Copy)]
struct TonePreparation<'a> {
    frequencies: &'a [f64],
    affine: bool,
    channels: &'a [ResistanceWitness],
}

struct Model {
    system: PortHamiltonian,
    q: Vec<f64>,
    exact: bool,
    dt: f64,
    max_omega_rad_s: f64,
    flow: PreparedQuadraticFlow,
    power: Power,
    channels: Vec<PositiveHeat>,
    sources: usize,
    forward: Vec<f64>,
    inverse: Vec<f64>,
    mean_state: Vec<f64>,
    mean_input: Vec<f64>,
}

struct Evaluation {
    midpoint: Vec<f64>,
    effort: Vec<f64>,
    input: Vec<f64>,
    augmented: Vec<f64>,
    balanced: Vec<f64>,
    endpoint: Vec<f64>,
    integrals: Vec<f64>,
}
struct Scratch {
    x: Vec<f64>,
    trial: Vec<f64>,
    residual: Vec<f64>,
    plus: Vec<f64>,
    minus: Vec<f64>,
    delta: Vec<f64>,
    jacobian: Vec<f64>,
    output: Vec<f64>,
    effort: Vec<f64>,
    derivative: Vec<f64>,
    heat_coordinates: Vec<f64>,
    heat: Vec<f64>,
    lu: LuWorkspace,
    evaluation: Evaluation,
}

/// Prepared original-energy nonlinear evolution with an exact quadratic block.
///
/// All original coordinates, including zero-Q directions and material memory,
/// remain present. Cold preparation reuses the existing exponential and positive
/// heat owners. A bounded central-difference Newton solve uses invertible energy
/// coordinates and the existing allocation-free LU workspace. The nonlinear
/// residual, callback, original storage and independent positive loss account
/// must all pass before any caller output is published.
///
/// Warm calls allocate nothing in this owner; storage and feedback callbacks
/// must themselves be read-only and allocation-free for that guarantee. No
/// physical accepted history is stored here. The work cap bounds Newton updates,
/// not nonlinear temporal error. Dense admission covers the actual 2*n+m+1
/// propagation and 2*n positive-heat coordinates; no doubled propagation block
/// or additional eigendecomposition is reserved for held nonlinear efforts.
pub struct PreparedNonlinearZoh {
    model: Model,
    scratch: Scratch,
    max_iterations: usize,
}

impl PreparedNonlinearZoh {
    /// Whether complete state/port dimensions fit this owner's reference caps.
    ///
    /// This checks only nonzero state dimension and overflow-safe sizes of the
    /// actual propagation (2*n+m+1) and positive-heat (2*n) matrices. It does not
    /// admit storage, J/R/G, caller budgets, finite clocks, or nonlinear accuracy;
    /// preparation and stepping retain all of their independent checks.
    pub fn fits_reference_capacity(state_dim: usize, port_dim: usize) -> bool {
        if state_dim == 0 {
            return false;
        }
        let Some(heat_dimension) = state_dim.checked_mul(2) else {
            return false;
        };
        let Some(dimension) = heat_dimension
            .checked_add(port_dim)
            .and_then(|d| d.checked_add(1))
        else {
            return false;
        };
        heat_dimension <= MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
            && dimension <= MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
    }

    /// Prepare a finite positive clock and the original explicitly declared Q.
    /// Missing decompositions, unchanged dense limits and nonfinite caches refuse.
    pub fn new_owned(
        system: PortHamiltonian,
        dt: f64,
        budget: LinearSplitBudget,
    ) -> Result<Self, PhsError> {
        Self::prepare_owned(
            system, dt, budget, None, &[],
            DenseExponentialBudget {
                max_dimension: MAX_LINEAR_EXPONENTIAL_BLOCK_DIM,
                max_dense_bytes: usize::MAX,
                max_multiply_terms: u64::MAX,
            },
            &mut || false,
        ).map_err(uncancelled)
    }

    fn prepare_owned(
        system: PortHamiltonian,
        dt: f64,
        budget: LinearSplitBudget,
        tones: Option<TonePreparation<'_>>,
        held_channels: &[ResistanceWitness],
        dense_budget: DenseExponentialBudget,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, PreparedStepError> {
        poll(cancelled)?;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(refuse(
                "exponential discrete gradient requires a positive finite clock",
            ).into());
        }
        let (n, m) = (system.n, system.m);
        let sources = if let Some(tones) = tones {
            m.checked_mul(tones.frequencies.len())
                .and_then(|v| v.checked_mul(if tones.affine { 4 } else { 2 }))
                .ok_or_else(|| refuse("nonlinear tone source dimension"))?
        } else { m };
        let held = m
            .checked_add(n)
            .ok_or_else(|| refuse("nonlinear held-force dimension"))?;
        let dimension = n
            .checked_mul(2)
            .and_then(|d| d.checked_add(sources))
            .and_then(|d| d.checked_add(1))
            .ok_or_else(|| refuse("nonlinear complete dimension"))?;
        let heat_dimension = if tones.is_some() {
            n.checked_add(n.max(m)).and_then(|d| d.checked_add(sources))
                .ok_or_else(|| refuse("nonlinear tone power dimension"))?
        } else { 2 * n };
        if n == 0 || dimension > MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
            || heat_dimension > MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        {
            return Err(refuse(
                "nonlinear complete operator exceeds existing exponential capacity",
            ).into());
        }
        let split = split_quadratic_with_block_dimension(&system, budget, dimension)?;
        let max_omega_rad_s = split
            .angular_frequencies_rad_s()
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let q = split.quadratic_matrix().to_vec();
        let exact = split.is_exact_quadratic();
        // This is the declared quadratic block, not a replacement physical
        // storage. Extra inputs are the ORIGINAL D*f, held only for this solve.
        let mut g = vec![0.0; n * held];
        for i in 0..n {
            g[i * held..i * held + m].copy_from_slice(&system.g[i * m..(i + 1) * m]);
            for j in 0..n {
                g[i * held + m + j] = system.j[i * n + j] - system.r[i * n + j];
            }
        }
        if !finite(&g) {
            return Err(refuse("nonlinear held-force map is nonfinite").into());
        }
        let shadow = PortHamiltonian {
            n,
            m: held,
            j: system.j.to_vec().into(),
            r: system.r.to_vec().into(),
            g,
            storage: Box::new(QuadraticStorage::admitted(q.clone(), n)),
            resistance_witness: system.resistance_witness.clone(),
        };
        // The shadow changes only held-input columns and declares Q exact.
        // Its J/R/Q, coordinates and spectral data are identical to the
        // admitted original. Rebind that split instead of recomputing its
        // eigensystems or reserving an unused doubled propagation block.
        let mut shadow_split = split.clone();
        shadow_split.m = held;
        shadow_split.g = shadow.g.clone();
        shadow_split.quadratic.exact = true;
        let outputs: Vec<Vec<f64>> = (0..m)
            .map(|p| {
                (0..n)
                    .map(|j| crate::port_output_component(&system.g, m, p, |i| q[i * n + j]))
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<_>>()
            .ok_or_else(|| refuse("nonlinear original output map is unrepresentable"))?;
        let flow = if let Some(tones) = tones {
            PreparedQuadraticFlow::new_mixed_tones_controlled(
                &shadow, &shadow_split, dt, tones.frequencies, tones.affine, m, &outputs,
                dense_budget, &mut *cancelled,
            )?
        } else {
            PreparedQuadraticFlow::new_controlled(
                &shadow, &shadow_split, dt, &[], &outputs, dense_budget, &mut *cancelled,
            )?
        };
        let mut mean_state = Vec::with_capacity(m * n);
        let mut mean_input = Vec::with_capacity(m * held);
        if tones.is_none() {
            for p in 0..m {
                let (x, u) = flow.linear_integral_map(p)?;
                mean_state.extend(x.into_iter().map(|v| v / dt));
                mean_input.extend(u.into_iter().map(|v| v / dt));
            }
        }
        if !finite(&mean_state) || !finite(&mean_input) {
            return Err(refuse("nonlinear mean-output relation is nonfinite").into());
        }
        let power = if let Some(tones) = tones {
            Power::Tones(TonePower::new(
                &system, &split, tones.frequencies, &flow.source_scales()[..sources],
                dt, tones.affine, tones.channels, cancelled,
            )?)
        } else {
            Power::Held(PositiveHeat::new(&system, &split, dt, &system.r)?)
        };
        let channels = channels::prepare(
            &system, &split, dt, held_channels, cancelled,
        )?;
        let heat_coordinate_len = match &power {
            Power::Held(_) => heat_dimension,
            Power::Tones(power) => power.coordinate_len(),
        };
        let mut forward = vec![0.0; n * n];
        let mut inverse = vec![0.0; n * n];
        for i in 0..n {
            let scale = split.coordinate_scale(i);
            forward[i * n + i] = scale;
            inverse[i * n + i] = 1.0 / scale;
        }
        poll(cancelled)?;
        Ok(Self {
            model: Model {
                system,
                q,
                exact,
                dt,
                max_omega_rad_s,
                flow,
                power,
                channels,
                sources,
                forward,
                inverse,
                mean_state,
                mean_input,
            },
            scratch: Scratch {
                x: vec![0.0; n],
                trial: vec![0.0; n],
                residual: vec![0.0; n],
                plus: vec![0.0; n],
                minus: vec![0.0; n],
                delta: vec![0.0; n],
                jacobian: vec![0.0; n * n],
                output: vec![0.0; m],
                effort: vec![0.0; n],
                derivative: vec![0.0; n],
                heat_coordinates: vec![0.0; heat_coordinate_len],
                heat: vec![0.0; 1 + tones.map_or(held_channels.len(), |t| t.channels.len())],
                lu: LuWorkspace::new(n).map_err(|_| refuse("nonlinear LU capacity"))?,
                evaluation: Evaluation {
                    midpoint: vec![0.0; n],
                    effort: vec![0.0; n],
                    input: vec![0.0; sources + n],
                    augmented: vec![0.0; dimension],
                    balanced: vec![0.0; n],
                    endpoint: vec![0.0; n],
                    integrals: vec![0.0; m],
                },
            },
            max_iterations: MAX_NEWTON,
        })
    }

    pub fn system(&self) -> &PortHamiltonian {
        &self.model.system
    }
    pub fn duration(&self) -> f64 {
        self.model.dt
    }
    /// Largest oscillatory angular frequency of the admitted quadratic block [rad/s].
    pub const fn max_linear_angular_frequency_rad_s(&self) -> f64 {
        self.model.max_omega_rad_s
    }

    /// Bound nonlinear work; zero admits only an already resolved predictor.
    /// This changes no convergence threshold or physical coefficient.
    pub fn set_max_iterations(&mut self, limit: usize) -> Result<(), PhsError> {
        if limit > MAX_NEWTON {
            return Err(refuse("nonlinear Newton budget exceeds reference cap"));
        }
        self.max_iterations = limit;
        Ok(())
    }

    pub fn step(&mut self, initial: &[f64], input: &[f64]) -> Result<StepRecord, PhsError> {
        let mut x = vec![0.0; self.model.system.n];
        let mut y = vec![0.0; self.model.system.m];
        let record = self.step_into(initial, input, &mut x, &mut y)?;
        Ok(StepRecord {
            x,
            y,
            delta_h: record.delta_h,
            dissipated: record.dissipated,
            supplied: record.supplied,
            newton_iters: record.newton_iters,
            solver_residual: record.solver_residual,
            solver_certificate: record.solver_certificate,
        })
    }

    pub fn step_into(
        &mut self,
        initial: &[f64],
        input: &[f64],
        next: &mut [f64],
        mean_output: &mut [f64],
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_into_controlled(initial, input, next, mean_output, || false)
            .map_err(uncancelled)
    }

    /// Poll before Newton updates, Jacobian columns, line-search trials and
    /// final publication. Refusal or cancellation leaves both outputs intact.
    pub fn step_into_controlled(
        &mut self,
        initial: &[f64],
        input: &[f64],
        next: &mut [f64],
        mean_output: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        admit_outputs(&self.model, next, mean_output)?;
        let record = solve(
            &self.model,
            &mut self.scratch,
            self.max_iterations,
            initial,
            input,
            &mut None,
            &mut cancelled,
        )?;
        poll(&mut cancelled)?;
        next.copy_from_slice(&self.scratch.x);
        mean_output.copy_from_slice(&self.scratch.output);
        Ok(record)
    }

    /// Close one original input against its SAME-interval mean output on every
    /// nonlinear endpoint trial. `feedback(free,beta)` returns a held input u
    /// for y_bar=free+beta*u; all other external inputs retain their meaning.
    /// The selected input slot is published with state/output only on success.
    /// The final successful feedback call belongs to the accepted candidate;
    /// the callback must not itself commit physical state during trial solves.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_port_into(
        &mut self,
        initial: &[f64],
        input: &mut [f64],
        port: usize,
        next: &mut [f64],
        mean_output: &mut [f64],
        feedback: impl FnMut(f64, f64) -> Result<f64, PhsError>,
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_with_port_into_controlled(
            initial,
            input,
            port,
            next,
            mean_output,
            feedback,
            || false,
        )
        .map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_with_port_into_controlled(
        &mut self,
        initial: &[f64],
        input: &mut [f64],
        port: usize,
        next: &mut [f64],
        mean_output: &mut [f64],
        mut feedback: impl FnMut(f64, f64) -> Result<f64, PhsError>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        if port >= self.model.system.m {
            return Err(PhsError::BadPortPairing.into());
        }
        admit_outputs(&self.model, next, mean_output)?;
        let record = solve(
            &self.model,
            &mut self.scratch,
            self.max_iterations,
            initial,
            input,
            &mut Some((port, &mut feedback)),
            &mut cancelled,
        )?;
        poll(&mut cancelled)?;
        next.copy_from_slice(&self.scratch.x);
        mean_output.copy_from_slice(&self.scratch.output);
        input[port] = self.scratch.evaluation.input[port];
        Ok(record)
    }
}

/// Continuous prescribed tones with the original nonlinear storage retained.
///
/// Each port receives `sum(cosine[k]*cos(omega[k]*t) + sine[k]*sin(omega[k]*t))`
/// over the prepared interval. Coefficients are port-major in the original
/// caller frequency order; zero frequency is DC and repeated frequencies are
/// combined without discarding their low-order sum. Source phase belongs to
/// the caller and advances only after an accepted step.
///
/// The same exponential discrete-gradient solve as [`PreparedNonlinearZoh`]
/// holds the nonlinear remainder effort, while the quadratic block and every
/// prescribed tone evolve continuously. Original source work and positive
/// resistance heat use independent cached factors of that SAME trajectory.
/// Only the quadratic limit reproduces the exact continuous physical trajectory;
/// generated harmonics and nonlinear temporal error still require refinement.
///
/// Preparation retains `2*m*K+n` source coordinates for K distinct frequencies;
/// affine-envelope plans use `4*m*K+n`. The nonlinear effort still occupies one
/// held coordinate per state. Optional original resistance channels are
/// integrated on the same trajectory and need not form a partition of R.
/// Warm calls allocate nothing, perform no exponentials/trigonometry, and use
/// the existing bounded nonlinear Newton and transactional publication.
pub struct PreparedNonlinearTones {
    inner: PreparedNonlinearZoh,
    affine: bool,
    frequencies: Vec<f64>,
    mapping: Vec<usize>,
    phase: Vec<(f64, f64)>,
    input: Vec<f64>,
    sums: Vec<Sum>,
}

impl PreparedNonlinearTones {
    /// Check the complete propagation, original heat and original work sizes.
    /// `distinct_tones` counts distinct frequencies, including explicit DC.
    /// Physical admission and caller byte/work budgets remain separate checks.
    pub fn fits_reference_capacity(n: usize, m: usize, distinct_tones: usize) -> bool {
        tone_dimensions(n, m, distinct_tones, false).is_some_and(|(_, flow, power)| {
            flow.max(power) <= MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        })
    }

    /// The same complete capacity check with four envelope/carrier coordinates.
    pub fn fits_affine_reference_capacity(n: usize, m: usize, distinct_tones: usize) -> bool {
        tone_dimensions(n, m, distinct_tones, true).is_some_and(|(_, flow, power)| {
            flow.max(power) <= MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        })
    }

    pub fn new_owned(
        system: PortHamiltonian,
        frequencies: &[f64],
        duration: f64,
        split_budget: LinearSplitBudget,
        dense_budget: DenseExponentialBudget,
    ) -> Result<Self, PhsError> {
        Self::new_owned_controlled(
            system, frequencies, duration, split_budget, dense_budget, || false,
        ).map_err(uncancelled)
    }

    /// Cooperative cancellation during the existing bounded cold owners.
    pub fn new_owned_controlled(
        system: PortHamiltonian,
        frequencies: &[f64],
        duration: f64,
        split_budget: LinearSplitBudget,
        dense_budget: DenseExponentialBudget,
        cancelled: impl FnMut() -> bool,
    ) -> Result<Self, PreparedStepError> {
        Self::new_owned_with_resistance_channels_controlled(
            system, frequencies, duration, split_budget, dense_budget, &[], cancelled,
        )
    }

    /// Independently integrate each declared original resistance square.
    /// Channels may overlap; the complete original R still owns total heat.
    pub fn new_owned_with_resistance_channels(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
        channels: &[ResistanceWitness],
    ) -> Result<Self, PhsError> {
        Self::new_owned_with_resistance_channels_controlled(
            system, frequencies, duration, split_budget, dense_budget, channels, || false,
        ).map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_owned_with_resistance_channels_controlled(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
        channels: &[ResistanceWitness], mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, PreparedStepError> {
        Self::prepare(
            system, frequencies, duration, split_budget, dense_budget, channels,
            false, &mut cancelled,
        )
    }

    /// Continuous affine cosine/sine envelopes, in the interval-start carrier
    /// basis. The end coefficients advance through the ordinary phase helper.
    pub fn new_owned_affine(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
    ) -> Result<Self, PhsError> {
        Self::new_owned_affine_with_resistance_channels(
            system, frequencies, duration, split_budget, dense_budget, &[],
        )
    }

    pub fn new_owned_affine_with_resistance_channels(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
        channels: &[ResistanceWitness],
    ) -> Result<Self, PhsError> {
        Self::new_owned_affine_with_resistance_channels_controlled(
            system, frequencies, duration, split_budget, dense_budget, channels, || false,
        ).map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_owned_affine_with_resistance_channels_controlled(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
        channels: &[ResistanceWitness], mut cancelled: impl FnMut() -> bool,
    ) -> Result<Self, PreparedStepError> {
        Self::prepare(
            system, frequencies, duration, split_budget, dense_budget, channels,
            true, &mut cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        system: PortHamiltonian, frequencies: &[f64], duration: f64,
        split_budget: LinearSplitBudget, dense_budget: DenseExponentialBudget,
        channels: &[ResistanceWitness], affine: bool, cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, PreparedStepError> {
        poll(cancelled)?;
        let count = admit_tones(
            &system, frequencies, duration, split_budget, dense_budget, affine, channels,
        )?;
        let mut unique = Vec::with_capacity(count);
        let mut mapping = Vec::with_capacity(frequencies.len());
        for &omega in frequencies {
            poll(cancelled)?;
            let index = unique.iter().position(|&old| old == omega).unwrap_or_else(|| {
                unique.push(omega);
                unique.len() - 1
            });
            mapping.push(index);
        }
        let inner = PreparedNonlinearZoh::prepare_owned(
            system, duration, split_budget,
            Some(TonePreparation { frequencies: &unique, affine, channels }), &[],
            dense_budget, cancelled,
        )?;
        let phase = unique.iter().map(|omega| det::sin_cos(omega * duration)).collect();
        let sources = inner.model.sources;
        poll(cancelled)?;
        Ok(Self {
            inner, affine, frequencies: frequencies.to_vec(), mapping, phase,
            input: vec![0.0; sources], sums: vec![Sum::default(); sources],
        })
    }

    pub fn system(&self) -> &PortHamiltonian { self.inner.system() }
    pub fn duration(&self) -> f64 { self.inner.duration() }
    pub fn state_dim(&self) -> usize { self.system().n }
    pub fn port_dim(&self) -> usize { self.system().m }
    pub fn tone_count(&self) -> usize { self.frequencies.len() }
    pub fn angular_frequencies_rad_s(&self) -> &[f64] { &self.frequencies }
    /// Whether this owner requires affine endpoint coefficients.
    pub fn is_affine(&self) -> bool { self.affine }
    /// Number of additional original resistance observations, excluding total R.
    pub fn resistance_channel_count(&self) -> usize { self.inner.scratch.heat.len() - 1 }

    /// The same bounded endpoint-solve budget as the held-input owner.
    pub fn set_max_iterations(&mut self, limit: usize) -> Result<(), PhsError> {
        self.inner.set_max_iterations(limit)
    }

    /// Advance one original tone after accepting the physical interval.
    pub fn advance_force_phase(
        &self, tone: usize, cosine: f64, sine: f64,
    ) -> Result<(f64, f64), PhsError> {
        let &index = self.mapping.get(tone)
            .ok_or_else(|| refuse("nonlinear tone phase index"))?;
        let (sn, cs) = self.phase[index];
        let next = (
            Sum::dot(&[cs, sn], &[cosine, sine]).and_then(Sum::value),
            Sum::dot(&[cs, -sn], &[sine, cosine]).and_then(Sum::value),
        );
        match next {
            (Some(c), Some(s)) => Ok((c, s)),
            _ => Err(refuse("nonlinear tone phase rotation is unrepresentable")),
        }
    }

    pub fn step(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
    ) -> Result<StepRecord, PhsError> {
        let mut x = vec![0.0; self.state_dim()];
        let mut y = vec![0.0; self.port_dim()];
        let record = self.step_into(initial, cosine, sine, &mut x, &mut y)?;
        Ok(StepRecord {
            x, y, delta_h: record.delta_h, dissipated: record.dissipated,
            supplied: record.supplied, newton_iters: record.newton_iters,
            solver_residual: record.solver_residual,
            solver_certificate: record.solver_certificate,
        })
    }

    /// Publish complete state and mean physical outputs only after the original
    /// storage/work/positive-heat gate passes. Caller source phase is unchanged.
    pub fn step_into(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
        next: &mut [f64], mean_output: &mut [f64],
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_into_controlled(initial, cosine, sine, next, mean_output, || false)
            .map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_into_controlled(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
        next: &mut [f64], mean_output: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_impl(initial, cosine, sine, None, next, mean_output, None, &mut cancelled)
    }

    /// State, mean output and every original channel heat publish together.
    #[allow(clippy::too_many_arguments)]
    pub fn step_observed_into(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
        next: &mut [f64], mean_output: &mut [f64], channel_heat: &mut [f64],
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_observed_into_controlled(
            initial, cosine, sine, next, mean_output, channel_heat, || false,
        ).map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_observed_into_controlled(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
        next: &mut [f64], mean_output: &mut [f64], channel_heat: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_impl(
            initial, cosine, sine, None, next, mean_output, Some(channel_heat), &mut cancelled,
        )
    }

    /// Apply `c(t)=c0+(t/h)*(c1-c0)` and `s(t)=s0+(t/h)*(s1-s0)` to the
    /// continuous carrier. All endpoints use the SAME interval-start phase.
    /// Rotate END coefficients only after accepting the step. This requires
    /// affine preparation and adds no warm allocations or sampled forcing.
    #[allow(clippy::too_many_arguments)]
    pub fn step_affine_into(
        &mut self, initial: &[f64], cosine_start: &[f64], sine_start: &[f64],
        cosine_end: &[f64], sine_end: &[f64], next: &mut [f64], mean_output: &mut [f64],
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_affine_into_controlled(
            initial, cosine_start, sine_start, cosine_end, sine_end,
            next, mean_output, || false,
        ).map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_affine_into_controlled(
        &mut self, initial: &[f64], cosine_start: &[f64], sine_start: &[f64],
        cosine_end: &[f64], sine_end: &[f64], next: &mut [f64], mean_output: &mut [f64],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_impl(
            initial, cosine_start, sine_start, Some((cosine_end, sine_end)),
            next, mean_output, None, &mut cancelled,
        )
    }

    /// Integrate the original resistance channels on the accepted nonlinear
    /// affine-source trajectory. No channel is inferred from an energy remainder.
    #[allow(clippy::too_many_arguments)]
    pub fn step_affine_observed_into(
        &mut self, initial: &[f64], cosine_start: &[f64], sine_start: &[f64],
        cosine_end: &[f64], sine_end: &[f64], next: &mut [f64], mean_output: &mut [f64],
        channel_heat: &mut [f64],
    ) -> Result<PreparedStepRecord, PhsError> {
        self.step_affine_observed_into_controlled(
            initial, cosine_start, sine_start, cosine_end, sine_end,
            next, mean_output, channel_heat, || false,
        ).map_err(uncancelled)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_affine_observed_into_controlled(
        &mut self, initial: &[f64], cosine_start: &[f64], sine_start: &[f64],
        cosine_end: &[f64], sine_end: &[f64], next: &mut [f64], mean_output: &mut [f64],
        channel_heat: &mut [f64], mut cancelled: impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        self.step_impl(
            initial, cosine_start, sine_start, Some((cosine_end, sine_end)),
            next, mean_output, Some(channel_heat), &mut cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn step_impl(
        &mut self, initial: &[f64], cosine: &[f64], sine: &[f64],
        end: Option<(&[f64], &[f64])>, next: &mut [f64], mean_output: &mut [f64],
        channel_heat: Option<&mut [f64]>, cancelled: &mut impl FnMut() -> bool,
    ) -> Result<PreparedStepRecord, PreparedStepError> {
        poll(cancelled)?;
        admit_outputs(&self.inner.model, next, mean_output)?;
        if channel_heat.as_ref().is_some_and(|out| out.len() != self.resistance_channel_count()) {
            return Err(refuse("nonlinear tone channel output extent").into());
        }
        let k = self.tone_count();
        let m = self.port_dim();
        if self.affine != end.is_some() || cosine.len() != m * k || sine.len() != m * k
            || !finite(cosine) || !finite(sine)
            || end.is_some_and(|(c, s)| c.len() != m * k || s.len() != m * k
                || !finite(c) || !finite(s))
        {
            return Err(refuse("nonlinear tones require the prepared finite source layout").into());
        }
        self.sums.fill(Sum::default());
        let stride = if self.affine { 4 } else { 2 };
        for p in 0..m {
            poll(cancelled)?;
            for (source, &target) in self.mapping.iter().enumerate() {
                let at = p * k + source;
                let index = stride * (p * self.phase.len() + target);
                self.sums[index].product(1.0, cosine[at])
                    .and_then(|()| self.sums[index + 1].product(1.0, sine[at]))
                    .ok_or_else(|| refuse("combined nonlinear tone is unrepresentable"))?;
                if let Some((cosine_end, sine_end)) = end {
                    self.sums[index + 2].product(1.0, cosine_end[at])
                        .and_then(|()| self.sums[index + 3].product(1.0, sine_end[at]))
                        .ok_or_else(|| refuse("combined nonlinear tone endpoint is unrepresentable"))?;
                }
            }
        }
        if self.affine {
            // Coalesce complete endpoints before subtracting. Per-source
            // differences would erase weak ramps among cancelling strong tones.
            for source in self.sums.chunks_exact_mut(4) {
                let (cosine_start, sine_start) = (source[0], source[1]);
                source[2].add_scaled(cosine_start, -1.0)
                    .and_then(|()| source[3].add_scaled(sine_start, -1.0))
                    .ok_or_else(|| refuse("nonlinear tone envelope delta is unrepresentable"))?;
            }
        }
        for (input, sum) in self.input.iter_mut().zip(&self.sums) {
            *input = sum.value().ok_or_else(|| refuse("combined nonlinear tone is nonfinite"))?;
        }
        let record = solve(
            &self.inner.model, &mut self.inner.scratch, self.inner.max_iterations,
            initial, &self.input, &mut None, cancelled,
        )?;
        poll(cancelled)?;
        next.copy_from_slice(&self.inner.scratch.x);
        mean_output.copy_from_slice(&self.inner.scratch.output);
        if let Some(out) = channel_heat { out.copy_from_slice(&self.inner.scratch.heat[1..]); }
        Ok(record)
    }
}

fn tone_dimensions(n: usize, m: usize, tones: usize, affine: bool) -> Option<(usize, usize, usize)> {
    if n == 0 || m == 0 || tones == 0 { return None; }
    let sources = m.checked_mul(tones)?.checked_mul(if affine { 4 } else { 2 })?;
    let flow = n.checked_mul(2)?.checked_add(sources)?.checked_add(1)?;
    let power = n.checked_add(n.max(m))?.checked_add(sources)?;
    Some((sources, flow, power))
}

fn admit_tones(
    system: &PortHamiltonian, frequencies: &[f64], dt: f64,
    split: LinearSplitBudget, budget: DenseExponentialBudget,
    affine: bool, channels: &[ResistanceWitness],
) -> Result<usize, PhsError> {
    let (n, m) = (system.n, system.m);
    if !dt.is_finite() || dt <= 0.0 || (affine && !(1.0 / dt).is_finite()) || frequencies.is_empty()
        || frequencies.iter().any(|w| !w.is_finite() || *w < 0.0 || !(w * dt).is_finite())
    {
        return Err(refuse("nonlinear tones require finite frequencies and a positive clock"));
    }
    // Count actual oscillators without allocating before dimension admission.
    let distinct = frequencies.iter().enumerate()
        .filter(|(i, w)| !frequencies[..*i].contains(w)).count();
    let (sources, flow, power) = tone_dimensions(n, m, distinct, affine)
        .ok_or_else(|| refuse("nonlinear tone complete dimensions overflow or are empty"))?;
    if n > split.max_modes || flow.max(power) > MAX_LINEAR_EXPONENTIAL_BLOCK_DIM
        || flow.max(power) > budget.max_dimension
    {
        return Err(refuse("nonlinear tone state/source/work/heat dimensions exceed budget"));
    }
    let (f, d, c) = (flow as u128, power as u128, channels.len() as u128);
    let bytes = 8 * (f * f * (2 * m as u128 + 25) + (80 + c) * d * d
        + (8 + c) * (n * n) as u128 + c)
        + 128 * (n as u128 + m as u128 + sources as u128 + frequencies.len() as u128 + c);
    let work = 224 * f * f * f * m as u128 + 2048 * d * d * d * (c + 2);
    if bytes > budget.max_dense_bytes as u128 || work > budget.max_multiply_terms as u128 {
        return Err(refuse("nonlinear tone complete caches exceed explicit byte/work budget"));
    }
    if channels.iter().any(|w| w.matrix.len() != n * n || w.root.len() != n * n
        || !finite(&w.matrix) || !finite(&w.root))
    {
        return Err(refuse("nonlinear tone channel witness must match the original state"));
    }
    Ok(distinct)
}

fn uncancelled(error: PreparedStepError) -> PhsError {
    match error {
        PreparedStepError::Solver(error) => error,
        PreparedStepError::Cancelled => refuse("uncancelled nonlinear propagation interrupted"),
    }
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), PreparedStepError> {
    if cancelled() {
        Err(PreparedStepError::Cancelled)
    } else {
        Ok(())
    }
}
fn admit_outputs(model: &Model, next: &[f64], output: &[f64]) -> Result<(), PhsError> {
    if next.len() != model.system.n || output.len() != model.system.m {
        return Err(refuse(
            "nonlinear output buffers require the complete state and ports",
        ));
    }
    Ok(())
}

fn norm(values: &[f64]) -> Result<f64, PhsError> {
    if !finite(values) {
        return Err(refuse("nonlinear candidate is nonfinite"));
    }
    Ok(values.iter().fold(0.0_f64, |a, v| a.max(v.abs())))
}
fn balanced_scale(model: &Model, x: &[f64]) -> f64 {
    let n = model.system.n;
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| model.forward[i * n + j] * x[j])
                .sum::<f64>()
                .abs()
        })
        .fold(f64::MIN_POSITIVE, f64::max)
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    model: &Model,
    e: &mut Evaluation,
    initial: &[f64],
    candidate: &[f64],
    input: &[f64],
    feedback: &mut Option<Feedback<'_>>,
    residual: &mut [f64],
) -> Result<f64, PhsError> {
    let (n, m) = (model.system.n, model.system.m);
    let held = n + m;
    norm(candidate)?;
    discrete_gradient_into_unchecked(
        &Remainder {
            original: model.system.storage.as_ref(),
            q: &model.q,
            exact: model.exact,
        },
        initial,
        candidate,
        &mut e.midpoint,
        &mut e.effort,
    );
    norm(&e.effort)?;
    e.input[..model.sources].copy_from_slice(input);
    e.input[model.sources..].copy_from_slice(&e.effort);
    if let Some((port, callback)) = feedback.as_mut() {
        let state_row = &model.mean_state[*port * n..(*port + 1) * n];
        let input_row = &model.mean_input[*port * held..(*port + 1) * held];
        let free = state_row
            .iter()
            .zip(initial)
            .map(|(a, x)| a * x)
            .sum::<f64>()
            + input_row
                .iter()
                .zip(&e.input)
                .enumerate()
                .filter(|(p, _)| *p != *port)
                .map(|(_, (a, u))| a * u)
                .sum::<f64>()
            + (0..n)
                .map(|i| model.system.g[i * m + *port] * e.effort[i])
                .sum::<f64>();
        if !free.is_finite() {
            return Err(refuse("nonlinear free mean output is nonfinite"));
        }
        e.input[*port] = callback(free, input_row[*port])?;
        if !e.input[*port].is_finite() {
            return Err(refuse("nonlinear feedback returned nonfinite input"));
        }
    }
    model.flow.evaluate_into(
        initial,
        &e.input,
        &mut e.augmented,
        &mut e.balanced,
        &mut e.endpoint,
        &mut e.integrals,
    )?;
    for i in 0..n {
        residual[i] = (0..n)
            .map(|j| model.forward[i * n + j] * (candidate[j] - e.endpoint[j]))
            .sum();
    }
    norm(residual)
}

#[allow(clippy::too_many_arguments)]
fn solve(
    model: &Model,
    s: &mut Scratch,
    max_iterations: usize,
    initial: &[f64],
    input: &[f64],
    feedback: &mut Option<Feedback<'_>>,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PreparedStepRecord, PreparedStepError> {
    poll(cancelled)?;
    let (n, m) = (model.system.n, model.system.m);
    let selected = feedback.as_ref().map(|(port, _)| *port);
    if initial.len() != n
        || input.len() != model.sources
        || !finite(initial)
        || input
            .iter()
            .enumerate()
            .any(|(p, u)| Some(p) != selected && !u.is_finite())
        || !model.system.hamiltonian(initial).is_finite()
    {
        return Err(
            refuse("nonlinear step requires complete finite state and prepared sources").into(),
        );
    }
    // The held initial nonlinear effort is only a predictor. Even zero Newton
    // updates require re-evaluation of the implicit endpoint equation.
    s.x.copy_from_slice(initial);
    evaluate(
        model,
        &mut s.evaluation,
        initial,
        &s.x,
        input,
        feedback,
        &mut s.residual,
    )?;
    s.x.copy_from_slice(&s.evaluation.endpoint);
    let initial_scale = balanced_scale(model, initial);
    let mut iterations = 0;
    let solver_residual = loop {
        poll(cancelled)?;
        let rnorm = evaluate(
            model,
            &mut s.evaluation,
            initial,
            &s.x,
            input,
            feedback,
            &mut s.residual,
        )?;
        let scale = initial_scale
            .max(balanced_scale(model, &s.x))
            .max(balanced_scale(model, &s.evaluation.endpoint));
        if !scale.is_finite() {
            return Err(refuse("nonlinear residual scale is nonfinite").into());
        }
        let target = RELATIVE_RESIDUAL * scale;
        if rnorm <= target {
            break rnorm;
        }
        if iterations >= max_iterations {
            return Err(PhsError::NewtonStalled { residual: rnorm }.into());
        }
        for col in 0..n {
            poll(cancelled)?;
            let h = 1e-6 * scale.max(rnorm);
            if !h.is_finite() || h <= 0.0 {
                return Err(refuse("nonlinear Jacobian increment").into());
            }
            let mut increment = h;
            let mut accepted = false;
            for _ in 0..=12 {
                poll(cancelled)?;
                for i in 0..n {
                    s.trial[i] = s.x[i] + increment * model.inverse[i * n + col];
                }
                let plus = evaluate(
                    model,
                    &mut s.evaluation,
                    initial,
                    &s.trial,
                    input,
                    feedback,
                    &mut s.plus,
                );
                for i in 0..n {
                    s.trial[i] = s.x[i] - increment * model.inverse[i * n + col];
                }
                let minus = evaluate(
                    model,
                    &mut s.evaluation,
                    initial,
                    &s.trial,
                    input,
                    feedback,
                    &mut s.minus,
                );
                if plus.is_ok() && minus.is_ok() {
                    accepted = true;
                    break;
                }
                increment *= 0.5;
            }
            if !accepted {
                return Err(
                    refuse("nonlinear Jacobian has no finite two-sided neighborhood").into(),
                );
            }
            for row in 0..n {
                s.jacobian[row * n + col] = (s.plus[row] - s.minus[row]) / (2.0 * increment);
            }
        }
        s.lu.solve_into(&s.jacobian, &s.residual, &mut s.delta)
            .map_err(|_| PhsError::NewtonStalled { residual: rnorm })?;
        let mut fraction = 1.0;
        let mut accepted = false;
        for _ in 0..=MAX_BACKTRACK {
            poll(cancelled)?;
            for i in 0..n {
                let correction = (0..n)
                    .map(|j| model.inverse[i * n + j] * s.delta[j])
                    .sum::<f64>();
                s.trial[i] = s.x[i] - fraction * correction;
            }
            if let Ok(next_norm) = evaluate(
                model,
                &mut s.evaluation,
                initial,
                &s.trial,
                input,
                feedback,
                &mut s.plus,
            ) {
                if next_norm < rnorm || next_norm <= target {
                    s.x.copy_from_slice(&s.trial);
                    accepted = true;
                    break;
                }
            }
            fraction *= 0.5;
        }
        if !accepted {
            return Err(PhsError::NewtonStalled { residual: rnorm }.into());
        }
        iterations += 1;
    };
    // evaluate above is the FINAL callback at the accepted endpoint. Its fbar,
    // physical sources and exact trajectory integrals stay paired through accounting.
    for i in 0..n {
        let mut effort = Sum::dot(&model.q[i * n..(i + 1) * n], initial)
            .ok_or_else(|| refuse("nonlinear initial quadratic effort is unrepresentable"))?;
        effort.product(1.0, s.evaluation.effort[i])
            .ok_or_else(|| refuse("nonlinear complete initial effort is unrepresentable"))?;
        s.effort[i] = effort.value()
            .ok_or_else(|| refuse("nonlinear complete initial effort is nonfinite"))?;
    }
    for p in 0..m {
        s.output[p] = s.evaluation.integrals[p] / model.dt
            + crate::port_output_component(&model.system.g, m, p, |i| s.evaluation.effort[i])
                .ok_or_else(|| refuse("nonlinear remainder port output is unrepresentable"))?;
    }
    let (supplied, dissipated) = match &model.power {
        Power::Held(heat) => {
            let dissipated = heat.evaluate_with_effort_into(
                &model.system, &s.effort, &s.evaluation.input[..m],
                &mut s.derivative, &mut s.heat_coordinates,
            )?;
            s.heat[0] = dissipated;
            for (channel, value) in model.channels.iter().zip(&mut s.heat[1..]) {
                poll(cancelled)?;
                *value = channel.evaluate_with_effort_into(
                    &model.system, &s.effort, &s.evaluation.input[..m],
                    &mut s.derivative, &mut s.heat_coordinates,
                )?;
            }
            let supplied = model.dt * (0..m)
                .map(|p| s.evaluation.input[p] * s.output[p]).sum::<f64>();
            (supplied, dissipated)
        }
        Power::Tones(power) => {
            // f is held, so e'=Q*x' and x''=(J-R)*Q*x'+G*u'. The existing
            // continuous-source power factors therefore apply unchanged to
            // the accepted COMPLETE effort Q*x0+f, including every cross term.
            let supplied = power.evaluate_into(
                &model.system, &s.effort, &s.evaluation.input[..model.sources],
                &mut s.derivative, &mut s.heat_coordinates, &mut s.heat,
            )?;
            (supplied, s.heat[0])
        }
    };
    let delta_h = storage_energy_change(
        model.system.storage.as_ref(),
        initial,
        &s.x,
        &mut s.evaluation.midpoint,
        &mut s.effort,
    );
    let scale = energetic_scale_into(&model.system, initial, &mut s.effort)
        .max(energetic_scale_into(&model.system, &s.x, &mut s.effort))
        .max(delta_h.abs())
        .max(supplied.abs())
        .max(dissipated.abs());
    if !finite(&s.output)
        || !finite(&[delta_h, supplied, dissipated, scale])
        || s.heat.iter().any(|value| !value.is_finite() || *value < 0.0)
        || !model.system.hamiltonian(&s.x).is_finite()
        || dissipated < 0.0
        || (delta_h + dissipated - supplied).abs() > 1e-12 * scale
    {
        return Err(
            refuse("nonlinear original-storage work and positive heat balance refused").into(),
        );
    }
    Ok(PreparedStepRecord {
        delta_h,
        dissipated,
        supplied,
        newton_iters: iterations,
        solver_residual,
        solver_certificate: None,
    })
}

#[cfg(test)]
mod constitutive_tests {
    use super::*;

    #[test]
    fn remainder_keeps_source_capacitor_work_and_cancels_original_linear_block_exactly() {
        let (dae, laws) = super::super::constitutive::source_fixture([1.0; 2]);
        let original = dae.system.storage();
        let q = original.quadratic_part().unwrap().matrix;
        let storage = Remainder { original, q: &q, exact: false };
        let n = dae.system.state_dim();
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        let bias = 9_007_199_254_740_992.0;
        a[dae.flux_index[0]] = bias; b[dae.flux_index[0]] = bias + 2.0;
        a[dae.flux_index[1]] = -bias; b[dae.flux_index[1]] = -bias + 1.0;
        a[dae.charge_index[0]] = 2.0; b[dae.charge_index[0]] = 0.5;
        a[dae.charge_index[1]] = 0.25; b[dae.charge_index[1]] = 1.5;
        a[dae.charge_index[2]] = bias; b[dae.charge_index[2]] = bias + 2.0;
        let effort = crate::discrete_gradient(&storage, &a, &b);
        let mut expected = vec![0.0; n];
        for (slot, law) in dae.charge_index.iter().take(2).zip(&laws) {
            expected[*slot] = law.discrete_voltage_v(a[*slot], b[*slot]).unwrap();
            assert!((effort[*slot] * (b[*slot] - a[*slot])
                - law.energy_change_j(a[*slot], b[*slot]).unwrap()).abs() < 1e-14);
        }
        assert_eq!(effort, expected);
        let direction = vec![0.25; n];
        let mut action = vec![7.0; n];
        assert!(storage.discrete_gradient_rule().unwrap().end_jacobian_action(&a, &b, &direction, &mut action));
        expected.fill(0.0);
        for (slot, law) in dae.charge_index.iter().take(2).zip(&laws) {
            expected[*slot] = 0.25 * law.discrete_voltage_end_derivative(a[*slot], b[*slot]).unwrap();
        }
        assert_eq!(action, expected);
        let quadratic = QuadraticStorage::new(vec![2.0], 1).unwrap();
        let zero = Remainder { original: &quadratic, q: &[2.0], exact: true };
        assert!(zero.discrete_gradient_rule().is_none());
        assert_eq!(crate::discrete_gradient(&zero, &[1.0], &[2.0]), vec![0.0]);
        assert_eq!(zero.hamiltonian(&[2.0]), 0.0);
    }
}
