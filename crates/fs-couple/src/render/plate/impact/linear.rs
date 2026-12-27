//! Prepared linear-body image of the existing impact description.
//!
//! This is a compiler into the existing modal/contact owners, NOT a time
//! integrator. Independent linear bodies use their exact held-force transition;
//! bilateral stiffness and damping use the complete retained linear exponential;
//! only the normal contact reactions are nonlinear. A two-head drum does not put
//! every head coordinate into the reference host's dense FD Newton solve.
//!
//! The admitted Hamiltonian, damping and contact coefficients are unchanged.
//! Disconnected linear blocks retain every original coordinate and force port.
//! Each block keeps the dense exponential capacity limit. Nonlinear contact
//! exchange still needs time refinement against the Gonzalez reference.
//! Nonlinear shells and felt are not silently linearized. Normal contacts keep
//! complete signed rows across every original body, including flexible shafts.
//! Volume springs and viscous dampers likewise retain one complete signed
//! coordinate across all bodies. This image has no pressure observer or inferred loss.
//! The underlying contact path still allocates; no hard-real-time claim follows.

/// Geometry-derived tensioned filaments with reciprocal distributed contact.
pub mod wire;

use super::{BodyPotential, ImpactBody, ImpactError, VolumeSpring, damping::{self, ViscousDamper}};
use crate::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel,
};
use crate::render::schedule::force::coupled::{
    CoupledModalSystem, ModalColumnConnection, ModalCouplingConfig,
    ModalCouplingError, PreparedModalBudget,
    contact::{ContactModalSystem, ModalContactConfig},
    contact::multiple::{MultiContactConfig, MultiContactModalSystem, MAX_NORMAL_CONTACTS},
};
use fs_dcontact::Obstacle;
use fs_exec::CancelGate;
use fs_math::c64::C64;

/// One volume spring and its explicitly chosen reference area.
/// x = (sum areas_i*q_i)/A and k = bulk*A^2/V, so k*x^2/2 is EXACTLY
/// the original small-signal volume energy. A changes units/conditioning, not
/// the model. It is not an acoustic piston area or a material parameter.
#[derive(Debug, Clone)]
pub struct VolumeConnection {
    /// The unchanged fluid volume, bulk modulus and signed surface integrals.
    pub spring: VolumeSpring,
    /// Positive displacement-coordinate reference area [m^2].
    pub reference_area_m2: f64,
}

/// Explicit host limits plus the numerical owners' unchanged admission limits.
#[derive(Debug, Clone, Copy)]
pub struct LinearImpactConfig {
    /// Shared fixed mechanics clock [Hz], not the eventual WAV output rate.
    pub sample_rate_hz: u32,
    /// Lifetime accepted-step budget, in 1..=2^53.
    pub max_steps: u64,
    /// Magnitude ceiling on each external generalized force [N/sqrt(kg)].
    pub maximum_generalized_force: f64,
    /// Individual component state/energy limits. Pressure transfers are zero.
    pub component: ModalAcousticTimeBudget,
    /// Coupling setup, frequency, reaction and whole-system energy limits.
    pub coupling: ModalCouplingConfig,
    /// Per-point contact force, penetration and nonlinear residual limits.
    pub contact: ModalContactConfig,
    /// Joint contact-set work limits; used when more than one point is supplied.
    pub multiple: MultiContactConfig,
}

/// One accepted step, without pretending its contact residual is a pHS residual.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LinearImpactFrame {
    /// One-based accepted mechanical sample.
    pub sample: u64,
    /// Sample endpoint [s].
    pub time_s: f64,
    /// Body, volume and contact storage [J].
    pub stored_energy_j: f64,
    /// Body/connection/contact dissipation [J].
    pub dissipated_energy_j: f64,
    /// Work from external generalized forces only [J].
    pub supplied_work_j: f64,
    /// Uncorrected discrete energy-balance residual [J].
    pub balance_residual_j: f64,
    /// Largest absolute normal-force equation residual [N]; zero without contact.
    pub maximum_contact_residual_n: f64,
    /// Scalar root iterations (one contact) or joint sweeps (several contacts).
    pub nonlinear_iterations: usize,
}

enum Prepared {
    Bilateral(CoupledModalSystem),
    Single(ContactModalSystem),
    Multiple(MultiContactModalSystem),
}
impl Prepared {
    fn components(&self) -> &[ModalAcousticTimeModel] {
        match self {
            Self::Bilateral(s) => s.components(),
            Self::Single(s) => s.components(),
            Self::Multiple(s) => s.components(),
        }
    }
    fn energy(&self) -> Result<f64, ModalCouplingError> {
        match self {
            Self::Bilateral(s) => s.total_energy_j(),
            Self::Single(s) => s.total_energy_j(),
            Self::Multiple(s) => s.total_energy_j(),
        }
    }
}

/// Stateful all-linear impact image, retaining the input body/mode order.
/// All mappings and linear coupling factors are built once. The flat state is
/// refreshed only after an owner accepts a complete step; consumers cannot
/// change a component behind the host's clock or acoustic coordinate maps.
pub struct LinearImpactSystem {
    prepared: Prepared,
    state: Vec<f64>,
    config: LinearImpactConfig,
    frame: LinearImpactFrame,
    contacts: usize,
}

fn invalid(what: &'static str) -> ImpactError { ImpactError::Invalid(what) }
fn owner(error: ModalCouplingError) -> ImpactError {
    match error {
        ModalCouplingError::Cancelled => ImpactError::Cancelled,
        other => ImpactError::Owner(other.to_string()),
    }
}

impl LinearImpactSystem {
    /// Compile the same physical bodies/obstacles/volumes into existing owners.
    /// No body eigenbasis is changed. Volume coordinate scaling cancels between
    /// stiffness and the complete signed column. Distributed obstacle rows become jointly
    /// solved contact points, with original weights, gaps and constitutive data.
    ///
    /// # Errors
    /// Refuses nonlinear bodies, malformed data and every downstream owner
    /// budget. Intrinsic body damping retains its physical rate, including on
    /// free coordinates, without consuming bilateral connection slots.
    /// Felt is deliberately absent from this signature: no history is discarded.
    pub fn new(
        bodies: Vec<ImpactBody>, contacts: Vec<Obstacle>, volumes: Vec<VolumeConnection>,
        config: LinearImpactConfig, gate: &CancelGate,
    ) -> Result<Self, ImpactError> {
        Self::new_with_dampers(bodies, contacts, volumes, Vec::new(), config, gate)
    }

    /// Compile spatial drag into the existing simultaneous bilateral port solve.
    /// A port may span every original body component without losing its cross
    /// terms or changing the component budgets. Intrinsic diagonal drag stays
    /// in the component's physical damping rates, including at zero frequency.
    /// Both losses enter the same exact retained linear evolution; contact
    /// reactions use that damped mobility without splitting or lagging drag.
    pub fn new_with_dampers(
        bodies: Vec<ImpactBody>, contacts: Vec<Obstacle>, volumes: Vec<VolumeConnection>,
        dampers: Vec<ViscousDamper>, config: LinearImpactConfig, gate: &CancelGate,
    ) -> Result<Self, ImpactError> {
        Self::build(bodies, contacts, volumes, dampers, config, None, false, gate)
    }

    /// Compile the same linear impact description into the prepared exact-ZOH
    /// modal-bank fast mode (`PreparedModalBudget` + row-ordered upper-triangle
    /// loss Gramians, with optional safeguarded-secant contact probing).
    ///
    /// This is a declared fast mode: it replaces per-step held-input matrix
    /// exponentials and `HeatCache` key scans with a single pre-prepared
    /// input-independent transition matrix (`RowBlocks` + `StateSums` reuse)
    /// and upper-triangle blocked loss Gramians (`with_sums_by_rows`). Every
    /// physical coordinate, damping rate, contact law and energy-balance gate
    /// remains unchanged; floating-point rounding differs from `Ordinary` in
    /// the last bits (~1e-13 relative).
    ///
    /// # Errors
    /// Same admission errors as [`Self::new_with_dampers`], plus
    /// `PreparedModalBudget` byte/work/mode refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn new_prepared(
        bodies: Vec<ImpactBody>,
        contacts: Vec<Obstacle>,
        volumes: Vec<VolumeConnection>,
        dampers: Vec<ViscousDamper>,
        config: LinearImpactConfig,
        budget: PreparedModalBudget,
        fast_contact_probe: bool,
        gate: &CancelGate,
    ) -> Result<Self, ImpactError> {
        Self::build(
            bodies,
            contacts,
            volumes,
            dampers,
            config,
            Some(budget),
            fast_contact_probe,
            gate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        bodies: Vec<ImpactBody>,
        contacts: Vec<Obstacle>,
        volumes: Vec<VolumeConnection>,
        dampers: Vec<ViscousDamper>,
        config: LinearImpactConfig,
        prepared_budget: Option<PreparedModalBudget>,
        fast_contact_probe: bool,
        gate: &CancelGate,
    ) -> Result<Self, ImpactError> {
        if gate.is_requested() { return Err(ImpactError::Cancelled); }
        let counts: Vec<_> = bodies.iter().map(|b| b.potential.count()).collect();
        let count = counts.iter().try_fold(0usize, |n, &m| n.checked_add(m))
            .ok_or_else(|| invalid("linear impact mode count overflow"))?;
        if count == 0 || counts.contains(&0) || count > config.coupling.max_modes
            || count > crate::modal_acoustic_time::MAX_TIME_DOMAIN_ACOUSTIC_MODES
            || config.sample_rate_hz == 0 || config.max_steps == 0 || config.max_steps > (1u64 << 53)
            || !config.maximum_generalized_force.is_finite() || config.maximum_generalized_force <= 0.0
            || volumes.len() > config.coupling.max_connections || contacts.len() > 32
        {
            return Err(invalid("linear impact needs bounded bodies, ports, positive clock/force and exact step budget"));
        }
        damping::validate(&dampers, count)?;
        let active_dampers = dampers.iter().filter(|d| d.damping_n_s_m != 0.0).count();
        if volumes.len().checked_add(active_dampers).is_none_or(|n| n > config.coupling.max_connections) {
            return Err(invalid("volumes and viscous ports exceed the existing connection budget"));
        }
        let point_count = contacts.iter().try_fold(0usize, |n, c| n.checked_add(c.n_points()))
            .ok_or_else(|| invalid("linear impact contact count overflow"))?;
        if point_count > MAX_NORMAL_CONTACTS || (point_count > 1 && point_count > config.multiple.max_contacts) {
            return Err(invalid("linear impact distributed contacts exceed the original contact budget"));
        }
        let mut models = Vec::with_capacity(bodies.len());
        for body in bodies {
            if gate.is_requested() { return Err(ImpactError::Cancelled); }
            let BodyPotential::Linear(omega) = body.potential else {
                return Err(invalid("nonlinear shell storage cannot be compiled into the linear impact image"));
            };
            if body.initial.len() != omega.len() || body.damping_per_s.len() != omega.len()
                || omega.iter().any(|w| !w.is_finite() || *w < 0.0)
                || body.damping_per_s.iter().any(|d| !d.is_finite() || *d < 0.0)
            {
                return Err(invalid("linear impact body state/damping dimensions or coefficients are invalid"));
            }
            // The mass-normalized equation already supplies c in q''+c*q'+w²q=F.
            // Keep that rate authoritative even when c/(2w) cannot represent it.
            let modes = omega.into_iter().map(|w| ModalAcousticMode {
                angular_frequency_rad_s: w, damping_ratio: 0.0,
                pressure_per_modal_velocity: C64::ZERO,
            }).collect();
            let mut model = ModalAcousticTimeModel::try_new_with_damping_rates(
                config.sample_rate_hz, modes, &body.damping_per_s, config.component,
            ).map_err(|e| ImpactError::Owner(e.to_string()))?;
            model.restore_states(&body.initial).map_err(|e| ImpactError::Owner(e.to_string()))?;
            models.push(model);
        }
        let mut links = Vec::with_capacity(volumes.len()+active_dampers);
        for volume in volumes {
            let v = volume.spring;
            let area = volume.reference_area_m2;
            if v.areas.len() != count || v.areas.iter().any(|a| !a.is_finite())
                || [area, v.bulk_modulus_pa, v.volume_m3].iter().any(|v| !v.is_finite() || *v <= 0.0)
            {
                return Err(invalid("linear impact volume requires finite positive SI data and every signed modal area"));
            }
            let stiffness = (v.bulk_modulus_pa * area) * (area / v.volume_m3);
            if !stiffness.is_finite() || stiffness <= 0.0 {
                return Err(invalid("volume reference-area stiffness is not representable"));
            }
            let column: Vec<_> = v.areas.iter().map(|b| b / area).collect();
            if column.iter().zip(&v.areas).any(|(&c,&a)| a != 0.0 && c == 0.0) {
                return Err(invalid("volume reference-area participation underflow"));
            }
            links.push(ModalColumnConnection { column, stiffness_n_m: stiffness,
                damping_n_s_m: 0.0, rest_extension_m: 0.0 });
        }
        for damper in dampers {
            if damper.damping_n_s_m == 0.0 { continue; }
            links.push(ModalColumnConnection { column: damper.weights, stiffness_n_m: 0.0,
                damping_n_s_m: damper.damping_n_s_m, rest_extension_m: 0.0 });
        }
        let network = match prepared_budget {
            Some(budget) => CoupledModalSystem::new_with_columns_prepared(
                models, links, config.coupling, budget, gate,
            )
            .and_then(CoupledModalSystem::with_sums_by_rows)
            .map_err(owner)?,
            None => CoupledModalSystem::new_with_columns(models, links, config.coupling, gate)
                .map_err(owner)?,
        };
        let mut points = Vec::with_capacity(point_count);
        for ob in contacts {
            // Re-admit raw-parts escape values before reading individual rows.
            let ob = Obstacle::new(ob.collocation().to_vec(), ob.n_points(), count,
                ob.gaps().to_vec(), ob.weights().to_vec(), ob.stiffness(), ob.alpha(),
                ob.provenance().to_string()).and_then(|clean| clean.with_internal_loss(ob.internal_loss()))
                .map_err(|e| ImpactError::Owner(e.to_string()))?;
            for point in 0..ob.n_points() {
                let column = &ob.collocation()[point*count..(point+1)*count];
                if column.iter().all(|b| *b == 0.0) {
                    return Err(invalid("contact requires a moving attachment in this condensed image"));
                }
                let law = Obstacle::new(vec![-1.0], 1, 1, vec![ob.gaps()[point]],
                    vec![ob.weights()[point]], ob.stiffness(), ob.alpha(), ob.provenance().to_string())
                    .and_then(|law| law.with_internal_loss(ob.internal_loss()))
                    .map_err(|e| ImpactError::Owner(e.to_string()))?;
                points.push((column.to_vec(), law, config.contact));
            }
        }
        let prepared = match points.len() {
            0 => Prepared::Bilateral(network),
            1 => {
                let (column, law, limits) = points.remove(0);
                let mut single = ContactModalSystem::new_with_column(network, column, law, limits, gate).map_err(owner)?;
                if fast_contact_probe {
                    single.set_fast_probe(true);
                }
                Prepared::Single(single)
            }
            _ => Prepared::Multiple(MultiContactModalSystem::new_with_columns(network, points, config.multiple, gate).map_err(owner)?),
        };
        let initial_energy = prepared.energy().map_err(owner)?;
        let mut result = Self { prepared, state: vec![0.0; 2*count], config, contacts: point_count,
            frame: LinearImpactFrame { stored_energy_j: initial_energy, ..LinearImpactFrame::default() } };
        result.refresh_state();
        if gate.is_requested() { return Err(ImpactError::Cancelled); }
        Ok(result)
    }

    fn refresh_state(&mut self) {
        let mut i = 0;
        for model in self.prepared.components() {
            for s in model.states() {
                self.state[2*i] = s.displacement_m_sqrt_kg;
                self.state[2*i+1] = s.velocity_m_sqrt_kg_per_s;
                i += 1;
            }
        }
    }
    /// Accepted interleaved q/v values in the ORIGINAL body/mode order.
    #[must_use]
    pub fn state(&self) -> &[f64] { &self.state }
    /// Number of mechanical coordinates, with no acoustic or creep state appended.
    #[must_use]
    pub fn mode_count(&self) -> usize { self.state.len()/2 }
    /// Jointly solved point count after expanding distributed obstacles.
    #[must_use]
    pub const fn contact_count(&self) -> usize { self.contacts }
    /// Actual fixed mechanical period [s].
    #[must_use]
    pub fn sample_period_s(&self) -> f64 { f64::from(self.config.sample_rate_hz).recip() }
    /// Accepted step count; refusals consume no physical time.
    #[must_use]
    pub const fn samples_rendered(&self) -> u64 { self.frame.sample }
    /// Last accepted diagnostic, or initial energy at sample zero.
    #[must_use]
    pub const fn frame(&self) -> &LinearImpactFrame { &self.frame }
    /// Absolute per-coordinate external force ceiling [N/sqrt(kg)].
    #[must_use]
    pub const fn maximum_generalized_force(&self) -> f64 { self.config.maximum_generalized_force }
    /// Remaining lifetime mechanical step allowance.
    #[must_use]
    pub fn remaining_steps(&self) -> u64 { self.config.max_steps-self.frame.sample }
    /// Extend the total budget without altering any physical/filter history.
    pub fn extend_step_budget(&mut self, total: u64) -> Result<(), ImpactError> {
        if total <= self.config.max_steps || total > (1u64 << 53) {
            return Err(invalid("linear impact budget extension must increase an exact-step horizon"));
        }
        self.config.max_steps = total;
        Ok(())
    }

    /// One joint owner step. All external force admission precedes mutation;
    /// cancellation/refusal retains the complete old state and report.
    pub fn step(&mut self, external: &[f64], gate: &CancelGate) -> Result<LinearImpactFrame, ImpactError> {
        if gate.is_requested() { return Err(ImpactError::Cancelled); }
        if self.frame.sample >= self.config.max_steps { return Err(ImpactError::Budget); }
        if external.len() != self.mode_count() || external.iter()
            .any(|f| !f.is_finite() || f.abs() > self.config.maximum_generalized_force) {
            return Err(invalid("linear impact external force exceeds its finite vector budget"));
        }
        let mut next = match &mut self.prepared {
            Prepared::Bilateral(system) => {
                let f = system.step_under_gate(external, gate).map_err(owner)?;
                LinearImpactFrame { sample: f.sample, stored_energy_j: f.total_energy_j(),
                    dissipated_energy_j: f.total_dissipation_j(),
                    supplied_work_j: f.external_work_j, balance_residual_j: f.energy_residual_j,
                    ..LinearImpactFrame::default() }
            }
            Prepared::Single(system) => {
                let f = system.step_under_gate(external, gate).map_err(owner)?;
                LinearImpactFrame { sample: f.sample, stored_energy_j: f.network_energy_j+f.contact_energy_j,
                    dissipated_energy_j: f.network_dissipation_j+f.contact_dissipation_j,
                    supplied_work_j: f.external_work_j, balance_residual_j: f.energy_residual_j,
                    maximum_contact_residual_n: f.constitutive_residual_n.abs(), nonlinear_iterations: f.iterations,
                    ..LinearImpactFrame::default() }
            }
            Prepared::Multiple(system) => {
                let f = system.step_under_gate(external, gate).map_err(owner)?;
                LinearImpactFrame { sample: f.sample, stored_energy_j: f.network_energy_j+f.contact_energy_j,
                    dissipated_energy_j: f.network_dissipation_j+f.contact_dissipation_j+f.friction_dissipation_j,
                    supplied_work_j: f.external_work_j, balance_residual_j: f.energy_residual_j,
                    maximum_contact_residual_n: f.contacts.iter().map(|p|p.constitutive_residual_n.abs()).fold(0.0,f64::max),
                    nonlinear_iterations: f.sweeps, ..LinearImpactFrame::default() }
            }
        };
        // The owner has published. Only infallible bookkeeping follows.
        next.time_s = next.sample as f64 * self.sample_period_s();
        self.refresh_state();
        self.frame = next;
        Ok(next)
    }
}

#[cfg(test)]
mod free_drag_tests {
    use super::*;
    use crate::modal_acoustic_time::ModalAcousticState;

    fn config(rate: u32) -> LinearImpactConfig {
        LinearImpactConfig {
            sample_rate_hz: rate, max_steps: 2_000, maximum_generalized_force: 10_000.0,
            component: ModalAcousticTimeBudget::audible_reference(),
            coupling: ModalCouplingConfig {
                max_modes: 64, max_connections: 8, max_setup_terms: 100_000,
                nyquist_guard_fraction: 0.9, maximum_total_energy_j: 10.0,
                maximum_abs_pressure_pa: 1e6, maximum_abs_connection_force_n: 1e5,
                solve_relative_tolerance: 1e-10, energy_absolute_tolerance_j: 1e-10,
                energy_relative_tolerance: 1e-8,
            },
            contact: ModalContactConfig {
                max_iterations: 100, maximum_force_n: 1e4, maximum_penetration_m: 0.01,
                force_absolute_tolerance_n: 1e-10, force_relative_tolerance: 1e-9,
            },
            multiple: MultiContactConfig { max_contacts: 32, max_sweeps: 100, max_setup_terms: 100_000 },
        }
    }

    #[test]
    fn inertial_drag_preserves_mass_force_work_and_discrete_decay() {
        let gate = CancelGate::new_clock_free();
        let dt = 1.0 / 20_000.0;
        for drag in [0.0, 100.0, 10_000.0, 100_000.0] {
            let (mut body, tip) = ImpactBody::free_mass(0.04, 0.0, 0.03).unwrap();
            body.damping_per_s[0] = drag;
            let mut cfg = config(20_000); cfg.coupling.max_connections = 0;
            let mut system =
                LinearImpactSystem::new(vec![body], vec![], vec![], cfg, &gate).unwrap();
            let initial = system.frame().stored_energy_j;
            let (mut q, mut p, mut work, mut loss) = (0.0, 0.006, 0.0, 0.0);
            for step in 0..100 {
                let force = if step < 20 { 0.008 * tip } else { 0.0 };
                // p'=F-drag*p, q'=p. Integrate the held-force solution
                // and drag*p(t)^2 independently of the owner's ledger.
                let (next, displacement, expected_loss) = if drag == 0.0 {
                    (p + dt * force, dt * p + 0.5 * dt * dt * force, 0.0)
                } else {
                    let decay = fs_math::det::exp(-drag * dt);
                    let one_minus = -fs_math::det::expm1(-drag * dt);
                    let steady = force / drag;
                    let transient = p - steady;
                    (
                        steady + transient * decay,
                        steady * dt + transient * one_minus / drag,
                        drag * steady * steady * dt
                            + 2.0 * steady * transient * one_minus
                            + 0.5
                                * transient
                                * transient
                                * (-fs_math::det::expm1(-2.0 * drag * dt)),
                    )
                };
                if step == 0 && drag == 100_000.0 {
                    let planted_midpoint =
                        ((1.0 - 0.5 * drag * dt) * p + dt * force) / (1.0 + 0.5 * drag * dt);
                    assert!(
                        (planted_midpoint - next).abs() > 1e-11,
                        "midpoint must fail the exact velocity oracle's unchanged tolerance"
                    );
                }
                let previous_energy = 0.5 * p * p;
                q += displacement;
                p = next;
                let frame = system.step(&[force], &gate).unwrap();
                work += frame.supplied_work_j;
                loss += frame.dissipated_energy_j;
                assert!((system.state()[0] - q).abs() < 1e-12);
                assert!((system.state()[1] - p).abs() < 1e-11);
                assert!((frame.supplied_work_j - force * displacement).abs() < 1e-12);
                assert!((frame.dissipated_energy_j - expected_loss).abs() < 1e-12);
                // The exact-ZOH owner reports work minus storage change, with
                // signed summation roundoff. Do not clamp production loss or
                // require an exactly positive floating-point zero in this host.
                let roundoff = 256.0
                    * f64::EPSILON
                    * (previous_energy
                        + frame.stored_energy_j
                        + frame.supplied_work_j.abs()
                        + expected_loss);
                assert!(frame.dissipated_energy_j >= -roundoff);
                assert!((frame.stored_energy_j + loss - initial - work).abs() < 1e-10);
            }
            if drag > 0.0 {
                assert!(loss > 0.0);
            }
        }
    }

    #[test]
    fn inertial_drag_reference_keeps_its_midpoint_work_and_decay_identity() {
        // Keep the original midpoint oracle on the actual Gonzalez owner.
        // The largest drag needs dt*100000 <= .04; 3.2 MHz resolves all
        // four cases without changing drag, force, or the 5 ms horizon.
        let rate = 3_200_000_u32;
        let dt = f64::from(rate).recip();
        let gate = CancelGate::new_clock_free();
        for drag in [0.0, 100.0, 10_000.0, 100_000.0] {
            let (mut body, tip) = ImpactBody::free_mass(0.04, 0.0, 0.03).unwrap();
            body.damping_per_s[0] = drag;
            let mut system = super::super::ImpactSystem::new(
                vec![body],
                vec![],
                vec![],
                vec![],
                super::super::ImpactConfig {
                    dt_s: dt,
                    max_steps: u64::from(rate / 200),
                    maximum_energy_j: 10.0,
                    energy_absolute_tolerance_j: 1e-10,
                    energy_relative_tolerance: 1e-8,
                    maximum_generalized_force: 10_000.0,
                },
            )
            .unwrap();
            let initial = system.stored_energy_j();
            let (mut q, mut p, mut work, mut loss) = (0.0, 0.006, 0.0, 0.0);
            for step in 0..rate / 200 {
                let force = if step < rate / 1000 { 0.008 * tip } else { 0.0 };
                let next = ((1.0 - 0.5 * drag * dt) * p + dt * force) / (1.0 + 0.5 * drag * dt);
                let displacement = 0.5 * dt * (p + next);
                let expected_loss = dt * drag * (0.5 * (p + next)).powi(2);
                q += displacement;
                p = next;
                let frame = system.step(&[force], &gate).unwrap();
                work += frame.supplied_work_j;
                loss += frame.dissipated_energy_j;
                assert!((system.state()[0] - q).abs() < 1e-12);
                assert!((system.state()[1] - p).abs() < 1e-11);
                assert!((frame.supplied_work_j - force * displacement).abs() < 1e-12);
                assert!((frame.dissipated_energy_j - expected_loss).abs() < 1e-12);
                assert!((frame.stored_energy_j + loss - initial - work).abs() < 1e-10);
            }
            if drag > 0.0 {
                assert!(loss > 0.0);
            }
        }
    }

    #[test]
    fn inertial_drag_refines_toward_continuous_damped_motion_without_artificial_stiffness() {
        let run = |rate: u32| {
            let gate = CancelGate::new_clock_free();
            let (mut body, _) = ImpactBody::free_mass(1.0, 0.0, 0.01).unwrap();
            body.damping_per_s[0] = 400.0;
            let mut s =
                LinearImpactSystem::new(vec![body.clone()], vec![], vec![], config(rate), &gate)
                    .unwrap();
            let mut reference = super::super::ImpactSystem::new(
                vec![body],
                vec![],
                vec![],
                vec![],
                super::super::ImpactConfig {
                    dt_s: f64::from(rate).recip(),
                    max_steps: 2_000,
                    maximum_energy_j: 10.0,
                    energy_absolute_tolerance_j: 1e-10,
                    energy_relative_tolerance: 1e-8,
                    maximum_generalized_force: 10_000.0,
                },
            )
            .unwrap();
            for _ in 0..rate / 100 {
                s.step(&[0.0], &gate).unwrap();
                reference.step(&[0.0], &gate).unwrap();
            }
            let exact_p = 0.01 * (-4.0_f64).exp();
            let exact_q = (0.01 - exact_p) / 400.0;
            let error = |x: &[f64]| (x[1] - exact_p).abs() + 400.0 * (x[0] - exact_q).abs();
            assert!(
                error(s.state()) <= 1e-10,
                "exact damped trajectory: {}",
                error(s.state())
            );
            let midpoint_error = error(reference.state());
            assert!(
                midpoint_error > 1e-10,
                "the real midpoint reference must fail the exact trajectory tolerance"
            );
            midpoint_error
        };
        let errors = [20_000, 40_000, 80_000].map(run);
        for pair in errors.windows(2) {
            let (coarse, fine) = (pair[0], pair[1]);
            assert!(
                coarse > 1e-10 && fine < 0.3 * coarse,
                "{coarse:e} -> {fine:e}"
            );
        }
    }

    #[test]
    fn mixed_body_drag_and_contacts_match_explicit_ports_and_retry_together() {
        let parts = || vec![
            ImpactBody { potential: BodyPotential::Linear(vec![0.0,800.0]),
                damping_per_s: vec![250.0,0.0], initial: vec![
                    ModalAcousticState { displacement_m_sqrt_kg: -1e-5, velocity_m_sqrt_kg_per_s: 0.2 },
                    ModalAcousticState::default()] },
            ImpactBody { potential: BodyPotential::Linear(vec![0.0]), damping_per_s: vec![75.0],
                initial: vec![ModalAcousticState { displacement_m_sqrt_kg: -1e-5,
                    velocity_m_sqrt_kg_per_s: 0.1 }] },
        ];
        let contacts = || vec![fs_dcontact::Obstacle::new(
            vec![1.0,-1.0,0.0, 0.0,-1.0,1.0], 2, 3, vec![0.0;2], vec![1.0;2],
            1e6, 1.5, "two inertial bodies contacting the same modal receiver".into()).unwrap()];
        let gate = CancelGate::new_clock_free();
        let mut a = LinearImpactSystem::new(parts(), contacts(), vec![], config(20_000), &gate).unwrap();
        let mut explicit = parts(); explicit[0].damping_per_s[0] = 0.0; explicit[1].damping_per_s[0] = 0.0;
        let mut b = LinearImpactSystem::new_with_dampers(explicit, contacts(), vec![], vec![
            ViscousDamper { weights: vec![1.0,0.0,0.0], damping_n_s_m: 250.0 },
            ViscousDamper { weights: vec![0.0,0.0,1.0], damping_n_s_m: 75.0 },
        ], config(20_000), &gate).unwrap();
        assert_eq!(a.contact_count(), 2);
        // Intrinsic free-coordinate drag uses ModalAcousticTimeModel's scalar
        // exact exponential (bccba11e09), whereas explicit ViscousDamper ports
        // advance the same law via CoupledModalSystem's ExactBlock matrix
        // exponential; compare floating-point outputs within rounding while
        // keeping step/iteration counts and rollback checks exact.
        let near = |lhs: f64, rhs: f64, label: &str| {
            let tol = 1e-15 + 1e-14 * lhs.abs().max(rhs.abs());
            assert!(
                (lhs - rhs).abs() <= tol,
                "{label}: {lhs:?} vs {rhs:?} (tol {tol:e})"
            );
        };
        let frames_match = |fa: LinearImpactFrame, fb: LinearImpactFrame| {
            assert_eq!(fa.sample, fb.sample);
            assert_eq!(fa.time_s, fb.time_s);
            assert_eq!(fa.nonlinear_iterations, fb.nonlinear_iterations);
            near(fa.stored_energy_j, fb.stored_energy_j, "stored_energy_j");
            near(
                fa.dissipated_energy_j,
                fb.dissipated_energy_j,
                "dissipated_energy_j",
            );
            near(fa.supplied_work_j, fb.supplied_work_j, "supplied_work_j");
            near(
                fa.balance_residual_j,
                fb.balance_residual_j,
                "balance_residual_j",
            );
            let contact_tol = 1e-13
                + 1e-12
                    * fa.maximum_contact_residual_n
                        .abs()
                        .max(fb.maximum_contact_residual_n.abs());
            assert!(
                (fa.maximum_contact_residual_n - fb.maximum_contact_residual_n).abs()
                    <= contact_tol,
                "maximum_contact_residual_n: {:?} vs {:?} (tol {contact_tol:e})",
                fa.maximum_contact_residual_n,
                fb.maximum_contact_residual_n,
            );
        };
        let states_match = |sa: &[f64], sb: &[f64]| {
            assert_eq!(sa.len(), sb.len());
            for (i, (&xa, &xb)) in sa.iter().zip(sb).enumerate() {
                near(xa, xb, &format!("state[{i}]"));
            }
        };
        for _ in 0..80 {
            frames_match(
                a.step(&[0.0; 3], &gate).unwrap(),
                b.step(&[0.0; 3], &gate).unwrap(),
            );
            states_match(a.state(), b.state());
        }
        assert!(a.state()[3].abs() > 1e-7, "real contact must excite the shared receiver");
        let before = a.state().to_vec(); let frame = *a.frame();
        let stopped = CancelGate::new_clock_free(); stopped.request();
        assert!(matches!(a.step(&[0.0;3], &stopped), Err(ImpactError::Cancelled)));
        assert!(a.step(&[0.0,f64::NAN,0.0], &gate).is_err());
        assert_eq!(a.state(), before); assert_eq!(*a.frame(), frame);
        frames_match(a.step(&[0.0;3], &gate).unwrap(), b.step(&[0.0;3], &gate).unwrap());
        states_match(a.state(), b.state());
    }

    #[test]
    fn intrinsic_drag_preserves_connection_budget_for_spatial_ports() {
        let gate = CancelGate::new_clock_free();
        let (mut body, _) = ImpactBody::free_mass(1.0, 0.0, 0.01).unwrap();
        body.damping_per_s[0] = 20.0;
        let pad = ViscousDamper { weights: vec![1.0], damping_n_s_m: 10.0 };
        let mut cfg = config(20_000); cfg.coupling.max_connections = 1;
        assert!(LinearImpactSystem::new_with_dampers(vec![body.clone()], vec![], vec![],
            vec![pad.clone()], cfg, &gate).is_ok());
        cfg.coupling.max_connections = 0;
        assert!(LinearImpactSystem::new_with_dampers(vec![body.clone()], vec![], vec![],
            vec![pad], cfg, &gate).is_err());
        assert!(LinearImpactSystem::new(vec![body.clone()], vec![], vec![], cfg, &gate).is_ok());
        body.damping_per_s[0] = 0.0;
        assert!(LinearImpactSystem::new(vec![body.clone()], vec![], vec![], cfg, &gate).is_ok());
        for drag in [-1.0, f64::NAN, f64::INFINITY] {
            body.damping_per_s[0] = drag;
            assert!(LinearImpactSystem::new(vec![body.clone()], vec![], vec![], config(20_000), &gate).is_err());
        }
    }
}
