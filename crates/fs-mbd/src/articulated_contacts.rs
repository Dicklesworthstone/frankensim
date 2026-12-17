//! Point contact over free and supported articulated systems.
//!
//! For simultaneous impacts one contact-space inverse mass is assembled from the existing ABA owner.
//! All impulses are solved together and accumulated before any physical state
//! is evaluated. The caller supplies the event configuration and contact set;
//! this is not collision detection, position repair, or a contact time stepper.
//! The normal-only, [`friction`] and [`tangential`] entries share native mechanics.

/// Instantaneous compliant point loads for externally integrated links.
pub mod compliant;

/// Coupled normal and circular Coulomb friction on original articulated states.
pub mod friction;

/// Stateful, work-conjugate tangential contact on original articulated states.
pub mod tangential;

/// Continuous free trajectories joined by caller-located simultaneous impacts.
pub mod trajectory;

/// Configuration-admitted sustained contact under joint, body, and gravity loads.
pub mod step;

/// Simultaneous normal and Coulomb contacts with free and prescribed bases.
pub mod mixed;

use core::fmt;
use fs_contact::frictional_multicontact::FrictionalContactError;
use fs_contact::multicontact::{
    MultiImpactConfig, MultiImpactError, MultiImpactResult, NormalContactImpact,
    solve_normal_impacts,
};
#[cfg(test)]
use fs_ga::Twist;
use fs_ga::{GaError, Vec3, Wrench};
use fs_math::dd::Dd;
use fs_tribo::TriboError;
use mixed::{ContactResponse, ContactSystem};
use std::collections::BTreeMap;
use crate::kinetic_energy::MomentumWork;

#[cfg(test)]
mod momentum_tests;

use crate::articulated::contact_geometry::{self, ContactGeometryError, PointDirection as Term};
pub use crate::articulated::contact_geometry::{
    ArticulatedNormalContact, ContactCounterpart, LinkContactPoint,
};
use crate::articulated::{
    ArticulatedError, ArticulatedModel, FreeFloatingBaseState, FreeFloatingImpulseResponse,
    Kinematics, forward_kinematics,
};

/// Borrowed state of one independently free articulated tree.
#[derive(Debug, Clone, Copy)]
pub struct ArticulatedContactSystem<'a> {
    /// Validated articulated model.
    pub model: &'a ArticulatedModel,
    /// Base pose and body-coordinate twist at the event.
    pub base: FreeFloatingBaseState,
    /// Joint positions, unchanged by impact.
    pub joint_position: &'a [f64],
    /// Joint velocities before impact.
    pub joint_velocity: &'a [f64],
}

/// Complete candidate states are published only after global admission.
#[derive(Debug, Clone)]
pub struct ArticulatedContactResult<R = FreeFloatingImpulseResponse> {
    /// Updated native states and physical momenta in input-system order.
    pub responses: Vec<R>,
    /// Simultaneous scalar impulses in input-contact order, in N s.
    pub normal_impulses: Vec<f64>,
    /// Relative speeds measured from the actual returned states, in m/s.
    pub relative_normal_speeds_after: Vec<f64>,
    /// Full row-major contact inverse mass J M^-1 J^T, in inverse kilograms.
    pub delassus: Vec<f64>,
    /// Contact-law result, including predicted speeds and solver residuals.
    pub normal_law: MultiImpactResult,
    /// Signed plane work, in J; a representative source share under redundancy.
    pub plane_work: f64,
    /// Signed base-reaction work, in J; zero for free trees and a representative
    /// source share when contact impulses are nonunique.
    pub support_work: f64,
    /// Total plane and base work, in J. The admitted law determines this total
    /// even when individual contact impulses and support loads are nonunique.
    pub boundary_work: f64,
    /// Globally admitted impact loss, in joules; no heat partition is implied.
    pub dissipated_energy: f64,
    /// Actual kinetic change minus plane and base work plus admitted loss, in J.
    pub energy_balance_residual: f64,
    /// Total linear change minus prescribed plane and base impulses, in N s.
    pub linear_momentum_residual: Vec3,
    /// Total angular change minus plane and base angular impulses, in N m s.
    pub angular_momentum_residual: Vec3,
}

/// Atomic refusal of the complete multi-system event.
#[derive(Debug)]
pub enum ArticulatedContactError {
    /// Invalid geometry, indexing, or a request above the bounded event size.
    Invalid(&'static str),
    /// Dynamics or physical endpoint admission failed for one system.
    Dynamics {
        /// Input system whose evaluation refused.
        system_index: usize,
        /// Original dynamics refusal.
        error: ArticulatedError,
    },
    /// Geometry operation refused.
    Geometry(GaError),
    /// Shared simultaneous-contact law or generic solver refused.
    ContactLaw(MultiImpactError),
    /// Shared coupled normal/Coulomb law refused.
    FrictionLaw(FrictionalContactError),
    /// Shared directional normal/tangent Coulomb law refused.
    EllipticFrictionLaw(
        fs_contact::frictional_multicontact::elliptic::EllipticFrictionalContactError,
    ),
    /// Shared stateful tangential constitutive law refused.
    TangentialLaw(TriboError),
    /// Shared two-axis constitutive/body-compliance solve refused.
    TangentialMatrix(fs_tribo::tangential::matrix::MatrixTangentialError),
    /// Shared simultaneous retained-history tangential solve refused.
    TangentialContacts(fs_tribo::tangential::multiple::MultipleTangentialError),
    /// Original retained history could not be transported to the contact frame.
    TangentialTransport(fs_tribo::tangential::transport::TangentialTransportError),
    /// Redundant impulses lack an admitted total boundary-work witness.
    UnresolvedSupportWork,
    /// Dynamic witnesses do not share a normal line of action.
    NonCollinearContact {
        /// Contact whose paired forces would create an artificial couple.
        index: usize,
    },
    /// Actual endpoint failed the declared speed or global balance allowance.
    Unresolved(&'static str),
    /// Cancellation was observed before publishing any candidate state.
    Cancelled,
}

impl fmt::Display for ArticulatedContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) | Self::Unresolved(reason) => f.write_str(reason),
            Self::Dynamics {
                system_index,
                error,
            } => write!(f, "impact system {system_index}: {error}"),
            Self::Geometry(error) => write!(f, "impact geometry: {error}"),
            Self::ContactLaw(error) => write!(f, "simultaneous contact: {error}"),
            Self::FrictionLaw(error) => write!(f, "simultaneous frictional contact: {error}"),
            Self::EllipticFrictionLaw(error) => {
                write!(f, "simultaneous directional contact: {error}")
            }
            Self::TangentialLaw(error) => write!(f, "stateful tangential contact: {error}"),
            Self::TangentialMatrix(error) => write!(f, "two-axis tangential contact: {error}"),
            Self::TangentialContacts(error) => write!(f, "coupled tangential contacts: {error}"),
            Self::TangentialTransport(error) => write!(f, "tangential frame transport: {error}"),
            Self::UnresolvedSupportWork => {
                f.write_str("redundant impulses do not determine moving-support work")
            }
            Self::NonCollinearContact { index } => {
                write!(f, "contact {index} has no common normal line of action")
            }
            Self::Cancelled => f.write_str("articulated contact event cancelled"),
        }
    }
}
impl std::error::Error for ArticulatedContactError {}
impl From<GaError> for ArticulatedContactError {
    fn from(error: GaError) -> Self {
        Self::Geometry(error)
    }
}
impl From<MultiImpactError> for ArticulatedContactError {
    fn from(error: MultiImpactError) -> Self {
        if matches!(error, MultiImpactError::Cancelled) {
            Self::Cancelled
        } else {
            Self::ContactLaw(error)
        }
    }
}
impl From<FrictionalContactError> for ArticulatedContactError {
    fn from(error: FrictionalContactError) -> Self {
        if matches!(error, FrictionalContactError::Cancelled) {
            Self::Cancelled
        } else {
            Self::FrictionLaw(error)
        }
    }
}
impl From<fs_contact::frictional_multicontact::elliptic::EllipticFrictionalContactError>
    for ArticulatedContactError
{
    fn from(
        error: fs_contact::frictional_multicontact::elliptic::EllipticFrictionalContactError,
    ) -> Self {
        use fs_contact::frictional_multicontact::elliptic::EllipticFrictionalContactError;
        if matches!(error, EllipticFrictionalContactError::Cancelled) {
            Self::Cancelled
        } else {
            Self::EllipticFrictionLaw(error)
        }
    }
}
impl From<TriboError> for ArticulatedContactError {
    fn from(error: TriboError) -> Self {
        Self::TangentialLaw(error)
    }
}
impl From<fs_tribo::tangential::matrix::MatrixTangentialError> for ArticulatedContactError {
    fn from(error: fs_tribo::tangential::matrix::MatrixTangentialError) -> Self {
        if matches!(
            error,
            fs_tribo::tangential::matrix::MatrixTangentialError::Cancelled
        ) {
            Self::Cancelled
        } else {
            Self::TangentialMatrix(error)
        }
    }
}

impl From<fs_tribo::tangential::multiple::MultipleTangentialError> for ArticulatedContactError {
    fn from(error: fs_tribo::tangential::multiple::MultipleTangentialError) -> Self {
        if matches!(
            error,
            fs_tribo::tangential::multiple::MultipleTangentialError::Cancelled
        ) {
            Self::Cancelled
        } else {
            Self::TangentialContacts(error)
        }
    }
}

impl From<fs_tribo::tangential::transport::TangentialTransportError> for ArticulatedContactError {
    fn from(error: fs_tribo::tangential::transport::TangentialTransportError) -> Self {
        if matches!(
            error,
            fs_tribo::tangential::transport::TangentialTransportError::Cancelled
        ) {
            Self::Cancelled
        } else {
            Self::TangentialTransport(error)
        }
    }
}

impl From<ContactGeometryError> for ArticulatedContactError {
    fn from(error: ContactGeometryError) -> Self {
        match error {
            ContactGeometryError::Invalid(reason) => Self::Invalid(reason),
            ContactGeometryError::NonCollinearContact { index } => {
                Self::NonCollinearContact { index }
            }
            ContactGeometryError::Geometry(error) => Self::Geometry(error),
        }
    }
}
struct Prepared {
    first: Term,
    second: Option<Term>,
    axis_world: Vec3,
    world_point: Vec3,
    plane_speed: f64,
    /// Only active normal rows carry a nonpenetration speed bound.
    minimum_speed: Option<f64>,
}
impl Prepared {
    fn terms(&self) -> impl Iterator<Item = Term> + '_ {
        core::iter::once(self.first).chain(self.second)
    }
    fn velocity(&self, kinematics: &[Kinematics]) -> f64 {
        contact_geometry::relative_row_speed(self.first, self.second, self.plane_speed, kinematics)
    }
}

/// Resolve up to 64 supplied normal contacts over at most 128 articulated trees.
///
/// One global contact-space solve precedes one accumulated physical impulse
/// application per system. Each inverse-mass probe visits only its one or two
/// involved systems. Body-pair impulses are equal and opposite on one normal
/// line, preserving global angular as well as linear momentum. Prescribed
/// planes contribute explicit external impulse and signed work.
///
/// All gaps must be nonnegative. Redundant rows may determine body motion with
/// a nonunique impulse distribution; the law retains that distinction. Such
/// events require the active preimpact speed to lie in the mobility range;
/// the native Gram structure then also determines total support work. Invalid
/// restitution candidates, unresolved endpoint balances and cancellation
/// refuse atomically. No friction, contact detection, penetration repair,
/// continuous forcing, or timestep advancement is performed.
pub fn resolve_articulated_contacts(
    systems: &[ArticulatedContactSystem<'_>],
    contacts: &[ArticulatedNormalContact],
    config: MultiImpactConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<ArticulatedContactResult, ArticulatedContactError> {
    resolve_contacts(systems, contacts, config, cancelled)
}

fn resolve_contacts<S: ContactSystem>(
    systems: &[S],
    contacts: &[ArticulatedNormalContact],
    config: MultiImpactConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<ArticulatedContactResult<S::Response>, ArticulatedContactError> {
    if contacts.len() > 64 || contacts.len() > config.solver.max_variables || systems.len() > 128 {
        return Err(ArticulatedContactError::Invalid(
            "articulated contact event exceeds its size cap",
        ));
    }
    let mut workspace = EventWorkspace::new(systems, &mut cancelled)?;
    let mut prepared = Vec::with_capacity(contacts.len());
    let mut laws = Vec::with_capacity(contacts.len());
    for (index, contact) in contacts.iter().enumerate() {
        poll(&mut cancelled)?;
        let geometry = contact_geometry::prepare_normal_contact(contact, index, &workspace.before)?;
        let item = Prepared {
            first: geometry.first,
            second: geometry.second,
            axis_world: geometry.axis_world,
            world_point: geometry.world_point,
            plane_speed: geometry.plane_speed,
            minimum_speed: (geometry.gap <= contact.activation_tolerance).then_some(0.0),
        };
        laws.push(NormalContactImpact {
            gap: geometry.gap,
            activation_tolerance: contact.activation_tolerance,
            relative_normal_speed: geometry.relative_normal_speed,
            restitution: contact.restitution,
        });
        prepared.push(item);
    }
    let delassus = workspace.delassus(systems, &prepared, &mut cancelled)?;
    let velocity_tolerance = config.solver.gradient_tolerance;
    let energy_tolerance = config.energy_tolerance;
    let law = solve_normal_impacts(&laws, &delassus, config, &mut cancelled)?;
    let mechanics = workspace.apply(
        systems,
        &prepared,
        EventResponse {
            impulses: &law.normal_impulses,
            predicted_speeds: &law.relative_normal_speeds_after,
            stored_energy_change: 0.0,
            dissipated_energy: law.dissipated_energy,
            velocity_tolerance,
            energy_tolerance,
        },
        &mut cancelled,
    )?;
    Ok(ArticulatedContactResult {
        responses: mechanics.responses,
        normal_impulses: law.normal_impulses.clone(),
        relative_normal_speeds_after: mechanics.speeds_after,
        delassus,
        plane_work: mechanics.plane_work,
        support_work: mechanics.support_work,
        boundary_work: mechanics.boundary_work,
        dissipated_energy: law.dissipated_energy,
        normal_law: law,
        energy_balance_residual: mechanics.energy_balance_residual,
        linear_momentum_residual: mechanics.linear_momentum_residual,
        angular_momentum_residual: mechanics.angular_momentum_residual,
    })
}

// The normal and frictional laws share one original articulated inverse-mass
// action and one independent physical endpoint audit. A row can be normal or
// tangent; no surrogate link mass or separate friction impulse update exists.
#[derive(Clone)]
struct EventWorkspace {
    before: Vec<Kinematics>,
    loads: Vec<Vec<Wrench>>,
    joint_impulses: Vec<Vec<f64>>,
}
struct EventResponse<'a> {
    impulses: &'a [f64],
    predicted_speeds: &'a [f64],
    // Zero for impact-only laws. Stateful shear can release this storage into
    // positive body kinetic work while total physical dissipation stays >= 0.
    stored_energy_change: f64,
    dissipated_energy: f64,
    velocity_tolerance: f64,
    energy_tolerance: f64,
}
struct EventResult<R = FreeFloatingImpulseResponse> {
    responses: Vec<R>,
    speeds_after: Vec<f64>,
    plane_work: f64,
    support_work: f64,
    boundary_work: f64,
    kinetic_energy_change: f64,
    energy_balance_residual: f64,
    linear_momentum_residual: Vec3,
    angular_momentum_residual: Vec3,
    endpoint_velocity_residual: f64,
}
impl EventWorkspace {
    fn new<S: ContactSystem>(
        systems: &[S],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Self, ArticulatedContactError> {
        let mut before = Vec::with_capacity(systems.len());
        let mut loads = Vec::with_capacity(systems.len());
        let mut joint_impulses = Vec::with_capacity(systems.len());
        for (index, system) in systems.iter().enumerate() {
            poll(cancelled)?;
            let system = system.system_view();
            before.push(dynamics(
                index,
                forward_kinematics(
                    system.model,
                    system.base,
                    system.joint_position,
                    system.joint_velocity,
                ),
            )?);
            loads.push(vec![Wrench::default(); system.model.link_count()]);
            joint_impulses.push(vec![0.0; system.model.dof_count()]);
        }
        Ok(Self {
            before,
            loads,
            joint_impulses,
        })
    }

    fn delassus<S: ContactSystem>(
        &mut self,
        systems: &[S],
        prepared: &[Prepared],
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f64>, ArticulatedContactError> {
        let count = prepared.len();
        let mut delassus = vec![0.0; count * count];
        for (column, contact) in prepared.iter().enumerate() {
            for (side, term) in contact.terms().enumerate() {
                let system_index = term.point.system_index;
                if side == 1 && system_index == contact.first.point.system_index {
                    continue;
                }
                poll(cancelled)?;
                for term in contact
                    .terms()
                    .filter(|term| term.point.system_index == system_index)
                {
                    add_load(
                        &mut self.loads[system_index][term.point.link_index],
                        term.direction,
                        1.0,
                    )?;
                }
                let system = &systems[system_index];
                let delta = dynamics(
                    system_index,
                    system.inverse_mass(
                        &self.joint_impulses[system_index],
                        &self.loads[system_index],
                    ),
                )?;
                for (row, other) in prepared.iter().enumerate() {
                    for term in other
                        .terms()
                        .filter(|term| term.point.system_index == system_index)
                    {
                        delassus[row * count + column] = finite(
                            delassus[row * count + column]
                                + term.direction.pairing(delta.body[term.point.link_index]),
                        )?;
                    }
                }
                for term in contact
                    .terms()
                    .filter(|term| term.point.system_index == system_index)
                {
                    self.loads[system_index][term.point.link_index] = Wrench::default();
                }
            }
        }
        Ok(delassus)
    }

    fn apply<S: ContactSystem>(
        self,
        systems: &[S],
        prepared: &[Prepared],
        law: EventResponse<'_>,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<EventResult<S::Response>, ArticulatedContactError> {
        self.apply_with_source_work(systems, prepared, law, 0.0, cancelled)
    }

    // A continuous driven friction phase applies the integrated drive and
    // friction impulses together. Its source work is integrated along the
    // actual relative path; it is neither negative storage nor negative heat.
    fn apply_with_source_work<S: ContactSystem>(
        mut self,
        systems: &[S],
        prepared: &[Prepared],
        law: EventResponse<'_>,
        source_work: f64,
        cancelled: &mut impl FnMut() -> bool,
    ) -> Result<EventResult<S::Response>, ArticulatedContactError> {
        finite(source_work)?;
        let mut plane_work_sum = MomentumWork::default();
        let mut support_work_sum = MomentumWork::default();
        let mut external_linear = VectorSum::default();
        let mut external_angular = VectorSum::default();
        // Scratch grows with touched links, not with every link in every tree.
        // A contact law solves all rows at the original common state; retain
        // their resultant before rounding each native link wrench once.
        let mut resultants = BTreeMap::<(usize, usize), WrenchSum>::new();
        let mut linear_impulse_scale = 0.0;
        let mut angular_impulse_scale = 0.0;
        for (contact, &impulse) in prepared.iter().zip(law.impulses) {
            poll(cancelled)?;
            for term in contact.terms() {
                resultants
                    .entry((term.point.system_index, term.point.link_index))
                    .or_default()
                    .add(term.direction, impulse)?;
                // Retain the magnitudes before cancellation: equal/opposite
                // contacts and spin/orbital terms can sum to exactly zero.
                let pose =
                    self.before[term.point.system_index].world_from_link[term.point.link_index];
                let force = pose.rotation().rotate(term.direction.force)?.scale(impulse);
                let spin = pose
                    .rotation()
                    .rotate(term.direction.torque)?
                    .scale(impulse);
                let orbital = pose.translation().cross(force);
                linear_impulse_scale = finite(linear_impulse_scale + magnitude(force))?;
                angular_impulse_scale =
                    finite(angular_impulse_scale + magnitude(spin) + magnitude(orbital))?;
            }
            if contact.second.is_none() {
                let linear = contact.axis_world.scale(impulse);
                external_linear.add(linear)?;
                external_angular.add(contact.world_point.cross(linear))?;
                plane_work_sum.add_product(
                    Dd::from_f64(contact.plane_speed),
                    Dd::from_f64(impulse),
                );
            }
        }
        for ((system, link), resultant) in resultants {
            self.loads[system][link] = resultant.value()?;
        }
        let plane_work = finite(plane_work_sum.total().to_f64())?;
        let mut responses = Vec::with_capacity(systems.len());
        let mut after = Vec::with_capacity(systems.len());
        let mut energy_change_sum = MomentumWork::default();
        let mut energy_scale = plane_work.abs()
            + law.dissipated_energy.abs()
            + law.stored_energy_change.abs()
            + source_work.abs();
        let mut linear_change = VectorSum::default();
        let mut angular_change = VectorSum::default();
        let mut linear_scale = linear_impulse_scale + magnitude(external_linear.value()?);
        let mut angular_scale = angular_impulse_scale + magnitude(external_angular.value()?);
        for (index, system) in systems.iter().enumerate() {
            poll(cancelled)?;
            let input = system.system_view();
            let response = dynamics(
                index,
                system.apply(&self.joint_impulses[index], &self.loads[index]),
            )?;
            let view = response.impulse_view();
            after.push(dynamics(
                index,
                forward_kinematics(
                    input.model,
                    view.base_after,
                    input.joint_position,
                    view.joint_velocity_after,
                ),
            )?);
            let initial = view.momentum_before;
            let final_state = view.momentum_after;
            energy_change_sum.merge(view.kinetic_energy_change);
            // The accuracy allowance belongs to this event's energy exchange.
            // An unchanged translating/spinning inventory must not license a
            // wrong contact loss or unmodeled gain of energy.
            energy_scale = finite(
                energy_scale + view.kinetic_energy_change.total().to_f64().abs(),
            )?;
            linear_change.add(view.linear_momentum_change_world)?;
            angular_change.add(view.angular_momentum_change_world)?;
            if let Some((impulse, work)) = view.support {
                // The native constrained solve owns these reactions. They are
                // external to the assembled moving trees, not lost momentum.
                external_linear.add(impulse.force)?;
                external_angular.add(impulse.torque)?;
                linear_scale = finite(linear_scale + magnitude(impulse.force))?;
                angular_scale = finite(angular_scale + magnitude(impulse.torque))?;
                support_work_sum.merge(work);
                energy_scale = finite(energy_scale + finite(work.total().to_f64())?.abs())?;
            }
            linear_scale = finite(
                linear_scale
                    + magnitude(initial.linear_momentum_world)
                    + magnitude(final_state.linear_momentum_world),
            )?;
            angular_scale = finite(
                angular_scale
                    + magnitude(initial.angular_momentum_world)
                    + magnitude(final_state.angular_momentum_world),
            )?;
            // A free tree may have zero total momentum while individual links
            // carry large opposite linear/spin momenta. Their cancellation is
            // not a zero roundoff scale. Retain the original link contributions
            // at both endpoints, including the separate COM and world arms.
            for kinematics in [&self.before[index], &after[index]] {
                for (link_index, link) in input.model.links().iter().enumerate() {
                    if link_index % 64 == 0 {
                        poll(cancelled)?;
                    }
                    let pose = kinematics.world_from_link[link_index];
                    let velocity = kinematics.body_twist[link_index];
                    let body_momentum = dynamics(index, link.inertia().momentum(velocity))?;
                    let linear = pose.rotation().rotate(body_momentum.force)?;
                    let spin = pose
                        .rotation()
                        .rotate(link.inertia().inertia_com().apply(velocity.angular))?;
                    let com_arm = pose
                        .rotation()
                        .rotate(link.inertia().center_of_mass().cross(body_momentum.force))?;
                    let world_arm = pose.translation().cross(linear);
                    linear_scale = finite(linear_scale + magnitude(linear))?;
                    angular_scale = finite(
                        angular_scale + magnitude(spin) + magnitude(com_arm) + magnitude(world_arm),
                    )?;
                }
            }
            responses.push(response);
        }
        let roundoff = 4096.0 * f64::EPSILON;
        let mut speeds_after = Vec::with_capacity(prepared.len());
        let mut endpoint_velocity_residual = 0.0_f64;
        for (index, contact) in prepared.iter().enumerate() {
            let actual = finite(contact.velocity(&after))?;
            let predicted = law.predicted_speeds[index];
            let allowance = law.velocity_tolerance
                + roundoff
                    * contact
                        .velocity(&self.before)
                        .abs()
                        .max(predicted.abs())
                        .max(actual.abs());
            if (actual - predicted).abs() > allowance
                || contact
                    .minimum_speed
                    .is_some_and(|minimum| actual < minimum - allowance)
            {
                return Err(ArticulatedContactError::Unresolved(
                    "actual contact velocity failed admission",
                ));
            }
            endpoint_velocity_residual = endpoint_velocity_residual.max((actual - predicted).abs());
            speeds_after.push(actual);
        }
        let energy_change = finite(energy_change_sum.total().to_f64())?;
        let mut boundary_work_sum = plane_work_sum;
        boundary_work_sum.merge(support_work_sum);
        let boundary_work = finite(boundary_work_sum.total().to_f64())?;
        let stored_and_mechanical_sum = energy_change_sum.difference(boundary_work_sum)
            + Dd::from_f64(law.stored_energy_change)
            - Dd::from_f64(source_work);
        let stored_and_mechanical_work = finite(stored_and_mechanical_sum.to_f64())?;
        let energy_balance_residual =
            finite((stored_and_mechanical_sum + Dd::from_f64(law.dissipated_energy)).to_f64())?;
        let energy_allowance = finite(law.energy_tolerance + roundoff * energy_scale)?;
        if stored_and_mechanical_work > energy_allowance
            || energy_balance_residual.abs() > energy_allowance
        {
            return Err(ArticulatedContactError::Unresolved(
                "actual global kinetic and contact energy failed admission",
            ));
        }
        let linear_momentum_residual = linear_change.difference(external_linear)?;
        let angular_momentum_residual = angular_change.difference(external_angular)?;
        if magnitude(linear_momentum_residual) > roundoff * linear_scale
            || magnitude(angular_momentum_residual) > roundoff * angular_scale
        {
            return Err(ArticulatedContactError::Unresolved(
                "actual global impact momentum failed admission",
            ));
        }
        poll(cancelled)?;
        Ok(EventResult {
            responses,
            speeds_after,
            plane_work,
            support_work: finite(support_work_sum.total().to_f64())?,
            boundary_work,
            kinetic_energy_change: energy_change,
            energy_balance_residual,
            linear_momentum_residual,
            angular_momentum_residual,
            endpoint_velocity_residual,
        })
    }
}

/// Contact resultants and endpoint balances retain cancellation before their
/// one rounding to the native f64 state/receipt. In particular, a small impulse
/// between opposing large impulses must survive an arbitrary contact order.
#[derive(Clone, Copy, Default)]
struct VectorSum([Dd; 3]);
impl VectorSum {
    fn add(&mut self, value: Vec3) -> Result<(), ArticulatedContactError> {
        vector(value)?;
        for (sum, component) in self.0.iter_mut().zip([value.x, value.y, value.z]) {
            *sum = *sum + Dd::from_f64(component);
        }
        Ok(())
    }

    fn value(self) -> Result<Vec3, ArticulatedContactError> {
        let value = Vec3::new(self.0[0].to_f64(), self.0[1].to_f64(), self.0[2].to_f64());
        vector(value)?;
        Ok(value)
    }

    fn difference(self, other: Self) -> Result<Vec3, ArticulatedContactError> {
        Self(core::array::from_fn(|axis| self.0[axis] - other.0[axis])).value()
    }
}

#[derive(Default)]
struct WrenchSum {
    force: VectorSum,
    torque: VectorSum,
}
impl WrenchSum {
    fn add(&mut self, direction: Wrench, impulse: f64) -> Result<(), ArticulatedContactError> {
        self.force.add(direction.force.scale(impulse))?;
        self.torque.add(direction.torque.scale(impulse))
    }

    fn value(self) -> Result<Wrench, ArticulatedContactError> {
        Ok(Wrench::new(self.torque.value()?, self.force.value()?))
    }
}

fn prepare_point(
    point: LinkContactPoint,
    normal: Vec3,
    kinematics: &[Kinematics],
) -> Result<(Term, Vec3), ArticulatedContactError> {
    contact_geometry::prepare_point(point, normal, kinematics).map_err(Into::into)
}
fn add_load(
    load: &mut Wrench,
    direction: Wrench,
    magnitude: f64,
) -> Result<(), ArticulatedContactError> {
    load.torque = load.torque + direction.torque.scale(magnitude);
    load.force = load.force + direction.force.scale(magnitude);
    vector(load.torque)?;
    vector(load.force)
}
fn unit_normal(normal: Vec3) -> Result<Vec3, ArticulatedContactError> {
    contact_geometry::unit_normal(normal).map_err(Into::into)
}
fn magnitude(value: Vec3) -> f64 {
    value.x.abs().max(value.y.abs()).max(value.z.abs())
}
fn vector(value: Vec3) -> Result<(), ArticulatedContactError> {
    finite(value.x)?;
    finite(value.y)?;
    finite(value.z)?;
    Ok(())
}
fn finite(value: f64) -> Result<f64, ArticulatedContactError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ArticulatedContactError::Invalid(
            "nonfinite impact arithmetic",
        ))
    }
}
fn dynamics<T>(
    system_index: usize,
    result: Result<T, ArticulatedError>,
) -> Result<T, ArticulatedContactError> {
    result.map_err(|error| ArticulatedContactError::Dynamics {
        system_index,
        error,
    })
}
fn poll(cancelled: &mut impl FnMut() -> bool) -> Result<(), ArticulatedContactError> {
    if cancelled() {
        Err(ArticulatedContactError::Cancelled)
    } else {
        Ok(())
    }
}
