//! Coupled normal and circular Coulomb impacts on articulated trees with
//! tangential/spin contact surface velocities (`surfacevel[3]` and 6D per-geom).
//!
//! Reuses `EventWorkspace`, ABA `delassus`, `prepare_contact_frame`, and
//! `EventWorkspace::apply_with_source_work` without modifying existing
//! `ArticulatedFrictionalContact` struct literals.
//!
//! Sign convention matches `fs_contact::frictional_multicontact::surfacevel`
//! and MuJoCo 4.0--4.1 (`engine_collision_driver.c:3088-3118`,
//! `engine_core_util.c:1820-1833`, `engine_core_constraint.c:4407-4444`):
//! relative surface velocity is `point - other` (`geom_b - geom_a`), and
//! external surface-drive work is `source_work = sum (-p_t . v_surf_t)`.

use super::super::{
    ArticulatedContactError, ArticulatedContactSystem, ContactCounterpart, ContactSystem,
    EventResponse, EventWorkspace, Prepared, finite, poll,
};
use super::{ArticulatedFrictionalContact, ArticulatedFrictionalContactResult, admit_support_work};
use crate::articulated::FreeFloatingImpulseResponse;
use crate::articulated::contact_geometry::prepare_contact_frame;
use fs_contact::frictional_multicontact::surfacevel::{
    FrictionalSurfaceContact, GeomSurfaceVelocity, SurfaceEnergyReceipt,
    relative_contact_surface_velocity, solve_surface_frictional_contacts,
    validate_surface_velocity,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactResult, MAX_FRICTIONAL_CONTACTS,
};
use fs_ga::{So3, Vec3};
use fs_math::dd::Dd;

const IDENTITY_MAT3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Source specification for an articulated contact's relative surface velocity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ArticulatedSurfaceVelocitySource {
    /// Direct contact-frame `[v_t1 (m/s), v_t2 (m/s), omega_spin (rad/s)]`
    /// representing `point - other` (`geom_b - geom_a`).
    ContactFrame([f64; 3]),
    /// Per-link local 6D surface velocities evaluated at each link's native
    /// `world_from_link` pose. For [`ContactCounterpart::PrescribedPlane`],
    /// `other` is evaluated with identity orientation at `point_world`.
    LinkLocal {
        /// Local 6D surface velocity on `contact.point` (`geom_b`, receives `+p`).
        point: GeomSurfaceVelocity,
        /// Local 6D surface velocity on `contact.other` (`geom_a`, receives `-p`).
        other: GeomSurfaceVelocity,
    },
    /// Explicit world-space geometry poses and local 6D velocities for offset
    /// sub-geoms (e.g. powered rollers, spinning turntables, tracked links).
    GeomPair {
        /// World origin of `contact.point`'s geometry (`geom_b`), in m.
        point_pos_world: Vec3,
        /// Orientation mapping `point` geometry-local vectors to world.
        point_rot_world_from_local: So3,
        /// Local 6D velocity of `contact.point`'s geometry (`geom_b`).
        point_velocity: GeomSurfaceVelocity,
        /// World origin of `contact.other`'s geometry (`geom_a`), in m.
        other_pos_world: Vec3,
        /// Orientation mapping `other` geometry-local vectors to world.
        other_rot_world_from_local: So3,
        /// Local 6D velocity of `contact.other`'s geometry (`geom_a`).
        other_velocity: GeomSurfaceVelocity,
    },
}

impl Default for ArticulatedSurfaceVelocitySource {
    fn default() -> Self {
        Self::ContactFrame([0.0; 3])
    }
}

/// Articulated frictional contact paired with a tangential/spin surface
/// velocity specification (defaulting to `[0.0; 3]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatedSurfaceFrictionalContact {
    /// Underlying link contact witness, friction coefficient, and normal law.
    pub contact: ArticulatedFrictionalContact,
    /// Relative surface velocity source (defaults to `[0.0; 3]`).
    pub surface_velocity: ArticulatedSurfaceVelocitySource,
}

impl ArticulatedSurfaceFrictionalContact {
    /// Wrap an [`ArticulatedFrictionalContact`] with zero surface velocity.
    #[must_use]
    pub const fn new(contact: ArticulatedFrictionalContact) -> Self {
        Self {
            contact,
            surface_velocity: ArticulatedSurfaceVelocitySource::ContactFrame([0.0; 3]),
        }
    }

    /// Wrap an [`ArticulatedFrictionalContact`] with a contact-frame `[v_t1, v_t2, omega_spin]`.
    #[must_use]
    pub const fn from_contact_frame(
        contact: ArticulatedFrictionalContact,
        surface_velocity_tangent: [f64; 3],
    ) -> Self {
        Self {
            contact,
            surface_velocity: ArticulatedSurfaceVelocitySource::ContactFrame(
                surface_velocity_tangent,
            ),
        }
    }

    /// Wrap an [`ArticulatedFrictionalContact`] with link-local 6D surface velocities.
    #[must_use]
    pub const fn from_link_local(
        contact: ArticulatedFrictionalContact,
        point: GeomSurfaceVelocity,
        other: GeomSurfaceVelocity,
    ) -> Self {
        Self {
            contact,
            surface_velocity: ArticulatedSurfaceVelocitySource::LinkLocal { point, other },
        }
    }
}

impl From<ArticulatedFrictionalContact> for ArticulatedSurfaceFrictionalContact {
    fn from(contact: ArticulatedFrictionalContact) -> Self {
        Self::new(contact)
    }
}

/// Complete receipt for an articulated frictional contact event with external
/// surface-drive velocities.
#[derive(Debug, Clone)]
pub struct ArticulatedSurfaceFrictionalContactResult<
    R = FrictionalContactResult,
    S = FreeFloatingImpulseResponse,
> {
    /// Native articulated contact result (with `energy_balance_residual`
    /// accounting for both `boundary_work` and `surface_drive_work_j`).
    pub result: ArticulatedFrictionalContactResult<R, S>,
    /// Resolved contact-frame `[v_t1, v_t2, omega_spin]` per contact, ordered
    /// identically to `result.contact_ids`.
    pub surface_velocities_tangent: Vec<[f64; 3]>,
    /// External surface-drive energy `-sum p_t . v_surf_t`, in J.
    pub surface_drive_work_j: f64,
    /// Total external work supplied (`boundary_work + surface_drive_work_j`), in J.
    pub source_j: f64,
    /// Total actual system kinetic-energy change, in J.
    pub kinetic_energy_change_j: f64,
    /// Nonnegative normal contact dissipation `(-normal_relative_work_j).max(0.0)`, in J.
    pub normal_dissipated_j: f64,
    /// Nonnegative tangential slip dissipation `(-tangential_slip_work_j).max(0.0)`, in J.
    pub tangential_dissipated_j: f64,
    /// First-law energy accounting receipt (`source_j - stored_j - dissipated_j - numerical_loss_j`).
    pub receipt: SurfaceEnergyReceipt,
}

fn vec3_array(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn so3_to_row_major_mat3(rot: So3) -> Result<[[f64; 3]; 3], ArticulatedContactError> {
    let c0 = rot.rotate(Vec3::new(1.0, 0.0, 0.0))?;
    let c1 = rot.rotate(Vec3::new(0.0, 1.0, 0.0))?;
    let c2 = rot.rotate(Vec3::new(0.0, 0.0, 1.0))?;
    Ok([[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]])
}

fn resolve_surface_velocity(
    workspace: &EventWorkspace,
    entry: ArticulatedSurfaceFrictionalContact,
    axes_world: [Vec3; 3],
    contact_pos_world: [f64; 3],
) -> Result<[f64; 3], ArticulatedContactError> {
    let axes = axes_world.map(vec3_array);
    match entry.surface_velocity {
        ArticulatedSurfaceVelocitySource::ContactFrame(sv) => {
            validate_surface_velocity(sv)?;
            Ok(sv)
        }
        ArticulatedSurfaceVelocitySource::LinkLocal { point, other } => {
            let pt = entry.contact.point;
            let pose_b = workspace.before[pt.system_index].world_from_link[pt.link_index];
            let pos_b = vec3_array(pose_b.translation());
            let rot_b = so3_to_row_major_mat3(pose_b.rotation())?;
            let (pos_a, rot_a) = match entry.contact.other {
                ContactCounterpart::Body(other_pt) => {
                    let pose_a = workspace.before[other_pt.system_index].world_from_link
                        [other_pt.link_index];
                    (
                        vec3_array(pose_a.translation()),
                        so3_to_row_major_mat3(pose_a.rotation())?,
                    )
                }
                ContactCounterpart::PrescribedPlane { point_world, .. } => {
                    (vec3_array(point_world), IDENTITY_MAT3)
                }
            };
            Ok(relative_contact_surface_velocity(
                other,
                pos_a,
                rot_a,
                point,
                pos_b,
                rot_b,
                contact_pos_world,
                axes,
            )?)
        }
        ArticulatedSurfaceVelocitySource::GeomPair {
            point_pos_world,
            point_rot_world_from_local,
            point_velocity,
            other_pos_world,
            other_rot_world_from_local,
            other_velocity,
        } => Ok(relative_contact_surface_velocity(
            other_velocity,
            vec3_array(other_pos_world),
            so3_to_row_major_mat3(other_rot_world_from_local)?,
            point_velocity,
            vec3_array(point_pos_world),
            so3_to_row_major_mat3(point_rot_world_from_local)?,
            contact_pos_world,
            axes,
        )?),
    }
}

/// Resolve supplied frictional contacts with tangential/spin surface velocities
/// over freely moving articulated trees.
///
/// Atomic refusal: borrows `systems` without mutation and returns no response
/// on non-finite surface velocity, solver refusal, or endpoint balance failure.
pub fn resolve_articulated_surface_frictional_contacts(
    systems: &[ArticulatedContactSystem<'_>],
    contacts: &[ArticulatedSurfaceFrictionalContact],
    config: FrictionalContactConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<ArticulatedSurfaceFrictionalContactResult, ArticulatedContactError> {
    resolve_surface_event(systems, contacts, config, cancelled)
}

#[allow(clippy::too_many_lines)]
fn resolve_surface_event<S: ContactSystem>(
    systems: &[S],
    contacts: &[ArticulatedSurfaceFrictionalContact],
    config: FrictionalContactConfig,
    mut cancelled: impl FnMut() -> bool,
) -> Result<
    ArticulatedSurfaceFrictionalContactResult<FrictionalContactResult, S::Response>,
    ArticulatedContactError,
> {
    poll(&mut cancelled)?;
    if contacts.len() > MAX_FRICTIONAL_CONTACTS
        || contacts.len() > config.maximum_contacts
        || systems.len() > 128
    {
        return Err(ArticulatedContactError::Invalid(
            "articulated frictional event exceeds its size cap",
        ));
    }
    let mut order: Vec<_> = (0..contacts.len()).collect();
    order.sort_unstable_by_key(|&index| contacts[index].contact.id);
    if order
        .windows(2)
        .any(|pair| contacts[pair[0]].contact.id == contacts[pair[1]].contact.id)
    {
        return Err(ArticulatedContactError::Invalid(
            "duplicate contact identity",
        ));
    }
    let mut workspace = EventWorkspace::new(systems, &mut cancelled)?;
    let mut prepared = Vec::with_capacity(3 * contacts.len());
    let mut laws = Vec::with_capacity(contacts.len());
    let mut surface_velocities = Vec::with_capacity(contacts.len());
    let base_contacts: Vec<ArticulatedFrictionalContact> =
        contacts.iter().map(|entry| entry.contact).collect();
    for &index in &order {
        poll(&mut cancelled)?;
        let entry = contacts[index];
        let c = entry.contact;
        let geometry = prepare_contact_frame(
            c.point,
            c.other,
            c.normal_world,
            c.tangent_world,
            index,
            &workspace.before,
        )
        .map_err(ArticulatedContactError::from)?;
        for (axis_index, row) in geometry.rows.iter().enumerate() {
            prepared.push(Prepared {
                first: row.first,
                second: row.second,
                axis_world: row.axis_world,
                world_point: row.world_point,
                plane_speed: row.plane_speed,
                minimum_speed: (axis_index == 0 && row.gap <= c.activation_tolerance)
                    .then_some(0.0),
            });
        }
        let axes_world = geometry.rows.map(|row| row.axis_world);
        let p_a = geometry.rows[0].world_point;
        let p_b = geometry.counterpart_point_world;
        let contact_pos_world = [
            0.5 * (p_a.x + p_b.x),
            0.5 * (p_a.y + p_b.y),
            0.5 * (p_a.z + p_b.z),
        ];
        let sv = resolve_surface_velocity(&workspace, entry, axes_world, contact_pos_world)?;
        surface_velocities.push(sv);
        laws.push(FrictionalSurfaceContact::with_surface_velocity(
            FrictionalContact {
                id: c.id,
                gap: geometry.rows[0].gap,
                activation_tolerance: c.activation_tolerance,
                relative_velocity: geometry.rows.map(|row| row.relative_normal_speed),
                friction_coefficient: c.friction_coefficient,
                normal_law: c.normal_law,
            },
            sv,
        ));
        poll(&mut cancelled)?;
    }
    let delassus = workspace.delassus(systems, &prepared, &mut cancelled)?;
    let contact = solve_surface_frictional_contacts(&laws, &delassus, config, &mut cancelled)?;
    admit_support_work(&contact, &base_contacts, &order)?;
    let mut source_sum = Dd::ZERO;
    for (p, sv) in contact.impulses.iter().zip(&surface_velocities) {
        if sv[0] != 0.0 {
            source_sum = source_sum - Dd::from_f64(p[1]) * Dd::from_f64(sv[0]);
        }
        if sv[1] != 0.0 {
            source_sum = source_sum - Dd::from_f64(p[2]) * Dd::from_f64(sv[1]);
        }
    }
    let surface_drive_work_j = finite(source_sum.to_f64())?;
    let source_diff = (source_sum - Dd::from_f64(contact.surface_drive_work_j))
        .to_f64()
        .abs();
    let source_allowance =
        finite(config.energy_tolerance + 4096.0 * f64::EPSILON * surface_drive_work_j.abs())?;
    if !source_diff.is_finite() || source_diff > source_allowance {
        return Err(ArticulatedContactError::Unresolved(
            "surface-drive work failed independent reconstruction",
        ));
    }
    let impulses: Vec<_> = contact.impulses.iter().flatten().copied().collect();
    let predicted_speeds: Vec<_> = contact
        .relative_velocities_after
        .iter()
        .flatten()
        .copied()
        .collect();
    let mechanics = workspace.apply_with_source_work(
        systems,
        &prepared,
        EventResponse {
            impulses: &impulses,
            predicted_speeds: &predicted_speeds,
            stored_energy_change: 0.0,
            dissipated_energy: contact.dissipated_energy,
            velocity_tolerance: config.velocity_tolerance,
            energy_tolerance: config.energy_tolerance,
        },
        surface_drive_work_j,
        &mut cancelled,
    )?;
    let source_j = finite((Dd::from_f64(mechanics.boundary_work) + source_sum).to_f64())?;
    let normal_dissipated_j = (-contact.normal_relative_work_j).max(0.0);
    let tangential_dissipated_j = (-contact.tangential_slip_work_j).max(0.0);
    let receipt = SurfaceEnergyReceipt::from_balance(
        source_j,
        mechanics.kinetic_energy_change,
        contact.dissipated_energy,
        -contact.passivity_residual,
    );
    Ok(ArticulatedSurfaceFrictionalContactResult {
        result: ArticulatedFrictionalContactResult {
            contact_ids: order.iter().map(|&index| base_contacts[index].id).collect(),
            responses: mechanics.responses,
            contact,
            relative_velocities_after: mechanics
                .speeds_after
                .chunks_exact(3)
                .map(|row| [row[0], row[1], row[2]])
                .collect(),
            delassus,
            plane_work: mechanics.plane_work,
            support_work: mechanics.support_work,
            boundary_work: mechanics.boundary_work,
            energy_balance_residual: mechanics.energy_balance_residual,
            linear_momentum_residual: mechanics.linear_momentum_residual,
            angular_momentum_residual: mechanics.angular_momentum_residual,
            endpoint_velocity_residual: mechanics.endpoint_velocity_residual,
        },
        surface_velocities_tangent: surface_velocities,
        surface_drive_work_j,
        source_j,
        kinetic_energy_change_j: mechanics.kinetic_energy_change,
        normal_dissipated_j,
        tangential_dissipated_j,
        receipt,
    })
}
