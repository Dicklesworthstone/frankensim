//! Rigid-body tangential/spin contact surface velocities (`surfacevel[3]` and
//! 6D per-geom `(linear_local, angular_local)`) with verified first-law energy
//! accounting.
//!
//! Wraps [`RigidFrictionalContact`] without modifying existing struct-literal
//! call sites. Supports:
//! - Contact-frame `[v_t1 (m/s), v_t2 (m/s), omega_spin (rad/s)]` (`geom_b - geom_a`,
//!   i.e. `point` minus `other`).
//! - Body-local 6D [`GeomSurfaceVelocity`] evaluated at the native body pose
//!   (or world-aligned frame at `point_world` for a [`RigidImpactCounterpart::PrescribedPlane`]).
//! - Arbitrary 6D per-geom [`GeomSurfacePose`] for offset sub-geoms, powered
//!   cylindrical rollers, and spinning turntables.
//!
//! Sign convention matches `fs_contact::frictional_multicontact::surfacevel`
//! and MuJoCo 4.0--4.1 (`engine_collision_driver.c:3088-3118`,
//! `engine_core_util.c:1820-1833`, `engine_core_constraint.c:4407-4444`).

use super::super::{
    ImpulseAccumulator, RigidFrictionalContact, RigidFrictionalImpactError,
    RigidFrictionalImpactReport, RigidImpactControls, RigidImpactCounterpart,
    RigidImpactKinematics, add_cross, add_vector, components, influence, magnitude,
    material_separation, poll_with, rounded_vector, totals_with, world_impulse,
};
use super::{
    RigidContactGap, RigidContactPath, RigidContactStepControls, RigidContactStepError, gaps, poll,
};
use crate::{
    Gravity, MassProperties, MomentumWork, Pose, RigidBodyIntegrator, RigidBodyState,
    UnitQuaternion, Vec3, Wrench,
};
use fs_contact::frictional_multicontact::surfacevel::{
    FrictionalSurfaceContact, GeomSurfaceVelocity, SurfaceEnergyReceipt,
    relative_contact_surface_velocity, solve_surface_frictional_contacts,
    validate_surface_velocity,
};
use fs_contact::frictional_multicontact::{
    FrictionalContact, FrictionalContactError, FrictionalContactResult,
};
use fs_exec::CancelGate;
use fs_math::dd::Dd;

/// World pose and local 6D surface velocity of a single contact geometry
/// (e.g. a conveyor belt surface, powered roller cylinder, spinning turntable,
/// or robot track pad).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomSurfacePose {
    /// World-frame origin of the geometry (e.g. roller axis center), in m.
    pub pos_world: Vec3,
    /// Orientation mapping geometry-local vectors into the world frame.
    pub orientation: UnitQuaternion,
    /// Local-frame 6D `(linear_local [m/s], angular_local [rad/s])`.
    pub velocity: GeomSurfaceVelocity,
}

impl GeomSurfacePose {
    /// Stationary geometry at the world origin with identity orientation.
    #[must_use]
    pub const fn stationary() -> Self {
        Self {
            pos_world: Vec3::ZERO,
            orientation: UnitQuaternion::IDENTITY,
            velocity: GeomSurfaceVelocity::ZERO,
        }
    }

    /// Construct from a native rigid-body [`Pose`] and local 6D velocity.
    #[must_use]
    pub fn from_pose(pose: Pose, velocity: GeomSurfaceVelocity) -> Self {
        Self {
            pos_world: pose.position_world(),
            orientation: pose.orientation(),
            velocity,
        }
    }
}

/// Source specification for a contact's relative surface velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceVelocitySource {
    /// Direct contact-frame `[v_t1 (m/s), v_t2 (m/s), omega_spin (rad/s)]`
    /// representing `point - other` (`geom_b - geom_a`).
    ContactFrame([f64; 3]),
    /// Per-body local 6D velocities evaluated at each body's native world pose.
    /// When `other` is a [`RigidImpactCounterpart::PrescribedPlane`], `other`
    /// is evaluated with identity orientation at the plane's `point_world`.
    BodyLocal {
        /// Local 6D surface velocity on `contact.point` (`geom_b`, receives `+p`).
        point: GeomSurfaceVelocity,
        /// Local 6D surface velocity on `contact.other` (`geom_a`, receives `-p`).
        other: GeomSurfaceVelocity,
    },
    /// Explicit world-space geometry poses and local 6D velocities for offset
    /// sub-geoms such as powered rollers or turntables.
    GeomPair {
        /// Geometry attached to `contact.point` (`geom_b`, receives `+p`).
        point_geom: GeomSurfacePose,
        /// Geometry attached to `contact.other` (`geom_a`, receives `-p`).
        other_geom: GeomSurfacePose,
    },
}

impl Default for SurfaceVelocitySource {
    fn default() -> Self {
        Self::ContactFrame([0.0; 3])
    }
}

/// Rigid frictional contact paired with a tangential/spin surface velocity
/// specification (defaulting to zero `[0.0; 3]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidSurfaceFrictionalContact {
    /// Underlying geometric witness, friction coefficient, and normal law.
    pub contact: RigidFrictionalContact,
    /// Relative surface velocity source (defaults to `[0.0; 3]`).
    pub surface_velocity: SurfaceVelocitySource,
}

impl RigidSurfaceFrictionalContact {
    /// Wrap a [`RigidFrictionalContact`] with zero surface velocity.
    #[must_use]
    pub const fn new(contact: RigidFrictionalContact) -> Self {
        Self {
            contact,
            surface_velocity: SurfaceVelocitySource::ContactFrame([0.0; 3]),
        }
    }

    /// Wrap a [`RigidFrictionalContact`] with a contact-frame `[v_t1, v_t2, omega_spin]`.
    #[must_use]
    pub const fn from_contact_frame(
        contact: RigidFrictionalContact,
        surface_velocity_tangent: [f64; 3],
    ) -> Self {
        Self {
            contact,
            surface_velocity: SurfaceVelocitySource::ContactFrame(surface_velocity_tangent),
        }
    }

    /// Wrap a [`RigidFrictionalContact`] with body-local 6D surface velocities.
    #[must_use]
    pub const fn from_body_local(
        contact: RigidFrictionalContact,
        point: GeomSurfaceVelocity,
        other: GeomSurfaceVelocity,
    ) -> Self {
        Self {
            contact,
            surface_velocity: SurfaceVelocitySource::BodyLocal { point, other },
        }
    }

    /// Wrap a [`RigidFrictionalContact`] with explicit per-geom 6D poses and velocities.
    #[must_use]
    pub const fn from_geom_pair(
        contact: RigidFrictionalContact,
        point_geom: GeomSurfacePose,
        other_geom: GeomSurfacePose,
    ) -> Self {
        Self {
            contact,
            surface_velocity: SurfaceVelocitySource::GeomPair {
                point_geom,
                other_geom,
            },
        }
    }
}

impl From<RigidFrictionalContact> for RigidSurfaceFrictionalContact {
    fn from(contact: RigidFrictionalContact) -> Self {
        Self::new(contact)
    }
}

/// Complete receipt for a simultaneous rigid impact event with contact surface
/// velocities.
#[derive(Clone, Debug)]
pub struct RigidSurfaceImpactReport {
    /// Base rigid impact report (with `total_energy_residual_j` accounting for
    /// both prescribed-support work and external `surface_drive_work_j`).
    pub report: RigidFrictionalImpactReport,
    /// Resolved contact-frame `[v_t1, v_t2, omega_spin]` per contact, ordered
    /// identically to `report.contact_ids`.
    pub surface_velocities_tangent: Vec<[f64; 3]>,
    /// External surface-drive energy `-sum p_t . v_surf_t`, in J.
    pub surface_drive_work_j: f64,
    /// Total external work supplied during the impact (`support_work_j + surface_drive_work_j`), in J.
    pub source_j: f64,
    /// Nonnegative normal impact dissipation `(-normal_relative_work_j).max(0.0)`, in J.
    pub normal_dissipated_j: f64,
    /// Nonnegative tangential slip dissipation `(-tangential_slip_work_j).max(0.0)`, in J.
    pub tangential_dissipated_j: f64,
    /// First-law energy accounting receipt (`source_j - stored_j - dissipated_j - numerical_loss_j`).
    pub receipt: SurfaceEnergyReceipt,
}

/// Complete receipt for a kick/contact/drift rigid step with contact surface
/// velocities.
#[derive(Clone, Debug)]
pub struct RigidSurfaceStepReport<P> {
    /// Step duration in s.
    pub duration_s: f64,
    /// Simultaneous surface-velocity impact receipt.
    pub impact: RigidSurfaceImpactReport,
    /// Caller geometry/path admission certificate.
    pub path_admission: P,
    /// Nonnegative initial signed gaps ordered by contact ID.
    pub initial_gaps: Vec<RigidContactGap>,
    /// Nonnegative endpoint signed gaps ordered by contact ID.
    pub endpoint_gaps: Vec<RigidContactGap>,
    /// Total system kinetic energy before the step, in J.
    pub kinetic_before_j: f64,
    /// Total system kinetic energy after the step, in J.
    pub kinetic_after_j: f64,
    /// Polarized sum of phase kinetic-energy increments across kick, impact, and drift, in J.
    pub kinetic_change_j: f64,
    /// Force impulse dotted with actual COM midpoint velocity, including gravity, in J.
    pub force_impulse_work_j: f64,
    /// Exact work of constant total world force along accepted COM displacement, in J.
    pub force_displacement_work_j: f64,
    /// First-order splitting defect (`force_impulse_work_j - force_displacement_work_j`), in J.
    pub force_splitting_work_j: f64,
    /// Applied body torque impulse dotted with body midpoint angular velocity, in J.
    pub torque_impulse_work_j: f64,
    /// Kick work minus kick kinetic-energy change, in J.
    pub kick_work_energy_residual_j: f64,
    /// Measured kinetic-energy defect during zero-force midpoint drift, in J.
    pub drift_energy_defect_j: f64,
    /// Measured angular-momentum defect during zero-force midpoint drift, in N m s.
    pub drift_angular_momentum_defect_nms: Vec3,
    /// External surface-drive energy supplied during the contact phase, in J.
    pub surface_drive_work_j: f64,
    /// Total external work supplied across the step
    /// (`force_impulse_work_j + torque_impulse_work_j + support_work_j + surface_drive_work_j`), in J.
    pub source_j: f64,
    /// Nonnegative normal contact dissipation `(-normal_relative_work_j).max(0.0)`, in J.
    pub normal_dissipated_j: f64,
    /// Nonnegative tangential slip dissipation `(-tangential_slip_work_j).max(0.0)`, in J.
    pub tangential_dissipated_j: f64,
    /// First-law energy accounting receipt across the complete step.
    pub receipt: SurfaceEnergyReceipt,
    /// Final kinetic change minus all external work (kick, support, surface drive)
    /// plus total contact dissipation, in J.
    pub total_energy_residual_j: f64,
    /// Complete-step linear momentum balance residual, in N s.
    pub linear_momentum_residual_ns: Vec3,
    /// Complete-step angular momentum balance residual about world origin, in N m s.
    pub angular_momentum_residual_nms: Vec3,
}

fn quat_to_row_major_mat3(q: UnitQuaternion) -> [[f64; 3]; 3] {
    let c0 = q.rotate_body_to_world(Vec3::new(1.0, 0.0, 0.0));
    let c1 = q.rotate_body_to_world(Vec3::new(0.0, 1.0, 0.0));
    let c2 = q.rotate_body_to_world(Vec3::new(0.0, 0.0, 1.0));
    [[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]]
}

const IDENTITY_MAT3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Project a [`SurfaceVelocitySource`] into the contact frame
/// `[v_t1 (m/s), v_t2 (m/s), omega_spin (rad/s)]` (`point - other`).
pub fn resolve_contact_surface_velocity(
    bodies: &[RigidBodyState],
    entry: RigidSurfaceFrictionalContact,
    axes_world: [Vec3; 3],
    contact_pos_world: Vec3,
) -> Result<[f64; 3], FrictionalContactError> {
    let axes = axes_world.map(components);
    let p_con = components(contact_pos_world);
    match entry.surface_velocity {
        SurfaceVelocitySource::ContactFrame(sv) => {
            validate_surface_velocity(sv)?;
            Ok(sv)
        }
        SurfaceVelocitySource::BodyLocal { point, other } => {
            let pose_b = bodies[entry.contact.point.body].pose();
            let pos_b = components(pose_b.position_world());
            let rot_b = quat_to_row_major_mat3(pose_b.orientation());
            let (pos_a, rot_a) = match entry.contact.other {
                RigidImpactCounterpart::Body(other_pt) => {
                    let pose_a = bodies[other_pt.body].pose();
                    (
                        components(pose_a.position_world()),
                        quat_to_row_major_mat3(pose_a.orientation()),
                    )
                }
                RigidImpactCounterpart::PrescribedPlane { point_world, .. } => {
                    (components(point_world), IDENTITY_MAT3)
                }
            };
            relative_contact_surface_velocity(other, pos_a, rot_a, point, pos_b, rot_b, p_con, axes)
        }
        SurfaceVelocitySource::GeomPair {
            point_geom,
            other_geom,
        } => relative_contact_surface_velocity(
            other_geom.velocity,
            components(other_geom.pos_world),
            quat_to_row_major_mat3(other_geom.orientation),
            point_geom.velocity,
            components(point_geom.pos_world),
            quat_to_row_major_mat3(point_geom.orientation),
            p_con,
            axes,
        ),
    }
}

/// Apply one globally admitted simultaneous Signorini--Coulomb impact event
/// with per-contact surface velocities.
///
/// Never mutates `bodies` on error (including non-finite `surface_velocity`,
/// solver refusal, or audit failure). When every surface velocity resolves to
/// `[0.0; 3]`, results match [`super::super::apply_rigid_frictional_impacts`].
#[allow(clippy::too_many_lines)]
pub fn apply_rigid_surface_impacts(
    bodies: &mut [RigidBodyState],
    properties: &[MassProperties],
    contacts: &[RigidSurfaceFrictionalContact],
    controls: RigidImpactControls,
    gate: &CancelGate,
) -> Result<RigidSurfaceImpactReport, RigidFrictionalImpactError> {
    let invalid = RigidFrictionalImpactError::Invalid;
    poll_with(gate)?;
    if properties.len() != bodies.len()
        || controls.maximum_bodies == 0
        || controls.maximum_contacts == 0
        || bodies.len() > controls.maximum_bodies
        || contacts.len() > controls.maximum_contacts
        || contacts.len() > controls.contact.maximum_contacts
        || [
            controls.geometry_tolerance_m,
            controls.velocity_tolerance_mps,
            controls.linear_momentum_tolerance_ns,
            controls.angular_momentum_tolerance_nms,
            controls.energy_tolerance_j,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err(invalid(
            "matching bounded bodies and positive finite controls required",
        ));
    }
    let dimension = contacts
        .len()
        .checked_mul(3)
        .ok_or(invalid("contact dimension overflow"))?;
    let entries = dimension
        .checked_mul(dimension)
        .ok_or(invalid("contact matrix overflow"))?;
    let mut order: Vec<_> = (0..contacts.len()).collect();
    order.sort_by_key(|&i| contacts[i].contact.id);
    let mut prepared_axes = Vec::with_capacity(contacts.len());
    let mut prepared_influences = Vec::with_capacity(contacts.len());
    let mut kinematics = Vec::with_capacity(contacts.len());
    let mut surface_velocities = Vec::with_capacity(contacts.len());
    for (slot, &index) in order.iter().enumerate() {
        poll_with(gate)?;
        let entry = contacts[index];
        let c = entry.contact;
        if c.point.body >= bodies.len()
            || (slot > 0 && contacts[order[slot - 1]].contact.id == c.id)
        {
            return Err(invalid(
                "valid body indices and distinct contact identities required",
            ));
        }
        let n = c.normal_world.normalized("contact.normal")?;
        let t = c
            .tangent_world
            .sub(n.scale(n.dot(c.tangent_world)))
            .normalized("contact.tangent")?;
        let axes = [n, t, n.cross(t)];
        let a =
            bodies[c.point.body].point_kinematics(properties[c.point.body], c.point.arm_body)?;
        let mut influences = vec![influence(bodies, properties, c.point, axes)];
        let (other_point, relative, separation) = match c.other {
            RigidImpactCounterpart::Body(point) => {
                if point.body >= bodies.len() || point.body == c.point.body {
                    return Err(invalid("counterpart must name another valid dynamic body"));
                }
                let b =
                    bodies[point.body].point_kinematics(properties[point.body], point.arm_body)?;
                let separation = material_separation(
                    bodies[c.point.body].pose().position_world(),
                    a.arm_world,
                    bodies[point.body].pose().position_world(),
                    b.arm_world,
                );
                if magnitude(separation.sub(n.scale(n.dot(separation))))
                    > controls.geometry_tolerance_m
                {
                    return Err(invalid(
                        "dynamic contact witnesses do not share a normal line",
                    ));
                }
                let mut opposite = influence(bodies, properties, point, axes);
                for row in &mut opposite.factor {
                    for value in row {
                        *value = -*value;
                    }
                }
                influences.push(opposite);
                (b.point_world, a.relative_velocity_world(b)?, separation)
            }
            RigidImpactCounterpart::PrescribedPlane {
                point_world,
                velocity_world,
            } => {
                if !point_world.is_finite() || !velocity_world.is_finite() {
                    return Err(invalid(
                        "prescribed support geometry and velocity must be finite",
                    ));
                }
                (
                    point_world,
                    a.velocity_relative_to_world(velocity_world)?,
                    material_separation(
                        bodies[c.point.body].pose().position_world(),
                        a.arm_world,
                        point_world,
                        Vec3::ZERO,
                    ),
                )
            }
        };
        let gap = n.dot(separation);
        let counterpart_point_world = match c.other {
            RigidImpactCounterpart::Body(_) => other_point,
            RigidImpactCounterpart::PrescribedPlane { .. } => a.point_world.sub(n.scale(gap)),
        };
        let contact_pos_world = a
            .point_world
            .scale(0.5)
            .add(counterpart_point_world.scale(0.5));
        let sv = resolve_contact_surface_velocity(bodies, entry, axes, contact_pos_world)
            .map_err(RigidFrictionalImpactError::Contact)?;
        surface_velocities.push(sv);
        kinematics.push(RigidImpactKinematics {
            original_index: index,
            contact_id: c.id,
            axes_world: axes,
            point_world: a.point_world,
            counterpart_point_world,
            gap_m: gap,
            relative_velocity_m_s: axes.map(|axis| relative.dot(axis)),
        });
        prepared_axes.push(axes);
        prepared_influences.push(influences);
    }
    let mut delassus = vec![0.0; entries];
    for i in 0..dimension {
        poll_with(gate)?;
        for j in i..dimension {
            let mut value = 0.0;
            for a in &prepared_influences[i / 3] {
                for b in &prepared_influences[j / 3] {
                    if a.body == b.body {
                        for k in 0..6 {
                            value += a.factor[i % 3][k] * b.factor[j % 3][k];
                        }
                    }
                }
            }
            delassus[i * dimension + j] = value;
            delassus[j * dimension + i] = value;
        }
    }
    let laws: Vec<FrictionalSurfaceContact> = kinematics
        .iter()
        .zip(&surface_velocities)
        .map(|(query, &sv)| {
            let c = contacts[query.original_index].contact;
            FrictionalSurfaceContact::with_surface_velocity(
                FrictionalContact {
                    id: c.id,
                    gap: query.gap_m,
                    activation_tolerance: c.activation_tolerance_m,
                    relative_velocity: query.relative_velocity_m_s,
                    friction_coefficient: c.friction_coefficient,
                    normal_law: c.normal_law,
                },
                sv,
            )
        })
        .collect();
    let contact: FrictionalContactResult =
        solve_surface_frictional_contacts(&laws, &delassus, controls.contact, || {
            gate.is_requested()
        })
        .map_err(RigidFrictionalImpactError::Contact)?;
    if contact.impulses.len() != contacts.len()
        || contact.relative_velocities_after.len() != contacts.len()
    {
        return Err(invalid(
            "constitutive response does not match contact dimensions",
        ));
    }
    let mut impulses = vec![ImpulseAccumulator::default(); bodies.len()];
    let mut support_work = MomentumWork::default();
    let mut surface_drive_work = MomentumWork::default();
    let mut support_impulse = [Dd::ZERO; 3];
    let mut support_angular = [Dd::ZERO; 3];
    for (slot, &index) in order.iter().enumerate() {
        poll_with(gate)?;
        let c = contacts[index].contact;
        let local_p = contact.impulses[slot];
        let sv = surface_velocities[slot];
        if sv[0] != 0.0 {
            surface_drive_work.add_product(Dd::from_f64(-local_p[1]), Dd::from_f64(sv[0]));
        }
        if sv[1] != 0.0 {
            surface_drive_work.add_product(Dd::from_f64(-local_p[2]), Dd::from_f64(sv[1]));
        }
        let impulse = world_impulse(prepared_axes[slot], local_p);
        let angular_body =
            impulses[c.point.body].add(bodies[c.point.body], c.point.arm_body, impulse);
        match c.other {
            RigidImpactCounterpart::Body(point) => {
                impulses[point.body].add(bodies[point.body], point.arm_body, impulse.scale(-1.0));
            }
            RigidImpactCounterpart::PrescribedPlane { velocity_world, .. } => {
                support_work.add_compensated(
                    components(velocity_world).map(Dd::from_f64),
                    components(impulse).map(Dd::from_f64),
                );
                add_vector(&mut support_impulse, impulse);
                add_cross(
                    &mut support_angular,
                    bodies[c.point.body].pose().position_world(),
                    impulse,
                );
                add_vector(
                    &mut support_angular,
                    bodies[c.point.body]
                        .pose()
                        .orientation()
                        .rotate_body_to_world(angular_body),
                );
            }
        }
    }
    let mut candidate = Vec::with_capacity(bodies.len());
    let mut before = Dd::ZERO;
    let mut after = Dd::ZERO;
    let mut kinetic_change = MomentumWork::default();
    let mut linear_change = [Dd::ZERO; 3];
    let mut angular_change = [Dd::ZERO; 3];
    for ((&body, &property), impulse) in bodies.iter().zip(properties).zip(impulses) {
        poll_with(gate)?;
        let applied = body.apply_momentum_impulse(
            property,
            rounded_vector(impulse.linear_world),
            rounded_vector(impulse.angular_body),
        )?;
        candidate.push(applied.state_after);
        before = before + Dd::from_f64(applied.work.kinetic_energy_before_j);
        after = after + Dd::from_f64(applied.work.kinetic_energy_after_j);
        body.accumulate_kinetic_energy_change(property, applied.state_after, &mut kinetic_change)?;
        add_vector(&mut linear_change, applied.linear_increment_world);
        add_cross(
            &mut angular_change,
            body.pose().position_world(),
            applied.linear_increment_world,
        );
        add_vector(
            &mut angular_change,
            body.pose()
                .orientation()
                .rotate_body_to_world(applied.angular_increment_body),
        );
    }
    let before = before.to_f64();
    let after = after.to_f64();
    let kinetic_change_j = kinetic_change.total().to_f64();
    let mut body_relative_work = MomentumWork::default();
    let mut endpoint_error = 0.0_f64;
    for (slot, &index) in order.iter().enumerate() {
        poll_with(gate)?;
        let c = contacts[index].contact;
        let a =
            candidate[c.point.body].point_kinematics(properties[c.point.body], c.point.arm_body)?;
        let relative = match c.other {
            RigidImpactCounterpart::Body(point) => {
                let other = candidate[point.body]
                    .point_kinematics(properties[point.body], point.arm_body)?;
                a.relative_velocity_world(other)?
            }
            RigidImpactCounterpart::PrescribedPlane { velocity_world, .. } => {
                a.velocity_relative_to_world(velocity_world)?
            }
        };
        for axis in 0..3 {
            let velocity = relative.dot(prepared_axes[slot][axis]);
            endpoint_error = endpoint_error
                .max((velocity - contact.relative_velocities_after[slot][axis]).abs());
            body_relative_work.add_product(
                Dd::from_f64(0.5 * kinematics[slot].relative_velocity_m_s[axis])
                    + Dd::from_f64(0.5 * velocity),
                Dd::from_f64(contact.impulses[slot][axis]),
            );
        }
    }
    let kinetic_minus_support = kinetic_change.difference(support_work);
    let work_residual = (kinetic_minus_support - body_relative_work.total()).to_f64();
    let surface_drive_dd = surface_drive_work.total();
    let total_residual = (kinetic_minus_support - surface_drive_dd
        + Dd::from_f64(contact.dissipated_energy))
    .to_f64();
    let constitutive_body_work_residual =
        (body_relative_work.total() - Dd::from_f64(contact.body_relative_work_j)).to_f64();
    let constitutive_source_work_residual =
        (surface_drive_dd - Dd::from_f64(contact.surface_drive_work_j)).to_f64();
    let support_work_j = support_work.total().to_f64();
    let surface_drive_work_j = surface_drive_dd.to_f64();
    let source_j = (support_work.total() + surface_drive_dd).to_f64();
    let relative_work_j = body_relative_work.total().to_f64();
    let normal_dissipated_j = (-contact.normal_relative_work_j).max(0.0);
    let tangential_dissipated_j = (-contact.tangential_slip_work_j).max(0.0);
    let receipt = SurfaceEnergyReceipt::from_balance(
        source_j,
        kinetic_change_j,
        contact.dissipated_energy,
        -contact.passivity_residual,
    );
    let report = RigidFrictionalImpactReport {
        contact_ids: order.iter().map(|&i| contacts[i].contact.id).collect(),
        kinetic_before_j: before,
        kinetic_after_j: after,
        kinetic_change_j,
        support_work_j,
        relative_impulse_work_j: relative_work_j,
        work_energy_residual_j: work_residual,
        total_energy_residual_j: total_residual,
        support_impulse_ns: rounded_vector(support_impulse),
        support_angular_impulse_nms: rounded_vector(support_angular),
        linear_momentum_residual_ns: rounded_vector(std::array::from_fn(|i| {
            linear_change[i] - support_impulse[i]
        })),
        angular_momentum_residual_nms: rounded_vector(std::array::from_fn(|i| {
            angular_change[i] - support_angular[i]
        })),
        endpoint_velocity_residual_mps: endpoint_error,
        contact,
    };
    if [
        before,
        after,
        kinetic_change_j,
        support_work_j,
        surface_drive_work_j,
        source_j,
        relative_work_j,
        normal_dissipated_j,
        tangential_dissipated_j,
        receipt.energy_residual_j,
        report.work_energy_residual_j,
        report.total_energy_residual_j,
        constitutive_body_work_residual,
        constitutive_source_work_residual,
        endpoint_error,
        magnitude(report.linear_momentum_residual_ns),
        magnitude(report.angular_momentum_residual_nms),
    ]
    .iter()
    .any(|x| !x.is_finite())
        || endpoint_error > controls.velocity_tolerance_mps
        || magnitude(report.linear_momentum_residual_ns) > controls.linear_momentum_tolerance_ns
        || magnitude(report.angular_momentum_residual_nms) > controls.angular_momentum_tolerance_nms
        || report.work_energy_residual_j.abs() > controls.energy_tolerance_j
        || report.total_energy_residual_j.abs() > controls.energy_tolerance_j
        || constitutive_body_work_residual.abs() > controls.energy_tolerance_j
        || constitutive_source_work_residual.abs() > controls.energy_tolerance_j
    {
        return Err(RigidFrictionalImpactError::Audit(Box::new(report)));
    }
    poll_with(gate)?;
    bodies.copy_from_slice(&candidate);
    Ok(RigidSurfaceImpactReport {
        report,
        surface_velocities_tangent: surface_velocities,
        surface_drive_work_j,
        source_j,
        normal_dissipated_j,
        tangential_dissipated_j,
        receipt,
    })
}

/// Advance native rigid bodies by one first-order force/contact/drift step
/// with per-contact surface velocities and complete first-law energy closure.
///
/// Matches [`super::step_rigid_frictional_contacts`] identically when all
/// contact surface velocities are zero. Never mutates `bodies` on refusal.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_rigid_surface_contacts<P, E>(
    bodies: &mut [RigidBodyState],
    properties: &[MassProperties],
    wrenches: &[Wrench],
    gravity: Gravity,
    contacts: &[RigidSurfaceFrictionalContact],
    dt_s: f64,
    controls: RigidContactStepControls,
    admit_path: impl FnOnce(&RigidContactPath<'_>) -> Result<P, E>,
    gate: &CancelGate,
) -> Result<RigidSurfaceStepReport<P>, RigidContactStepError<E>> {
    poll(gate)?;
    if bodies.len() != properties.len()
        || bodies.len() != wrenches.len()
        || bodies.len() > controls.impact.maximum_bodies
        || contacts.len() > controls.impact.maximum_contacts
        || !dt_s.is_finite()
        || dt_s <= 0.0
        || [
            controls.drift_energy_tolerance_j,
            controls.drift_angular_momentum_tolerance_nms,
            controls.work_energy_tolerance_j,
            controls.linear_momentum_tolerance_ns,
            controls.angular_momentum_tolerance_nms,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err(RigidContactStepError::Invalid(
            "matching bounded native bodies and positive finite step gates required",
        ));
    }
    let base_contacts: Vec<RigidFrictionalContact> = contacts.iter().map(|c| c.contact).collect();
    let initial_gaps = gaps(bodies, properties, &base_contacts, 0.0, false, gate)?;
    let (before_energy, _, _) =
        totals_with::<FrictionalContactResult, FrictionalContactError>(bodies, properties, gate)?;
    let mut kicked = Vec::with_capacity(bodies.len());
    let mut force_work = Dd::ZERO;
    let mut torque_work = Dd::ZERO;
    let mut kick_change = Dd::ZERO;
    let mut linear_residual = [Dd::ZERO; 3];
    let mut angular_residual = [Dd::ZERO; 3];
    for ((&body, &property), &wrench) in bodies.iter().zip(properties).zip(wrenches) {
        poll(gate)?;
        wrench.validate()?;
        let force = wrench
            .force_world
            .add(gravity.acceleration_world().scale(property.mass()));
        let force_impulse = force.scale(dt_s);
        let torque_impulse = wrench.torque_body.scale(dt_s);
        let receipt = body.apply_momentum_impulse(property, force_impulse, torque_impulse)?;
        let next = receipt.state_after;
        let velocity_mid = body
            .center_of_mass_velocity_world(property)?
            .scale(0.5)
            .add(next.center_of_mass_velocity_world(property)?.scale(0.5));
        let omega_before = property.angular_velocity_body_checked(body.angular_momentum_body())?;
        let omega_after = property.angular_velocity_body_checked(next.angular_momentum_body())?;
        force_work = force_work + Dd::from_f64(force_impulse.dot(velocity_mid));
        torque_work = torque_work
            + Dd::from_f64(torque_impulse.dot(omega_before.scale(0.5).add(omega_after.scale(0.5))));
        kick_change = kick_change + Dd::from_f64(receipt.work.kinetic_energy_change_j);
        add_vector(&mut linear_residual, receipt.linear_residual_world);
        add_vector(
            &mut angular_residual,
            body.pose()
                .position_world()
                .cross(receipt.linear_residual_world),
        );
        add_vector(
            &mut angular_residual,
            body.pose()
                .orientation()
                .rotate_body_to_world(receipt.angular_residual_body),
        );
        kicked.push(next);
    }
    let kick_residual = (kick_change - force_work - torque_work).to_f64();
    if !kick_residual.is_finite() || kick_residual.abs() > controls.work_energy_tolerance_j {
        return Err(RigidContactStepError::Audit(
            "native force/torque impulse work failed",
        ));
    }
    let impact =
        apply_rigid_surface_impacts(&mut kicked, properties, contacts, controls.impact, gate)?;
    add_vector(
        &mut linear_residual,
        impact.report.linear_momentum_residual_ns,
    );
    add_vector(
        &mut angular_residual,
        impact.report.angular_momentum_residual_nms,
    );
    let integrator = RigidBodyIntegrator::new(Gravity::ZERO);
    let mut endpoint = Vec::with_capacity(kicked.len());
    let mut drift_energy = Dd::ZERO;
    let mut drift_linear = [Dd::ZERO; 3];
    let mut drift_angular = [Dd::ZERO; 3];
    for (&body, &property) in kicked.iter().zip(properties) {
        poll(gate)?;
        let after = integrator
            .step(body, property, Wrench::ZERO, dt_s)?
            .state_after;
        let dp = after
            .linear_momentum_world()
            .sub(body.linear_momentum_world());
        let dl = after
            .angular_momentum_body()
            .sub(body.angular_momentum_body());
        let velocity_mid = body
            .center_of_mass_velocity_world(property)?
            .scale(0.5)
            .add(after.center_of_mass_velocity_world(property)?.scale(0.5));
        let omega_mid = property
            .angular_velocity_body_checked(body.angular_momentum_body())?
            .scale(0.5)
            .add(
                property
                    .angular_velocity_body_checked(after.angular_momentum_body())?
                    .scale(0.5),
            );
        drift_energy =
            drift_energy + Dd::from_f64(dp.dot(velocity_mid)) + Dd::from_f64(dl.dot(omega_mid));
        add_vector(&mut drift_linear, dp);
        let dx = after
            .pose()
            .position_world()
            .sub(body.pose().position_world());
        add_vector(&mut drift_angular, body.pose().position_world().cross(dp));
        add_vector(&mut drift_angular, dx.cross(after.linear_momentum_world()));
        add_vector(
            &mut drift_angular,
            after
                .pose()
                .orientation()
                .rotate_body_to_world(after.angular_momentum_body())
                .sub(
                    body.pose()
                        .orientation()
                        .rotate_body_to_world(body.angular_momentum_body()),
                ),
        );
        endpoint.push(after);
    }
    let endpoint_gaps = gaps(&endpoint, properties, &base_contacts, dt_s, true, gate)?;
    let (after_energy, _, _) = totals_with::<FrictionalContactResult, FrictionalContactError>(
        &endpoint, properties, gate,
    )?;
    let force_displacement_work: f64 = bodies
        .iter()
        .zip(&endpoint)
        .zip(properties)
        .zip(wrenches)
        .map(|(((&before, &after), &property), &wrench)| {
            wrench
                .force_world
                .add(gravity.acceleration_world().scale(property.mass()))
                .dot(
                    after
                        .pose()
                        .position_world()
                        .sub(before.pose().position_world()),
                )
        })
        .sum();
    let total_kinetic_change_dd =
        kick_change + Dd::from_f64(impact.report.kinetic_change_j) + drift_energy;
    let total_source_dd = force_work
        + torque_work
        + Dd::from_f64(impact.report.support_work_j)
        + Dd::from_f64(impact.surface_drive_work_j);
    let total_energy = (total_kinetic_change_dd - total_source_dd
        + Dd::from_f64(impact.report.contact.dissipated_energy))
    .to_f64();
    let kinetic_change_j = total_kinetic_change_dd.to_f64();
    let source_j = total_source_dd.to_f64();
    let receipt = SurfaceEnergyReceipt::from_balance(
        source_j,
        kinetic_change_j,
        impact.report.contact.dissipated_energy,
        -impact.report.contact.passivity_residual,
    );
    for axis in 0..3 {
        linear_residual[axis] = linear_residual[axis] + drift_linear[axis];
        angular_residual[axis] = angular_residual[axis] + drift_angular[axis];
    }
    let linear_residual = rounded_vector(linear_residual);
    let angular_residual = rounded_vector(angular_residual);
    let drift_linear = rounded_vector(drift_linear);
    let drift_angular = rounded_vector(drift_angular);
    let drift_energy = drift_energy.to_f64();
    let force_work = force_work.to_f64();
    let torque_work = torque_work.to_f64();
    let force_splitting_work = force_work - force_displacement_work;
    if [
        before_energy,
        after_energy,
        kinetic_change_j,
        source_j,
        receipt.energy_residual_j,
        force_work,
        force_displacement_work,
        force_splitting_work,
        torque_work,
        drift_energy,
        total_energy,
        magnitude(drift_angular),
        magnitude(drift_linear),
        magnitude(linear_residual),
        magnitude(angular_residual),
    ]
    .iter()
    .any(|x| !x.is_finite())
        || drift_energy.abs() > controls.drift_energy_tolerance_j
        || magnitude(drift_angular) > controls.drift_angular_momentum_tolerance_nms
        || magnitude(drift_linear) > controls.linear_momentum_tolerance_ns
        || total_energy.abs() > controls.work_energy_tolerance_j
        || magnitude(linear_residual) > controls.linear_momentum_tolerance_ns
        || magnitude(angular_residual) > controls.angular_momentum_tolerance_nms
    {
        return Err(RigidContactStepError::Audit(
            "native drift or complete force/contact/drift work failed",
        ));
    }
    let path_admission = admit_path(&RigidContactPath {
        initial: bodies,
        post_contact: &kicked,
        endpoint: &endpoint,
        properties,
        contacts: &base_contacts,
        duration_s: dt_s,
        gate,
    })
    .map_err(RigidContactStepError::Path)?;
    poll(gate)?;
    bodies.copy_from_slice(&endpoint);
    let surface_drive_work_j = impact.surface_drive_work_j;
    let normal_dissipated_j = impact.normal_dissipated_j;
    let tangential_dissipated_j = impact.tangential_dissipated_j;
    Ok(RigidSurfaceStepReport {
        duration_s: dt_s,
        impact,
        path_admission,
        initial_gaps,
        endpoint_gaps,
        kinetic_before_j: before_energy,
        kinetic_after_j: after_energy,
        kinetic_change_j,
        force_impulse_work_j: force_work,
        force_displacement_work_j: force_displacement_work,
        force_splitting_work_j: force_splitting_work,
        torque_impulse_work_j: torque_work,
        kick_work_energy_residual_j: kick_residual,
        drift_energy_defect_j: drift_energy,
        drift_angular_momentum_defect_nms: drift_angular,
        surface_drive_work_j,
        source_j,
        normal_dissipated_j,
        tangential_dissipated_j,
        receipt,
        total_energy_residual_j: total_energy,
        linear_momentum_residual_ns: linear_residual,
        angular_momentum_residual_nms: angular_residual,
    })
}
