//! Contact tangential/spin surface velocities (`surfacevel[3]`) for moving
//! conveyor belts, powered rollers, turntables, and tracked-robot treads.
//!
//! Matches MuJoCo 4.0--4.1 (`engine_collision_driver.c:3088-3118`,
//! `engine_core_util.c:1820-1833`, `engine_core_constraint.c:4407-4444`):
//! - Per-geom 6D local surface velocity `(linear_local, angular_local)` transforms
//!   to world coordinates at contact point `p_con` via
//!   `omega_w = R_geom * angular_local`,
//!   `v_w = R_geom * linear_local + omega_w x (p_con - geom_pos_world)`.
//! - Relative surface velocity is **`geom_b - geom_a`** (`point` receiving `+p`
//!   minus counterpart `other` receiving `-p`), projected onto the orthonormal
//!   contact frame `[normal, tangent1, tangent2]` as:
//!   `surface_velocity_tangent = [dot(t1, svel), dot(t2, svel), dot(n, sang)]`
//!   with units `[m/s, m/s, rad/s]`.
//! - With body-relative velocity `v_rel_body = v_b - v_a`, tangential impulse
//!   `p_t` acting **on body `b`** (and `-p_t` on body `a`), and slip velocity
//!   `v_slip = [v_n, v_t1 + surfacevel[0], v_t2 + surfacevel[1]]`:
//!   - Irreversible slip dissipation: `dissipated_j = (-sum p . v_slip_mid).max(0.0) >= 0`
//!   - External surface-drive energy: `source_j = sum (-p_t . v_surf_t)`
//!     (sanity check: belt `a` moving `+v_belt`, box `b` at rest `=> v_surf = -v_belt`,
//!     `p_t > 0` on box `=> source_j = -p_t * (-v_belt) = +p_t * v_belt > 0`).
//!   - First-law identity: `source_j - stored_j - dissipated_j - numerical_loss_j == 0`.
//!
//! The third component `omega_spin` (`rad/s`) is validated finite and carried
//! for torsional `condim = 4/6` contact laws; the 3-row point Coulomb solver
//! shifts the two translational tangent rows `[0..2]`.

use super::{
    FrictionalContact, FrictionalContactConfig, FrictionalContactError, FrictionalContactResult,
    FrictionalContactWorkspace, FrictionalIslandsResult, IslandInertia, solve_in_scratch,
    solve_islands_in_scratch,
};
use fs_math::dd::Dd;

/// 6D per-geom local surface velocity `(linear_local [m/s], angular_local [rad/s])`,
/// matching MuJoCo's `geom_surfacevel[6]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GeomSurfaceVelocity {
    /// Local-frame linear surface velocity `[vx, vy, vz]` in m/s.
    pub linear_local: [f64; 3],
    /// Local-frame angular surface velocity `[wx, wy, wz]` in rad/s (for
    /// powered rollers and spinning turntables).
    pub angular_local: [f64; 3],
}

impl GeomSurfaceVelocity {
    /// Zero surface velocity (stationary surface).
    pub const ZERO: Self = Self {
        linear_local: [0.0; 3],
        angular_local: [0.0; 3],
    };

    /// Construct a purely translating local surface velocity in m/s.
    #[must_use]
    pub const fn linear(linear_local: [f64; 3]) -> Self {
        Self {
            linear_local,
            angular_local: [0.0; 3],
        }
    }

    /// Construct a purely rotating local surface velocity in rad/s.
    #[must_use]
    pub const fn angular(angular_local: [f64; 3]) -> Self {
        Self {
            linear_local: [0.0; 3],
            angular_local,
        }
    }

    /// Returns `true` when all six components are identically zero.
    #[must_use]
    pub fn is_zero(self) -> bool {
        self.linear_local == [0.0; 3] && self.angular_local == [0.0; 3]
    }

    /// Returns `true` when all six components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.linear_local
            .iter()
            .chain(&self.angular_local)
            .all(|v| v.is_finite())
    }

    /// Rotate local `(linear_local, angular_local)` into the world frame and
    /// add the `omega_w x (contact_pos_world - geom_pos_world)` lever-arm term
    /// (exact port of MuJoCo `mj_geomSurfaceVelocity`, `engine_core_util.c:1820-1833`).
    ///
    /// `geom_rot_world_from_local` is row-major (`(R * v)[r] = dot(R[r], v)`).
    /// Returns `None` if any input or intermediate is non-finite.
    #[must_use]
    pub fn world_velocity_at(
        self,
        geom_pos_world: [f64; 3],
        geom_rot_world_from_local: [[f64; 3]; 3],
        contact_pos_world: [f64; 3],
    ) -> Option<([f64; 3], [f64; 3])> {
        if !self.is_finite()
            || geom_pos_world.iter().any(|v| !v.is_finite())
            || contact_pos_world.iter().any(|v| !v.is_finite())
            || geom_rot_world_from_local
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return None;
        }
        if self.is_zero() {
            return Some(([0.0; 3], [0.0; 3]));
        }
        let lin_w = mat3_mul_vec3(geom_rot_world_from_local, self.linear_local);
        let ang_w = mat3_mul_vec3(geom_rot_world_from_local, self.angular_local);
        let arm = [
            contact_pos_world[0] - geom_pos_world[0],
            contact_pos_world[1] - geom_pos_world[1],
            contact_pos_world[2] - geom_pos_world[2],
        ];
        let wxr = cross3(ang_w, arm);
        let vw = [lin_w[0] + wxr[0], lin_w[1] + wxr[1], lin_w[2] + wxr[2]];
        if vw.iter().chain(&ang_w).all(|v| v.is_finite()) {
            Some((vw, ang_w))
        } else {
            None
        }
    }
}

/// Compute contact-frame `surface_velocity_tangent = [v_t1, v_t2, omega_spin]`
/// for `geom_b - geom_a` (counterpart `geom_a` receiving `-p`, body `geom_b`
/// receiving `+p`), projected onto `axes_world = [normal, tangent1, tangent2]`.
///
/// Matches MuJoCo `engine_collision_driver.c:3088-3117`.
#[allow(clippy::too_many_arguments)]
pub fn relative_contact_surface_velocity(
    geom_a: GeomSurfaceVelocity,
    pos_a_world: [f64; 3],
    rot_a_world_from_local: [[f64; 3]; 3],
    geom_b: GeomSurfaceVelocity,
    pos_b_world: [f64; 3],
    rot_b_world_from_local: [[f64; 3]; 3],
    contact_pos_world: [f64; 3],
    axes_world: [[f64; 3]; 3],
) -> Result<[f64; 3], FrictionalContactError> {
    if axes_world.iter().flatten().any(|v| !v.is_finite()) {
        return Err(FrictionalContactError::Invalid(
            "contact frame axes must be finite",
        ));
    }
    let (va, wa) = geom_a
        .world_velocity_at(pos_a_world, rot_a_world_from_local, contact_pos_world)
        .ok_or(FrictionalContactError::Invalid(
            "geom_a surface velocity and pose must be finite",
        ))?;
    let (vb, wb) = geom_b
        .world_velocity_at(pos_b_world, rot_b_world_from_local, contact_pos_world)
        .ok_or(FrictionalContactError::Invalid(
            "geom_b surface velocity and pose must be finite",
        ))?;
    if geom_a.is_zero() && geom_b.is_zero() {
        return Ok([0.0; 3]);
    }
    let svel = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
    let sang = [wb[0] - wa[0], wb[1] - wa[1], wb[2] - wa[2]];
    let out = [
        dot3(axes_world[1], svel),
        dot3(axes_world[2], svel),
        dot3(axes_world[0], sang),
    ];
    if out.iter().all(|v| v.is_finite()) {
        Ok(out)
    } else {
        Err(FrictionalContactError::NonFinite)
    }
}

/// Validate that all three `[v_t1, v_t2, omega_spin]` components are finite.
pub fn validate_surface_velocity(
    surface_velocity_tangent: [f64; 3],
) -> Result<(), FrictionalContactError> {
    if surface_velocity_tangent.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(FrictionalContactError::Invalid(
            "surface_velocity_tangent must be finite",
        ))
    }
}

/// Candidate point contact carrying an explicit tangential/spin surface
/// velocity `surface_velocity_tangent: [f64; 3]` (`[v_t1, v_t2, omega_spin]`,
/// defaulting to `[0.0; 3]`).
///
/// Wraps [`FrictionalContact`] without altering existing struct-literal call
/// sites across the workspace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrictionalSurfaceContact {
    /// Underlying geometry, body-relative velocity `[v_n, v_t1, v_t2]` (`v_b - v_a`),
    /// Coulomb friction coefficient, and normal endpoint law.
    pub contact: FrictionalContact,
    /// Relative contact-frame surface velocity `[v_t1 (m/s), v_t2 (m/s), omega_spin (rad/s)]`
    /// (`geom_b - geom_a`). Defaults to `[0.0; 3]`.
    pub surface_velocity_tangent: [f64; 3],
}

impl FrictionalSurfaceContact {
    /// Wrap a [`FrictionalContact`] with zero surface velocity (`[0.0; 3]`).
    #[must_use]
    pub const fn new(contact: FrictionalContact) -> Self {
        Self {
            contact,
            surface_velocity_tangent: [0.0; 3],
        }
    }

    /// Wrap a [`FrictionalContact`] with an explicit `[v_t1, v_t2, omega_spin]`.
    #[must_use]
    pub const fn with_surface_velocity(
        contact: FrictionalContact,
        surface_velocity_tangent: [f64; 3],
    ) -> Self {
        Self {
            contact,
            surface_velocity_tangent,
        }
    }
}

impl From<FrictionalContact> for FrictionalSurfaceContact {
    fn from(contact: FrictionalContact) -> Self {
        Self::new(contact)
    }
}

/// First-law energy accounting receipt for a contact event or step with
/// external surface-drive work.
///
/// Satisfies `source_j - stored_j - dissipated_j - numerical_loss_j == energy_residual_j`,
/// matching `fs_ports::Receipt`'s sign convention (`numerical_loss_j > 0` when
/// numerical error loses energy, `< 0` when positive passivity slack creates it).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceEnergyReceipt {
    /// External surface-drive (plus any prescribed-support/kick) work supplied
    /// into the system, in J (`-sum p_t . v_surf_t` for surface drive alone).
    pub source_j: f64,
    /// Change in mechanical stored/kinetic energy (or body-relative impulse
    /// work for contact-space solves), in J.
    pub stored_j: f64,
    /// Nonnegative irreversible contact dissipation, in J.
    pub dissipated_j: f64,
    /// Unmodeled numerical loss (`> 0` lost, `< 0` created within tolerance), in J.
    pub numerical_loss_j: f64,
    /// Exact double-double residual `source_j - stored_j - dissipated_j - numerical_loss_j`, in J.
    pub energy_residual_j: f64,
}

impl SurfaceEnergyReceipt {
    /// Construct a receipt using double-double cancellation for `energy_residual_j`.
    #[must_use]
    pub fn from_balance(
        source_j: f64,
        stored_j: f64,
        dissipated_j: f64,
        numerical_loss_j: f64,
    ) -> Self {
        let residual = (Dd::from_f64(source_j)
            - Dd::from_f64(stored_j)
            - Dd::from_f64(dissipated_j)
            - Dd::from_f64(numerical_loss_j))
        .to_f64();
        Self {
            source_j,
            stored_j,
            dissipated_j,
            numerical_loss_j,
            energy_residual_j: residual,
        }
    }
}

/// Solve simultaneous Signorini--Coulomb impulses with per-contact tangential
/// surface velocities `surface_velocity_tangent`.
///
/// When every `surface_velocity_tangent` is `[0.0; 3]`, produces bit-identical
/// results to [`super::solve_frictional_contacts`]. Non-finite entries refuse
/// with [`FrictionalContactError::Invalid`].
pub fn solve_surface_frictional_contacts(
    contacts: &[FrictionalSurfaceContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    cancelled: impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    let mut workspace = FrictionalContactWorkspace::default();
    solve_surface_frictional_contacts_in_workspace(
        contacts,
        delassus,
        config,
        &mut workspace,
        cancelled,
    )
}

/// Same contract as [`solve_surface_frictional_contacts`], reusing caller-owned
/// heap scratch inside `workspace`.
pub fn solve_surface_frictional_contacts_in_workspace(
    contacts: &[FrictionalSurfaceContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    workspace: &mut FrictionalContactWorkspace,
    mut cancelled: impl FnMut() -> bool,
) -> Result<FrictionalContactResult, FrictionalContactError> {
    let mut base = Vec::with_capacity(contacts.len());
    let mut svels = Vec::with_capacity(contacts.len());
    let mut any_nonzero = false;
    for entry in contacts {
        validate_surface_velocity(entry.surface_velocity_tangent)?;
        if entry.surface_velocity_tangent != [0.0; 3] {
            any_nonzero = true;
        }
        base.push(entry.contact);
        svels.push(entry.surface_velocity_tangent);
    }
    let result = solve_in_scratch(
        &base,
        any_nonzero.then_some(svels.as_slice()),
        delassus,
        config,
        &mut workspace.inner,
        &mut cancelled,
    )?;
    workspace.contact_capacity = workspace.contact_capacity.max(contacts.len());
    Ok(result)
}

/// Decompose a scene with per-contact surface velocities into connected
/// islands and solve each island independently reusing `workspace`.
pub fn solve_surface_frictional_contact_islands(
    contacts: &[FrictionalSurfaceContact],
    delassus: &[f64],
    config: FrictionalContactConfig,
    inertia: IslandInertia<'_>,
    workspace: &mut FrictionalContactWorkspace,
    cancelled: impl FnMut() -> bool,
) -> Result<FrictionalIslandsResult, FrictionalContactError> {
    let mut base = Vec::with_capacity(contacts.len());
    let mut svels = Vec::with_capacity(contacts.len());
    let mut any_nonzero = false;
    for entry in contacts {
        validate_surface_velocity(entry.surface_velocity_tangent)?;
        if entry.surface_velocity_tangent != [0.0; 3] {
            any_nonzero = true;
        }
        base.push(entry.contact);
        svels.push(entry.surface_velocity_tangent);
    }
    solve_islands_in_scratch(
        &base,
        any_nonzero.then_some(svels.as_slice()),
        delassus,
        config,
        inertia,
        workspace,
        cancelled,
    )
}

fn mat3_mul_vec3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
